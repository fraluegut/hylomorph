"""Refine one area of the dense cloud (a wall, a roof…) at full detail.

Re-running dense stereo for the whole project at full resolution takes
hours; one wall only needs the photos that see it, and only the part of
each photo where it is. So:

1. A box is fitted around the picked surface, aligned with its plane,
   thick enough for its relief (windows, cornices…).
2. The photos are scored by how well they see it: how much of the box
   is in frame, how squarely they face it, and how many pixels it covers.
   The best ones are used.
3. Only those photos are undistorted, at full resolution, and each is
   cropped to the box's footprint in it, with its own camera (principal
   point shifted), so patch-match works on a few megapixels per photo.
4. Patch-match runs with COLMAP's highest-quality settings; fusion keeps
   only what falls inside the box.
5. In the dense cloud, the points inside the box are replaced by the
   new ones. The result is a new cloud version: undo returns the old one.
"""

from __future__ import annotations

import shutil
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from hylomorph.core.exceptions import EngineNotAvailableError
from hylomorph.core.paths import link_or_copy
from hylomorph.engines.cancel import CancelToken, check, colmap_token
from hylomorph.engines.colmap import mvs
from hylomorph.engines.colmap.sfm import SparsePointCloud

DEFAULT_VIEWS = 12
MAX_VIEWS = 30
MAX_NEIGHBOURS = 8
#: Patch-match seconds per (photo x neighbour x iteration x pass): a fixed
#: part plus a part per megapixel of crop. Measured on an RTX 4080:
#: 0.24 s at 1.4 MP crops, 0.89 s at 13.1 MP crops.
PM_FIXED_S = 0.16
PM_PER_MP_S = 0.056
ITERATIONS = 5
#: Relief kept around the plane, in point spacings (each side).
THICKNESS_SPACINGS = 12.0
IN_PLANE_MARGIN = 0.06
CROP_MARGIN = 0.08
MIN_CROP_PX = 64


@dataclass
class RefineBox:
    """An oriented box in cloud coordinates: x = centre + axes.T @ local."""

    centre: np.ndarray  # (3,)
    axes: np.ndarray  # (3, 3) rows: in-plane u, in-plane v, normal
    half: np.ndarray  # (3,) half extents along the axes

    def local(self, xyz: np.ndarray) -> np.ndarray:
        return (np.asarray(xyz, dtype=np.float64) - self.centre) @ self.axes.T

    def contains(self, xyz: np.ndarray) -> np.ndarray:
        return np.all(np.abs(self.local(xyz)) <= self.half, axis=1)

    def corners(self) -> np.ndarray:
        signs = np.array(
            [[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)], dtype=np.float64
        )
        return self.centre + (signs * self.half) @ self.axes

    def aabb(self) -> tuple[np.ndarray, np.ndarray]:
        corners = self.corners()
        return corners.min(axis=0), corners.max(axis=0)


def box_for_surface(points: np.ndarray, normal: np.ndarray, spacing: float) -> RefineBox:
    points = np.asarray(points, dtype=np.float64)
    normal = np.asarray(normal, dtype=np.float64)
    normal = normal / np.linalg.norm(normal)
    centre = np.median(points, axis=0)
    flat = (points - centre) - np.outer((points - centre) @ normal, normal)
    _, _, vt = np.linalg.svd(flat[:: max(len(flat) // 50000, 1)], full_matrices=False)
    u = vt[0] - (vt[0] @ normal) * normal
    u /= np.linalg.norm(u)
    v = np.cross(normal, u)
    axes = np.vstack([u, v, normal])
    local = (points - centre) @ axes.T
    lo, hi = np.percentile(local, 1, axis=0), np.percentile(local, 99, axis=0)
    mid = (lo + hi) / 2
    centre = centre + mid @ axes
    half = (hi - lo) / 2
    half[:2] *= 1 + IN_PLANE_MARGIN
    half[2] = max(half[2], 0) + THICKNESS_SPACINGS * spacing
    return RefineBox(centre, axes, half)


@dataclass
class ViewPlan:
    name: str
    score: float
    in_frame: float  # share of the box's sample points in frame
    crop_megapixels: float


@dataclass
class RefinePlan:
    views: list[ViewPlan]
    candidates: int  # photos that see the area at all

    @staticmethod
    def neighbours_for(views: int) -> int:
        return max(min(views - 1, MAX_NEIGHBOURS), 1)

    def estimate_seconds(self, views: int | None = None, pixel_scale: float = 1.0) -> float:
        """`pixel_scale`: area ratio of the photos used to the aligned ones
        (originals instead of a reduced copy)."""
        chosen = self.views[: views or len(self.views)]
        neighbours = self.neighbours_for(len(chosen))
        per_pair = sum(PM_FIXED_S + PM_PER_MP_S * v.crop_megapixels * pixel_scale for v in chosen)
        return 8.0 + 1.5 * len(chosen) + per_pair * neighbours * ITERATIONS * 2


def _box_samples(box: RefineBox, n: int = 7) -> np.ndarray:
    t = np.linspace(-1, 1, n)
    grid = np.array([[a, b, c] for a in t for b in t for c in (-1.0, 0.0, 1.0)])
    return box.centre + (grid * box.half) @ box.axes


def plan_refinement(model_dir: Path, box: RefineBox, max_views: int = MAX_VIEWS) -> RefinePlan:
    """Pick the photos that see `box` best (fast: no image is read)."""
    import pycolmap

    rec = pycolmap.Reconstruction(str(model_dir))
    samples = _box_samples(box)
    normal = box.axes[2]
    plans: list[ViewPlan] = []
    for image in rec.images.values():
        if not image.has_pose:
            continue
        camera = image.camera
        cam_from_world = image.cam_from_world().matrix()
        cam = samples @ cam_from_world[:, :3].T + cam_from_world[:, 3]
        front = cam[:, 2] > 1e-9
        if not front.any():
            continue
        pixels = np.asarray(camera.img_from_cam(cam[front]), dtype=np.float64)
        inside = (
            (pixels[:, 0] >= 0)
            & (pixels[:, 0] < camera.width)
            & (pixels[:, 1] >= 0)
            & (pixels[:, 1] < camera.height)
        )
        in_frame = inside.sum() / len(samples)
        if in_frame < 0.25:
            continue
        centre = np.asarray(image.projection_center())
        to_camera = centre - box.centre
        distance = float(np.linalg.norm(to_camera))
        facing = abs(float(to_camera @ normal)) / max(distance, 1e-12)
        if facing < 0.15:
            continue  # sees the surface edge-on: no detail
        px = pixels[inside]
        lo, hi = px.min(axis=0), px.max(axis=0)
        size = (hi - lo) * (1 + 2 * CROP_MARGIN)
        crop_mp = float(min(size[0], camera.width) * min(size[1], camera.height)) / 1e6
        resolution = camera.mean_focal_length() / max(distance, 1e-12)
        plans.append(ViewPlan(image.name, in_frame * facing * resolution, float(in_frame), crop_mp))
    plans.sort(key=lambda p: -p.score)
    return RefinePlan(plans[:max_views], len(plans))


def _f(value) -> str:
    return f"{float(value):.17g}"


def _crop_workspace(work: Path, box: RefineBox) -> int:
    """Crop each undistorted photo to the box's footprint and give it its
    own PINHOLE camera; drop 3D points far from the box (tighter depth
    ranges for patch-match). Returns the total cropped pixels."""
    import pycolmap
    from PIL import Image

    sparse = work / "sparse"
    rec = pycolmap.Reconstruction(str(sparse))
    corners = box.corners()
    lines_cam, lines_img = [], []
    total = 0
    used: set[int] = set()
    for image_id, image in sorted(rec.images.items()):
        path = work / "images" / image.name
        if not path.is_file():
            continue  # the model lists every photo; only the chosen ones were undistorted
        used.add(image_id)
        camera = image.camera
        fx, fy, cx, cy = (
            camera.params[:4]
            if camera.model_name == "PINHOLE"
            else (
                camera.focal_length_x,
                camera.focal_length_y,
                camera.principal_point_x,
                camera.principal_point_y,
            )
        )
        cam_from_world = image.cam_from_world().matrix()
        cam = corners @ cam_from_world[:, :3].T + cam_from_world[:, 3]
        cam = cam[cam[:, 2] > 1e-9]
        w, h = camera.width, camera.height
        if len(cam):
            px = np.c_[fx * cam[:, 0] / cam[:, 2] + cx, fy * cam[:, 1] / cam[:, 2] + cy]
            lo, hi = px.min(axis=0), px.max(axis=0)
            pad = (hi - lo) * CROP_MARGIN
            x0, y0 = (int(max(np.floor(v), 0)) for v in lo - pad)
            x1, y1 = int(min(np.ceil(hi[0] + pad[0]), w)), int(min(np.ceil(hi[1] + pad[1]), h))
        else:
            x0, y0, x1, y1 = 0, 0, w, h
        if x1 - x0 < MIN_CROP_PX or y1 - y0 < MIN_CROP_PX:
            x0, y0, x1, y1 = 0, 0, w, h
        with Image.open(path) as picture:
            cropped = picture.crop((x0, y0, x1, y1))
            cropped.load()
        cropped.save(path, quality=97) if path.suffix.lower() in (
            ".jpg",
            ".jpeg",
        ) else cropped.save(path)
        total += (x1 - x0) * (y1 - y0)
        lines_cam.append(
            f"{image_id} PINHOLE {x1 - x0} {y1 - y0} {_f(fx)} {_f(fy)} {_f(cx - x0)} {_f(cy - y0)}"
        )
        pose = image.cam_from_world()
        q = pose.rotation.quat  # x y z w
        t = pose.translation
        points = []
        for p in image.points2D:
            pid = p.point3D_id if p.has_point3D() else -1
            points.append(f"{_f(p.xy[0] - x0)} {_f(p.xy[1] - y0)} {pid}")
        lines_img.append(
            f"{image_id} {_f(q[3])} {_f(q[0])} {_f(q[1])} {_f(q[2])} {_f(t[0])} {_f(t[1])} {_f(t[2])} {image_id} {image.name}"
        )
        lines_img.append(" ".join(points))

    # Points well around the box only: they set each photo's depth range.
    near = RefineBox(box.centre, box.axes, box.half * np.array([1.5, 1.5, 4.0]))
    lines_pts = []
    for pid, point in rec.points3D.items():
        if not near.contains(point.xyz[None, :])[0]:
            continue
        elements = [e for e in point.track.elements if e.image_id in used]
        if len(elements) < 2:
            continue
        track = " ".join(f"{e.image_id} {e.point2D_idx}" for e in elements)
        c = point.color
        lines_pts.append(
            f"{pid} {_f(point.xyz[0])} {_f(point.xyz[1])} {_f(point.xyz[2])} {c[0]} {c[1]} {c[2]} {_f(point.error)} {track}"
        )
    # Observations of the dropped points must not reference them.
    keep = {int(line.split(" ", 1)[0]) for line in lines_pts}
    for i in range(1, len(lines_img), 2):
        fields = lines_img[i].split()
        for j in range(2, len(fields), 3):
            if int(fields[j]) not in keep:
                fields[j] = "-1"
        lines_img[i] = " ".join(fields)

    text = work / "sparse_text"
    shutil.rmtree(text, ignore_errors=True)
    text.mkdir()
    (text / "cameras.txt").write_text("\n".join(lines_cam) + "\n")
    (text / "images.txt").write_text("\n".join(lines_img) + "\n")
    (text / "points3D.txt").write_text("\n".join(lines_pts) + "\n")
    cropped_rec = pycolmap.Reconstruction(str(text))
    shutil.rmtree(sparse)
    sparse.mkdir()
    cropped_rec.write(str(sparse))
    shutil.rmtree(text, ignore_errors=True)
    return total


def _use_originals(
    model_dir: Path, view_names: list[str], originals: dict[str, Path], work: Path
) -> tuple[Path, Path]:
    """The alignment ran on reduced copies: stage the original photos
    under the model's names and scale its cameras up to them, so stereo
    gets every original pixel. Returns (model dir, image dir)."""
    import pycolmap
    from PIL import Image

    rec = pycolmap.Reconstruction(str(model_dir))
    images = work / "originals"
    images.mkdir(parents=True)
    by_name = {image.name: image for image in rec.images.values()}
    scaled: set[int] = set()
    for name in view_names:
        image, source = by_name.get(name), originals.get(name)
        if image is None or source is None or not source.is_file():
            raise ValueError(f"Original photo for {name} not found")
        link_or_copy(images / name, source.resolve())
        if image.camera_id in scaled:
            continue
        camera = rec.cameras[image.camera_id]
        with Image.open(source) as picture:
            width, height = picture.size
        if abs(width / height - camera.width / camera.height) > 0.01:
            raise ValueError(f"{name}: the original's shape differs from the aligned copy")
        camera.rescale(width, height)
        scaled.add(image.camera_id)
    model = work / "model_original"
    model.mkdir()
    rec.write(str(model))
    return model, images


@dataclass
class RefineResult:
    cloud: SparsePointCloud  # the whole dense cloud with the area replaced
    work_dir: Path
    removed: int
    added: int
    views: int
    patch_match_seconds: float = 0.0
    names: list[str] = field(default_factory=list)


def _flatten(xyz: np.ndarray, box: RefineBox, spacing: float, strength: float) -> np.ndarray:
    """Pull points close to the plane part of the way onto it (noise
    across a flat wall), leaving real relief (farther away) alone."""
    local = box.local(xyz)
    d = local[:, 2]
    near = np.abs(d) < 3 * spacing
    local[near, 2] *= 1 - strength
    return box.centre + local @ box.axes


def refine_area(
    dense_cloud: SparsePointCloud,
    box: RefineBox,
    model_dir: Path,
    image_dir: Path,
    work_dir: Path,
    view_names: list[str],
    neighbours: int,
    spacing: float,
    flatten: float = 0.0,
    originals: dict[str, Path] | None = None,
    max_image_size: int = -1,
    progress: Callable[[str], None] | None = None,
    cancel_token: CancelToken | None = None,
) -> RefineResult:
    say = progress or (lambda _m: None)
    if not mvs.is_available():
        raise EngineNotAvailableError(
            "Refining needs a CUDA-enabled pycolmap build (see Build Dense Cloud)."
        )
    import pycolmap

    if len(view_names) < 2:
        raise ValueError("Fewer than two photos see this area well enough to refine it.")
    shutil.rmtree(work_dir, ignore_errors=True)
    work_dir.parent.mkdir(parents=True, exist_ok=True)
    staging = work_dir.parent / f"{work_dir.name}_staging"
    shutil.rmtree(staging, ignore_errors=True)
    if originals:
        say("Using the original photos (scaling the cameras up from the aligned copies)…")
        model_dir, image_dir = _use_originals(model_dir, view_names, originals, staging)

    say(f"Undistorting the {len(view_names)} best photos at full resolution…")
    options = pycolmap.UndistortCameraOptions()
    options.max_image_size = -1
    pycolmap.undistort_images(
        output_path=work_dir,
        input_path=model_dir,
        image_path=image_dir,
        image_names=view_names,
        num_patch_match_src_images=neighbours,
        undistort_options=options,
        cancellation_token=colmap_token(cancel_token),
    )
    check(cancel_token)

    say("Cropping each photo to the area…")
    pixels = _crop_workspace(work_dir, box)
    say(
        f"Cropped to {pixels / 1e6:.1f} MP in total ({pixels / 1e6 / len(view_names):.1f} MP per photo)"
    )
    check(cancel_token)

    say(
        f"Running patch-match stereo on the GPU for {len(view_names)} photos ("
        f"{'full resolution' if max_image_size <= 0 else f'up to {max_image_size}px'}, "
        f"{neighbours} neighbour photos, {ITERATIONS} iterations, geometric refinement on)…"
    )
    pm = pycolmap.PatchMatchOptions()
    pm.max_image_size = max_image_size
    pm.geom_consistency = True
    pm.num_iterations = ITERATIONS
    start = time.monotonic()
    pycolmap.patch_match_stereo(work_dir, options=pm, cancellation_token=colmap_token(cancel_token))
    check(cancel_token)
    seconds = time.monotonic() - start
    say(f"Patch-match done ({seconds:.0f}s).")

    say("Fusing the depth maps inside the area…")
    fusion = pycolmap.StereoFusionOptions()
    fusion.max_image_size = max_image_size
    fusion.min_num_pixels = 3
    lo, hi = box.aabb()
    fusion.bounding_box = (lo.astype(np.float32), hi.astype(np.float32))
    fused = work_dir / "fused.ply"
    pycolmap.stereo_fusion(
        fused,
        work_dir,
        input_type="geometric",
        options=fusion,
        output_type="PLY",
        cancellation_token=colmap_token(cancel_token),
    )
    check(cancel_token)
    mvs._remove_depth_maps(work_dir)
    shutil.rmtree(work_dir / "images", ignore_errors=True)  # crops: only needed for stereo
    shutil.rmtree(staging, ignore_errors=True)

    new = mvs.read_ply_points(fused)
    new = new.subset(box.contains(new.xyz))
    if len(new) == 0:
        raise ValueError("Patch-match found no points in this area (too few photos see it well).")
    if flatten > 0:
        new.xyz = _flatten(new.xyz, box, spacing, flatten)

    merged, replaced, kept_old = merge_area(dense_cloud, new, box, spacing)
    say(
        f"Area refined: {replaced:,} points replaced by {len(new):,} "
        f"({len(new) / max(replaced, 1):.1f}x denser); {kept_old:,} old points kept where the "
        "refinement found nothing (textureless or hidden spots)"
    )
    return RefineResult(merged, work_dir, replaced, len(new), len(view_names), seconds, view_names)


def merge_area(
    old: SparsePointCloud, new: SparsePointCloud, box: RefineBox, spacing: float
) -> tuple[SparsePointCloud, int, int]:
    """Put the refined points in place of the old ones — but only where
    the refinement covers: old points in a gap of the new cloud (plain
    plaster, a hidden corner) stay, so refining never opens holes.
    Returns (merged cloud, old points replaced, old points kept in the box)."""
    inside = np.flatnonzero(box.contains(old.xyz))
    voxel = max(spacing * 3.0, 1e-9)
    origin = box.centre - box.half.max() - voxel

    def keys(xyz: np.ndarray) -> np.ndarray:
        cell = np.floor((xyz - origin) / voxel).astype(np.int64)
        return (cell[:, 0] * 73856093) ^ (cell[:, 1] * 19349663) ^ (cell[:, 2] * 83492791)

    covered = np.isin(keys(old.xyz[inside]), np.unique(keys(new.xyz)))
    drop = np.zeros(len(old), dtype=bool)
    drop[inside[covered]] = True
    return _concat(old.subset(~drop), new), int(covered.sum()), int((~covered).sum())


def _concat(a: SparsePointCloud, b: SparsePointCloud) -> SparsePointCloud:
    def cat(x, y):
        if x is None or y is None:
            return None
        return np.concatenate([np.asarray(x), np.asarray(y).astype(np.asarray(x).dtype)])

    return SparsePointCloud(
        xyz=cat(a.xyz, b.xyz),
        rgb=cat(a.rgb, b.rgb),
        normals=cat(a.normals, b.normals),
        ids=None,
    )
