"""Highlights taken out of the photos, using that they move.

A reflection is not painted on the surface: as the camera moves it slides
over it, while the surface's own colour stays where it is. Seen from
several photos, one point of the surface shows its own colour in most of
them and the reflection in a few. Dense stereo, which matches the look of
a point across photos, finds no agreement where the reflection is and
leaves a hole (metal, glass, varnish, wet stone).

1. Surface: a coarse mesh of the cloud (screened Poisson), which also
   spans the holes the reflections made.
2. Each photo is looked at on a coarse grid (ANALYSIS_SIZE): a ray per
   cell gives the point of the surface it sees and that photo's depth.
3. Neighbours: the photos that share most tie points with it, spread out
   (a reflection barely moves between two frames side by side).
4. Exposure: one gain per photo and channel, from the tie points' colours
   (a video's exposure drifts).
5. Each cell's point is looked up in the neighbours that see it (their
   depth tells what hides it); the median is the surface's own colour,
   and what the photo has above it, where it is clearly brighter, is the
   reflection.
6. The reflection layer, smoothed and brought to the photo's size, is
   taken from the full photo (linear light): its fine detail stays.

The photos written keep the names COLMAP knows them by, so dense stereo
and texturing can read them in place of the originals.
"""

from __future__ import annotations

import json
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from hylomorph.engines.cancel import CancelToken, check
from hylomorph.reconstruction import exposure

#: Longest side of the grid each photo is analysed on.
ANALYSIS_SIZE = 640
#: Neighbour photos looked at per photo.
NEIGHBOURS = 14
#: Shared tie points considered before spreading the neighbours out.
CANDIDATES = 48
#: A neighbour sees the same point if its depth agrees within this share.
DEPTH_TOLERANCE = 0.03
#: Views more grazing than this (cosine to the surface normal) are not used.
MIN_FACING = 0.15
#: A cell is a highlight where it is brighter than the surface's colour by
#: both this much (linear luminance) and this ratio.
MIN_EXCESS = 0.04
MIN_RATIO = 1.3
#: At least this many views (the photo included) to decide.
MIN_VIEWS = 4
#: The faint edge of a reflection that touches a clear one is taken too
#: down to this share of the thresholds above.
FAINT_SHARE = 0.25
#: Blur (grid cells) of the edge of what is taken away.
SOFT_SIGMA = 2.5
#: Poisson depth of the surface mesh.
SURFACE_DEPTH = 9
MANIFEST = "highlights.json"


@dataclass
class HighlightResult:
    output_dir: Path
    photos: int
    #: Share of each photo's analysed area taken as highlight (name -> 0..1).
    coverage: dict[str, float] = field(default_factory=dict)
    seconds: float = 0.0


def _luminance(rgb: np.ndarray) -> np.ndarray:
    return rgb @ np.array([0.2126, 0.7152, 0.0722], dtype=rgb.dtype)


def _grid_size(width: int, height: int, size: int = ANALYSIS_SIZE) -> tuple[int, int]:
    scale = min(1.0, size / max(width, height))
    return max(round(width * scale), 8), max(round(height * scale), 8)


def surface_mesh(
    xyz: np.ndarray,
    say: Callable[[str], None],
    normals: np.ndarray | None = None,
    depth: int = SURFACE_DEPTH,
):
    """A closed-ish coarse surface of the cloud: (vertices, triangles).
    Uses the cloud's normals (dense stereo gives them, facing the
    cameras); without them they are estimated. Poisson's least supported
    5% (far from any point) is cut away."""
    import open3d as o3d

    xyz = np.asarray(xyz, dtype=np.float64)
    if len(xyz) > 1_500_000:
        keep = np.random.default_rng(0).choice(len(xyz), 1_500_000, replace=False)
        xyz = xyz[keep]
        normals = normals[keep] if normals is not None else None
    cloud = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(xyz))
    if normals is not None and len(normals) == len(xyz):
        cloud.normals = o3d.utility.Vector3dVector(np.asarray(normals, dtype=np.float64))
    else:
        say(f"Surface for the photos to see: normals of {len(xyz):,} points…")
        extent = float(np.linalg.norm(np.ptp(xyz, axis=0)))
        cloud.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=extent / 100, max_nn=30))
        cloud.orient_normals_consistent_tangent_plane(12)
    say(f"Surface for the photos to see: Poisson on {len(xyz):,} points…")
    mesh, density = o3d.geometry.TriangleMesh.create_from_point_cloud_poisson(cloud, depth=depth)
    density = np.asarray(density)
    mesh.remove_vertices_by_mask(density < np.quantile(density, 0.05))
    return np.asarray(mesh.vertices, dtype=np.float32), np.asarray(mesh.triangles, dtype=np.uint32)


@dataclass
class _View:
    name: str
    image: object  # pycolmap.Image
    camera: object  # pycolmap.Camera
    pose: np.ndarray  # 3x4 cam_from_world
    centre: np.ndarray
    size: tuple[int, int]  # analysis grid (w, h)
    depth: np.ndarray | None = None  # (h, w) camera z of the surface, inf where none
    points: np.ndarray | None = None  # (h*w, 3) world point per cell (nan where none)
    normals: np.ndarray | None = None
    rgb: np.ndarray | None = None  # (h, w, 3) linear, exposure-corrected


def _cast(scene, view: _View) -> None:
    """Depth, world point and normal of the surface for each grid cell."""
    import open3d as o3d

    cam = view.camera
    gw, gh = view.size
    ys, xs = np.mgrid[0:gh, 0:gw]
    pix = np.stack(
        [(xs.ravel() + 0.5) * cam.width / gw, (ys.ravel() + 0.5) * cam.height / gh], axis=1
    )
    local = np.asarray(cam.cam_from_img(pix), dtype=np.float64)
    local = np.concatenate([local[:, :2], np.ones((len(local), 1))], axis=1)
    rot = view.pose[:, :3]
    world = local @ rot
    norm = np.linalg.norm(world, axis=1, keepdims=True)
    world /= norm
    rays = np.concatenate([np.broadcast_to(view.centre, world.shape), world], axis=1).astype(
        np.float32
    )
    hit = scene.cast_rays(o3d.core.Tensor(rays))
    t = hit["t_hit"].numpy().astype(np.float64)
    ok = np.isfinite(t)
    points = np.full((len(t), 3), np.nan)
    points[ok] = view.centre + world[ok] * t[ok, None]
    view.points = points
    view.normals = hit["primitive_normals"].numpy().astype(np.float64)
    depth = np.full(len(t), np.inf)
    depth[ok] = t[ok] / norm[ok, 0]  # along the ray -> along the optical axis
    view.depth = depth.reshape(gh, gw)


def _load(path: Path, size: tuple[int, int]) -> np.ndarray:
    from PIL import Image

    with Image.open(path) as im:
        return exposure.to_linear(
            np.asarray(im.convert("RGB").resize(size, Image.Resampling.BOX), dtype=np.float32)
            / 255.0
        )


def _neighbours(rec, views: dict[int, _View]) -> dict[int, list[int]]:
    """Per photo: NEIGHBOURS photos sharing many tie points with it, spread
    out (farthest-point picking on the camera centres)."""
    shared: dict[int, dict[int, int]] = {i: {} for i in views}
    for point in rec.points3D.values():
        ids = [el.image_id for el in point.track.elements if el.image_id in views]
        for a in ids:
            row = shared[a]
            for b in ids:
                if a != b:
                    row[b] = row.get(b, 0) + 1
    out = {}
    for image_id, row in shared.items():
        candidates = [b for b, _ in sorted(row.items(), key=lambda kv: -kv[1])[:CANDIDATES]]
        if len(candidates) <= NEIGHBOURS:
            out[image_id] = candidates
            continue
        centres = np.array([views[b].centre for b in candidates])
        chosen = [0]  # the one sharing most
        dist = np.linalg.norm(centres - centres[0], axis=1)
        dist = np.minimum(dist, np.linalg.norm(centres - views[image_id].centre, axis=1))
        while len(chosen) < NEIGHBOURS:
            nxt = int(np.argmax(dist))
            chosen.append(nxt)
            dist = np.minimum(dist, np.linalg.norm(centres - centres[nxt], axis=1))
        out[image_id] = [candidates[k] for k in chosen]
    return out


def _sample(view: _View, points: np.ndarray, normals: np.ndarray) -> np.ndarray:
    """Colour (linear, exposure-corrected) of each world point in `view`,
    nan where it does not see it (outside, hidden, grazing)."""
    out = np.full((len(points), 3), np.nan, dtype=np.float32)
    ok = np.isfinite(points[:, 0])
    if not ok.any():
        return out
    idx = np.flatnonzero(ok)
    cam = points[idx] @ view.pose[:, :3].T + view.pose[:, 3]
    front = cam[:, 2] > 1e-9
    idx, cam = idx[front], cam[front]
    if len(idx) == 0:
        return out
    px = np.asarray(view.camera.img_from_cam(cam), dtype=np.float64)
    gw, gh = view.size
    gx = px[:, 0] / view.camera.width * gw - 0.5
    gy = px[:, 1] / view.camera.height * gh - 0.5
    inside = (gx >= 0) & (gx <= gw - 1) & (gy >= 0) & (gy <= gh - 1)
    idx, cam, gx, gy = idx[inside], cam[inside], gx[inside], gy[inside]
    near = view.depth[np.rint(gy).astype(int), np.rint(gx).astype(int)]
    seen = cam[:, 2] <= near * (1 + DEPTH_TOLERANCE)
    ray = view.centre - points[idx]
    facing = np.abs((ray * normals[idx]).sum(axis=1)) / np.maximum(
        np.linalg.norm(ray, axis=1), 1e-12
    )
    seen &= facing > MIN_FACING
    idx, gx, gy = idx[seen], gx[seen], gy[seen]
    x0, y0 = np.floor(gx).astype(int), np.floor(gy).astype(int)
    x1, y1 = np.minimum(x0 + 1, gw - 1), np.minimum(y0 + 1, gh - 1)
    fx, fy = (gx - x0)[:, None], (gy - y0)[:, None]
    rgb = view.rgb
    out[idx] = (
        rgb[y0, x0] * (1 - fx) * (1 - fy)
        + rgb[y0, x1] * fx * (1 - fy)
        + rgb[y1, x0] * (1 - fx) * fy
        + rgb[y1, x1] * fx * fy
    )
    return out


def highlight_layer(
    own: np.ndarray, others: np.ndarray, shape: tuple[int, int] | None = None
) -> tuple[np.ndarray, np.ndarray]:
    """From a photo's cells (n, 3) and the same points seen by its
    neighbours (k, n, 3; nan where unseen): the reflection to take away
    (n, 3, linear) and where there is one (n, bool).

    The photo is first brought to its neighbours' overall brightness (the
    median ratio over the cells they all see): what is left over the whole
    photo is exposure, not a reflection. With the grid's `shape` (h, w), a
    cell counts only if its 3x3 neighbourhood is brighter than the
    surface's brightest cell there: edges and grain the photos do not line
    up on to a fraction of a cell are not taken for reflections."""
    from scipy.ndimage import gaussian_filter, label, maximum_filter, minimum_filter

    stack = np.concatenate([own[None], others], axis=0)
    views = np.isfinite(stack[:, :, 0]).sum(axis=0)
    with np.errstate(all="ignore"):
        surface = np.nanmedian(stack, axis=0)
    valid = (views >= MIN_VIEWS) & np.isfinite(surface[:, 0])
    gain = np.ones(3, dtype=np.float32)
    if valid.sum() >= 50:
        with np.errstate(all="ignore"):
            gain = np.nanmedian(own[valid] / np.maximum(surface[valid], 1e-4), axis=0).astype(
                np.float32
            )
        gain = np.clip(np.nan_to_num(gain, nan=1.0), 0.25, 4.0)
    surface = np.where(valid[:, None], surface * gain, np.nan)
    lit = _luminance(own)
    under = np.nan_to_num(_luminance(surface), nan=np.inf)
    if shape is not None:
        lit = minimum_filter(lit.reshape(shape), size=3).ravel()
        under = maximum_filter(np.where(np.isinf(under), 0.0, under).reshape(shape), size=3).ravel()
        under = np.where(valid, under, np.inf)
    excess = lit - under
    ratio = lit / np.maximum(under, 1e-4)
    mask = valid & (excess > MIN_EXCESS) & (ratio > MIN_RATIO)
    diff = np.where(valid[:, None], own - np.nan_to_num(surface), 0.0)
    if shape is None:
        layer = np.where(mask[:, None], np.clip(diff, 0.0, None), 0.0)
        return layer.astype(np.float32), mask
    # A sheen fades out gradually: the layer is the smoothed difference
    # weighed by a blurred mask, so no edge of the mask shows in the photo.
    # Hysteresis: the faint tail of a sheen, touching a clear one, goes too.
    h, w = shape
    faint = (
        valid & (excess > MIN_EXCESS * FAINT_SHARE) & (ratio > 1 + (MIN_RATIO - 1) * FAINT_SHARE)
    )
    labels, _ = label(faint.reshape(h, w) | mask.reshape(h, w))
    keep = np.unique(labels.ravel()[mask])
    region = np.isin(labels, keep[keep > 0])
    weight = np.clip(
        gaussian_filter(maximum_filter(region.astype(np.float32), size=5), SOFT_SIGMA) * 1.5,
        0.0,
        1.0,
    )
    have = gaussian_filter(valid.reshape(h, w).astype(np.float32), 1.0)
    smooth = np.stack([gaussian_filter(diff[:, c].reshape(h, w), 1.0) for c in range(3)], axis=-1)
    smooth /= np.maximum(have, 1e-3)[..., None]
    layer = np.clip(smooth, 0.0, None) * weight[..., None]
    return layer.reshape(-1, 3).astype(np.float32), mask


def remove_highlights(
    model_dir: Path,
    image_dir: Path,
    xyz: np.ndarray,
    output_dir: Path,
    normals: np.ndarray | None = None,
    progress: Callable[[str], None] | None = None,
    cancel_token: CancelToken | None = None,
    only: set[str] | None = None,
    jpeg_quality: int = 95,
) -> HighlightResult:
    """Write each aligned photo with its reflections taken out into
    `output_dir` (same file names as in `image_dir`), plus a grey mask of
    what was taken (`masks/<name>.png`) and highlights.json."""
    import open3d as o3d
    import pycolmap
    from PIL import Image

    say = progress or (lambda _m: None)
    start = time.monotonic()
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "masks").mkdir(exist_ok=True)

    vertices, triangles = surface_mesh(xyz, say, normals)
    check(cancel_token)
    scene = o3d.t.geometry.RaycastingScene()
    scene.add_triangles(o3d.core.Tensor(vertices), o3d.core.Tensor(triangles))

    rec = pycolmap.Reconstruction(str(model_dir))
    views: dict[int, _View] = {}
    for image_id, image in rec.images.items():
        if not image.has_pose or not (image_dir / image.name).is_file():
            continue
        cam = image.camera
        views[image_id] = _View(
            image.name,
            image,
            cam,
            image.cam_from_world().matrix(),
            np.asarray(image.projection_center(), dtype=np.float64),
            _grid_size(cam.width, cam.height),
        )
    if not views:
        raise ValueError("None of the aligned photos was found in " + str(image_dir))
    gains = exposure.photo_gains([v.image for v in views.values()], image_dir, say)
    check(cancel_token)
    for k, view in enumerate(views.values(), start=1):
        check(cancel_token)
        if k % 10 == 1:
            say(f"Where each photo sees the surface: {k}/{len(views)} photos")
        _cast(scene, view)
        view.rgb = _load(image_dir / view.name, view.size) / gains[view.image.image_id].astype(
            np.float32
        )
    neighbours = _neighbours(rec, views)

    result = HighlightResult(output_dir, 0)
    todo = [i for i, v in views.items() if only is None or v.name in only]
    for k, image_id in enumerate(todo, start=1):
        check(cancel_token)
        view = views[image_id]
        say(
            f"Taking the reflections out: {k}/{len(todo)} photos ({time.monotonic() - start:.0f}s elapsed)"
        )
        others = (
            np.stack([_sample(views[n], view.points, view.normals) for n in neighbours[image_id]])
            if neighbours[image_id]
            else np.full((0, len(view.points), 3), np.nan, np.float32)
        )
        own = view.rgb.reshape(-1, 3)
        layer, mask = highlight_layer(own, others, (view.size[1], view.size[0]))
        gw, gh = view.size
        soft = layer.reshape(gh, gw, 3)
        soft *= gains[image_id].astype(np.float32)  # back to the photo's own exposure
        result.coverage[view.name] = float(mask.mean())

        with Image.open(image_dir / view.name) as im:
            exif = im.info.get("exif")
            full = exposure.to_linear(np.asarray(im.convert("RGB"), dtype=np.float32) / 255.0)
        h, w = full.shape[:2]
        up = np.stack(
            [
                np.asarray(Image.fromarray(soft[..., c]).resize((w, h), Image.Resampling.BILINEAR))
                for c in range(3)
            ],
            axis=-1,
        )
        cleaned = (exposure.to_srgb(full - up) * 255.0 + 0.5).astype(np.uint8)
        target = output_dir / view.name
        target.parent.mkdir(parents=True, exist_ok=True)
        save = {"quality": jpeg_quality}
        if exif:
            save["exif"] = exif
        Image.fromarray(cleaned).save(target, **save)
        strength = np.clip(_luminance(soft) / 0.25, 0, 1)
        Image.fromarray((strength * 255).astype(np.uint8)).save(
            output_dir / "masks" / (Path(view.name).stem + ".png")
        )
        result.photos += 1

    result.seconds = time.monotonic() - start
    (output_dir / MANIFEST).write_text(
        json.dumps(
            {
                "model_dir": str(model_dir),
                "image_dir": str(image_dir),
                "photos": result.photos,
                "coverage": result.coverage,
                "seconds": result.seconds,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    say(
        f"Reflections taken out of {result.photos} photos "
        f"(mean {100 * np.mean(list(result.coverage.values()) or [0]):.1f}% of each) in {result.seconds:.0f}s."
    )
    return result
