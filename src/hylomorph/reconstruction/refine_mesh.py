"""Refine Mesh: move each vertex along its normal to where the photos
agree best (photo-consistency), as Meshroom's and OpenMVS's mesh
refinement does.

A surface from the dense cloud is only as good as the depth maps it was
fused from, then smoothed and decimated: edges round off, flat faces
wobble. The photos hold the detail. For every vertex:

1. **Views**: the photos that see it (in front, inside the image, not
   hidden by the mesh itself: a ray cast from the camera hits the vertex
   first), ranked by how squarely they see it; the best is the
   reference, the next few the neighbours.
2. **Search**: a small patch on the vertex's tangent plane is moved
   along the normal in steps; at each step it is projected into the
   reference and the neighbours and compared (normalised cross
   correlation of the grey values, which ignores exposure). The best
   step, refined between its neighbours (a parabola), is where the
   photos agree.
3. **Regularise**: displacements with a poor or ambiguous score are not
   trusted; the field is smoothed over the mesh (each vertex towards its
   neighbours' mean, weighted by confidence) so one bad match cannot
   pull a spike. The mesh is moved and lightly smoothed (Taubin).

Two rounds: a wide search, then a narrower one around the new surface.
"""

from __future__ import annotations

import time
import warnings
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from hylomorph.engines.cancel import CancelToken, check

#: Longest image side used (bigger photos are scaled down: speed, memory).
MAX_IMAGE_SIZE = 2400
#: Neighbour views compared with the reference.
NEIGHBOURS = 3
#: Patch: PATCH x PATCH samples on the tangent plane.
PATCH = 5
#: Steps searched along the normal (odd: 0 in the middle).
STEPS = 11
#: A displacement is trusted when its NCC is at least this.
MIN_NCC = 0.5
#: Vertices per batch (memory).
BATCH = 20_000
#: Patch samples this many reference-view pixels apart.
SAMPLE_PIXELS = 1.5
#: Edges seen over more pixels than this are subdivided first (the photos
#: hold detail between the vertices that a coarse mesh cannot follow).
MAX_EDGE_PIXELS = 6.0
#: Subdivision stops at this many faces.
MAX_FACES = 1_500_000


@dataclass
class RefineSettings:
    rounds: int = 2
    #: Search half-width, in mean edge lengths (first round; halves after).
    search: float = 1.5
    smoothing: int = 3  # regularisation passes over the displacement field


@dataclass
class RefineResult:
    mesh_path: Path
    vertices: int
    moved: float  # share of vertices moved
    mean_ncc_before: float
    mean_ncc_after: float


class _Views:
    """Grey images and cameras of the aligned photos, scaled down."""

    def __init__(self, model_dir: Path, image_dir: Path, report):
        import pycolmap
        from PIL import Image as PILImage

        rec = pycolmap.Reconstruction(model_dir)
        self.names, self.images, self.cams, self.Rt, self.centres = [], [], [], [], []
        for image_id in sorted(rec.images):
            img = rec.images[image_id]
            path = Path(image_dir) / img.name
            if not path.exists():
                continue
            cam = (
                pycolmap.Camera(img.camera.todict())
                if hasattr(img.camera, "todict")
                else img.camera
            )
            with PILImage.open(path) as pil:
                grey = pil.convert("L")
                scale = min(1.0, MAX_IMAGE_SIZE / max(grey.size))
                if scale < 1.0:
                    grey = grey.resize(
                        (round(grey.size[0] * scale), round(grey.size[1] * scale)),
                        PILImage.Resampling.BILINEAR,
                    )
                    cam.rescale(scale)
                self.images.append(np.asarray(grey, dtype=np.float32))
            self.names.append(img.name)
            self.cams.append(cam)
            self.Rt.append(img.cam_from_world().matrix())
            self.centres.append(np.asarray(img.projection_center()))
            if len(self.names) % 25 == 0:
                report(f"Loading photos: {len(self.names)}…")
        self.centres = np.array(self.centres)

    def project(self, k: int, points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Pixel coordinates (n, 2) and depth (n,) of world points in view k."""
        rt = self.Rt[k]
        pc = points @ rt[:, :3].T + rt[:, 3]
        depth = pc[:, 2]
        xy = np.full((len(points), 2), -1.0)
        front = depth > 1e-9
        if front.any():
            xy[front] = self.cams[k].img_from_cam(pc[front])
        return xy, depth

    def sample(self, k: int, xy: np.ndarray) -> np.ndarray:
        """Bilinear grey values at (n, 2) pixel positions (NaN outside)."""
        img = self.images[k]
        h, w = img.shape
        x, y = xy[:, 0] - 0.5, xy[:, 1] - 0.5
        inside = (x >= 0) & (y >= 0) & (x < w - 1) & (y < h - 1)
        out = np.full(len(xy), np.nan, dtype=np.float32)
        x, y = x[inside], y[inside]
        x0, y0 = np.floor(x).astype(np.int64), np.floor(y).astype(np.int64)
        fx, fy = x - x0, y - y0
        out[inside] = (img[y0, x0] * (1 - fx) + img[y0, x0 + 1] * fx) * (1 - fy) + (
            img[y0 + 1, x0] * (1 - fx) + img[y0 + 1, x0 + 1] * fx
        ) * fy
        return out


def _ncc(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Row-wise normalised cross correlation of (..., m) patches."""
    a = a - a.mean(axis=-1, keepdims=True)
    b = b - b.mean(axis=-1, keepdims=True)
    den = np.sqrt((a * a).sum(-1) * (b * b).sum(-1))
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(den > 1e-6, (a * b).sum(-1) / den, np.nan)


def _choose_views(views: _Views, verts: np.ndarray, normals: np.ndarray, scene) -> np.ndarray:
    """(n, 1 + NEIGHBOURS) view indices per vertex, best first; -1 none."""
    import open3d as o3d

    n = len(verts)
    score = np.full((n, len(views.names)), -np.inf, dtype=np.float32)
    for k in range(len(views.names)):
        xy, depth = views.project(k, verts)
        h, w = views.images[k].shape
        inside = (
            (depth > 0)
            & (xy[:, 0] >= 2)
            & (xy[:, 1] >= 2)
            & (xy[:, 0] < w - 2)
            & (xy[:, 1] < h - 2)
        )
        to_cam = views.centres[k] - verts
        dist = np.linalg.norm(to_cam, axis=1)
        cos = np.einsum("ij,ij->i", normals, to_cam) / np.maximum(dist, 1e-12)
        ok = inside & (cos > 0.2)
        if not ok.any():
            continue
        idx = np.flatnonzero(ok)
        # not hidden: a ray from the camera hits the mesh at the vertex
        dirs = -to_cam[idx] / dist[idx, None]
        rays = np.c_[np.repeat(views.centres[k][None], len(idx), 0), dirs].astype(np.float32)
        hit = scene.cast_rays(o3d.core.Tensor(rays))["t_hit"].numpy()
        seen = hit > dist[idx] * (1 - 1e-3) - 1e-6
        idx = idx[seen]
        score[idx, k] = cos[idx] / np.maximum(dist[idx], 1e-12) ** 0.5
    order = np.argsort(-score, axis=1)[:, : 1 + NEIGHBOURS]
    best = np.take_along_axis(score, order, axis=1)
    order[~np.isfinite(best)] = -1
    return order


def _footprint(views: _Views, verts: np.ndarray, chosen: np.ndarray) -> np.ndarray:
    """Size of one pixel of each vertex's reference view, at the vertex."""
    out = np.full(len(verts), np.nan)
    for k in np.unique(chosen[:, 0]):
        if k < 0:
            continue
        rows = np.flatnonzero(chosen[:, 0] == k)
        _, depth = views.project(int(k), verts[rows])
        out[rows] = depth / views.cams[int(k)].mean_focal_length()
    return out


def _tangent_grid(normals: np.ndarray, spacing: np.ndarray | float) -> np.ndarray:
    """(n, PATCH*PATCH, 3) offsets on each vertex's tangent plane."""
    helper = np.where(
        np.abs(normals[:, :1]) < 0.9, np.array([[1.0, 0, 0]]), np.array([[0, 1.0, 0]])
    )
    u = np.cross(normals, helper)
    u /= np.linalg.norm(u, axis=1, keepdims=True)
    v = np.cross(normals, u)
    r = np.arange(PATCH) - PATCH // 2
    gu, gv = np.meshgrid(r, r)
    step = np.broadcast_to(np.asarray(spacing, dtype=np.float64), (len(normals),))[:, None, None]
    return step * (gu.reshape(1, -1, 1) * u[:, None, :] + gv.reshape(1, -1, 1) * v[:, None, :])


def _scores(views: _Views, centres: np.ndarray, grid: np.ndarray, chosen: np.ndarray) -> np.ndarray:
    """Mean NCC (n,) of patches at `centres` between the reference and the
    neighbour views (NaN where it cannot be measured)."""
    n, m = len(centres), grid.shape[1]
    pts = (centres[:, None, :] + grid).reshape(-1, 3)
    patches = np.full((1 + NEIGHBOURS, n, m), np.nan, dtype=np.float32)
    for slot in range(1 + NEIGHBOURS):
        for k in np.unique(chosen[:, slot]):
            if k < 0:
                continue
            rows = np.flatnonzero(chosen[:, slot] == k)
            sel = (rows[:, None] * m + np.arange(m)).ravel()
            xy, _ = views.project(int(k), pts[sel])
            patches[slot, rows] = views.sample(int(k), xy).reshape(len(rows), m)
    ncc = np.stack([_ncc(patches[0], patches[s]) for s in range(1, 1 + NEIGHBOURS)])
    return np.nanmean(ncc, axis=0)


def refine(
    mesh_path: Path,
    model_dir: Path,
    image_dir: Path,
    output_path: Path,
    settings: RefineSettings | None = None,
    progress: Callable[[str], None] | None = None,
    cancel_token: CancelToken | None = None,
    views=None,
) -> RefineResult:
    """Refine the model at `mesh_path` with the photos of the alignment in
    `model_dir` (photos in `image_dir`); `views` stands in for them in tests."""
    import open3d as o3d

    say = progress or (lambda _m: None)
    s = settings or RefineSettings()
    started = time.monotonic()
    mesh = o3d.io.read_triangle_mesh(str(mesh_path))
    if len(mesh.triangles) == 0:
        raise ValueError("The model has no faces")
    if views is None:
        say("Loading the aligned photos…")
        views = _Views(Path(model_dir), Path(image_dir), say)
    if len(views.names) < 2:
        raise ValueError("Refining needs at least two aligned photos on disk")
    tri = np.asarray(mesh.triangles)
    edges = np.r_[tri[:, [0, 1]], tri[:, [1, 2]], tri[:, [2, 0]]]
    edges = np.unique(np.sort(edges, axis=1), axis=0)
    # subdivide while edges cover many pixels
    for _ in range(3):
        mesh.compute_vertex_normals()
        verts = np.asarray(mesh.vertices)
        scene = o3d.t.geometry.RaycastingScene()
        scene.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(mesh))
        chosen = _choose_views(views, verts, np.asarray(mesh.vertex_normals), scene)
        pixel = np.nanmedian(_footprint(views, verts, chosen))
        edge = float(np.linalg.norm(verts[edges[:, 0]] - verts[edges[:, 1]], axis=1).mean())
        if (
            not np.isfinite(pixel)
            or edge / pixel <= MAX_EDGE_PIXELS
            or 4 * len(mesh.triangles) > MAX_FACES
        ):
            break
        say(f"Edges cover ~{edge / pixel:.0f} pixels: subdividing {len(mesh.triangles):,} faces…")
        mesh = mesh.subdivide_midpoint(number_of_iterations=1)
        tri = np.asarray(mesh.triangles)
        edges = np.unique(
            np.sort(np.r_[tri[:, [0, 1]], tri[:, [1, 2]], tri[:, [2, 0]]], axis=1), axis=0
        )
    first_ncc = last_ncc = float("nan")
    moved_any = np.zeros(len(mesh.vertices), bool)
    for round_no in range(s.rounds):
        check(cancel_token)
        mesh.compute_vertex_normals()
        verts = np.asarray(mesh.vertices).copy()
        normals = np.asarray(mesh.vertex_normals).copy()
        mean_edge = float(np.linalg.norm(verts[edges[:, 0]] - verts[edges[:, 1]], axis=1).mean())
        half = s.search * mean_edge / (2**round_no)
        offsets = np.linspace(-half, half, STEPS)
        scene = o3d.t.geometry.RaycastingScene()
        scene.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(mesh))
        say(f"Round {round_no + 1}/{s.rounds}: choosing the photos for {len(verts):,} vertices…")
        chosen = _choose_views(views, verts, normals, scene)
        usable = (chosen[:, 0] >= 0) & (chosen[:, 1] >= 0)
        displacement = np.zeros(len(verts))
        confidence = np.zeros(len(verts))
        score_now = np.full(len(verts), np.nan)
        idx_all = np.flatnonzero(usable)
        for b0 in range(0, len(idx_all), BATCH):
            check(cancel_token)
            idx = idx_all[b0 : b0 + BATCH]
            pixel = _footprint(views, verts[idx], chosen[idx])
            grid = _tangent_grid(
                normals[idx], np.nan_to_num(pixel * SAMPLE_PIXELS, nan=mean_edge / 2)
            )
            with warnings.catch_warnings():
                warnings.simplefilter(
                    "ignore", RuntimeWarning
                )  # all-NaN rows: not measurable, handled below
                table = np.stack(
                    [
                        _scores(views, verts[idx] + t * normals[idx], grid, chosen[idx])
                        for t in offsets
                    ],
                    axis=1,
                )
                spread = np.nanstd(table, axis=1)
            score_now[idx] = table[:, STEPS // 2]
            filled = np.where(np.isnan(table), -np.inf, table)
            best = np.argmax(filled, axis=1)
            peak = filled[np.arange(len(idx)), best]
            # sub-step: a parabola through the best step and its neighbours
            left = filled[np.arange(len(idx)), np.maximum(best - 1, 0)]
            right = filled[np.arange(len(idx)), np.minimum(best + 1, STEPS - 1)]
            den = left - 2 * peak + right
            with np.errstate(invalid="ignore", divide="ignore"):
                frac = np.where(
                    (best > 0) & (best < STEPS - 1) & np.isfinite(den) & (den < 0),
                    0.5 * (left - right) / den,
                    0.0,
                )
            step = offsets[1] - offsets[0]
            shift = offsets[best] + np.clip(frac, -0.5, 0.5) * step
            trusted = np.isfinite(peak) & (peak >= MIN_NCC) & (spread > 0.02)
            displacement[idx[trusted]] = shift[trusted]
            confidence[idx[trusted]] = peak[trusted]
            say(
                f"Round {round_no + 1}: {min(b0 + BATCH, len(idx_all)):,}/{len(idx_all):,} vertices "
                f"({time.monotonic() - started:.0f}s)…"
            )
        if round_no == 0:
            first_ncc = (
                float(np.nanmean(score_now)) if np.isfinite(score_now).any() else float("nan")
            )
        # regularise: confidence-weighted neighbour mean
        adjacency_i = np.r_[edges[:, 0], edges[:, 1]]
        adjacency_j = np.r_[edges[:, 1], edges[:, 0]]
        for _ in range(s.smoothing):
            wsum = (
                np.bincount(adjacency_i, weights=confidence[adjacency_j], minlength=len(verts))
                + confidence
            )
            dsum = (
                np.bincount(
                    adjacency_i,
                    weights=(confidence * displacement)[adjacency_j],
                    minlength=len(verts),
                )
                + confidence * displacement
            )
            with np.errstate(invalid="ignore", divide="ignore"):
                displacement = np.where(wsum > 0, dsum / wsum, 0.0)
            confidence = np.maximum(
                confidence,
                np.bincount(adjacency_i, weights=confidence[adjacency_j], minlength=len(verts))
                / np.maximum(np.bincount(adjacency_i, minlength=len(verts)), 1)
                * 0.5,
            )
        moved = np.abs(displacement) > 1e-12
        moved_any |= moved
        mesh.vertices = o3d.utility.Vector3dVector(verts + displacement[:, None] * normals)
        mesh = mesh.filter_smooth_taubin(number_of_iterations=1)
        say(
            f"Round {round_no + 1}: {moved.mean() * 100:.0f}% of the vertices moved "
            f"(mean {np.abs(displacement[moved]).mean() if moved.any() else 0:.4g})."
        )

    # how well the photos agree on the final surface
    mesh.compute_vertex_normals()
    verts, normals = np.asarray(mesh.vertices), np.asarray(mesh.vertex_normals)
    scene = o3d.t.geometry.RaycastingScene()
    scene.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(mesh))
    chosen = _choose_views(views, verts, normals, scene)
    sample = np.flatnonzero((chosen[:, 0] >= 0) & (chosen[:, 1] >= 0))
    sample = sample[:: max(1, len(sample) // 50_000)]
    if len(sample):
        pixel = _footprint(views, verts[sample], chosen[sample])
        grid = _tangent_grid(
            normals[sample], np.nan_to_num(pixel * SAMPLE_PIXELS, nan=mean_edge / 2)
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            last = _scores(views, verts[sample], grid, chosen[sample])
        last_ncc = float(np.nanmean(last))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    o3d.io.write_triangle_mesh(str(output_path), mesh)
    say(
        f"Done: photo agreement (NCC) {first_ncc:.3f} → {last_ncc:.3f} "
        f"({time.monotonic() - started:.0f}s)."
    )
    return RefineResult(output_path, len(verts), float(moved_any.mean()), first_ncc, last_ncc)


def refine_chunk(
    chunk,
    output_path: Path,
    progress: Callable[[str], None] | None = None,
    settings: RefineSettings | None = None,
    cancel_token: CancelToken | None = None,
):
    """Refine the chunk's model; the refined model becomes the chunk's."""
    from hylomorph.core.chunk import ReconstructionStatus
    from hylomorph.reconstruction.meshing import MeshResult

    if not chunk.mesh_path or not chunk.sparse_model_dir or not chunk.alignment_image_dir:
        raise ValueError("Refine Mesh needs an aligned chunk with a model")
    refine(
        Path(chunk.mesh_path),
        Path(chunk.sparse_model_dir),
        Path(chunk.alignment_image_dir),
        output_path,
        settings,
        progress,
        cancel_token,
    )
    import open3d as o3d

    mesh = o3d.io.read_triangle_mesh(str(output_path))
    chunk.mesh_status = ReconstructionStatus.BUILT
    chunk.mesh_vertex_count = len(mesh.vertices)
    chunk.mesh_face_count = len(mesh.triangles)
    chunk.mesh_path = str(output_path)
    return MeshResult(
        vertex_count=chunk.mesh_vertex_count,
        face_count=chunk.mesh_face_count,
        mesh_path=output_path,
    )
