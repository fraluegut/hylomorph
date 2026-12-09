"""Holes of the dense cloud filled where the surface is smooth.

Dense stereo finds depth by matching how a point looks across photos. A
surface that looks the same everywhere (painted metal, plaster, glass, a
plain sheet) gives nothing to match, and the cloud has a hole there even
though the surface around it is plainly continuous.

1. Surface: a smooth surface through the cloud (screened Poisson, which
   spans holes).
2. Candidates: points of that surface, spaced like the cloud, where the
   cloud is much thinner than it is around them (the HOLE_K-th nearest
   real point GAP_RATIO times farther than it usually is in the cloud;
   the k-th, so a few stray points inside a hole do not make it surface).
3. Holes: the candidates are joined into holes (touching ones belong
   together). A hole is kept if it is not too wide (MAX_GAP_POINTS
   spacings across its radius; wider ones are judged piece by piece)
   and, seen from points all over it, real
   points surround it on its plane on nearly every side (SECTORS_NEEDED
   of SECTORS): the inside of a hole, not the surface Poisson
   extrapolates past an open edge (which has real points on one side).
4. Not empty space: a candidate through which the photos see something
   farther away (an open doorway, a window, the sky between two walls)
   is dropped.
5. Colour: the median of the photos that see it, with nothing nearer in
   front, each first brought to the average exposure (reconstruction.
   exposure: a video's frames are not equally bright).

Off by default: it adds surface that was not measured. The points added
are written apart (filled.ply) as well, so they can be told from the
measured ones.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from hylomorph.engines.cancel import CancelToken, check
from hylomorph.reconstruction import exposure

#: Largest hole filled, in point spacings of the cloud (its radius).
MAX_GAP_POINTS = 150
#: A candidate is in a hole when its HOLE_K-th nearest real point is
#: GAP_RATIO times farther than it usually is on the measured surface.
HOLE_K = 8
GAP_RATIO = 3.0
#: Candidates are laid this many spacings apart (and join a hole within
#: JOIN of each other).
CANDIDATE_STEP = 1.5
JOIN = 2.5
#: Points of a hole it is checked from, and the share that must be surrounded.
PROBES = 24
PROBES_NEEDED = 0.85
#: Around a candidate, on its plane: sectors that must hold real points.
SECTORS = 12
SECTORS_NEEDED = 10
#: Views that see through a candidate (to something at least this share
#: farther) before it is taken as empty space.
SEE_THROUGH = 0.05
#: Grid each photo is looked at on (longest side).
GRID = 480
#: Photos used per candidate for its colour.
COLOUR_VIEWS = 6
POISSON_DEPTH = 10


@dataclass
class FillResult:
    xyz: np.ndarray
    rgb: np.ndarray
    normals: np.ndarray
    added: int
    spacing: float
    seconds: float


def spacing_of(xyz: np.ndarray, sample: int = 20_000) -> float:
    """Median distance from a point to its nearest neighbour."""
    from scipy.spatial import cKDTree

    pick = (
        xyz
        if len(xyz) <= sample
        else xyz[np.random.default_rng(0).choice(len(xyz), sample, replace=False)]
    )
    dist, _ = cKDTree(xyz).query(pick, k=2)
    return float(np.median(dist[:, 1]))


def smooth_surface(
    xyz: np.ndarray,
    normals: np.ndarray | None,
    say: Callable[[str], None],
    depth: int = POISSON_DEPTH,
    trim: float = 0.05,
):
    """Screened Poisson surface of the cloud (open3d TriangleMesh), with
    the least supported `trim` share cut away."""
    import open3d as o3d

    xyz = np.asarray(xyz, dtype=np.float64)
    if len(xyz) > 2_000_000:
        keep = np.random.default_rng(0).choice(len(xyz), 2_000_000, replace=False)
        xyz = xyz[keep]
        normals = normals[keep] if normals is not None else None
    cloud = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(xyz))
    if normals is not None and len(normals) == len(xyz):
        cloud.normals = o3d.utility.Vector3dVector(np.asarray(normals, dtype=np.float64))
    else:
        extent = float(np.linalg.norm(np.ptp(xyz, axis=0)))
        cloud.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=extent / 100, max_nn=30))
        cloud.orient_normals_consistent_tangent_plane(12)
    say(f"Smooth surface through {len(xyz):,} points (Poisson)…")
    mesh, density = o3d.geometry.TriangleMesh.create_from_point_cloud_poisson(cloud, depth=depth)
    if trim > 0:
        density = np.asarray(density)
        mesh.remove_vertices_by_mask(density < np.quantile(density, trim))
    mesh.compute_vertex_normals()
    return mesh


def holes(candidates: np.ndarray, step: float) -> list[np.ndarray]:
    """Candidates joined into holes (index arrays): those within JOIN
    steps of each other belong together."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    from scipy.spatial import cKDTree

    if len(candidates) == 0:
        return []
    pairs = cKDTree(candidates).query_pairs(JOIN * step, output_type="ndarray")
    n = len(candidates)
    graph = coo_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])), shape=(n, n))
    count, label = connected_components(graph, directed=False)
    order = np.argsort(label, kind="stable")
    bounds = np.searchsorted(label[order], np.arange(count + 1))
    return [order[bounds[k] : bounds[k + 1]] for k in range(count)]


def surrounded(
    centre: np.ndarray, normal: np.ndarray, radius: float, tree, xyz: np.ndarray
) -> bool:
    """Real points around `centre` on the plane of `normal`, within
    `radius`, on at least SECTORS_NEEDED of SECTORS sides."""
    near = tree.query_ball_point(centre, radius)
    if len(near) < SECTORS_NEEDED:
        return False
    helper = np.array([1.0, 0, 0]) if abs(normal[0]) < 0.9 else np.array([0, 1.0, 0])
    u = np.cross(normal, helper)
    u /= max(np.linalg.norm(u), 1e-12)
    v = np.cross(normal, u)
    d = xyz[near] - centre
    angle = np.arctan2(d @ v, d @ u)
    return (
        len(np.unique(((angle + np.pi) / (2 * np.pi) * SECTORS).astype(int) % SECTORS))
        >= SECTORS_NEEDED
    )


def _views(model_dir: Path, image_dir: Path):
    import pycolmap

    rec = pycolmap.Reconstruction(str(model_dir))
    return [im for im in rec.images.values() if im.has_pose and (image_dir / im.name).is_file()]


def _project(image, points: np.ndarray):
    """Grid pixel (x, y), depth and in-front/in-photo mask of each point."""
    cam = image.camera
    pose = image.cam_from_world().matrix()
    local = points @ pose[:, :3].T + pose[:, 3]
    front = local[:, 2] > 1e-9
    px = np.full((len(points), 2), -1.0)
    if front.any():
        px[front] = np.asarray(cam.img_from_cam(local[front]), dtype=np.float64)
    scale = min(1.0, GRID / max(cam.width, cam.height))
    gw, gh = max(int(cam.width * scale), 1), max(int(cam.height * scale), 1)
    gx, gy = px[:, 0] * gw / cam.width, px[:, 1] * gh / cam.height
    ok = front & (gx >= 0) & (gx < gw) & (gy >= 0) & (gy < gh)
    return gx, gy, local[:, 2], ok, (gw, gh), px


def hole_candidates(
    xyz: np.ndarray,
    mesh,
    spacing: float,
    say: Callable[[str], None],
    cancel_token: CancelToken | None = None,
    max_gap_points: float = MAX_GAP_POINTS,
    debug: dict | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Points (and normals) of the smooth surface `mesh` inside the
    cloud's closed holes (steps 2 and 3)."""
    from scipy.spatial import cKDTree

    step = CANDIDATE_STEP * spacing
    sampled = mesh.sample_points_uniformly(
        number_of_points=max(int(min(mesh.get_surface_area() / (step * step), 20_000_000)), 1),
        use_triangle_normal=True,
    )
    cand = np.asarray(sampled.points)
    cand_n = np.asarray(sampled.normals)
    tree = cKDTree(xyz)
    reach = max_gap_points * spacing
    dist, _ = tree.query(cand, k=HOLE_K, distance_upper_bound=reach)
    far = dist[:, -1]
    within = np.isfinite(dist[:, 0])  # some real point not too far
    if debug is not None:
        debug["surface"] = cand.copy()
    # how far the k-th neighbour usually is on measured surface, over the
    # whole cloud (not locally: stray points inside a hole are far apart too)
    pick = np.random.default_rng(0).choice(len(xyz), min(len(xyz), 50_000), replace=False)
    typical = float(np.median(tree.query(xyz[pick], k=HOLE_K + 1)[0][:, -1]))
    gap = within & (~np.isfinite(far) | (far > GAP_RATIO * typical))
    cand, cand_n = cand[gap], cand_n[gap]
    if debug is not None:
        debug["gap"] = cand.copy()
    say(f"{len(cand):,} surface points in gaps of the cloud; joining them into holes…")
    check(cancel_token)
    if len(cand) == 0:
        return cand, cand_n
    groups = holes(cand, step)
    thin = (
        xyz
        if len(xyz) <= 400_000
        else xyz[np.random.default_rng(1).choice(len(xyz), 400_000, replace=False)]
    )
    thin_tree = cKDTree(thin)
    keep = np.zeros(len(cand), dtype=bool)
    kept_holes = 0
    rng = np.random.default_rng(0)

    def check_part(part: np.ndarray, search: float) -> bool:
        normal = cand_n[part].mean(axis=0)
        normal /= max(np.linalg.norm(normal), 1e-12)
        use_thin = search >= 15 * spacing
        probes = part if len(part) <= PROBES else rng.choice(part, PROBES, replace=False)
        passed = sum(
            surrounded(
                cand[i], normal, search, thin_tree if use_thin else tree, thin if use_thin else xyz
            )
            for i in probes
        )
        return passed >= PROBES_NEEDED * len(probes)

    tile = reach / 2
    for group in groups:
        pts = cand[group]
        centre = pts.mean(axis=0)
        radius = float(np.linalg.norm(pts - centre, axis=1).max()) + spacing
        if radius <= reach:
            # Surrounded seen from points all over the hole, not only its
            # middle: surface Poisson grew past an open edge has measured
            # points on one side only, even where it wraps around the scene.
            parts = [(group, max(radius * 2.0, 6 * spacing))]
        else:
            # Wider than a hole may be (often joined to the surface Poisson
            # wraps the scene in): judged piece by piece, each within `reach`.
            cell = np.floor(pts / tile).astype(np.int64)
            _, which = np.unique(cell, axis=0, return_inverse=True)
            order = np.argsort(which.ravel(), kind="stable")
            bounds = np.searchsorted(which.ravel()[order], np.arange(which.max() + 2))
            parts = [
                (group[order[bounds[k] : bounds[k + 1]]], reach) for k in range(len(bounds) - 1)
            ]
        for part, search in parts:
            if len(part) and check_part(part, search):
                keep[part] = True
                kept_holes += 1
    cand, cand_n = cand[keep], cand_n[keep]
    if debug is not None:
        debug["enclosed"] = cand.copy()
    say(f"{len(cand):,} points in {kept_holes:,} closed holes (of {len(groups):,})")
    return cand, cand_n


def fill_holes(
    xyz: np.ndarray,
    rgb: np.ndarray,
    normals: np.ndarray | None,
    model_dir: Path,
    image_dir: Path,
    progress: Callable[[str], None] | None = None,
    cancel_token: CancelToken | None = None,
    max_gap_points: float = MAX_GAP_POINTS,
    debug: dict | None = None,
) -> FillResult:
    """The cloud with its enclosed holes on smooth surfaces filled.
    `debug`, if given, gets the candidates at each step."""
    from PIL import Image

    say = progress or (lambda _m: None)
    start = time.monotonic()
    xyz = np.asarray(xyz, dtype=np.float64)
    spacing = spacing_of(xyz)
    say(f"Point spacing {spacing:.3g}; filling holes up to {max_gap_points * spacing:.3g} across…")
    # not trimmed: the middle of a wide hole is what Poisson supports least,
    # and is just what is wanted; the gap and enclosure tests bound it instead
    mesh = smooth_surface(xyz, normals, say, trim=0.0)
    check(cancel_token)
    cand, cand_n = hole_candidates(xyz, mesh, spacing, say, cancel_token, max_gap_points, debug)
    check(cancel_token)
    if len(cand) == 0:
        return FillResult(
            xyz,
            rgb,
            normals if normals is not None else np.zeros_like(xyz),
            0,
            spacing,
            time.monotonic() - start,
        )
    say("Checking the photos do not see through the holes…")
    views = _views(model_dir, image_dir)
    gains = exposure.photo_gains(views, image_dir, say)
    through = np.zeros(len(cand), dtype=np.int32)
    seen = np.zeros(len(cand), dtype=np.int32)
    # up to COLOUR_VIEWS samples per point, linear light at the average exposure
    samples = np.full((len(cand), COLOUR_VIEWS, 3), np.nan, dtype=np.float32)
    taken = np.zeros(len(cand), dtype=np.int32)
    order = np.random.default_rng(0).permutation(len(views))
    for k, vi in enumerate(order, start=1):
        check(cancel_token)
        if k % 20 == 1:
            say(f"Looking through the holes: {k}/{len(views)} photos")
        image = views[vi]
        gx, gy, depth, ok, (gw, gh), _ = _project(image, xyz)
        cell = gy[ok].astype(np.int64) * gw + gx[ok].astype(np.int64)
        near = np.full(gw * gh, np.inf)
        np.minimum.at(near, cell, depth[ok])
        cgx, cgy, cdepth, cok, _, cpx = _project(image, cand)
        idx = np.flatnonzero(cok)
        if len(idx) == 0:
            continue
        ccell = cgy[idx].astype(np.int64) * gw + cgx[idx].astype(np.int64)
        nearest = near[ccell]
        visible = ~(nearest < cdepth[idx] * (1 - SEE_THROUGH))  # not hidden by real points
        seen[idx[visible]] += 1
        # seen, and the nearest real thing on that line of sight lies behind it: empty space
        through[
            idx[visible & np.isfinite(nearest) & (nearest > cdepth[idx] * (1 + SEE_THROUGH))]
        ] += 1
        sel = idx[visible]
        sel = sel[taken[sel] < COLOUR_VIEWS]
        if len(sel):
            with Image.open(image_dir / image.name) as im:
                photo = np.asarray(im.convert("RGB"))
            h, w = photo.shape[:2]
            x = np.clip(cpx[sel, 0] * w / image.camera.width, 0, w - 1).astype(int)
            y = np.clip(cpx[sel, 1] * h / image.camera.height, 0, h - 1).astype(int)
            linear = exposure.to_linear(photo[y, x].astype(np.float32) / 255.0)
            samples[sel, taken[sel]] = linear / gains.get(image.image_id, np.ones(3)).astype(
                np.float32
            )
            taken[sel] += 1
    keep = (seen > 0) & (through <= np.maximum(1, seen // 4))
    if debug is not None:
        debug["unseen"] = cand[seen == 0].copy()
        debug["through"] = cand[(seen > 0) & ~keep].copy()
    cand, cand_n = cand[keep], cand_n[keep]
    with np.errstate(all="ignore"):
        median = np.nanmedian(samples[keep], axis=1)
    median = np.where(np.isfinite(median), median, exposure.to_linear(np.float32(0.5)))
    cols = (exposure.to_srgb(median) * 255.0 + 0.5).astype(np.uint8).reshape(-1, 3)
    say(f"{len(cand):,} points added to fill holes ({time.monotonic() - start:.0f}s).")
    base_n = normals if normals is not None else np.zeros_like(xyz)
    return FillResult(
        np.concatenate([xyz, cand]),
        np.concatenate([np.asarray(rgb, dtype=np.uint8), cols]),
        np.concatenate([np.asarray(base_n, dtype=np.float64), cand_n]),
        len(cand),
        spacing,
        time.monotonic() - start,
    )
