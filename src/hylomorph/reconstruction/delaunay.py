"""Surface from the dense cloud by Delaunay tetrahedralization and a
graph cut on visibility (Labatut et al. 2009, the method Meshroom and
OpenMVS use).

Poisson fits a smooth closed surface to the points and their normals: it
closes open scenes (facades, terrain, rooms) into balloons and bulges
where points are missing. This method uses what Poisson ignores, the
lines of sight: every dense point was seen from some photos, so the
space between those cameras and the point is empty.

1. The points (thinned to a voxel grid when there are too many) and a
   box far around them and the cameras are tetrahedralized (Delaunay).
2. Each point's lines of sight, from up to `RAYS_PER_POINT` of the
   cameras that saw it, are sampled: tetrahedra in front of the point
   (between it and the camera) get "empty" votes, the ones just behind
   it "full" votes. Consecutive samples in different tetrahedra mean the
   ray crossed the face between them: that face gets the ray's weight,
   so cutting there (putting the surface where a ray passed) costs.
3. A minimum s-t cut (max flow) labels every tetrahedron empty or full,
   balancing the votes against the faces crossed; the surface is the
   faces between full and empty tetrahedra, oriented towards the empty
   side. Faces on the far box are dropped: open scenes stay open.
4. Small pieces are removed, the surface is smoothed a little (Taubin,
   which does not shrink it) and decimated to the face count asked for.
"""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np

from hylomorph.engines.cancel import CancelToken, check

#: Most points tetrahedralized; denser clouds are thinned on a voxel grid.
MAX_POINTS = 350_000
#: Lines of sight per point (from the cameras that saw it).
RAYS_PER_POINT = 3
#: Behind the point, this many local spacings are full (the object's skin).
BEHIND = 2.0
#: Weight of each tetrahedron face against the cut (surface regularity),
#: relative to one ray.
SMOOTHNESS = 0.1
#: Pull towards empty of the tetrahedra on the far box, relative to one ray.
BOX_PULL = 0.5
#: Pieces smaller than this share of the largest are dropped.
MIN_PIECE = 0.01
#: Taubin smoothing passes on the cut surface (Delaunay surfaces are noisy
#: at the point spacing; Taubin smoothing does not shrink them).
SMOOTH_ITERATIONS = 10


def read_visibility(path: Path) -> list[np.ndarray]:
    """COLMAP's fused.ply.vis: per point, the indices of the images that
    saw it (images of the dense workspace in image-id order)."""
    raw = np.fromfile(path, dtype=np.uint8)
    count = int(raw[:8].view(np.uint64)[0])
    values = raw[8:].view(np.uint32).tolist()
    out: list[np.ndarray] = []
    pos = 0
    for _ in range(count):
        n = values[pos]
        out.append(np.asarray(values[pos + 1 : pos + 1 + n], dtype=np.int64))
        pos += 1 + n
    return out


def dense_cameras(dense_dir: Path) -> np.ndarray:
    """Camera centres of the dense workspace's images, in the order the
    visibility file counts them."""
    import pycolmap

    rec = pycolmap.Reconstruction(Path(dense_dir) / "sparse")
    return np.array(
        [rec.images[i].projection_center() for i in sorted(rec.images)], dtype=np.float64
    )


def _thin(xyz: np.ndarray, limit: int) -> np.ndarray:
    """Indices of at most ~limit points, one per voxel."""
    if len(xyz) <= limit:
        return np.arange(len(xyz))
    lo, hi = xyz.min(axis=0), xyz.max(axis=0)
    voxel = float(np.prod(hi - lo) / limit) ** (1 / 3)
    for _ in range(12):
        keys = np.floor((xyz - lo) / voxel).astype(np.int64)
        _, first = np.unique(keys, axis=0, return_index=True)
        if len(first) <= limit:
            return np.sort(first)
        voxel *= 1.25
    return np.sort(first)


def visibility_surface(
    xyz: np.ndarray,
    rgb: np.ndarray | None,
    visibility: list[np.ndarray],
    cameras: np.ndarray,
    report=None,
    cancel_token: CancelToken | None = None,
    seed: int = 0,
    debug: dict | None = None,
):
    """The graph-cut surface as an Open3D triangle mesh (vertex colours
    when `rgb` is given)."""
    import open3d as o3d
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import breadth_first_order, maximum_flow
    from scipy.spatial import Delaunay, cKDTree

    say = report or (lambda _m: None)
    rng = np.random.default_rng(seed)
    keep = _thin(xyz, MAX_POINTS)
    pts = np.asarray(xyz, dtype=np.float64)[keep]
    vis = [visibility[i] for i in keep]
    n = len(pts)
    if n < 20:
        raise ValueError("Too few points for a surface")
    spacing = cKDTree(pts).query(pts[rng.choice(n, min(n, 5000), replace=False)], k=2)[0][:, 1]
    sigma = float(np.median(spacing)) * 1.5

    # far box around the points and the cameras: the outside of everything
    allp = np.vstack([pts, cameras]) if len(cameras) else pts
    lo, hi = allp.min(axis=0), allp.max(axis=0)
    centre, half = (lo + hi) / 2, (hi - lo).max() * 1.5 + sigma
    corners = centre + half * np.array(
        [[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)], float
    )
    verts = np.vstack([pts, corners])
    started = time.monotonic()
    say(f"Tetrahedralizing {n:,} points (Delaunay)…")
    tri = Delaunay(verts)
    simplices, neighbours = tri.simplices, tri.neighbors
    m = len(simplices)
    check(cancel_token)
    say(f"{m:,} tetrahedra ({time.monotonic() - started:.0f}s). Casting lines of sight…")

    # -- rays: point i seen from camera c
    pi, ci = [], []
    for i, v in enumerate(vis):
        v = v[v < len(cameras)]
        if len(v) > RAYS_PER_POINT:
            v = rng.choice(v, RAYS_PER_POINT, replace=False)
        pi.extend([i] * len(v))
        ci.extend(v.tolist())
    pi, ci = np.asarray(pi, np.int64), np.asarray(ci, np.int64)
    if not len(pi):
        raise ValueError(
            "The dense cloud has no visibility (fused.ply.vis): rebuild the dense cloud"
        )
    d = pts[pi] - cameras[ci]
    length = np.linalg.norm(d, axis=1)
    d /= np.maximum(length, 1e-12)[:, None]
    # samples in front of the point, denser near it: sigma, 2 sigma, 4 sigma… up to the camera
    steps = sigma * 2.0 ** np.arange(0, 40)
    steps = steps[steps < length.max()]
    inside = np.zeros(m)
    toward_a, toward_b = [], []  # a ray passes from tetrahedron a (camera side) into b
    previous = None
    for s in steps:
        check(cancel_token)
        alive = s < length
        tet = tri.find_simplex(pts[pi] - d * np.minimum(s, length)[:, None])
        tet[~alive] = -1
        if previous is not None:
            moved = alive & (tet != previous) & (tet >= 0) & (previous >= 0)
            toward_a.append(tet[moved])
            toward_b.append(previous[moved])
        previous = tet
    # just behind the point: the object's skin
    for step in (0.5, 1.0):
        behind = tri.find_simplex(pts[pi] + d * (step * BEHIND * sigma))
        np.add.at(inside, behind[behind >= 0], 1.0)
    say(f"{len(pi):,} lines of sight cast ({time.monotonic() - started:.0f}s). Cutting the graph…")

    # -- graph: tetrahedra + source (empty, index m) + sink (full, m + 1).
    # Cutting an edge from the empty side to the full side costs its
    # capacity: the rays crossing that face (the surface must not stand
    # where a camera saw through) plus a little regularity.
    a = np.repeat(np.arange(m), 4)
    b = neighbours.reshape(-1)
    inner = b >= 0
    a, b = a[inner], b[inner]
    ray_a = np.concatenate(toward_a) if toward_a else np.zeros(0, np.int64)
    ray_b = np.concatenate(toward_b) if toward_b else np.zeros(0, np.int64)
    pair = np.c_[np.r_[a, ray_a], np.r_[b, ray_b]]
    weight = np.r_[np.full(len(a), SMOOTHNESS), np.ones(len(ray_a))]
    pairs, inverse = np.unique(pair, axis=0, return_inverse=True)
    w = np.bincount(inverse.ravel(), weights=weight)

    source_w = np.zeros(m)
    # on the far box: a slight pull to empty (an open scene's underside
    # touches the box too, so the lines of sight must be able to outweigh it)
    source_w[(simplices >= n).any(axis=1)] = BOX_PULL
    cam_tets = tri.find_simplex(cameras) if len(cameras) else np.zeros(0, int)
    source_w[cam_tets[cam_tets >= 0]] = 1e6
    sink_w = inside
    scale = 8.0
    src, sink = m, m + 1
    rows = np.r_[pairs[:, 0], np.full(m, src), np.arange(m)]
    cols = np.r_[pairs[:, 1], np.arange(m), np.full(m, sink)]
    caps = np.r_[w, source_w, sink_w]
    caps = np.maximum(np.round(caps * scale), 0).astype(np.int32)
    nz = caps > 0
    graph = coo_matrix((caps[nz], (rows[nz], cols[nz])), shape=(m + 2, m + 2)).tocsr()
    graph.sum_duplicates()
    flow = maximum_flow(graph, src, sink, method="dinic")
    residual = graph - flow.flow
    residual.data = np.where(residual.data > 0, 1, 0).astype(np.int32)
    residual.eliminate_zeros()
    reachable = breadth_first_order(residual, src, directed=True, return_predecessors=False)
    empty = np.zeros(m + 2, bool)
    empty[reachable] = True
    empty = empty[:m]
    check(cancel_token)
    say(
        f"Cut: {int((~empty).sum()):,} of {m:,} tetrahedra full ({time.monotonic() - started:.0f}s)."
    )
    if debug is not None:
        front = tri.find_simplex(pts[pi] - d * sigma)
        back = tri.find_simplex(pts[pi] + d * (0.5 * BEHIND * sigma))
        debug.update(
            front_empty=float(empty[front[front >= 0]].mean()),
            back_full=float((~empty[back[back >= 0]]).mean()),
            sigma=sigma,
            rays=len(pi),
            crossings=len(ray_a),
        )

    # -- surface: faces between full and empty tetrahedra (or the hull)
    full_idx = np.flatnonzero(~empty)
    faces = []
    for k in range(4):
        other = neighbours[full_idx, k]
        border = (other < 0) | empty[np.maximum(other, 0)]
        t = full_idx[border]
        face = np.delete(simplices[t], k, axis=1)
        opposite = simplices[t, k]
        # orient: the normal points away from the opposite vertex (into the empty side)
        p0, p1, p2 = verts[face[:, 0]], verts[face[:, 1]], verts[face[:, 2]]
        normal = np.cross(p1 - p0, p2 - p0)
        flip = np.einsum("ij,ij->i", normal, verts[opposite] - p0) > 0
        face[flip] = face[flip][:, [0, 2, 1]]
        faces.append(face)
    faces = np.vstack(faces) if faces else np.zeros((0, 3), np.int64)
    faces = faces[(faces < n).all(axis=1)]  # not on the far box
    if not len(faces):
        raise ValueError("The graph cut found no surface")
    mesh = o3d.geometry.TriangleMesh(
        o3d.utility.Vector3dVector(verts[:n]), o3d.utility.Vector3iVector(faces)
    )
    if rgb is not None and len(rgb):
        mesh.vertex_colors = o3d.utility.Vector3dVector(np.asarray(rgb, np.float64)[keep] / 255.0)
    mesh.remove_unreferenced_vertices()
    mesh.remove_degenerate_triangles()
    mesh.remove_non_manifold_edges()
    clusters, sizes, _ = mesh.cluster_connected_triangles()
    clusters, sizes = np.asarray(clusters), np.asarray(sizes)
    if len(sizes):
        small = sizes[clusters] < MIN_PIECE * sizes.max()
        mesh.remove_triangles_by_mask(small)
        mesh.remove_unreferenced_vertices()
    mesh = mesh.filter_smooth_taubin(number_of_iterations=SMOOTH_ITERATIONS)
    say(f"Surface: {len(mesh.triangles):,} faces ({time.monotonic() - started:.0f}s).")
    return mesh


def visibility_for(
    cloud_xyz: np.ndarray, fused_xyz: np.ndarray, fused_vis: list[np.ndarray]
) -> list[np.ndarray]:
    """Visibility of each point of a (cleaned, cropped) cloud, from the
    fused cloud it came from: the nearest fused point's."""
    from scipy.spatial import cKDTree

    if len(cloud_xyz) == len(fused_xyz) and np.array_equal(cloud_xyz, fused_xyz):
        return fused_vis
    _, nearest = cKDTree(fused_xyz).query(cloud_xyz, k=1, workers=-1)
    return [fused_vis[j] for j in nearest]
