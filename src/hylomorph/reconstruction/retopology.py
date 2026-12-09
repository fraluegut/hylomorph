"""Clean Model: a light mesh that keeps real relief and flattens what is flat.

A photogrammetry mesh spends its triangles evenly: a smooth wall gets as
many as a chipped corner, and the wall still waves with the noise of the
cloud. A modeller would make the wall one flat polygon and spend the
triangles on the chip. This does the same, in three steps:

1. **What is flat.** The surfaces found in the dense cloud (walls, ground,
   roofs, see `segmentation`) get a robust plane fit and a noise level
   (spread of their points about the plane). Every mesh vertex near a
   surface is compared with it, using the *cloud's* points around the
   vertex, not the mesh, so relief must be in the measurements to count:

   - within the noise of the plane: **flat**, snapped onto the plane;
   - near two or three planes at once: **edge** or **corner**, snapped
     onto their intersection, so creases come out straight and sharp;
   - clearly off the plane, in a patch of several vertices: **relief**
     (a chip, a crack, a beam end), kept as measured;
   - not near any surface: **free** (rolling ground, rocks, objects);
   - on vegetation: **vegetation**, simplified much more coarsely.

2. **Simplify with a tolerance per vertex.** Edge collapses driven by
   quadric error (Garland & Heckbert 1997), done in parallel rounds of
   independent collapses so it runs in numpy. A collapse is allowed only
   while the new vertex stays within the tolerance of every original
   face it replaces (sum of squared plane distances, an upper bound on
   the largest). Snapped flat areas cost nothing, so a wall shrinks to a
   few big triangles; relief and free areas keep the triangles their
   shape needs; vegetation has a looser tolerance.

3. Collapses that would flip a face or create a needle triangle are
   refused, and open borders only slide along themselves.

The tolerance is set from the measured noise (Detail: High = 1×,
Medium = 2×, Low = 4×), so it adapts to how good the cloud is.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from hylomorph.engines.cancel import CancelToken, check
from hylomorph.reconstruction import segmentation as seg

DETAIL_FACTORS = {"High": 1.0, "Medium": 2.0, "Low": 4.0}
#: Vegetation tolerance, as a multiple of the detail tolerance.
VEGETATION_FACTOR = 6.0
#: Relief must stand this many plane-noise sigmas off the plane...
RELIEF_SIGMAS = 3.0
#: ...over a patch of at least this many connected vertices.
MIN_RELIEF_VERTICES = 8
#: A vertex considers the surfaces of labelled points this close (in
#: segmentation voxels).
SURFACE_REACH_VOXELS = 5.0
NEAREST_POINTS = 8
#: Snap onto a plane only if the mesh normal is within this angle of it.
SNAP_ANGLE_DEG = 40.0
#: Two planes make an edge only if they meet at more than this angle.
EDGE_ANGLE_DEG = 25.0
#: Refuse collapses that leave a triangle flatter than this (4√3·A / Σl²:
#: 1 = equilateral) when it was better before, or turn a face by more
#: than ~78°.
MIN_QUALITY = 0.08
MIN_NORMAL_DOT = 0.2
BOUNDARY_WEIGHT = 2.0
#: Open borders of the surface are trimming artefacts: looser tolerance.
BORDER_FACTOR = 3.0
#: A surface is a plane only if its noise is below this share of its size.
MAX_PLANE_ROUGHNESS = 0.02
#: A share of the nearest cloud points this large must lie on a plane
#: (within its relief threshold) for the vertex to be flat there.
EXPLAINED = 0.75
#: Snapping may move a vertex at most this many segmentation voxels
#: (Poisson rounds creases off over a few voxels).
MAX_SNAP_VOXELS = 4.0
MAX_ROUNDS = 400

FLAT, EDGE, CORNER, RELIEF, FREE, VEGETATION = range(6)
CLASS_NAMES = ("flat", "edge", "corner", "relief", "free", "vegetation")
CLASS_COLORS = (
    (0.35, 0.65, 0.95),  # flat: blue
    (0.95, 0.85, 0.30),  # edge: yellow
    (0.95, 0.55, 0.20),  # corner: orange
    (0.95, 0.25, 0.30),  # relief: red
    (0.70, 0.70, 0.72),  # free: grey
    (0.25, 0.80, 0.30),  # vegetation: green
)


@dataclass
class CleanSettings:
    detail: str = "Medium"
    flatten: bool = True
    sharp_edges: bool = True
    coarse_vegetation: bool = True
    #: Rebuild a full-detail surface from the dense cloud first (else
    #: start from the current model).
    rebuild: bool = True
    interpolation: str = "Enabled"
    limited_to_region: bool = False


@dataclass
class PlaneInfo:
    normal: np.ndarray
    offset: float
    sigma: float  # noise: robust std of point distances to the plane
    kind: str


@dataclass
class CleanResult:
    mesh_path: Path
    classes_path: Path
    faces_before: int
    faces_after: int
    vertices_after: int
    tolerance: float  # cloud units
    noise: float  # cloud units
    planes: int
    class_share: dict[str, float] = field(default_factory=dict)
    relief_patches: int = 0
    seconds: float = 0.0


def estimate_seconds(points: int, rebuild: bool) -> float:
    return 5.0 + points * (2.6e-4 if rebuild else 1.3e-4)


# ---------------------------------------------------------------- planes


def fit_planes(xyz: np.ndarray, segmentation: seg.Segmentation) -> dict[int, PlaneInfo]:
    """Robust plane per surface (two rounds of reweighting on the SVD fit)
    and its noise (1.4826 · median absolute distance)."""
    planes: dict[int, PlaneInfo] = {}
    labels = segmentation.labels
    order = np.argsort(labels, kind="stable")
    sorted_labels = labels[order]
    for surface in segmentation.surfaces:
        lo, hi = np.searchsorted(sorted_labels, [surface.id, surface.id + 1])
        members = xyz[order[lo:hi]]
        if len(members) < 30:
            continue
        if len(members) > 200_000:
            members = members[
                np.random.default_rng(surface.id).choice(len(members), 200_000, replace=False)
            ]
        normal, centre = surface.normal.astype(float), members.mean(axis=0)
        weights = np.ones(len(members))
        for _ in range(3):
            centre = (members * weights[:, None]).sum(0) / weights.sum()
            d = members - centre
            cov = (d * weights[:, None]).T @ d
            _, vectors = np.linalg.eigh(cov)
            normal = vectors[:, 0] if vectors[:, 0] @ surface.normal >= 0 else -vectors[:, 0]
            dist = np.abs(d @ normal)
            sigma = max(1.4826 * float(np.median(dist)), 1e-9)
            weights = 1.0 / (1.0 + (dist / (2.0 * sigma)) ** 2)
        extent = float(np.sqrt(max(surface.area, 1e-12)))
        if sigma > MAX_PLANE_ROUGHNESS * extent:
            continue  # a curved blob grown as one region (a rock, a car roof), not a plane
        planes[surface.id] = PlaneInfo(normal, -float(normal @ centre), sigma, surface.kind)
    if planes:
        typical = float(np.median([pl.sigma for pl in planes.values()]))
        planes = {i: pl for i, pl in planes.items() if pl.sigma <= 5.0 * typical}
    return planes


# --------------------------------------------------------- classification


def _vertex_normals(vertices: np.ndarray, faces: np.ndarray) -> np.ndarray:
    face_n = np.cross(
        vertices[faces[:, 1]] - vertices[faces[:, 0]], vertices[faces[:, 2]] - vertices[faces[:, 0]]
    )
    normals = np.zeros_like(vertices)
    for k in range(3):
        np.add.at(normals, faces[:, k], face_n)
    return normals / np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-20)


def _components(n: int, faces: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Connected components of the masked vertices along mesh edges; -1
    for vertices outside the mask."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    a = np.concatenate([faces[:, 0], faces[:, 1], faces[:, 2]])
    b = np.concatenate([faces[:, 1], faces[:, 2], faces[:, 0]])
    keep = mask[a] & mask[b]
    graph = coo_matrix((np.ones(int(keep.sum()), dtype=np.int8), (a[keep], b[keep])), shape=(n, n))
    _, comp = connected_components(graph, directed=False)
    comp = comp.astype(np.int64)
    comp[~mask] = -1
    return comp


def classify_vertices(
    vertices: np.ndarray,
    faces: np.ndarray,
    xyz: np.ndarray,
    segmentation: seg.Segmentation,
    planes: dict[int, PlaneInfo],
    tolerance: float,
    voxel: float,
    sharp_edges: bool = True,
) -> tuple[np.ndarray, np.ndarray, int]:
    """(class per vertex, snapped positions, number of relief patches)."""
    from scipy.spatial import cKDTree

    n = len(vertices)
    classes = np.full(n, FREE, dtype=np.int8)
    snapped = vertices.copy()
    labels = segmentation.labels
    normals = _vertex_normals(vertices, faces)

    # The cloud around each vertex: local surface position along any
    # plane normal = median of the nearest points' plane distances.
    _, near_all = cKDTree(xyz).query(vertices, k=NEAREST_POINTS, workers=-1)
    near_labels = labels[near_all]
    vegetation = (near_labels == seg.VEGETATION).sum(axis=1) > NEAREST_POINTS // 2

    on_surface = np.flatnonzero(np.isin(labels, list(planes)))
    if len(on_surface) == 0:
        classes[vegetation] = VEGETATION
        return classes, snapped, 0
    k = 12
    dist, idx = cKDTree(xyz[on_surface]).query(vertices, k=k, workers=-1)
    reach = dist < SURFACE_REACH_VOXELS * voxel
    cand = np.where(reach, labels[on_surface][np.minimum(idx, len(on_surface) - 1)], -1)

    plane_ids = np.array(sorted(planes))
    lookup = np.full(int(plane_ids.max()) + 1, -1)
    lookup[plane_ids] = np.arange(len(plane_ids))
    pn = np.array([planes[i].normal for i in plane_ids])
    po = np.array([planes[i].offset for i in plane_ids])
    ps = np.array([planes[i].sigma for i in plane_ids])
    thr = np.maximum(RELIEF_SIGMAS * ps, tolerance)
    pad = max(0, 3 - len(plane_ids))  # dummy planes far away, so there are always three ranks
    pn = np.concatenate([pn, np.tile([[0.0, 0.0, 1.0]], (pad, 1))])
    po = np.concatenate([po, np.full(pad, 1e30)])
    thr = np.concatenate([thr, np.full(pad, tolerance)])

    # Votes per vertex for up to three distinct planes.
    votes = np.zeros((n, len(plane_ids) + pad), dtype=np.int16)
    rows = np.repeat(np.arange(n), k)
    valid = cand.reshape(-1) >= 0
    np.add.at(votes, (rows[valid], lookup[cand.reshape(-1)[valid]]), 1)
    ranked = np.argsort(-votes, axis=1)[:, :3]
    ranked_votes = np.take_along_axis(votes, ranked, axis=1)

    sel = np.flatnonzero((ranked_votes[:, 0] > 0) & ~vegetation)
    pts = xyz[near_all[sel]]  # (s, k, 3): the cloud around each vertex

    def point_distances(j: np.ndarray) -> np.ndarray:
        return np.abs(np.einsum("skc,sc->sk", pts, pn[j]) + po[j][:, None])

    max_move = np.maximum(MAX_SNAP_VOXELS * voxel, 3.0 * tolerance)
    j1, j2, j3 = ranked[sel, 0], ranked[sel, 1], ranked[sel, 2]
    on1 = point_distances(j1) < thr[j1][:, None]
    on2 = (point_distances(j2) < thr[j2][:, None]) & (ranked_votes[sel, 1] >= 2)[:, None]
    on3 = (point_distances(j3) < thr[j3][:, None]) & (ranked_votes[sel, 2] >= 2)[:, None]
    share1 = on1.mean(axis=1)
    mesh_d1 = np.abs(np.einsum("sc,sc->s", vertices[sel], pn[j1]) + po[j1])
    facing1 = np.abs(np.einsum("sc,sc->s", normals[sel], pn[j1])) > np.cos(
        np.radians(SNAP_ANGLE_DEG)
    )

    edge = np.zeros(len(sel), dtype=bool)
    corner = np.zeros(len(sel), dtype=bool)
    if sharp_edges:
        # Edges and corners: the cloud around the vertex lies on two
        # (three) planes that meet at an angle, each holding a fair share.
        angle_ok = np.abs(np.einsum("sc,sc->s", pn[j1], pn[j2])) < np.cos(
            np.radians(EDGE_ANGLE_DEG)
        )
        both = (on1 | on2).mean(axis=1)
        edge = angle_ok & (both >= EXPLAINED) & (on2.mean(axis=1) >= 0.2) & (share1 >= 0.2)
        independent = np.abs(np.einsum("sc,sc->s", np.cross(pn[j1], pn[j2]), pn[j3])) > 0.4
        corner = (
            edge
            & independent
            & ((on1 | on2 | on3).mean(axis=1) >= EXPLAINED)
            & (on3.mean(axis=1) >= 0.15)
        )

        if corner.any():
            c = np.flatnonzero(corner)
            a = np.stack([pn[j1[c]], pn[j2[c]], pn[j3[c]]], axis=1)
            b = -np.stack([po[j1[c]], po[j2[c]], po[j3[c]]], axis=1)
            point = np.linalg.solve(a, b[..., None])[..., 0]
            ok = np.linalg.norm(point - vertices[sel[c]], axis=1) < max_move
            snapped[sel[c[ok]]] = point[ok]
            classes[sel[c[ok]]] = CORNER
            corner[c[~ok]] = False
        e = np.flatnonzero(edge & ~corner)
        if len(e):
            # Closest point to the vertex on the intersection line.
            n1, n2 = pn[j1[e]], pn[j2[e]]
            direction = np.cross(n1, n2)
            direction /= np.linalg.norm(direction, axis=1, keepdims=True)
            a = np.stack([n1, n2, direction], axis=1)
            b = np.stack(
                [-po[j1[e]], -po[j2[e]], np.einsum("sc,sc->s", direction, vertices[sel[e]])], axis=1
            )
            point = np.linalg.solve(a, b[..., None])[..., 0]
            ok = np.linalg.norm(point - vertices[sel[e]], axis=1) < max_move
            snapped[sel[e[ok]]] = point[ok]
            classes[sel[e[ok]]] = EDGE
            edge[e[~ok]] = False

    flat = (share1 >= EXPLAINED) & facing1 & (mesh_d1 < max_move) & ~edge & ~corner
    f = sel[flat]
    jf = j1[flat]
    snapped[f] = (
        vertices[f] - (np.einsum("sc,sc->s", vertices[f], pn[jf]) + po[jf])[:, None] * pn[jf]
    )
    classes[f] = FLAT

    # Relief: on a surface's reach, facing it, but clearly off its plane
    # in the cloud — kept only as connected patches of several vertices.
    relief = np.zeros(n, dtype=bool)
    off = (share1 < 0.5) & ~edge & ~corner
    relief[sel[off]] = True
    comp = _components(n, faces, relief)
    sizes = np.bincount(comp[comp >= 0]) if relief.any() else np.zeros(0, dtype=np.int64)
    big = np.flatnonzero(sizes >= MIN_RELIEF_VERTICES)
    patch = relief & np.isin(comp, big)
    classes[patch] = RELIEF
    classes[vegetation & (classes == FREE)] = VEGETATION
    return classes, snapped, len(big)


# ----------------------------------------------------------- simplification


def _face_planes(vertices: np.ndarray, faces: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    p0 = vertices[faces[:, 0]]
    n = np.cross(vertices[faces[:, 1]] - p0, vertices[faces[:, 2]] - p0)
    length = np.linalg.norm(n, axis=1)
    good = length > 1e-30
    n[good] /= length[good, None]
    n[~good] = 0.0
    return np.concatenate([n, -np.einsum("ij,ij->i", n, p0)[:, None]], axis=1), good


def _quadric(planes: np.ndarray, weight: float = 1.0) -> np.ndarray:
    """(m, 4, 4) outer products of homogeneous planes."""
    return weight * planes[:, :, None] * planes[:, None, :]


def _edges(faces: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Unique undirected edges (sorted pairs) and how many faces use each."""
    pairs = np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
    pairs.sort(axis=1)
    key = pairs[:, 0].astype(np.int64) * (int(faces.max()) + 1) + pairs[:, 1]
    _, first, counts = np.unique(key, return_index=True, return_counts=True)
    return pairs[first], counts


def _quality(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> np.ndarray:
    area2 = np.linalg.norm(np.cross(b - a, c - a), axis=1)
    lengths = ((b - a) ** 2).sum(1) + ((c - b) ** 2).sum(1) + ((a - c) ** 2).sum(1)
    return 2.0 * np.sqrt(3.0) * area2 / np.maximum(lengths, 1e-30)


def _flip_edges(v: np.ndarray, f: np.ndarray, tol: np.ndarray) -> tuple[np.ndarray, int]:
    """One parallel pass of edge flips: an interior edge between two
    nearly coplanar faces is flipped when that makes the worse of the two
    triangles better. Collapses alone get stuck in fans of needles on flat
    areas; flips untangle them. Each face takes part in at most one flip."""
    m = len(f)
    if m < 2:
        return f, 0
    n = len(v)
    a = f.reshape(-1)
    b = f[:, [1, 2, 0]].reshape(-1)
    c = f[:, [2, 0, 1]].reshape(-1)
    face = np.repeat(np.arange(m), 3)
    key = np.minimum(a, b).astype(np.int64) * n + np.maximum(a, b)
    order = np.argsort(key, kind="stable")
    ks = key[order]
    same = ks[1:] == ks[:-1]
    # Edges used by exactly two faces.
    pair = np.flatnonzero(same & np.r_[True, ~same[:-1]] & np.r_[~same[1:], True])
    h1, h2 = order[pair], order[pair + 1]
    ea, eb, ec, ed = a[h1], b[h1], c[h1], c[h2]
    f1, f2 = face[h1], face[h2]
    ok = (a[h2] == eb) & (b[h2] == ea) & (ec != ed)  # consistently oriented
    pa, pb, pc, pd = v[ea], v[eb], v[ec], v[ed]
    n1 = np.cross(pb - pa, pc - pa)
    n2 = np.cross(pa - pb, pd - pb)
    l1 = np.linalg.norm(n1, axis=1) + 1e-30
    l2 = np.linalg.norm(n2, axis=1) + 1e-30
    limit = 0.25 * np.minimum.reduce([tol[ea], tol[eb], tol[ec], tol[ed]])
    off = np.maximum(
        np.abs(np.einsum("ij,ij->i", pd - pa, n1)) / l1,
        np.abs(np.einsum("ij,ij->i", pc - pb, n2)) / l2,
    )
    ok &= off <= limit
    m1 = np.cross(pd - pa, pc - pa)  # new faces (a, d, c) and (d, b, c)
    m2 = np.cross(pb - pd, pc - pd)
    ok &= (np.einsum("ij,ij->i", m1, n1) > 0) & (np.einsum("ij,ij->i", m2, n1) > 0)
    old_q = np.minimum(_quality(pa, pb, pc), _quality(pb, pa, pd))
    new_q = np.minimum(_quality(pa, pd, pc), _quality(pd, pb, pc))
    gain = new_q - old_q
    ok &= gain > 0.02
    cand = np.flatnonzero(ok)
    if len(cand) == 0:
        return f, 0
    exists = np.isin(
        np.minimum(ec[cand], ed[cand]).astype(np.int64) * n + np.maximum(ec[cand], ed[cand]), ks
    )
    cand = cand[~exists]
    if len(cand) == 0:
        return f, 0
    # Each face claims its best flip; a flip happens when both faces agree.
    best = np.full(m, -1.0)
    np.maximum.at(best, f1[cand], gain[cand])
    np.maximum.at(best, f2[cand], gain[cand])
    take = cand[(best[f1[cand]] == gain[cand]) & (best[f2[cand]] == gain[cand])]
    claimed = np.zeros(m, dtype=np.int64)
    np.add.at(claimed, f1[take], 1)
    np.add.at(claimed, f2[take], 1)
    take = take[(claimed[f1[take]] == 1) & (claimed[f2[take]] == 1)]
    f = f.copy()
    f[f1[take]] = np.stack([ea[take], ed[take], ec[take]], axis=1)
    f[f2[take]] = np.stack([ed[take], eb[take], ec[take]], axis=1)
    return f, len(take)


def simplify(
    vertices: np.ndarray,
    faces: np.ndarray,
    tolerance: np.ndarray,
    colors: np.ndarray | None = None,
    progress: Callable[[str], None] | None = None,
    cancel_token: CancelToken | None = None,
    max_rounds: int = MAX_ROUNDS,
    strict: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None, np.ndarray]:
    """Quadric edge-collapse simplification with a tolerance per vertex
    (cloud units). Returns (vertices, faces, colours, index of the input
    vertex each output vertex came from).

    Two error measures: around `strict` vertices (relief, snapped planes)
    the sum of squared distances to every original face plane, which
    bounds the largest one, so a chip is never averaged away into the
    wall around it; elsewhere (free shapes, vegetation) the area-weighted
    mean (RMS), which lets gently curved ground simplify as far as its
    shape allows."""
    from scipy.sparse import csr_matrix

    say = progress or (lambda _m: None)
    v = np.asarray(vertices, dtype=np.float64).copy()
    f = np.asarray(faces, dtype=np.int64).copy()
    n = len(v)
    tol2 = np.asarray(tolerance, dtype=np.float64) ** 2

    planes, good = _face_planes(v, f)
    q = np.zeros((n, 4, 4))
    qa = np.zeros((n, 4, 4))  # area-weighted
    area = np.zeros(n)
    face_area = 0.5 * np.linalg.norm(
        np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]]), axis=1
    )
    for k in range(3):
        np.add.at(q, f[good, k], _quadric(planes[good]))
        np.add.at(qa, f[good, k], _quadric(planes[good]) * face_area[good, None, None])
        np.add.at(area, f[:, k], face_area)
    strict = np.zeros(n, dtype=bool) if strict is None else np.asarray(strict, dtype=bool).copy()
    # Open borders: a plane through each border edge, across its face, so
    # border vertices only slide along the border.
    edges, counts = _edges(f)
    border = edges[counts == 1]
    if len(border):
        pairs = np.sort(np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]]), axis=1)
        face_of = np.tile(np.arange(len(f)), 3)
        hit = np.isin(pairs[:, 0] * n + pairs[:, 1], border[:, 0] * n + border[:, 1])
        bp, bf = pairs[hit], face_of[hit]
        direction = v[bp[:, 1]] - v[bp[:, 0]]
        across = np.cross(direction, planes[bf, :3])
        length = np.linalg.norm(across, axis=1)
        ok = length > 1e-30
        across = across[ok] / length[ok, None]
        bplanes = np.concatenate(
            [across, -np.einsum("ij,ij->i", across, v[bp[ok, 0]])[:, None]], axis=1
        )
        bq = _quadric(bplanes, BOUNDARY_WEIGHT)
        np.add.at(q, bp[ok, 0], bq)
        np.add.at(q, bp[ok, 1], bq)
        bqa = bq * (np.linalg.norm(direction[ok], axis=1) ** 2)[:, None, None]
        np.add.at(qa, bp[ok, 0], bqa)
        np.add.at(qa, bp[ok, 1], bqa)

    origin = np.arange(n)
    blocked = np.zeros(0, dtype=np.int64)
    faces_start = len(f)
    stalled = 0
    for round_ in range(max_rounds):
        check(cancel_token)
        edges, counts = _edges(f)
        e0, e1 = edges[:, 0], edges[:, 1]
        border_vertex = np.zeros(n, dtype=bool)
        border_vertex[edges[counts == 1].reshape(-1)] = True
        bad_vertex = np.zeros(n, dtype=bool)
        bad_vertex[edges[counts > 2].reshape(-1)] = True
        is_border_edge = counts == 1

        strict_edge = strict[e0] | strict[e1]
        qs = np.empty((len(edges), 4, 4))
        qs[strict_edge] = q[e0[strict_edge]] + q[e1[strict_edge]]
        loose = ~strict_edge
        qs[loose] = (qa[e0[loose]] + qa[e1[loose]]) / np.maximum(
            area[e0[loose]] + area[e1[loose]], 1e-30
        )[:, None, None]
        # Candidate positions: the quadric optimum (when well posed and
        # near the edge), both ends and the midpoint.
        a = qs[:, :3, :3]
        b = -qs[:, :3, 3]
        det = np.linalg.det(a)
        scale = np.einsum("ijj->i", a) ** 3 + 1e-300
        well = np.abs(det) > 1e-9 * scale
        opt = np.zeros((len(edges), 3))
        if well.any():
            opt[well] = np.linalg.solve(a[well], b[well][..., None])[..., 0]
        mid = 0.5 * (v[e0] + v[e1])
        span = np.linalg.norm(v[e1] - v[e0], axis=1)
        well &= np.linalg.norm(opt - mid, axis=1) <= span
        candidates = np.stack([opt, v[e0], v[e1], mid], axis=1)  # (E, 4, 3)
        homo = np.concatenate([candidates, np.ones((len(edges), 4, 1))], axis=2)
        cost = np.einsum("eki,eij,ekj->ek", homo, qs, homo)
        cost[~well, 0] = np.inf
        # Borders stay borders: a border vertex joined to an interior one
        # stays where it is; two border vertices on an interior edge
        # would pinch the mesh.
        keep0 = border_vertex[e0] & ~border_vertex[e1]
        keep1 = border_vertex[e1] & ~border_vertex[e0]
        cost[keep0, 0] = np.inf
        cost[keep0, 2] = np.inf
        cost[keep0, 3] = np.inf
        cost[keep1, 0] = np.inf
        cost[keep1, 1] = np.inf
        cost[keep1, 3] = np.inf
        choice = np.argmin(cost, axis=1)
        best = np.maximum(cost[np.arange(len(edges)), choice], 0.0)

        limit = np.minimum(tol2[e0], tol2[e1])
        allowed = (best <= limit) & ~bad_vertex[e0] & ~bad_vertex[e1]
        allowed &= ~(border_vertex[e0] & border_vertex[e1] & ~is_border_edge)
        if len(blocked):
            allowed &= ~np.isin(e0 * n + e1, blocked)
        cand = np.flatnonzero(allowed)
        if len(cand) == 0:
            if len(blocked) == 0 or stalled > 3:
                break
            blocked = np.zeros(0, dtype=np.int64)  # retry the refused ones once things moved
            stalled += 1
            continue

        # Independent set: each collapse must be the cheapest one touching
        # any face around either of its vertices, so no face is changed
        # by two collapses in the same round. A few passes add more
        # collapses away from the faces already taken.
        mean_len2 = float(np.mean(span[cand] ** 2)) + 1e-30
        priority = best / np.maximum(limit, 1e-30) + 0.05 * span**2 / mean_len2
        locked = np.zeros(n, dtype=bool)
        picked: list[np.ndarray] = []
        big = np.iinfo(np.int64).max
        for _pass in range(4):
            pool = cand[~locked[e0[cand]] & ~locked[e1[cand]]]
            if len(pool) == 0:
                break
            rank = np.empty(len(pool), dtype=np.int64)
            rank[np.argsort(priority[pool], kind="stable")] = np.arange(len(pool))
            vmin = np.full(n, big)
            np.minimum.at(vmin, e0[pool], rank)
            np.minimum.at(vmin, e1[pool], rank)
            fmin = vmin[f].min(axis=1)
            vmin2 = np.full(n, big)
            for k in range(3):
                np.minimum.at(vmin2, f[:, k], fmin)
            new = pool[(vmin2[e0[pool]] == rank) & (vmin2[e1[pool]] == rank)]
            if len(new) == 0:
                break
            picked.append(new)
            mark = np.zeros(n, dtype=bool)
            mark[e0[new]] = True
            mark[e1[new]] = True
            locked[f[mark[f].any(axis=1)].reshape(-1)] = True
        if not picked:
            break
        sel = np.concatenate(picked)
        u, w = e0[sel], e1[sel]

        # Link condition: the two vertices share exactly the neighbours of
        # their faces (two inside, one on a border).
        adjacency = csr_matrix(
            (
                np.ones(2 * len(edges), dtype=np.int32),
                (np.concatenate([e0, e1]), np.concatenate([e1, e0])),
            ),
            shape=(n, n),
        )
        common = np.asarray(adjacency[u].multiply(adjacency[w]).sum(axis=1)).reshape(-1)
        link_ok = common == np.where(is_border_edge[sel], 1, 2)

        # Faces that survive a collapse must not flip or turn into needles.
        # Try the candidate positions cheapest first; take the first that
        # passes (on flat areas they all cost nothing, and which end the
        # star can shrink onto without folding depends on its shape).
        cid = np.full(n, -1, dtype=np.int64)
        cid[u] = np.arange(len(sel))
        cid[w] = np.arange(len(sel))
        fc = cid[f].max(axis=1)
        touched = np.flatnonzero(fc >= 0)
        tf = f[touched]
        tc = fc[touched]
        has_u = (tf == u[tc][:, None]).any(axis=1)
        has_w = (tf == w[tc][:, None]).any(axis=1)
        survive = ~(has_u & has_w)
        sf, sc = tf[survive], tc[survive]
        moved = (sf == u[sc][:, None]) | (sf == w[sc][:, None])
        old = v[sf]
        n_old = np.cross(old[:, 1] - old[:, 0], old[:, 2] - old[:, 0])
        len_old = np.linalg.norm(n_old, axis=1)
        q_old = _quality(old[:, 0], old[:, 1], old[:, 2])
        # Faces already squashed flat (snapping puts several vertices on one
        # crease line) have no direction to keep: only the others count.
        degenerate = q_old < 1e-6
        repeats = moved.sum(axis=1)
        sel_cost = cost[sel]
        tries = np.argsort(sel_cost, axis=1)
        rows = np.arange(len(sel))
        p = np.zeros((len(sel), 3))
        took = np.zeros(len(sel), dtype=np.int64)
        valid = np.zeros(len(sel), dtype=bool)
        for attempt in range(4):
            k = tries[:, attempt]
            fits = link_ok & ~valid & (np.maximum(sel_cost[rows, k], 0.0) <= limit[sel])
            if not fits.any():
                continue
            pos = candidates[sel, k]
            new = old.copy()
            new[moved] = np.repeat(pos[sc], repeats, axis=0)
            n_new = np.cross(new[:, 1] - new[:, 0], new[:, 2] - new[:, 0])
            len_new = np.linalg.norm(n_new, axis=1)
            dot = np.einsum("ij,ij->i", n_old, n_new) / np.maximum(len_old * len_new, 1e-30)
            q_new = _quality(new[:, 0], new[:, 1], new[:, 2])
            face_ok = ((dot > MIN_NORMAL_DOT) | degenerate) & (
                (q_new >= MIN_QUALITY) | (q_new >= q_old)
            )
            face_ok &= (len_new > 1e-30) | degenerate
            ok_per = fits.copy()
            np.logical_and.at(ok_per, sc, face_ok)
            p[ok_per] = pos[ok_per]
            took[ok_per] = k[ok_per]
            valid |= ok_per

        failed = sel[~valid]
        blocked = np.concatenate([blocked, e0[failed] * n + e1[failed]])
        if round_ % 6 == 5:
            blocked = np.zeros(0, dtype=np.int64)  # neighbourhoods changed; try again
        u, w, p, took = u[valid], w[valid], p[valid], took[valid]
        if len(u) == 0:
            f, flipped = _flip_edges(v, f, np.sqrt(tol2))
            stalled = 0 if flipped else stalled + 1
            if stalled > 3:
                break
            continue
        stalled = 0

        v[u] = p
        at_w = took == 2  # moved onto the other end: that vertex's identity lives on
        origin[u[at_w]] = origin[w[at_w]]
        q[u] = q[u] + q[w]
        qa[u] = qa[u] + qa[w]
        area[u] = area[u] + area[w]
        strict[u] = strict[u] | strict[w]
        tol2[u] = np.minimum(tol2[u], tol2[w])
        remap = np.arange(n)
        remap[w] = u
        f = remap[f]
        f = f[(f[:, 0] != f[:, 1]) & (f[:, 1] != f[:, 2]) & (f[:, 2] != f[:, 0])]
        f, _ = _flip_edges(v, f, np.sqrt(tol2))
        if round_ % 5 == 0:
            say(f"Simplifying: {len(f):,} faces (round {round_ + 1})")

    used = np.unique(f)
    new_index = np.full(n, -1, dtype=np.int64)
    new_index[used] = np.arange(len(used))
    out_colors = colors[used] if colors is not None and len(colors) == n else None
    say(f"Simplified {faces_start:,} faces to {len(f):,}")
    return v[used], new_index[f], out_colors, origin[used]


# ------------------------------------------------------------------- stage


def clean_model(
    cloud,
    output_path: Path,
    settings: CleanSettings,
    up: np.ndarray,
    source_mesh: Path | None = None,
    segmentation: seg.Segmentation | None = None,
    camera_centers: list[tuple[float, float, float]] | None = None,
    progress: Callable[[str], None] | None = None,
    cancel_token: CancelToken | None = None,
) -> CleanResult:
    """`cloud`: the dense SparsePointCloud (already clipped to the region
    if wanted). Writes the clean mesh (PLY, vertex colours) and a sidecar
    `<name>_classes.npz` with each vertex's class."""
    import open3d as o3d

    from hylomorph.reconstruction import meshing

    say = progress or (lambda _m: None)
    started = time.monotonic()
    xyz = np.asarray(cloud.xyz, dtype=np.float64)

    if settings.rebuild or source_mesh is None:
        say("Building a full-detail surface from the dense cloud…")
        mesh = meshing.poisson_surface(
            cloud,
            meshing.MeshSettings(
                face_count="High",
                interpolation=settings.interpolation,
                limited_to_region=settings.limited_to_region,
            ),
            say,
            camera_centers,
            cancel_token,
        )
    else:
        mesh = o3d.io.read_triangle_mesh(str(source_mesh))
    mesh.remove_duplicated_vertices()
    mesh.remove_degenerate_triangles()
    mesh.remove_unreferenced_vertices()
    vertices = np.asarray(mesh.vertices, dtype=np.float64)
    faces = np.asarray(mesh.triangles, dtype=np.int64)
    colors = np.asarray(mesh.vertex_colors) if mesh.has_vertex_colors() else None
    faces_before = len(faces)
    say(f"Surface: {len(vertices):,} vertices, {faces_before:,} faces")
    check(cancel_token)

    if segmentation is None or len(segmentation.labels) != len(xyz):
        segmentation = seg.detect_surfaces(xyz, cloud.rgb, up, say, cancel_token)
    check(cancel_token)
    planes = fit_planes(xyz, segmentation)
    spacing = segmentation.spacing or float(
        np.median(np.linalg.norm(np.diff(xyz[:2000], axis=0), axis=1))
    )
    if planes:
        areas = np.array([s.area for s in segmentation.surfaces if s.id in planes])
        sigmas = np.array([planes[s.id].sigma for s in segmentation.surfaces if s.id in planes])
        noise = float(np.average(sigmas, weights=areas))
    else:
        noise = spacing * 0.5
    noise = max(noise, spacing * 0.25)
    tolerance = DETAIL_FACTORS.get(settings.detail, 2.0) * noise
    say(f"{len(planes)} surfaces; noise {noise:.3g}, tolerance {tolerance:.3g} (cloud units)")

    voxel = spacing * 2.0
    if settings.flatten and planes:
        classes, snapped, patches = classify_vertices(
            vertices, faces, xyz, segmentation, planes, tolerance, voxel, settings.sharp_edges
        )
        vertices = snapped
    else:
        classes = np.full(len(vertices), FREE, dtype=np.int8)
        patches = 0
        if segmentation.vegetation_points:
            from scipy.spatial import cKDTree

            _, near = cKDTree(xyz).query(vertices, k=NEAREST_POINTS, workers=-1)
            veg = (segmentation.labels[near] == seg.VEGETATION).sum(axis=1) > NEAREST_POINTS // 2
            classes[veg] = VEGETATION
    share = {name: float((classes == i).mean()) for i, name in enumerate(CLASS_NAMES)}
    say(
        "Vertices: "
        + ", ".join(f"{k} {100 * s:.0f}%" for k, s in share.items() if s >= 0.005)
        + f"; {patches} relief patches"
    )
    check(cancel_token)

    per_vertex = np.full(len(vertices), tolerance)
    if settings.coarse_vegetation:
        per_vertex[classes == VEGETATION] = tolerance * VEGETATION_FACTOR
    edges, counts = _edges(faces)
    per_vertex[edges[counts == 1].reshape(-1)] *= BORDER_FACTOR
    strict = np.isin(classes, (FLAT, EDGE, CORNER, RELIEF))
    vertices, faces, colors, origin = simplify(
        vertices, faces, per_vertex, colors, say, cancel_token, strict=strict
    )
    classes = classes[origin]

    out = o3d.geometry.TriangleMesh(
        o3d.utility.Vector3dVector(vertices), o3d.utility.Vector3iVector(faces.astype(np.int32))
    )
    if colors is not None:
        out.vertex_colors = o3d.utility.Vector3dVector(colors)
    out.compute_vertex_normals()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    o3d.io.write_triangle_mesh(str(output_path), out)
    classes_path = output_path.with_name(output_path.stem + "_classes.npz")
    np.savez_compressed(classes_path, classes=classes, tolerance=tolerance, noise=noise)

    result = CleanResult(
        mesh_path=output_path,
        classes_path=classes_path,
        faces_before=faces_before,
        faces_after=len(faces),
        vertices_after=len(vertices),
        tolerance=tolerance,
        noise=noise,
        planes=len(planes),
        class_share=share,
        relief_patches=patches,
        seconds=time.monotonic() - started,
    )
    say(f"Done: {faces_before:,} → {len(faces):,} faces in {result.seconds:.0f}s")
    return result


def class_colors(classes: np.ndarray) -> np.ndarray:
    palette = np.array(CLASS_COLORS, dtype=np.float32)
    return palette[np.clip(classes, 0, len(CLASS_COLORS) - 1)]
