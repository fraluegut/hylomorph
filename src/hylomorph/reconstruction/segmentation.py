"""Finding surfaces (walls, ground, roofs) and vegetation in a point cloud.

The cloud is first put on a voxel grid about two point-spacings wide
(one averaged point per voxel), which makes every step fast and gives an
exact way back to the full cloud: each point belongs to one voxel.

Surfaces: region growing on the voxel points. Each point gets a normal
from its neighbours; neighbours join one region when their normals are
nearly parallel and each lies on the other's plane, so a wall stops at
its edge and two walls in line but apart stay separate (a global RANSAC
plane cut gently rolling ground into horizontal slices instead). Big,
flat regions are surfaces. Each surface is labelled from the angle of its normal with the
up direction: ground (lowest horizontal), top (other horizontal), wall
(vertical) or slope.

Vegetation: points not on a surface whose colour is clearly green
(excess-green index), the usual cue for trees and bushes in photos.

The result labels every point of the full cloud; the viewport colours
by it and picking a point picks its surface.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np

from hylomorph.engines.cancel import CancelToken, check
from hylomorph.reconstruction.cleaning import median_spacing

MAX_SURFACES = 40
MAX_VOXEL_POINTS = 400_000
#: A surface needs at least this share of the voxel points (and 150).
MIN_SURFACE_SHARE = 0.0007
HORIZONTAL_DEG = 20.0
VERTICAL_DEG = 70.0
GREEN_INDEX = 0.06

VEGETATION = -2
UNLABELLED = -1

KIND_COLORS = {
    "ground": (0.80, 0.62, 0.38),
    "wall": (0.35, 0.65, 0.95),
    "top": (0.95, 0.45, 0.35),
    "slope": (0.75, 0.55, 0.95),
}
VEGETATION_COLOR = (0.25, 0.85, 0.30)
UNLABELLED_COLOR = (0.45, 0.45, 0.48)


@dataclass
class Surface:
    id: int
    kind: str  # ground | wall | top | slope
    normal: np.ndarray  # unit, cloud coordinates, pointing up-ish/outwards
    offset: float  # plane: normal . x + offset = 0
    points: int = 0
    area: float = 0.0  # approx., in cloud units^2

    @property
    def label(self) -> str:
        return f"{self.kind.capitalize()} {self.id + 1}"


@dataclass
class Segmentation:
    #: Per point of the full cloud: surface id, VEGETATION or UNLABELLED.
    labels: np.ndarray
    surfaces: list[Surface] = field(default_factory=list)
    spacing: float = 0.0

    @property
    def vegetation_points(self) -> int:
        return int((self.labels == VEGETATION).sum())

    def colors(self) -> np.ndarray:
        """(n, 4) float RGBA for display: surfaces in shades of their
        kind's colour, vegetation green, the rest grey."""
        rgba = np.empty((len(self.labels), 4), dtype=np.float32)
        rgba[:] = (*UNLABELLED_COLOR, 1.0)
        rgba[self.labels == VEGETATION] = (*VEGETATION_COLOR, 1.0)
        rng = np.random.default_rng(7)
        for surface in self.surfaces:
            base = np.array(KIND_COLORS[surface.kind])
            shade = np.clip(base * rng.uniform(0.7, 1.15) + rng.uniform(-0.08, 0.08, 3), 0, 1)
            rgba[self.labels == surface.id] = (*shade, 1.0)
        return rgba


def estimate_seconds(points: int) -> float:
    return 1.0 + 4.0e-6 * points


def _voxelize(xyz: np.ndarray, voxel: float) -> tuple[np.ndarray, np.ndarray]:
    """(voxel centre points, voxel index of every input point)."""
    keys = np.floor((xyz - xyz.min(axis=0)) / voxel).astype(np.int64)
    _, inverse, counts = np.unique(keys, axis=0, return_inverse=True, return_counts=True)
    inverse = inverse.reshape(-1)
    sums = np.zeros((len(counts), 3))
    np.add.at(sums, inverse, xyz)
    return sums / counts[:, None], inverse


def _o3d(xyz: np.ndarray):
    import open3d as o3d

    cloud = o3d.geometry.PointCloud()
    cloud.points = o3d.utility.Vector3dVector(np.asarray(xyz, dtype=np.float64))
    return cloud


def _kind(normal: np.ndarray, up: np.ndarray) -> str:
    angle = np.degrees(np.arccos(min(abs(float(normal @ up)), 1.0)))
    if angle < HORIZONTAL_DEG:
        return "top"  # the lowest big one becomes "ground" afterwards
    if angle > VERTICAL_DEG:
        return "wall"
    return "slope"


def _grow_regions(
    points: np.ndarray, normals: np.ndarray, voxel: float, angle_deg: float, k: int = 12
) -> np.ndarray:
    """Region growing: neighbours join when their normals are nearly
    parallel and each lies on the other's plane. Returns a component id
    per point."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    from scipy.spatial import cKDTree

    dist, idx = cKDTree(points).query(points, k=k + 1, workers=-1)
    src = np.repeat(np.arange(len(points)), k)
    dst = idx[:, 1:].reshape(-1)
    near = dist[:, 1:].reshape(-1) < voxel * 3.0
    src, dst = src[near], dst[near]
    parallel = np.abs(np.einsum("ij,ij->i", normals[src], normals[dst])) > np.cos(
        np.radians(angle_deg)
    )
    on_plane = np.abs(np.einsum("ij,ij->i", normals[src], points[dst] - points[src])) < voxel * 0.5
    keep = parallel & on_plane
    graph = coo_matrix(
        (np.ones(int(keep.sum()), dtype=np.int8), (src[keep], dst[keep])), shape=(len(points),) * 2
    )
    _, components = connected_components(graph, directed=False)
    return components


def _fit_plane(points: np.ndarray, up: np.ndarray) -> tuple[np.ndarray, float, float]:
    """(unit normal, offset, flatness): flatness = smallest / middle
    spread, ~0 for a real plane."""
    centre = points.mean(axis=0)
    _, singular, vt = np.linalg.svd(points - centre, full_matrices=False)
    normal = vt[2]
    if normal @ up < 0:
        normal = -normal
    return normal, -float(normal @ centre), float(singular[2] / max(singular[1], 1e-12))


def detect_surfaces(
    xyz: np.ndarray,
    rgb: np.ndarray | None,
    up: np.ndarray,
    progress: Callable[[str], None] | None = None,
    cancel_token: CancelToken | None = None,
    angle_deg: float = 8.0,
) -> Segmentation:
    import open3d as o3d

    say = progress or (lambda _m: None)
    xyz = np.asarray(xyz, dtype=np.float64)
    up = np.asarray(up, dtype=np.float64)
    up = up / np.linalg.norm(up)
    n = len(xyz)
    labels = np.full(n, UNLABELLED, dtype=np.int32)
    if n < 500:
        return Segmentation(labels)

    say(f"Measuring point spacing ({n:,} points)…")
    spacing = median_spacing(xyz)
    voxel = spacing * 2.0
    points, inverse = _voxelize(xyz, voxel)
    while len(points) > MAX_VOXEL_POINTS:  # very big clouds: coarser grid
        voxel *= 1.4
        points, inverse = _voxelize(xyz, voxel)
    m = len(points)
    say(f"Working on {m:,} voxel points ({voxel:.3g} wide)")
    check(cancel_token)

    say("Estimating surface normals…")
    cloud = _o3d(points)
    cloud.estimate_normals(o3d.geometry.KDTreeSearchParamKNN(24))
    normals = np.asarray(cloud.normals)
    check(cancel_token)

    say("Growing surfaces from points with matching normals…")
    components = _grow_regions(points, normals, voxel, angle_deg)
    sizes = np.bincount(components)
    min_points = max(150, int(MIN_SURFACE_SHARE * m))
    voxel_labels = np.full(m, UNLABELLED, dtype=np.int32)
    surfaces: list[Surface] = []
    order = np.argsort(-sizes)
    members_of = np.split(np.argsort(components, kind="stable"), np.cumsum(sizes)[:-1])
    for component in order:
        if sizes[component] < min_points or len(surfaces) >= MAX_SURFACES:
            break
        members = members_of[component]
        normal, offset, flatness = _fit_plane(points[members], up)
        kind = _kind(normal, up)
        if flatness > 0.15 and kind != "top":
            continue  # a curved blob (rocks, bushes), not a surface
        surface = Surface(len(surfaces), kind, normal, offset, area=len(members) * voxel * voxel)
        voxel_labels[members] = surface.id
        surfaces.append(surface)
    check(cancel_token)

    # The ground: the lowest of the big horizontal surfaces.
    tops = [s for s in surfaces if s.kind == "top"]
    if tops:
        heights = [float(np.median(points[voxel_labels == s.id] @ up)) for s in tops]
        biggest = max(s.area for s in tops)
        candidates = [
            (h, s) for h, s in zip(heights, tops, strict=True) if s.area >= 0.25 * biggest
        ]
        min(candidates, key=lambda c: c[0])[1].kind = "ground"

    if rgb is not None and len(rgb) == n:
        say("Finding vegetation…")
        colour = np.zeros((m, 3))
        np.add.at(colour, inverse, np.asarray(rgb, dtype=np.float64))
        colour /= np.bincount(inverse, minlength=m)[:, None]
        r, g, b = colour[:, 0], colour[:, 1], colour[:, 2]
        green = (2 * g - r - b) / np.maximum(r + g + b, 1.0)
        voxel_labels[(voxel_labels == UNLABELLED) & (green > GREEN_INDEX)] = VEGETATION

    say("Labelling every point…")
    labels = voxel_labels[inverse]
    counts = np.bincount(labels[labels >= 0], minlength=len(surfaces))
    for surface in surfaces:
        surface.points = int(counts[surface.id])

    result = Segmentation(labels, surfaces, spacing)
    kinds: dict[str, int] = {}
    for surface in surfaces:
        kinds[surface.kind] = kinds.get(surface.kind, 0) + 1
    summary = ", ".join(f"{v} {k}{'s' if v > 1 else ''}" for k, v in kinds.items()) or "no surfaces"
    say(f"Found {summary}; vegetation: {result.vegetation_points:,} points")
    return result
