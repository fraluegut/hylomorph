"""Floor plans: a horizontal cut through the walls, as an architect draws it.

Only walls are drawn, cut at a height above the ground:

1. **Prepare** (once per cloud): the dense cloud in the upright map frame
   (metres with GPS or a scale), on a voxel grid about two point spacings
   wide, with a normal per voxel point. Wall points are the ones whose
   normal is horizontal. The ground under every point (a terrain grid:
   the lowest points, opened wider than a building so roofs drop out)
   gives its height above the ground, so on a slope the cut follows the
   terrain instead of running into the ground on one side and the roof
   on the other.
2. **Cut**: not a thin slice but a band a storey high around the cut
   height. Only places where wall points cover most of the band's height
   count: a wall stands through it, a car, a bush, a railing or the edge
   of a roof does not, and a window does not erase the wall around it.
   So the plan barely changes when the cut moves within a storey. Each
   point carries its wall's direction (from its normal).
3. **Directions**: buildings are mostly square; the main direction is the
   peak of the wall directions folded to 90°. Directions within a few
   degrees of it, or of its perpendicular, are snapped onto them (so walls
   come out parallel and square); others keep their own.
4. **Faces**: per direction, points at the same distance across (within
   about two voxels) are one wall face; along it, the face runs where
   there are points, and gaps wider than *Bridge gaps under* split it (a
   door or a window down to the cut), narrower ones are bridged.
5. **Walls**: two parallel faces a wall's thickness apart that overlap
   are the two sides of one wall: its thickness is measured. A face seen
   from one side only gets the default thickness, behind it as seen from
   the cameras.
6. **Corners**: wall ends near another wall's line are extended or trimmed
   to meet it, so corners close.

The plan exports as SVG (to scale, for drawing programs) and DXF (R12,
for CAD: walls as filled SOLIDs plus outlines, openings on their own
layer), in metres when the scale is known.
"""

from __future__ import annotations

import itertools
import math
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

#: Normals at most this far from horizontal (|n . up|) are walls.
WALL_NORMAL_Z = 0.3
#: A place is a wall when its wall points fill at least this share of the band's height.
WALL_COVERAGE = 0.7
#: Ground filter: windows grow up to this width (metres), wider than a building, so roofs are not ground.
GROUND_OPENING = 32.0
#: A cell is off the ground when it stands more than GROUND_DH (+ GROUND_SLOPE x the window's growth,
#: at most GROUND_DH_MAX) metres over the opened terrain.
GROUND_DH = 0.3
GROUND_SLOPE = 0.3
GROUND_DH_MAX = 3.0
MAX_PREP_POINTS = 1_500_000


@dataclass
class PlanData:
    """The cloud ready for cutting: plane coordinates (x, y, z up), normals."""

    points: np.ndarray  # (n, 3) plane coordinates
    normals: np.ndarray  # (n, 3) unit, plane axes
    spacing: float  # voxel size, plane units
    units: str
    zmin: float
    zmax: float
    floor: float  # estimated floor height
    camera_xy: np.ndarray = field(default_factory=lambda: np.zeros((0, 2)))  # to know a face's seen side
    #: Height of each point above the ground under it; None: above `floor`.
    above_ground: np.ndarray | None = None

    @property
    def heights(self) -> np.ndarray:
        """Height of every point above the ground."""
        return self.above_ground if self.above_ground is not None else self.points[:, 2] - self.floor

    @property
    def top(self) -> float:
        """The highest point above the ground."""
        return float(self.heights.max()) if len(self.points) else 0.0

    @property
    def metres(self) -> bool:
        return self.units == "m"

    @property
    def too_coarse(self) -> bool:
        """Points further apart than ~6 cm: walls barely show."""
        return self.metres and self.spacing > 0.06


@dataclass
class PlanSettings:
    height: float = 0.0  # cut height above the ground, plane units
    slab: float = 0.0  # height of the band around the cut; 0 = automatic
    snap: bool = True  # square walls onto the main directions
    snap_deg: float = 10.0
    min_length: float = 0.0  # shortest wall kept; 0 = automatic
    gap: float = 0.0  # gaps narrower than this are bridged; 0 = automatic
    thickness: float = 0.0  # walls seen from one side; 0 = automatic
    max_thickness: float = 0.0  # two faces further apart are two walls; 0 = automatic
    join_corners: bool = True


@dataclass
class Wall:
    a: tuple[float, float]  # centreline ends, plane x, y
    b: tuple[float, float]
    thickness: float
    measured: bool  # both faces seen

    @property
    def length(self) -> float:
        return math.dist(self.a, self.b)

    def polygon(self) -> np.ndarray:
        a, b = np.array(self.a), np.array(self.b)
        d = b - a
        n = np.array([-d[1], d[0]]) / max(np.linalg.norm(d), 1e-12) * self.thickness / 2
        return np.array([a + n, b + n, b - n, a - n])


@dataclass
class Opening:
    a: tuple[float, float]
    b: tuple[float, float]

    @property
    def width(self) -> float:
        return math.dist(self.a, self.b)


@dataclass
class FloorPlan:
    walls: list[Wall]
    openings: list[Opening]
    cut_points: np.ndarray  # (n, 2): the points in the band, seen from above, for context
    wall_points: np.ndarray  # (m, 2): the wall points used, seen from above
    height: float  # absolute height of the cut over the floor found (the cut follows the ground)
    units: str
    main_direction: float  # degrees from +x
    seconds: float = 0.0

    @property
    def bounds(self) -> tuple[float, float, float, float]:
        """Around the walls (and the wall points); the whole cut without walls."""
        walls = [w.polygon() for w in self.walls]
        pts = (walls + [self.wall_points]) if walls else [self.cut_points]
        allp = np.vstack([p for p in pts if len(p)]) if any(len(p) for p in pts) else np.zeros((1, 2))
        return float(allp[:, 0].min()), float(allp[:, 1].min()), float(allp[:, 0].max()), float(allp[:, 1].max())

    @property
    def total_length(self) -> float:
        return sum(w.length for w in self.walls)


@dataclass
class Overlay:
    """A plan to draw over the model, in plane coordinates."""

    walls: list[tuple[np.ndarray, bool]]  # (8, 3) prism (footprint at the floor, then at the cut), measured
    openings: np.ndarray  # (k, 2, 3) at the cut
    plane: np.ndarray | None  # (4, 3) the cutting plane, around the cut
    opacity: float
    section: float | None  # hide the model above this height


def overlay(plan: FloorPlan, data: PlanData, slab: float, opacity: float, show: bool, section: bool) -> Overlay:
    """The plan as 3D shapes: each wall stands from the floor (or just
    under the cut, when cutting below the floor found) up to the cut."""
    top = plan.height
    bottom = min(data.floor, top - max(slab, data.spacing))
    walls: list[tuple[np.ndarray, bool]] = []
    openings = np.zeros((0, 2, 3))
    quad = None
    if show:
        for w in plan.walls:
            foot = w.polygon()
            walls.append((np.r_[np.c_[foot, np.full(4, bottom)], np.c_[foot, np.full(4, top)]], w.measured))
        openings = np.array([[[*o.a, top], [*o.b, top]] for o in plan.openings]).reshape(-1, 2, 3)
        xy = data.points[:, :2]
        (x0, y0), (x1, y1) = xy.min(axis=0), xy.max(axis=0)
        m = 0.05 * max(x1 - x0, y1 - y0)
        quad = np.array([[x0 - m, y0 - m, top], [x1 + m, y0 - m, top], [x1 + m, y1 + m, top], [x0 - m, y1 + m, top]])
    return Overlay(walls, openings, quad, opacity, top if section else None)


# ------------------------------------------------------------------ prepare


def prepare(xyz: np.ndarray, frame, camera_centres: np.ndarray | None = None, progress=None,
            region: np.ndarray | None = None) -> PlanData:
    """Plane coordinates, voxel grid and normals of the dense cloud
    (`frame`: a mapping.MapFrame, upright); only inside `region` (the
    region box's 8 corners, cloud coordinates) when given."""
    import open3d as o3d

    from hylomorph.reconstruction.mapping import inside_box

    say = progress or (lambda _m: None)
    xyz = np.asarray(xyz, dtype=np.float64)
    if region is not None:
        xyz = xyz[inside_box(region, xyz)]
        if len(xyz) < 100:
            raise ValueError("Too few dense cloud points inside the region")
    plane = frame.to_plane(xyz)
    say(f"Preparing {len(plane):,} points…")
    rng = np.random.default_rng(0)
    # Neighbour distances in the whole cloud (a subsample would be sparser).
    tree = o3d.geometry.KDTreeFlann(_cloud(plane))
    sample = plane[rng.choice(len(plane), min(len(plane), 4000), replace=False)]
    d = [math.sqrt(tree.search_knn_vector_3d(p, 2)[2][1]) for p in sample]
    spacing = float(np.median(d)) * 1.5 if d else 0.01
    voxel = spacing
    points = _voxelize(plane, voxel)
    while len(points) > MAX_PREP_POINTS:
        voxel *= 1.3
        points = _voxelize(plane, voxel)
    say(f"Normals of {len(points):,} points…")
    cloud = _cloud(points)
    cloud.estimate_normals(o3d.geometry.KDTreeSearchParamKNN(20))
    normals = np.asarray(cloud.normals)
    z = points[:, 2]
    # floor: the lowest big horizontal layer
    flat = np.abs(normals[:, 2]) > 0.9
    zs = z[flat] if flat.sum() > 100 else z
    floor = float(np.percentile(zs, 5))
    cams = np.zeros((0, 2))
    if camera_centres is not None and len(camera_centres):
        cams = frame.to_plane(np.asarray(camera_centres, dtype=np.float64))[:, :2]
    say("Finding the ground…")
    unit = 1.0 if frame.units == "m" else voxel / 0.01
    ground = _ground(points, normals, voxel, unit)
    return PlanData(points, normals, voxel, frame.units, float(z.min()), float(z.max()), floor, cams,
                    points[:, 2] - ground)


def _ground(points: np.ndarray, normals: np.ndarray, voxel: float, unit: float) -> np.ndarray:
    """Ground height under every point.

    A grid of the lowest nearly flat point per cell is filtered the way
    airborne scans are (progressive morphological filter, Zhang et al.
    2003): opened with windows growing up to a building's width, a cell
    is off the ground once it stands higher above the opened surface
    than the terrain's slope could explain at that window. Cars go at
    the small windows, houses at the large ones. The ground is the cells
    left, as seen; under what was taken off it is interpolated from the
    ground around it.
    """
    from scipy import ndimage

    cell = max(0.5 * unit, 4 * voxel)
    xy = points[:, :2]
    origin = xy.min(axis=0)
    ij = np.floor((xy - origin) / cell).astype(np.int64)
    shape = tuple(ij.max(axis=0) + 1)
    flat = np.abs(normals[:, 2]) > 0.8
    use = flat if flat.sum() > 100 else np.ones(len(points), bool)
    grid = np.full(shape, np.inf)
    np.minimum.at(grid, (ij[use, 0], ij[use, 1]), points[use, 2])
    seen = np.isfinite(grid)
    if not seen.any():
        return np.full(len(points), float(points[:, 2].min()))
    if not seen.all():
        nearest = ndimage.distance_transform_edt(~seen, return_distances=False, return_indices=True)
        grid = grid[tuple(nearest)]
    ground = seen.copy()
    surface = grid.copy()
    previous = 0.0
    window = 1.0 * unit
    while True:
        size = max(3, round(window / cell) | 1)
        opened = ndimage.grey_opening(surface, size=(size, size), mode="nearest")
        rise = min(GROUND_DH * unit + GROUND_SLOPE * (window - previous), GROUND_DH_MAX * unit)
        ground &= surface - opened <= rise
        surface = opened
        if window >= GROUND_OPENING * unit:
            break
        previous, window = window, min(2 * window, GROUND_OPENING * unit)
    if ground.sum() >= 3 and not ground.all():
        from scipy.interpolate import griddata

        gi = np.argwhere(ground)
        holes = np.argwhere(~ground)
        filled = griddata(gi, grid[ground], holes, method="linear")
        miss = ~np.isfinite(filled)
        if miss.any():
            filled[miss] = griddata(gi, grid[ground], holes[miss], method="nearest")
        grid = grid.copy()
        grid[~ground] = filled
    return ndimage.uniform_filter(grid, size=3, mode="nearest")[ij[:, 0], ij[:, 1]]


def _voxelize(points: np.ndarray, voxel: float) -> np.ndarray:
    keys = np.floor(points / voxel).astype(np.int64)
    _, inverse, counts = np.unique(keys, axis=0, return_inverse=True, return_counts=True)
    inverse = inverse.ravel()
    sums = np.zeros((len(counts), 3))
    np.add.at(sums, inverse, points)
    return sums / counts[:, None]


def _cloud(points: np.ndarray):
    import open3d as o3d

    cloud = o3d.geometry.PointCloud()
    cloud.points = o3d.utility.Vector3dVector(np.asarray(points, dtype=np.float64))
    return cloud


def defaults(data: PlanData) -> PlanSettings:
    """Sensible settings for this cloud: metric when the scale is known,
    else relative to the voxel size."""
    if data.metres:
        unit = 1.0
    else:  # no scale: assume the cloud's spacing is about a centimetre
        unit = data.spacing / 0.01
    # a storey-high band from half a metre (over kerbs, steps and most
    # bushes) up, cut at its middle: about window height
    return PlanSettings(height=1.5 * unit, slab=max(2.0 * unit, 10 * data.spacing),
                        min_length=0.3 * unit, gap=0.5 * unit, thickness=0.2 * unit, max_thickness=0.7 * unit)


# ---------------------------------------------------------------------- cut


def _resolve(data: PlanData, s: PlanSettings) -> PlanSettings:
    d = defaults(data)
    return PlanSettings(
        height=s.height, slab=s.slab or d.slab, snap=s.snap, snap_deg=s.snap_deg,
        min_length=s.min_length or d.min_length, gap=s.gap or d.gap, thickness=s.thickness or d.thickness,
        max_thickness=s.max_thickness or d.max_thickness, join_corners=s.join_corners)


def floor_plan(data: PlanData, settings: PlanSettings) -> FloorPlan:
    started = time.monotonic()
    s = _resolve(data, settings)
    h = data.heights
    in_band = np.abs(h - s.height) <= s.slab / 2
    cut = data.points[in_band]
    normals = data.normals[in_band]
    walls_mask = np.abs(normals[:, 2]) < WALL_NORMAL_Z
    walls_mask[walls_mask] = _standing(cut[walls_mask, :2], h[in_band][walls_mask], s, data.spacing)
    q = cut[walls_mask, :2]
    n2 = normals[walls_mask, :2]
    n2 = n2 / np.maximum(np.linalg.norm(n2, axis=1, keepdims=True), 1e-12)
    absolute = data.floor + s.height
    empty = FloorPlan([], [], _top_view(cut[:, :2], data.spacing), _top_view(q, data.spacing), absolute,
                      data.units, 0.0)
    if len(q) < 10:
        empty.seconds = time.monotonic() - started
        return empty

    # wall direction of each point: the line's normal angle, folded to [0, 180)
    phi = np.degrees(np.arctan2(n2[:, 1], n2[:, 0])) % 180.0
    folded = phi % 90.0
    hist = np.bincount(np.round(folded).astype(int) % 90, minlength=90).astype(float)
    hist = np.convolve(np.r_[hist[-3:], hist, hist[:3]], np.ones(5) / 5, mode="same")[3:-3]
    main = float(np.argmax(hist))
    # refine: mean of folded angles near the peak (circular on 90°)
    near = np.abs((folded - main + 45) % 90 - 45) < 4
    if near.any():
        main = (main + float(np.mean((folded[near] - main + 45) % 90 - 45))) % 90
    if s.snap:
        targets = np.array([main, main + 90.0]) % 180
        diff = np.abs((phi[:, None] - targets[None, :] + 90) % 180 - 90)
        k = np.argmin(diff, axis=1)
        snapped = diff[np.arange(len(phi)), k] <= s.snap_deg
        phi = np.where(snapped, targets[k], np.round(phi / 3) * 3 % 180)
    else:
        phi = np.round(phi / 3) * 3 % 180

    faces = []  # (phi, rho, t0, t1, count)
    openings: list[Opening] = []
    tol = 2.5 * data.spacing  # one face: points this close across it
    for angle in np.unique(phi):
        idx = np.flatnonzero(phi == angle)
        if len(idx) < 5:
            continue
        rad = math.radians(angle)
        nrm = np.array([math.cos(rad), math.sin(rad)])
        along = np.array([-math.sin(rad), math.cos(rad)])
        rho = q[idx] @ nrm
        t = q[idx] @ along
        order = np.argsort(rho)
        rho, t = rho[order], t[order]
        breaks = np.flatnonzero(np.diff(rho) > tol)
        for part_r, part_t in zip(np.split(rho, breaks + 1), np.split(t, breaks + 1), strict=True):
            if len(part_r) < 5:
                continue
            r0 = float(np.median(part_r))
            ts = np.sort(part_t)
            gaps = np.flatnonzero(np.diff(ts) > s.gap)
            runs = np.split(ts, gaps + 1)
            kept = []
            for run in runs:
                length = float(run[-1] - run[0])
                # dense enough: points every few voxels along it
                if length >= s.min_length and len(run) >= max(5, 0.15 * length / data.spacing):
                    kept.append((float(run[0]), float(run[-1]), len(run)))
            for (a0, a1, count) in kept:
                faces.append((float(angle), r0, a0, a1, count))
            for (_a0, a1, _c), (b0, _b1, _c2) in itertools.pairwise(kept):
                width = b0 - a1
                if s.gap <= width <= 6 * s.gap:  # a door or window, not a missing wall
                    p0 = r0 * nrm + a1 * along
                    p1 = r0 * nrm + b0 * along
                    openings.append(Opening(tuple(p0), tuple(p1)))

    walls = _pair_faces(faces, s, data)
    if s.join_corners:
        _join_corners(walls, s)
    plan = FloorPlan(walls, openings, empty.cut_points, empty.wall_points, absolute, data.units, float(main),
                     time.monotonic() - started)
    return plan


def _standing(xy: np.ndarray, h: np.ndarray, s: PlanSettings, spacing: float) -> np.ndarray:
    """Which wall points stand where wall points fill most of the band's
    height and reach its top (per small column, seen from above): a
    wall, not a car, a bush or the edge of a roof."""
    if not len(xy):
        return np.zeros(0, bool)
    cell = 2.0 * spacing
    bins = max(4, min(40, int(s.slab / (2.0 * spacing))))
    col = np.floor(xy / cell).astype(np.int64)
    zb = np.clip(((h - (s.height - s.slab / 2)) / s.slab * bins).astype(np.int64), 0, bins - 1)
    filled = np.unique(np.c_[col, zb], axis=0)
    # a column also counts its neighbours' heights: a face wobbles over a column's width
    spread = np.vstack([filled + (dx, dy, 0) for dx in (-1, 0, 1) for dy in (-1, 0, 1)])
    spread = np.unique(spread, axis=0)
    columns, inverse, count = np.unique(spread[:, :2], axis=0, return_inverse=True, return_counts=True)
    # and it reaches the band's top: a car or a bush stops short of it
    top = np.bincount(inverse.ravel(), weights=spread[:, 2] >= bins - max(2, bins // 4), minlength=len(columns))
    ok = (count / bins >= WALL_COVERAGE) & (top >= max(1, bins // 8))
    # look each point's column up: a key in the same order as the sorted rows
    x0, y0, width = col[:, 0].min() - 2, col[:, 1].min() - 2, int(np.ptp(col[:, 1])) + 5

    def key(c: np.ndarray) -> np.ndarray:
        return (c[:, 0] - x0) * width + (c[:, 1] - y0)

    at = np.searchsorted(key(columns), key(col))
    return ok[at]


def _top_view(xy: np.ndarray, spacing: float) -> np.ndarray:
    """Points seen from above: one per voxel-wide cell."""
    if not len(xy):
        return xy.reshape(0, 2)
    _, first = np.unique(np.floor(xy / spacing).astype(np.int64), axis=0, return_index=True)
    return xy[first]


def _pair_faces(faces: list, s: PlanSettings, data: PlanData) -> list[Wall]:
    """Two parallel faces a wall's thickness apart, overlapping: one wall."""
    used = [False] * len(faces)
    walls: list[Wall] = []
    min_thick = max(2.5 * data.spacing, 0.02 * (1 if data.metres else data.spacing / 0.01))
    candidates = []
    for i, fi in enumerate(faces):
        for j in range(i + 1, len(faces)):
            fj = faces[j]
            if fi[0] != fj[0]:
                continue
            gap = abs(fi[1] - fj[1])
            if not min_thick <= gap <= s.max_thickness:
                continue
            overlap = min(fi[3], fj[3]) - max(fi[2], fj[2])
            shorter = min(fi[3] - fi[2], fj[3] - fj[2])
            if overlap >= 0.5 * shorter:
                candidates.append((gap, i, j))
    for _gap, i, j in sorted(candidates):
        if used[i] or used[j]:
            continue
        used[i] = used[j] = True
        fi, fj = faces[i], faces[j]
        angle = fi[0]
        rho = (fi[1] + fj[1]) / 2
        walls.append(_wall(angle, rho, min(fi[2], fj[2]), max(fi[3], fj[3]), abs(fi[1] - fj[1]), True))
    for i, f in enumerate(faces):
        if used[i]:
            continue
        angle, rho, t0, t1, _count = f
        # the wall lies behind the face as seen from the cameras
        rad = math.radians(angle)
        nrm = np.array([math.cos(rad), math.sin(rad)])
        side = 1.0
        if len(data.camera_xy):
            mid_t = (t0 + t1) / 2
            mid = rho * nrm + mid_t * np.array([-math.sin(rad), math.cos(rad)])
            seen = np.sign((data.camera_xy - mid) @ nrm)
            side = -1.0 if seen.sum() >= 0 else 1.0  # away from where the cameras are
        walls.append(_wall(angle, rho + side * s.thickness / 2, t0, t1, s.thickness, False))
    return walls


def _wall(angle: float, rho: float, t0: float, t1: float, thickness: float, measured: bool) -> Wall:
    rad = math.radians(angle)
    nrm = np.array([math.cos(rad), math.sin(rad)])
    along = np.array([-math.sin(rad), math.cos(rad)])
    a = rho * nrm + t0 * along
    b = rho * nrm + t1 * along
    return Wall((float(a[0]), float(a[1])), (float(b[0]), float(b[1])), float(thickness), measured)


def _join_corners(walls: list[Wall], s: PlanSettings) -> None:
    """Extend or trim wall ends onto a crossing wall's line, when the end
    is near it: corners and T-junctions close."""
    reach = max(s.gap, 2 * s.thickness)
    for w in walls:
        for end in ("a", "b"):
            p = np.array(getattr(w, end))
            other_end = np.array(w.b if end == "a" else w.a)
            d = p - other_end
            length = np.linalg.norm(d)
            if length < 1e-9:
                continue
            d /= length
            best = None
            for o in walls:
                if o is w:
                    continue
                oa, ob = np.array(o.a), np.array(o.b)
                od = ob - oa
                olen = np.linalg.norm(od)
                if olen < 1e-9:
                    continue
                od /= olen
                if abs(float(d @ od)) > 0.5:  # nearly parallel: not a corner
                    continue
                # intersection of this wall's line with the other's centreline
                m = np.array([d, -od]).T
                try:
                    u, v = np.linalg.solve(m, oa - p)
                except np.linalg.LinAlgError:
                    continue
                if abs(u) > reach + o.thickness or not (-reach <= v <= olen + reach):
                    continue
                if best is None or abs(u) < abs(best[0]):
                    best = (u, o.thickness)
            if best is not None:
                u, thick = best
                new = p + d * (u + thick / 2)
                if np.linalg.norm(new - other_end) > 1e-6:
                    setattr(w, end, (float(new[0]), float(new[1])))


# ------------------------------------------------------------------- export


def _scale_label(units: str) -> str:
    return "m" if units == "m" else "units"


def export_svg(plan: FloorPlan, path: Path, scale: int = 100, title: str = "") -> Path:
    """The plan to scale (1:scale on paper, in mm) when in metres."""
    xmin, ymin, xmax, ymax = plan.bounds
    margin = 0.06 * max(xmax - xmin, ymax - ymin, 1e-9)
    xmin, ymin, xmax, ymax = xmin - margin, ymin - margin, xmax + margin, ymax + margin
    mm = 1000.0 / scale if plan.units == "m" else 1000.0 / max(xmax - xmin, 1e-9)  # paper mm per unit
    width, height = (xmax - xmin) * mm, (ymax - ymin) * mm

    def pt(x: float, y: float) -> str:
        return f"{(x - xmin) * mm:.2f},{(ymax - y) * mm:.2f}"

    lines = [
        '<?xml version="1.0" encoding="UTF-8"?>',
        (f'<svg xmlns="http://www.w3.org/2000/svg" width="{width:.1f}mm" height="{height + 14:.1f}mm" '
        f'viewBox="0 0 {width:.2f} {height + 14:.2f}">'),
        f'<title>{_esc(title or "Floor plan")}</title>',
        '<rect x="0" y="0" width="100%" height="100%" fill="white"/>',
        '<g id="walls" fill="#111" stroke="#111" stroke-width="0.25">',
    ]
    for w in plan.walls:
        poly = " ".join(pt(x, y) for x, y in w.polygon())
        lines.append(f'<polygon points="{poly}"/>')
    lines.append("</g>")
    lines.append('<g id="openings" stroke="#888" stroke-width="0.25" stroke-dasharray="1.5,1" fill="none">')
    for o in plan.openings:
        lines.append(f'<line x1="{pt(*o.a).split(",")[0]}" y1="{pt(*o.a).split(",")[1]}" '
                     f'x2="{pt(*o.b).split(",")[0]}" y2="{pt(*o.b).split(",")[1]}"/>')
    lines.append("</g>")
    # scale bar
    bar_units = _nice_length((xmax - xmin) / 4)
    bar = bar_units * mm
    y = height + 8
    lines.append(f'<g id="scale" font-family="sans-serif" font-size="3"><rect x="5" y="{y:.1f}" '
                 f'width="{bar:.2f}" height="1.5" fill="#111"/>'
                 f'<text x="{5 + bar + 2:.1f}" y="{y + 1.5:.1f}">{bar_units:g} {_scale_label(plan.units)}'
                 f'{f"  ·  1:{scale}" if plan.units == "m" else ""}  ·  cut at {plan.height:.2f} '
                 f'{_scale_label(plan.units)}</text></g>')
    lines.append("</svg>")
    path.write_text("\n".join(lines))
    return path


def _esc(text: str) -> str:
    return text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def _nice_length(value: float) -> float:
    exp = math.floor(math.log10(max(value, 1e-12)))
    for m in (1, 2, 5, 10):
        if m * 10**exp >= value:
            return float(m * 10**exp)
    return float(10 ** (exp + 1))


def export_dxf(plan: FloorPlan, path: Path) -> Path:
    """AutoCAD R12 DXF in plan units (metres with a scale): layer WALLS
    (filled SOLIDs and closed outlines), OPENINGS (lines), CUT_POINTS
    omitted."""
    out = ["0", "SECTION", "2", "HEADER", "9", "$ACADVER", "1", "AC1009", "0", "ENDSEC",
           "0", "SECTION", "2", "TABLES", "0", "TABLE", "2", "LAYER", "70", "2"]
    for name, colour in (("WALLS", 7), ("OPENINGS", 8)):
        out += ["0", "LAYER", "2", name, "70", "0", "62", str(colour), "6", "CONTINUOUS"]
    out += ["0", "ENDTAB", "0", "ENDSEC", "0", "SECTION", "2", "ENTITIES"]
    for w in plan.walls:
        p = w.polygon()
        solid = ["0", "SOLID", "8", "WALLS"]
        for k, (x, y) in zip((10, 11, 13, 12), p, strict=True):  # SOLID corner order 1, 2, 4, 3
            solid += [str(k), f"{x:.4f}", str(k + 10), f"{y:.4f}", str(k + 20), "0.0"]
        out += solid
        out += ["0", "POLYLINE", "8", "WALLS", "66", "1", "70", "1"]
        for x, y in p:
            out += ["0", "VERTEX", "8", "WALLS", "10", f"{x:.4f}", "20", f"{y:.4f}", "30", "0.0"]
        out += ["0", "SEQEND", "8", "WALLS"]
    for o in plan.openings:
        out += ["0", "LINE", "8", "OPENINGS", "10", f"{o.a[0]:.4f}", "20", f"{o.a[1]:.4f}", "30", "0.0",
                "11", f"{o.b[0]:.4f}", "21", f"{o.b[1]:.4f}", "31", "0.0"]
    out += ["0", "ENDSEC", "0", "EOF"]
    path.write_text("\n".join(out) + "\n")
    return path
