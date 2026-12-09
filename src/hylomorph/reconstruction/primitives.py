"""A point cloud as a few simple objects: planes with a relief map.

Every surface that `segmentation` finds becomes a *patch*: its plane
(origin and two in-plane axes), a grid of cells on that plane, and per
cell the height of the points above the plane (quantised to `step`) and
their colour. Empty cells are the outline of the patch. Points that lie
off every surface but close above one (the relief of a stone, a moulding)
are folded into that patch's height map, as long as they fall inside its
outline. What is left (overhangs, loose objects) stays as plain points,
thinned to the cell size.

Plane + outline + relief rebuilds the cloud to within half a cell across
and half a step in depth, so the loss is a parameter, not a side effect;
`compare` measures it against the original and against thinning the
cloud to the same cell size (the simple way to make a cloud smaller).
"""

from __future__ import annotations

import io
from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np

from hylomorph.reconstruction import segmentation as seg

#: Points this far off a plane (in cells) can still be relief on it.
MAX_RELIEF_CELLS = 12.0
EMPTY = np.iinfo(np.int16).min
#: A rectangle this close to the plane's axes is made square to them.
RECTANGLE_SNAP_DEG = 12.0
#: Two planes this close in angle (and within three thresholds: the slabs
#: RANSAC cuts from one thick wall) are one.
MERGE_DEG = 3.0


@dataclass
class Patch:
    surface_id: int
    kind: str
    origin: np.ndarray  # 3D point of cell (0, 0)'s corner
    u: np.ndarray  # unit in-plane axis (columns)
    v: np.ndarray  # unit in-plane axis (rows)
    normal: np.ndarray
    cell: float
    step: float
    height: np.ndarray  # (rows, cols) int16, height / step; EMPTY outside the outline
    rgb: np.ndarray | None = None  # (rows, cols, 3) uint8

    @property
    def cells(self) -> int:
        return int((self.height != EMPTY).sum())

    def outlines(
        self,
        tolerance: float | None = None,
        min_area: float | None = None,
        close: float | None = None,
        shape: str = "polygon",
        mask: np.ndarray | None = None,
    ) -> list[tuple[np.ndarray, list[np.ndarray]]]:
        """The patch as simple polygons in its plane: [(outer, [holes])],
        each ring (k, 2) in plane units along `u`, `v` from `origin`.
        Gaps narrower than `close` (default two cells) are closed first;
        rings are simplified to `tolerance` (default two cells); pieces and
        holes smaller than `min_area` (default 25 cells) are dropped.
        `shape`: "polygon" (the simplified outline), "hull" (its convex
        hull) or "rectangle" (the smallest rectangle around it, square to
        the plane's axes when nearly so). `mask` (default: the cells with
        points) is the footprint to outline, e.g. from `connect`."""
        import cv2

        tolerance = tolerance or 2.0 * self.cell
        min_area = min_area or 25.0 * self.cell**2
        k = 2 * max(1, round((close or 2.0 * self.cell) / self.cell)) + 1
        mask = (self.height != EMPTY if mask is None else mask).astype(np.uint8)
        mask = cv2.morphologyEx(
            mask, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
        )
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        contours, hierarchy = cv2.findContours(mask, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
        if hierarchy is None:
            return []

        def ring(c: np.ndarray) -> np.ndarray | None:
            if abs(cv2.contourArea(c)) * self.cell**2 < min_area:
                return None
            if shape == "rectangle":
                (cx, cy), (w, h), angle = cv2.minAreaRect(c)
                if min(angle % 90, 90 - angle % 90) < RECTANGLE_SNAP_DEG:
                    x, y, w, h = cv2.boundingRect(c)
                    c = np.array(
                        [[x, y], [x + w - 1, y], [x + w - 1, y + h - 1], [x, y + h - 1]], np.float64
                    )
                else:
                    c = cv2.boxPoints(((cx, cy), (w, h), angle)).astype(np.float64)
            else:
                if shape == "hull":
                    c = cv2.convexHull(c)
                c = cv2.approxPolyDP(c, tolerance / self.cell, True)[:, 0, :].astype(np.float64)
            if len(c) < 3:
                return None
            return (c + 0.5) * self.cell  # pixel centres -> plane units

        shapes = []
        for i, (_next, _prev, child, parent) in enumerate(hierarchy[0]):
            if parent != -1:
                continue
            outer = ring(contours[i])
            if outer is None:
                continue
            holes = []
            while child != -1:
                hole = ring(contours[child])
                if hole is not None:
                    holes.append(hole)
                child = hierarchy[0][child][0]
            shapes.append((outer, holes))
        return shapes

    def points(self) -> tuple[np.ndarray, np.ndarray | None]:
        rows, cols = np.nonzero(self.height != EMPTY)
        h = self.height[rows, cols].astype(np.float64) * self.step
        xyz = (
            self.origin
            + np.outer((cols + 0.5) * self.cell, self.u)
            + np.outer((rows + 0.5) * self.cell, self.v)
            + np.outer(h, self.normal)
        )
        rgb = self.rgb[rows, cols] if self.rgb is not None else None
        return xyz, rgb


@dataclass
class Parametric:
    patches: list[Patch] = field(default_factory=list)
    rest_xyz: np.ndarray = field(default_factory=lambda: np.zeros((0, 3), np.float32))
    rest_rgb: np.ndarray | None = None
    cell: float = 0.0
    step: float = 0.0

    def points(self) -> tuple[np.ndarray, np.ndarray | None]:
        parts = [p.points() for p in self.patches]
        xyz = np.concatenate([x for x, _ in parts] + [self.rest_xyz.astype(np.float64)])
        if self.rest_rgb is None or any(c is None for _, c in parts):
            return xyz, None
        return xyz, np.concatenate([c for _, c in parts] + [self.rest_rgb])

    def to_bytes(self, colour_quality: int | None = 90) -> bytes:
        """Compressed: heights and loose points by zlib, each patch's
        colour as a WebP image (`colour_quality` None: lossless)."""
        import cv2

        arrays: dict[str, np.ndarray] = {
            "rest_xyz": self.rest_xyz.astype(np.float32),
            "scale": np.array([self.cell, self.step]),
        }
        if self.rest_rgb is not None:
            arrays["rest_rgb"] = self.rest_rgb
        for i, p in enumerate(self.patches):
            arrays[f"p{i}_frame"] = np.concatenate([p.origin, p.u, p.v, p.normal])
            arrays[f"p{i}_height"] = p.height
            arrays[f"p{i}_id"] = np.array([p.surface_id])
            arrays[f"p{i}_kind"] = np.array(p.kind)
            if p.rgb is not None:
                params = (
                    [cv2.IMWRITE_WEBP_QUALITY, 101]
                    if colour_quality is None
                    else [cv2.IMWRITE_WEBP_QUALITY, colour_quality]
                )
                ok, encoded = cv2.imencode(".webp", p.rgb[:, :, ::-1], params)
                arrays[f"p{i}_rgb"] = encoded if ok else p.rgb
        buffer = io.BytesIO()
        np.savez_compressed(buffer, **arrays)
        return buffer.getvalue()

    @classmethod
    def from_bytes(cls, data: bytes) -> Parametric:
        import cv2

        with np.load(io.BytesIO(data)) as f:
            cell, step = (float(x) for x in f["scale"])
            patches = []
            i = 0
            while f"p{i}_frame" in f:
                origin, u, v, normal = f[f"p{i}_frame"].reshape(4, 3)
                height = f[f"p{i}_height"]
                rgb = None
                if f"p{i}_rgb" in f:
                    rgb = f[f"p{i}_rgb"]
                    if rgb.ndim < 3:  # WebP bytes
                        rgb = cv2.imdecode(rgb, cv2.IMREAD_COLOR)[:, :, ::-1].copy()
                patches.append(
                    Patch(
                        int(f[f"p{i}_id"][0]),
                        str(f[f"p{i}_kind"]),
                        origin,
                        u,
                        v,
                        normal,
                        cell,
                        step,
                        height,
                        rgb,
                    )
                )
                i += 1
            rest_rgb = f.get("rest_rgb")
            return cls(patches, f["rest_xyz"], rest_rgb, cell, step)


def _axes(normal: np.ndarray, up: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """In-plane axes: u horizontal where the plane allows it, v up-ish."""
    u = np.cross(up, normal)
    if np.linalg.norm(u) < 1e-3:  # horizontal plane: any u
        u = np.cross([1.0, 0.0, 0.0], normal)
        if np.linalg.norm(u) < 1e-3:
            u = np.cross([0.0, 1.0, 0.0], normal)
    u /= np.linalg.norm(u)
    v = np.cross(normal, u)
    return u, v


def _grid_means(
    rows: np.ndarray, cols: np.ndarray, shape: tuple[int, int], values: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    flat = rows * shape[1] + cols
    count = np.bincount(flat, minlength=shape[0] * shape[1])
    sums = np.stack(
        [np.bincount(flat, values[:, k], minlength=count.size) for k in range(values.shape[1])], 1
    )
    return sums / np.maximum(count, 1)[:, None], count


def _grid_medians(flat: np.ndarray, size: int, values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(median of `values` per cell, count per cell) for cell ids `flat`."""
    order = np.lexsort((values, flat))
    count = np.bincount(flat, minlength=size)
    start = np.concatenate([[0], np.cumsum(count)[:-1]])
    median = np.zeros(size)
    filled = count > 0
    lo = start[filled] + (count[filled] - 1) // 2
    hi = start[filled] + count[filled] // 2
    median[filled] = 0.5 * (values[order[lo]] + values[order[hi]])
    return median, count


def parametrize(
    xyz: np.ndarray,
    rgb: np.ndarray | None,
    segmentation: seg.Segmentation,
    up: np.ndarray,
    cell: float | None = None,
    step: float | None = None,
    max_error: float | None = None,
    progress: Callable[[str], None] | None = None,
) -> Parametric:
    """Planes + relief maps for the surfaces of `segmentation`; `cell`
    (default: two point spacings) is the size across, `step` (default:
    half a spacing) the depth resolution. A point further than
    `max_error` (default: one cell) from its cell's height (a second
    layer: an overhang, the far side of an edge) is kept loose instead,
    so no point is lost by more than that."""
    say = progress or (lambda _m: None)
    xyz = np.asarray(xyz, dtype=np.float64)
    up = np.asarray(up, dtype=np.float64) / np.linalg.norm(up)
    spacing = segmentation.spacing or 0.01
    cell = cell or 2.0 * spacing
    step = step or 0.5 * spacing
    labels = segmentation.labels
    owner = labels.copy()  # surface each point ends up on (or < 0)
    free = np.nonzero(labels < 0)[0]
    reach = MAX_RELIEF_CELLS * cell
    max_error = max_error or cell

    frames = []
    for surface in segmentation.surfaces:
        members = xyz[labels == surface.id]
        if len(members) < 30:
            continue
        normal = surface.normal / np.linalg.norm(surface.normal)
        u, v = _axes(normal, up)
        centre = np.median(members, axis=0)
        d = members - centre
        a, b = d @ u, d @ v
        lo = np.array([a.min(), b.min()])
        shape = (int((b.max() - lo[1]) / cell) + 1, int((a.max() - lo[0]) / cell) + 1)
        mask = np.zeros(shape, bool)
        mask[((b - lo[1]) / cell).astype(int), ((a - lo[0]) / cell).astype(int)] = True
        frames.append((surface, normal, u, v, centre, lo, shape, mask))

    # Relief: free points close above a plane and inside its outline.
    if len(free) and frames:
        say(f"Folding {len(free):,} loose points into the planes they stand on…")
        best = np.full(len(free), np.inf)
        p = xyz[free]
        for surface, normal, u, v, centre, lo, shape, mask in frames:
            d = p - centre
            dist = np.abs(d @ normal)
            col = np.floor((d @ u - lo[0]) / cell).astype(int)
            row = np.floor((d @ v - lo[1]) / cell).astype(int)
            inside = (row >= 0) & (row < shape[0]) & (col >= 0) & (col < shape[1])
            near = inside & (dist < reach) & (dist < best)
            near[near] = mask[row[near], col[near]]
            best[near] = dist[near]
            owner[free[near]] = surface.id

    patches: list[Patch] = []
    for surface, normal, u, v, centre, lo, shape, _mask in frames:
        idx = np.nonzero(owner == surface.id)[0]
        d = xyz[idx] - centre
        col = np.clip(((d @ u - lo[0]) / cell).astype(int), 0, shape[1] - 1)
        row = np.clip(((d @ v - lo[1]) / cell).astype(int), 0, shape[0] - 1)
        h = d @ normal
        flat = row * shape[1] + col
        median_h, _ = _grid_medians(flat, shape[0] * shape[1], h)
        layer = np.abs(h - median_h[flat]) <= max_error
        owner[idx[~layer]] = seg.UNLABELLED  # a second layer: kept as loose points
        idx, row, col, h = idx[layer], row[layer], col[layer], h[layer]
        median_h, count = _grid_medians(row * shape[1] + col, shape[0] * shape[1], h)
        height = np.full(shape[0] * shape[1], EMPTY, np.int16)
        filled = count > 0
        height[filled] = np.clip(
            np.round(median_h[filled] / step), EMPTY + 1, np.iinfo(np.int16).max
        )
        colour = None
        if rgb is not None:
            mean_c, _ = _grid_means(row, col, shape, np.asarray(rgb[idx], np.float64))
            colour = np.round(mean_c).astype(np.uint8).reshape(shape + (3,))
        origin = centre + lo[0] * u + lo[1] * v
        patches.append(
            Patch(
                surface.id,
                surface.kind,
                origin,
                u,
                v,
                normal,
                cell,
                step,
                height.reshape(shape),
                colour,
            )
        )

    rest = np.nonzero(owner < 0)[0]
    rest_xyz = xyz[rest]
    rest_rgb = None if rgb is None else np.asarray(rgb)[rest]
    if len(rest):  # thin the loose points to the cell size
        rest_xyz, rest_rgb = thinned(rest_xyz, rest_rgb, cell)
    say(f"{len(patches)} planes hold {len(xyz) - len(rest):,} points; {len(rest):,} stay loose")
    return Parametric(
        patches,
        rest_xyz.astype(np.float32),
        None if rest_rgb is None else np.asarray(rest_rgb, np.uint8),
        cell,
        step,
    )


def refine_up(surfaces: list[seg.Surface], up: np.ndarray, within_deg: float = 25.0) -> np.ndarray:
    """The vertical that makes the walls most plumb and the level surfaces
    most level, area-weighted: the eigenvector of least
    sum(wall n n^T) - sum(level n n^T). Only planes within `within_deg`
    of plumb or level vote; with none, `up` is returned."""
    up = np.asarray(up, dtype=np.float64) / np.linalg.norm(up)
    m = np.zeros((3, 3))
    for surface in surfaces:
        n = surface.normal / np.linalg.norm(surface.normal)
        tilt = np.degrees(np.arccos(min(abs(float(n @ up)), 1.0)))
        if tilt < within_deg:
            m -= surface.area * np.outer(n, n)
        elif tilt > 90.0 - within_deg:
            m += surface.area * np.outer(n, n)
    if not m.any():
        return up
    # Ties (walls only: any direction along them fits) go to the nearest to `up`.
    m += 1e-6 * np.abs(m).sum() * (np.eye(3) - np.outer(up, up))
    _, vectors = np.linalg.eigh(m)
    refined = vectors[:, 0]
    return refined if refined @ up >= 0 else -refined


def detect_planes(
    xyz: np.ndarray,
    up: np.ndarray,
    threshold: float,
    max_planes: int = 30,
    min_share: float = 0.005,
    merge_deg: float = MERGE_DEG,
    snap_deg: float = 0.0,
    progress: Callable[[str], None] | None = None,
) -> seg.Segmentation:
    """Big planes by sequential RANSAC on a thinned copy, as a
    `Segmentation` (so `parametrize` takes either). `threshold` is how
    far off its plane a point may lie: wide (a few cm) on clouds from
    video, which are thick and gently bent, since the relief map keeps
    what the plane misses."""
    import open3d as o3d

    say = progress or (lambda _m: None)
    xyz = np.asarray(xyz, dtype=np.float64)
    spacing = seg.median_spacing(xyz)
    voxel = max(spacing * 2.0, threshold / 4.0)
    points, inverse = seg._voxelize(xyz, voxel)
    while len(points) > 2 * seg.MAX_VOXEL_POINTS:
        voxel *= 1.4
        points, inverse = seg._voxelize(xyz, voxel)
    m = len(points)
    say(f"Looking for planes in {m:,} voxel points ({voxel:.3g} wide, {threshold:.3g} thick)…")
    voxel_labels = np.full(m, seg.UNLABELLED, dtype=np.int32)
    left = np.arange(m)
    surfaces: list[seg.Surface] = []
    rng_seed = 0
    while len(surfaces) < max_planes and len(left) > min_share * m:
        o3d.utility.random.seed(rng_seed)
        rng_seed += 1
        model, inliers = seg._o3d(points[left]).segment_plane(threshold, 3, 1000)
        if len(inliers) < min_share * m:
            break
        normal = np.asarray(model[:3], dtype=np.float64)
        offset = float(model[3]) / np.linalg.norm(normal)
        normal /= np.linalg.norm(normal)
        if normal @ up < 0:
            normal, offset = -normal, -offset
        members = left[np.asarray(inliers)]
        surface = seg.Surface(
            len(surfaces), seg._kind(normal, up), normal, offset, area=len(members) * voxel * voxel
        )
        voxel_labels[members] = surface.id
        surfaces.append(surface)
        left = np.setdiff1d(left, members, assume_unique=True)
    # Within `snap_deg` of level or plumb: made exactly so (walls stand
    # straight, floors lie flat), through the median of its points. Plumb
    # is taken from the planes themselves: `up` from the cameras is often
    # a few degrees off (a phone held tilted), which would bend a 10 m
    # wall by half a metre.
    if snap_deg > 0:
        up = refine_up(surfaces, up)
        for surface in surfaces:
            tilt = np.degrees(np.arccos(min(abs(float(surface.normal @ up)), 1.0)))
            if tilt < snap_deg:
                normal = up.copy()
            elif tilt > 90.0 - snap_deg:
                normal = surface.normal - (surface.normal @ up) * up
                normal /= np.linalg.norm(normal)
            else:
                continue
            surface.normal = normal
            surface.offset = -float(np.median(points[voxel_labels == surface.id] @ normal))
            surface.kind = seg._kind(normal, up)
    # The same plane found twice (thick clouds): merge, the biggest stays.
    keep: list[seg.Surface] = []
    for surface in surfaces:
        # (a wall's normal may point either way: compare with signs aligned)
        twin = next(
            (
                k
                for k in keep
                if abs(surface.normal @ k.normal) > np.cos(np.radians(merge_deg))
                and abs(surface.offset - np.sign(surface.normal @ k.normal) * k.offset)
                < 3.0 * threshold
            ),
            None,
        )
        if twin is None:
            keep.append(surface)
        else:
            voxel_labels[voxel_labels == surface.id] = twin.id
            twin.area += surface.area
    renumber = np.full(len(surfaces) + 1, seg.UNLABELLED, dtype=np.int32)
    for new, surface in enumerate(keep):
        renumber[surface.id] = new
        surface.id = new
    surfaces = keep
    voxel_labels = np.where(voxel_labels >= 0, renumber[voxel_labels], voxel_labels)
    labels = voxel_labels[inverse]
    counts = np.bincount(labels[labels >= 0], minlength=len(surfaces))
    for surface in surfaces:
        surface.points = int(counts[surface.id])
    say(f"{len(surfaces)} planes hold {(labels >= 0).mean():.0%} of the points")
    return seg.Segmentation(labels, surfaces, spacing)


@dataclass(frozen=True)
class Simplification:
    """How hard to simplify, in point spacings (`spacing`) and degrees."""

    name: str
    threshold: float  # RANSAC: how far off its plane a point may lie
    merge_deg: float  # planes this close in angle (and offset) become one
    snap_deg: float  # planes this close to plumb or level are made so
    tolerance: float  # outline simplification
    close: float  # gaps in an outline narrower than this are closed
    min_area: float  # in spacings squared: smaller pieces are dropped
    shape: str  # polygon | hull | rectangle
    bridge: (
        float  # `connect`: a plane cuts another if its points come this close to the line (0: off)
    )
    coverage: float  # `connect`: a face is kept when points cover this share of it


#: From faithful (1) to synthetic (5).
LEVELS = (
    Simplification("Detalle", 5, 2, 0, 3, 4, 400, "polygon", 0, 1.0),
    Simplification("Fiel", 9, 3, 3, 6, 8, 1_500, "polygon", 30, 0.5),
    Simplification("Equilibrado", 15, 6, 6, 12, 16, 6_000, "polygon", 90, 0.35),
    Simplification("Simple", 25, 10, 10, 25, 30, 20_000, "hull", 150, 0.25),
    Simplification("Síntesis", 40, 15, 15, 40, 60, 60_000, "rectangle", 300, 0.15),
)


@dataclass
class Footprint:
    """Where a patch's surface is, seen or not (see `connect`)."""

    mask: np.ndarray  # bool (rows, cols): the surface
    synthetic: np.ndarray  # bool: the part of `mask` with no points, interpolated
    openings: np.ndarray  # bool: kept open: another plane is seen through them


@dataclass
class Simplified:
    model: Parametric  # as measured: only cells with points
    patches: list[Patch]  # joined and filled (`connect`), or the model's own
    footprints: list[Footprint]
    shapes: list[list[tuple[np.ndarray, list[np.ndarray]]]]  # outlines per patch


def _close(mask: np.ndarray, radius: float) -> np.ndarray:
    """Morphological closing by a disc of `radius` cells, by distance
    transforms (fast for any radius)."""
    import cv2

    r = int(np.ceil(radius)) + 1
    padded = np.pad(mask, r).astype(np.uint8)
    grown = cv2.distanceTransform(1 - padded, cv2.DIST_L2, 5) <= radius
    closed = cv2.distanceTransform(grown.astype(np.uint8), cv2.DIST_L2, 5) > radius
    return closed[r:-r, r:-r]


def _centres(p: Patch, mask: np.ndarray, limit: int = 60_000) -> np.ndarray:
    rows, cols = np.nonzero(mask)
    if len(rows) > limit:
        pick = np.random.default_rng(p.surface_id).choice(len(rows), limit, replace=False)
        rows, cols = rows[pick], cols[pick]
    return p.origin + np.outer((cols + 0.5) * p.cell, p.u) + np.outer((rows + 0.5) * p.cell, p.v)


def _box_section(p: Patch, lo: np.ndarray, hi: np.ndarray) -> np.ndarray:
    """The plane of `p` cut by the box [lo, hi]: a convex polygon (k, 2) in
    plane units along `u`, `v` from `origin` (empty if they miss)."""
    import cv2

    corners = np.array(
        [[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])]
    )
    d = (corners - p.origin) @ p.normal
    points = list(corners[np.abs(d) < 1e-12])
    for a in range(8):
        for b in range(a + 1, 8):
            if np.count_nonzero(corners[a] != corners[b]) == 1 and d[a] * d[b] < 0:
                points.append(corners[a] + (corners[b] - corners[a]) * d[a] / (d[a] - d[b]))
    if len(points) < 3:
        return np.zeros((0, 2))
    q = np.array(points) - p.origin
    flat = np.stack([q @ p.u, q @ p.v], 1)
    return cv2.convexHull(flat.astype(np.float32))[:, 0, :].astype(np.float64)


def _regrid(p: Patch, left: int, right: int, bottom: int, top: int) -> Patch:
    """`p` with its grid grown by that many cells on each side."""
    height = np.pad(p.height, ((bottom, top), (left, right)), constant_values=EMPTY)
    rgb = None if p.rgb is None else np.pad(p.rgb, ((bottom, top), (left, right), (0, 0)))
    return Patch(
        p.surface_id,
        p.kind,
        p.origin - p.cell * (left * p.u + bottom * p.v),
        p.u,
        p.v,
        p.normal,
        p.cell,
        p.step,
        height,
        rgb,
    )


def connect(
    patches: list[Patch],
    bridge: float,
    viewpoint: np.ndarray | None = None,
    threshold: float | None = None,
    coverage: float = 0.3,
    bounds: tuple[np.ndarray, np.ndarray] | None = None,
    max_depth: float | None = None,
    cross_deg: float = 25.0,
    parallel_deg: float = 20.0,
) -> tuple[list[Patch], list[Footprint]]:
    """Planes extended until they meet each other, as in PolyFit: each
    plane, cut to the box `bounds` (default: around all the patches) and
    to the hull of its points and of where its neighbours meet it, is
    split into faces by the lines where its neighbours cross it, and a
    face is kept, whole, when points cover at least `coverage` of it (one
    too sparse keeps its own outline, gaps up to `bridge` closed). So
    a wall grows to the floor and to the jambs, what was hidden or unseen
    is filled, and a face with no points (a door opening between its
    jambs and lintel) stays open. A neighbour cuts a plane only if its own
    points come within `bridge` of the line (a sign on a wall does not cut
    the floor a metre below it). A hole also stays open where a parallel
    plane is seen *through* it from `viewpoint` (a door set back in its
    wall); behind something in front it is filled. Heights and colours
    are interpolated (nearest) into what was filled."""
    import cv2
    from scipy import ndimage

    if not patches:
        return [], []
    cell = patches[0].cell
    threshold = threshold or 4.0 * cell
    max_depth = max_depth or max(100.0 * bridge, 1.0)
    seen0 = [p.height != EMPTY for p in patches]
    centres = [_centres(p, m) for p, m in zip(patches, seen0, strict=True)]
    if bounds is None:
        allc = np.concatenate([c for c in centres if len(c)])
        lo, hi = allc.min(0) - bridge, allc.max(0) + bridge
    else:
        lo, hi = (np.asarray(b, dtype=np.float64) for b in bounds)

    # Grow each grid to the plane's section of the box.
    grown, domains = [], []
    for p in patches:
        poly = _box_section(p, lo, hi) / cell
        rows, cols = p.height.shape
        if len(poly):
            c0, r0 = np.floor(poly.min(0)).astype(int)
            c1, r1 = np.ceil(poly.max(0)).astype(int)
            left, bottom = max(0, -c0), max(0, -r0)
            g = _regrid(p, left, max(0, c1 - cols), bottom, max(0, r1 - rows))
            domain = np.zeros(g.height.shape, np.uint8)
            pts = np.round((poly + [left, bottom] - 0.5) * 16).astype(np.int32)
            cv2.fillConvexPoly(domain, pts, 1, shift=4)
            domain = domain.astype(bool)
        else:
            g, domain = p, np.ones(p.height.shape, bool)
        grown.append(g)
        domains.append(domain)
    seen = [g.height != EMPTY for g in grown]

    result_patches, footprints = [], []
    for i, a in enumerate(grown):
        rows, cols = np.mgrid[: a.height.shape[0], : a.height.shape[1]]
        x, y = cols + 0.5, rows + 0.5
        code = np.zeros(a.height.shape, np.int64)
        opening = np.zeros(a.height.shape, bool)
        reach_to = [np.argwhere(seen[i])[:, ::-1] + 0.5]  # (col, row) points the plane may grow to
        bit = 0
        for j, b in enumerate(grown):
            if i == j or not len(centres[j]):
                continue
            cosine = abs(float(a.normal @ b.normal))
            if cosine < np.cos(np.radians(cross_deg)):
                direction = np.cross(a.normal, b.normal)
                direction /= np.linalg.norm(direction)
                rhs = np.array([a.normal @ a.origin, b.normal @ b.origin])
                point = np.linalg.lstsq(np.stack([a.normal, b.normal]), rhs, rcond=None)[0]
                rel = centres[j] - point
                gap = np.linalg.norm(rel - np.outer(rel @ direction, direction), axis=1)
                if gap.min() > bridge + threshold:
                    continue  # b does not reach a: no cut
                # Where b meets a: along the stretch of the line that both
                # reach, b's points near it, dropped onto it.
                rel_a = centres[i] - point
                gap_a = np.linalg.norm(rel_a - np.outer(rel_a @ direction, direction), axis=1)
                t_a = rel_a[gap_a <= bridge + threshold] @ direction
                t_b = rel[gap <= bridge + threshold] @ direction
                if len(t_a):
                    t_b = t_b[(t_b >= t_a.min() - bridge) & (t_b <= t_a.max() + bridge)]
                    if len(t_b):
                        on_line = point + np.outer(t_b, direction) - a.origin
                        reach_to.append(np.stack([on_line @ a.u / cell, on_line @ a.v / cell], 1))
                px, py = (point - a.origin) @ a.u / cell, (point - a.origin) @ a.v / cell
                dx, dy = direction @ a.u, direction @ a.v
                side = dx * (y - py) - dy * (x - px)
                code |= (side > 0).astype(np.int64) << bit
                bit = min(bit + 1, 62)
            elif cosine > np.cos(np.radians(parallel_deg)) and viewpoint is not None:
                depth = (centres[j] - a.origin) @ a.normal
                facing = float((np.asarray(viewpoint) - a.origin) @ a.normal)
                behind = (
                    (np.sign(depth) != np.sign(facing))
                    & (np.abs(depth) > threshold)
                    & (np.abs(depth) < max_depth)
                )
                if not behind.any():
                    continue
                d = centres[j][behind] - a.origin
                c = ((d @ a.u) / cell).astype(int)
                r = ((d @ a.v) / cell).astype(int)
                inside = (r >= 0) & (r < a.height.shape[0]) & (c >= 0) & (c < a.height.shape[1])
                opening[r[inside], c[inside]] = True
        # The plane grows within the hull of its points and of where its
        # neighbours meet it: towards the planes that cut it, not out to
        # the empty edge of the box.
        hull = cv2.convexHull(np.concatenate(reach_to).astype(np.float32))[:, 0, :]
        near = np.zeros(a.height.shape, np.uint8)
        cv2.fillConvexPoly(near, np.round((hull - 0.5) * 16).astype(np.int32), 1, shift=4)
        domain = domains[i] & (cv2.dilate(near, np.ones((3, 3), np.uint8)) > 0)
        # Faces: one per code within the domain (each is convex, so connected).
        _, face = np.unique(code[domain], return_inverse=True)
        face = face.ravel()
        total = np.bincount(face)
        covered = np.bincount(face, weights=seen[i][domain].astype(float), minlength=len(total))
        keep = (covered >= coverage * total) & (covered >= 25)
        mask = np.zeros(a.height.shape, bool)
        mask[domain] = keep[face]
        # Faces too sparse to keep whole (a sign nothing cuts: its face is
        # the whole plane) keep their own outline, gaps up to `bridge` closed.
        own = ndimage.binary_fill_holes(_close(seen[i], bridge / cell)) & domain & ~mask
        mask |= own
        opening = _close(ndimage.binary_dilation(opening, iterations=2), 3) & ~seen[i]
        mask &= ~opening
        synthetic = mask & ~seen[i]
        height, rgb = a.height.copy(), None if a.rgb is None else a.rgb.copy()
        if synthetic.any() and seen[i].any():
            _, (nr, nc) = ndimage.distance_transform_edt(~seen[i], return_indices=True)
            height[synthetic] = a.height[nr[synthetic], nc[synthetic]]
            if rgb is not None:
                rgb[synthetic] = a.rgb[nr[synthetic], nc[synthetic]]
        height[~mask] = EMPTY
        result_patches.append(
            Patch(a.surface_id, a.kind, a.origin, a.u, a.v, a.normal, a.cell, a.step, height, rgb)
        )
        footprints.append(Footprint(mask, synthetic, opening & ~mask))
    return result_patches, footprints


def simplify(
    xyz: np.ndarray,
    rgb: np.ndarray | None,
    up: np.ndarray,
    level: int,
    cell: float | None = None,
    spacing: float | None = None,
    viewpoint: np.ndarray | None = None,
    progress: Callable[[str], None] | None = None,
) -> Simplified:
    """The cloud at simplification `level` (1-5, see `LEVELS`): the
    parametric model, its patches joined and filled (`connect`, from
    level 2; `viewpoint`, e.g. the mean camera centre, tells openings
    from occlusions) and their outlines."""
    from hylomorph.reconstruction.cleaning import median_spacing

    s = LEVELS[level - 1]
    spacing = spacing or median_spacing(np.asarray(xyz, dtype=np.float64))
    segmentation = detect_planes(
        xyz,
        up,
        s.threshold * spacing,
        merge_deg=s.merge_deg,
        snap_deg=s.snap_deg,
        progress=progress,
    )
    if s.snap_deg > 0:
        up = refine_up(segmentation.surfaces, up)
    model = parametrize(xyz, rgb, segmentation, up, cell=cell, progress=progress)
    if s.bridge > 0:
        patches, footprints = connect(
            model.patches,
            s.bridge * spacing,
            viewpoint,
            threshold=s.threshold * spacing,
            coverage=s.coverage,
        )
    else:
        patches = model.patches
        footprints = [
            Footprint(
                p.height != EMPTY, np.zeros(p.height.shape, bool), np.zeros(p.height.shape, bool)
            )
            for p in patches
        ]
    shapes = [
        p.outlines(
            s.tolerance * spacing, s.min_area * spacing**2, s.close * spacing, s.shape, f.mask
        )
        for p, f in zip(patches, footprints, strict=True)
    ]
    return Simplified(model, patches, footprints, shapes)


def thinned(
    xyz: np.ndarray, rgb: np.ndarray | None, cell: float
) -> tuple[np.ndarray, np.ndarray | None]:
    """The plain alternative: one averaged point per cell-sized voxel."""
    key = np.floor((xyz - xyz.min(0)) / cell).astype(np.int64)
    _, inverse = np.unique(key, axis=0, return_inverse=True)
    inverse = inverse.ravel()
    n = inverse.max() + 1
    count = np.bincount(inverse, minlength=n)[:, None]
    pts = np.stack([np.bincount(inverse, xyz[:, k], n) for k in range(3)], 1) / count
    col = None
    if rgb is not None:
        col = np.round(
            np.stack([np.bincount(inverse, rgb[:, k].astype(float), n) for k in range(3)], 1)
            / count
        ).astype(np.uint8)
    return pts, col


def compare(original: np.ndarray, rebuilt: np.ndarray, sample: int = 200_000) -> dict[str, float]:
    """Distances from (a sample of) the original points to the rebuilt
    cloud, and back: median, 95th percentile, max."""
    from scipy.spatial import cKDTree

    rng = np.random.default_rng(0)

    def side(a: np.ndarray, b: np.ndarray) -> np.ndarray:
        if len(a) > sample:
            a = a[rng.choice(len(a), sample, replace=False)]
        return cKDTree(b).query(a, workers=-1)[0]

    there, back = side(original, rebuilt), side(rebuilt, original)
    return {
        "median": float(np.median(there)),
        "p95": float(np.percentile(there, 95)),
        "max": float(there.max()),
        "back_p95": float(np.percentile(back, 95)),
    }
