"""Sections: a plane cuts the model, and what it cuts is drawn, as an
architect draws a plan (horizontal section) or a section (vertical).

Nothing is invented: the cut is the exact intersection of the plane with
the model's triangles (or, without a model, the dense-cloud points within
a thin band of the plane), and beyond it the model is seen as from far
away, fainter with distance, as in an architectural section.

Coordinates are the upright map frame (x east, y north, z up; metres when
the scale is known). A section looks along `n`; on paper `u` is right and
`v` is up:

- horizontal: looks down from the cut height (a plan);
- vertical: a line on the plan (a point and a direction), looked at from
  its left side, or from the right with `flip`.

Each cut segment keeps the triangle it came from, and each beyond point
its index, so labels (building elements: wall, door, window…) colour
the drawing; see `elements`.

Closed cut outlines (a wall cut through both faces, a column) are joined
exactly, through the mesh edges they cross, and filled (poché).
"""

from __future__ import annotations

import base64
import io
import math
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

#: Longest side of the beyond picture, in pixels.
BEYOND_PIXELS = 1600
#: Points kept for the beyond picture.
MAX_BEYOND_POINTS = 4_000_000


@dataclass
class SectionDef:
    """A section as the user places it (saved with the chunk)."""

    name: str = "Section 1"
    kind: str = "horizontal"  # or "vertical"
    #: horizontal: height of the cut (map frame z).
    height: float = 0.0
    #: vertical: a point on the cut line and its direction (degrees from east).
    x: float = 0.0
    y: float = 0.0
    angle: float = 0.0
    flip: bool = False
    #: How far beyond the cut is drawn (0: everything).
    depth: float = 0.0
    #: Without a model: points within this distance of the plane are cut (0: automatic).
    band: float = 0.0

    def to_json(self) -> dict:
        return asdict(self)

    @classmethod
    def from_json(cls, data: dict) -> SectionDef:
        known = {k: v for k, v in data.items() if k in cls.__dataclass_fields__}
        return cls(**known)


def axes(s: SectionDef) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """(origin, u, v, n): paper right, paper up, looking direction."""
    if s.kind == "horizontal":
        origin = np.array([0.0, 0.0, s.height])
        u, v, n = np.array([1.0, 0, 0]), np.array([0, 1.0, 0]), np.array([0, 0, -1.0])
    else:
        a = math.radians(s.angle)
        d = np.array([math.cos(a), math.sin(a), 0.0])
        origin = np.array([s.x, s.y, 0.0])
        u, v, n = d, np.array([0, 0, 1.0]), np.array([-math.sin(a), math.cos(a), 0.0])
        if s.flip:
            u, n = -u, -n
    return origin, u, v, n


def to_paper(points: np.ndarray, s: SectionDef) -> tuple[np.ndarray, np.ndarray]:
    """(paper (k, 2), distance beyond the plane (k,)) of map-frame points."""
    origin, u, v, n = axes(s)
    rel = np.asarray(points, dtype=np.float64) - origin
    return np.c_[rel @ u, rel @ v], rel @ n


def from_paper(uv: np.ndarray, s: SectionDef, distance: float = 0.0) -> np.ndarray:
    origin, u, v, n = axes(s)
    uv = np.asarray(uv, dtype=np.float64).reshape(-1, 2)
    return origin + uv[:, :1] * u + uv[:, 1:] * v + distance * n


@dataclass
class Cut:
    """What the plane cuts."""

    segments: np.ndarray  # (k, 2, 2) paper coordinates
    source: np.ndarray  # (k,) triangle (mesh) or point (cloud) index
    loops: list[np.ndarray] = field(default_factory=list)  # closed outlines, (m, 2) each
    points: np.ndarray = field(default_factory=lambda: np.zeros((0, 2)))  # cloud cut (no mesh)

    @property
    def empty(self) -> bool:
        return len(self.segments) == 0 and len(self.points) == 0


def cut_mesh(vertices: np.ndarray, faces: np.ndarray, s: SectionDef) -> Cut:
    """Exact intersection of the triangles (map frame) with the plane."""
    origin, _u, _v, n = axes(s)
    d = (np.asarray(vertices, dtype=np.float64) - origin) @ n
    side = d >= 0
    f = np.asarray(faces, dtype=np.int64)
    s0, s1, s2 = side[f[:, 0]], side[f[:, 1]], side[f[:, 2]]
    crossing = np.flatnonzero(~((s0 == s1) & (s1 == s2)))
    if len(crossing) == 0:
        return Cut(np.zeros((0, 2, 2)), np.zeros(0, np.int64))
    tri = f[crossing]
    points, keys = [], []
    for a, b in ((0, 1), (1, 2), (2, 0)):
        va, vb = tri[:, a], tri[:, b]
        da, db = d[va], d[vb]
        cross = side[va] != side[vb]
        t = np.where(cross, da / np.where(cross, da - db, 1.0), 0.0)
        p = vertices[va] + t[:, None] * (vertices[vb] - vertices[va])
        points.append(np.where(cross[:, None], p, np.nan))
        # the mesh edge it crosses: the same node for both triangles sharing it
        keys.append(
            np.where(cross, np.minimum(va, vb) * (len(vertices) + 1) + np.maximum(va, vb), -1)
        )
    p3 = np.stack(points, axis=1)  # (k, 3 edges, 3)
    k3 = np.stack(keys, axis=1)  # (k, 3)
    has = ~np.isnan(p3[..., 0])
    order = np.argsort(~has, axis=1, kind="stable")[:, :2]  # the two crossed edges
    rows = np.arange(len(tri))[:, None]
    ends = p3[rows, order]  # (k, 2, 3)
    ends_keys = k3[rows, order]  # (k, 2)
    paper, _dist = to_paper(ends.reshape(-1, 3), s)
    segments = paper.reshape(-1, 2, 2)
    return Cut(segments, crossing, _loops(segments, ends_keys))


def _loops(segments: np.ndarray, keys: np.ndarray) -> list[np.ndarray]:
    """Closed outlines: segments chained through the mesh edges they share."""
    if len(segments) == 0:
        return []
    nodes, inverse = np.unique(keys.ravel(), return_inverse=True)
    ends = inverse.reshape(-1, 2)
    position = segments.reshape(-1, 2)
    node_xy = np.zeros((len(nodes), 2))
    node_xy[ends.ravel()] = position
    neighbours: list[list[int]] = [[] for _ in range(len(nodes))]
    for a, b in ends:
        neighbours[a].append(b)
        neighbours[b].append(a)
    if any(len(nb) != 2 for nb in neighbours):
        # Non-manifold or open: only nodes with exactly two neighbours can close.
        pass
    seen = np.zeros(len(nodes), bool)
    loops = []
    for start in range(len(nodes)):
        if seen[start] or len(neighbours[start]) != 2:
            continue
        path, prev, cur, closed = [start], -1, start, False
        seen[start] = True
        while True:
            options = [x for x in neighbours[cur] if x != prev]
            if not options or len(neighbours[cur]) != 2:
                break
            nxt = options[0]
            if nxt == start:
                closed = True
                break
            if seen[nxt]:
                break
            seen[nxt] = True
            path.append(nxt)
            prev, cur = cur, nxt
        if closed and len(path) >= 3:
            loops.append(node_xy[path])
    return loops


def cut_cloud(points: np.ndarray, s: SectionDef, band: float) -> Cut:
    """Points (map frame) within `band` of the plane."""
    paper, dist = to_paper(points, s)
    near = np.flatnonzero(np.abs(dist) <= band)
    return Cut(np.zeros((0, 2, 2)), near, points=paper[near])


@dataclass
class Beyond:
    """What is seen past the cut, as a picture on the paper."""

    image: np.ndarray  # (h, w, 3) uint8, white where nothing
    extent: tuple[float, float, float, float]  # paper u0, v0, u1, v1 of the picture
    index: np.ndarray  # (h, w) int64: the point drawn in each pixel, -1 where none


def beyond(
    points: np.ndarray,
    s: SectionDef,
    extent: tuple[float, float, float, float],
    colours: np.ndarray | None = None,
    labels_rgb: np.ndarray | None = None,
    pixels: int = BEYOND_PIXELS,
) -> Beyond:
    """The points past the plane (within `s.depth` when set), nearest one
    per pixel, fading to white with distance: photo colours when given,
    else grey. `labels_rgb` (per point) tints them instead."""
    u0, v0, u1, v1 = extent
    width = max(u1 - u0, 1e-9)
    height = max(v1 - v0, 1e-9)
    scale = pixels / max(width, height)
    w, h = max(2, int(width * scale)), max(2, int(height * scale))
    paper, dist = to_paper(points, s)
    keep = dist > 0
    if s.depth > 0:
        keep &= dist <= s.depth
    px = ((paper[:, 0] - u0) * scale).astype(np.int64)
    py = ((v1 - paper[:, 1]) * scale).astype(np.int64)
    keep &= (px >= 0) & (px < w) & (py >= 0) & (py < h)
    idx = np.flatnonzero(keep)
    image = np.full((h, w, 3), 255, np.uint8)
    index = np.full((h, w), -1, np.int64)
    if len(idx) == 0:
        return Beyond(image, extent, index)
    pixel = py[idx] * w + px[idx]
    order = np.lexsort((dist[idx], pixel))  # by pixel, nearest first
    pixel, chosen = pixel[order], idx[order]
    first = np.r_[True, pixel[1:] != pixel[:-1]]
    pixel, chosen = pixel[first], chosen[first]
    far = dist[chosen]
    span = s.depth if s.depth > 0 else max(float(np.percentile(far, 98)), 1e-9)
    fade = np.clip(far / span, 0, 1)[:, None] * 0.75  # never quite white
    if labels_rgb is not None:
        base = np.asarray(labels_rgb, np.float64)[chosen]
    elif colours is not None:
        base = np.asarray(colours, np.float64)[chosen]
        base = base / 255.0 if base.max() > 1.0 else base
    else:
        base = np.full((len(chosen), 3), 0.35)
    rgb = base * (1 - fade) + fade
    image.reshape(-1, 3)[pixel] = (np.clip(rgb, 0, 1) * 255).astype(np.uint8)
    index.ravel()[pixel] = chosen
    return Beyond(image, extent, index)


def extent_of(points: np.ndarray, s: SectionDef, cut: Cut | None = None, margin: float = 0.04):
    """Paper rectangle around what this section shows: the cut and some
    room around it (a quarter of its size), within what is beyond; all
    of what is beyond when nothing is cut."""
    paper, dist = to_paper(points, s)
    keep = dist > -1e-9
    if s.depth > 0:
        keep &= dist <= s.depth
    beyond_pts = paper[keep]
    cut_pts = []
    if cut is not None and len(cut.segments):
        cut_pts.append(cut.segments.reshape(-1, 2))
    if cut is not None and len(cut.points):
        cut_pts.append(cut.points)
    if cut_pts:
        allc = np.vstack(cut_pts)
        lo, hi = np.percentile(allc, 0.5, axis=0), np.percentile(allc, 99.5, axis=0)
        room = 0.25 * max(hi[0] - lo[0], hi[1] - lo[1], 1e-9)
        lo, hi = lo - room, hi + room
        if len(beyond_pts):
            b_lo, b_hi = (
                np.percentile(beyond_pts, 0.5, axis=0),
                np.percentile(beyond_pts, 99.5, axis=0),
            )
            lo = np.maximum(lo, np.minimum(b_lo, allc.min(axis=0)))
            hi = np.minimum(hi, np.maximum(b_hi, allc.max(axis=0)))
    elif len(beyond_pts):
        lo, hi = np.percentile(beyond_pts, 0.5, axis=0), np.percentile(beyond_pts, 99.5, axis=0)
    else:
        return (-1.0, -1.0, 1.0, 1.0)
    m = margin * max(hi[0] - lo[0], hi[1] - lo[1], 1e-9)
    return (float(lo[0] - m), float(lo[1] - m), float(hi[0] + m), float(hi[1] + m))


def plane_quad(s: SectionDef, bounds_min: np.ndarray, bounds_max: np.ndarray) -> np.ndarray:
    """(4, 3) the cutting plane over the model's box (map frame), to draw in 3D."""
    if s.kind == "horizontal":
        (x0, y0), (x1, y1) = bounds_min[:2], bounds_max[:2]
        return np.array(
            [[x0, y0, s.height], [x1, y0, s.height], [x1, y1, s.height], [x0, y1, s.height]]
        )
    corners = np.array(
        [[x, y] for x in (bounds_min[0], bounds_max[0]) for y in (bounds_min[1], bounds_max[1])]
    )
    _o, u, _v, _n = axes(s)
    along = (corners - [s.x, s.y]) @ u[:2]
    a, b = float(along.min()), float(along.max())
    p0 = np.array([s.x, s.y]) + a * u[:2]
    p1 = np.array([s.x, s.y]) + b * u[:2]
    z0, z1 = float(bounds_min[2]), float(bounds_max[2])
    return np.array([[*p0, z0], [*p1, z0], [*p1, z1], [*p0, z1]])


def cut_in_3d(cut: Cut, s: SectionDef) -> np.ndarray:
    """(k, 2, 3) the cut segments back in the map frame, to draw on the model."""
    if len(cut.segments) == 0:
        return np.zeros((0, 2, 3))
    return from_paper(cut.segments.reshape(-1, 2), s).reshape(-1, 2, 3)


# ------------------------------------------------------------------ classes

#: What a cut piece is (same order as elements.KEYS).
CLASS_KEYS = ("wall", "door", "window", "floor", "roof", "vegetation", "other")
CLASS_INDEX = {k: i for i, k in enumerate(CLASS_KEYS)}
GREEN_INDEX = 0.05


def geometric_classes(
    normals: np.ndarray | None, colours: np.ndarray | None, height: np.ndarray, unit: float = 1.0
) -> np.ndarray:
    """Element of each face or point from its shape alone (no AI):
    greenish is vegetation, upright is wall, flat or sloping low down is
    floor, higher up roof. `colours` in 0–1 or 0–255, `height` over the
    ground."""
    n = len(height)
    out = np.full(n, CLASS_INDEX["other"], np.int8)
    if normals is not None:
        up = np.abs(np.asarray(normals)[:, 2])
        out[up < 0.4] = CLASS_INDEX["wall"]
        flatish = up >= 0.4
        out[flatish & (height < 1.2 * unit)] = CLASS_INDEX["floor"]
        out[flatish & (height >= 1.2 * unit)] = CLASS_INDEX["roof"]
    if colours is not None:
        c = np.asarray(colours, np.float32)
        c = c / 255.0 if c.max() > 1.0 else c
        green = (2 * c[:, 1] - c[:, 0] - c[:, 2]) / np.maximum(c.sum(axis=1), 1e-6)
        out[green > GREEN_INDEX] = CLASS_INDEX["vegetation"]
    return out


def segment_classes(cut: Cut, source_class: np.ndarray | None) -> np.ndarray:
    """Class name of each cut segment (or cut point), from the class of
    the triangle (or point) it came from."""
    if source_class is None or len(cut.source) == 0:
        return np.full(len(cut.source), "cut", dtype=object)
    return np.array(CLASS_KEYS, dtype=object)[np.asarray(source_class)[cut.source]]


def loop_classes(cut: Cut, classes: np.ndarray) -> list[str]:
    """Class of each closed outline: the most common among its segments."""
    if not cut.loops or len(cut.segments) == 0:
        return []
    from scipy.spatial import cKDTree

    tree = cKDTree(cut.segments.mean(axis=1))
    out = []
    for loop in cut.loops:
        _, idx = tree.query(loop)
        values, counts = np.unique(np.asarray(classes)[idx].astype(str), return_counts=True)
        out.append(str(values[counts.argmax()]))
    return out


def without(cut: Cut, keep: np.ndarray) -> Cut:
    """The cut with only the segments (or points) in `keep`; outlines
    whose segments are mostly gone go too."""
    keep = np.asarray(keep, bool)
    if len(cut.segments):
        loops = []
        if cut.loops:
            from scipy.spatial import cKDTree

            tree = cKDTree(cut.segments.mean(axis=1))
            for loop in cut.loops:
                _, idx = tree.query(loop)
                if keep[idx].mean() >= 0.5:
                    loops.append(loop)
        return Cut(cut.segments[keep], cut.source[keep], loops)
    return Cut(cut.segments, cut.source[keep], points=cut.points[keep])


# ------------------------------------------------------------------ stacks


@dataclass
class Stack:
    """Many parallel cuts on one picture: how many of them pass each pixel."""

    persistence: np.ndarray  # (h, w) float32, 0–1: share of the cuts through the pixel
    extent: tuple[float, float, float, float]  # paper u0, v0, u1, v1
    offsets: np.ndarray  # where the cuts were, along the looking direction
    pixel: float  # paper units per pixel


def offset_section(s: SectionDef, t: float) -> SectionDef:
    """The same section moved `t` along its looking direction."""
    if s.kind == "horizontal":
        return SectionDef(**{**s.to_json(), "height": s.height - t})
    _o, _u, _v, n = axes(s)
    return SectionDef(**{**s.to_json(), "x": s.x + t * n[0], "y": s.y + t * n[1]})


def _rasterize(segments: np.ndarray, extent, pixel: float, shape: tuple[int, int]) -> np.ndarray:
    """Pixels the segments pass through (paper coordinates)."""
    image = np.zeros(shape, bool)
    if len(segments) == 0:
        return image
    u0, _v0, _u1, v1 = extent
    a, b = segments[:, 0], segments[:, 1]
    steps = np.maximum(1, np.ceil(np.linalg.norm(b - a, axis=1) / (pixel * 0.5)).astype(np.int64))
    owner = np.repeat(np.arange(len(segments)), steps + 1)
    start = np.repeat(np.cumsum(steps + 1) - (steps + 1), steps + 1)
    t = (np.arange(len(owner)) - start) / steps[owner]
    pts = a[owner] + t[:, None] * (b - a)[owner]
    px = ((pts[:, 0] - u0) / pixel).astype(np.int64)
    py = ((v1 - pts[:, 1]) / pixel).astype(np.int64)
    ok = (px >= 0) & (px < shape[1]) & (py >= 0) & (py < shape[0])
    image[py[ok], px[ok]] = True
    return image


def _fill_loops(
    loops: list[np.ndarray], extent, pixel: float, shape: tuple[int, int]
) -> np.ndarray:
    """Inside of the closed outlines, even-odd (the solid between a wall's
    two faces). Needs OpenCV; empty without it."""
    image = np.zeros(shape, bool)
    if not loops:
        return image
    try:
        import cv2
    except ImportError:
        return image
    u0, _v0, _u1, v1 = extent
    for loop in loops:
        one = np.zeros(shape, np.uint8)
        pts = np.c_[(loop[:, 0] - u0) / pixel, (v1 - loop[:, 1]) / pixel]
        cv2.fillPoly(one, [np.round(pts).astype(np.int32)], 1)  # type: ignore[list-item]
        image ^= one.astype(bool)
    return image


def stack(
    vertices: np.ndarray,
    faces: np.ndarray,
    s: SectionDef,
    offsets: np.ndarray,
    extent: tuple[float, float, float, float],
    face_keep: np.ndarray | None = None,
    pixels: int = 1400,
    cancel=None,
) -> Stack:
    """Cut the model at every offset (along the looking direction; for a
    plan, downwards) and count, per pixel, the cuts through it. Walls go
    through most cuts; clutter, noise and slopes through few. `face_keep`
    leaves faces out (vegetation)."""
    u0, v0, u1, v1 = extent
    pixel = max(u1 - u0, v1 - v0) / pixels
    shape = (max(2, int((v1 - v0) / pixel)), max(2, int((u1 - u0) / pixel)))
    count = np.zeros(shape, np.float32)
    f = faces if face_keep is None else faces[np.asarray(face_keep, bool)]
    near = np.ones((3, 3), bool)
    from scipy import ndimage

    for t in offsets:
        if cancel is not None:
            cancel()
        cut = cut_mesh(vertices, f, offset_section(s, float(t)))
        hit = _rasterize(cut.segments, extent, pixel, shape) | _fill_loops(
            cut.loops, extent, pixel, shape
        )
        count += ndimage.binary_dilation(hit, near)  # a cut a pixel off counts as the same place
    return Stack(count / max(len(offsets), 1), extent, np.asarray(offsets, float), pixel)


def stack_points(
    points: np.ndarray,
    s: SectionDef,
    offsets: np.ndarray,
    extent: tuple[float, float, float, float],
    band: float,
    pixels: int = 1400,
) -> Stack:
    """`stack` for a cloud: per cut, the points within `band` of it."""
    from scipy import ndimage

    u0, v0, u1, v1 = extent
    pixel = max(u1 - u0, v1 - v0) / pixels
    shape = (max(2, int((v1 - v0) / pixel)), max(2, int((u1 - u0) / pixel)))
    paper, dist = to_paper(points, s)
    px = ((paper[:, 0] - u0) / pixel).astype(np.int64)
    py = ((v1 - paper[:, 1]) / pixel).astype(np.int64)
    inside = (px >= 0) & (px < shape[1]) & (py >= 0) & (py < shape[0])
    order = np.argsort(dist[inside])
    d, px, py = dist[inside][order], px[inside][order], py[inside][order]
    count = np.zeros(shape, np.float32)
    for t in offsets:
        lo, hi = np.searchsorted(d, [t - band, t + band])
        hit = np.zeros(shape, bool)
        hit[py[lo:hi], px[lo:hi]] = True
        count += ndimage.binary_dilation(hit, np.ones((3, 3), bool))
    return Stack(count / max(len(offsets), 1), extent, np.asarray(offsets, float), pixel)


def simplify(
    st: Stack, threshold: float, min_area: float = 0.0, tolerance: float = 0.0
) -> list[np.ndarray]:
    """The simplified plan: outlines of what at least `threshold` of the
    cuts pass through, as polygons (paper coordinates), straightened to
    within `tolerance` (default two pixels); pieces smaller than
    `min_area` dropped. Needs OpenCV; [] without it."""
    try:
        import cv2
    except ImportError:
        return []
    from scipy import ndimage

    mask = ndimage.binary_closing(st.persistence >= threshold, np.ones((3, 3), bool))
    contours, _hier = cv2.findContours(mask.astype(np.uint8), cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
    u0, _v0, _u1, v1 = st.extent
    eps = max(tolerance / st.pixel, 1.5)
    out = []
    for c in contours:
        if cv2.contourArea(c) * st.pixel**2 < min_area:
            continue
        poly = cv2.approxPolyDP(c, eps, True)[:, 0, :].astype(np.float64)
        if len(poly) < 3:
            continue
        out.append(np.c_[u0 + (poly[:, 0] + 0.5) * st.pixel, v1 - (poly[:, 1] + 0.5) * st.pixel])
    return out


def export_stack_svg(
    path: Path,
    s: SectionDef,
    st: Stack,
    polygons: list[np.ndarray],
    units: str,
    scale: int = 100,
    title: str = "",
    threshold: float = 0.5,
) -> Path:
    """The simplified plan to scale: the persistence picture (grey) under
    the outlines filled black (even-odd, so courtyards stay open)."""
    u0, v0, u1, v1 = st.extent
    mm = 1000.0 / scale if units == "m" else 1000.0 / max(u1 - u0, 1e-9)
    width, height = (u1 - u0) * mm, (v1 - v0) * mm

    def pt(x: float, y: float) -> str:
        return f"{(x - u0) * mm:.2f},{(v1 - y) * mm:.2f}"

    grey = (255 - np.clip(st.persistence, 0, 1) * 170).astype(np.uint8)
    data = base64.b64encode(_png(np.dstack([grey] * 3))).decode()
    path_d = " ".join("M " + " L ".join(pt(*p) for p in poly) + " Z" for poly in polygons)
    unit = "m" if units == "m" else "units"
    bar_units = nice_length((u1 - u0) / 4)
    y = height + 8
    lines = [
        '<?xml version="1.0" encoding="UTF-8"?>',
        (
            f'<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink" '
            f'width="{width:.1f}mm" height="{height + 14:.1f}mm" viewBox="0 0 {width:.2f} {height + 14:.2f}">'
        ),
        f"<title>{_esc(title or s.name)}</title>",
        '<rect x="0" y="0" width="100%" height="100%" fill="white"/>',
        (
            f'<image id="persistence" x="0" y="0" width="{width:.2f}" height="{height:.2f}" '
            f'preserveAspectRatio="none" xlink:href="data:image/png;base64,{data}"/>'
        ),
        (
            f'<path id="plan" fill="#111" fill-rule="evenodd" stroke="#111" stroke-width="{0.25 * 100 / scale:.3f}" '
            f'd="{path_d}"/>'
        ),
        (
            f'<g id="scale" font-family="sans-serif" font-size="3"><rect x="5" y="{y:.1f}" '
            f'width="{bar_units * mm:.2f}" height="1.5" fill="#111"/>'
            f'<text x="{5 + bar_units * mm + 2:.1f}" y="{y + 1.5:.1f}">{bar_units:g} {unit}'
            f"{f'  ·  1:{scale}' if units == 'm' else ''}  ·  {_esc(s.name)}: {len(st.offsets)} cuts, kept where "
            f"{threshold:.0%} or more pass</text></g>"
        ),
        "</svg>",
    ]
    path.write_text("\n".join(lines), encoding="utf-8")
    return path


def export_stack_dxf(path: Path, polygons: list[np.ndarray]) -> Path:
    """The simplified plan's outlines as closed polylines (layer PLAN)."""
    out = [
        "0",
        "SECTION",
        "2",
        "HEADER",
        "9",
        "$ACADVER",
        "1",
        "AC1009",
        "0",
        "ENDSEC",
        "0",
        "SECTION",
        "2",
        "TABLES",
        "0",
        "TABLE",
        "2",
        "LAYER",
        "70",
        "1",
        "0",
        "LAYER",
        "2",
        "PLAN",
        "70",
        "0",
        "62",
        "7",
        "6",
        "CONTINUOUS",
        "0",
        "ENDTAB",
        "0",
        "ENDSEC",
        "0",
        "SECTION",
        "2",
        "ENTITIES",
    ]
    for poly in polygons:
        out += ["0", "POLYLINE", "8", "PLAN", "66", "1", "70", "1"]
        for x, y in poly:
            out += ["0", "VERTEX", "8", "PLAN", "10", f"{x:.4f}", "20", f"{y:.4f}", "30", "0.0"]
        out += ["0", "SEQEND", "8", "PLAN"]
    out += ["0", "ENDSEC", "0", "EOF"]
    path.write_text("\n".join(out) + "\n", encoding="utf-8")
    return path


# ------------------------------------------------------------------ export


def _png(image: np.ndarray) -> bytes:
    from PIL import Image

    out = io.BytesIO()
    Image.fromarray(image).save(out, "PNG", optimize=True)
    return out.getvalue()


def _esc(text: str) -> str:
    return text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def nice_length(value: float) -> float:
    exp = math.floor(math.log10(max(value, 1e-12)))
    for m in (1, 2, 5, 10):
        if m * 10**exp >= value:
            return float(m * 10**exp)
    return float(10 ** (exp + 1))


@dataclass
class Styled:
    """A cut drawn with styles: per segment a class name (see STYLES)."""

    classes: np.ndarray  # (k,) str, per cut segment
    loop_classes: list[str] = field(default_factory=list)


#: class -> (stroke colour, stroke width in paper mm at 1:100, fill colour or "")
STYLES: dict[str, tuple[str, float, str]] = {
    "cut": ("#111111", 0.5, "#111111"),
    "wall": ("#1c1f26", 0.6, "#1c1f26"),
    "door": ("#8a5a2b", 0.4, ""),
    "window": ("#1f7fbf", 0.4, ""),
    "floor": ("#9a7b4f", 0.45, ""),
    "roof": ("#b5452b", 0.55, "#b5452b"),
    "vegetation": ("#3a8a3a", 0.3, ""),
    "other": ("#777777", 0.35, ""),
}


def export_svg(
    path: Path,
    s: SectionDef,
    cut: Cut,
    view: Beyond | None,
    units: str,
    scale: int = 100,
    title: str = "",
    styled: Styled | None = None,
    symbols: list[tuple[str, np.ndarray]] | None = None,
) -> Path:
    """To scale (1:scale on paper, mm) when in metres: the beyond picture,
    the closed cut outlines filled, every cut segment stroked by class,
    and element symbols (door swings, window panes) as polylines."""
    u0, v0, u1, v1 = (
        view.extent if view is not None else extent_of(cut.segments.reshape(-1, 2), s, cut)
    )
    mm = 1000.0 / scale if units == "m" else 1000.0 / max(u1 - u0, 1e-9)
    width, height = (u1 - u0) * mm, (v1 - v0) * mm

    def pt(x: float, y: float) -> str:
        return f"{(x - u0) * mm:.2f},{(v1 - y) * mm:.2f}"

    k = scale / 100.0
    lines = [
        '<?xml version="1.0" encoding="UTF-8"?>',
        (
            f'<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink" '
            f'width="{width:.1f}mm" height="{height + 14:.1f}mm" viewBox="0 0 {width:.2f} {height + 14:.2f}">'
        ),
        f"<title>{_esc(title or s.name)}</title>",
        '<rect x="0" y="0" width="100%" height="100%" fill="white"/>',
    ]
    if view is not None:
        data = base64.b64encode(_png(view.image)).decode()
        lines.append(
            f'<image id="beyond" x="0" y="0" width="{width:.2f}" height="{height:.2f}" '
            f'preserveAspectRatio="none" xlink:href="data:image/png;base64,{data}"/>'
        )
    lines.append('<g id="poche" stroke="none" fill-rule="evenodd">')
    for n, loop in enumerate(cut.loops):
        cls = (
            styled.loop_classes[n] if styled is not None and n < len(styled.loop_classes) else "cut"
        )
        fill = STYLES.get(cls, STYLES["cut"])[2]
        if fill:
            lines.append(f'<polygon fill="{fill}" points="{" ".join(pt(*p) for p in loop)}"/>')
    lines.append("</g>")
    classes = styled.classes if styled is not None else np.full(len(cut.segments), "cut")
    for cls in dict.fromkeys(classes.tolist()):
        colour, stroke, _fill = STYLES.get(cls, STYLES["other"])
        lines.append(
            f'<g id="cut-{cls}" stroke="{colour}" stroke-width="{stroke / k:.3f}" '
            f'stroke-linecap="round" fill="none">'
        )
        for a, b in cut.segments[classes == cls]:
            (x1, y1), (x2, y2) = pt(*a).split(","), pt(*b).split(",")
            lines.append(f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}"/>')
        lines.append("</g>")
    if len(cut.points):
        lines.append('<g id="cut-points" fill="#111">')
        for x, y in cut.points[:: max(1, len(cut.points) // 60000)]:
            px, py = pt(x, y).split(",")
            lines.append(f'<circle cx="{px}" cy="{py}" r="{0.25 / k:.3f}"/>')
        lines.append("</g>")
    for cls, poly in symbols or []:
        colour, stroke, _fill = STYLES.get(cls, STYLES["other"])
        lines.append(
            f'<polyline fill="none" stroke="{colour}" stroke-width="{stroke / k:.3f}" '
            f'points="{" ".join(pt(*p) for p in poly)}"/>'
        )
    bar_units = nice_length((u1 - u0) / 4)
    bar = bar_units * mm
    y = height + 8
    unit = "m" if units == "m" else "units"
    what = (
        f"cut at {s.height:.2f} {unit}" if s.kind == "horizontal" else f"vertical, {s.angle:.1f}°"
    )
    lines.append(
        f'<g id="scale" font-family="sans-serif" font-size="3"><rect x="5" y="{y:.1f}" '
        f'width="{bar:.2f}" height="1.5" fill="#111"/>'
        f'<text x="{5 + bar + 2:.1f}" y="{y + 1.5:.1f}">{bar_units:g} {unit}'
        f"{f'  ·  1:{scale}' if units == 'm' else ''}  ·  {_esc(s.name)}, {what}</text></g>"
    )
    lines.append("</svg>")
    path.write_text("\n".join(lines), encoding="utf-8")
    return path


DXF_COLOURS = {
    "cut": 7,
    "wall": 7,
    "door": 30,
    "window": 5,
    "floor": 7,
    "roof": 1,
    "vegetation": 3,
    "ground": 33,
    "other": 8,
}


def export_dxf(
    path: Path,
    s: SectionDef,
    cut: Cut,
    styled: Styled | None = None,
    symbols: list[tuple[str, np.ndarray]] | None = None,
) -> Path:
    """AutoCAD R12 DXF in paper coordinates of the section (metres with a
    scale): a layer per class (CUT_WALL, CUT_DOOR…), closed outlines as
    closed polylines, symbols on SYMBOL_* layers."""
    classes = styled.classes if styled is not None else np.full(len(cut.segments), "cut")
    used = sorted(set(classes.tolist()) | {"cut"} | {c for c, _p in symbols or []})
    out = [
        "0",
        "SECTION",
        "2",
        "HEADER",
        "9",
        "$ACADVER",
        "1",
        "AC1009",
        "0",
        "ENDSEC",
        "0",
        "SECTION",
        "2",
        "TABLES",
        "0",
        "TABLE",
        "2",
        "LAYER",
        "70",
        str(2 * len(used) + 1),
    ]
    for cls in used:
        for prefix in ("CUT_", "SYMBOL_"):
            out += [
                "0",
                "LAYER",
                "2",
                f"{prefix}{cls.upper()}",
                "70",
                "0",
                "62",
                str(DXF_COLOURS.get(cls, 7)),
                "6",
                "CONTINUOUS",
            ]
    out += ["0", "LAYER", "2", "CUT_POINTS", "70", "0", "62", "7", "6", "CONTINUOUS"]
    out += ["0", "ENDTAB", "0", "ENDSEC", "0", "SECTION", "2", "ENTITIES"]
    for (a, b), cls in zip(cut.segments, classes, strict=True):
        out += [
            "0",
            "LINE",
            "8",
            f"CUT_{cls.upper()}",
            "10",
            f"{a[0]:.4f}",
            "20",
            f"{a[1]:.4f}",
            "30",
            "0.0",
            "11",
            f"{b[0]:.4f}",
            "21",
            f"{b[1]:.4f}",
            "31",
            "0.0",
        ]
    for n, loop in enumerate(cut.loops):
        cls = (
            styled.loop_classes[n] if styled is not None and n < len(styled.loop_classes) else "cut"
        )
        out += ["0", "POLYLINE", "8", f"CUT_{cls.upper()}", "66", "1", "70", "1"]
        for x, y in loop:
            out += [
                "0",
                "VERTEX",
                "8",
                f"CUT_{cls.upper()}",
                "10",
                f"{x:.4f}",
                "20",
                f"{y:.4f}",
                "30",
                "0.0",
            ]
        out += ["0", "SEQEND", "8", f"CUT_{cls.upper()}"]
    for x, y in cut.points[:: max(1, len(cut.points) // 60000)]:
        out += ["0", "POINT", "8", "CUT_POINTS", "10", f"{x:.4f}", "20", f"{y:.4f}", "30", "0.0"]
    for cls, poly in symbols or []:
        out += ["0", "POLYLINE", "8", f"SYMBOL_{cls.upper()}", "66", "1", "70", "0"]
        for x, y in poly:
            out += [
                "0",
                "VERTEX",
                "8",
                f"SYMBOL_{cls.upper()}",
                "10",
                f"{x:.4f}",
                "20",
                f"{y:.4f}",
                "30",
                "0.0",
            ]
        out += ["0", "SEQEND", "8", f"SYMBOL_{cls.upper()}"]
    out += ["0", "ENDSEC", "0", "EOF"]
    path.write_text("\n".join(out) + "\n", encoding="utf-8")
    return path


__all__ = [
    "CLASS_KEYS",
    "Beyond",
    "Cut",
    "SectionDef",
    "Stack",
    "Styled",
    "axes",
    "beyond",
    "cut_cloud",
    "cut_in_3d",
    "cut_mesh",
    "export_dxf",
    "export_stack_dxf",
    "export_stack_svg",
    "export_svg",
    "extent_of",
    "from_paper",
    "geometric_classes",
    "loop_classes",
    "offset_section",
    "plane_quad",
    "segment_classes",
    "simplify",
    "stack",
    "stack_points",
    "to_paper",
    "without",
]
