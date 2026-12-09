"""Measurements on a DEM, as Metashape's: the area of a polygon (flat and
over the ground), the volume above and below a base surface (stockpiles,
pits), the profile under a line and contour lines.

All in map coordinates (x east, y north, z up) and the DEM's units (metres
when the model is to scale). The DEM is mapping.load_dem's array: row 0 at
the top edge y0, cells `resolution` wide, NODATA where nothing was seen.
"""

from __future__ import annotations

import itertools
import math
from dataclasses import dataclass, field

import numpy as np

from hylomorph.reconstruction.mapping import NODATA, DemInfo

#: Volume base surfaces: from the DEM heights along the polygon's outline,
#: or a typed level.
BASES = ("Best fit plane", "Mean level", "Lowest point", "Custom level")
#: Contours: at most this many cells are traced (a finer DEM is averaged).
CONTOUR_MAX_CELLS = 2_000_000


# ------------------------------------------------------------------ helpers


def polygon_area(points: np.ndarray) -> float:
    p = np.asarray(points, dtype=np.float64)
    if len(p) < 3:
        return 0.0
    x, y = p[:, 0], p[:, 1]
    return float(abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))) / 2)


def polyline_length(points: np.ndarray, closed: bool = False) -> float:
    p = np.asarray(points, dtype=np.float64)
    if len(p) < 2:
        return 0.0
    if closed:
        p = np.vstack([p, p[:1]])
    return float(np.linalg.norm(np.diff(p[:, :2], axis=0), axis=1).sum())


def polygon_mask(info: DemInfo, polygon: np.ndarray) -> np.ndarray:
    """Cells whose centre is inside the polygon."""
    from PIL import Image as PILImage
    from PIL import ImageDraw

    p = np.asarray(polygon, dtype=np.float64)
    cols = (p[:, 0] - info.x0) / info.resolution - 0.5
    rows = (info.y0 - p[:, 1]) / info.resolution - 0.5
    mask = PILImage.new("L", (info.width, info.height), 0)
    ImageDraw.Draw(mask).polygon(
        [(float(c), float(r)) for c, r in zip(cols, rows, strict=True)], fill=1
    )
    return np.asarray(mask, dtype=bool)


def _valid(z: np.ndarray) -> np.ndarray:
    return (z != NODATA) & np.isfinite(z)


def sample(z: np.ndarray, info: DemInfo, xy: np.ndarray) -> np.ndarray:
    """Bilinear heights at map points (NaN where the DEM has none)."""
    xy = np.asarray(xy, dtype=np.float64)
    c = (xy[:, 0] - info.x0) / info.resolution - 0.5
    r = (info.y0 - xy[:, 1]) / info.resolution - 0.5
    c0, r0 = np.floor(c).astype(np.int64), np.floor(r).astype(np.int64)
    fc, fr = c - c0, r - r0
    out = np.zeros(len(xy))
    weight = np.zeros(len(xy))
    valid = _valid(z)
    for dr, dc, w in (
        (0, 0, (1 - fr) * (1 - fc)),
        (0, 1, (1 - fr) * fc),
        (1, 0, fr * (1 - fc)),
        (1, 1, fr * fc),
    ):
        rr, cc = r0 + dr, c0 + dc
        inside = (rr >= 0) & (rr < info.height) & (cc >= 0) & (cc < info.width)
        ok = np.zeros(len(xy), dtype=bool)
        ok[inside] = valid[rr[inside], cc[inside]]
        out[ok] += w[ok] * z[rr[ok], cc[ok]]
        weight[ok] += w[ok]
    with np.errstate(invalid="ignore", divide="ignore"):
        result = out / weight
    result[weight < 0.5] = np.nan  # mostly over cells with no height
    return result


def _densify(points: np.ndarray, step: float, closed: bool = False) -> np.ndarray:
    p = np.asarray(points, dtype=np.float64)[:, :2]
    if closed:
        p = np.vstack([p, p[:1]])
    out = []
    for a, b in itertools.pairwise(p):
        n = max(math.ceil(np.linalg.norm(b - a) / step), 1)
        t = np.arange(n) / n
        out.append(a + (b - a) * t[:, None])
    out.append(p[-1:])
    return np.vstack(out)


# --------------------------------------------------------------- area/volume


@dataclass
class VolumeResult:
    area: float  # flat (projected) area
    surface_area: float  # over the ground
    perimeter: float
    cut: float  # volume above the base
    fill: float  # volume below the base (space to fill up to it)
    base: str
    base_level: float | None  # for level bases; the plane's mean height otherwise
    covered: float  # share of the polygon with heights
    cells: int

    @property
    def net(self) -> float:
        return self.cut - self.fill


def surface_area(z: np.ndarray, mask: np.ndarray, resolution: float) -> float:
    """The DEM's surface inside the mask: each cell tilted by the local
    slope (cells with no height count flat)."""
    valid = _valid(z)
    zf = np.where(valid, z, np.nan).astype(np.float64)
    gy, gx = np.gradient(zf, resolution)
    tilt = np.sqrt(1 + gx**2 + gy**2)
    tilt = np.where(np.isfinite(tilt), tilt, 1.0)
    return float((tilt[mask]).sum() * resolution * resolution)


def base_surface(
    z: np.ndarray, info: DemInfo, polygon: np.ndarray, base: str, level: float | None = None
) -> tuple[np.ndarray, float | None]:
    """Base height on every cell, from the outline's heights (or level)."""
    rows, cols = np.mgrid[0 : info.height, 0 : info.width]
    x = info.x0 + (cols + 0.5) * info.resolution
    y = info.y0 - (rows + 0.5) * info.resolution
    if base == "Custom level":
        if level is None:
            raise ValueError("A custom level needs a height")
        return np.full(z.shape, float(level)), float(level)
    edge = _densify(polygon, info.resolution, closed=True)
    h = sample(z, info, edge)
    ok = np.isfinite(h)
    if ok.sum() < 3:
        raise ValueError("The outline is off the DEM: draw it over ground with heights")
    if base == "Mean level":
        value = float(h[ok].mean())
        return np.full(z.shape, value), value
    if base == "Lowest point":
        value = float(h[ok].min())
        return np.full(z.shape, value), value
    a = np.c_[edge[ok, 0] - x.mean(), edge[ok, 1] - y.mean(), np.ones(ok.sum())]
    coef, *_ = np.linalg.lstsq(a, h[ok], rcond=None)
    plane = coef[0] * (x - x.mean()) + coef[1] * (y - y.mean()) + coef[2]
    return plane, float(coef[2])


def volume(
    z: np.ndarray,
    info: DemInfo,
    polygon: np.ndarray,
    base: str = "Best fit plane",
    level: float | None = None,
) -> VolumeResult:
    polygon = np.asarray(polygon, dtype=np.float64)[:, :2]
    mask = polygon_mask(info, polygon)
    valid = _valid(z) & mask
    plane, base_level = base_surface(z, info, polygon, base, level)
    diff = np.where(valid, z - plane, 0.0)
    cell = info.resolution**2
    cells = int(mask.sum())
    return VolumeResult(
        area=polygon_area(polygon),
        surface_area=surface_area(z, mask, info.resolution),
        perimeter=polyline_length(polygon, closed=True),
        cut=float(np.clip(diff, 0, None).sum() * cell),
        fill=float(np.clip(-diff, 0, None).sum() * cell),
        base=base,
        base_level=base_level,
        covered=float(valid.sum() / cells) if cells else 0.0,
        cells=cells,
    )


# -------------------------------------------------------------------- profile


@dataclass
class Profile:
    distance: np.ndarray
    xy: np.ndarray
    z: np.ndarray  # NaN where the DEM has no height
    length: float  # along the ground, flat
    surface_length: float  # following the heights
    climb: float
    descent: float
    vertices: list[float] = field(default_factory=list)  # distance of each drawn vertex

    def to_csv(self) -> str:
        lines = ["distance,x,y,z"]
        for d, (x, y), h in zip(self.distance, self.xy, self.z, strict=True):
            lines.append(f"{d:.4f},{x:.4f},{y:.4f},{'' if not np.isfinite(h) else f'{h:.4f}'}")
        return "\n".join(lines) + "\n"


def profile(z: np.ndarray, info: DemInfo, line: np.ndarray, step: float | None = None) -> Profile:
    line = np.asarray(line, dtype=np.float64)[:, :2]
    step = step or info.resolution
    xy = _densify(line, step)
    seg = np.linalg.norm(np.diff(xy, axis=0), axis=1)
    distance = np.r_[0.0, np.cumsum(seg)]
    h = sample(z, info, xy)
    dh = np.diff(h)
    ok = np.isfinite(dh)
    surface = float(np.hypot(seg[ok], dh[ok]).sum() + seg[~ok].sum())
    vertices = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(line, axis=0), axis=1))].tolist()
    return Profile(
        distance,
        xy,
        h,
        float(distance[-1]),
        surface,
        float(dh[ok & (dh > 0)].sum()),
        float(-dh[ok & (dh < 0)].sum()),
        vertices,
    )


# ------------------------------------------------------------------- contours


@dataclass
class Contour:
    level: float
    major: bool
    points: np.ndarray  # (n, 2) map coordinates
    closed: bool


def nice_interval(zmin: float, zmax: float, lines: int = 20) -> float:
    span = max(zmax - zmin, 1e-9) / lines
    base = 10 ** math.floor(math.log10(span))
    for m in (1, 2, 2.5, 5, 10):
        if base * m >= span:
            return base * m
    return base * 10


def _smooth(z: np.ndarray, valid: np.ndarray, sigma: float) -> np.ndarray:
    from scipy import ndimage

    if sigma <= 0:
        return np.where(valid, z, np.nan)
    w = ndimage.gaussian_filter(valid.astype(np.float64), sigma)
    s = ndimage.gaussian_filter(np.where(valid, z, 0.0).astype(np.float64), sigma)
    with np.errstate(invalid="ignore", divide="ignore"):
        out = s / w
    return np.where(valid, out, np.nan)


# Marching squares: corners (top-left, top-right, bottom-right,
# bottom-left) above the level -> pairs of crossed edges (0 top, 1 right,
# 2 bottom, 3 left). Saddles (5, 10) are split by the cell's mean.
_CASES = {
    1: [(3, 0)],
    2: [(0, 1)],
    3: [(3, 1)],
    4: [(1, 2)],
    6: [(0, 2)],
    7: [(3, 2)],
    8: [(2, 3)],
    9: [(2, 0)],
    11: [(2, 1)],
    12: [(1, 3)],
    13: [(1, 0)],
    14: [(0, 3)],
}
# (centre above: the low corners are cut off; centre below: the high ones)
_SADDLE = {5: ([(0, 1), (2, 3)], [(3, 0), (1, 2)]), 10: ([(3, 0), (1, 2)], [(0, 1), (2, 3)])}


def _trace(f: np.ndarray, level: float) -> list[tuple[np.ndarray, bool]]:
    """Iso-lines of a grid (NaN = no data) in (row, col) coordinates."""
    tl, tr, br, bl = f[:-1, :-1], f[:-1, 1:], f[1:, 1:], f[1:, :-1]
    ok = np.isfinite(tl) & np.isfinite(tr) & np.isfinite(br) & np.isfinite(bl)
    idx = (tl > level) * 1 + (tr > level) * 2 + (br > level) * 4 + (bl > level) * 8
    idx[~ok] = 0
    rows, cols = np.nonzero((idx != 0) & (idx != 15))
    if len(rows) == 0:
        return []

    def crossing(r: int, c: int, edge: int) -> tuple[tuple, tuple[float, float]]:
        # The edge's key (shared by both cells) and the crossing point.
        if edge == 0:
            a, b, key, p0, p1 = f[r, c], f[r, c + 1], ("h", r, c), (r, c), (r, c + 1)
        elif edge == 2:
            a, b, key, p0, p1 = (
                f[r + 1, c],
                f[r + 1, c + 1],
                ("h", r + 1, c),
                (r + 1, c),
                (r + 1, c + 1),
            )
        elif edge == 3:
            a, b, key, p0, p1 = f[r, c], f[r + 1, c], ("v", r, c), (r, c), (r + 1, c)
        else:
            a, b, key, p0, p1 = (
                f[r, c + 1],
                f[r + 1, c + 1],
                ("v", r, c + 1),
                (r, c + 1),
                (r + 1, c + 1),
            )
        t = (level - a) / (b - a) if b != a else 0.5
        return key, (p0[0] + (p1[0] - p0[0]) * t, p0[1] + (p1[1] - p0[1]) * t)

    links: dict[tuple, list[tuple]] = {}
    where: dict[tuple, tuple[float, float]] = {}
    for r, c in zip(rows.tolist(), cols.tolist(), strict=True):
        case = int(idx[r, c])
        if case in _SADDLE:
            centre = (f[r, c] + f[r, c + 1] + f[r + 1, c] + f[r + 1, c + 1]) / 4
            pairs = _SADDLE[case][0 if centre > level else 1]
        else:
            pairs = _CASES[case]
        for e0, e1 in pairs:
            k0, x0 = crossing(r, c, e0)
            k1, x1 = crossing(r, c, e1)
            where[k0], where[k1] = x0, x1
            links.setdefault(k0, []).append(k1)
            links.setdefault(k1, []).append(k0)
    lines = []
    seen: set[tuple] = set()
    # Open lines start at an end (one link), then the closed loops.
    starts = [k for k, v in links.items() if len(v) == 1] + list(links)
    for start in starts:
        if start in seen:
            continue
        chain = [start]
        seen.add(start)
        prev, cur = None, start
        while True:
            nxt = next((k for k in links[cur] if k != prev and k not in seen), None)
            if nxt is None:
                break
            chain.append(nxt)
            seen.add(nxt)
            prev, cur = cur, nxt
        closed = len(chain) > 2 and start in links[cur]
        if len(chain) >= 2:
            lines.append((np.array([where[k] for k in chain]), closed))
    return lines


def simplify(points: np.ndarray, tolerance: float) -> np.ndarray:
    """Douglas-Peucker."""
    if len(points) < 3 or tolerance <= 0:
        return points
    keep = np.zeros(len(points), dtype=bool)
    keep[0] = keep[-1] = True
    stack = [(0, len(points) - 1)]
    while stack:
        a, b = stack.pop()
        if b <= a + 1:
            continue
        seg = points[b] - points[a]
        n = np.linalg.norm(seg)
        rel = points[a + 1 : b] - points[a]
        d = (
            np.abs(seg[0] * rel[:, 1] - seg[1] * rel[:, 0]) / n
            if n > 0
            else np.linalg.norm(rel, axis=1)
        )
        i = int(np.argmax(d))
        if d[i] > tolerance:
            keep[a + 1 + i] = True
            stack += [(a, a + 1 + i), (a + 1 + i, b)]
    return points[keep]


def contours(
    z: np.ndarray,
    info: DemInfo,
    interval: float,
    major_every: int = 5,
    smoothing: float = 1.0,
    start: float | None = None,
    progress=None,
) -> list[Contour]:
    """Contour lines every `interval` (every `major_every`-th is major),
    after smoothing the DEM by `smoothing` cells (noise makes ragged
    lines)."""
    if interval <= 0:
        raise ValueError("The contour interval must be positive")
    valid = _valid(z)
    if not valid.any():
        return []
    factor = max(1, math.ceil(math.sqrt(z.size / CONTOUR_MAX_CELLS)))
    res = info.resolution * factor
    if factor > 1:  # average blocks of cells
        h, w = (z.shape[0] // factor) * factor, (z.shape[1] // factor) * factor
        zz = (
            np.where(valid, z, 0.0)[:h, :w]
            .reshape(h // factor, factor, w // factor, factor)
            .sum(axis=(1, 3))
        )
        nn = valid[:h, :w].reshape(h // factor, factor, w // factor, factor).sum(axis=(1, 3))
        with np.errstate(invalid="ignore", divide="ignore"):
            grid = np.where(nn > factor * factor / 2, zz / np.maximum(nn, 1), np.nan)
        valid_g = np.isfinite(grid)
        grid = _smooth(np.nan_to_num(grid), valid_g, smoothing)
    else:
        grid = _smooth(z.astype(np.float64), valid, smoothing)
    lo, hi = float(np.nanmin(grid)), float(np.nanmax(grid))
    offset = start or 0.0
    steps = range(math.ceil((lo - offset) / interval), math.floor((hi - offset) / interval) + 1)
    out = []
    for n, k in enumerate(steps):
        if progress is not None and n % 10 == 0:
            progress(f"Contours: {n}/{len(steps)} levels")
        level = offset + k * interval
        major = k % max(major_every, 1) == 0
        for rc, closed in _trace(grid, float(level)):
            x = info.x0 + (rc[:, 1] + 0.5) * res
            y = info.y0 - (rc[:, 0] + 0.5) * res
            pts = simplify(np.c_[x, y], res * 0.25)
            out.append(Contour(float(level), bool(major), pts, closed))
    return out


# --------------------------------------------------------------------- export


def contours_dxf(lines: list[Contour], path, units_metres: bool = True) -> None:
    """DXF R12: each contour a 3D POLYLINE at its height, on layer
    CONTOUR_MAJOR or CONTOUR_MINOR (readable by any CAD/GIS)."""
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
        "2",
    ]
    for name, colour in (("CONTOUR_MAJOR", 1), ("CONTOUR_MINOR", 8)):
        out += ["0", "LAYER", "2", name, "70", "0", "62", str(colour), "6", "CONTINUOUS"]
    out += ["0", "ENDTAB", "0", "ENDSEC", "0", "SECTION", "2", "ENTITIES"]
    for line in lines:
        layer = "CONTOUR_MAJOR" if line.major else "CONTOUR_MINOR"
        out += [
            "0",
            "POLYLINE",
            "8",
            layer,
            "66",
            "1",
            "10",
            "0.0",
            "20",
            "0.0",
            "30",
            f"{line.level:.4f}",
            "70",
            str(8 | (1 if line.closed else 0)),
        ]
        for x, y in line.points:
            out += [
                "0",
                "VERTEX",
                "8",
                layer,
                "10",
                f"{x:.4f}",
                "20",
                f"{y:.4f}",
                "30",
                f"{line.level:.4f}",
                "70",
                "32",
            ]
        out += ["0", "SEQEND", "8", layer]
    out += ["0", "ENDSEC", "0", "EOF"]
    with open(path, "w", encoding="ascii", newline="\r\n") as f:
        f.write("\n".join(out) + "\n")


def contours_geojson(lines: list[Contour], path, epsg: int | None = None) -> None:
    import json

    features = [
        {
            "type": "Feature",
            "properties": {"elevation": round(c.level, 4), "major": c.major},
            "geometry": {
                "type": "LineString",
                "coordinates": [
                    [round(float(x), 4), round(float(y), 4), round(c.level, 4)]
                    for x, y in (np.vstack([c.points, c.points[:1]]) if c.closed else c.points)
                ],
            },
        }
        for c in lines
    ]
    data: dict = {"type": "FeatureCollection", "features": features}
    if epsg:
        data["crs"] = {"type": "name", "properties": {"name": f"urn:ogc:def:crs:EPSG::{epsg}"}}
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f)
