"""Where the reconstruction needs work, and what work: a zone map.

The precision map says how good each point is. For an architectural
survey that is not yet a decision: a poor patch of hedge does not
matter, a poor wall does; and a poor wall may need more computing (the
dense matching ran on reduced photos) or more photos (no computing can
recover a corner two photos glimpsed at a grazing angle).

The cloud is divided into cubic zones (half a metre by default). Each
zone gets:

- **architecture or not**: its points' building-element classes (from
  the shape, or the photos when recognised); vegetation, ground clutter
  and unknown things are left out.
- **error**: the estimated precision combined with the measured local
  noise (median of its points), in cloud units.
- **spacing**: how far apart its points are on the surface.
- **what to do**, for architecture whose error or spacing is above the
  target:

  - *refine*: enough photos see it from well-spread directions, and the
    dense matching worked on reduced photos: matching it again at full
    resolution should bring it within the target. More computing helps.
  - *photos*: too few photos, too narrow an angle, or already matched at
    full detail: only new (closer, other-angle) photos help.

and a **priority** (the error that refining removes, times the zone's
surface): the order in which a progressive reconstruction should spend
its computing.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from hylomorph.reconstruction.precision import PrecisionMap

STATES = ("good", "refine", "photos", "ignored", "unseen")
STATE_INDEX = {k: i for i, k in enumerate(STATES)}
STATE_LABELS = {
    "good": "within the target",
    "refine": "refine: more computing helps",
    "photos": "needs more photos",
    "ignored": "not architecture",
    "unseen": "fewer than 2 photos",
}
STATE_COLOURS = {
    "good": (0.15, 0.70, 0.35),
    "refine": (0.97, 0.60, 0.15),
    "photos": (0.86, 0.18, 0.20),
    "ignored": (0.55, 0.55, 0.58),
    "unseen": (0.35, 0.35, 0.40),
}
#: Element classes a survey is about (sections.CLASS_KEYS order). Floor
#: counts only near walls: inside or beside a building, not open terrain.
ARCHITECTURE = ("wall", "door", "window", "roof")
#: Floor zones within this many zones (horizontally) of a wall zone count.
FLOOR_REACH = 2
MIN_VIEWS = 3
MIN_ANGLE_DEG = 5.0
MIN_POINTS = 8
#: Of a zone's points, at least this share must be architecture.
ARCHITECTURE_SHARE = 0.5


@dataclass
class ZoneMap:
    point_zone: np.ndarray  # (n,) int: zone of each point
    centre: np.ndarray  # (m, 3)
    size: float  # zone edge, cloud units
    count: np.ndarray  # (m,) points
    area: np.ndarray  # (m,) surface area, cloud units²
    error: np.ndarray  # (m,) cloud units (inf: under 2 photos)
    refined_error: np.ndarray  # (m,) predicted after matching at full resolution
    spacing: np.ndarray  # (m,) point spacing on the surface
    views: np.ndarray  # (m,)
    angle: np.ndarray  # (m,) degrees
    state: np.ndarray  # (m,) int8, STATES
    priority: np.ndarray  # (m,) error removed by refining × area
    target: float

    def point_states(self) -> np.ndarray:
        return self.state[self.point_zone]

    def areas(self) -> dict[str, float]:
        """Surface area in each state."""
        return {k: float(self.area[self.state == i].sum()) for i, k in enumerate(STATES)}

    def colours(self) -> np.ndarray:
        """(n, 4) float RGBA per point."""
        table = np.array([(*STATE_COLOURS[k], 1.0) for k in STATES], np.float32)
        return table[self.point_states()]

    def worst(self, share: float = 1.0) -> np.ndarray:
        """Zones to refine, highest priority first, covering `share` of
        the total priority."""
        idx = np.flatnonzero(self.state == STATE_INDEX["refine"])
        if len(idx) == 0:
            return idx
        idx = idx[np.argsort(-self.priority[idx])]
        cum = np.cumsum(self.priority[idx])
        return idx[: int(np.searchsorted(cum, share * cum[-1]) + 1)]


def _median_by(group: np.ndarray, values: np.ndarray, m: int) -> np.ndarray:
    """Median of `values` per group (non-finite counted as +inf)."""
    v = np.where(np.isfinite(values), values, np.inf)
    order = np.lexsort((v, group))
    g, v = group[order], v[order]
    starts = np.searchsorted(g, np.arange(m))
    ends = np.searchsorted(g, np.arange(m), side="right")
    mid = (starts + ends - 1) // 2
    out = np.full(m, np.nan)
    has = ends > starts
    out[has] = v[mid[has]]
    return out


def zone_map(
    xyz: np.ndarray,
    pmap: PrecisionMap,
    classes: np.ndarray | None,
    size: float,
    target: float,
    full_resolution_gain: float = 1.0,
) -> ZoneMap:
    """`classes`: element class index per point (sections.CLASS_KEYS), or
    None to treat everything as architecture. `target`: the error and
    spacing wanted, cloud units. `full_resolution_gain`: how much finer
    the pixel on the surface becomes when matching at full resolution
    (photo size / matching size, at least 1)."""
    from hylomorph.reconstruction import sections as sc

    xyz = np.asarray(xyz, np.float64)
    keys = np.floor((xyz - xyz.min(axis=0)) / size).astype(np.int64)
    _, point_zone, count = np.unique(keys, axis=0, return_inverse=True, return_counts=True)
    point_zone = point_zone.ravel()
    m = len(count)
    centre = np.zeros((m, 3))
    np.add.at(centre, point_zone, xyz)
    centre /= count[:, None]

    # surface area: sub-cells a quarter of the zone wide that hold points
    sub = size / 4
    sub_keys = np.floor((xyz - xyz.min(axis=0)) / sub).astype(np.int64)
    _, first = np.unique(sub_keys, axis=0, return_index=True)
    area = np.bincount(point_zone[first], minlength=m) * sub * sub
    spacing = np.sqrt(area / np.maximum(count, 1))

    precision = np.asarray(pmap.precision, np.float64)
    noise = np.asarray(pmap.noise, np.float64)
    error_pt = np.sqrt(precision**2 + noise**2)
    error = _median_by(point_zone, error_pt, m)
    views = _median_by(point_zone, pmap.views.astype(np.float64), m)
    angle = _median_by(point_zone, pmap.angle.astype(np.float64), m)

    # Matching at full resolution shrinks the triangulation error and the
    # point spacing with the pixel; noise from the scene itself stays.
    gain = max(float(full_resolution_gain), 1.0)
    p_med = _median_by(point_zone, precision, m)
    n_med = _median_by(point_zone, noise, m)
    refined_error = np.sqrt((p_med / gain) ** 2 + (n_med / gain) ** 2)
    refined_spacing = spacing / gain

    if classes is None:
        arch = np.ones(m, bool)
    else:
        classes = np.asarray(classes)
        is_arch = np.isin(classes, [sc.CLASS_INDEX[k] for k in ARCHITECTURE])
        is_floor = classes == sc.CLASS_INDEX["floor"]
        arch_share = np.bincount(point_zone, weights=is_arch, minlength=m) / count
        floor_share = np.bincount(point_zone, weights=is_floor, minlength=m) / count
        arch = arch_share >= ARCHITECTURE_SHARE
        walls = arch & (
            np.bincount(point_zone, weights=classes == sc.CLASS_INDEX["wall"], minlength=m) > 0
        )
        if walls.any():
            from scipy.spatial import cKDTree

            near, _ = cKDTree(centre[walls, :2]).query(
                centre[:, :2], k=1, distance_upper_bound=FLOOR_REACH * size
            )
            arch |= np.isfinite(near) & (arch_share + floor_share >= ARCHITECTURE_SHARE)

    state = np.full(m, STATE_INDEX["good"], np.int8)
    bad = ~(error <= target) | (spacing > 2 * target)
    weak = (views < MIN_VIEWS) | (angle < MIN_ANGLE_DEG)
    fixable = (refined_error <= target) & (refined_spacing <= 2 * target) & ~weak & (gain > 1.05)
    state[bad & fixable] = STATE_INDEX["refine"]
    state[bad & ~fixable] = STATE_INDEX["photos"]
    state[views < 2] = STATE_INDEX["unseen"]
    state[~arch | (count < MIN_POINTS)] = STATE_INDEX["ignored"]
    gain_error = np.where(np.isfinite(error), np.maximum(error - refined_error, 0.0), 0.0)
    priority = np.where(state == STATE_INDEX["refine"], gain_error * area, 0.0)
    return ZoneMap(
        point_zone,
        centre,
        float(size),
        count,
        area,
        error,
        refined_error,
        spacing,
        views,
        angle,
        state,
        priority,
        float(target),
    )


def default_target(zmap_error: np.ndarray, metres_per_unit: float | None) -> float:
    """2 cm (a 1:100 drawing) when the scale is known; else twice the
    median error, so the worst zones stand out."""
    if metres_per_unit:
        return 0.02 / metres_per_unit
    finite = zmap_error[np.isfinite(zmap_error)]
    return float(2 * np.median(finite)) if len(finite) else 1.0


def for_cloud(
    xyz: np.ndarray,
    normals: np.ndarray | None,
    rgb: np.ndarray | None,
    pmap: PrecisionMap,
    metres: bool,
    target: float | None = None,
    gain: float = 1.0,
    labels: np.ndarray | None = None,
    size: float | None = None,
) -> ZoneMap:
    """The zone map of a cloud in the map frame (`xyz`, `normals` already
    transformed; `pmap` lengths in the same units): classes from the
    shape, replaced by `labels` (element per point, -1 unknown) where
    known. Without a metric frame, sizes follow the point spacing as if it
    were 2 cm."""
    from hylomorph.reconstruction import elements
    from hylomorph.reconstruction import sections as sc
    from hylomorph.reconstruction.cleaning import median_spacing

    xyz = np.asarray(xyz, np.float64)
    unit = 1.0 if metres else median_spacing(xyz) / 0.02
    ground = elements.ground_heights(xyz, 0.5 * unit, 30.0 * unit)
    classes = sc.geometric_classes(normals, rgb, xyz[:, 2] - ground(xyz), unit)
    if labels is not None:
        classes = np.where(np.asarray(labels) >= 0, labels, classes).astype(np.int8)
    size = size or 0.5 * unit
    if target is None:
        target = 0.02 * unit if metres else zone_map(xyz, pmap, classes, size, 1.0, gain).error
        if not metres:
            target = default_target(target, None)
    return zone_map(xyz, pmap, classes, size, float(target), gain)
