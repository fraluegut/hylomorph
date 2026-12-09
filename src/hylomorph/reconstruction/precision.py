"""How good each part of the reconstruction is: a precision map.

Photogrammetry is not equally good everywhere. A wall seen closely by
twenty photos from different sides is measured to a few millimetres; a
roof corner glimpsed at a grazing angle by two far photos may be off by
centimetres. Metashape shows this as point *confidence* (how many depth
maps agree on a point). This module computes that and more, per point of
the dense cloud:

- **views**: how many aligned photos really see the point (in frame,
  facing it, and not hidden behind other points: a z-buffer per photo).
- **resolution** (GSD): the size of one photo pixel on the surface, for
  the photos that see it (harmonic mean, so close photos dominate, as
  they do in dense matching), and for the best one.
- **angle**: the spread of the viewing rays. Depth comes from the angle
  between rays: two photos from nearly the same place give poor depth
  however sharp they are.
- **estimated precision** (1σ): the classic triangulation error budget,
  from those three: lateral error ≈ GSD · σ_px, depth error ≈ GSD · σ_px
  / (2 tan(angle / 2)), averaged down by the number of views. σ_px is the
  alignment's mean reprojection error (how well the photos agree, in
  pixels).
- **local noise**: the measured scatter of the points about their local
  plane. On smooth surfaces this is the real noise; on gravel or foliage
  it also includes genuine roughness.

On a model, each vertex takes the values of the cloud around it, plus its
**distance to the cloud**: model surface far from any measured point was
invented by the surface reconstruction (filled holes, extrapolation).
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from itertools import pairwise
from pathlib import Path

import numpy as np

from hylomorph.engines.cancel import CancelToken, check

#: Z-buffer cells per photo along the long side (≈ 10 px cells on 4K photos).
ZBUFFER_CELLS = 480
DEPTH_TOLERANCE = 0.03
MIN_FACING = 0.1
#: Below this ray spread depth is ill-posed; clamp to keep numbers finite.
MIN_ANGLE_DEG = 1.0
#: Dense matching precision is no better than this many pixels, however
#: well the alignment's tie points agree.
MIN_SIGMA_PX = 0.5
#: Errors of overlapping views are far from independent (same light, same
#: texture, fusion keeps a few depth maps): averaging gains at most this
#: many views' worth.
MAX_EFFECTIVE_VIEWS = 4
NOISE_NEIGHBOURS = 12
MAX_NOISE_POINTS = 3_000_000
PER_IMAGE_S = 0.08

MEASURES = {
    # key: (label, unit kind, higher is better)
    "precision": ("Estimated precision", "length", False),
    "views": ("Photos seeing it", "count", True),
    "gsd": ("Resolution (pixel size)", "length", False),
    "angle": ("View angle spread", "degrees", True),
    "noise": ("Local noise", "length", False),
    "model_distance": ("Distance to the cloud (model)", "length", False),
    "zones": ("Zones: what to do (architecture)", "zone", False),
}


@dataclass
class PrecisionMap:
    views: np.ndarray  # (n,) int16
    gsd: np.ndarray  # (n,) float32, cloud units per pixel (harmonic mean over views)
    gsd_best: np.ndarray  # (n,) float32
    angle: np.ndarray  # (n,) float32, degrees
    noise: np.ndarray  # (n,) float32, cloud units
    precision: np.ndarray  # (n,) float32, cloud units (inf: fewer than 2 views)
    sigma_px: float
    cloud_path: str = ""

    def __len__(self) -> int:
        return len(self.views)

    def values(self, measure: str) -> np.ndarray:
        return np.asarray(getattr(self, measure), dtype=np.float64)

    def save(self, path: Path) -> None:
        np.savez_compressed(
            path,
            views=self.views,
            gsd=self.gsd,
            gsd_best=self.gsd_best,
            angle=self.angle,
            noise=self.noise,
            precision=self.precision,
            sigma_px=self.sigma_px,
            cloud_path=self.cloud_path,
        )

    @classmethod
    def load(cls, path: Path) -> PrecisionMap:
        d = np.load(path)
        return cls(
            d["views"],
            d["gsd"],
            d["gsd_best"],
            d["angle"],
            d["noise"],
            d["precision"],
            float(d["sigma_px"]),
            str(d["cloud_path"]),
        )


def estimate_seconds(points: int, images: int) -> float:
    return 3.0 + images * PER_IMAGE_S * min(1.0, points / 250_000 + 0.2) + points * 6e-6


def triangulation_sigma(
    gsd: np.ndarray, angle_deg: np.ndarray, views: np.ndarray, sigma_px: float
) -> np.ndarray:
    """1σ position error from pixel size, ray spread and view count."""
    gsd = np.asarray(gsd, dtype=np.float64)
    half = np.radians(np.maximum(np.asarray(angle_deg, dtype=np.float64), MIN_ANGLE_DEG)) / 2
    lateral = gsd * sigma_px
    depth = lateral / (2 * np.tan(half))
    effective = np.clip(np.asarray(views, dtype=np.float64) - 1, 1, MAX_EFFECTIVE_VIEWS)
    sigma = np.sqrt(lateral**2 + depth**2) / np.sqrt(effective)
    return np.where(np.asarray(views) >= 2, sigma, np.inf)


def local_noise(xyz: np.ndarray, k: int = NOISE_NEIGHBOURS) -> np.ndarray:
    """RMS distance of each point's neighbourhood to its own best plane."""
    from scipy.spatial import cKDTree

    xyz = np.asarray(xyz, dtype=np.float64)
    n = len(xyz)
    if n <= k:
        return np.zeros(n, dtype=np.float32)
    sample = np.arange(n)
    if n > MAX_NOISE_POINTS:
        sample = np.sort(np.random.default_rng(0).choice(n, MAX_NOISE_POINTS, replace=False))
    tree = cKDTree(xyz)
    out = np.empty(len(sample), dtype=np.float32)
    for start in range(0, len(sample), 200_000):
        block = sample[start : start + 200_000]
        _, idx = tree.query(xyz[block], k=k, workers=-1)
        pts = xyz[idx]
        d = pts - pts.mean(axis=1, keepdims=True)
        cov = np.einsum("nki,nkj->nij", d, d) / k
        out[start : start + len(block)] = np.sqrt(np.maximum(np.linalg.eigvalsh(cov)[:, 0], 0.0))
    if len(sample) == n:
        return out
    _, nearest = cKDTree(xyz[sample]).query(xyz, k=1, workers=-1)
    return out[nearest]


def analyse(
    xyz: np.ndarray,
    model_dir: Path,
    cloud_path: str = "",
    matching_size: int | None = None,
    progress: Callable[[str], None] | None = None,
    cancel_token: CancelToken | None = None,
) -> PrecisionMap:
    """`matching_size`: longest image side the dense matching worked at
    (the quality preset's), when smaller than the aligned photos: the
    surface was measured at that coarser pixel size."""
    import pycolmap

    from hylomorph.reconstruction.materials import _normals, make_sites

    say = progress or (lambda _m: None)
    xyz = np.asarray(xyz, dtype=np.float64)
    say(f"Grouping {len(xyz):,} points…")
    centres, point_site, voxel = make_sites(xyz)
    n = len(centres)
    normals = _normals(centres)
    check(cancel_token)

    rec = pycolmap.Reconstruction(str(model_dir))
    images = [im for im in rec.images.values() if im.has_pose]
    if not images:
        raise ValueError("No aligned photos in " + str(model_dir))
    try:
        sigma_px = float(rec.compute_mean_reprojection_error())
    except Exception:  # noqa: BLE001 - older pycolmap
        sigma_px = 0.0
    if not np.isfinite(sigma_px) or sigma_px <= 0:
        sigma_px = 0.7
    sigma_px = float(np.clip(sigma_px, MIN_SIGMA_PX, 3.0))

    views = np.zeros(n, dtype=np.int32)
    inv_gsd_sum = np.zeros(n)
    gsd_best = np.full(n, np.inf)
    direction_sum = np.zeros((n, 3))
    for k, image in enumerate(images):
        check(cancel_token)
        if k % 10 == 0:
            say(f"Checking which photos see each point: {k + 1}/{len(images)} photos")
        camera = image.camera
        pose = image.cam_from_world().matrix()
        cam = centres @ pose[:, :3].T + pose[:, 3]
        front = np.flatnonzero(cam[:, 2] > 1e-9)
        if len(front) == 0:
            continue
        px = np.asarray(camera.img_from_cam(cam[front]), dtype=np.float64)
        inside = (
            (px[:, 0] >= 0)
            & (px[:, 0] < camera.width)
            & (px[:, 1] >= 0)
            & (px[:, 1] < camera.height)
        )
        idx, px, depth = front[inside], px[inside], cam[front[inside], 2]
        if len(idx) == 0:
            continue
        scale = ZBUFFER_CELLS / max(camera.width, camera.height)
        gw, gh = max(int(camera.width * scale), 1), max(int(camera.height * scale), 1)
        cell = np.minimum((px[:, 1] * scale).astype(np.int64), gh - 1) * gw + np.minimum(
            (px[:, 0] * scale).astype(np.int64), gw - 1
        )
        zbuf = np.full(gw * gh, np.inf)
        np.minimum.at(zbuf, cell, depth)
        visible = depth <= zbuf[cell] * (1 + DEPTH_TOLERANCE) + 1.5 * voxel
        ray = np.asarray(image.projection_center()) - centres[idx]
        distance = np.maximum(np.linalg.norm(ray, axis=1), 1e-12)
        ray /= distance[:, None]
        if normals is not None:
            visible &= np.abs((ray * normals[idx]).sum(axis=1)) > MIN_FACING
        idx, ray, depth = idx[visible], ray[visible], depth[visible]
        coarser = (
            max(camera.width, camera.height) / matching_size
            if matching_size and matching_size > 0
            else 1.0
        )
        gsd = depth / camera.mean_focal_length() * max(coarser, 1.0)
        views[idx] += 1
        inv_gsd_sum[idx] += 1.0 / gsd
        np.minimum.at(gsd_best, idx, gsd)
        direction_sum[idx] += ray

    seen = views > 0
    gsd_site = np.where(seen, views / np.maximum(inv_gsd_sum, 1e-30), np.inf)
    resultant = np.linalg.norm(direction_sum, axis=1) / np.maximum(views, 1)
    angle_site = np.where(views >= 2, np.degrees(2 * np.arccos(np.clip(resultant, 0.0, 1.0))), 0.0)
    say(f"{int(seen.sum()):,} of {n:,} areas seen by a photo; measuring the local noise…")
    check(cancel_token)
    noise = local_noise(xyz)

    v = views[point_site].astype(np.int16)
    g = gsd_site[point_site].astype(np.float32)
    a = angle_site[point_site].astype(np.float32)
    result = PrecisionMap(
        views=v,
        gsd=g,
        gsd_best=gsd_best[point_site].astype(np.float32),
        angle=a,
        noise=noise,
        precision=triangulation_sigma(g, a, v, sigma_px).astype(np.float32),
        sigma_px=sigma_px,
        cloud_path=cloud_path,
    )
    finite = np.isfinite(result.precision)
    say(
        f"Median estimated precision {np.median(result.precision[finite]) if finite.any() else float('nan'):.3g} units; "
        f"median {int(np.median(v))} photos per point; σ = {sigma_px:.2f} px"
    )
    return result


# ------------------------------------------------------------------ display

#: Good (green) → fair (yellow) → poor (red).
_STOPS = np.array(
    [
        [0.15, 0.70, 0.35],
        [0.55, 0.82, 0.30],
        [0.98, 0.85, 0.25],
        [0.97, 0.50, 0.20],
        [0.86, 0.18, 0.20],
    ]
)
UNSEEN_COLOR = (0.35, 0.35, 0.40)


def colormap(t: np.ndarray) -> np.ndarray:
    """t in [0, 1] (0 = good) → RGB."""
    t = np.clip(np.nan_to_num(np.asarray(t, dtype=np.float64), nan=1.0), 0.0, 1.0) * (
        len(_STOPS) - 1
    )
    i = np.minimum(t.astype(np.int64), len(_STOPS) - 2)
    f = (t - i)[:, None]
    return _STOPS[i] * (1 - f) + _STOPS[i + 1] * f


def scale_for(measure: str, values: np.ndarray) -> tuple[float, float, bool]:
    """(good end, bad end, logarithmic) for colouring a measure."""
    finite = values[np.isfinite(values)]
    if measure == "views":
        return 12.0, 2.0, False
    if measure == "angle":
        return 40.0, 3.0, False
    if len(finite) == 0:
        return 0.0, 1.0, False
    lo, hi = np.percentile(finite, [5, 95])
    if lo <= 0:
        lo = max(hi * 1e-3, 1e-12)
    if hi <= lo:
        hi = lo * 2
    return float(lo), float(hi), True


def normalised(
    measure: str, values: np.ndarray, scale: tuple[float, float, bool] | None = None
) -> np.ndarray:
    good, bad, log = scale or scale_for(measure, values)
    v = np.asarray(values, dtype=np.float64)
    if log:
        with np.errstate(divide="ignore", invalid="ignore"):
            t = (np.log(v) - np.log(good)) / (np.log(bad) - np.log(good))
    else:
        t = (v - good) / (bad - good)
    return np.where(np.isfinite(v), t, 1.0)


def colors(
    measure: str,
    values: np.ndarray,
    scale: tuple[float, float, bool] | None = None,
    unseen: np.ndarray | None = None,
) -> np.ndarray:
    """(n, 4) float RGBA."""
    rgb = colormap(normalised(measure, values, scale))
    if unseen is not None:
        rgb[unseen] = UNSEEN_COLOR
    return np.concatenate([rgb, np.ones((len(rgb), 1))], axis=1).astype(np.float32)


def bands(
    measure: str, values: np.ndarray, metres_per_unit: float | None
) -> list[tuple[str, float, tuple]]:
    """Shares of the points in a few quality bands: (label, share, colour)."""
    v = np.asarray(values, dtype=np.float64)
    n = max(len(v), 1)
    out: list[tuple[str, float, tuple]] = []
    if measure == "views":
        edges = [
            (0, 1, "not seen"),
            (1, 2, "1 photo"),
            (2, 3, "2 photos"),
            (3, 6, "3–5 photos"),
            (6, 12, "6–11 photos"),
            (12, np.inf, "12+ photos"),
        ]
        for lo, hi, label in edges:
            share = float(((v >= lo) & (v < hi)).sum()) / n
            colour = (
                UNSEEN_COLOR if hi <= 1 else tuple(colormap(normalised("views", np.array([lo])))[0])
            )
            out.append((label, share, colour))
        return out
    if measure == "angle":
        edges = [(0, 5), (5, 10), (10, 20), (20, 40), (40, 181)]
        for lo, hi in edges:
            share = float(((v >= lo) & (v < hi)).sum()) / n
            label = f"{lo}°–{hi}°" if hi <= 180 else f"over {lo}°"
            out.append(
                (
                    label,
                    share,
                    tuple(colormap(normalised("angle", np.array([(lo + min(hi, 60)) / 2])))[0]),
                )
            )
        return out
    # lengths: nice edges in mm when the scale is known, else relative
    finite = v[np.isfinite(v)]
    if metres_per_unit:
        mm = finite * metres_per_unit * 1000
        edges_mm = [0, 2, 5, 10, 20, 50, 100, 200, np.inf]
        scale = scale_for(measure, v)
        for lo, hi in pairwise(edges_mm):
            share = float(((mm >= lo) & (mm < hi)).sum()) / n
            if share < 0.0005:
                continue
            label = _mm(lo) + "–" + _mm(hi) if np.isfinite(hi) else "over " + _mm(lo)
            mid = (lo + (hi if np.isfinite(hi) else lo * 2)) / 2 / (metres_per_unit * 1000)
            out.append(
                (label, share, tuple(colormap(normalised(measure, np.array([mid]), scale))[0]))
            )
    else:
        scale = scale_for(measure, v)
        qs = np.percentile(finite, [0, 25, 50, 75, 100]) if len(finite) else np.zeros(5)
        for lo, hi in pairwise(qs):
            mid = np.sqrt(max(lo, 1e-12) * max(hi, 1e-12))
            out.append(
                (
                    f"{lo:.3g}–{hi:.3g} units",
                    0.25 * len(finite) / n,
                    tuple(colormap(normalised(measure, np.array([mid]), scale))[0]),
                )
            )
    missing = float((~np.isfinite(v)).sum()) / n
    if missing >= 0.0005:
        out.append(("unknown (under 2 photos)", missing, UNSEEN_COLOR))
    return out


def _mm(value: float) -> str:
    return f"{value / 10:g} cm" if value >= 10 else f"{value:g} mm"


def vertex_values(
    map_: PrecisionMap, xyz: np.ndarray, vertices: np.ndarray, measure: str
) -> np.ndarray:
    """A measure on mesh vertices: median of the nearest cloud points, or
    for "model_distance" the distance to the nearest point."""
    from scipy.spatial import cKDTree

    xyz = np.asarray(xyz, dtype=np.float64)
    vertices = np.asarray(vertices, dtype=np.float64)
    tree = cKDTree(xyz)
    if measure == "model_distance":
        # Distance to the cloud's local surface (the plane of the nearest
        # points), not to the nearest point, which would just measure the
        # point spacing; where no point is near, the gap itself.
        from hylomorph.reconstruction.cleaning import median_spacing

        spacing = median_spacing(xyz)
        distance, idx = tree.query(vertices, k=8, workers=-1)
        pts = xyz[idx]
        centre = pts.mean(axis=1)
        d = pts - centre[:, None]
        _, vectors = np.linalg.eigh(np.einsum("nki,nkj->nij", d, d))
        normal = vectors[:, :, 0]
        to_plane = np.abs(np.einsum("ni,ni->n", vertices - centre, normal))
        far = distance[:, 0] > 3.0 * spacing
        return np.where(far, distance[:, 0], to_plane)
    _, idx = tree.query(vertices, k=6, workers=-1)
    values = map_.values(measure)[idx]
    with np.errstate(invalid="ignore"):
        return np.nanmedian(np.where(np.isfinite(values), values, np.nan), axis=1)
