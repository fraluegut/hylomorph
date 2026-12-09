"""Real-world scale (and orientation) from the photos' GPS.

A reconstruction from photos alone has no size: one unit could be a
metre or a kilometre. Drones (and phones) store a GPS position in each
photo, and the alignment gives each camera's position, so fitting one
similarity — scale, rotation, translation — between the two gives the
metres per unit and also which way is up and north.

GPS is noisy (a few metres sideways, more in height), so the fit is
robust: cameras whose GPS disagrees with the rest are dropped and the
fit repeated. Its accuracy is reported as the remaining RMS error and as
the share of the flight's size that error represents.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

WGS84_A = 6378137.0
WGS84_E2 = 6.69437999014e-3
MIN_CAMERAS = 3


@dataclass
class GeoFit:
    scale: float  # metres per model unit
    rotation: np.ndarray  # (3, 3): model -> local east/north/up axes
    translation: np.ndarray  # (3,) metres
    rms: float  # metres, over the cameras kept
    used: int
    total: int
    extent: float  # metres, size of the camera layout

    @property
    def relative_error(self) -> float:
        """Rough scale uncertainty: GPS error over the flight's size."""
        return self.rms / max(self.extent, 1e-9) / np.sqrt(max(self.used, 1))


def to_enu(lat_deg: np.ndarray, lon_deg: np.ndarray, alt: np.ndarray) -> np.ndarray:
    """GPS (degrees, metres) -> metres east/north/up around their mean."""
    lat, lon = np.radians(lat_deg), np.radians(lon_deg)
    n = WGS84_A / np.sqrt(1 - WGS84_E2 * np.sin(lat) ** 2)
    ecef = np.c_[
        (n + alt) * np.cos(lat) * np.cos(lon),
        (n + alt) * np.cos(lat) * np.sin(lon),
        (n * (1 - WGS84_E2) + alt) * np.sin(lat),
    ]
    lat0, lon0 = lat.mean(), lon.mean()
    origin = ecef.mean(axis=0)
    east = np.array([-np.sin(lon0), np.cos(lon0), 0.0])
    north = np.array([-np.sin(lat0) * np.cos(lon0), -np.sin(lat0) * np.sin(lon0), np.cos(lat0)])
    up = np.array([np.cos(lat0) * np.cos(lon0), np.cos(lat0) * np.sin(lon0), np.sin(lat0)])
    return (ecef - origin) @ np.vstack([east, north, up]).T


def umeyama(source: np.ndarray, target: np.ndarray) -> tuple[float, np.ndarray, np.ndarray]:
    """Similarity (s, R, t) minimising |s R source + t - target|^2."""
    mu_s, mu_t = source.mean(axis=0), target.mean(axis=0)
    xs, xt = source - mu_s, target - mu_t
    cov = xt.T @ xs / len(source)
    u, d, vt = np.linalg.svd(cov)
    sign = np.eye(3)
    if np.linalg.det(u) * np.linalg.det(vt) < 0:
        sign[2, 2] = -1
    rotation = u @ sign @ vt
    var_s = (xs**2).sum() / len(source)
    scale = float(np.trace(np.diag(d) @ sign) / max(var_s, 1e-18))
    translation = mu_t - scale * rotation @ mu_s
    return scale, rotation, translation


def fit_gps(centres: np.ndarray, enu: np.ndarray) -> GeoFit | None:
    """Robust similarity from camera centres (model units) to GPS (ENU m)."""
    total = len(centres)
    if total < MIN_CAMERAS:
        return None
    keep = np.ones(total, dtype=bool)
    for _ in range(5):
        if keep.sum() < MIN_CAMERAS:
            return None
        s, r, t = umeyama(centres[keep], enu[keep])
        residual = np.linalg.norm(s * centres @ r.T + t - enu, axis=1)
        median = np.median(residual[keep])
        mad = np.median(np.abs(residual[keep] - median)) * 1.4826
        new_keep = residual <= max(median + 3 * mad, 0.5)
        if (new_keep == keep).all():
            break
        keep = new_keep
    s, r, t = umeyama(centres[keep], enu[keep])
    residual = np.linalg.norm(s * centres[keep] @ r.T + t - enu[keep], axis=1)
    extent = float(np.linalg.norm(enu[keep].max(axis=0) - enu[keep].min(axis=0)))
    if extent < 1.0 or s <= 0:
        return None  # all photos from (nearly) one spot: no scale
    return GeoFit(s, r, t, float(np.sqrt((residual**2).mean())), int(keep.sum()), total, extent)


def gps_fit_for_chunk(chunk, poses) -> GeoFit | None:
    """Match aligned camera poses (by staged image name) to the photos'
    GPS and fit. None if fewer than three aligned photos have GPS."""
    from hylomorph.core.chunk import staged_names

    photo_set = chunk.photo_sets.get(chunk.alignment_photo_set)
    names = dict(photo_set.files) if photo_set is not None else staged_names(chunk)
    by_name = {
        name: chunk.images[image_id] for image_id, name in names.items() if image_id in chunk.images
    }
    centres, gps = [], []
    for pose in poses:
        image = by_name.get(pose.image_name)
        exif = image.exif if image is not None else None
        if exif is None or exif.gps_latitude is None or exif.gps_longitude is None:
            continue
        centres.append(pose.center)
        gps.append((exif.gps_latitude, exif.gps_longitude, exif.gps_altitude or 0.0))
    if len(centres) < MIN_CAMERAS:
        return None
    gps_arr = np.asarray(gps, dtype=np.float64)
    # The frame of all the photos' GPS, so maps made later (DEM,
    # orthomosaic) can turn fitted ENU back into latitude/longitude.
    frame = gps_frame_for_chunk(chunk)
    enu = (
        frame.to_enu(gps_arr[:, 0], gps_arr[:, 1], gps_arr[:, 2])
        if frame is not None
        else to_enu(gps_arr[:, 0], gps_arr[:, 1], gps_arr[:, 2])
    )
    return fit_gps(np.asarray(centres, dtype=np.float64), enu)


# ------------------------------------------------------- map projections


@dataclass
class GeoFrame:
    """The local east/north/up frame the GPS fit works in: ECEF origin
    and axes (rows: east, north, up), plus the mean GPS altitude."""

    origin: np.ndarray  # ECEF metres
    axes: np.ndarray  # (3, 3)
    altitude: float  # mean GPS altitude of the photos, metres

    @classmethod
    def from_gps(cls, lat_deg: np.ndarray, lon_deg: np.ndarray, alt: np.ndarray) -> GeoFrame:
        lat, lon = np.radians(lat_deg), np.radians(lon_deg)
        n = WGS84_A / np.sqrt(1 - WGS84_E2 * np.sin(lat) ** 2)
        ecef = np.c_[
            (n + alt) * np.cos(lat) * np.cos(lon),
            (n + alt) * np.cos(lat) * np.sin(lon),
            (n * (1 - WGS84_E2) + alt) * np.sin(lat),
        ]
        lat0, lon0 = lat.mean(), lon.mean()
        east = np.array([-np.sin(lon0), np.cos(lon0), 0.0])
        north = np.array([-np.sin(lat0) * np.cos(lon0), -np.sin(lat0) * np.sin(lon0), np.cos(lat0)])
        up = np.array([np.cos(lat0) * np.cos(lon0), np.cos(lat0) * np.sin(lon0), np.sin(lat0)])
        return cls(ecef.mean(axis=0), np.vstack([east, north, up]), float(np.mean(alt)))

    def to_enu(self, lat_deg: np.ndarray, lon_deg: np.ndarray, alt: np.ndarray) -> np.ndarray:
        lat, lon = np.radians(lat_deg), np.radians(lon_deg)
        n = WGS84_A / np.sqrt(1 - WGS84_E2 * np.sin(lat) ** 2)
        ecef = np.c_[
            (n + alt) * np.cos(lat) * np.cos(lon),
            (n + alt) * np.cos(lat) * np.sin(lon),
            (n * (1 - WGS84_E2) + alt) * np.sin(lat),
        ]
        return (ecef - self.origin) @ self.axes.T

    def to_geodetic(self, enu: np.ndarray) -> np.ndarray:
        """ENU metres -> (lat°, lon°, ellipsoidal height m)."""
        return ecef_to_geodetic(self.origin + np.asarray(enu, dtype=np.float64) @ self.axes)


def ecef_to_geodetic(ecef: np.ndarray) -> np.ndarray:
    """Bowring's method (sub-millimetre for terrestrial heights)."""
    x, y, z = ecef[:, 0], ecef[:, 1], ecef[:, 2]
    b = WGS84_A * np.sqrt(1 - WGS84_E2)
    ep2 = (WGS84_A**2 - b**2) / b**2
    p = np.hypot(x, y)
    theta = np.arctan2(z * WGS84_A, p * b)
    lat = np.arctan2(z + ep2 * b * np.sin(theta) ** 3, p - WGS84_E2 * WGS84_A * np.cos(theta) ** 3)
    lon = np.arctan2(y, x)
    n = WGS84_A / np.sqrt(1 - WGS84_E2 * np.sin(lat) ** 2)
    h = p / np.cos(lat) - n
    return np.c_[np.degrees(lat), np.degrees(lon), h]


def utm_zone(lat_deg: float, lon_deg: float) -> tuple[int, bool]:
    """(zone number, northern hemisphere)."""
    return int((lon_deg + 180) // 6) % 60 + 1, lat_deg >= 0


def utm_epsg(zone: int, north: bool) -> int:
    return (32600 if north else 32700) + zone


def geodetic_to_utm(lat_deg: np.ndarray, lon_deg: np.ndarray, zone: int, north: bool) -> np.ndarray:
    """WGS84 -> UTM easting/northing (Krüger series, mm-accurate in the zone)."""
    a, f = WGS84_A, 1 / 298.257223563
    k0 = 0.9996
    n = f / (2 - f)
    big_a = a / (1 + n) * (1 + n**2 / 4 + n**4 / 64)
    alpha = (n / 2 - 2 * n**2 / 3 + 5 * n**3 / 16, 13 * n**2 / 48 - 3 * n**3 / 5, 61 * n**3 / 240)
    lat = np.radians(np.asarray(lat_deg, dtype=np.float64))
    lon = np.radians(np.asarray(lon_deg, dtype=np.float64))
    lon0 = np.radians((zone - 1) * 6 - 180 + 3)
    t = np.sinh(
        np.arctanh(np.sin(lat))
        - 2 * np.sqrt(n) / (1 + n) * np.arctanh(2 * np.sqrt(n) / (1 + n) * np.sin(lat))
    )
    xi = np.arctan2(t, np.cos(lon - lon0))
    eta = np.arctanh(np.sin(lon - lon0) / np.sqrt(1 + t**2))
    e = eta + sum(
        alpha[j] * np.cos(2 * (j + 1) * xi) * np.sinh(2 * (j + 1) * eta) for j in range(3)
    )
    nn = xi + sum(
        alpha[j] * np.sin(2 * (j + 1) * xi) * np.cosh(2 * (j + 1) * eta) for j in range(3)
    )
    easting = 500000.0 + k0 * big_a * e
    northing = k0 * big_a * nn + (0.0 if north else 10000000.0)
    return np.c_[easting, northing]


def utm_to_geodetic(
    easting: np.ndarray, northing: np.ndarray, zone: int, north: bool
) -> np.ndarray:
    """UTM -> WGS84 (lat°, lon°): the inverse Krüger series."""
    a, f = WGS84_A, 1 / 298.257223563
    k0 = 0.9996
    n = f / (2 - f)
    big_a = a / (1 + n) * (1 + n**2 / 4 + n**4 / 64)
    beta = (n / 2 - 2 * n**2 / 3 + 37 * n**3 / 96, n**2 / 48 + n**3 / 15, 17 * n**3 / 480)
    delta = (2 * n - 2 * n**2 / 3 - 2 * n**3, 7 * n**2 / 3 - 8 * n**3 / 5, 56 * n**3 / 15)
    xi = (np.asarray(northing, dtype=np.float64) - (0.0 if north else 10000000.0)) / (k0 * big_a)
    eta = (np.asarray(easting, dtype=np.float64) - 500000.0) / (k0 * big_a)
    xi_p = xi - sum(
        beta[j] * np.sin(2 * (j + 1) * xi) * np.cosh(2 * (j + 1) * eta) for j in range(3)
    )
    eta_p = eta - sum(
        beta[j] * np.cos(2 * (j + 1) * xi) * np.sinh(2 * (j + 1) * eta) for j in range(3)
    )
    chi = np.arcsin(np.sin(xi_p) / np.cosh(eta_p))
    lat = chi + sum(delta[j] * np.sin(2 * (j + 1) * chi) for j in range(3))
    lon0 = np.radians((zone - 1) * 6 - 180 + 3)
    lon = lon0 + np.arctan2(np.sinh(eta_p), np.cos(xi_p))
    return np.c_[np.degrees(lat), np.degrees(lon)]


def geodetic_to_ecef(lat_deg: np.ndarray, lon_deg: np.ndarray, h: np.ndarray) -> np.ndarray:
    lat, lon = np.radians(lat_deg), np.radians(lon_deg)
    n = WGS84_A / np.sqrt(1 - WGS84_E2 * np.sin(lat) ** 2)
    return np.c_[
        (n + h) * np.cos(lat) * np.cos(lon),
        (n + h) * np.cos(lat) * np.sin(lon),
        (n * (1 - WGS84_E2) + h) * np.sin(lat),
    ]


def enu_axes(lat_deg: float, lon_deg: float) -> np.ndarray:
    """Rows east, north, up (ECEF directions) at a place."""
    lat, lon = np.radians(lat_deg), np.radians(lon_deg)
    return np.array(
        [
            [-np.sin(lon), np.cos(lon), 0.0],
            [-np.sin(lat) * np.cos(lon), -np.sin(lat) * np.sin(lon), np.cos(lat)],
            [np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)],
        ]
    )


def gps_frame_for_chunk(chunk) -> GeoFrame | None:
    """The ENU frame of the chunk's photo GPS (the one `gps_fit_for_chunk`
    fits into), or None without enough GPS."""
    lat, lon, alt = [], [], []
    for image in chunk.images.values():
        exif = image.exif
        if exif.gps_latitude is None or exif.gps_longitude is None:
            continue
        lat.append(exif.gps_latitude)
        lon.append(exif.gps_longitude)
        alt.append(exif.gps_altitude or 0.0)
    if len(lat) < MIN_CAMERAS:
        return None
    return GeoFrame.from_gps(np.array(lat), np.array(lon), np.array(alt))
