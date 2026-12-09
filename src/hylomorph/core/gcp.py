"""Ground control points (GCPs) and checkpoints.

A *marker* is a point on the ground with known coordinates (surveyed with
GNSS RTK or a total station): a target, a manhole corner. It is placed by
hand on the photos where it shows. From two or more placements it is
**triangulated** in the reconstruction (least-squares intersection of the
photo rays).

- *Control* markers (at least three, well spread) fix the reconstruction
  to the coordinate system: a 7-parameter similarity (scale, rotation,
  translation), least squares on them. This replaces the photos' GPS
  (metres off) with the survey (centimetres).
- *Check* markers are left out of the fit and only measured: their error
  is the honest accuracy of the result (what a client asks for).

Errors are reported per marker (X, Y, Z, total, and in photo pixels: the
triangulated point reprojected onto its placements) and as RMSE for
control and check markers separately.

Coordinates: a projected system in metres (UTM, EPSG 326xx / 327xx; or a
local one with none), X = easting, Y = northing, Z = height as surveyed.
Geographic WGS 84 (latitude, longitude, height) is converted to the UTM
zone of the site on import.
"""

from __future__ import annotations

import csv
import io
import math
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

CONTROL = "control"
CHECK = "check"
MIN_CONTROL = 3
#: Defaults of Metashape's reference settings: marker placement and tie
#: point accuracy in pixels.
MARKER_ACCURACY_PX = 0.5
TIE_ACCURACY_PX = 1.0


@dataclass
class Marker:
    id: str
    label: str
    kind: str = CONTROL  # control | check
    position: list[float] | None = None  # X, Y, Z in the markers' coordinate system
    accuracy: float = 0.02  # metres, as surveyed
    enabled: bool = True
    #: image id -> [x, y] in original photo pixels
    projections: dict[str, list[float]] = field(default_factory=dict)

    def to_json(self) -> dict:
        return asdict(self)

    @classmethod
    def from_json(cls, d: dict) -> Marker:
        known = set(cls.__dataclass_fields__)
        return cls(**{k: v for k, v in d.items() if k in known})


@dataclass
class MarkerResult:
    id: str
    label: str
    kind: str
    triangulated: list[float] | None  # cloud coordinates
    estimated: list[float] | None  # in the markers' system, through the fit
    error: list[float] | None  # estimated - surveyed: X, Y, Z
    error_px: float | None  # mean reprojection error of the placements
    projections: int

    @property
    def total(self) -> float | None:
        return float(np.linalg.norm(self.error)) if self.error is not None else None


@dataclass
class GcpFit:
    """cloud -> markers' system: X = s R x + t."""

    scale: float
    rotation: list[list[float]]
    translation: list[float]
    epsg: int | None
    crs_name: str
    model_dir: str  # the alignment it was fitted on
    control_rmse: list[float]  # X, Y, Z, total (m)
    check_rmse: list[float] | None
    control_count: int
    check_count: int
    results: list[dict] = field(default_factory=list)

    def apply(self, xyz: np.ndarray) -> np.ndarray:
        return self.scale * np.asarray(xyz, dtype=np.float64) @ np.asarray(
            self.rotation
        ).T + np.asarray(self.translation)

    def to_json(self) -> dict:
        return asdict(self)

    @classmethod
    def from_json(cls, d: dict) -> GcpFit:
        known = set(cls.__dataclass_fields__)
        return cls(**{k: v for k, v in d.items() if k in known})


# ----------------------------------------------------------- triangulation


def triangulate(centres: np.ndarray, directions: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Least-squares intersection of rays: the point nearest all of them,
    and each ray's distance from it."""
    c = np.asarray(centres, dtype=np.float64)
    d = np.asarray(directions, dtype=np.float64)
    d = d / np.linalg.norm(d, axis=1, keepdims=True)
    a = np.zeros((3, 3))
    b = np.zeros(3)
    for ci, di in zip(c, d, strict=True):
        p = np.eye(3) - np.outer(di, di)
        a += p
        b += p @ ci
    point = np.linalg.solve(a, b)
    off = (point - c) - ((point - c) * d).sum(axis=1, keepdims=True) * d
    return point, np.linalg.norm(off, axis=1)


class Cameras:
    """The alignment's cameras by image id, to turn placements into rays
    and points back into placements (original photo pixels)."""

    def __init__(self, chunk, model_dir: str | Path) -> None:
        import pycolmap

        from hylomorph.reconstruction.masks import alignment_names, photo_size

        self.rec = pycolmap.Reconstruction(str(model_dir))
        names = alignment_names(chunk)
        self.images = {}
        for image in self.rec.images.values():
            image_id = names.get(image.name)
            if image_id is None or not image.has_pose or image_id not in chunk.images:
                continue
            try:
                width, height = photo_size(chunk, image_id)
            except OSError:
                continue
            self.images[image_id] = (image, width / image.camera.width, width, height)

    def ray(self, image_id: str, xy: list[float]) -> tuple[np.ndarray, np.ndarray] | None:
        entry = self.images.get(image_id)
        if entry is None:
            return None
        image, scale, _w, _h = entry
        cam_xy = np.asarray(
            image.camera.cam_from_img(np.array([[xy[0] / scale, xy[1] / scale]]))
        ).reshape(-1)[:2]
        direction_cam = np.array([cam_xy[0], cam_xy[1], 1.0])
        pose = image.cam_from_world().matrix()
        rotation = pose[:, :3]
        centre = np.asarray(image.projection_center())
        return centre, rotation.T @ direction_cam

    def project(self, image_id: str, xyz: np.ndarray) -> tuple[float, float] | None:
        """Where a cloud point shows in a photo (original pixels), or None
        when behind it or outside."""
        entry = self.images.get(image_id)
        if entry is None:
            return None
        image, scale, width, height = entry
        pose = image.cam_from_world().matrix()
        cam = pose[:, :3] @ np.asarray(xyz, dtype=np.float64) + pose[:, 3]
        if cam[2] <= 1e-9:
            return None
        px = np.asarray(image.camera.img_from_cam(cam[None])).reshape(-1)[:2] * scale
        if not (0 <= px[0] < width and 0 <= px[1] < height):
            return None
        return float(px[0]), float(px[1])

    def locate(self, marker: Marker) -> tuple[np.ndarray | None, float | None]:
        """Triangulated cloud point of a marker and its mean reprojection
        error in photo pixels (None with fewer than two placements)."""
        rays = [
            r for r in (self.ray(i, xy) for i, xy in marker.projections.items()) if r is not None
        ]
        if len(rays) < 2:
            return None, None
        point, _dist = triangulate(np.array([r[0] for r in rays]), np.array([r[1] for r in rays]))
        errors = []
        for image_id, xy in marker.projections.items():
            px = self.project(image_id, point)
            if px is not None:
                errors.append(math.dist(px, xy))
        return point, (float(np.mean(errors)) if errors else None)

    def suggest(self, xyz: np.ndarray) -> dict[str, tuple[float, float]]:
        """Photos where a cloud point should show, and where: guided placement."""
        out = {}
        for image_id in self.images:
            px = self.project(image_id, xyz)
            if px is not None:
                out[image_id] = px
        return out


# --------------------------------------------------------------------- fit


def _rmse(errors: list[np.ndarray]) -> list[float] | None:
    if not errors:
        return None
    e = np.asarray(errors)
    per_axis = np.sqrt((e**2).mean(axis=0))
    return [
        float(per_axis[0]),
        float(per_axis[1]),
        float(per_axis[2]),
        float(np.sqrt((e**2).sum(axis=1).mean())),
    ]


def fit(
    markers: list[Marker],
    located: dict[str, tuple[np.ndarray | None, float | None]],
    epsg: int | None,
    crs_name: str,
    model_dir: str,
) -> tuple[GcpFit | None, list[MarkerResult]]:
    """Similarity from the control markers; errors of every marker."""
    from hylomorph.core.georef import umeyama

    control = [
        m
        for m in markers
        if m.enabled
        and m.kind == CONTROL
        and m.position is not None
        and located.get(m.id, (None,))[0] is not None
    ]
    gcp_fit = None
    if len(control) >= MIN_CONTROL:
        src = np.array([located[m.id][0] for m in control])
        dst = np.array([m.position for m in control], dtype=np.float64)
        origin = dst.mean(axis=0)  # numerically kinder with UTM's big numbers
        s, r, t = umeyama(src, dst - origin)
        t = t + origin
        if s > 0 and np.isfinite(s):
            gcp_fit = GcpFit(
                float(s), r.tolist(), t.tolist(), epsg, crs_name, str(model_dir), [], None, 0, 0
            )
    results: list[MarkerResult] = []
    control_err, check_err = [], []
    for m in markers:
        point, err_px = located.get(m.id, (None, None))
        estimated = error = None
        if point is not None and gcp_fit is not None:
            estimated = gcp_fit.apply(point[None])[0]
            if m.position is not None:
                error = estimated - np.asarray(m.position, dtype=np.float64)
                if m.enabled:
                    (control_err if m.kind == CONTROL else check_err).append(error)
        results.append(
            MarkerResult(
                m.id,
                m.label,
                m.kind,
                point.tolist() if point is not None else None,
                estimated.tolist() if estimated is not None else None,
                error.tolist() if error is not None else None,
                err_px,
                len(m.projections),
            )
        )
    if gcp_fit is not None:
        gcp_fit.control_rmse = _rmse(control_err) or [0.0, 0.0, 0.0, 0.0]
        gcp_fit.check_rmse = _rmse(check_err)
        gcp_fit.control_count = len(control_err)
        gcp_fit.check_count = len(check_err)
        gcp_fit.results = [asdict(r) for r in results]
    return gcp_fit, results


def solve(chunk, model_dir: str | Path) -> tuple[GcpFit | None, list[MarkerResult]]:
    """Triangulate the chunk's markers on its alignment and fit."""
    markers = [Marker.from_json(m) for m in chunk.markers]
    cams = Cameras(chunk, model_dir)
    located = {m.id: cams.locate(m) for m in markers}
    crs = chunk.marker_crs or {}
    return fit(
        markers, located, crs.get("epsg"), crs.get("name", "Local coordinates (m)"), str(model_dir)
    )


# ------------------------------------------------------------------ import


def parse_csv(
    text: str, geographic: bool = False
) -> list[tuple[str, float, float, float, float | None]]:
    """Rows of label, X, Y, Z[, accuracy] (or label, lat, lon, h[, acc]):
    comma, semicolon, tab or space separated; header lines and comments
    (#) skipped; decimal commas accepted with ; or tab separators."""
    rows = []
    sample = text[:2000]
    delimiter = ";" if sample.count(";") > sample.count(",") else ("\t" if "\t" in sample else ",")
    if delimiter == "," and sample.count(",") == 0:
        delimiter = " "
    for raw in csv.reader(io.StringIO(text), delimiter=delimiter, skipinitialspace=True):
        cells = [c.strip() for c in raw if c.strip()]
        if not cells or cells[0].startswith("#"):
            continue
        try:
            values = [
                float(c.replace(",", ".")) if delimiter != "," else float(c) for c in cells[1:5]
            ]
        except ValueError:
            continue  # a header
        if len(values) < 3:
            continue
        rows.append(
            (cells[0], values[0], values[1], values[2], values[3] if len(values) > 3 else None)
        )
    return rows


def geographic_to_utm(lat: float, lon: float, h: float) -> tuple[float, float, float, int]:
    from hylomorph.core import georef

    zone, north = georef.utm_zone(lat, lon)
    en = georef.geodetic_to_utm(np.array([lat]), np.array([lon]), zone, north)[0]
    return float(en[0]), float(en[1]), float(h), georef.utm_epsg(zone, north)


def crs_label(epsg: int | None) -> str:
    if epsg and (32601 <= epsg <= 32660 or 32701 <= epsg <= 32760):
        return f"WGS 84 / UTM zone {epsg % 100}{'N' if epsg < 32700 else 'S'} (EPSG:{epsg})"
    if epsg:
        return f"EPSG:{epsg}"
    return "Local coordinates (m)"


def export_errors_csv(results: list[MarkerResult], path: Path) -> Path:
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "label",
                "type",
                "projections",
                "X_error_m",
                "Y_error_m",
                "Z_error_m",
                "total_m",
                "error_px",
                "X_est",
                "Y_est",
                "Z_est",
            ]
        )
        for r in results:
            e = r.error or [None, None, None]
            est = r.estimated or [None, None, None]
            w.writerow([r.label, r.kind, r.projections, *e, r.total, r.error_px, *est])
    return path


# ---------------------------------------------------------- optimization


def optimize_cameras(
    chunk,
    model_dir: str | Path,
    out_dir: Path,
    gcp_fit: GcpFit,
    progress=None,
    marker_accuracy_px: float = MARKER_ACCURACY_PX,
    tie_accuracy_px: float = TIE_ACCURACY_PX,
) -> tuple[Path, dict]:
    """Bundle adjustment with the control markers held at their surveyed
    positions: camera poses and calibration (focal length, principal
    point, distortion) move so the photos agree with the survey, which
    removes the bending ("doming") and scale drift a GPS-only alignment
    keeps. The result is written back in the original reconstruction
    frame (so the dense cloud and model still sit where they were, up to
    the correction) as a new model folder.

    The accuracies weigh a marker placement against a tie point, as in
    Metashape: a placement counts (tie / marker)² times; COLMAP's adjuster
    has no weights, so it is repeated that many times."""
    import pycolmap

    say = progress or (lambda _m: None)
    markers = [Marker.from_json(m) for m in chunk.markers]
    control = [
        m
        for m in markers
        if m.enabled and m.kind == CONTROL and m.position is not None and len(m.projections) >= 2
    ]
    if len(control) < MIN_CONTROL:
        raise ValueError(f"Place at least {MIN_CONTROL} control markers on two photos or more each")
    from hylomorph.reconstruction.masks import alignment_names, photo_size

    rec = pycolmap.Reconstruction(str(model_dir))
    origin = np.mean([m.position for m in control], axis=0)
    rotation = np.asarray(gcp_fit.rotation)
    forward = pycolmap.Sim3d(
        gcp_fit.scale, pycolmap.Rotation3d(rotation), np.asarray(gcp_fit.translation) - origin
    )
    rec.transform(forward)
    by_name = {image.name: image_id for image_id, image in rec.images.items()}
    colmap_names = {image_id: name for name, image_id in alignment_names(chunk).items()}
    marker_points = []
    observations = 0
    weight = max(1, round((tie_accuracy_px / max(marker_accuracy_px, 1e-3)) ** 2))
    for m in control:
        track = pycolmap.Track()
        for image_id, xy in m.projections.items():
            iid = by_name.get(colmap_names.get(image_id))
            if iid is None or not rec.images[iid].has_pose:
                continue
            image = rec.images[iid]
            width = photo_size(chunk, image_id)[0]
            scale = width / image.camera.width
            for _ in range(weight):
                image.points2D.append(pycolmap.Point2D(np.array([xy[0] / scale, xy[1] / scale])))
                track.add_element(iid, image.num_points2D() - 1)
            observations += 1
        if track.length() >= 2 * weight:
            pid = rec.add_point3D(np.asarray(m.position, dtype=np.float64) - origin, track)
            marker_points.append(pid)
    say(
        f"Adjusting {rec.num_reg_images()} cameras with {len(marker_points)} control markers "
        f"({observations} placements)…"
    )
    config = pycolmap.BundleAdjustmentConfig()
    for image_id, image in rec.images.items():
        if image.has_pose:
            config.add_image(image_id)
    for pid in marker_points:
        config.add_constant_point(pid)
    options = pycolmap.BundleAdjustmentOptions()

    def errors() -> tuple[float, float]:
        rec.update_point_3d_errors()
        on_markers = [rec.points3D[pid].error for pid in marker_points]
        return rec.compute_mean_reprojection_error(), float(
            np.mean(on_markers)
        ) if on_markers else 0.0

    before, markers_before = errors()
    adjuster = pycolmap.create_default_bundle_adjuster(options, config, rec)
    summary = adjuster.solve()
    after, markers_after = errors()
    for pid in marker_points:
        rec.delete_point3D(pid)
    rec.transform(forward.inverse())
    out_dir.mkdir(parents=True, exist_ok=True)
    rec.write(str(out_dir))
    info = {
        "markers": len(marker_points),
        "placements": observations,
        "error_before_px": float(before),
        "error_after_px": float(after),
        "marker_error_before_px": markers_before,
        "marker_error_after_px": markers_after,
        "summary": str(getattr(summary, "termination_type", "")),
    }
    say(f"Cameras optimized: reprojection error {before:.3f} → {after:.3f} px")
    return out_dir, info
