"""What the accuracy report says, gathered from a chunk and its alignment
(no Qt here: ui.accuracy_report draws the figures and writes the PDF).

As Metashape's processing report: survey data (photos, flying altitude,
ground resolution, coverage, tie points, reprojection error), image
overlap, camera calibration, camera location errors against the photos'
GPS, ground control and checkpoint errors, the maps built and the
processing steps.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

#: Overlap grid: cells along the longer side.
OVERLAP_CELLS = 160


@dataclass
class CameraModel:
    model: str
    resolution: tuple[int, int]  # original photo pixels
    photos: int
    focal_px: float  # original pixels
    params: list[tuple[str, float]]  # name, value (original pixels for f/c)
    #: Distortion field for the plot: grid points (x, y, dx, dy), px.
    field: list[tuple[float, float, float, float]] = field(default_factory=list)


@dataclass
class ReportData:
    project: str
    chunk: str
    created: str
    units: str  # "m" or "units"
    crs: str
    photos: int
    aligned: int
    flying_altitude: float | None
    ground_resolution: float | None  # per original pixel
    coverage_area: float | None  # m² or units²
    tie_points: int
    projections: int
    reprojection_error: float  # px (alignment pixels)
    reprojection_rms: float
    mean_track_length: float
    #: Overlap grid (photos seeing each cell) in plane coordinates.
    overlap: np.ndarray | None
    overlap_extent: tuple[float, float, float, float] | None  # x0, y0, x1, y1
    cameras_xy: np.ndarray  # (n, 2) plane positions
    camera_models: list[CameraModel]
    #: Estimated minus GPS, metres (east, north, up), per located camera.
    gps_errors: np.ndarray | None
    gps_names: list[str]
    gps_rmse: list[float] | None  # X, Y, Z, XY, total
    gcp: dict | None  # chunk.gcp_fit when it is for this alignment
    dem: dict | None  # DemInfo as dict + "preview" path
    ortho: dict | None
    dense_points: int | None
    mesh_faces: int | None
    steps: list[dict]


def _rmse(errors: np.ndarray) -> list[float]:
    e = np.asarray(errors, dtype=np.float64)
    axis = np.sqrt((e**2).mean(axis=0))
    return [
        float(axis[0]),
        float(axis[1]),
        float(axis[2]),
        float(np.sqrt((e[:, :2] ** 2).sum(axis=1).mean())),
        float(np.sqrt((e**2).sum(axis=1).mean())),
    ]


def distortion_field(camera, steps: int = 13) -> list[tuple[float, float, float, float]]:
    """Where each grid pixel of an ideal (undistorted) image lands in the
    photo: the lens distortion, in pixels."""
    w, h = camera.width, camera.height
    xs, ys = np.meshgrid(np.linspace(0, w, steps), np.linspace(0, h, round(steps * h / w)))
    pix = np.c_[xs.ravel(), ys.ravel()]
    f = camera.mean_focal_length()
    cx, cy = camera.principal_point_x, camera.principal_point_y
    cam = np.c_[(pix[:, 0] - cx) / f, (pix[:, 1] - cy) / f, np.ones(len(pix))]
    distorted = np.asarray(camera.img_from_cam(cam), dtype=np.float64)[:, :2]
    d = distorted - pix
    return [
        (float(p[0]), float(p[1]), float(v[0]), float(v[1])) for p, v in zip(pix, d, strict=True)
    ]


def gather(project_name: str, chunk, model_dir: str | Path, frame) -> ReportData:
    """Everything the report shows. `frame`: mapping.MapFrame of the chunk
    (GCP, GPS or the view's upright frame)."""
    import pycolmap

    from hylomorph.core import georef
    from hylomorph.reconstruction.masks import alignment_names, photo_size

    rec = pycolmap.Reconstruction(str(model_dir))
    names = alignment_names(chunk)
    linear = np.asarray(frame.linear, dtype=np.float64)
    scale = abs(np.linalg.det(linear)) ** (1 / 3)

    images = [im for im in rec.images.values() if im.has_pose]
    ids = sorted(rec.points3D)
    xyz = np.array([rec.points3D[i].xyz for i in ids]) if ids else np.zeros((0, 3))
    row = {pid: k for k, pid in enumerate(ids)}
    plane = frame.to_plane(xyz) if len(xyz) else xyz
    centres = np.array([im.projection_center() for im in images]) if images else np.zeros((0, 3))
    cam_plane = frame.to_plane(centres) if len(centres) else centres

    # Per photo: points it sees (rows), its original width scale, its height
    # above what it sees, its ground pixel size.
    original_scale = {}
    altitudes, pixels = [], []
    seen_by: list[np.ndarray] = []
    for k, im in enumerate(images):
        image_id = names.get(im.name)
        width = (
            photo_size(chunk, image_id)[0]
            if image_id is not None and image_id in chunk.images
            else im.camera.width
        )
        original_scale[im.camera_id] = width / im.camera.width
        rows = np.array(
            [row[p.point3D_id] for p in im.points2D if p.has_point3D() and p.point3D_id in row],
            dtype=np.int64,
        )
        seen_by.append(rows)
        if len(rows) == 0:
            continue
        altitudes.append(cam_plane[k, 2] - float(np.median(plane[rows, 2])))
        pose = im.cam_from_world().matrix()
        depth = float(np.median((xyz[rows] @ pose[:, :3].T + pose[:, 3])[:, 2]))
        pixels.append(depth * scale / (im.camera.mean_focal_length() * width / im.camera.width))

    # Overlap: photos whose footprint covers each cell; the footprint is
    # the photo's corners cast onto the level of the ground it sees (rays
    # that miss it, towards the horizon, stop at 3x its median distance).
    overlap = extent = None
    coverage = None
    if len(plane):
        from PIL import Image as PILImage
        from PIL import ImageDraw

        footprints = {
            k: _footprint(im, linear, cam_plane[k], plane[rows])
            for k, (im, rows) in enumerate(zip(images, seen_by, strict=True))
            if len(rows) >= 3
        }
        lo = np.percentile(plane[:, :2], 1, axis=0)
        hi = np.percentile(plane[:, :2], 99, axis=0)
        if len(cam_plane):
            lo = np.minimum(lo, cam_plane[:, :2].min(axis=0))
            hi = np.maximum(hi, cam_plane[:, :2].max(axis=0))
        cell = max(float((hi - lo).max()) / OVERLAP_CELLS, 1e-9)
        nx, ny = int((hi[0] - lo[0]) / cell) + 1, int((hi[1] - lo[1]) / cell) + 1
        overlap = np.zeros((ny, nx), dtype=np.int32)
        for footprint in footprints.values():
            pts = [(float(x), float(y)) for x, y in (footprint - lo) / cell]
            mask = PILImage.new("L", (nx, ny), 0)
            ImageDraw.Draw(mask).polygon(pts, fill=1)
            overlap += np.asarray(mask, dtype=np.int32)
        extent = (float(lo[0]), float(lo[1]), float(lo[0] + nx * cell), float(lo[1] + ny * cell))
        coverage = float((overlap >= 2).sum()) * cell * cell

    errors = [p.error for p in rec.points3D.values()]
    track = [p.track.length() for p in rec.points3D.values()]

    models = []
    for camera_id, camera in rec.cameras.items():
        used = sum(1 for im in images if im.camera_id == camera_id)
        if used == 0:
            continue
        k = original_scale.get(camera_id, 1.0)
        params = []
        for name, value in zip(camera.params_info.split(", "), camera.params, strict=False):
            params.append(
                (name, float(value) * (k if name in ("f", "fx", "fy", "cx", "cy") else 1.0))
            )
        field_px = [(x * k, y * k, dx * k, dy * k) for x, y, dx, dy in distortion_field(camera)]
        models.append(
            CameraModel(
                camera.model.name,
                (round(camera.width * k), round(camera.height * k)),
                used,
                camera.mean_focal_length() * k,
                params,
                field_px,
            )
        )

    # Camera locations against GPS, in the frame's map system.
    gps_errors, gps_names, gps_rmse = None, [], None
    zone = _utm_zone(frame.epsg)
    if zone is not None:
        by_name = {name: chunk.images[i] for name, i in names.items() if i in chunk.images}
        rows_e = []
        for k, im in enumerate(images):
            exif = by_name[im.name].exif if im.name in by_name else None
            if exif is None or exif.gps_latitude is None or exif.gps_longitude is None:
                continue
            en = georef.geodetic_to_utm(
                np.array([exif.gps_latitude]), np.array([exif.gps_longitude]), *zone
            )[0]
            gps = np.array([en[0], en[1], exif.gps_altitude or 0.0])
            rows_e.append(cam_plane[k] - gps)
            gps_names.append(im.name)
        if rows_e:
            gps_errors = np.asarray(rows_e)
            gps_rmse = _rmse(gps_errors)

    gcp_fit = (
        chunk.gcp_fit
        if chunk.gcp_fit and chunk.gcp_fit.get("model_dir") == str(model_dir)
        else None
    )

    def map_info(path: str | None, json_name: str, preview: str) -> dict | None:
        if not path or not (Path(path) / json_name).is_file():
            return None
        import json

        info = json.loads((Path(path) / json_name).read_text())
        info["preview"] = str(Path(path) / preview) if (Path(path) / preview).is_file() else None
        return info

    return ReportData(
        project=project_name,
        chunk=chunk.name,
        created=time.strftime("%Y-%m-%d %H:%M"),
        units=frame.units,
        crs=frame.crs_name if frame.units == "m" else "Local coordinates (no scale)",
        photos=chunk.photo_count,
        aligned=len(images),
        flying_altitude=float(np.median(altitudes)) if altitudes else None,
        ground_resolution=float(np.median(pixels)) if pixels else None,
        coverage_area=coverage,
        tie_points=len(ids),
        projections=int(sum(track)),
        reprojection_error=float(np.mean(errors)) if errors else 0.0,
        reprojection_rms=float(math.sqrt(np.mean(np.square(errors)))) if errors else 0.0,
        mean_track_length=float(np.mean(track)) if track else 0.0,
        overlap=overlap,
        overlap_extent=extent,
        cameras_xy=cam_plane[:, :2] if len(cam_plane) else np.zeros((0, 2)),
        camera_models=models,
        gps_errors=gps_errors,
        gps_names=gps_names,
        gps_rmse=gps_rmse,
        gcp=gcp_fit,
        dem=map_info(chunk.dem_path, "dem.json", "dem_preview.png"),
        ortho=map_info(chunk.ortho_path, "ortho.json", "ortho_preview.png"),
        dense_points=chunk.dense_point_count or None,
        mesh_faces=chunk.mesh_face_count or None,
        steps=list(chunk.processing_steps),
    )


def _footprint(image, linear: np.ndarray, centre: np.ndarray, seen: np.ndarray) -> np.ndarray:
    """The ground a photo covers, as a polygon in plane XY."""
    camera = image.camera
    corners = np.array(
        [[0, 0], [camera.width, 0], [camera.width, camera.height], [0, camera.height]], float
    )
    ray_cam = np.asarray(camera.cam_from_img(corners), dtype=np.float64)[:, :2]
    ray_cam = np.c_[ray_cam, np.ones(4)]
    rotation = image.cam_from_world().matrix()[:, :3]
    rays = (ray_cam @ rotation) @ linear.T  # world (R^T d), then plane
    rays /= np.linalg.norm(rays, axis=1, keepdims=True)
    ground = float(np.median(seen[:, 2]))
    reach = 3 * float(np.median(np.linalg.norm(seen - centre, axis=1)))
    out = []
    for ray in rays:
        t = (ground - centre[2]) / ray[2] if ray[2] < -1e-9 else np.inf
        out.append((centre + ray * min(t, reach))[:2])
    return np.array(out)


def convex_hull(points: np.ndarray) -> np.ndarray:
    """Convex hull of 2D points, counter-clockwise (monotone chain)."""
    pts = np.unique(np.asarray(points, dtype=np.float64), axis=0)
    if len(pts) < 3:
        return pts
    pts = pts[np.lexsort((pts[:, 1], pts[:, 0]))]

    def half(seq):
        out: list = []
        for p in seq:
            while len(out) >= 2:
                a, b = out[-1] - out[-2], p - out[-2]
                if a[0] * b[1] - a[1] * b[0] > 0:
                    break
                out.pop()
            out.append(p)
        return out

    lower, upper = half(pts), half(pts[::-1])
    return np.array(lower[:-1] + upper[:-1])


def _utm_zone(epsg: int | None) -> tuple[int, bool] | None:
    if epsg and 32601 <= epsg <= 32660:
        return epsg - 32600, True
    if epsg and 32701 <= epsg <= 32760:
        return epsg - 32700, False
    if epsg and 25828 <= epsg <= 25838:  # ETRS89 / UTM: the same grid within centimetres
        return epsg - 25800, True
    return None
