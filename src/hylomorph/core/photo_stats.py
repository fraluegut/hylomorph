"""Per-photo alignment quality, for the Photos panel's detail view.

From the alignment (COLMAP model) of each aligned photo: tie points it
sees, its own mean reprojection error (each observation reprojected
through the photo's camera), the mean track length of its points (in how
many photos they were found: longer = steadier), and the size of one of
its pixels on what it sees (median depth / focal length, in original
photo pixels; in metres when the scale is known).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass
class PhotoStats:
    tie_points: int
    error_px: float
    track_length: float
    pixel_size: float  # model units or metres per original photo pixel
    distance: float  # median distance to its points (same units)


def photo_stats(
    model_dir: str | Path,
    original_widths: dict[str, int] | None = None,
    metres_per_unit: float | None = None,
) -> dict[str, PhotoStats]:
    """Image name (as COLMAP has it) -> PhotoStats. `original_widths`:
    name -> the original photo's width, when the alignment ran on reduced
    copies."""
    import pycolmap

    rec = pycolmap.Reconstruction(str(model_dir))
    xyz = {pid: (np.asarray(p.xyz), p.track.length()) for pid, p in rec.points3D.items()}
    scale = metres_per_unit or 1.0
    out: dict[str, PhotoStats] = {}
    for image in rec.images.values():
        if not image.has_pose:
            continue
        observed = [
            (p.xy, xyz[p.point3D_id])
            for p in image.points2D
            if p.has_point3D() and p.point3D_id in xyz
        ]
        if not observed:
            out[image.name] = PhotoStats(0, 0.0, 0.0, 0.0, 0.0)
            continue
        xy = np.array([o[0] for o in observed], dtype=np.float64)
        world = np.array([o[1][0] for o in observed], dtype=np.float64)
        tracks = np.array([o[1][1] for o in observed], dtype=np.float64)
        pose = image.cam_from_world().matrix()
        cam = world @ pose[:, :3].T + pose[:, 3]
        front = cam[:, 2] > 1e-9
        error = 0.0
        if front.any():
            proj = np.asarray(image.camera.img_from_cam(cam[front]), dtype=np.float64)
            error = float(np.linalg.norm(proj - xy[front], axis=1).mean())
        depth = float(np.median(cam[front, 2])) if front.any() else 0.0
        camera = image.camera
        width = (original_widths or {}).get(image.name) or camera.width
        pixel = depth / (camera.mean_focal_length() * width / camera.width) * scale
        out[image.name] = PhotoStats(
            len(observed), error, float(tracks.mean()), pixel, depth * scale
        )
    return out
