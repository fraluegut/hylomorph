"""Build Panorama: photos taken turning on the spot stitched into one
image (OpenCV's stitching pipeline: features, rotation-only camera
model with bundle adjustment, spherical projection, seams and
multi-band blending).

Photos for a panorama are taken from one point: with no baseline there
is no depth, so Structure-from-Motion cannot align them — this works on
the photos directly and does not need Align Photos.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

PROJECTIONS = ("Spherical", "Cylindrical", "Plane")
_STATUS = {
    1: "not enough overlap between the photos (or too few features)",
    2: "the camera rotations could not be estimated (homographies failed)",
    3: "the camera parameters could not be adjusted",
}


@dataclass
class PanoramaSettings:
    projection: str = "Spherical"
    #: Photos are scaled to this longest side before stitching.
    work_size: int = 2000
    jpeg_quality: int = 95


def build_panorama(
    photos: list[Path],
    output_path: Path,
    settings: PanoramaSettings | None = None,
    progress: Callable[[str], None] | None = None,
    cancel_token=None,
) -> Path:
    import cv2

    say = progress or (lambda _m: None)
    s = settings or PanoramaSettings()
    cv2.ocl.setUseOpenCL(False)  # OpenCL probing prints driver noise and gains nothing here
    if len(photos) < 2:
        raise ValueError("A panorama needs at least two photos")
    images = []
    for k, path in enumerate(photos, start=1):
        img = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if img is None:
            raise ValueError(f"Could not read {path.name}")
        scale = min(1.0, s.work_size / max(img.shape[:2]))
        if scale < 1.0:
            img = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        images.append(img)
        if k % 10 == 0:
            say(f"Reading photos: {k}/{len(photos)}…")
    say(f"Stitching {len(images)} photos ({s.projection.lower()} projection)…")
    stitcher = cv2.Stitcher_create(cv2.Stitcher_PANORAMA)
    warper = {"Spherical": "spherical", "Cylindrical": "cylindrical", "Plane": "plane"}[
        s.projection
    ]
    if hasattr(stitcher, "setWarper"):
        try:
            stitcher.setWarper(cv2.PyRotationWarper(warper, 1.0))
        except (AttributeError, cv2.error):
            pass
    status, pano = stitcher.stitch(images)
    if status != 0 or pano is None:
        raise ValueError(
            f"The photos could not be stitched: {_STATUS.get(status, f'error {status}')}"
        )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(output_path), pano, [cv2.IMWRITE_JPEG_QUALITY, s.jpeg_quality])
    say(f"Done: {pano.shape[1]}×{pano.shape[0]} panorama, {output_path}.")
    return output_path
