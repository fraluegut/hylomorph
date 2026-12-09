"""Coded targets (AprilTag, ArUco) found in the photos, as Meshroom does
with CCTag markers: each printed tag has an id the photos can read, so
it is placed in every photo without clicking.

Detected tags become markers of the chunk (Tools > Ground Control),
labelled "target <id>": give them surveyed coordinates (CSV import by
label) and they are ground control points like any other. Printed at a
known size, their four corners also give the model's real size: the
corners are triangulated from the alignment, and the mean ratio of the
known edge to the measured edges is the scale (each tag gives four
edges, so a bad one shows in the spread).
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from hylomorph.engines.cancel import CancelToken, check

DICTIONARIES = {
    "AprilTag 36h11": "DICT_APRILTAG_36h11",
    "AprilTag 25h9": "DICT_APRILTAG_25h9",
    "AprilTag 16h5": "DICT_APRILTAG_16h5",
    "ArUco 4x4": "DICT_4X4_1000",
    "ArUco 5x5": "DICT_5X5_1000",
    "ArUco 6x6": "DICT_6X6_1000",
}
#: Photos are searched at most at this size (bigger: scaled, corners scaled back).
MAX_DETECT_SIZE = 4000

#: tag id -> image id -> (4, 2) corners in photo pixels (clockwise from the tag's top left)
Detections = dict[int, dict[str, np.ndarray]]


def _dictionary(name: str):
    import cv2

    return cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, DICTIONARIES[name]))


def detect(
    photos: dict[str, Path],
    dictionary: str = "AprilTag 36h11",
    progress: Callable[[str], None] | None = None,
    cancel_token: CancelToken | None = None,
) -> Detections:
    import cv2

    say = progress or (lambda _m: None)
    params = cv2.aruco.DetectorParameters()
    params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    detector = cv2.aruco.ArucoDetector(_dictionary(dictionary), params)
    found: Detections = {}
    for k, (image_id, path) in enumerate(photos.items(), start=1):
        check(cancel_token)
        grey = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        if grey is None:
            continue
        scale = min(1.0, MAX_DETECT_SIZE / max(grey.shape))
        img = (
            cv2.resize(grey, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
            if scale < 1
            else grey
        )
        corners, ids, _rejected = detector.detectMarkers(img)
        if ids is not None:
            for tag, c in zip(ids.reshape(-1).tolist(), corners, strict=True):
                found.setdefault(int(tag), {})[image_id] = (
                    c.reshape(4, 2).astype(np.float64) / scale
                )
        if k % 10 == 0 or k == len(photos):
            say(
                f"Looking for {dictionary} targets: {k}/{len(photos)} photos, {len(found)} target(s)…"
            )
    return found


def label(tag: int) -> str:
    return f"target {tag}"


def to_markers(detections: Detections, markers: list[dict]) -> tuple[list[dict], int, int]:
    """The chunk's markers with the targets' placements (tag centres)
    added or replaced; surveyed positions are kept. Returns (markers,
    added, updated)."""
    from hylomorph.core.gcp import Marker

    existing = {m["label"]: Marker.from_json(m) for m in markers}
    added = updated = 0
    for tag, per_image in sorted(detections.items()):
        if len(per_image) < 1:
            continue
        name = label(tag)
        marker = existing.get(name)
        if marker is None:
            marker = Marker(id=f"t{tag}", label=name)
            existing[name] = marker
            added += 1
        else:
            updated += 1
        marker.projections = {
            image_id: c.mean(axis=0).tolist() for image_id, c in per_image.items()
        }
    return [m.to_json() for m in existing.values()], added, updated


@dataclass
class TargetScale:
    metres_per_unit: float
    spread: float  # relative standard deviation of the edges' estimates
    edges: int
    targets: int


def scale_from_corners(corners: dict[int, np.ndarray], size_m: float) -> TargetScale:
    """Scale from triangulated tag corners ((4, 3) per tag, model units)."""
    estimates = []
    for c in corners.values():
        if c is None or not np.isfinite(c).all():
            continue
        edges = np.linalg.norm(c - np.roll(c, -1, axis=0), axis=1)
        estimates += [size_m / e for e in edges if e > 0]
    if not estimates:
        raise ValueError("No target was seen in two aligned photos: no scale")
    est = np.array(estimates)
    med = np.median(est)
    good = est[np.abs(est - med) < 0.2 * med]  # an edge off by 20 %: a bad corner
    return TargetScale(
        float(good.mean()),
        float(good.std() / good.mean()) if len(good) > 1 else 0.0,
        len(good),
        len(corners),
    )


def triangulate_corners(chunk, model_dir: Path, detections: Detections) -> dict[int, np.ndarray]:
    """Corners of each target in the alignment's frame."""
    from hylomorph.core.gcp import Cameras, Marker

    cams = Cameras(chunk, model_dir)
    out: dict[int, np.ndarray] = {}
    for tag, per_image in detections.items():
        if len(per_image) < 2:
            continue
        pts = []
        for corner in range(4):
            point, _err = cams.locate(
                Marker(
                    id="c",
                    label="c",
                    projections={i: c[corner].tolist() for i, c in per_image.items()},
                )
            )
            pts.append(point if point is not None else np.full(3, np.nan))
        out[tag] = np.array(pts)
    return out


def render_tag(tag: int, dictionary: str = "AprilTag 36h11", size_px: int = 200) -> np.ndarray:
    """A printable target (white border included)."""
    import cv2

    img = cv2.aruco.generateImageMarker(_dictionary(dictionary), tag, size_px)
    return np.pad(img, size_px // 8, constant_values=255)


def detect_and_scale(
    chunk,
    photos: dict[str, Path],
    dictionary: str,
    size_m: float,
    model_dir: Path | None,
    progress=None,
    cancel_token: CancelToken | None = None,
):
    """Detection, and the scale from the targets' size when the chunk is
    aligned and a size is given: (detections, TargetScale or None)."""
    found = detect(photos, dictionary, progress, cancel_token)
    scale = None
    if size_m > 0 and model_dir is not None and found:
        try:
            scale = scale_from_corners(triangulate_corners(chunk, model_dir, found), size_m)
        except ValueError as exc:
            if progress:
                progress(str(exc))
    return found, scale
