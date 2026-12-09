"""Lens calibration from photos of a chessboard (Zhang's method, OpenCV),
as Meshroom's CameraCalibration node does.

Self-calibration in the alignment works well with many photos of a
textured scene; with few photos, flat scenes or long focal lengths the
focal length and distortion are poorly determined, and errors bend the
whole model (a flat site comes out bowl-shaped). A dozen photos of a
printed chessboard, from different angles and covering the frame, pin
them down: the inner corners are found to a tenth of a pixel, and the
camera matrix and distortion (k1, k2, p1, p2: COLMAP's OPENCV model) are
fitted to them.

A calibration applies to the chunk's photos from the same camera at the
same image size (scaled when a reduced photo copy is aligned). It can be
held fixed in the alignment or used as a start the alignment refines.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from hylomorph.engines.cancel import CancelToken, check


@dataclass
class LensCalibration:
    width: int
    height: int
    #: COLMAP OPENCV parameters: fx, fy, cx, cy, k1, k2, p1, p2 (pixels at width x height).
    params: list[float]
    rms: float  # reprojection error of the board corners, pixels
    photos: int  # photos where the board was found
    camera_make: str | None = None
    camera_model: str | None = None
    fixed: bool = True  # held fixed in the alignment (else refined from it)

    def to_json(self) -> dict:
        return asdict(self)

    @classmethod
    def from_json(cls, d: dict) -> LensCalibration:
        return cls(**{k: v for k, v in d.items() if k in cls.__dataclass_fields__})

    def scaled_to(self, width: int, height: int) -> list[float] | None:
        """The parameters for photos of another size (same aspect), or None."""
        if abs(width / height - self.width / self.height) > 0.01:
            return None
        s = width / self.width
        fx, fy, cx, cy, *dist = self.params
        return [fx * s, fy * s, cx * s, cy * s, *dist]

    def matches(self, make: str | None, model: str | None, width: int, height: int) -> bool:
        if self.camera_model and model and self.camera_model != model:
            return False
        if self.camera_make and make and self.camera_make != make:
            return False
        return self.scaled_to(width, height) is not None


def find_corners(path: Path, board: tuple[int, int]) -> tuple[np.ndarray | None, tuple[int, int]]:
    """Inner corners (n, 2) of the chessboard in a photo (sub-pixel), or None."""
    import cv2

    grey = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if grey is None:
        raise ValueError(f"Could not read {path.name}")
    h, w = grey.shape
    # find on a reduced copy (fast), refine on the full photo
    scale = min(1.0, 1600 / max(w, h))
    small = (
        cv2.resize(grey, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        if scale < 1
        else grey
    )
    flags = cv2.CALIB_CB_ADAPTIVE_THRESH | cv2.CALIB_CB_NORMALIZE_IMAGE
    found, corners = cv2.findChessboardCorners(small, board, flags=flags)
    if not found:
        return None, (w, h)
    corners = corners.reshape(-1, 2) / scale
    refined = cv2.cornerSubPix(
        grey,
        corners.reshape(-1, 1, 2).astype(np.float32),
        (11, 11),
        (-1, -1),
        (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 50, 0.01),
    )
    return refined.reshape(-1, 2), (w, h)


def calibrate(
    photos: list[Path],
    board: tuple[int, int],
    square: float = 1.0,
    progress: Callable[[str], None] | None = None,
    cancel_token: CancelToken | None = None,
    camera: tuple[str | None, str | None] = (None, None),
) -> LensCalibration:
    """Calibrate from chessboard photos; `board` is the number of inner
    corners (columns, rows), `square` the square size (any unit: it does
    not change the lens)."""
    import cv2

    say = progress or (lambda _m: None)
    cols, rows = board
    grid = np.zeros((cols * rows, 3), np.float32)
    grid[:, :2] = np.mgrid[0:cols, 0:rows].T.reshape(-1, 2) * square
    object_points, image_points, size = [], [], None
    for k, path in enumerate(photos, start=1):
        check(cancel_token)
        corners, this_size = find_corners(path, board)
        if size is None:
            size = this_size
        elif this_size != size:
            say(f"{path.name}: another image size ({this_size[0]}×{this_size[1]}), left out.")
            continue
        if corners is not None:
            object_points.append(grid)
            image_points.append(corners.astype(np.float32))
        say(f"Looking for the board: {k}/{len(photos)} photos, found in {len(image_points)}…")
    if len(image_points) < 3:
        raise ValueError(
            f"The {cols}×{rows} board was found in {len(image_points)} photo(s); at least 3 are "
            "needed (more, from varied angles, is better). Check the number of inner corners."
        )
    say(f"Fitting the lens to {len(image_points)} photos…")
    flags = cv2.CALIB_FIX_K3
    rms, k, dist, _r, _t = cv2.calibrateCamera(
        object_points, image_points, size, None, None, flags=flags
    )
    d = dist.reshape(-1)
    params = [
        float(k[0, 0]),
        float(k[1, 1]),
        float(k[0, 2]),
        float(k[1, 2]),
        float(d[0]),
        float(d[1]),
        float(d[2]),
        float(d[3]),
    ]
    say(
        f"Done: focal {params[0]:.1f} px, distortion k1 {params[4]:.4f}, k2 {params[5]:.4f}, "
        f"reprojection error {rms:.2f} px."
    )
    return LensCalibration(
        size[0], size[1], params, float(rms), len(image_points), camera[0], camera[1]
    )


def render_board(board: tuple[int, int], square_px: int = 60) -> np.ndarray:
    """A chessboard image with `board` inner corners (for printing, tests)."""
    cols, rows = board
    tiles = np.indices((rows + 1, cols + 1)).sum(axis=0) % 2
    img = np.kron(tiles, np.ones((square_px, square_px))) * 255
    return np.pad(img, square_px, constant_values=255).astype(np.uint8)
