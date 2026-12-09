"""Chessboard lens calibration and coded targets (AprilTag)."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

from hylomorph.core.chunk import Chunk
from hylomorph.reconstruction import coded_targets as CT
from hylomorph.reconstruction import lens_calibration as LC

W, H, F = 1280, 960, 1100.0
K = np.array([[F, 0, W / 2 + 7], [0, F, H / 2 - 5], [0, 0, 1]])


def _rot(ax, ay, az):
    cx, sx, cy, sy, cz, sz = (
        math.cos(ax),
        math.sin(ax),
        math.cos(ay),
        math.sin(ay),
        math.cos(az),
        math.sin(az),
    )
    return (
        np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]])
        @ np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
        @ np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]])
    )


def _photo(flat: np.ndarray, metres_per_px: float, pose: tuple, path: Path) -> Path:
    """`flat` (a printed sheet, z = 0, centred) seen by camera K from `pose`."""
    cv2 = pytest.importorskip("cv2")
    r = _rot(*pose[:3])
    t = np.array(pose[3:])
    h, w = flat.shape
    # sheet pixel -> sheet metres (centred) -> image
    sheet = np.array(
        [
            [metres_per_px, 0, -w / 2 * metres_per_px],
            [0, metres_per_px, -h / 2 * metres_per_px],
            [0, 0, 1],
        ]
    )
    homography = K @ np.c_[r[:, 0], r[:, 1], t] @ sheet
    img = cv2.warpPerspective(flat, homography, (W, H), flags=cv2.INTER_LINEAR, borderValue=128)
    cv2.imwrite(str(path), img)
    return path


POSES = [
    (0.3, 0.2, 0.1, 0.0, 0.0, 1.2),
    (-0.35, 0.1, -0.2, 0.05, 0.0, 1.3),
    (0.1, -0.4, 0.3, -0.05, 0.05, 1.1),
    (0.4, 0.3, 0.0, 0.0, -0.05, 1.4),
    (-0.2, -0.3, 0.2, 0.08, 0.02, 1.2),
    (0.0, 0.45, -0.1, 0.0, 0.0, 1.3),
]


def test_chessboard_calibration_finds_the_lens(tmp_path: Path):
    pytest.importorskip("cv2")
    board = LC.render_board((9, 6), 40)
    photos = [_photo(board, 0.0015, pose, tmp_path / f"b{k}.png") for k, pose in enumerate(POSES)]
    cal = LC.calibrate(photos, (9, 6), square=0.06)
    fx, fy, cx, cy = cal.params[:4]
    assert fx == pytest.approx(F, rel=0.01) and fy == pytest.approx(F, rel=0.01)
    assert cx == pytest.approx(K[0, 2], abs=6) and cy == pytest.approx(K[1, 2], abs=6)
    assert cal.rms < 0.5 and cal.photos == len(POSES)
    assert cal.scaled_to(640, 480)[0] == pytest.approx(fx / 2)
    assert cal.scaled_to(640, 640) is None
    with pytest.raises(ValueError, match="found in"):
        LC.calibrate(photos[:2], (9, 6))


def test_targets_are_found_and_become_markers(tmp_path: Path):
    pytest.importorskip("cv2")
    sheet = np.full((900, 1200), 255, np.uint8)
    for k, (x, y) in enumerate(((150, 150), (750, 150), (450, 550))):
        tag = CT.render_tag(k + 3, size_px=240)
        sheet[y : y + tag.shape[0], x : x + tag.shape[1]] = tag
    photos = {
        f"i{k}": _photo(sheet, 0.0008, pose, tmp_path / f"t{k}.png")
        for k, pose in enumerate(POSES[:3])
    }
    found = CT.detect(photos)
    assert set(found) == {3, 4, 5}
    assert all(len(per_image) == 3 for per_image in found.values())
    markers, added, updated = CT.to_markers(
        found, [{"id": "x", "label": "target 4", "position": [1, 2, 3]}]
    )
    assert added == 2 and updated == 1
    by_label = {m["label"]: m for m in markers}
    assert (
        by_label["target 4"]["position"] == [1, 2, 3]
        and len(by_label["target 4"]["projections"]) == 3
    )


def test_scale_from_target_corners():
    square = np.array([[0, 0, 0], [2, 0, 0], [2, 2, 0], [0, 2, 0]], float)  # 2 units a side
    corners = {1: square, 2: square + 5, 3: square * 1.6}  # the third one is wrong
    scale = CT.scale_from_corners(corners, size_m=0.1)
    assert scale.metres_per_unit == pytest.approx(0.05)
    assert scale.edges == 8


def test_calibration_matches_the_camera():
    cal = LC.LensCalibration(
        4000, 3000, [3000, 3000, 2000, 1500, 0, 0, 0, 0], 0.2, 12, "Canon", "EOS R"
    )
    assert cal.matches("Canon", "EOS R", 2000, 1500)
    assert not cal.matches("Canon", "EOS M", 4000, 3000)
    chunk = Chunk(name="c")
    chunk.lens_calibrations.append(cal.to_json())
    assert LC.LensCalibration.from_json(chunk.lens_calibrations[0]).params[0] == 3000
