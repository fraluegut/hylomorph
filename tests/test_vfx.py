"""Video keyframes, exposure brackets and panoramas."""

from __future__ import annotations

from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pytest

from hylomorph.core.chunk import Chunk
from hylomorph.reconstruction import hdr, video

SAMPLES = sorted(
    (Path(__file__).resolve().parents[1] / "src/hylomorph/resources/sample_photos").glob("*.JPG")
)


def test_keyframes_skip_blur_and_standing_still():
    rng = np.random.default_rng(0)
    sharp = rng.uniform(0, 255, (60, 80))
    blurred = (sharp + np.roll(sharp, 1, 0) + np.roll(sharp, 1, 1) + np.roll(sharp, -1, 0)) / 4
    assert video.sharpness(sharp) > 3 * video.sharpness(blurred)
    # frames 0-9 the same view (standing still), then moving
    still = sharp[::4, ::4]
    scores = [(k, 10.0 + k % 2, still) for k in range(10)]
    scores += [(k, 10.0 + (k % 3 == 0), np.roll(sharp, 5 * k, 1)[::4, ::4]) for k in range(10, 40)]
    kept = video.select(scores, 8)
    assert sum(1 for k in kept if k < 10) == 1  # standing still: one frame, not three
    assert all(k % 3 == 0 for k in kept if k >= 10)  # the sharpest of each stretch


def test_video_frames_become_photos(tmp_path: Path):
    pytest.importorskip("imageio_ffmpeg")
    clip = video.make_test_video(tmp_path / "clip.mp4", frames=45)
    frames = video.extract_keyframes(
        clip, tmp_path / "frames", video.VideoSettings(max_frames=9, focal_35mm=26)
    )
    assert 5 <= len(frames) <= 9
    numbers = [int(p.stem.rsplit("_", 1)[1]) for p in frames]
    assert all(k % 3 != 1 for k in numbers)  # the blurred frames (every third) are not kept
    chunk = Chunk(name="c")
    images = chunk.add_photos(frames)
    assert images[0].exif.focal_length_35mm == pytest.approx(26)
    assert images[0].width == 320


def test_brackets_are_grouped():
    t0 = datetime(2026, 1, 1, 12)
    shots = []
    for b in range(3):  # three brackets of 1/250, 1/60, 1/15, ten seconds apart
        for k, e in enumerate((1 / 250, 1 / 60, 1 / 15)):
            shots.append(
                hdr.Shot(Path(f"b{b}_{k}.jpg"), e, t0 + timedelta(seconds=10 * b + 0.3 * k))
            )
    shots.append(hdr.Shot(Path("single.jpg"), 1 / 60, t0 + timedelta(seconds=100)))
    groups = hdr.group_brackets(shots)
    assert [len(g) for g in groups] == [3, 3, 3, 1]
    assert (
        hdr.exposure_seconds("1/250") == pytest.approx(0.004) and hdr.exposure_seconds("2") == 2.0
    )


def test_bracket_fusion_keeps_shadows_and_highlights(tmp_path: Path):
    cv2 = pytest.importorskip("cv2")
    base = cv2.imread(str(SAMPLES[0])).astype(np.float32)
    paths = []
    for k, gain in enumerate((0.3, 1.0, 3.0)):
        path = tmp_path / f"e{k}.jpg"
        cv2.imwrite(str(path), np.clip(base * gain, 0, 255).astype(np.uint8))
        paths.append(path)
    fused = cv2.imread(str(hdr.fuse(paths, tmp_path / "f.jpg"))).astype(np.float32)
    dark, bright = cv2.imread(str(paths[0])), cv2.imread(str(paths[2]))
    clipped = (bright >= 250).all(axis=2)  # blown out in the bright frame
    assert fused[clipped].mean() < 245  # the fused photo keeps detail there
    assert fused.mean() > dark.mean()


def test_panorama_from_overlapping_photos(tmp_path: Path):
    cv2 = pytest.importorskip("cv2")
    from hylomorph.reconstruction import panorama

    scene = np.hstack([cv2.imread(str(SAMPLES[0])), cv2.imread(str(SAMPLES[40]))])[:, :2400]
    paths = []
    for k in range(5):
        path = tmp_path / f"p{k}.jpg"
        cv2.imwrite(str(path), scene[50:550, k * 400 : k * 400 + 800])
        paths.append(path)
    out = panorama.build_panorama(paths, tmp_path / "pano.jpg")
    h, w = cv2.imread(str(out)).shape[:2]
    assert w == pytest.approx(2400, rel=0.05) and h == pytest.approx(500, rel=0.1)
