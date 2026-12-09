"""Photos from a video: keyframes picked the way Meshroom's
KeyframeSelection does, so a walk-around or a drone clip can be aligned
like a photo set.

A video has far more frames than SfM needs (30 a second, nearly all the
same as the one before) and many are blurred by motion. The video is
cut into as many windows as frames wanted; from each window the
sharpest frame is kept (variance of the Laplacian, the usual blur
measure), unless the camera has hardly moved since the last frame kept
(the image barely changed): standing still adds nothing but time.

Frames are written as JPEG with the video's focal length in 35 mm terms
in their EXIF when it is known (given, or from the video's metadata),
so the alignment starts from the right lens.
"""

from __future__ import annotations

import json
import shutil
import subprocess
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from hylomorph.engines.cancel import CancelToken, check

VIDEO_SUFFIXES = {".mp4", ".mov", ".m4v", ".avi", ".mkv", ".mts", ".webm"}
#: Frames analysed at this width (sharpness, motion).
ANALYSIS_WIDTH = 320
#: A frame counts as "moved" when this share of its look changed since the last kept frame.
MIN_CHANGE = 0.04


@dataclass
class VideoSettings:
    max_frames: int = 150
    #: 35 mm-equivalent focal length; 0: unknown (COLMAP guesses, then refines).
    focal_35mm: float = 0.0
    #: Longest side of the written frames; -1 keeps the video's size.
    max_size: int = -1
    jpeg_quality: int = 95


@dataclass
class VideoInfo:
    width: int
    height: int
    fps: float
    frames: int


def ffmpeg() -> str:
    try:
        import imageio_ffmpeg

        return imageio_ffmpeg.get_ffmpeg_exe()
    except (ImportError, RuntimeError):
        exe = shutil.which("ffmpeg")
        if exe is None:
            raise RuntimeError(
                "Importing video needs ffmpeg: install the vision extra "
                "(uv sync --extra vision) or ffmpeg itself"
            ) from None
        return exe


def probe(path: Path) -> VideoInfo:
    """Size, frame rate and frame count (ffmpeg's own report)."""
    import imageio_ffmpeg

    reader = imageio_ffmpeg.read_frames(str(path))
    meta = next(reader)
    reader.close()
    width, height = meta["size"]
    fps = float(meta.get("fps") or 25.0)
    frames = round(float(meta.get("duration") or 0) * fps)
    return VideoInfo(int(width), int(height), fps, frames)


def sharpness(grey: np.ndarray) -> float:
    """Variance of the Laplacian: high when sharp, low when blurred."""
    g = grey.astype(np.float32)
    lap = g[1:-1, :-2] + g[1:-1, 2:] + g[:-2, 1:-1] + g[2:, 1:-1] - 4 * g[1:-1, 1:-1]
    return float(lap.var())


def change(a: np.ndarray, b: np.ndarray) -> float:
    """How much the view changed between two small grey frames (0: same):
    1 - normalised cross correlation."""
    a = a.astype(np.float32) - a.mean()
    b = b.astype(np.float32) - b.mean()
    den = float(np.sqrt((a * a).sum() * (b * b).sum()))
    return 1.0 - (float((a * b).sum()) / den if den > 0 else 1.0)


def select(scores: list[tuple[int, float, np.ndarray]], wanted: int) -> list[int]:
    """Frame numbers kept: the sharpest per window, skipping windows where
    the view did not change since the last kept frame."""
    if not scores:
        return []
    windows = np.array_split(np.arange(len(scores)), max(1, min(wanted, len(scores))))
    kept: list[int] = []
    last = None
    for window in windows:
        if not len(window):
            continue
        best = max(window, key=lambda i: scores[i][1])
        small = scores[best][2]
        if last is not None and change(last, small) < MIN_CHANGE:
            continue
        kept.append(scores[best][0])
        last = small
    return kept


def extract_keyframes(
    path: Path,
    output_dir: Path,
    settings: VideoSettings | None = None,
    progress: Callable[[str], None] | None = None,
    cancel_token: CancelToken | None = None,
) -> list[Path]:
    """Analyse the video, keep the keyframes, write them as JPEG."""
    import imageio_ffmpeg
    from PIL import Image as PILImage

    say = progress or (lambda _m: None)
    s = settings or VideoSettings()
    info = probe(path)
    say(
        f"{path.name}: {info.width}×{info.height}, {info.fps:.1f} fps, ~{info.frames:,} frames. Measuring sharpness…"
    )
    aw = ANALYSIS_WIDTH
    ah = max(2, round(info.height * aw / info.width / 2) * 2)
    scores: list[tuple[int, float, np.ndarray]] = []
    reader = imageio_ffmpeg.read_frames(
        str(path), pix_fmt="gray", bits_per_pixel=8, output_params=["-vf", f"scale={aw}:{ah}"]
    )
    next(reader)  # metadata (of the source, not the scaled frames)
    w, h = aw, ah
    for k, frame in enumerate(reader):
        if k % 200 == 0:
            check(cancel_token)
            if k:
                say(f"Measuring sharpness: frame {k:,}/{info.frames:,}…")
        grey = np.frombuffer(frame, dtype=np.uint8).reshape(h, w)
        scores.append((k, sharpness(grey), grey[::4, ::4].copy()))
    keep = select(scores, s.max_frames)
    if not keep:
        raise ValueError(f"No frames could be read from {path.name}")
    say(
        f"Keeping {len(keep)} of {len(scores):,} frames (sharpest per stretch, the camera moving). Writing them…"
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    wanted = set(keep)
    out_w, out_h = info.width, info.height
    if s.max_size > 0 and max(out_w, out_h) > s.max_size:
        scale = s.max_size / max(out_w, out_h)
        out_w, out_h = round(out_w * scale / 2) * 2, round(out_h * scale / 2) * 2
    reader = imageio_ffmpeg.read_frames(str(path), output_params=["-vf", f"scale={out_w}:{out_h}"])
    next(reader)
    w, h = out_w, out_h
    written: list[Path] = []
    stem = path.stem.replace(" ", "_")
    for k, frame in enumerate(reader):
        if k not in wanted:
            continue
        check(cancel_token)
        image = PILImage.frombuffer("RGB", (w, h), frame, "raw", "RGB", 0, 1)
        exif = PILImage.Exif()
        exif[0x010F] = "Video"  # Make
        exif[0x0110] = path.name[:60]  # Model
        if s.focal_35mm > 0:
            exif[0x8769] = {0xA405: round(s.focal_35mm)}  # FocalLengthIn35mmFilm
        target = output_dir / f"{stem}_{k:06d}.jpg"
        image.save(target, quality=s.jpeg_quality, exif=exif)
        written.append(target)
        if len(written) == len(keep):
            break
    reader.close()
    (output_dir / "keyframes.json").write_text(
        json.dumps(
            {"video": str(path), "fps": info.fps, "frames": [int(k) for k in keep]}, indent=1
        )
    )
    say(f"Done: {len(written)} keyframes in {output_dir}.")
    return written


def make_test_video(
    path: Path, frames: int = 60, size: tuple[int, int] = (320, 240), fps: int = 30
) -> Path:
    """A small synthetic video (a texture panning, with some frames
    blurred): for tests."""
    from scipy import ndimage

    rng = np.random.default_rng(0)
    w, h = size
    texture = ndimage.gaussian_filter(rng.uniform(0, 255, (h * 2, w * 4)), 2)
    cmd = [
        ffmpeg(),
        "-y",
        "-loglevel",
        "error",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        f"{w}x{h}",
        "-r",
        str(fps),
        "-i",
        "-",
        "-pix_fmt",
        "yuv420p",
        "-c:v",
        "libx264",
        str(path),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    stdin = proc.stdin
    assert stdin is not None
    for k in range(frames):
        x = int(k * (texture.shape[1] - w) / max(frames - 1, 1))
        frame = texture[h // 2 : h // 2 + h, x : x + w]
        if k % 3 == 1:
            frame = ndimage.gaussian_filter(frame, 3)
        rgb = np.repeat(np.clip(frame, 0, 255).astype(np.uint8)[..., None], 3, axis=2)
        stdin.write(rgb.tobytes())
    stdin.close()
    proc.wait()
    return path
