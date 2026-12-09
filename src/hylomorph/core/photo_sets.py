"""Reduced / recompressed copies of a chunk's photos.

Cameras and drones usually save JPEGs at maximum quality (quantisation
tables of all 1s), which is far more than reconstruction needs. Two
savings, both without touching the originals:

- Recompress at the same resolution, JPEG quality 95: about half the
  size; the difference (PSNR ~48 dB) is below the sensor noise.
- Shrink to the resolution the processing actually uses (High works at
  3200 px): identical results for every stage that works at or below
  that size, and ~4x smaller files.

Smaller files make copying (from /mnt/c), feature extraction and
undistortion faster and save disk space. They do *not* speed up dense
patch-match: the GPU works on decoded pixels at the chosen quality's
resolution either way.

EXIF (focal length, GPS — both used by alignment) and ICC profiles are
copied as-is. Pixels are not rotated, so EXIF orientation stays valid.
"""

from __future__ import annotations

import io
import shutil
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from uuid import uuid4

from hylomorph.core.chunk import Chunk, PhotoSet, staged_names

ProgressCallback = Callable[[str], None]

JPEG_QUALITY = 95
SIZE_OPTIONS = (-1, 4800, 3200, 2400, 1600)
SAMPLE_PHOTOS = 3


def set_label(max_size: int, quality: int = JPEG_QUALITY) -> str:
    size = "original resolution" if max_size <= 0 else f"{max_size} px"
    return f"{size}, JPEG {quality}"


def original_bytes(chunk: Chunk) -> int:
    total = 0
    for image in chunk.images.values():
        try:
            total += image.path.stat().st_size
        except OSError:
            pass
    return total


def _encode(source: Path, max_size: int, quality: int) -> bytes:
    from PIL import Image as PILImage

    with PILImage.open(source) as image:
        exif = image.info.get("exif")
        icc = image.info.get("icc_profile")
        if image.mode not in ("RGB", "L"):
            image = image.convert("RGB")  # type: ignore[assignment]
        if max_size > 0 and max(image.size) > max_size:
            image.thumbnail((max_size, max_size), PILImage.Resampling.LANCZOS)
        out = io.BytesIO()
        kwargs = {"quality": quality, "optimize": True, "subsampling": 0 if quality >= 90 else 2}
        if exif:
            kwargs["exif"] = exif
        if icc:
            kwargs["icc_profile"] = icc
        image.save(out, "JPEG", **kwargs)
        return out.getvalue()


def estimate_bytes(chunk: Chunk, max_size: int, quality: int = JPEG_QUALITY) -> int | None:
    """Size of the whole set, extrapolated from a few encoded samples."""
    images = list(chunk.images.values())
    if not images:
        return 0
    step = max(len(images) // SAMPLE_PHOTOS, 1)
    sampled_in = sampled_out = 0
    for image in images[::step][:SAMPLE_PHOTOS]:
        try:
            sampled_in += image.path.stat().st_size
            sampled_out += len(_encode(image.path, max_size, quality))
        except OSError:
            continue
    if sampled_in == 0:
        return None
    return int(original_bytes(chunk) * sampled_out / sampled_in)


def _file_names(chunk: Chunk) -> dict[str, str]:
    names = {}
    used: set[str] = set()
    for image_id, name in staged_names(chunk).items():
        stem, suffix = name.rsplit(".", 1) if "." in name else (name, "")
        candidate = name if suffix.lower() in ("jpg", "jpeg") else f"{stem}.jpg"
        if candidate.lower() in used:
            candidate = f"{image_id}_{candidate}"
        used.add(candidate.lower())
        names[image_id] = candidate
    return names


def create_photo_set(
    chunk: Chunk,
    root_dir: Path,
    max_size: int,
    quality: int = JPEG_QUALITY,
    progress: ProgressCallback | None = None,
    cancel_token=None,
) -> PhotoSet:
    """Write a reduced copy of every photo into a new folder under `root_dir`."""
    report = progress or (lambda _msg: None)
    set_id = uuid4().hex[:8]
    directory = root_dir / set_id
    partial = root_dir / f"{set_id}.part"
    partial.mkdir(parents=True, exist_ok=True)
    names = _file_names(chunk)
    images = list(chunk.images.values())
    label = set_label(max_size, quality)
    report(
        f"Creating a reduced copy of {len(images)} photos ({label}); the originals are not touched…"
    )

    def work(image) -> int:
        if cancel_token is not None and cancel_token.cancelled:
            return 0
        data = _encode(image.path, max_size, quality)
        (partial / names[image.id]).write_bytes(data)
        return len(data)

    started = time.monotonic()
    total = 0
    try:
        with ThreadPoolExecutor() as pool:
            for i, size in enumerate(pool.map(work, images), start=1):
                total += size
                elapsed = time.monotonic() - started
                eta = (
                    f", ~{elapsed / i * (len(images) - i):.0f}s remaining"
                    if i < len(images)
                    else ""
                )
                report(
                    f"Creating reduced copy: {i}/{len(images)} photos ({elapsed:.0f}s elapsed{eta})…"
                )
        if cancel_token is not None:
            cancel_token.check()
    except BaseException:
        shutil.rmtree(partial, ignore_errors=True)
        raise
    partial.rename(directory)
    before = original_bytes(chunk)
    report(
        f"Done: {total / 1e9:.2f} GB instead of {before / 1e9:.2f} GB "
        f"({100 * (1 - total / before) if before else 0:.0f}% smaller)."
    )
    return PhotoSet(
        id=set_id,
        label=label,
        max_size=max_size,
        jpeg_quality=quality,
        directory=str(directory),
        total_bytes=total,
        files=names,
    )
