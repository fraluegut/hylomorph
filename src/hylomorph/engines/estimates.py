"""Rough time models for each processing stage.

Coefficients come from runs on an RTX 4080 / 16-core machine (154 drone
photos, 4864x3648). They are deliberately simple — the app multiplies
each by a per-stage correction factor learned from your own runs (see
ui.dialogs.stage_factor), so estimates get better as you use it.
"""

from __future__ import annotations

import math

import numpy as np

from hylomorph.core.chunk import Chunk
from hylomorph.core.paths import is_slow_mount

# Align Photos (measured: 154 photos @3200 px: features 31 s, GPS matching
# 25 s, incremental SfM 110 s, global 80 s).
FEATURES_S_PER_MEGAPIXEL = 0.026
MATCH_S_PER_PAIR = 0.0065
MAPPING_S = {"Incremental": 0.058, "Global": 0.042}  # x photos^1.5
WINDOWS_COPY_BYTES_PER_S = 40e6
# Build Model: 858k points, octree depth 12: 67 s.
MESH_S_PER_POINT = 7.8e-5
# Build Texture, per photo and 100k faces.
TEXTURE_S_PER_VIEW = 0.05
# Photo copies: per photo-megapixel, all cores.
COPY_S_PER_MEGAPIXEL = 0.03


def typical_size(chunk: Chunk) -> tuple[int, int]:
    sizes: dict[tuple[int, int], int] = {}
    for img in chunk.images.values():
        if img.width and img.height:
            sizes[(img.width, img.height)] = sizes.get((img.width, img.height), 0) + 1
    return max(sizes, key=sizes.get) if sizes else (0, 0)


def _megapixels(width: int, height: int, max_size: int) -> float:
    if width <= 0 or height <= 0:
        return 0.0
    scale = 1.0 if max_size <= 0 or max(width, height) <= max_size else max_size / max(width, height)
    return width * height * scale * scale / 1e6


def planned_pairing(chunk: Chunk, choice: str) -> str:
    from hylomorph.engines.colmap.sfm import AUTO_EXHAUSTIVE_LIMIT, AUTO_GPS_FRACTION

    if choice != "Auto":
        return choice
    gps = sum(1 for img in chunk.images.values() if img.exif.gps_latitude is not None)
    if chunk.photo_count > 30 and gps >= AUTO_GPS_FRACTION * chunk.photo_count:
        return "Reference (GPS)"
    if chunk.photo_count > AUTO_EXHAUSTIVE_LIMIT:
        return "Vocabulary tree"
    return "Exhaustive"


def pair_count(n: int, pairing: str) -> int:
    if n < 2:
        return 0
    if pairing == "Reference (GPS)":
        return n * min(50, n - 1) // 2
    if pairing == "Sequential":
        return n * min(25 + int(math.log2(n)), n - 1)
    if pairing == "Vocabulary tree":
        return n * min(50, n - 1)
    return n * (n - 1) // 2


def align_parts(
    chunk: Chunk,
    accuracy_size: int,
    max_features: int,
    pairing_choice: str,
    mapper: str,
    photo_max_size: int = -1,
    copy_needed: bool = True,
) -> dict[str, float]:
    """Seconds per part of Align Photos (before calibration)."""
    n = chunk.photo_count
    width, height = typical_size(chunk)
    if photo_max_size > 0 and max(width, height) > photo_max_size:
        s = photo_max_size / max(width, height)
        width, height = round(width * s), round(height * s)
    parts: dict[str, float] = {}
    if copy_needed:
        slow = [img for img in chunk.images.values() if is_slow_mount(img.path)]
        if slow:
            total = 0
            for img in slow:
                try:
                    total += img.path.stat().st_size
                except OSError:
                    pass
            parts["copy from Windows"] = total / WINDOWS_COPY_BYTES_PER_S
    parts["features"] = FEATURES_S_PER_MEGAPIXEL * n * _megapixels(width, height, accuracy_size)
    pairing = planned_pairing(chunk, pairing_choice)
    parts[f"matching ({pairing.lower()})"] = MATCH_S_PER_PAIR * pair_count(n, pairing) * max_features / 8192
    parts["structure-from-motion"] = MAPPING_S.get(mapper, MAPPING_S["Incremental"]) * n**1.5
    return parts


def mesh_seconds(points: int) -> float:
    return 3.0 + MESH_S_PER_POINT * points


#: Texturing, measured (148 photos, 44k faces): photo choice ~0.05 s per
#: photo and 100k faces, colour adjustment ~0.3 s per photo, ~3 s per
#: 4096 page written.
TEXTURE_COLOR_S_PER_VIEW = 0.3
TEXTURE_PAGE_S = 3.0


def texture_pages(views: int, photo_megapixels: float, texture_size: int, requested: int = 0) -> int:
    """Pages Build Texture will use: `requested`, or for automatic about
    enough for the photos' full resolution (patches cover ~40% of every
    photo's pixels, once each)."""
    if requested > 0:
        return requested
    need = views * photo_megapixels * 1e6 * 0.4 / (0.8 * texture_size**2)
    return int(min(max(np.ceil(need), 1), 8))


def texture_seconds(
    views: int, faces: int, texture_size: int, pages: int = 1, color_correction: bool = True
) -> float:
    seconds = 3.0 + TEXTURE_S_PER_VIEW * views * (1 + faces / 1e5)
    if color_correction:
        seconds += TEXTURE_COLOR_S_PER_VIEW * views
    return seconds + TEXTURE_PAGE_S * pages * (texture_size / 4096) ** 2


def photo_copy_seconds(chunk: Chunk) -> float:
    width, height = typical_size(chunk)
    return 2.0 + COPY_S_PER_MEGAPIXEL * chunk.photo_count * _megapixels(width, height, -1)


#: Opening a project: decoding a photo preview the first time (parallel,
#: draft-mode JPEG), reading one from the disk cache, and loading points.
THUMB_DECODE_S = 0.012
THUMB_DISK_S = 0.0015
LOAD_S_PER_POINT = 2.5e-7


def open_seconds(previews_to_decode: int, previews_cached: int, points: int) -> float:
    return 0.4 + THUMB_DECODE_S * previews_to_decode + THUMB_DISK_S * previews_cached + LOAD_S_PER_POINT * points
