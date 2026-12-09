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
#: Structure-from-motion: seconds = a * photos ** b * (key points / 8192) ** 0.8.
#: Fitted on 154 photos (above) and 907 (Abrevadero: incremental 47 min,
#: global 17 min at 8192 key points, 9.7 min at 4096): the incremental
#: mapper grows much faster with the set than the global one.
MAPPING_S = {"Incremental": (0.0127, 1.8), "Global": (0.0539, 1.45)}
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
    return max(sizes, key=lambda size: sizes[size]) if sizes else (0, 0)


def _megapixels(width: int, height: int, max_size: int) -> float:
    if width <= 0 or height <= 0:
        return 0.0
    scale = (
        1.0 if max_size <= 0 or max(width, height) <= max_size else max_size / max(width, height)
    )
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
    parts[f"matching ({pairing.lower()})"] = (
        MATCH_S_PER_PAIR * pair_count(n, pairing) * max_features / 8192
    )
    scale, power = MAPPING_S.get(mapper, MAPPING_S["Incremental"])
    parts["structure-from-motion"] = scale * n**power * (max_features / 8192) ** 0.8
    return parts


#: Poisson time per face-count preset, relative to High (octree one and
#: two levels coarser; measured on 325k points: High 35 s, Low 10 s).
MESH_FACE_FACTOR = {"High": 1.0, "Medium": 0.55, "Low": 0.3, "Custom": 1.0}
#: Delaunay (visibility) relative to Poisson High: a tetrahedralisation of
#: every point plus a graph cut (not yet measured here; learned from runs).
MESH_DELAUNAY_FACTOR = 1.5


def mesh_seconds(points: int, method: str = "Poisson", face_count: str = "High") -> float:
    if method.startswith("Delaunay"):
        return 3.0 + MESH_S_PER_POINT * points * MESH_DELAUNAY_FACTOR
    return 3.0 + MESH_S_PER_POINT * points * MESH_FACE_FACTOR.get(face_count, 1.0)


#: Texturing, measured (148 photos, 44k faces): photo choice ~0.05 s per
#: photo and 100k faces, colour adjustment ~0.3 s per photo, ~3 s per
#: 4096 page written.
TEXTURE_COLOR_S_PER_VIEW = 0.3
TEXTURE_PAGE_S = 3.0


def texture_pages(
    views: int, photo_megapixels: float, texture_size: int, requested: int = 0
) -> int:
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
    return (
        0.4
        + THUMB_DECODE_S * previews_to_decode
        + THUMB_DISK_S * previews_cached
        + LOAD_S_PER_POINT * points
    )


#: Gaussian splats (gsplat, RTX 4080; 7,000 steps at 1600 px, 31 photos,
#: 193k Gaussians: 296 s). A step renders one photo: its cost grows with
#: the photo's pixels and the Gaussians on screen.
SPLAT_STEP_S = 0.008
SPLAT_STEP_S_PER_MEGAPIXEL = 0.012
SPLAT_STEP_S_PER_MILLION_GAUSSIANS = 0.006
SPLAT_SETUP_S = 15.0
SPLAT_SETUP_S_PER_PHOTO = 0.15


def splat_seconds(
    steps: int, image_size: int, max_gaussians: int, photos: int, aspect: float = 0.75
) -> float:
    """`image_size`: the training photos' longest side; on average the
    model holds about half its final Gaussians, and grows towards the cap
    on big scenes."""
    megapixels = image_size * image_size * aspect / 1e6
    gaussians = 0.6 * min(max_gaussians, 3_000_000) / 1e6
    per_step = (
        SPLAT_STEP_S
        + SPLAT_STEP_S_PER_MEGAPIXEL * megapixels
        + SPLAT_STEP_S_PER_MILLION_GAUSSIANS * gaussians
    )
    return SPLAT_SETUP_S + SPLAT_SETUP_S_PER_PHOTO * photos + steps * per_step


# Smaller tools: rough models, corrected by each PC's runs.

#: Masks, per photo: rendering the model or region per photo, reading a file.
MASK_S_PER_PHOTO = {"From Model": 0.4, "From Region": 0.25, "From File": 0.08, "From Alpha": 0.08}


def mask_seconds(method: str, photos: int) -> float:
    return 2.0 + MASK_S_PER_PHOTO.get(method, 0.4) * photos


def refine_mesh_seconds(faces: int, photos: int, rounds: int) -> float:
    """Each round: photo-consistency along the normal of every vertex
    (after subdividing long edges), in the best photo and its neighbours."""
    return 10.0 + rounds * (4e-5 * faces + 0.3 * photos)


def panorama_seconds(photos: int, megapixels: float) -> float:
    """Features, matching and blending at the working size."""
    return 3.0 + photos * (0.3 + 0.8 * megapixels)


def photometric_seconds(photos: int, megapixels: float, height_map: bool) -> float:
    return (
        2.0
        + photos * (0.2 + 0.05 * megapixels)
        + 0.3 * megapixels
        + (2.0 * megapixels if height_map else 0.0)
    )


def video_seconds(total_frames: int, kept: int, megapixels: float) -> float:
    """Sharpness of every frame (decoded once), the kept ones written."""
    return 2.0 + total_frames * (0.003 + 0.002 * megapixels) + kept * (0.05 + 0.02 * megapixels)


def lens_calibration_seconds(photos: int) -> float:
    return 2.0 + 0.6 * photos


def targets_seconds(photos: int) -> float:
    return 2.0 + 0.25 * photos


def scaled_megapixels(width: int, height: int, max_size: int) -> float:
    """Megapixels of a width x height photo brought to `max_size` (≤ 0: as is)."""
    return _megapixels(width, height, max_size)
