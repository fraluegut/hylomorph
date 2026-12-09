"""How bright each photo shows the scene, from the tie points.

Photos of one scene seldom share one exposure: a video's camera adjusts
it frame by frame, a phone changes it between shots. A tie point is the
same piece of surface in every photo that sees it, so how much brighter
a photo shows the tie points than they are on average over all photos
is that photo's exposure, per colour channel (white balance drifts too).

Values are in linear light (sRGB decoded): divide a photo's linear
colours by its gain to bring it to the average exposure.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import numpy as np

#: Photos are read at this longest side to sample the tie points.
SAMPLE_SIZE = 800
#: A tie point counts when this many photos see it; a photo needs this
#: many such points for its gain, else it keeps 1.
MIN_TRACK = 3
MIN_POINTS = 30


def to_linear(srgb: np.ndarray) -> np.ndarray:
    """sRGB in 0..1 to linear light."""
    return np.where(srgb <= 0.04045, srgb / 12.92, ((srgb + 0.055) / 1.055) ** 2.4)


def to_srgb(linear: np.ndarray) -> np.ndarray:
    """Linear light to sRGB in 0..1 (clipped)."""
    linear = np.clip(linear, 0.0, 1.0)
    return np.where(linear <= 0.0031308, linear * 12.92, 1.055 * linear ** (1 / 2.4) - 0.055)


def photo_gains(
    images, image_dir: Path, progress: Callable[[str], None] | None = None
) -> dict[int, np.ndarray]:
    """Gain (3 channels, linear) per pycolmap image id, for the posed
    `images` whose files are in `image_dir`."""
    from PIL import Image

    say = progress or (lambda _m: None)
    say("Exposure of each photo from the tie points…")
    samples: dict[int, dict[int, np.ndarray]] = {}
    for image in images:
        path = image_dir / image.name
        if not path.is_file():
            continue
        with Image.open(path) as im:
            small = im.convert("RGB")
            scale = min(1.0, SAMPLE_SIZE / max(small.size))
            small = small.resize(
                (max(1, int(small.width * scale)), max(1, int(small.height * scale)))
            )
            arr = to_linear(np.asarray(small, dtype=np.float32) / 255.0)
        sx, sy = arr.shape[1] / image.camera.width, arr.shape[0] / image.camera.height
        values = {}
        for p in image.points2D:
            if not p.has_point3D():
                continue
            x, y = int(p.xy[0] * sx), int(p.xy[1] * sy)
            if 0 <= x < arr.shape[1] and 0 <= y < arr.shape[0]:
                values[p.point3D_id] = arr[y, x]
        samples[image.image_id] = values
    return gains_from_samples(samples)


def gains_from_samples(samples: dict[int, dict[int, np.ndarray]]) -> dict[int, np.ndarray]:
    """{photo: {tie point: linear rgb}} -> {photo: gain}: per photo, the
    median over its tie points of (its colour / the point's geometric
    mean colour over the photos that see it)."""
    sums: dict[int, np.ndarray] = {}
    counts: dict[int, int] = {}
    for values in samples.values():
        for pid, v in values.items():
            sums[pid] = sums.get(pid, 0) + np.log(np.maximum(v, 1e-4))
            counts[pid] = counts.get(pid, 0) + 1
    gains = {}
    for photo, values in samples.items():
        logs = [
            np.log(np.maximum(v, 1e-4)) - sums[pid] / counts[pid]
            for pid, v in values.items()
            if counts[pid] >= MIN_TRACK
        ]
        gains[photo] = (
            np.exp(np.median(np.array(logs), axis=0)) if len(logs) >= MIN_POINTS else np.ones(3)
        )
    return gains
