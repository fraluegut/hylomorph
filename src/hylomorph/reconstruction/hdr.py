"""Exposure brackets merged into one photo each, before aligning (as
Meshroom's LdrToHdr nodes do for HDR capture).

Shots of the same view at different exposures (auto exposure bracketing:
3, 5 or 7 frames) hold detail in both the shadows and the highlights; a
single photo loses one or the other, and the alignment and texture with
it. The brackets are found from the EXIF (consecutive photos with
different exposure times, taken within a few seconds), aligned to each
other (median threshold bitmaps: handheld shots move a little) and fused
by exposure fusion (Mertens et al. 2007: per pixel, the well exposed,
contrasty, saturated frames weigh most). The result is an ordinary 8-bit
photo with the middle frame's EXIF (camera, lens, GPS), ready for
alignment and texturing.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import numpy as np

from hylomorph.engines.cancel import CancelToken, check

#: Frames of one bracket are taken at most this many seconds apart.
MAX_GAP_S = 3.0
MAX_BRACKET = 9


@dataclass
class Shot:
    path: Path
    exposure: float | None  # seconds
    taken: datetime | None


def exposure_seconds(text: str | None) -> float | None:
    if not text:
        return None
    try:
        if "/" in text:
            num, den = text.split("/", 1)
            return float(num) / float(den)
        return float(text)
    except (ValueError, ZeroDivisionError):
        return None


def _taken(text: str | None) -> datetime | None:
    if not text:
        return None
    for fmt in ("%Y:%m:%d %H:%M:%S", "%Y-%m-%d %H:%M:%S", "%Y-%m-%dT%H:%M:%S"):
        try:
            return datetime.strptime(text.strip()[:19], fmt)
        except ValueError:
            continue
    return None


def group_brackets(shots: list[Shot]) -> list[list[Shot]]:
    """Consecutive shots (by time, then name) with different exposure
    times, close in time, form a bracket; a repeated exposure starts the
    next one. Groups of one are single photos."""
    ordered = sorted(shots, key=lambda s: (s.taken or datetime.min, s.path.name))
    groups: list[list[Shot]] = []
    for shot in ordered:
        current = groups[-1] if groups else None
        if (
            current is not None
            and shot.exposure is not None
            and len(current) < MAX_BRACKET
            and all(
                s.exposure is not None
                and abs(s.exposure - shot.exposure) > 1e-9 * max(s.exposure, 1e-9)
                for s in current
            )
            and (
                shot.taken is None
                or current[-1].taken is None
                or abs((shot.taken - current[-1].taken).total_seconds()) <= MAX_GAP_S
            )
        ):
            current.append(shot)
        else:
            groups.append([shot])
    return groups


def fuse(paths: list[Path], target: Path, jpeg_quality: int = 95) -> Path:
    """Align and fuse one bracket into `target` (JPEG), with the EXIF of
    its middle exposure."""
    import cv2
    from PIL import Image as PILImage

    read = [cv2.imread(str(p), cv2.IMREAD_COLOR) for p in paths]
    frames = [f for f in read if f is not None]
    if len(frames) < len(read):
        raise ValueError(f"Could not read one of {', '.join(p.name for p in paths)}")
    cv2.createAlignMTB().process(frames, frames)
    fused = cv2.createMergeMertens().process(frames)
    out = np.clip(fused * 255.0, 0, 255).astype(np.uint8)
    middle = paths[len(paths) // 2]
    with PILImage.open(middle) as src:
        exif = src.info.get("exif")
    image = PILImage.fromarray(cv2.cvtColor(out, cv2.COLOR_BGR2RGB))
    target.parent.mkdir(parents=True, exist_ok=True)
    image.save(target, quality=jpeg_quality, **({"exif": exif} if exif else {}))
    return target


def merge_brackets(
    shots: list[Shot],
    output_dir: Path,
    progress: Callable[[str], None] | None = None,
    cancel_token: CancelToken | None = None,
) -> list[Path]:
    """Fuse every bracket; single photos are copied as they are. Returns
    the photos to use, in order."""
    import shutil

    say = progress or (lambda _m: None)
    groups = group_brackets(shots)
    brackets = [g for g in groups if len(g) > 1]
    if not brackets:
        raise ValueError(
            "No exposure brackets found: consecutive photos with different exposure times"
        )
    sizes = sorted({len(g) for g in brackets})
    say(
        f"{len(brackets)} bracket(s) of {'/'.join(map(str, sizes))} exposures, "
        f"{len(groups) - len(brackets)} single photo(s)."
    )
    out: list[Path] = []
    for k, group in enumerate(groups, start=1):
        check(cancel_token)
        if len(group) == 1:
            target = output_dir / group[0].path.name
            output_dir.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(group[0].path, target)
        else:
            target = fuse(
                [s.path for s in group], output_dir / f"{group[len(group) // 2].path.stem}_hdr.jpg"
            )
        out.append(target)
        say(f"Merging exposures: {k}/{len(groups)}…")
    return out
