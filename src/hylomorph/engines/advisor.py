"""Guided mode: which settings to use for this photo set, and why.

The recommendations come from measured runs, not from taste. On the
Abrevadero set (907 photos, RTX 4080, 16 threads):

=============================  =======  =======  =========  ============
Alignment                      Total    Cameras  Reproj.    Cameras moved
=============================  =======  =======  =========  ============
Incremental, 8192 key points   54 min   897      1.13 px    (reference)
Global (GLOMAP), 8192          24 min   906      1.48 px    0.43 %
Global (GLOMAP), 4096          13 min   903      1.61 px    0.15 %
=============================  =======  =======  =========  ============

("Cameras moved": median distance of each camera from the reference,
after a similarity fit, as a share of the scene's size.) On a big set
the quick choice gives the same cameras in a quarter of the time; the
incremental method stays the choice for small sets, where it takes
minutes anyway, and for the last word on precision.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from hylomorph.core.chunk import Chunk

#: Above this many photos the quick alignment is recommended first.
QUICK_FROM_PHOTOS = 250


@dataclass
class Choice:
    """One way to run a stage: a name, the settings it sets, and why."""

    key: str
    title: str
    settings: dict[str, object] = field(default_factory=dict)
    why: str = ""


def alignment_choices(chunk: Chunk) -> tuple[str, list[Choice]]:
    """(the recommended choice's key, the choices) for Align Photos."""
    n = chunk.photo_count
    quick = Choice(
        "quick",
        "Quick",
        {"mapper": "Global", "max_num_features": 4096, "accuracy": "High"},
        "Global method (GLOMAP) with 4096 key points per photo: all cameras solved at once. "
        "On 907 photos: 13 min instead of 54, more cameras aligned, cameras within 0.15% of "
        "the precise result; reprojection error 1.6 px instead of 1.1.",
    )
    precise = Choice(
        "precise",
        "Precise",
        {"mapper": "Incremental", "max_num_features": 8192, "accuracy": "High"},
        "Incremental method with 8192 key points: photos added one by one, the most robust "
        "and the lowest reprojection error; slow on big sets (its time grows almost with "
        "the square of the photos).",
    )
    if n > QUICK_FROM_PHOTOS:
        quick.why = (
            f"Recommended for {n} photos: look at the model in minutes, then decide. " + quick.why
        )
        return "quick", [quick, precise]
    precise.why = f"Recommended for {n} photos: it takes minutes here. " + precise.why
    return "precise", [precise, quick]
