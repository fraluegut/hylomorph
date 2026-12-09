"""SAM 2.1 (Meta, Apache-2.0): every object of an image as a mask, from a
grid of point prompts (the automatic mask generator), kept on the GPU.

Weights (~900 MB, the large model) download from Hugging Face on first use.
"""

from __future__ import annotations

import functools

import numpy as np

MODEL = "facebook/sam2.1-hiera-large"
POINTS_PER_BATCH = 128


@functools.cache
def generator():
    from transformers import pipeline

    from hylomorph.ai import device

    return pipeline("mask-generation", model=MODEL, device=0 if device() == "cuda" else -1)


def generate(
    image, pred_iou: float = 0.82, stability: float = 0.9
) -> list[tuple[np.ndarray, float]]:
    """(mask (h, w) bool, predicted quality) of each object of a PIL image."""
    out = generator()(
        image,
        points_per_batch=POINTS_PER_BATCH,
        pred_iou_thresh=pred_iou,
        stability_score_thresh=stability,
    )
    return [
        (np.asarray(m, bool), float(s)) for m, s in zip(out["masks"], out["scores"], strict=True)
    ]
