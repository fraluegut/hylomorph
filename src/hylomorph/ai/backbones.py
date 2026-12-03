"""The two pretrained vision models, loaded once and kept on the GPU.

- DINOv2 (Meta, Apache-2.0) describes every 14x14 pixel patch of a photo
  with a vector; patches of the same material (grain of wood, rust,
  sand) get similar vectors even across lighting and viewpoint.
- SigLIP 2 (Google, Apache-2.0, so400m) puts images and text in one space, so a
  crop can be compared with "rusty metal" or "weathered wood" without
  any training: used to name what DINOv2 groups together.

Weights download from Hugging Face on first use (~350 MB + ~4.5 GB) into
the usual cache (~/.cache/huggingface) and work offline afterwards.
"""

from __future__ import annotations

import functools

import numpy as np

DINO_MODEL = "facebook/dinov2-base"
SIGLIP_MODEL = "google/siglip2-so400m-patch16-384"
PATCH = 14
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def _dtype():
    import torch

    return torch.float16 if torch.cuda.is_available() else torch.float32


@functools.cache
def dino():
    from transformers import AutoModel

    from hylomorph.ai import device

    return AutoModel.from_pretrained(DINO_MODEL, dtype=_dtype()).to(device()).eval()


@functools.cache
def siglip():
    from transformers import AutoModel, AutoProcessor

    from hylomorph.ai import device

    model = AutoModel.from_pretrained(SIGLIP_MODEL, dtype=_dtype()).to(device()).eval()
    return model, AutoProcessor.from_pretrained(SIGLIP_MODEL)


def patch_features(rgb: np.ndarray):
    """(H, W, 3) uint8 photo, H and W multiples of PATCH -> (C, H/14, W/14)
    tensor of patch features on the model's device (float32)."""
    import torch

    model = dino()
    x = (rgb.astype(np.float32) / 255.0 - IMAGENET_MEAN) / IMAGENET_STD
    tensor = torch.from_numpy(x.transpose(2, 0, 1)[None]).to(model.device, _dtype())
    with torch.no_grad():
        tokens = model(pixel_values=tensor).last_hidden_state[0, 1:]  # drop CLS
    h, w = rgb.shape[0] // PATCH, rgb.shape[1] // PATCH
    return tokens.float().T.reshape(-1, h, w)


def _unit(t):
    return t / t.norm(dim=-1, keepdim=True).clamp_min(1e-6)


def text_embeddings(texts: list[str]):
    import torch

    model, processor = siglip()
    inputs = processor(text=texts, padding="max_length", return_tensors="pt")
    with torch.no_grad():
        out = model.get_text_features(**{k: v.to(model.device) for k, v in inputs.items()})
    out = getattr(out, "pooler_output", out)
    return _unit(out.float())


def image_embeddings(crops: list[np.ndarray], batch: int = 64):
    import torch

    model, processor = siglip()
    chunks = []
    for start in range(0, len(crops), batch):
        inputs = processor(images=crops[start : start + batch], return_tensors="pt")
        pixels = inputs["pixel_values"].to(model.device, _dtype())
        with torch.no_grad():
            out = model.get_image_features(pixel_values=pixels)
        chunks.append(_unit(getattr(out, "pooler_output", out).float()))
    return torch.cat(chunks)


def logit_scale() -> tuple[float, float]:
    model, _ = siglip()
    return float(model.logit_scale.detach().exp()), float(model.logit_bias.detach())
