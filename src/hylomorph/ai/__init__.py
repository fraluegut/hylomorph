"""Optional AI models (the `ai` extra: PyTorch + transformers).

Everything here is imported lazily so the app starts and works without
PyTorch; the menu entries that need it say what to install instead.
"""

from __future__ import annotations

from importlib.util import find_spec


def is_available() -> bool:
    return find_spec("torch") is not None and find_spec("transformers") is not None


def missing_reason() -> str:
    return "Needs the AI extra: uv sync --extra ai (PyTorch + transformers, ~3 GB)"


def device() -> str:
    import torch

    return "cuda" if torch.cuda.is_available() else "cpu"
