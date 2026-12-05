"""Find and delete processing results that no project state points at.

Each run writes a new versioned folder (align_*, dense_*, model_*.ply,
texture_*, photo copies…) and undo only moves the project's pointers, so
folders pile up. A folder is still needed while any undo/redo step
references it (or something inside it). Original photos are never
candidates: only these versioned outputs inside the project's data folder.
"""

from __future__ import annotations

import shutil
from pathlib import Path
from typing import Any

#: Versioned outputs, relative to the processing dir; parents first.
CANDIDATE_GLOBS = (
    "sparse/*/align_*",
    "sparse/*/align_*/dense_*",
    "sparse/*/align_*/sparse_edit_*",
    "sparse/*/align_*/dense_*/edit_*.ply",
    "sparse/*/align_*/dense_*/refine_*",
    "sparse/*/align_*/dense_*/precision_*.npz",
    "meshes/*/model_*.ply",
    "meshes/*/model_*_classes.npz",
    "textures/*/texture_*",
    "materials/*/mat_*",
    "materials/*/mat_*/labels_*.npz",
    "materials/*/mat_*/pbr_*",
    "masks/*/masks_*",
    "maps/*/dem_*",
    "maps/*/ortho_*",
    "maps/*/orthomosaics/*",
    "sparse/*/align_*/drawings/*",
    "photo_sets/*/*",
)


def _paths_in(value: Any, found: set[str]) -> None:
    if isinstance(value, str):
        if value.startswith("/"):
            found.add(value.rstrip("/"))
    elif isinstance(value, dict):
        for item in value.values():
            _paths_in(item, found)
    elif isinstance(value, list):
        for item in value:
            _paths_in(item, found)


def unreferenced(root: Path, states: list[dict[str, Any]]) -> list[Path]:
    references: set[str] = set()
    for state in states:
        _paths_in(state, references)
    chosen: list[Path] = []
    for pattern in CANDIDATE_GLOBS:
        for candidate in sorted(root.glob(pattern)):
            text = str(candidate)
            if any(text.startswith(str(parent) + "/") for parent in chosen):
                continue  # inside a folder that is going anyway
            if any(ref == text or ref.startswith(text + "/") for ref in references):
                continue
            chosen.append(candidate)
    return chosen


def size_of(path: Path) -> int:
    if path.is_file():
        return path.stat().st_size
    return sum(f.stat().st_size for f in path.rglob("*") if f.is_file() and not f.is_symlink())


def delete(paths: list[Path]) -> None:
    for path in paths:
        if path.is_dir() and not path.is_symlink():
            shutil.rmtree(path, ignore_errors=True)
        else:
            path.unlink(missing_ok=True)
