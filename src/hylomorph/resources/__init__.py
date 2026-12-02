"""Bundled non-code resources (sample photo sets, icons)."""

from __future__ import annotations

from pathlib import Path

RESOURCES_DIR = Path(__file__).parent
SAMPLE_PHOTOS_DIR = RESOURCES_DIR / "sample_photos"


def sample_photo_paths() -> list[Path]:
    """Paths to the bundled South Building demo images, if present."""
    if not SAMPLE_PHOTOS_DIR.is_dir():
        return []
    return sorted(SAMPLE_PHOTOS_DIR.glob("*.JPG"))
