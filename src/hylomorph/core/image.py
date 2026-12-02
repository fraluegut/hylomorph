"""Photograph entities and EXIF metadata extraction."""

from __future__ import annotations

from enum import Enum
from pathlib import Path
from typing import Any

import exifread
from pydantic import BaseModel, Field

from hylomorph.core.exceptions import ImageImportError

SUPPORTED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp", ".webp"}


class AlignmentStatus(str, Enum):
    PENDING = "pending"
    ALIGNED = "aligned"
    FAILED = "failed"


class ExifData(BaseModel):
    camera_make: str | None = None
    camera_model: str | None = None
    focal_length_mm: float | None = None
    focal_length_35mm: float | None = None
    exposure_time: str | None = None
    f_number: float | None = None
    iso: int | None = None
    width: int | None = None
    height: int | None = None
    gps_latitude: float | None = None
    gps_longitude: float | None = None
    gps_altitude: float | None = None
    datetime_original: str | None = None


class Image(BaseModel):
    """A single source photograph belonging to a chunk."""

    id: str
    path: Path
    width: int = 0
    height: int = 0
    exif: ExifData = Field(default_factory=ExifData)
    alignment_status: AlignmentStatus = AlignmentStatus.PENDING
    feature_count: int = 0

    model_config = {"arbitrary_types_allowed": True}

    @property
    def name(self) -> str:
        return self.path.stem

    @classmethod
    def from_file(cls, path: Path, image_id: str) -> Image:
        if not path.exists():
            raise ImageImportError(f"Image not found: {path}")
        if path.suffix.lower() not in SUPPORTED_EXTENSIONS:
            raise ImageImportError(f"Unsupported image format: {path.suffix}")

        exif = _read_exif(path)
        width = exif.width or 0
        height = exif.height or 0
        if width == 0 or height == 0:
            width, height = _read_dimensions_fallback(path)

        return cls(id=image_id, path=path, width=width, height=height, exif=exif)


def _ratio_to_float(value: Any) -> float | None:
    try:
        ratio = value.values[0]
        return float(ratio.num) / float(ratio.den) if ratio.den else None
    except (AttributeError, IndexError, ZeroDivisionError, TypeError):
        return None


def _gps_to_decimal(dms_tag: Any, ref_tag: Any) -> float | None:
    try:
        parts = dms_tag.values
        degrees = float(parts[0].num) / float(parts[0].den)
        minutes = float(parts[1].num) / float(parts[1].den)
        seconds = float(parts[2].num) / float(parts[2].den)
        decimal = degrees + minutes / 60 + seconds / 3600
        ref = str(ref_tag)
        if ref in ("S", "W"):
            decimal = -decimal
        return decimal
    except (AttributeError, IndexError, ZeroDivisionError, TypeError):
        return None


def _read_exif(path: Path) -> ExifData:
    with path.open("rb") as handle:
        tags = exifread.process_file(handle, details=False)

    width = tags.get("EXIF ExifImageWidth")
    height = tags.get("EXIF ExifImageLength")
    lat = tags.get("GPS GPSLatitude")
    lat_ref = tags.get("GPS GPSLatitudeRef")
    lon = tags.get("GPS GPSLongitude")
    lon_ref = tags.get("GPS GPSLongitudeRef")
    alt = tags.get("GPS GPSAltitude")

    return ExifData(
        camera_make=str(tags["Image Make"]).strip() if "Image Make" in tags else None,
        camera_model=str(tags["Image Model"]).strip() if "Image Model" in tags else None,
        focal_length_mm=_ratio_to_float(tags.get("EXIF FocalLength")),
        focal_length_35mm=_ratio_to_float(tags.get("EXIF FocalLengthIn35mmFilm"))
        or _int_or_none(tags.get("EXIF FocalLengthIn35mmFilm")),
        exposure_time=str(tags["EXIF ExposureTime"]) if "EXIF ExposureTime" in tags else None,
        f_number=_ratio_to_float(tags.get("EXIF FNumber")),
        iso=_int_or_none(tags.get("EXIF ISOSpeedRatings")),
        width=int(str(width)) if width else None,
        height=int(str(height)) if height else None,
        gps_latitude=_gps_to_decimal(lat, lat_ref) if lat and lat_ref else None,
        gps_longitude=_gps_to_decimal(lon, lon_ref) if lon and lon_ref else None,
        gps_altitude=_ratio_to_float(alt),
        datetime_original=str(tags["EXIF DateTimeOriginal"])
        if "EXIF DateTimeOriginal" in tags
        else None,
    )


def _int_or_none(value: Any) -> int | None:
    try:
        return int(str(value))
    except (TypeError, ValueError):
        return None


def _read_dimensions_fallback(path: Path) -> tuple[int, int]:
    """Read pixel dimensions via Qt when EXIF does not carry them."""
    from PySide6.QtGui import QImageReader

    reader = QImageReader(str(path))
    size = reader.size()
    if size.isValid():
        return size.width(), size.height()
    return 0, 0
