"""A chunk is one independent reconstruction within a project."""

from __future__ import annotations

from enum import Enum
from pathlib import Path
from uuid import uuid4

from pydantic import BaseModel, Field

from hylomorph.core.exceptions import ImageImportError
from hylomorph.core.image import Image


class SparseCloudStatus(str, Enum):
    NOT_BUILT = "not_built"
    BUILDING = "building"
    BUILT = "built"
    FAILED = "failed"


class Chunk(BaseModel):
    """An independent reconstruction unit (set of photos + derived data)."""

    id: str = Field(default_factory=lambda: uuid4().hex[:8])
    name: str = "Chunk 1"
    images: dict[str, Image] = Field(default_factory=dict)
    sparse_cloud_status: SparseCloudStatus = SparseCloudStatus.NOT_BUILT
    sparse_point_count: int = 0
    camera_count_aligned: int = 0
    mean_reprojection_error: float = 0.0
    mean_track_length: float = 0.0

    def add_photos(self, paths: list[Path]) -> list[Image]:
        """Import photographs into this chunk, reading EXIF metadata."""
        added: list[Image] = []
        errors: list[str] = []
        for path in paths:
            try:
                image_id = uuid4().hex[:8]
                image = Image.from_file(path, image_id)
                self.images[image.id] = image
                added.append(image)
            except ImageImportError as exc:
                errors.append(str(exc))
        if errors and not added:
            raise ImageImportError("; ".join(errors))
        return added

    def remove_image(self, image_id: str) -> None:
        self.images.pop(image_id, None)

    @property
    def photo_count(self) -> int:
        return len(self.images)
