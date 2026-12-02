"""A chunk is one independent reconstruction within a project."""

from __future__ import annotations

from enum import Enum
from pathlib import Path
from uuid import uuid4

from pydantic import BaseModel, Field

from hylomorph.core.exceptions import ImageImportError
from hylomorph.core.image import Image


class ReconstructionStatus(str, Enum):
    """Shared status for each pipeline stage (sparse cloud, dense cloud, mesh)."""

    NOT_BUILT = "not_built"
    BUILDING = "building"
    BUILT = "built"
    FAILED = "failed"


# Kept as an alias: existing saved projects and any external code may still
# reference the original, sparse-cloud-specific name.
SparseCloudStatus = ReconstructionStatus


class Chunk(BaseModel):
    """An independent reconstruction unit (set of photos + derived data)."""

    id: str = Field(default_factory=lambda: uuid4().hex[:8])
    name: str = "Chunk 1"
    images: dict[str, Image] = Field(default_factory=dict)

    sparse_cloud_status: ReconstructionStatus = ReconstructionStatus.NOT_BUILT
    sparse_point_count: int = 0
    camera_count_aligned: int = 0
    mean_reprojection_error: float = 0.0
    mean_track_length: float = 0.0

    dense_cloud_status: ReconstructionStatus = ReconstructionStatus.NOT_BUILT
    dense_point_count: int = 0

    mesh_status: ReconstructionStatus = ReconstructionStatus.NOT_BUILT
    mesh_vertex_count: int = 0
    mesh_face_count: int = 0
    mesh_path: str | None = None

    texture_status: ReconstructionStatus = ReconstructionStatus.NOT_BUILT
    texture_size: int = 0
    #: Folder with model.obj / model.mtl / texture.png / viewport.npz.
    texture_dir: str | None = None

    #: Which reconstructed axis points "up" in the real world — COLMAP has
    #: no notion of this, so the viewport's ground grid and numpad views
    #: (which assume +Z is up) are wrong until the user sets it via
    #: Tools > Define Ground Plane. One of +X, -X, +Y, -Y, +Z, -Z.
    up_axis: str = "+Z"

    #: Object orientation set with the viewport's gimbal (like Metashape's
    #: Rotate Object): display = model_rotation @ model + model_translation,
    #: where model space is the reconstruction after `up_axis`, centered on
    #: the aligned cameras' centroid. Identity until the user rotates it.
    model_rotation: list[list[float]] = Field(default_factory=lambda: [[1.0, 0, 0], [0, 1.0, 0], [0, 0, 1.0]])
    model_translation: list[float] = Field(default_factory=lambda: [0.0, 0.0, 0.0])

    #: Region of interest: a rectangular box aligned with the ground grid,
    #: in display space (after the object transform), like Metashape's
    #: region. The gimbal turns only the object inside it. Corners resize
    #: it (opposite corner fixed), the center handle moves it. Clips what
    #: the viewport shows; None means no clipping. Does not yet affect
    #: align/dense/mesh.
    region_center: list[float] | None = None
    region_size: list[float] | None = None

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
