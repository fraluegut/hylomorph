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


ORIGINAL_PHOTO_SET = "original"


def staged_names(chunk: Chunk) -> dict[str, str]:
    """Image id -> file name used inside processing folders.

    COLMAP needs every photo in one folder, so two photos with the same
    file name from different folders (DSC_0001.JPG from two cameras or
    two days) would collide; those get their image id as a prefix.
    """
    counts: dict[str, int] = {}
    for image in chunk.images.values():
        counts[image.path.name] = counts.get(image.path.name, 0) + 1
    return {
        image.id: image.path.name if counts[image.path.name] == 1 else f"{image.id}_{image.path.name}"
        for image in chunk.images.values()
    }


class PhotoSet(BaseModel):
    """A reduced / recompressed copy of the chunk's photos. The originals
    are never modified: a photo set is a separate folder of copies (same
    EXIF), and the chunk can switch between sets at any time."""

    id: str
    label: str
    #: Longest side in pixels; -1 keeps the original resolution.
    max_size: int = -1
    jpeg_quality: int = 95
    directory: str
    total_bytes: int = 0
    #: Image id -> file name inside `directory`.
    files: dict[str, str] = Field(default_factory=dict)


class Chunk(BaseModel):
    """An independent reconstruction unit (set of photos + derived data).

    Every processing result lives in its own versioned folder and is
    referenced here by path, so undo/redo only has to restore this model:
    older results are never overwritten.
    """

    id: str = Field(default_factory=lambda: uuid4().hex[:8])
    name: str = "Chunk 1"
    images: dict[str, Image] = Field(default_factory=dict)

    sparse_cloud_status: ReconstructionStatus = ReconstructionStatus.NOT_BUILT
    sparse_point_count: int = 0
    camera_count_aligned: int = 0
    mean_reprojection_error: float = 0.0
    mean_track_length: float = 0.0

    #: Photo set to use for the next alignment ("original" or a PhotoSet id).
    active_photo_set: str = ORIGINAL_PHOTO_SET
    photo_sets: dict[str, PhotoSet] = Field(default_factory=dict)

    #: Current alignment: its workspace (database, models), the COLMAP
    #: model in use, the folder of photos it was computed from, and which
    #: photo set those are.
    alignment_dir: str | None = None
    sparse_model_dir: str | None = None
    alignment_image_dir: str | None = None
    alignment_photo_set: str = ORIGINAL_PHOTO_SET

    dense_cloud_status: ReconstructionStatus = ReconstructionStatus.NOT_BUILT
    dense_point_count: int = 0
    #: Dense workspace (undistorted photos) and the cloud file in use.
    dense_dir: str | None = None
    dense_cloud_path: str | None = None
    dense_quality: str | None = None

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
    #: Height of the ground grid in display space (z, after the up axis
    #: and model transform). Dragged in the viewport to sit under the model.
    ground_level: float = 0.0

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

    def migrate_legacy_paths(self, processing_dir: Path) -> None:
        """Projects from before versioned results kept everything in
        sparse/<chunk id>/ (database, images, sparse/0, dense/)."""
        legacy = processing_dir / "sparse" / self.id
        if self.alignment_dir is None and self.sparse_cloud_status == ReconstructionStatus.BUILT:
            models = sorted(p for p in (legacy / "sparse").glob("*") if p.is_dir())
            if models:
                self.alignment_dir = str(legacy)
                self.sparse_model_dir = str(models[0])
                self.alignment_image_dir = str(legacy / "images")
        if (
            self.dense_cloud_path is None
            and self.dense_cloud_status == ReconstructionStatus.BUILT
            and (legacy / "dense" / "fused.ply").is_file()
        ):
            self.dense_dir = str(legacy / "dense")
            self.dense_cloud_path = str(legacy / "dense" / "fused.ply")
