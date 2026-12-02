"""Project persistence: the .hyl manifest format and its data directory."""

from __future__ import annotations

import json
import tempfile
from datetime import UTC, datetime
from pathlib import Path

from pydantic import BaseModel, Field

from hylomorph.core.chunk import Chunk
from hylomorph.core.exceptions import ProjectError

PROJECT_FORMAT_VERSION = 1
DATA_SUBDIRS = (
    "images",
    "cameras",
    "database",
    "sparse",
    "dense",
    "meshes",
    "textures",
    "depth_maps",
    "masks",
    "materials",
    "simulations",
    "cache",
    "logs",
)


class ProjectManifest(BaseModel):
    """The serializable contents of a .hyl file."""

    format_version: int = PROJECT_FORMAT_VERSION
    name: str = "Untitled Project"
    created_at: str = Field(default_factory=lambda: datetime.now(UTC).isoformat())
    modified_at: str = Field(default_factory=lambda: datetime.now(UTC).isoformat())
    chunks: dict[str, Chunk] = Field(default_factory=dict)
    active_chunk_id: str | None = None


class Project:
    """Represents an open Hylomorph project backed by a .hyl manifest file."""

    def __init__(self, manifest: ProjectManifest, manifest_path: Path | None = None) -> None:
        self.manifest = manifest
        self.manifest_path = manifest_path
        self.dirty = False
        self._scratch_dir: Path | None = None

    # -- construction -----------------------------------------------------

    @classmethod
    def new(cls, name: str = "Untitled Project") -> Project:
        manifest = ProjectManifest(name=name)
        chunk = Chunk(name="Chunk 1")
        manifest.chunks[chunk.id] = chunk
        manifest.active_chunk_id = chunk.id
        project = cls(manifest)
        project.dirty = True
        return project

    @classmethod
    def open(cls, path: Path) -> Project:
        if not path.exists():
            raise ProjectError(f"Project file not found: {path}")
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
            manifest = ProjectManifest.model_validate(raw)
        except (json.JSONDecodeError, ValueError) as exc:
            raise ProjectError(f"Invalid project file {path}: {exc}") from exc
        if manifest.format_version > PROJECT_FORMAT_VERSION:
            raise ProjectError(
                f"Project was created with a newer Hylomorph version "
                f"(format {manifest.format_version}, this build supports {PROJECT_FORMAT_VERSION})"
            )
        return cls(manifest, manifest_path=path)

    # -- persistence --------------------------------------------------------

    def save_as(self, path: Path) -> None:
        self.manifest_path = path
        self.save()

    def save(self) -> None:
        if self.manifest_path is None:
            raise ProjectError("Project has no path yet; use save_as()")
        self.manifest.modified_at = datetime.now(UTC).isoformat()
        self.data_dir.mkdir(parents=True, exist_ok=True)
        for sub in DATA_SUBDIRS:
            (self.data_dir / sub).mkdir(exist_ok=True)
        payload = self.manifest.model_dump(mode="json")
        tmp_path = self.manifest_path.with_suffix(".hyl.tmp")
        tmp_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        tmp_path.replace(self.manifest_path)
        self.dirty = False

    @property
    def data_dir(self) -> Path:
        if self.manifest_path is None:
            raise ProjectError("Project has no path yet; use save_as()")
        return self.manifest_path.parent / f"{self.manifest_path.stem}_data"

    @property
    def processing_dir(self) -> Path:
        """Scratch space for engine runs (COLMAP databases, sparse/dense output).

        Uses the saved project's data directory once it has a path; before
        the first save, reconstruction can still run against a process-local
        temp directory so the user isn't forced to save before trying
        Workflow > Align Photos.
        """
        if self.manifest_path is not None:
            return self.data_dir
        if self._scratch_dir is None:
            self._scratch_dir = Path(tempfile.mkdtemp(prefix="hylomorph_"))
        return self._scratch_dir

    @property
    def name(self) -> str:
        return self.manifest.name

    @property
    def active_chunk(self) -> Chunk | None:
        if self.manifest.active_chunk_id is None:
            return None
        return self.manifest.chunks.get(self.manifest.active_chunk_id)

    def mark_dirty(self) -> None:
        self.dirty = True
