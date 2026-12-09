"""Project persistence: the .hyl manifest format and its data directory."""

from __future__ import annotations

import json
import re
import shutil
import tempfile
from datetime import UTC, datetime
from pathlib import Path

from pydantic import BaseModel, Field

from hylomorph.core.chunk import Chunk
from hylomorph.core.exceptions import ProjectError
from hylomorph.core.history import History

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
        self.history = History()
        self.history.reset("Opened project", self.snapshot())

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
        project = cls(manifest, manifest_path=path)
        for chunk in manifest.chunks.values():
            chunk.migrate_legacy_paths(project.data_dir)
        if project.data_dir.is_dir():
            _repair_scratch_links(project.data_dir)
        saved = History.load(project.history_path)
        if saved is not None:
            project.history = saved
        else:
            project.history.reset("Opened project", project.snapshot())
        return project

    # -- persistence --------------------------------------------------------

    def save_as(self, path: Path) -> None:
        scratch = self._scratch_dir if self.manifest_path is None else None
        self.manifest_path = path
        if scratch is not None and scratch.exists() and any(scratch.iterdir()):
            self._adopt_scratch(scratch, self.data_dir)
        self.save()

    def _adopt_scratch(self, scratch: Path, data_dir: Path) -> None:
        """Results computed before the first save live in a temp folder:
        move them into the project's data folder and repoint every path
        (current state and undo history) at the new location."""
        data_dir.mkdir(parents=True, exist_ok=True)
        for child in scratch.iterdir():
            target = data_dir / child.name
            if target.exists():
                shutil.copytree(child, target, symlinks=True, dirs_exist_ok=True)
                shutil.rmtree(child, ignore_errors=True)
            else:
                shutil.move(str(child), str(target))
        old, new = str(scratch).rstrip("/"), str(data_dir).rstrip("/")

        def repoint(state: dict) -> dict:
            return json.loads(
                json.dumps(state).replace(json.dumps(old)[1:-1], json.dumps(new)[1:-1])
            )

        self.manifest = ProjectManifest.model_validate(
            repoint(self.manifest.model_dump(mode="json"))
        )
        self.history.repoint(repoint)
        _repoint_links(data_dir, old, new)
        self._scratch_dir = None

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
        try:
            self.history.save(self.history_path)
        except OSError:
            pass  # history is a convenience; never fail a save over it
        self.dirty = False

    @property
    def data_dir(self) -> Path:
        if self.manifest_path is None:
            raise ProjectError("Project has no path yet; use save_as()")
        return self.manifest_path.parent / f"{self.manifest_path.stem}_data"

    @property
    def history_path(self) -> Path:
        return self.data_dir / "history.json"

    # -- undo / redo -------------------------------------------------------

    def snapshot(self) -> dict:
        state = self.manifest.model_dump(mode="json")
        state.pop("created_at", None)
        state.pop("modified_at", None)
        return state

    def restore(self, state: dict) -> None:
        keep = {"created_at": self.manifest.created_at, "modified_at": self.manifest.modified_at}
        self.manifest = ProjectManifest.model_validate({**state, **keep})
        self.dirty = True

    def commit(self, label: str) -> None:
        """Record the current state as an undo step."""
        self.history.commit(label, self.snapshot())
        self.dirty = True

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


def _repoint_links(folder: Path, old: str, new: str) -> int:
    """Symlinks under `folder` pointing into `old` (photos gathered for
    COLMAP, video frames…) are pointed at the same place under `new`.
    Returns how many were changed."""
    changed = 0
    for link in folder.rglob("*"):
        if not link.is_symlink():
            continue
        target = str(link.readlink()).removeprefix("\\\\?\\")  # Windows' long-path form
        if target == old or target.startswith((old + "/", old + "\\")):
            link.unlink()
            link.symlink_to(new + target[len(old) :])
            changed += 1
    return changed


def _repair_scratch_links(data_dir: Path) -> int:
    """Broken symlinks into a scratch folder of an unsaved session
    (<temp>/hylomorph_XXXX/…), left by projects saved before their links
    were repointed, are pointed at the same place in `data_dir`."""
    prefix = str(Path(tempfile.gettempdir()) / "hylomorph_")
    data_dir = data_dir.resolve()
    repaired = 0
    for link in data_dir.rglob("*"):
        if not link.is_symlink() or link.exists():
            continue
        target = str(link.readlink()).removeprefix("\\\\?\\")  # Windows' long-path form
        if not target.startswith(prefix):
            continue
        # past the scratch folder's own name, whatever the separator
        parts = re.split(r"[\\/]", target[len(prefix) :], maxsplit=1)
        rest = parts[1] if len(parts) > 1 else ""
        fixed = data_dir / rest
        if rest and fixed.exists():
            link.unlink()
            link.symlink_to(fixed)
            repaired += 1
    return repaired
