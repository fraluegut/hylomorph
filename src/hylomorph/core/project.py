"""Project persistence: the .hyl manifest format and its data directory.

The format is described in docs/project-format.md. Every change to it
raises PROJECT_FORMAT_VERSION and adds a migration to MIGRATIONS, so a
project made by any release opens in every later one."""

from __future__ import annotations

import json
import re
import shutil
import tempfile
import time
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from hylomorph.core.chunk import Chunk
from hylomorph.core.exceptions import ProjectError
from hylomorph.core.history import History

#: 1: absolute paths. 2: paths inside the data folder written as
#: "@data/…" (DATA_TOKEN), so the project can be moved or copied.
PROJECT_FORMAT_VERSION = 2
DATA_TOKEN = "@data"
#: The state saved every few minutes, for a crash (see save_recovery).
RECOVERY_FILE = "recovery.json"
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


def _migrate_1(raw: dict) -> dict:
    """1 -> 2: nothing to rewrite (absolute paths stay valid where they
    are); the project is written with "@data/…" paths on its next save."""
    return raw


#: version -> the function that takes a raw manifest of that version to
#: the next one. Never edited once released: a new change adds a step.
MIGRATIONS: dict[int, Callable[[dict], dict]] = {1: _migrate_1}


def migrate(raw: dict) -> dict:
    """A raw manifest of any older version brought to the current one."""
    version = int(raw.get("format_version", 1))
    while version < PROJECT_FORMAT_VERSION:
        raw = MIGRATIONS[version](dict(raw))
        version += 1
        raw["format_version"] = version
    return raw


def _walk(value: Any, convert: Callable[[str], str]) -> Any:
    if isinstance(value, str):
        return convert(value)
    if isinstance(value, dict):
        return {k: _walk(v, convert) for k, v in value.items()}
    if isinstance(value, list):
        return [_walk(v, convert) for v in value]
    return value


def portable(state: Any, data_dir: Path) -> Any:
    """Paths inside `data_dir` written as "@data/…" with forward slashes,
    whatever the system: the project can then move to another folder,
    drive or machine."""
    root = str(data_dir).rstrip("/\\")
    n = len(root)

    def convert(text: str) -> str:
        if text == root:
            return DATA_TOKEN
        if text.startswith(root) and text[n : n + 1] in ("/", "\\"):
            return DATA_TOKEN + "/" + text[n + 1 :].replace("\\", "/")
        return text

    return _walk(state, convert)


def local(state: Any, data_dir: Path, folder_name: str | None = None) -> Any:
    """The reverse of portable(): "@data/…" made a path under `data_dir`.
    With `folder_name` (the data folder's name), absolute paths into a
    folder of that name somewhere else (a format-1 project moved or
    copied) are pointed at `data_dir` too."""
    if folder_name:
        moved = re.compile(
            r"^(?:[A-Za-z]:)?[\\/].*?[\\/]" + re.escape(folder_name) + r"(?=$|[\\/])"
        )

    def convert(text: str) -> str:
        if text == DATA_TOKEN:
            return str(data_dir)
        if text.startswith(DATA_TOKEN + "/"):
            return str(data_dir.joinpath(*text[len(DATA_TOKEN) + 1 :].split("/")))
        if folder_name and not text.startswith(str(data_dir)):
            m = moved.match(text)
            if m:
                rest = [part for part in re.split(r"[\\/]", text[m.end() :]) if part]
                return str(data_dir.joinpath(*rest))
        return text

    return _walk(state, convert)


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
        except (json.JSONDecodeError, ValueError) as exc:
            raise ProjectError(f"Invalid project file {path}: {exc}") from exc
        if not isinstance(raw, dict):
            raise ProjectError(f"Invalid project file {path}: not a project")
        version = raw.get("format_version", 1)
        if not isinstance(version, int) or version > PROJECT_FORMAT_VERSION:
            # Never rewritten: the newer build that made it still opens it.
            raise ProjectError(
                f"Project was created with a newer Hylomorph version "
                f"(format {version}, this build supports {PROJECT_FORMAT_VERSION})"
            )
        data_dir = path.parent / f"{path.stem}_data"
        try:
            manifest = ProjectManifest.model_validate(local(migrate(raw), data_dir, data_dir.name))
        except ValueError as exc:
            raise ProjectError(f"Invalid project file {path}: {exc}") from exc
        project = cls(manifest, manifest_path=path)
        for chunk in manifest.chunks.values():
            chunk.migrate_legacy_paths(project.data_dir)
        if project.data_dir.is_dir():
            _repair_scratch_links(project.data_dir)
            _repair_moved_links(project.data_dir)
        saved = History.load(project.history_path)
        if saved is not None:
            saved.repoint(project.local)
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
        payload = self.portable(self.manifest.model_dump(mode="json"))
        payload["format_version"] = PROJECT_FORMAT_VERSION
        tmp_path = self.manifest_path.with_suffix(".hyl.tmp")
        tmp_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        tmp_path.replace(self.manifest_path)
        try:
            self.history.save(self.history_path, self.portable)
        except OSError:
            pass  # history is a convenience; never fail a save over it
        self.discard_recovery()
        self.dirty = False

    # -- paths that travel with the project -----------------------------------

    def portable(self, state: Any) -> Any:
        """`state` with the paths inside the data folder as "@data/…"."""
        return portable(state, self.data_dir) if self.manifest_path is not None else state

    def local(self, state: Any) -> Any:
        """`state` with "@data/…" paths (and a moved project's old ones)
        pointing into this project's data folder."""
        if self.manifest_path is None:
            return state
        return local(state, self.data_dir, self.data_dir.name)

    # -- crash recovery ------------------------------------------------------

    @property
    def recovery_path(self) -> Path:
        return self.data_dir / RECOVERY_FILE

    def save_recovery(self) -> bool:
        """The current state, unsaved changes included, to the recovery
        file (never the project file). Only for a project with a path:
        True when written."""
        if self.manifest_path is None or not self.data_dir.is_dir():
            return False
        payload = {"saved": time.time(), "state": self.portable(self.snapshot())}
        tmp = self.recovery_path.with_suffix(".tmp")
        try:
            tmp.write_text(json.dumps(payload), encoding="utf-8")
            tmp.replace(self.recovery_path)
        except OSError:
            return False
        return True

    def recovery(self) -> tuple[float, dict] | None:
        """(when, state) of changes saved for recovery and never saved to
        the project: what a crash left. None when there are none."""
        if self.manifest_path is None:
            return None
        try:
            data = json.loads(self.recovery_path.read_text(encoding="utf-8"))
            return float(data["saved"]), self.local(migrate(dict(data["state"])))
        except (OSError, ValueError, KeyError, TypeError):
            return None

    def discard_recovery(self) -> None:
        if self.manifest_path is not None:
            self.recovery_path.unlink(missing_ok=True)

    @property
    def has_unsaved_changes(self) -> bool:
        """Changes the user would lose: an untouched new project has none."""
        if not self.dirty:
            return False
        return self.manifest_path is not None or self.history.can_undo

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


def _repair_moved_links(data_dir: Path) -> int:
    """Broken symlinks into a folder named like `data_dir` elsewhere (the
    project was moved or copied: photos gathered for COLMAP, video
    frames…) are pointed at the same place in `data_dir`."""
    name = data_dir.name
    repaired = 0
    for link in data_dir.rglob("*"):
        if not link.is_symlink() or link.exists():
            continue
        target = str(link.readlink()).removeprefix("\\\\?\\")
        parts = re.split(r"[\\/]", target)
        if name not in parts:
            continue
        rest = parts[len(parts) - 1 - parts[::-1].index(name) + 1 :]
        fixed = data_dir.joinpath(*[p for p in rest if p])
        if rest and fixed.exists():
            link.unlink()
            link.symlink_to(fixed)
            repaired += 1
    return repaired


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
