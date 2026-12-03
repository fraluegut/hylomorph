"""Opening a project off the GUI thread.

Reading the manifest is instant, but loading the alignment and the dense
cloud (millions of points) and decoding the photo previews the first time
took tens of seconds with a frozen window. This runs all of it as a stage
behind the progress dialog; the GUI thread then only draws.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

from hylomorph.core.chunk import ReconstructionStatus
from hylomorph.core.project import Project
from hylomorph.engines import estimates
from hylomorph.engines.cancel import CancelToken, check
from hylomorph.engines.colmap import mvs, sfm
from hylomorph.ui import thumbnails


@dataclass
class OpenedProject:
    project: Project
    #: Loaded results keyed like MainWindow's result cache: (kind, path).
    results: dict[tuple, object] = field(default_factory=dict)


def estimate_seconds(path: Path) -> float | None:
    """Model seconds to open `path`, from a quick read of its manifest."""
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
        chunks = list(raw.get("chunks", {}).values())
    except (OSError, ValueError, AttributeError):
        return None
    decode = cached = points = 0
    for chunk in chunks:
        for image in chunk.get("images", {}).values():
            photo = Path(image.get("path", ""))
            if not photo.is_absolute():
                photo = Path.cwd() / photo
            if thumbnails.on_disk(photo):
                cached += 1
            else:
                decode += 1
        if chunk.get("sparse_cloud_status") == "built":
            points += int(chunk.get("sparse_point_count") or 0)
        if chunk.get("dense_cloud_status") == "built":
            points += int(chunk.get("dense_point_count") or 0)
    return estimates.open_seconds(decode, cached, points)


def open_project(
    path: Path,
    progress: Callable[[str], None],
    cancel_token: CancelToken | None = None,
) -> OpenedProject:
    progress(f"Reading {path.name}…")
    project = Project.open(path)
    opened = OpenedProject(project)
    chunks = list(project.manifest.chunks.values())

    for chunk in chunks:
        check(cancel_token)
        model_dir = (
            chunk.sparse_model_dir
            if chunk.sparse_cloud_status == ReconstructionStatus.BUILT
            else None
        )
        if model_dir and Path(model_dir).exists():
            progress(f"{chunk.name}: loading the alignment (tie points and cameras)…")
            loaded = sfm.load_alignment(Path(model_dir))
            if loaded is not None:
                opened.results[("sparse", model_dir)] = loaded
                progress(f"{chunk.name}: {len(loaded[0]):,} tie points, {len(loaded[1])} cameras")
        check(cancel_token)
        dense_path = (
            chunk.dense_cloud_path
            if chunk.dense_cloud_status == ReconstructionStatus.BUILT
            else None
        )
        if dense_path and Path(dense_path).exists():
            progress(f"{chunk.name}: loading the dense cloud ({chunk.dense_point_count:,} points)…")
            cloud = mvs.load_dense_cloud(Path(dense_path))
            if cloud is not None:
                opened.results[("dense", dense_path)] = cloud

    photos = [image.path for chunk in chunks for image in chunk.images.values()]
    if photos:
        progress(f"Loading photo previews: 0/{len(photos)} photos…")
        thumbnails.prefetch(
            photos,
            progress=progress,
            cancel=(lambda: cancel_token.cancelled) if cancel_token is not None else None,
        )
    check(cancel_token)
    progress("Drawing…")
    return opened
