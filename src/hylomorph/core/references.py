"""Reference saves: copies of the project's state to come back to.

Before each main stage, and when the user saves because memory is short,
the project's state (what the .hyl file holds) is written to
<project>_data/references/<time>_<label>.json. The project file itself is
not touched: a reference save never overwrites what the user saved.

The result folders a reference names stay on disk: Free Disk Space keeps
them. Only the last KEEP references are kept.
"""

from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass
from pathlib import Path

KEEP = 10
FOLDER = "references"


@dataclass(frozen=True)
class Reference:
    path: Path
    label: str
    saved: float  # epoch seconds

    @property
    def when(self) -> str:
        return time.strftime("%Y-%m-%d %H:%M", time.localtime(self.saved))


def folder(project) -> Path | None:
    """Where the project's references live; None before its first save."""
    if getattr(project, "manifest_path", None) is None:
        return None
    return project.data_dir / FOLDER


def save(project, label: str, keep: int = KEEP) -> Reference | None:
    """The project's current state as a reference (None if it has no path yet)."""
    root = folder(project)
    if root is None:
        return None
    root.mkdir(parents=True, exist_ok=True)
    now = time.time()
    slug = re.sub(r"[^A-Za-z0-9]+", "_", label).strip("_").lower()[:40] or "save"
    path = root / f"{time.strftime('%Y%m%d_%H%M%S', time.localtime(now))}_{slug}.json"
    payload = {"label": label, "saved": now, "state": project.portable(project.snapshot())}
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(payload), encoding="utf-8")
    tmp.replace(path)
    for old in listed(project)[keep:]:
        old.path.unlink(missing_ok=True)
    return Reference(path, label, now)


def listed(project) -> list[Reference]:
    """The project's references, newest first."""
    root = folder(project)
    if root is None or not root.is_dir():
        return []
    out = []
    for path in root.glob("*.json"):
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            out.append(Reference(path, str(data.get("label", path.stem)), float(data["saved"])))
        except (OSError, ValueError, KeyError, TypeError):
            continue
    return sorted(out, key=lambda r: -r.saved)


def state(reference: Reference, project=None) -> dict:
    """The reference's state; with `project`, its paths pointed into the
    project's data folder (wherever the project is now)."""
    saved = json.loads(reference.path.read_text(encoding="utf-8"))["state"]
    return project.local(saved) if project is not None else saved


def all_states(project) -> list[dict]:
    """Every reference's state (for Free Disk Space: what they name stays)."""
    out = []
    for ref in listed(project):
        try:
            out.append(state(ref, project))
        except (OSError, ValueError, KeyError):
            continue
    return out
