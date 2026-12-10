"""Undo / redo for a project.

Every change worth going back to (importing photos, each processing
stage, deleting points, moving the region, creating a reduced photo
copy…) commits a snapshot of the project manifest. Processing results
are never overwritten — each run writes a new versioned folder and the
manifest only points at it — so restoring a snapshot is enough to go
back to an earlier result, and redo brings the newer one back.

The history is saved next to the project (`<project>_data/history.json`)
so it survives closing the app.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

MAX_STATES = 200
#: Consecutive commits with the same label within this many seconds are
#: merged (dragging the region box several times is one step, not ten).
COALESCE_SECONDS = 2.0


@dataclass
class HistoryEntry:
    label: str
    state: dict[str, Any]
    timestamp: float


class History:
    def __init__(self) -> None:
        self._entries: list[HistoryEntry] = []
        self._index = -1

    # -- recording ---------------------------------------------------------

    def reset(self, label: str, state: dict[str, Any]) -> None:
        self._entries = [HistoryEntry(label, state, time.time())]
        self._index = 0

    def commit(self, label: str, state: dict[str, Any]) -> None:
        if self._index >= 0 and self._entries[self._index].state == state:
            return  # nothing actually changed
        del self._entries[self._index + 1 :]  # a new change discards redo
        now = time.time()
        top = self._entries[-1] if self._entries else None
        if (
            top is not None
            and self._index > 0
            and top.label == label
            and now - top.timestamp < COALESCE_SECONDS
        ):
            top.state, top.timestamp = state, now
            return
        self._entries.append(HistoryEntry(label, state, now))
        if len(self._entries) > MAX_STATES:
            del self._entries[0]
        self._index = len(self._entries) - 1

    # -- navigation --------------------------------------------------------

    @property
    def can_undo(self) -> bool:
        return self._index > 0

    @property
    def can_redo(self) -> bool:
        return 0 <= self._index < len(self._entries) - 1

    @property
    def undo_label(self) -> str | None:
        return self._entries[self._index].label if self.can_undo else None

    @property
    def redo_label(self) -> str | None:
        return self._entries[self._index + 1].label if self.can_redo else None

    def current(self) -> dict[str, Any] | None:
        return self._entries[self._index].state if self._index >= 0 else None

    def undo(self) -> dict[str, Any] | None:
        if not self.can_undo:
            return None
        self._index -= 1
        return self._entries[self._index].state

    def redo(self) -> dict[str, Any] | None:
        if not self.can_redo:
            return None
        self._index += 1
        return self._entries[self._index].state

    def entries(self) -> list[tuple[str, float, bool]]:
        """(label, timestamp, is_current) oldest first."""
        return [(e.label, e.timestamp, i == self._index) for i, e in enumerate(self._entries)]

    def jump(self, index: int) -> dict[str, Any] | None:
        if not 0 <= index < len(self._entries):
            return None
        self._index = index
        return self._entries[index].state

    def all_states(self) -> list[dict[str, Any]]:
        return [e.state for e in self._entries]

    def keep_only_current(self) -> None:
        if self._index < 0:
            return
        current = self._entries[self._index]
        current.label = "Current state"
        self._entries = [current]
        self._index = 0

    def repoint(self, convert) -> None:
        """Rewrite every stored state (e.g. after results moved folder)."""
        for entry in self._entries:
            entry.state = convert(entry.state)

    # -- persistence -------------------------------------------------------

    def save(self, path: Path, convert=None) -> None:
        """`convert`: applied to each state as it is written (the
        project's paths made portable)."""
        convert = convert or (lambda state: state)
        payload = {
            "index": self._index,
            "entries": [
                {"label": e.label, "timestamp": e.timestamp, "state": convert(e.state)}
                for e in self._entries
            ],
        }
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(payload), encoding="utf-8")
        tmp.replace(path)

    @classmethod
    def load(cls, path: Path) -> History | None:
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
            history = cls()
            history._entries = [
                HistoryEntry(e["label"], e["state"], float(e["timestamp"]))
                for e in payload["entries"]
            ]
            history._index = int(payload["index"])
        except (OSError, ValueError, KeyError, TypeError):
            return None
        if not history._entries or not 0 <= history._index < len(history._entries):
            return None
        return history
