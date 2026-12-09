"""The most recently opened or saved projects, kept in the user's settings."""

from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import QSettings

MAX_RECENT = 4
_KEY = "projects/recent"


def _settings() -> QSettings:
    return QSettings("Hylomorph", "Hylomorph Studio")


def _store(paths: list[Path]) -> None:
    _settings().setValue(_KEY, [str(p) for p in paths[:MAX_RECENT]])


def load() -> list[Path]:
    """Newest first; projects whose file no longer exists are dropped."""
    raw = _settings().value(_KEY, [])
    if isinstance(raw, str):  # QSettings returns a lone string for one-item lists
        raw = [raw]
    paths = [Path(p) for p in (raw or []) if p]  # type: ignore[attr-defined]
    existing = [p for p in paths if p.is_file()]
    if len(existing) != len(paths):
        _store(existing)
    return existing[:MAX_RECENT]


def remember(path: Path) -> None:
    path = path.resolve()
    _store([path] + [p for p in load() if p != path])


def forget(path: Path) -> None:
    path = path.resolve()
    _store([p for p in load() if p != path])


def clear() -> None:
    _store([])
