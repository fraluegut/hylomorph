"""Toolbar/menu icons: original line-art SVGs bundled under resources/icons."""

from __future__ import annotations

from functools import cache

from PySide6.QtGui import QIcon

from hylomorph.resources import RESOURCES_DIR

ICONS_DIR = RESOURCES_DIR / "icons"


@cache
def icon(name: str) -> QIcon:
    return QIcon(str(ICONS_DIR / f"{name}.svg"))
