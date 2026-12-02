"""Application-wide preferences, backed by QSettings."""

from __future__ import annotations

from PySide6.QtCore import QSettings

ORG_NAME = "Hylomorph"
APP_NAME = "Hylomorph Studio"


def get_settings() -> QSettings:
    return QSettings(ORG_NAME, APP_NAME)
