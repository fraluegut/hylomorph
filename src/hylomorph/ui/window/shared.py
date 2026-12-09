"""What the main window's modules share."""

from __future__ import annotations

import logging

#: One logger for the whole main window, as before it was split.
logger = logging.getLogger("hylomorph.ui.main_window")

AUTHOR = "Francisco Javier Luengo Gutiérrez (fraluegut)"
REPOSITORY_URL = "https://github.com/fraluegut/hylomorph"
#: Material Shading shows a material's PBR normal map where its label is
#: at least this confident.
DETAIL_MIN_CONFIDENCE = 0.5


def load_plugins() -> list:
    """Custom nodes from the plugins folders, loaded once per process."""
    from hylomorph.core import plugins

    return plugins.load_once()
