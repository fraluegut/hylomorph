"""The Hylomorph logo and application icon.

The artwork is vector (resources/branding, traced from the original by
tools/vectorize_logo.py); the icon sizes are pre-rendered PNGs so the
icon works without Qt's SVG icon plugin.
"""

from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import QRectF, Qt
from PySide6.QtGui import QIcon, QPainter, QPixmap

BRANDING = Path(__file__).resolve().parents[1] / "resources" / "branding"
ICON_SIZES = (16, 24, 32, 48, 64, 128, 256, 512)
#: The name's orange and grey, for text in the brand's colours.
ORANGE = "#F65E04"
GREY = "#2E2D2D"


def mark_path() -> Path:
    return BRANDING / "mark.svg"


def logo_path(dark: bool = True) -> Path:
    """The symbol with the name; `dark`: for a dark background."""
    return BRANDING / ("logo-dark.svg" if dark else "logo.svg")


def app_icon() -> QIcon:
    icon = QIcon()
    for n in ICON_SIZES:
        path = BRANDING / f"icon-{n}.png"
        if path.is_file():
            icon.addFile(str(path))
    return icon


def logo_pixmap(width: int, dark: bool = True, ratio: float = 1.0) -> QPixmap:
    """The logo `width` logical pixels wide, sharp on high-DPI screens
    (`ratio`: the screen's device pixel ratio)."""
    from PySide6.QtSvg import QSvgRenderer

    renderer = QSvgRenderer(str(logo_path(dark)))
    box = renderer.viewBoxF()
    height = max(1, round(width * box.height() / max(box.width(), 1.0)))
    pixmap = QPixmap(round(width * ratio), round(height * ratio))
    pixmap.fill(Qt.GlobalColor.transparent)
    painter = QPainter(pixmap)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing)
    renderer.render(painter, QRectF(0, 0, pixmap.width(), pixmap.height()))
    painter.end()
    pixmap.setDevicePixelRatio(ratio)
    return pixmap
