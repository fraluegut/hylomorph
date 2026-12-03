"""Bottom dock: thumbnail strip of imported photographs."""

from __future__ import annotations

import functools
from pathlib import Path

from PySide6.QtCore import QSize, Qt, Signal
from PySide6.QtGui import QColor, QIcon, QImage, QPixmap
from PySide6.QtWidgets import QListWidget, QListWidgetItem, QVBoxLayout, QWidget

from hylomorph.core.chunk import Chunk
from hylomorph.core.image import AlignmentStatus
from hylomorph.ui import thumbnails
from hylomorph.ui.theme import COLORS

STATUS_COLOR = {
    AlignmentStatus.ALIGNED: COLORS["accent"],
    AlignmentStatus.PENDING: COLORS["text_secondary"],
    AlignmentStatus.FAILED: COLORS["error"],
}

THUMB_SIZE = QSize(118, 88)


_icons: dict[str, QIcon] = {}


def _thumbnail(path: str) -> QIcon | None:
    """Icon from the shared thumbnail cache; None until it is decoded
    (then the background loader fills it in — see update_icons)."""
    icon = _icons.get(path)
    if icon is not None:
        return icon
    if not thumbnails.is_cached(Path(path)):
        return None
    data = thumbnails.thumbnail(Path(path))
    if data is None:
        return None
    h, w = data.shape[:2]
    image = QImage(data.data, w, h, 3 * w, QImage.Format.Format_RGB888).copy()
    icon = QIcon(
        QPixmap.fromImage(image).scaled(
            THUMB_SIZE, Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation
        )
    )
    _icons[path] = icon
    return icon


@functools.cache
def _placeholder() -> QIcon:
    pixmap = QPixmap(THUMB_SIZE)
    pixmap.fill(QColor("#2A2F36"))
    return QIcon(pixmap)


class PhotosPanel(QWidget):
    image_selected = Signal(str)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.list = QListWidget()
        self.list.setViewMode(QListWidget.ViewMode.IconMode)
        self.list.setFlow(QListWidget.Flow.LeftToRight)
        self.list.setWrapping(False)
        self.list.setIconSize(QSize(100, 72))
        self.list.setFixedHeight(150)
        self.list.setMovement(QListWidget.Movement.Static)
        self.list.itemSelectionChanged.connect(self._on_selection_changed)
        self._chunk: Chunk | None = None
        thumbnails.loader.ready.connect(self.update_icons)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self.list)

    def refresh(self, chunk: Chunk | None) -> None:
        self._chunk = chunk
        self.list.clear()
        if chunk is None:
            return
        missing = []
        for image in chunk.images.values():
            icon = _thumbnail(str(image.path))
            if icon is None:
                missing.append(image.path)
                icon = _placeholder()
            item = QListWidgetItem(icon, image.name)
            item.setData(Qt.ItemDataRole.UserRole, image.id)
            item.setForeground(Qt.GlobalColor.white)
            self.list.addItem(item)

        if missing:
            thumbnails.loader.request(missing)

    def update_icons(self) -> None:
        """Fill in thumbnails decoded in the background since the last refresh."""
        for row in range(self.list.count()):
            item = self.list.item(row)
            image = self._chunk.images.get(item.data(Qt.ItemDataRole.UserRole)) if self._chunk else None
            if image is not None:
                icon = _thumbnail(str(image.path))
                if icon is not None:
                    item.setIcon(icon)

    def _on_selection_changed(self) -> None:
        items = self.list.selectedItems()
        if items:
            self.image_selected.emit(items[0].data(Qt.ItemDataRole.UserRole))
