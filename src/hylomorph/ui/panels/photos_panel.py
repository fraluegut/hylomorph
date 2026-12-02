"""Bottom dock: thumbnail strip of imported photographs."""

from __future__ import annotations

from PySide6.QtCore import QSize, Qt, Signal
from PySide6.QtGui import QIcon, QPixmap
from PySide6.QtWidgets import QListWidget, QListWidgetItem, QVBoxLayout, QWidget

from hylomorph.core.chunk import Chunk
from hylomorph.core.image import AlignmentStatus
from hylomorph.ui.theme import COLORS

STATUS_COLOR = {
    AlignmentStatus.ALIGNED: COLORS["accent"],
    AlignmentStatus.PENDING: COLORS["text_secondary"],
    AlignmentStatus.FAILED: COLORS["error"],
}

THUMB_SIZE = QSize(118, 88)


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

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self.list)

    def refresh(self, chunk: Chunk | None) -> None:
        self.list.clear()
        if chunk is None:
            return
        for image in chunk.images.values():
            pixmap = QPixmap(str(image.path))
            if pixmap.isNull():
                continue
            thumb = pixmap.scaled(
                THUMB_SIZE,
                Qt.AspectRatioMode.KeepAspectRatio,
                Qt.TransformationMode.SmoothTransformation,
            )
            item = QListWidgetItem(QIcon(thumb), image.name)
            item.setData(Qt.ItemDataRole.UserRole, image.id)
            item.setForeground(Qt.GlobalColor.white)
            self.list.addItem(item)

    def _on_selection_changed(self) -> None:
        items = self.list.selectedItems()
        if items:
            self.image_selected.emit(items[0].data(Qt.ItemDataRole.UserRole))
