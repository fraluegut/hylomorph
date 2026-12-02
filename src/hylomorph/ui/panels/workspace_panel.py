"""Left dock: hierarchical project/chunk tree."""

from __future__ import annotations

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import QTreeWidget, QTreeWidgetItem, QVBoxLayout, QWidget

from hylomorph.core.project import Project


class WorkspacePanel(QWidget):
    image_selected = Signal(str)  # image id

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.tree = QTreeWidget()
        self.tree.setHeaderHidden(True)
        self.tree.itemSelectionChanged.connect(self._on_selection_changed)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self.tree)

    def refresh(self, project: Project | None) -> None:
        self.tree.clear()
        if project is None:
            return

        root = QTreeWidgetItem([project.name])
        self.tree.addTopLevelItem(root)

        for chunk in project.manifest.chunks.values():
            chunk_item = QTreeWidgetItem([chunk.name])
            root.addChild(chunk_item)

            cameras_item = QTreeWidgetItem([f"Cameras ({chunk.photo_count})"])
            chunk_item.addChild(cameras_item)
            for image in chunk.images.values():
                img_item = QTreeWidgetItem([image.name])
                img_item.setData(0, Qt.ItemDataRole.UserRole, image.id)
                cameras_item.addChild(img_item)

            for label in ("Tie Points", "Dense Cloud", "Mesh", "Texture", "Materials"):
                placeholder = QTreeWidgetItem([label])
                placeholder.setDisabled(True)
                chunk_item.addChild(placeholder)

        self.tree.expandAll()

    def _on_selection_changed(self) -> None:
        items = self.tree.selectedItems()
        if not items:
            return
        image_id = items[0].data(0, Qt.ItemDataRole.UserRole)
        if image_id:
            self.image_selected.emit(image_id)
