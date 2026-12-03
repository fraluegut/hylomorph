"""Left dock: hierarchical project/chunk tree."""

from __future__ import annotations

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QFont
from PySide6.QtWidgets import QMenu, QTreeWidget, QTreeWidgetItem, QVBoxLayout, QWidget

from hylomorph.core.chunk import Chunk, ReconstructionStatus
from hylomorph.core.project import Project

_MODE_ROLE = Qt.ItemDataRole.UserRole + 1
_CHUNK_ROLE = Qt.ItemDataRole.UserRole + 2


class WorkspacePanel(QWidget):
    image_selected = Signal(str)  # image id
    #: Double-click on Tie Points / Dense Cloud / 3D Model / Texture.
    display_mode_requested = Signal(str)
    #: Chunks: make active, add, rename (id, name), duplicate, remove.
    chunk_activated = Signal(str)
    chunk_add_requested = Signal()
    chunk_rename_requested = Signal(str)
    chunk_duplicate_requested = Signal(str)
    chunk_remove_requested = Signal(str)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.tree = QTreeWidget()
        self.tree.setHeaderHidden(True)
        self.tree.itemSelectionChanged.connect(self._on_selection_changed)
        self.tree.itemDoubleClicked.connect(self._on_double_clicked)
        self.tree.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.tree.customContextMenuRequested.connect(self._context_menu)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self.tree)

    def refresh(self, project: Project | None) -> None:
        self.tree.clear()
        if project is None:
            return

        root = QTreeWidgetItem([project.name])
        self.tree.addTopLevelItem(root)

        active = project.manifest.active_chunk_id
        several = len(project.manifest.chunks) > 1
        for chunk in project.manifest.chunks.values():
            chunk_item = QTreeWidgetItem([chunk.name + (" (active)" if several and chunk.id == active else "")])
            chunk_item.setData(0, _CHUNK_ROLE, chunk.id)
            chunk_item.setToolTip(0, "Double-click to make it the active chunk; right-click for more")
            if chunk.id == active:
                font = QFont(chunk_item.font(0))
                font.setBold(True)
                chunk_item.setFont(0, font)
            root.addChild(chunk_item)

            cameras_item = QTreeWidgetItem([f"Cameras ({chunk.photo_count})"])
            chunk_item.addChild(cameras_item)
            for image in chunk.images.values():
                img_item = QTreeWidgetItem([image.name])
                img_item.setData(0, Qt.ItemDataRole.UserRole, image.id)
                cameras_item.addChild(img_item)

            for label, built, mode in self._stage_rows(chunk):
                item = QTreeWidgetItem([label])
                item.setDisabled(not built)
                if mode:
                    item.setData(0, _MODE_ROLE, mode)
                    item.setToolTip(0, "Double-click to show it in the viewport")
                chunk_item.addChild(item)

        self.tree.expandAll()
        if several:  # only the active chunk's photos open
            for i in range(root.childCount()):
                item = root.child(i)
                if item.data(0, _CHUNK_ROLE) != active:
                    for j in range(item.childCount()):
                        item.child(j).setExpanded(False)

    @staticmethod
    def _stage_rows(chunk: Chunk) -> list[tuple[str, bool, str | None]]:
        def suffix(status: ReconstructionStatus) -> str:
            return {
                ReconstructionStatus.NOT_BUILT: "not built",
                ReconstructionStatus.BUILDING: "building…",
                ReconstructionStatus.BUILT: "built",
                ReconstructionStatus.FAILED: "failed",
            }[status]

        return [
            (
                f"Tie Points ({chunk.sparse_point_count:,} points) — {suffix(chunk.sparse_cloud_status)}",
                chunk.sparse_cloud_status == ReconstructionStatus.BUILT,
                "tie_points",
            ),
            (
                f"Dense Cloud ({chunk.dense_point_count:,} points) — {suffix(chunk.dense_cloud_status)}",
                chunk.dense_cloud_status == ReconstructionStatus.BUILT,
                "dense_cloud",
            ),
            (
                f"3D Model ({chunk.mesh_face_count:,} faces) — {suffix(chunk.mesh_status)}",
                chunk.mesh_status == ReconstructionStatus.BUILT,
                "solid",
            ),
            (
                f"Texture ({chunk.texture_size}x{chunk.texture_size}) — {suffix(chunk.texture_status)}"
                if chunk.texture_status == ReconstructionStatus.BUILT
                else f"Texture — {suffix(chunk.texture_status)}",
                chunk.texture_status == ReconstructionStatus.BUILT,
                "textured",
            ),
            ("Materials — not built", False, None),
        ]

    def _chunk_of(self, item: QTreeWidgetItem | None) -> str | None:
        while item is not None:
            chunk_id = item.data(0, _CHUNK_ROLE)
            if chunk_id:
                return chunk_id
            item = item.parent()
        return None

    def _context_menu(self, pos) -> None:
        item = self.tree.itemAt(pos)
        chunk_id = self._chunk_of(item)
        menu = QMenu(self)
        if chunk_id:
            menu.addAction("Set Active", lambda: self.chunk_activated.emit(chunk_id))
            menu.addAction("Rename…", lambda: self.chunk_rename_requested.emit(chunk_id))
            menu.addAction("Duplicate", lambda: self.chunk_duplicate_requested.emit(chunk_id))
            menu.addAction("Remove…", lambda: self.chunk_remove_requested.emit(chunk_id))
            menu.addSeparator()
        menu.addAction("Add Chunk", self.chunk_add_requested.emit)
        menu.exec(self.tree.viewport().mapToGlobal(pos))

    def _on_double_clicked(self, item: QTreeWidgetItem, _column: int) -> None:
        chunk_id = item.data(0, _CHUNK_ROLE)
        if chunk_id:
            self.chunk_activated.emit(chunk_id)
            return
        mode = item.data(0, _MODE_ROLE)
        if mode and not item.isDisabled():
            self.display_mode_requested.emit(mode)

    def _on_selection_changed(self) -> None:
        items = self.tree.selectedItems()
        if not items:
            return
        image_id = items[0].data(0, Qt.ItemDataRole.UserRole)
        if image_id:
            self.image_selected.emit(image_id)
