"""Left dock: hierarchical project/chunk tree."""

from __future__ import annotations

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QFont
from PySide6.QtWidgets import QMenu, QTreeWidget, QTreeWidgetItem, QVBoxLayout, QWidget

from hylomorph.core.chunk import Chunk, ReconstructionStatus
from hylomorph.core.project import Project

_MODE_ROLE = Qt.ItemDataRole.UserRole + 1
_CHUNK_ROLE = Qt.ItemDataRole.UserRole + 2
#: A document of the chunk: (kind, id), kind "ortho" | "orthos" | "map" |
#: "drawing" | "studio".
_DOC_ROLE = Qt.ItemDataRole.UserRole + 3

DOC_KINDS = {"studio": "Drawing Studio", "drawing": "Technical drawing"}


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
    #: Double-click on a photo: show it in a tab.
    image_activated = Signal(str)
    #: Open a document of a chunk in a tab: (chunk id, kind, id).
    document_requested = Signal(str, str, str)
    #: A kept drawing: rename, remove (chunk id, drawing id).
    drawing_rename_requested = Signal(str, str)
    drawing_remove_requested = Signal(str, str)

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
            chunk_item = QTreeWidgetItem(
                [chunk.name + (" (active)" if several and chunk.id == active else "")]
            )
            chunk_item.setData(0, _CHUNK_ROLE, chunk.id)
            chunk_item.setToolTip(
                0, "Double-click to make it the active chunk; right-click for more"
            )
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
            self._document_rows(chunk, chunk_item)

        self.tree.expandAll()
        if several:  # only the active chunk's photos open
            for i in range(root.childCount()):
                chunk_row = root.child(i)
                if chunk_row is not None and chunk_row.data(0, _CHUNK_ROLE) != active:
                    for j in range(chunk_row.childCount()):
                        if (photo_row := chunk_row.child(j)) is not None:
                            photo_row.setExpanded(False)

    @staticmethod
    def _document_rows(chunk: Chunk, chunk_item: QTreeWidgetItem) -> None:
        """What was made from the model, each to open in a tab."""

        def doc(parent, text, kind, ident, tip):
            item = QTreeWidgetItem([text])
            item.setData(0, _DOC_ROLE, (kind, ident))
            item.setToolTip(0, tip)
            parent.addChild(item)
            return item

        if chunk.dem_path:
            doc(
                chunk_item,
                "DEM — built",
                "map",
                "",
                "Double-click to open the map (DEM and orthomosaic) in a tab",
            )
        orthos = [e for e in chunk.orthomosaics if e.get("path")]
        if orthos or chunk.ortho_path:
            group = doc(
                chunk_item,
                f"Orthomosaics ({len(orthos) or 1})",
                "orthos",
                "",
                "Double-click to list them (export, rename, delete, draw)",
            )
            for e in orthos:
                doc(
                    group,
                    f"{e.get('name', 'Orthomosaic')} ({e.get('view', 'Top')})",
                    "ortho",
                    e["id"],
                    "Double-click to open it in a tab",
                )
        if chunk.drawings:
            group = QTreeWidgetItem([f"Drawings ({len(chunk.drawings)})"])
            chunk_item.addChild(group)
            for e in chunk.drawings:
                doc(
                    group,
                    e["name"],
                    e["kind"],
                    e["id"],
                    f"{DOC_KINDS.get(e['kind'], e['kind'])}, {e.get('created', '')[:16].replace('T', ' ')}: "
                    "double-click to open it in a tab; right-click to rename or remove",
                )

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
        document = item.data(0, _DOC_ROLE) if item is not None else None
        if chunk_id and document:
            kind, ident = document
            menu.addAction("Open", lambda: self.document_requested.emit(chunk_id, kind, ident))
            if kind in DOC_KINDS:
                menu.addAction(
                    "Rename…", lambda: self.drawing_rename_requested.emit(chunk_id, ident)
                )
                menu.addAction(
                    "Remove from the chunk…",
                    lambda: self.drawing_remove_requested.emit(chunk_id, ident),
                )
            menu.addSeparator()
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
            return
        document = item.data(0, _DOC_ROLE)
        if document:
            self.document_requested.emit(self._chunk_of(item) or "", *document)
            return
        image_id = item.data(0, Qt.ItemDataRole.UserRole)
        if image_id:
            self.image_activated.emit(image_id)

    def _on_selection_changed(self) -> None:
        items = self.tree.selectedItems()
        if not items:
            return
        image_id = items[0].data(0, Qt.ItemDataRole.UserRole)
        if image_id:
            self.image_selected.emit(image_id)
