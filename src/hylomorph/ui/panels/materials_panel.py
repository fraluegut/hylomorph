"""Right dock: the materials found on the model, and the tools to correct
them — paint examples of a material on the cloud, then Reclassify.

The panel only shows state and emits requests; the main window owns the
material map and does the work.
"""

from __future__ import annotations

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QColor, QIcon, QPixmap
from PySide6.QtWidgets import (
    QAbstractItemView,
    QComboBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QPushButton,
    QSpinBox,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from hylomorph.reconstruction.materials import KINDS, MaterialMap
from hylomorph.ui.theme import COLORS


def _swatch(color: tuple[float, float, float]) -> QIcon:
    pixmap = QPixmap(14, 14)
    pixmap.fill(QColor.fromRgbF(*color))
    return QIcon(pixmap)


class MaterialsPanel(QWidget):
    detect_requested = Signal()
    classify_requested = Signal()
    add_requested = Signal(str)  # kind key
    remove_requested = Signal(int)
    renamed = Signal(int, str)
    kind_changed = Signal(int, str)
    paint_toggled = Signal(bool)
    assign_selection_requested = Signal()
    clear_examples_requested = Signal()
    select_requested = Signal(int)
    brush_changed = Signal(int)
    pbr_requested = Signal()

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._updating = False

        self.summary = QLabel(
            "AI > Detect Materials finds metal, wood, sand, plaster… on the dense cloud."
        )
        self.summary.setWordWrap(True)
        self.summary.setStyleSheet(f"color: {COLORS['text_secondary']}; padding: 4px 2px;")

        self.detect_button = QPushButton("Detect Materials")
        self.detect_button.clicked.connect(self.detect_requested)
        self.classify_button = QPushButton("Reclassify")
        self.classify_button.setToolTip(
            "Learn from the painted examples and label the whole model again"
        )
        self.classify_button.clicked.connect(self.classify_requested)
        top = QHBoxLayout()
        top.addWidget(self.detect_button)
        top.addWidget(self.classify_button)

        self.table = QTableWidget(0, 4)
        self.table.setHorizontalHeaderLabels(["Material", "Kind", "Share", "Examples"])
        header = self.table.horizontalHeader()
        header.setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        for column in (1, 2, 3):
            header.setSectionResizeMode(column, QHeaderView.ResizeMode.ResizeToContents)
        self.table.verticalHeader().setVisible(False)
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.table.itemChanged.connect(self._on_item_changed)
        self.table.cellDoubleClicked.connect(
            lambda row, column: self.select_requested.emit(row) if column != 0 else None
        )

        self.add_kind = QComboBox()
        for kind in KINDS:
            self.add_kind.addItem(_swatch(kind.color), kind.name, kind.key)
        self.add_button = QPushButton("Add")
        self.add_button.clicked.connect(
            lambda: self.add_requested.emit(self.add_kind.currentData())
        )
        self.remove_button = QPushButton("Remove")
        self.remove_button.clicked.connect(
            lambda: (
                self.remove_requested.emit(self.current_row()) if self.current_row() >= 0 else None
            )
        )
        self.select_button = QPushButton("Select")
        self.select_button.setToolTip("Highlight this material's points (Delete removes them)")
        self.select_button.clicked.connect(
            lambda: (
                self.select_requested.emit(self.current_row()) if self.current_row() >= 0 else None
            )
        )
        edit = QHBoxLayout()
        edit.addWidget(self.add_kind, 1)
        edit.addWidget(self.add_button)
        edit.addWidget(self.remove_button)
        edit.addWidget(self.select_button)

        self.paint_button = QPushButton("Paint Examples")
        self.paint_button.setCheckable(True)
        self.paint_button.setToolTip(
            "Drag on the cloud to mark points as the selected material (P). Then Reclassify."
        )
        self.paint_button.toggled.connect(self.paint_toggled)
        self.brush = QSpinBox()
        self.brush.setRange(1, 40)
        self.brush.setValue(4)
        self.brush.setPrefix("Brush ")
        self.brush.setToolTip("Brush radius, in sites")
        self.brush.valueChanged.connect(self.brush_changed)
        paint = QHBoxLayout()
        paint.addWidget(self.paint_button, 1)
        paint.addWidget(self.brush)

        self.assign_button = QPushButton("Assign Selection")
        self.assign_button.setToolTip(
            "Make the selected / highlighted points (box selection, Pick Surface) examples of the selected material"
        )
        self.assign_button.clicked.connect(self.assign_selection_requested)
        self.clear_button = QPushButton("Clear Examples")
        self.clear_button.clicked.connect(self.clear_examples_requested)
        assign = QHBoxLayout()
        assign.addWidget(self.assign_button)
        assign.addWidget(self.clear_button)

        self.pbr_button = QPushButton("Build PBR Textures…")
        self.pbr_button.setToolTip(
            "A tileable texture set per material (colour, normal, roughness, height) at real scale, for Blender"
        )
        self.pbr_button.clicked.connect(self.pbr_requested)

        self.hint = QLabel()
        self.hint.setWordWrap(True)
        self.hint.setStyleSheet(f"color: {COLORS['text_secondary']}; padding: 2px;")

        layout = QVBoxLayout(self)
        layout.setContentsMargins(4, 4, 4, 4)
        layout.addWidget(self.summary)
        layout.addLayout(top)
        layout.addWidget(self.table, 1)
        layout.addLayout(edit)
        layout.addLayout(paint)
        layout.addLayout(assign)
        layout.addWidget(self.pbr_button)
        layout.addWidget(self.hint)
        self.set_map(None)

    def current_row(self) -> int:
        rows = self.table.selectionModel().selectedRows()
        return rows[0].row() if rows else -1

    def set_map(self, material_map: MaterialMap | None, note: str = "") -> None:
        self._updating = True
        has = material_map is not None
        for widget in (
            self.classify_button,
            self.add_button,
            self.add_kind,
            self.remove_button,
            self.select_button,
            self.paint_button,
            self.brush,
            self.assign_button,
            self.clear_button,
            self.pbr_button,
        ):
            widget.setEnabled(has)
        row_before = self.current_row()
        self.table.setRowCount(0)
        if material_map is None:
            self.summary.setText(
                "AI > Detect Materials finds metal, wood, sand, plaster… on the dense cloud."
            )
            self.hint.setText("")
            self._updating = False
            return
        counts = material_map.counts()
        total = max(int((material_map.label >= 0).sum()), 1)
        examples = [
            int((material_map.user_label == i).sum()) for i in range(len(material_map.materials))
        ]
        self.table.setRowCount(len(material_map.materials))
        for row, material in enumerate(material_map.materials):
            name = QTableWidgetItem(_swatch(material.color), material.name)
            self.table.setItem(row, 0, name)
            combo = QComboBox()
            for kind in KINDS:
                combo.addItem(kind.name, kind.key)
            combo.setCurrentIndex(max(combo.findData(material.kind), 0))
            combo.currentIndexChanged.connect(
                lambda _i, r=row, c=combo: self.kind_changed.emit(r, c.currentData())
            )
            self.table.setCellWidget(row, 1, combo)
            for column, text in (
                (2, f"{100 * counts[row] / total:.0f}%"),
                (3, f"{examples[row]:,}" if examples[row] else ""),
            ):
                item = QTableWidgetItem(text)
                item.setFlags(item.flags() & ~Qt.ItemFlag.ItemIsEditable)
                item.setTextAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
                self.table.setItem(row, column, item)
        if self.table.rowCount():
            self.table.selectRow(min(max(row_before, 0), self.table.rowCount() - 1))
        mean_conf = (
            float(material_map.confidence[material_map.label >= 0].astype(float).mean())
            if total > 1
            else 0.0
        )
        self.summary.setText(
            f"{len(material_map.materials)} materials on {total:,} sites, mean confidence {mean_conf:.0%}."
            + (f" {note}" if note else "")
        )
        self.hint.setText(
            "Wrong somewhere? Select the right material, Paint Examples on a few spots of it (or select points "
            "and Assign Selection), then Reclassify. Rename a material by double-clicking its name."
        )
        self._updating = False

    def update_examples(self, material_map: MaterialMap) -> None:
        for row in range(min(self.table.rowCount(), len(material_map.materials))):
            count = int((material_map.user_label == row).sum())
            item = self.table.item(row, 3)
            if item is not None:
                item.setText(f"{count:,}" if count else "")

    def _on_item_changed(self, item: QTableWidgetItem) -> None:
        if self._updating or item.column() != 0:
            return
        name = item.text().strip()
        if name:
            self.renamed.emit(item.row(), name)
