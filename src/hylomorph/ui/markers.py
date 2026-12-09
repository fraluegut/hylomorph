"""Ground control in the window: the Control tab (markers, their surveyed
coordinates and errors, as Metashape's Reference pane) and the placement
window, where a marker is pinned on each photo that sees it.

Placement is guided: once a marker can be put in the cloud (two
placements, or surveyed coordinates and a georeferenced alignment), the
photos where it should show come first, with a dashed ring where it
should be, so each placement is a zoom and a click.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from pathlib import Path

from PySide6.QtCore import QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QBrush, QColor, QImageReader, QPainter, QPen, QPixmap
from PySide6.QtWidgets import (
    QAbstractItemView,
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QFormLayout,
    QGraphicsScene,
    QGraphicsView,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QPushButton,
    QSpinBox,
    QSplitter,
    QTableWidget,
    QTableWidgetItem,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from hylomorph.core import gcp

COLUMNS = (
    "",
    "Marker",
    "Type",
    "X",
    "Y",
    "Z",
    "Accuracy (m)",
    "Photos",
    "Error X (m)",
    "Error Y (m)",
    "Error Z (m)",
    "Error (m)",
    "Error (px)",
)
EDITABLE = {1: "label", 3: "x", 4: "y", 5: "z", 6: "accuracy"}
TIPS = {
    0: "Used: a control marker in the fit, or a checkpoint in its RMSE",
    2: "Control markers fix the model to the survey; checkpoints only measure the error",
    7: "Photos the marker is placed on",
    11: "Distance between the model's estimate and the surveyed position",
    12: "Mean distance, in photo pixels, between the placements and the marker seen from the model",
}


def _fmt(value: float | None, digits: int = 3) -> str:
    return "" if value is None else f"{value:.{digits}f}"


class MarkersPanel(QWidget):
    """The Control tab. The window does the work; the panel asks."""

    import_requested = Signal()
    add_requested = Signal()
    remove_requested = Signal(list)  # marker ids
    place_requested = Signal(str)
    update_requested = Signal()
    optimize_requested = Signal()
    export_requested = Signal()
    edited = Signal(str, str, object)  # marker id, field, value

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._ids: list[str] = []
        self._filling = False
        layout = QVBoxLayout(self)
        layout.setContentsMargins(4, 4, 4, 4)
        bar = QHBoxLayout()
        self.buttons: dict[str, QToolButton] = {}
        for key, text, tip, signal in (
            (
                "import",
                "Import…",
                "Markers' surveyed coordinates from a CSV file (label, X, Y, Z[, accuracy])",
                self.import_requested,
            ),
            ("add", "Add", "A new marker, coordinates typed in the table", self.add_requested),
            ("remove", "Remove", "Remove the selected markers", None),
            (
                "place",
                "Place on Photos…",
                "Pin the selected marker on the photos that see it (guided)",
                None,
            ),
            (
                "update",
                "Update",
                "Fit the model to the control markers and measure every marker's error",
                self.update_requested,
            ),
            (
                "optimize",
                "Optimize Cameras",
                (
                    "Adjust the cameras and their calibration with the control markers "
                    "held at their surveyed positions (removes bending; a new alignment version, undoable)"
                ),
                self.optimize_requested,
            ),
            ("export", "Export Errors…", "The table, with errors, as CSV", self.export_requested),
        ):
            button = QToolButton()
            button.setText(text)
            button.setToolTip(tip)
            if signal is not None:
                button.clicked.connect(signal.emit)
            bar.addWidget(button)
            self.buttons[key] = button
        self.buttons["remove"].clicked.connect(
            lambda: self.selected_ids() and self.remove_requested.emit(self.selected_ids())
        )
        self.buttons["place"].clicked.connect(self._place)
        bar.addStretch(1)
        self.crs_label = QLabel()
        self.crs_label.setStyleSheet("color: gray")
        bar.addWidget(self.crs_label)
        layout.addLayout(bar)

        self.table = QTableWidget(0, len(COLUMNS))
        self.table.setHorizontalHeaderLabels(COLUMNS)
        for column, tip in TIPS.items():
            self.table.horizontalHeaderItem(column).setToolTip(tip)
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.verticalHeader().hide()
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
        self.table.horizontalHeader().setStretchLastSection(False)
        self.table.itemChanged.connect(self._item_changed)
        self.table.cellDoubleClicked.connect(self._double_clicked)
        self.table.itemSelectionChanged.connect(self._update_buttons)
        layout.addWidget(self.table, 1)
        self.summary = QLabel()
        self.summary.setWordWrap(True)
        layout.addWidget(self.summary)
        self._can_work = False
        self.set_data([], {}, None, "", False)

    # -- data ------------------------------------------------------------------

    def set_data(
        self,
        markers: list[gcp.Marker],
        results: dict[str, gcp.MarkerResult],
        fit: gcp.GcpFit | None,
        crs: str,
        can_work: bool,
        note: str = "",
    ) -> None:
        """Fill the table. `can_work`: there is an alignment to place on."""
        selected = set(self.selected_ids())
        self._filling = True
        self._can_work = can_work
        self._ids = [m.id for m in markers]
        self.table.setRowCount(len(markers))
        for row, m in enumerate(markers):
            r = results.get(m.id)
            used = QTableWidgetItem()
            used.setFlags(
                Qt.ItemFlag.ItemIsUserCheckable
                | Qt.ItemFlag.ItemIsEnabled
                | Qt.ItemFlag.ItemIsSelectable
            )
            used.setCheckState(Qt.CheckState.Checked if m.enabled else Qt.CheckState.Unchecked)
            self.table.setItem(row, 0, used)
            pos = m.position or [None, None, None]
            err = (r.error if r and r.error else None) or [None, None, None]
            cells = [
                m.label,
                "Control" if m.kind == gcp.CONTROL else "Check",
                _fmt(pos[0]),
                _fmt(pos[1]),
                _fmt(pos[2]),
                _fmt(m.accuracy),
                str(len(m.projections)),
                _fmt(err[0]),
                _fmt(err[1]),
                _fmt(err[2]),
                _fmt(r.total if r else None),
                _fmt(r.error_px if r else None, 2),
            ]
            for column, text in enumerate(cells, start=1):
                item = QTableWidgetItem(text)
                flags = Qt.ItemFlag.ItemIsEnabled | Qt.ItemFlag.ItemIsSelectable
                if column in EDITABLE:
                    flags |= Qt.ItemFlag.ItemIsEditable
                item.setFlags(flags)
                if column >= 3 and column != 7:
                    item.setTextAlignment(
                        Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter
                    )
                if column == 2:
                    item.setToolTip("Double-click to switch between control marker and checkpoint")
                if column in (11, 12) and r is not None and m.kind == gcp.CHECK:
                    item.setForeground(QBrush(QColor("#4a90d9")))
                self.table.setItem(row, column, item)
            if m.id in selected:
                self.table.selectRow(row)
        self._filling = False
        self.crs_label.setText(crs)
        self.summary.setText(self._summary(markers, fit, note))
        self._update_buttons()

    @staticmethod
    def _summary(markers: list[gcp.Marker], fit: gcp.GcpFit | None, note: str) -> str:
        if not markers:
            text = (
                "No markers. Import surveyed coordinates (CSV), then place each marker on the photos; three "
                "control markers fix the model to them, checkpoints measure how well."
            )
        elif fit is None:
            control = sum(
                1
                for m in markers
                if m.kind == gcp.CONTROL and m.enabled and len(m.projections) >= 2
            )
            text = f"{control} control marker(s) placed on two photos or more; {gcp.MIN_CONTROL} are needed."
        else:
            c = fit.control_rmse
            text = (
                f"Control RMSE ({fit.control_count}): X {c[0]:.3f} · Y {c[1]:.3f} · Z {c[2]:.3f} · "
                f"total {c[3]:.3f} m"
            )
            if fit.check_rmse:
                k = fit.check_rmse
                text += (
                    f"    Check RMSE ({fit.check_count}): X {k[0]:.3f} · Y {k[1]:.3f} · Z {k[2]:.3f} · "
                    f"total {k[3]:.3f} m"
                )
            else:
                text += "    No checkpoints: the control error alone flatters the result."
        return f"{text}  {note}".strip()

    def selected_ids(self) -> list[str]:
        rows = sorted({i.row() for i in self.table.selectedIndexes()})
        return [self._ids[r] for r in rows if r < len(self._ids)]

    def select(self, marker_id: str) -> None:
        if marker_id in self._ids:
            self.table.selectRow(self._ids.index(marker_id))

    def _update_buttons(self) -> None:
        one = len(self.selected_ids()) == 1
        self.buttons["remove"].setEnabled(bool(self.selected_ids()))
        self.buttons["place"].setEnabled(one and self._can_work)
        self.buttons["add"].setEnabled(self._can_work)
        self.buttons["update"].setEnabled(self._can_work and bool(self._ids))
        self.buttons["optimize"].setEnabled(self._can_work and bool(self._ids))
        self.buttons["export"].setEnabled(bool(self._ids))

    def _place(self) -> None:
        ids = self.selected_ids()
        if len(ids) == 1:
            self.place_requested.emit(ids[0])

    def _double_clicked(self, row: int, column: int) -> None:
        if row >= len(self._ids):
            return
        if column == 2:
            current = self.table.item(row, 2).text()
            self.edited.emit(
                self._ids[row], "kind", gcp.CHECK if current == "Control" else gcp.CONTROL
            )
        elif column not in EDITABLE and column != 0 and self._can_work:
            self.place_requested.emit(self._ids[row])

    def _item_changed(self, item: QTableWidgetItem) -> None:
        if self._filling or item.row() >= len(self._ids):
            return
        marker_id = self._ids[item.row()]
        if item.column() == 0:
            self.edited.emit(marker_id, "enabled", item.checkState() == Qt.CheckState.Checked)
            return
        name = EDITABLE.get(item.column())
        if name is None:
            return
        text = item.text().strip()
        if name == "label":
            if text:
                self.edited.emit(marker_id, "label", text)
            return
        try:
            value = float(text.replace(",", ".")) if text else None
        except ValueError:
            value = "invalid"
        self.edited.emit(marker_id, name, value)


# ------------------------------------------------------------------ import


def ask_import(parent: QWidget, rows: int, sample: str) -> dict | None:
    """How to read imported coordinates: {"crs": "projected" | "geographic"
    | "local", "epsg": int | None, "kind": control | check}."""
    dialog = QDialog(parent)
    dialog.setWindowTitle("Import Markers")
    form = QFormLayout(dialog)
    form.addRow(QLabel(f"{rows} marker(s) found. First row: {sample}"))
    crs = QComboBox()
    crs.addItem("Projected coordinates (EPSG code below), metres", "projected")
    crs.addItem("WGS 84 latitude, longitude, height (converted to UTM)", "geographic")
    crs.addItem("Local coordinates, metres (no map system)", "local")
    form.addRow("Coordinates", crs)
    epsg = QSpinBox()
    epsg.setRange(1024, 999999)
    epsg.setValue(32630)
    epsg.setToolTip("ETRS89 / UTM 30N is 25830, WGS 84 / UTM 30N is 32630…")
    form.addRow("EPSG", epsg)
    crs.currentIndexChanged.connect(lambda: epsg.setEnabled(crs.currentData() == "projected"))
    kind = QComboBox()
    kind.addItem("Control markers", gcp.CONTROL)
    kind.addItem("Checkpoints", gcp.CHECK)
    form.addRow("Import as", kind)
    form.addRow(
        QLabel("A marker already in the chunk with the same label gets the new coordinates.")
    )
    buttons = QDialogButtonBox(
        QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel
    )
    buttons.accepted.connect(dialog.accept)
    buttons.rejected.connect(dialog.reject)
    form.addRow(buttons)
    if not dialog.exec():
        return None
    return {
        "crs": crs.currentData(),
        "epsg": epsg.value() if crs.currentData() == "projected" else None,
        "kind": kind.currentData(),
    }


# --------------------------------------------------------------- placement


class _PhotoView(QGraphicsView):
    clicked = Signal(float, float)
    cleared = Signal()

    def __init__(self, scene: QGraphicsScene) -> None:
        super().__init__(scene)
        self.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
        self.setDragMode(QGraphicsView.DragMode.ScrollHandDrag)
        self.setTransformationAnchor(QGraphicsView.ViewportAnchor.AnchorUnderMouse)
        self.setBackgroundBrush(QBrush(QColor("#202020")))
        self._press = None

    def wheelEvent(self, event) -> None:
        factor = 1.25 if event.angleDelta().y() > 0 else 1 / 1.25
        self.scale(factor, factor)

    def mousePressEvent(self, event) -> None:
        self._press = event.position().toPoint()
        if event.button() == Qt.MouseButton.RightButton:
            self.cleared.emit()
            return
        super().mousePressEvent(event)

    def mouseReleaseEvent(self, event) -> None:
        super().mouseReleaseEvent(event)
        if (
            event.button() == Qt.MouseButton.LeftButton
            and self._press is not None
            and (event.position().toPoint() - self._press).manhattanLength() < 4
        ):
            p = self.mapToScene(event.position().toPoint())
            self.clicked.emit(p.x(), p.y())
        self._press = None


class PlacementDialog(QDialog):
    """Pin one marker on photos. `predict(marker)` gives {image id: (x, y)}
    where it should show; `on_change(image id, xy | None)` stores each
    placement (the window keeps the marker and refits)."""

    def __init__(
        self,
        parent: QWidget,
        marker: gcp.Marker,
        photos: list[tuple[str, str, str, int, int]],
        predict: Callable[[gcp.Marker], dict[str, tuple[float, float]]],
        on_change: Callable[[str, list[float] | None], gcp.Marker],
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle(f"Place {marker.label}")
        self.resize(1300, 820)
        self.marker = marker
        self.photos = {image_id: (name, path) for image_id, name, path, _w, _h in photos}
        self.sizes = {p[0]: (p[3], p[4]) for p in photos}
        self.order = [p[0] for p in photos]
        self.predict = predict
        self.on_change = on_change
        self.predictions: dict[str, tuple[float, float]] = {}
        self.current: str | None = None
        self._pixmap_size = (1, 1)

        layout = QVBoxLayout(self)
        split = QSplitter()
        left = QWidget()
        left_layout = QVBoxLayout(left)
        left_layout.setContentsMargins(0, 0, 0, 0)
        self.only_suggested = QCheckBox("Only photos where it should show")
        self.only_suggested.setChecked(True)
        self.only_suggested.toggled.connect(self._fill_list)
        left_layout.addWidget(self.only_suggested)
        self.list = QListWidget()
        self.list.currentItemChanged.connect(self._photo_chosen)
        left_layout.addWidget(self.list, 1)
        split.addWidget(left)
        right = QWidget()
        right_layout = QVBoxLayout(right)
        right_layout.setContentsMargins(0, 0, 0, 0)
        self.scene = QGraphicsScene(self)
        self.view = _PhotoView(self.scene)
        self.view.clicked.connect(self._place)
        self.view.cleared.connect(lambda: self._set(None))
        right_layout.addWidget(self.view, 1)
        self.info = QLabel()
        self.info.setWordWrap(True)
        right_layout.addWidget(self.info)
        split.addWidget(right)
        split.setSizes([300, 1000])
        layout.addWidget(split, 1)
        row = QHBoxLayout()
        for text, slot in (
            ("◀ Previous", lambda: self._step(-1)),
            ("Next ▶", lambda: self._step(1)),
            ("Fit photo", self._fit),
            ("1:1 on marker", self._zoom_marker),
            ("Remove placement", lambda: self._set(None)),
        ):
            button = QPushButton(text)
            button.clicked.connect(slot)
            row.addWidget(button)
        row.addStretch(1)
        close = QPushButton("Close")
        close.clicked.connect(self.accept)
        row.addWidget(close)
        layout.addLayout(row)
        self._refresh_predictions()
        self._fill_list()

    # -- list ------------------------------------------------------------------

    def _refresh_predictions(self) -> None:
        try:
            self.predictions = self.predict(self.marker)
        except Exception:  # noqa: BLE001 — guidance is optional
            self.predictions = {}

    def _ordered(self) -> list[str]:
        placed = [i for i in self.order if i in self.marker.projections]
        suggested = [
            i for i in self.order if i in self.predictions and i not in self.marker.projections
        ]
        rest = [
            i for i in self.order if i not in self.predictions and i not in self.marker.projections
        ]

        def centrality(image_id: str) -> float:  # photos seeing it near their middle first
            w, h = self.sizes.get(image_id) or (0, 0)
            x, y = self.predictions[image_id]
            return math.hypot(x / w - 0.5, y / h - 0.5) if w and h else 1.0

        suggested.sort(key=centrality)
        if self.only_suggested.isChecked() and self.predictions:
            return placed + suggested
        return placed + suggested + rest

    def _fill_list(self) -> None:
        keep = self.current
        self.list.blockSignals(True)
        self.list.clear()
        for image_id in self._ordered():
            name = self.photos[image_id][0]
            mark = (
                "✓ "
                if image_id in self.marker.projections
                else ("◌ " if image_id in self.predictions else "   ")
            )
            item = QListWidgetItem(mark + name)
            item.setData(Qt.ItemDataRole.UserRole, image_id)
            self.list.addItem(item)
        self.list.blockSignals(False)
        target = (
            keep if keep in self._ordered() else (self._ordered()[0] if self._ordered() else None)
        )
        for row in range(self.list.count()):
            if self.list.item(row).data(Qt.ItemDataRole.UserRole) == target:
                self.list.setCurrentRow(row)
                break
        self._update_info()

    def _step(self, delta: int) -> None:
        row = self.list.currentRow() + delta
        if 0 <= row < self.list.count():
            self.list.setCurrentRow(row)

    def _photo_chosen(self, item: QListWidgetItem | None, _previous=None) -> None:
        if item is None:
            return
        image_id = item.data(Qt.ItemDataRole.UserRole)
        if image_id == self.current:
            return
        self.current = image_id
        reader = QImageReader(self.photos[image_id][1])
        reader.setAutoTransform(
            False
        )  # placements are in the stored pixel grid, as the alignment reads it
        image = reader.read()
        self.scene.clear()
        if image.isNull():
            self.info.setText(f"Could not read {self.photos[image_id][1]}")
            return
        self._pixmap_size = (image.width(), image.height())
        self.scene.addPixmap(QPixmap.fromImage(image))
        self.scene.setSceneRect(QRectF(0, 0, image.width(), image.height()))
        self._draw_marks()
        if self._target() is not None:
            self._zoom_marker()
        else:
            self._fit()
        self._update_info()

    # -- drawing ---------------------------------------------------------------

    def _target(self) -> tuple[float, float] | None:
        if self.current in self.marker.projections:
            return tuple(self.marker.projections[self.current])
        return self.predictions.get(self.current)

    def _draw_marks(self) -> None:
        for item in list(self.scene.items()):
            if item.data(0) == "mark":
                self.scene.removeItem(item)
        size = max(self._pixmap_size) / 120
        predicted = self.predictions.get(self.current)
        if predicted is not None:
            pen = QPen(QColor("#ff9f1a"), 0)
            pen.setCosmetic(True)
            pen.setWidth(2)
            pen.setStyle(Qt.PenStyle.DashLine)
            ring = self.scene.addEllipse(
                predicted[0] - size, predicted[1] - size, 2 * size, 2 * size, pen
            )
            ring.setData(0, "mark")
        placed = self.marker.projections.get(self.current)
        if placed is not None:
            pen = QPen(QColor("#2ecc71"), 0)
            pen.setCosmetic(True)
            pen.setWidth(2)
            x, y = placed
            for line in (
                self.scene.addLine(x - size, y, x - size / 4, y, pen),
                self.scene.addLine(x + size / 4, y, x + size, y, pen),
                self.scene.addLine(x, y - size, x, y - size / 4, pen),
                self.scene.addLine(x, y + size / 4, x, y + size, pen),
            ):
                line.setData(0, "mark")
            dot = self.scene.addEllipse(x - 1.5, y - 1.5, 3, 3, pen, QBrush(QColor("#2ecc71")))
            dot.setData(0, "mark")
            label = self.scene.addSimpleText(self.marker.label)
            label.setBrush(QBrush(QColor("#2ecc71")))
            label.setFlag(label.GraphicsItemFlag.ItemIgnoresTransformations)
            label.setPos(QPointF(x + size * 0.6, y - size * 0.9))
            label.setData(0, "mark")

    def _fit(self) -> None:
        self.view.fitInView(self.scene.sceneRect(), Qt.AspectRatioMode.KeepAspectRatio)

    def _zoom_marker(self) -> None:
        target = self._target()
        if target is None:
            return
        self.view.resetTransform()
        self.view.centerOn(QPointF(*target))

    # -- placing -----------------------------------------------------------------

    def _place(self, x: float, y: float) -> None:
        if self.current is None or not (
            0 <= x < self._pixmap_size[0] and 0 <= y < self._pixmap_size[1]
        ):
            return
        self._set([x, y])

    def _set(self, xy: list[float] | None) -> None:
        if self.current is None:
            return
        if xy is None and self.current not in self.marker.projections:
            return
        self.marker = self.on_change(self.current, xy)
        self._refresh_predictions()
        self._draw_marks()
        item = self.list.currentItem()
        if item is not None:
            name = self.photos[self.current][0]
            item.setText(
                ("✓ " if xy is not None else "◌ " if self.current in self.predictions else "   ")
                + name
            )
        self._update_info()

    def _update_info(self) -> None:
        placed = len(self.marker.projections)
        suggested = sum(1 for i in self.predictions if i not in self.marker.projections)
        text = (
            f"{self.marker.label}: placed on {placed} photo(s); {suggested} more should see it. "
            "Click to place, right-click to remove, wheel zooms, drag pans."
        )
        if self.current in self.marker.projections and self.current in self.predictions:
            px, py = self.predictions[self.current]
            qx, qy = self.marker.projections[self.current]
            text += f"  Here the placement is {math.hypot(px - qx, py - qy):.1f} px from where the model puts it."
        elif placed < 2 and not self.predictions:
            text += "  Place it on two photos and the rest will be suggested."
        self.info.setText(text)


def photo_list(chunk) -> list[tuple[str, str, str, int, int]]:
    """(image id, file name, path, width, height) of the chunk's photos
    (0 when the size is not known yet)."""
    return [
        (
            image_id,
            Path(image.path).name,
            str(image.path),
            int(image.width or 0),
            int(image.height or 0),
        )
        for image_id, image in chunk.images.items()
    ]
