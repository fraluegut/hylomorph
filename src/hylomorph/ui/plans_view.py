"""Floor Plan window (Tools > Floor Plan…): the plan drawn live, changed
with the controls, exported only when it looks right.

The drawing is on white paper whatever the theme, as it will print: walls
cut by the plane in solid black (measured thickness) or dark grey (one
face seen: default thickness), openings dashed, and optionally the points
in the cut slab (grey) and the wall points used (blue) to judge the fit.
Wheel zooms, drag pans; hovering a wall shows its length and thickness.

The plan is also drawn over the model in the 3D view (walls standing from
the floor to the cut, the cutting plane, the openings), with its opacity,
and the model above the cut can be hidden, as a section, to see where the
walls come from.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt, QTimer
from PySide6.QtGui import QBrush, QColor, QFont, QImage, QPainter, QPen, QPixmap, QPolygonF
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QDoubleSpinBox,
    QFormLayout,
    QGraphicsScene,
    QGraphicsView,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QPushButton,
    QSlider,
    QSplitter,
    QVBoxLayout,
    QWidget,
)

from hylomorph.reconstruction import plans


class _PlanView(QGraphicsView):
    def __init__(self, scene: QGraphicsScene, owner: FloorPlanDialog) -> None:
        super().__init__(scene)
        self.owner = owner
        self.setRenderHint(QPainter.RenderHint.Antialiasing)
        self.setDragMode(QGraphicsView.DragMode.ScrollHandDrag)
        self.setTransformationAnchor(QGraphicsView.ViewportAnchor.AnchorUnderMouse)
        self.setBackgroundBrush(QBrush(QColor("white")))
        self.setMouseTracking(True)

    def wheelEvent(self, event) -> None:
        factor = 1.2 if event.angleDelta().y() > 0 else 1 / 1.2
        self.scale(factor, factor)

    def mouseMoveEvent(self, event) -> None:
        super().mouseMoveEvent(event)
        p = self.mapToScene(event.position().toPoint())
        self.owner.hover(p.x(), -p.y())

    def drawForeground(self, painter: QPainter, rect: QRectF) -> None:
        """Scale bar, in screen space."""
        units = self.owner.units_label()
        px_per_unit = self.transform().m11()
        if px_per_unit <= 0:
            return
        length = plans._nice_length(120 / px_per_unit)
        bar = length * px_per_unit
        painter.save()
        painter.resetTransform()
        h = self.viewport().height()
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor(20, 20, 20))
        painter.drawRect(QRectF(16, h - 26, bar, 5))
        painter.setPen(QColor(20, 20, 20))
        font = QFont()
        font.setPointSizeF(9)
        painter.setFont(font)
        painter.drawText(QPointF(22 + bar, h - 19), f"{length:g} {units}")
        painter.restore()


class FloorPlanDialog(QDialog):
    def __init__(self, parent: QWidget, data: plans.PlanData, title: str, export_name: str, pick_folder,
                 overlay=None) -> None:
        super().__init__(parent)
        self.setWindowTitle(f"Floor Plan — {title}")
        self.resize(1300, 820)
        self.data = data
        self.export_name = export_name
        self.pick_folder = pick_folder
        #: overlay(plans.Overlay | None): draws the plan in the 3D view.
        self.overlay = overlay
        self.plan: plans.FloorPlan | None = None
        self.scene = QGraphicsScene(self)
        self.view = _PlanView(self.scene, self)
        self._fitted = False
        d = plans.defaults(data)
        unit = 1.0 if data.metres else data.spacing / 0.01
        suffix = f" {'m' if data.metres else 'units'}"

        def spin(value: float, lo: float, hi: float, tip: str) -> QDoubleSpinBox:
            box = QDoubleSpinBox(self)
            box.setDecimals(3)
            box.setRange(lo, hi)
            box.setSingleStep(0.01 * unit if hi < 5 * unit else 0.05 * unit)
            box.setValue(value)
            box.setSuffix(suffix)
            box.setToolTip(tip)
            box.valueChanged.connect(self.schedule)
            return box

        controls = QWidget()
        form = QFormLayout(controls)
        intro = QLabel("A cut through the walls at a height above the ground (it follows the terrain). Only what "
                       "stands through most of the band counts as wall, so cars, bushes and roof edges stay out. "
                       "Change the cut and the rules until the plan looks right, then export it.")
        intro.setWordWrap(True)
        form.addRow(intro)

        self.height = spin(d.height, 0.0, max(data.top, d.height), "Height of the cut above the ground under it")
        self.height_slider = QSlider(Qt.Orientation.Horizontal)
        self.height_slider.setRange(0, 1000)
        self.height_slider.valueChanged.connect(self._slider_moved)
        self.height.valueChanged.connect(self._height_changed)
        self.above = QLabel("")
        self.above.setStyleSheet("color: gray;")
        form.addRow("Cut above ground:", self.height)
        form.addRow(self.height_slider)
        form.addRow(self.above)
        self.slab = spin(d.slab, data.spacing, 6 * unit, "Height of the band around the cut. A wall must stand "
                         "through most of it: taller ignores more clutter, but must stay under the eaves "
                         "and within one storey")
        form.addRow("Band height:", self.slab)
        self.slab.valueChanged.connect(lambda _v: self._height_changed(self.height.value()))

        rules = QGroupBox("Walls")
        rules_form = QFormLayout(rules)
        self.snap = QCheckBox("Square the walls onto the main directions")
        self.snap.setChecked(True)
        self.snap.toggled.connect(self.schedule)
        rules_form.addRow(self.snap)
        self.snap_deg = QDoubleSpinBox(self)
        self.snap_deg.setRange(1, 30)
        self.snap_deg.setValue(d.snap_deg)
        self.snap_deg.setSuffix("°")
        self.snap_deg.setToolTip("Walls within this angle of a main direction are squared onto it")
        self.snap_deg.valueChanged.connect(self.schedule)
        rules_form.addRow("Snap within:", self.snap_deg)
        self.min_length = spin(d.min_length, 0.01 * unit, 5 * unit, "Shorter pieces are left out")
        rules_form.addRow("Shortest wall:", self.min_length)
        self.gap = spin(d.gap, 0.02 * unit, 5 * unit, "Gaps narrower than this are bridged; wider ones are "
                        "openings (doors, windows down to the cut)")
        rules_form.addRow("Bridge gaps under:", self.gap)
        self.thickness = spin(d.thickness, 0.02 * unit, 2 * unit, "Thickness of walls seen from one side only")
        rules_form.addRow("Default thickness:", self.thickness)
        self.max_thickness = spin(d.max_thickness, 0.05 * unit, 3 * unit,
                                  "Two parallel faces closer than this are the two sides of one wall")
        rules_form.addRow("Thickest wall:", self.max_thickness)
        self.join = QCheckBox("Close corners")
        self.join.setChecked(True)
        self.join.toggled.connect(self.schedule)
        rules_form.addRow(self.join)
        form.addRow(rules)

        show = QGroupBox("Show")
        show_layout = QVBoxLayout(show)
        self.show_cut = QCheckBox("Points in the band (grey)")
        self.show_wall_points = QCheckBox("Wall points used (blue)")
        self.show_openings = QCheckBox("Openings (dashed)")
        self.show_grid = QCheckBox("Grid (1 m)" if data.metres else "Grid")
        for box, on in ((self.show_cut, True), (self.show_wall_points, False), (self.show_openings, True),
                        (self.show_grid, True)):
            box.setChecked(on)
            box.toggled.connect(self.redraw)
            show_layout.addWidget(box)
        form.addRow(show)

        in_3d = QGroupBox("3D view")
        in_3d.setEnabled(overlay is not None)
        in_3d_form = QFormLayout(in_3d)
        self.show_3d = QCheckBox("Show the plan over the model")
        self.show_3d.setToolTip("Walls from the floor up to the cut (orange: measured thickness, yellow: one face "
                                "seen), the cutting plane and the openings (cyan)")
        self.section = QCheckBox("Hide the model above the cut")
        self.section.setToolTip("A section: only what is under the cutting plane is drawn, so the walls the plan "
                                "found can be compared with the model")
        self.opacity = QSlider(Qt.Orientation.Horizontal)
        self.opacity.setRange(0, 100)
        self.opacity.setValue(70)
        self.opacity.setToolTip("Opacity of the plan in the 3D view")
        for box in (self.show_3d, self.section):
            box.setChecked(overlay is not None)
            box.toggled.connect(self._send_overlay)
        self.opacity.valueChanged.connect(self._send_overlay)
        self.show_3d.toggled.connect(self.opacity.setEnabled)
        in_3d_form.addRow(self.show_3d)
        in_3d_form.addRow("Opacity:", self.opacity)
        in_3d_form.addRow(self.section)
        form.addRow(in_3d)

        self.info = QLabel("")
        self.info.setWordWrap(True)
        self.info.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        form.addRow(self.info)
        self.hover_label = QLabel("")
        self.hover_label.setStyleSheet("color: gray;")
        form.addRow(self.hover_label)
        if data.too_coarse:
            note = QLabel(f"The cloud's points are {100 * data.spacing:.0f} cm apart: too coarse for walls. Build the "
                          "dense cloud at a higher quality, and limit the plan to one building with the region box.")
            note.setWordWrap(True)
            note.setStyleSheet("color: #b36b00;")
            form.addRow(note)
        if not data.metres:
            note = QLabel("No scale: sizes are in model units. Set the scale (Tools > Scale) for a plan in metres.")
            note.setWordWrap(True)
            note.setStyleSheet("color: #b36b00;")
            form.addRow(note)

        buttons = QHBoxLayout()
        fit = QPushButton("Fit")
        fit.clicked.connect(self.fit)
        self.scale_box = QComboBox()
        for scale in (20, 50, 100, 200, 500):
            self.scale_box.addItem(f"1:{scale}", scale)
        self.scale_box.setCurrentIndex(2)
        self.scale_box.setEnabled(data.metres)
        self.scale_box.setToolTip("Paper scale of the SVG")
        svg = QPushButton("Export SVG…")
        svg.clicked.connect(lambda: self.export("svg"))
        dxf = QPushButton("Export DXF…")
        dxf.clicked.connect(lambda: self.export("dxf"))
        close = QPushButton("Close")
        close.clicked.connect(self.close)
        buttons.addWidget(fit)
        buttons.addStretch(1)
        buttons.addWidget(self.scale_box)
        buttons.addWidget(svg)
        buttons.addWidget(dxf)
        buttons.addWidget(close)
        form.addRow(buttons)

        splitter = QSplitter(self)
        splitter.addWidget(self.view)
        splitter.addWidget(controls)
        splitter.setStretchFactor(0, 1)
        controls.setMinimumWidth(340)
        layout = QVBoxLayout(self)
        layout.addWidget(splitter)

        self.timer = QTimer(self)
        self.timer.setSingleShot(True)
        self.timer.setInterval(150)
        self.timer.timeout.connect(self.recompute)
        self._height_changed(self.height.value())
        self.recompute()

    # -- settings -------------------------------------------------------------

    def settings(self) -> plans.PlanSettings:
        return plans.PlanSettings(
            height=self.height.value(), slab=self.slab.value(), snap=self.snap.isChecked(),
            snap_deg=self.snap_deg.value(), min_length=self.min_length.value(), gap=self.gap.value(),
            thickness=self.thickness.value(), max_thickness=self.max_thickness.value(),
            join_corners=self.join.isChecked())

    def units_label(self) -> str:
        return "m" if self.data.metres else "units"

    def _slider_moved(self, value: int) -> None:
        z = self.height.maximum() * value / 1000
        if abs(z - self.height.value()) > 1e-9:
            self.height.setValue(z)

    def _height_changed(self, z: float) -> None:
        span = max(self.height.maximum(), 1e-9)
        self.height_slider.blockSignals(True)
        self.height_slider.setValue(round(z / span * 1000))
        self.height_slider.blockSignals(False)
        half = self.slab.value() / 2
        u = self.units_label()
        self.above.setText(f"Walls looked for from {max(z - half, 0):.2f} to {z + half:.2f} {u} above the ground")

    def schedule(self, *_args) -> None:
        self.timer.start()

    # -- plan -----------------------------------------------------------------

    def recompute(self) -> None:
        self.plan = plans.floor_plan(self.data, self.settings())
        self.redraw()
        p = self.plan
        u = self.units_label()
        measured = sum(1 for w in p.walls if w.measured)
        if p.walls:
            xmin, ymin, xmax, ymax = p.bounds
            self.info.setText(
                f"<b>{len(p.walls)} walls</b> ({measured} with measured thickness), {p.total_length:.2f} {u} in "
                f"all; {len(p.openings)} openings.<br>Extent {xmax - xmin:.2f} × {ymax - ymin:.2f} {u}; main "
                f"direction {p.main_direction:.1f}°.<br>{len(p.cut_points):,} points in the cut, "
                f"{len(p.wall_points):,} on walls · {1000 * p.seconds:.0f} ms")
        else:
            self.info.setText(f"No walls at this height ({len(p.cut_points):,} points in the band). Move the cut, "
                              "or make the band lower (it may reach over the eaves).")
        self._send_overlay()
        if not self._fitted and p.walls:
            self._fitted = True
            QTimer.singleShot(0, self.fit)

    def redraw(self, *_args) -> None:
        self.scene.clear()
        p = self.plan
        if p is None:
            return
        unit = 1.0 if self.data.metres else self.data.spacing / 0.01
        pts = [x for x in (p.cut_points, p.wall_points) if len(x)]
        if not pts and not p.walls:
            return
        xmin, ymin, xmax, ymax = p.bounds
        if self.show_grid.isChecked():
            step = unit if (xmax - xmin) / unit < 80 else plans._nice_length((xmax - xmin) / 40)
            pen = QPen(QColor(225, 228, 233), 0)
            for gx in np.arange(math.floor(xmin / step) * step, xmax + step, step):
                self.scene.addLine(gx, -ymax - step, gx, -ymin + step, pen)
            for gy in np.arange(math.floor(ymin / step) * step, ymax + step, step):
                self.scene.addLine(xmin - step, -gy, xmax + step, -gy, pen)
        if self.show_cut.isChecked() and len(p.cut_points):
            self._points(p.cut_points, QColor(150, 150, 150), xmin, ymin, xmax, ymax)
        if self.show_wall_points.isChecked() and len(p.wall_points):
            self._points(p.wall_points, QColor(40, 110, 220), xmin, ymin, xmax, ymax)
        for k, w in enumerate(p.walls):
            poly = QPolygonF([QPointF(x, -y) for x, y in w.polygon()])
            colour = QColor(15, 15, 15) if w.measured else QColor(85, 85, 85)
            item = self.scene.addPolygon(poly, QPen(colour, 0), QBrush(colour))
            item.setToolTip(self._wall_text(w))
            item.setData(0, k)
        if self.show_openings.isChecked():
            pen = QPen(QColor(200, 60, 40), 0, Qt.PenStyle.DashLine)
            for o in p.openings:
                line = self.scene.addLine(o.a[0], -o.a[1], o.b[0], -o.b[1], pen)
                line.setToolTip(f"Opening {o.width:.2f} {self.units_label()}")
        margin = 0.1 * max(xmax - xmin, ymax - ymin, 1e-9)
        self.view.setSceneRect(QRectF(xmin - margin, -ymax - margin, xmax - xmin + 2 * margin,
                                      ymax - ymin + 2 * margin))

    def _send_overlay(self, *_args) -> None:
        if self.overlay is None or self.plan is None:
            return
        self.overlay(plans.overlay(self.plan, self.data, self.slab.value(), self.opacity.value() / 100,
                                   self.show_3d.isChecked(), self.section.isChecked()))

    def done(self, result: int) -> None:
        self._clear_overlay()
        super().done(result)

    def closeEvent(self, event) -> None:
        self._clear_overlay()
        super().closeEvent(event)

    def _clear_overlay(self) -> None:
        if self.overlay is not None:
            self.overlay(None)
            self.overlay = None

    def _points(self, xy: np.ndarray, colour: QColor, xmin, ymin, xmax, ymax) -> None:
        """Many points as one image (fast to draw at any count)."""
        res = max((xmax - xmin), (ymax - ymin)) / 2400
        w = int((xmax - xmin) / res) + 1
        h = int((ymax - ymin) / res) + 1
        img = np.zeros((h, w, 4), np.uint8)
        c = np.clip(((xy[:, 0] - xmin) / res).astype(int), 0, w - 1)
        r = np.clip(((ymax - xy[:, 1]) / res).astype(int), 0, h - 1)
        img[r, c] = (colour.red(), colour.green(), colour.blue(), 200)
        qimg = QImage(img.data, w, h, 4 * w, QImage.Format.Format_RGBA8888).copy()
        item = self.scene.addPixmap(QPixmap.fromImage(qimg))
        item.setScale(res)
        item.setPos(xmin, -ymax)
        item.setZValue(-1)

    def _wall_text(self, w: plans.Wall) -> str:
        u = self.units_label()
        return (f"Wall {w.length:.2f} {u} long, {w.thickness:.2f} {u} thick"
                + ("" if w.measured else " (default: one face seen)"))

    def hover(self, x: float, y: float) -> None:
        text = f"x {x:.2f}  y {y:.2f} {self.units_label()}"
        if self.plan is not None:
            for w in self.plan.walls:
                a, b = np.array(w.a), np.array(w.b)
                d = b - a
                t = np.clip(((np.array([x, y]) - a) @ d) / max(d @ d, 1e-12), 0, 1)
                if np.linalg.norm(a + t * d - np.array([x, y])) <= w.thickness / 2 + 1e-9:
                    text += "  ·  " + self._wall_text(w)
                    break
        self.hover_label.setText(text)

    def fit(self) -> None:
        rect = self.scene.itemsBoundingRect()
        if not rect.isEmpty():
            self.view.fitInView(rect, Qt.AspectRatioMode.KeepAspectRatio)
            self.view.viewport().update()

    def export(self, kind: str) -> None:
        if self.plan is None or not self.plan.walls:
            QMessageBox.information(self, "Export", "There are no walls to export at this cut.")
            return
        folder = self.pick_folder(self, "Export the floor plan to")
        if folder is None:
            return
        name = f"{self.export_name}_plan_{self.plan.height:.2f}{self.units_label()}".replace(" ", "_")
        try:
            if kind == "svg":
                path = plans.export_svg(self.plan, Path(folder) / f"{name}.svg", self.scale_box.currentData(),
                                        self.windowTitle())
            else:
                path = plans.export_dxf(self.plan, Path(folder) / f"{name}.dxf")
        except OSError as exc:
            QMessageBox.warning(self, "Export", f"Could not write the plan: {exc}")
            return
        self.info.setText(self.info.text() + f"<br>Exported <b>{path.name}</b> to {folder}")
