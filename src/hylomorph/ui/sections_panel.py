"""Sections panel (Tools > Sections): a cutting plane moved through the
model, and the section it makes drawn beside it, live.

A dock: on the side of the window, or floating as a window of its own.
Horizontal sections (plans) and vertical ones; the plane shows in the 3D
view with the line where it cuts the model, and the model on the near
side can be hidden. In a horizontal section, a vertical one is drawn by
clicking two points; the others show as section marks.

The drawing is on white paper, as it prints: the cut in black (closed
outlines filled), what is beyond fainter with distance; with building
elements recognised (see reconstruction.elements) the cut and the beyond
are coloured by element, doors and windows with their symbols.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt, QTimer, Signal
from PySide6.QtGui import QBrush, QColor, QFont, QImage, QPainter, QPainterPath, QPen, QPixmap
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFormLayout,
    QGraphicsPathItem,
    QGraphicsPixmapItem,
    QGraphicsScene,
    QGraphicsSimpleTextItem,
    QGraphicsView,
    QHBoxLayout,
    QInputDialog,
    QLabel,
    QPushButton,
    QSlider,
    QSplitter,
    QVBoxLayout,
    QWidget,
)

from hylomorph.reconstruction import sections as sc

SLIDER_STEPS = 2000
MARK_COLOUR = QColor(200, 40, 40)


@dataclass
class SectionScene:
    """What can be cut, in the upright map frame."""

    vertices: np.ndarray | None  # (n, 3) model vertices
    faces: np.ndarray | None  # (m, 3)
    points: np.ndarray | None  # (k, 3) dense cloud (a sample)
    colours: np.ndarray | None  # (k, 3) uint8
    spacing: float
    units: str
    floor: float
    lo: np.ndarray
    hi: np.ndarray
    title: str = ""
    #: Main wall direction, degrees (from the model's normals), or None.
    main_direction: float | None = None
    #: Element (sections.CLASS_KEYS index) of each face, vertex and point; None: unknown.
    face_class: np.ndarray | None = None
    vertex_class: np.ndarray | None = None
    point_class: np.ndarray | None = None
    #: Where the classes come from: "shape" (normals, height, colour) or "photos" (Recognise elements).
    classes_from: str = "shape"

    @property
    def unit(self) -> str:
        return "m" if self.units == "m" else "units"


class _SectionView(QGraphicsView):
    line_drawn = Signal(object, object)  # paper points of a new vertical section
    hovered = Signal(float, float)

    def __init__(self, scene: QGraphicsScene) -> None:
        super().__init__(scene)
        self.setRenderHint(QPainter.RenderHint.Antialiasing)
        self.setDragMode(QGraphicsView.DragMode.ScrollHandDrag)
        self.setTransformationAnchor(QGraphicsView.ViewportAnchor.AnchorUnderMouse)
        self.setBackgroundBrush(QBrush(QColor("white")))
        self.setMouseTracking(True)
        self.units = "m"
        self.drawing = False
        self._first: QPointF | None = None
        self._rubber: QGraphicsPathItem | None = None

    def start_drawing(self) -> None:
        self.drawing = True
        self._first = None
        self.setDragMode(QGraphicsView.DragMode.NoDrag)
        self.viewport().setCursor(Qt.CursorShape.CrossCursor)

    def stop_drawing(self) -> None:
        self.drawing = False
        self._first = None
        if self._rubber is not None:
            self.scene().removeItem(self._rubber)
            self._rubber = None
        self.setDragMode(QGraphicsView.DragMode.ScrollHandDrag)
        self.viewport().unsetCursor()

    def wheelEvent(self, event) -> None:
        factor = 1.2 if event.angleDelta().y() > 0 else 1 / 1.2
        self.scale(factor, factor)

    def mousePressEvent(self, event) -> None:
        if self.drawing and event.button() == Qt.MouseButton.LeftButton:
            p = self.mapToScene(event.position().toPoint())
            if self._first is None:
                self._first = p
            else:
                a, b = self._first, p
                self.stop_drawing()
                if math.dist((a.x(), a.y()), (b.x(), b.y())) > 0:
                    self.line_drawn.emit((a.x(), -a.y()), (b.x(), -b.y()))
            return
        if self.drawing and event.button() == Qt.MouseButton.RightButton:
            self.stop_drawing()
            return
        super().mousePressEvent(event)

    def keyPressEvent(self, event) -> None:
        if self.drawing and event.key() == Qt.Key.Key_Escape:
            self.stop_drawing()
            return
        super().keyPressEvent(event)

    def mouseMoveEvent(self, event) -> None:
        super().mouseMoveEvent(event)
        p = self.mapToScene(event.position().toPoint())
        self.hovered.emit(p.x(), -p.y())
        if self.drawing and self._first is not None:
            path = QPainterPath(self._first)
            path.lineTo(p)
            if self._rubber is None:
                self._rubber = self.scene().addPath(
                    path, _cosmetic(MARK_COLOUR, 1.5, Qt.PenStyle.DashLine)
                )
                self._rubber.setZValue(50)
            else:
                self._rubber.setPath(path)

    def drawForeground(self, painter: QPainter, rect: QRectF) -> None:
        px_per_unit = self.transform().m11()
        if px_per_unit <= 0:
            return
        length = sc.nice_length(120 / px_per_unit)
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
        painter.drawText(QPointF(22 + bar, h - 19), f"{length:g} {self.units}")
        if self.drawing:
            painter.drawText(
                QPointF(16, 20), "Click the two ends of the section line (Esc cancels)"
            )
        painter.restore()


def _cosmetic(colour: QColor, width: float, style=Qt.PenStyle.SolidLine) -> QPen:
    pen = QPen(colour, width, style)
    pen.setCosmetic(True)
    pen.setCapStyle(Qt.PenCapStyle.RoundCap)
    return pen


def _qimage(rgb: np.ndarray) -> QImage:
    rgb = np.ascontiguousarray(rgb)
    h, w = rgb.shape[:2]
    channels = rgb.shape[2]
    fmt = QImage.Format.Format_RGBA8888 if channels == 4 else QImage.Format.Format_RGB888
    return QImage(rgb.data, w, h, channels * w, fmt).copy()


class SectionsPanel(QWidget):
    #: dict(quad=(4,3), segments=(k,2,3), clip=(point, normal) or None) in the map frame, or None
    overlay_changed = Signal(object)
    #: the sections as JSON (to keep with the chunk)
    sections_changed = Signal(object)
    #: Detect Elements (AI) asked for
    elements_requested = Signal()

    def __init__(
        self,
        pick_save_path: Callable[[str, str, str], Path | None] | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.scene_data: SectionScene | None = None
        self.sections: list[sc.SectionDef] = []
        self.current = -1
        self.cut: sc.Cut | None = None
        self.view_beyond: sc.Beyond | None = None
        self.pick_save_path = pick_save_path
        #: (cut, beyond, section) -> (Styled, symbols, beyond labels rgb) when elements are known
        self.classify: Callable | None = None
        self._loading = False
        self._fit_pending = True

        self.graphics = QGraphicsScene(self)
        self.view = _SectionView(self.graphics)
        self.view.line_drawn.connect(self._line_drawn)
        self.view.hovered.connect(self._hover)
        self._beyond_item = QGraphicsPixmapItem()
        self._beyond_item.setTransformationMode(Qt.TransformationMode.SmoothTransformation)
        self._points_item = QGraphicsPixmapItem()
        self._poche_item = QGraphicsPathItem()
        self._poche_item.setPen(QPen(Qt.PenStyle.NoPen))
        self._poche_item.setBrush(QBrush(QColor(17, 17, 17)))
        self._cut_items: list[QGraphicsPathItem] = []
        self._mark_items: list = []
        for z, item in enumerate((self._beyond_item, self._points_item, self._poche_item)):
            item.setZValue(z)
            self.graphics.addItem(item)

        # -- controls
        top = QHBoxLayout()
        self.picker = QComboBox()
        self.picker.currentIndexChanged.connect(self._choose)
        top.addWidget(self.picker, 1)
        add_h = QPushButton("+ Horizontal")
        add_h.setToolTip("A plan: the model cut at a height, seen from above")
        add_h.clicked.connect(lambda: self.add("horizontal"))
        add_v = QPushButton("+ Vertical")
        add_v.setToolTip("A section through the model, seen from the side")
        add_v.clicked.connect(lambda: self.add("vertical"))
        self.draw_button = QPushButton("Draw on plan")
        self.draw_button.setToolTip(
            "In a horizontal section: click two points to make a vertical section there"
        )
        self.draw_button.clicked.connect(self._start_drawing)
        self.detect_button = QPushButton("Recognise elements (AI)…")
        self.detect_button.setToolTip(
            "Walls, doors, windows, floor, roof and vegetation from the photos "
            "(DINOv2 + SigLIP) and the shape; doors and windows drawn in the sections"
        )
        self.detect_button.clicked.connect(self.elements_requested)
        rename = QPushButton("Rename")
        rename.clicked.connect(self._rename)
        delete = QPushButton("Delete")
        delete.clicked.connect(self._delete)
        for b in (add_h, add_v, self.draw_button, rename, delete):
            top.addWidget(b)
        elements_row = QHBoxLayout()
        elements_row.addWidget(self.detect_button)
        self.elements_info = QLabel("")
        self.elements_info.setStyleSheet("color: gray;")
        self.elements_info.setWordWrap(True)
        elements_row.addWidget(self.elements_info, 1)

        form = QFormLayout()
        self.slider = QSlider(Qt.Orientation.Horizontal)
        self.slider.setRange(0, SLIDER_STEPS)
        self.slider.valueChanged.connect(self._slider_moved)
        self.slider.sliderReleased.connect(self._settle)
        self.position = QDoubleSpinBox()
        self.position.setDecimals(3)
        self.position.setRange(-1e7, 1e7)
        self.position.valueChanged.connect(self._position_typed)
        self.position_label = QLabel("Height:")
        self.above = QLabel("")
        self.above.setStyleSheet("color: gray;")
        row = QHBoxLayout()
        row.addWidget(self.slider, 1)
        row.addWidget(self.position)
        row.addWidget(self.above)
        form.addRow(self.position_label, row)

        vertical_row = QHBoxLayout()
        self.angle = QDoubleSpinBox()
        self.angle.setRange(-360, 360)
        self.angle.setDecimals(1)
        self.angle.setSuffix("°")
        self.angle.setToolTip(
            "Direction of the section line on the plan, from east, counter-clockwise"
        )
        self.angle.valueChanged.connect(self._angle_changed)
        self.main_button = QPushButton("Along walls")
        self.main_button.setToolTip("Turn the line along the main walls (again: across them)")
        self.main_button.clicked.connect(self._along_walls)
        self.flip = QCheckBox("Look from the other side")
        self.flip.toggled.connect(self._flip_changed)
        vertical_row.addWidget(self.angle)
        vertical_row.addWidget(self.main_button)
        vertical_row.addWidget(self.flip)
        vertical_row.addStretch(1)
        self.vertical_widget = QWidget()
        self.vertical_widget.setLayout(vertical_row)
        vertical_row.setContentsMargins(0, 0, 0, 0)
        form.addRow("Direction:", self.vertical_widget)

        options = QHBoxLayout()
        self.depth = QDoubleSpinBox()
        self.depth.setDecimals(2)
        self.depth.setRange(0, 1e6)
        self.depth.setSpecialValueText("All")
        self.depth.setToolTip("How far beyond the cut is drawn (All: everything)")
        self.depth.valueChanged.connect(self._depth_changed)
        options.addWidget(QLabel("Beyond:"))
        options.addWidget(self.depth)
        self.source = QComboBox()
        self.source.setToolTip(
            "Cut the model (exact outlines) or the dense cloud (points in a thin band)"
        )
        self.source.currentIndexChanged.connect(lambda _i: self._update(full=True))
        options.addWidget(QLabel("Cut:"))
        options.addWidget(self.source)
        self.beyond_style = QComboBox()
        self.beyond_style.addItem("Grey", "grey")
        self.beyond_style.addItem("Photo colours", "photo")
        self.beyond_style.addItem("Elements", "elements")
        self.beyond_style.setToolTip("How what lies beyond the cut is drawn")
        self.beyond_style.currentIndexChanged.connect(lambda _i: self._update(full=True))
        options.addWidget(QLabel("Seen:"))
        options.addWidget(self.beyond_style)
        self.elements = QCheckBox("Colour by element")
        self.elements.setToolTip(
            "The cut in the colour of what it cuts: wall, roof, floor, vegetation, door, "
            "window (from the shape, or from Recognise elements when done)"
        )
        self.elements.setChecked(True)
        self.elements.toggled.connect(lambda _c: self._update(full=True))
        options.addWidget(self.elements)
        self.no_vegetation = QCheckBox("Hide vegetation")
        self.no_vegetation.setToolTip(
            "Leave trees and bushes out of the cut and of what is seen beyond"
        )
        self.no_vegetation.setChecked(True)
        self.no_vegetation.toggled.connect(lambda _c: self._update(full=True))
        options.addWidget(self.no_vegetation)
        self.clip = QCheckBox("Hide near side in 3D")
        self.clip.setChecked(True)
        self.clip.toggled.connect(lambda _c: self._emit_overlay(settled=True))
        options.addWidget(self.clip)
        options.addStretch(1)
        form.addRow(options)

        stack_row = QHBoxLayout()
        self.mode = QComboBox()
        self.mode.addItem("Section", "section")
        self.mode.addItem("Stacked plan", "stack")
        self.mode.setToolTip(
            "Stacked plan: many parallel cuts on one drawing; what most of them cut (walls) "
            "is kept, what few cut (clutter, noise, slopes) fades: a simplified plan"
        )
        self.mode.currentIndexChanged.connect(self._mode_changed)
        stack_row.addWidget(self.mode)
        self.stack_from = QDoubleSpinBox()
        self.stack_to = QDoubleSpinBox()
        self.stack_step = QDoubleSpinBox()
        for box, value, tip in (
            (self.stack_from, 0.3, "Lowest cut (plans: over the ground; vertical: in front)"),
            (self.stack_to, 2.4, "Highest cut (plans: over the ground; vertical: behind)"),
            (self.stack_step, 0.1, "Distance between cuts"),
        ):
            box.setDecimals(2)
            box.setRange(-1e4, 1e4)
            box.setSingleStep(0.1)
            box.setValue(value)
            box.setToolTip(tip)
            box.valueChanged.connect(lambda _v: self._stack_changed())
        self.stack_step.setRange(0.01, 100)
        self.stack_label = QLabel("From")
        stack_row.addWidget(self.stack_label)
        stack_row.addWidget(self.stack_from)
        stack_row.addWidget(QLabel("to"))
        stack_row.addWidget(self.stack_to)
        stack_row.addWidget(QLabel("every"))
        stack_row.addWidget(self.stack_step)
        self.keep = QSlider(Qt.Orientation.Horizontal)
        self.keep.setRange(5, 100)
        self.keep.setValue(50)
        self.keep.setToolTip("Keep what at least this share of the cuts pass through")
        self.keep.valueChanged.connect(self._keep_changed)
        self.keep_label = QLabel("50%")
        stack_row.addWidget(QLabel("keep ≥"))
        stack_row.addWidget(self.keep, 1)
        stack_row.addWidget(self.keep_label)
        self.stack_widgets = [
            self.stack_label,
            self.stack_from,
            self.stack_to,
            self.stack_step,
            self.keep,
            self.keep_label,
        ] + [stack_row.itemAt(i).widget() for i in (3, 5, 7)]
        form.addRow(stack_row)
        self._stack: sc.Stack | None = None
        self._stack_key = None
        self._polygons: list[np.ndarray] = []

        bottom = QHBoxLayout()
        self.status = QLabel("")
        self.status.setStyleSheet("color: gray;")
        bottom.addWidget(self.status, 1)
        fit = QPushButton("Fit")
        fit.clicked.connect(self.fit)
        self.scale_box = QComboBox()
        for scale in (20, 50, 100, 200, 500, 1000):
            self.scale_box.addItem(f"1:{scale}", scale)
        self.scale_box.setCurrentIndex(2)
        export_svg = QPushButton("Export SVG…")
        export_svg.clicked.connect(lambda: self._export("svg"))
        export_dxf = QPushButton("Export DXF…")
        export_dxf.clicked.connect(lambda: self._export("dxf"))
        for w in (fit, self.scale_box, export_svg, export_dxf):
            bottom.addWidget(w)

        controls = QWidget()
        layout = QVBoxLayout(controls)
        layout.setContentsMargins(4, 4, 4, 0)
        layout.addLayout(top)
        layout.addLayout(elements_row)
        layout.addLayout(form)
        splitter = QSplitter(Qt.Orientation.Vertical)
        splitter.addWidget(controls)
        splitter.addWidget(self.view)
        splitter.setStretchFactor(1, 1)
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.addWidget(splitter, 1)
        outer.addLayout(bottom)

        self._timer = QTimer(self)
        self._timer.setSingleShot(True)
        self._timer.setInterval(30)
        self._timer.timeout.connect(lambda: self._update(full=False))
        self._settle_timer = QTimer(self)
        self._settle_timer.setSingleShot(True)
        self._settle_timer.setInterval(350)
        self._settle_timer.timeout.connect(self._settle)
        self._set_enabled(False)
        for w in self.stack_widgets:
            w.setVisible(False)

    # -- data ---------------------------------------------------------------------------

    def set_elements(self, classify: Callable | None, summary: str) -> None:
        """How to colour by element (None: not recognised yet) and what was found."""
        self.classify = classify
        self.elements_info.setText(
            summary
            or "Not recognised yet: cut coloured from the shape alone "
            "(upright: wall, high and flat: roof, green: vegetation)."
        )
        self._update(full=True)

    def set_scene(self, scene: SectionScene | None, saved: list[dict] | None = None) -> None:
        self.scene_data = scene
        self.view.units = scene.unit if scene else "m"
        self._loading = True
        self.source.clear()
        if scene is not None:
            if scene.vertices is not None and scene.faces is not None:
                self.source.addItem("Model", "mesh")
            if scene.points is not None:
                self.source.addItem("Dense cloud", "cloud")
        self.sections = [sc.SectionDef.from_json(d) for d in saved or []]
        self._loading = False
        self._refresh_picker(0 if self.sections else -1)
        if scene is not None and not self.sections:
            self.add("horizontal")
        self._set_enabled(scene is not None)
        self._fit_pending = True
        self._update(full=True)

    def _set_enabled(self, on: bool) -> None:
        for w in self.findChildren(QWidget):
            if w is not self.view and not isinstance(w, QLabel):
                w.setEnabled(on)
        if not on:
            self.status.setText("Build the dense cloud or the model to cut it.")

    @property
    def section(self) -> sc.SectionDef | None:
        return self.sections[self.current] if 0 <= self.current < len(self.sections) else None

    def add(self, kind: str, line: tuple | None = None) -> None:
        scene = self.scene_data
        if scene is None:
            return
        centre = (scene.lo + scene.hi) / 2
        n = sum(1 for s in self.sections if s.kind == kind) + 1
        if kind == "horizontal":
            s = sc.SectionDef(
                name=f"Plan {n}",
                kind=kind,
                height=scene.floor
                + (1.2 if scene.units == "m" else 0.15 * (scene.hi[2] - scene.floor)),
            )
        else:
            angle = scene.main_direction or 0.0
            s = sc.SectionDef(
                name=f"Section {chr(64 + n) if n < 27 else n}",
                kind=kind,
                x=float(centre[0]),
                y=float(centre[1]),
                angle=angle,
            )
            if line is not None:
                (x0, y0), (x1, y1) = line
                s.x, s.y = (x0 + x1) / 2, (y0 + y1) / 2
                s.angle = math.degrees(math.atan2(y1 - y0, x1 - x0))
        self.sections.append(s)
        self._refresh_picker(len(self.sections) - 1)
        self._fit_pending = True
        self._update(full=True)
        self._changed()

    def _refresh_picker(self, index: int) -> None:
        self._loading = True
        self.picker.clear()
        for s in self.sections:
            self.picker.addItem(f"{s.name} ({'plan' if s.kind == 'horizontal' else 'vertical'})")
        self.current = index
        self.picker.setCurrentIndex(index)
        self._loading = False
        self._sync_controls()

    def _choose(self, index: int) -> None:
        if self._loading:
            return
        self.current = index
        self._fit_pending = True
        self._sync_controls()
        self._sync_stack_labels()
        self._update(full=True)

    def _rename(self) -> None:
        s = self.section
        if s is None:
            return
        name, ok = QInputDialog.getText(self, "Rename section", "Name:", text=s.name)
        if ok and name.strip():
            s.name = name.strip()
            self._refresh_picker(self.current)
            self._changed()

    def _delete(self) -> None:
        if self.section is None:
            return
        del self.sections[self.current]
        self._refresh_picker(min(self.current, len(self.sections) - 1))
        self._changed()
        self._update(full=True)

    def _changed(self) -> None:
        self.sections_changed.emit([s.to_json() for s in self.sections])

    # -- controls -------------------------------------------------------------------------

    def _range(self) -> tuple[float, float]:
        """Slider range: heights (horizontal) or offsets across the line (vertical)."""
        scene, s = self.scene_data, self.section
        if scene is None or s is None:
            return 0.0, 1.0
        if s.kind == "horizontal":
            return float(scene.lo[2]), float(scene.hi[2])
        _o, _u, _v, n = sc.axes(s)
        corners = np.array(
            [[x, y] for x in (scene.lo[0], scene.hi[0]) for y in (scene.lo[1], scene.hi[1])]
        )
        across = (corners - self._centre()) @ n[:2]
        return float(across.min()), float(across.max())

    def _centre(self) -> np.ndarray:
        """Vertical positions are measured from the middle of the model."""
        scene = self.scene_data
        return (scene.lo[:2] + scene.hi[:2]) / 2 if scene is not None else np.zeros(2)

    def _value(self) -> float:
        s = self.section
        if s is None:
            return 0.0
        if s.kind == "horizontal":
            return s.height
        _o, _u, _v, n = sc.axes(s)
        return float(np.dot(np.array([s.x, s.y]) - self._centre(), n[:2]))

    def _set_value(self, value: float) -> None:
        s = self.section
        if s is None:
            return
        if s.kind == "horizontal":
            s.height = value
        else:
            _o, _u, _v, n = sc.axes(s)
            shift = value - float(np.dot(np.array([s.x, s.y]) - self._centre(), n[:2]))
            s.x, s.y = s.x + shift * n[0], s.y + shift * n[1]

    def _sync_controls(self) -> None:
        s = self.section
        self._loading = True
        try:
            vertical = s is not None and s.kind == "vertical"
            self.vertical_widget.setVisible(vertical)
            self.position_label.setText("Position:" if vertical else "Height:")
            self.draw_button.setEnabled(s is not None and s.kind == "horizontal")
            unit = self.scene_data.unit if self.scene_data else "m"
            self.position.setSuffix(f" {unit}")
            self.depth.setSuffix(f" {unit}")
            if s is None:
                return
            lo, hi = self._range()
            self.position.setSingleStep(max((hi - lo) / 200, 1e-3))
            value = self._value()
            self.position.setValue(value)
            self.slider.setValue(round((value - lo) / max(hi - lo, 1e-12) * SLIDER_STEPS))
            self.angle.setValue(s.angle)
            self.flip.setChecked(s.flip)
            self.depth.setValue(s.depth)
            self._update_above()
        finally:
            self._loading = False

    def _update_above(self) -> None:
        s, scene = self.section, self.scene_data
        if s is None or scene is None or s.kind != "horizontal":
            self.above.setText("")
            return
        self.above.setText(f"{s.height - scene.floor:+.2f} {scene.unit} over the ground")

    def _slider_moved(self, step: int) -> None:
        if self._loading or self.section is None:
            return
        lo, hi = self._range()
        self._set_value(lo + (hi - lo) * step / SLIDER_STEPS)
        self._loading = True
        self.position.setValue(self._value())
        self._loading = False
        self._moved()

    def _position_typed(self, value: float) -> None:
        if self._loading or self.section is None:
            return
        self._set_value(value)
        lo, hi = self._range()
        self._loading = True
        self.slider.setValue(round((value - lo) / max(hi - lo, 1e-12) * SLIDER_STEPS))
        self._loading = False
        self._moved()

    def _angle_changed(self, value: float) -> None:
        if self._loading or self.section is None:
            return
        self.section.angle = value
        self._fit_pending = True
        self._sync_controls()
        self._moved()

    def _along_walls(self) -> None:
        s, scene = self.section, self.scene_data
        if s is None or scene is None:
            return
        base = scene.main_direction or 0.0
        off = (s.angle - base) % 180
        along = min(off, 180 - off) < 1
        self.angle.setValue(base + 90 if along else base)

    def _flip_changed(self, on: bool) -> None:
        if self._loading or self.section is None:
            return
        self.section.flip = on
        self._fit_pending = True
        self._sync_controls()
        self._update(full=True)
        self._changed()

    def _depth_changed(self, value: float) -> None:
        if self._loading or self.section is None:
            return
        self.section.depth = value
        self._update(full=True)
        self._changed()

    def _moved(self) -> None:
        """While moving: the cut only (fast); the rest when it stops."""
        self._update_above()
        self._timer.start()
        self._settle_timer.start()

    def _settle(self) -> None:
        self._update(full=True)
        self._changed()

    def _start_drawing(self) -> None:
        s = self.section
        if s is None or s.kind != "horizontal":
            return
        self.view.start_drawing()
        self.view.setFocus()

    def _line_drawn(self, a, b) -> None:
        plan = self.section
        if plan is None or plan.kind != "horizontal":
            return
        (pa,), (pb,) = (
            sc.from_paper(np.array([a]), plan)[:, :2],
            sc.from_paper(np.array([b]), plan)[:, :2],
        )
        self.add("vertical", ((pa[0], pa[1]), (pb[0], pb[1])))
        self._fit_pending = True
        self._update(full=True)

    def _hover(self, u: float, v: float) -> None:
        s, scene = self.section, self.scene_data
        if s is None or scene is None:
            return
        p = sc.from_paper(np.array([[u, v]]), s)[0]
        what = (
            f"x {p[0]:.2f}  y {p[1]:.2f}"
            if s.kind == "horizontal"
            else f"along {u:.2f}  height {v:.2f} ({v - scene.floor:+.2f} over the ground)"
        )
        self.status.setText(f"{what} {scene.unit}   ·   {self._summary}")

    _summary = ""

    # -- drawing --------------------------------------------------------------------------

    def _classes(self, cut: sc.Cut, source: str) -> np.ndarray:
        scene = self.scene_data
        table = scene.face_class if source == "mesh" else scene.point_class
        return sc.segment_classes(cut, table)

    def _shown(self) -> tuple[np.ndarray | None, np.ndarray | None, np.ndarray | None]:
        """Points drawn beyond the cut, their photo colours and classes, vegetation left out if asked."""
        scene = self.scene_data
        if scene.points is not None:
            pts, colours, classes = scene.points, scene.colours, scene.point_class
        else:
            pts, colours, classes = scene.vertices, None, scene.vertex_class
        if pts is None:
            return None, None, None
        if classes is not None and self.no_vegetation.isChecked():
            keep = classes != sc.CLASS_INDEX["vegetation"]
            cache = getattr(self, "_shown_cache", None)
            if cache is None or cache[0] is not pts or cache[1] is not classes:
                cache = (
                    pts,
                    classes,
                    pts[keep],
                    None if colours is None else colours[keep],
                    classes[keep],
                )
                self._shown_cache = cache
            return cache[2], cache[3], cache[4]
        return pts, colours, classes

    def _update(self, full: bool) -> None:
        s, scene = self.section, self.scene_data
        for item in self._cut_items + self._mark_items:
            self.graphics.removeItem(item)
        self._cut_items, self._mark_items = [], []
        if s is None or scene is None:
            self._beyond_item.setPixmap(QPixmap())
            self._points_item.setPixmap(QPixmap())
            self._poche_item.setPath(QPainterPath())
            self.overlay_changed.emit(None)
            return
        source = self.source.currentData()
        if source == "mesh":
            cut = sc.cut_mesh(scene.vertices, scene.faces, s)
        else:
            band = s.band or max(scene.spacing * 1.5, 1e-6)
            cut = sc.cut_cloud(scene.points, s, band)
        classes = self._classes(cut, source)
        if self.no_vegetation.isChecked() and len(classes):
            keep = classes != "vegetation"
            cut, classes = sc.without(cut, keep), classes[keep]
        self.cut = cut
        styled = symbols = None
        if self.elements.isChecked():
            if self.classify is not None and full:
                classes, symbols = self.classify(cut, s, source, classes.copy())
            seg = classes if len(cut.segments) else np.zeros(0, dtype=object)
            styled = sc.Styled(
                np.asarray(seg, dtype=str), sc.loop_classes(cut, seg) if len(seg) else []
            )
            self._point_classes = None if len(cut.segments) else np.asarray(classes, dtype=str)
        else:
            self._point_classes = None
        if not full:
            symbols = (
                getattr(self, "_symbols", None)
                if getattr(self, "_symbols_for", None) == id(s)
                else None
            )
        stacked = self.mode.currentData() == "stack"
        if full:
            shown, colours, shown_classes = self._shown()
            if shown is not None:
                extent = sc.extent_of(shown, s, cut)
                style = self.beyond_style.currentData()
                tint = None
                if style == "elements" and shown_classes is not None:
                    palette = np.array(
                        [QColor(sc.STYLES[k][0]).getRgbF()[:3] for k in sc.CLASS_KEYS], np.float32
                    )
                    tint = 0.6 * palette[shown_classes] + 0.4 * 0.45
                self.view_beyond = sc.beyond(
                    shown, s, extent, colours if style == "photo" else None, tint
                )
                self._extent = extent
                if not stacked:
                    self._draw_beyond(self.view_beyond)
            self._styled, self._symbols, self._symbols_for = styled, symbols, id(s)
        if stacked:
            if full:
                self._draw_stack()
        else:
            self._draw_cut(cut, styled, symbols)
        self._draw_marks(s)
        n_seg = len(cut.segments) or len(cut.points)
        what = (
            self._stack_summary()
            if stacked
            else (
                f"{n_seg:,} {'segments' if len(cut.segments) else 'points'} cut"
                + (f", {len(cut.loops)} closed" if cut.loops else "")
            )
        )
        self._summary = f"{s.name}: {what}  ·  classes from {scene.classes_from}"
        self.status.setText(self._summary)
        if self._fit_pending and full:
            self.fit()
            self._fit_pending = False
        self._emit_overlay(settled=full)

    # -- stacked plan ---------------------------------------------------------------------

    def _mode_changed(self, _index: int) -> None:
        stacked = self.mode.currentData() == "stack"
        for w in self.stack_widgets:
            w.setVisible(stacked)
        self._sync_stack_labels()
        self._update(full=True)

    def _sync_stack_labels(self) -> None:
        s = self.section
        horizontal = s is None or s.kind == "horizontal"
        self.stack_label.setText("Cuts over the ground from" if horizontal else "Cuts from")
        if (
            not horizontal
            and self.stack_from.value() >= 0
            and self.stack_to.value() > 0
            and self.stack_from.value() == 0.3
            and self.stack_to.value() == 2.4
        ):
            self.stack_from.setValue(-1.0)
            self.stack_to.setValue(1.0)

    def _stack_changed(self) -> None:
        if self.mode.currentData() == "stack":
            self._settle_timer.start()

    def _keep_changed(self, value: int) -> None:
        self.keep_label.setText(f"{value}%")
        if self._stack is not None and self.mode.currentData() == "stack":
            self._draw_stack(rebuild=False)

    def _offsets(self) -> np.ndarray:
        s, scene = self.section, self.scene_data
        a, b = sorted((self.stack_from.value(), self.stack_to.value()))
        step = max(self.stack_step.value(), 1e-3)
        values = np.arange(a, b + step / 2, step)[:400]
        if s.kind == "horizontal":
            return s.height - (scene.floor + values)  # offset t moves a plan down by t
        return values

    def _stack_summary(self) -> str:
        st = self._stack
        if st is None:
            return "stacked plan: nothing to cut"
        return (
            f"stacked plan of {len(st.offsets)} cuts, {len(self._polygons)} outlines kept where "
            f"{self.keep.value()}% or more pass"
        )

    def _draw_stack(self, rebuild: bool = True) -> None:
        from PySide6.QtWidgets import QApplication

        s, scene = self.section, self.scene_data
        extent = getattr(self, "_extent", None)
        if s is None or scene is None or extent is None:
            return
        source = self.source.currentData()
        offsets = self._offsets()
        key = (
            id(s),
            s.kind,
            s.height,
            s.x,
            s.y,
            s.angle,
            s.flip,
            tuple(np.round(offsets, 4)),
            extent,
            source,
            self.no_vegetation.isChecked(),
            id(scene),
        )
        if rebuild and key != self._stack_key:
            QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
            try:
                veg = sc.CLASS_INDEX["vegetation"]
                if source == "mesh":
                    keep = None
                    if self.no_vegetation.isChecked() and scene.face_class is not None:
                        keep = scene.face_class != veg
                    self._stack = sc.stack(scene.vertices, scene.faces, s, offsets, extent, keep)
                else:
                    pts = scene.points
                    if self.no_vegetation.isChecked() and scene.point_class is not None:
                        pts = pts[scene.point_class != veg]
                    self._stack = sc.stack_points(
                        pts, s, offsets, extent, max(scene.spacing * 1.5, 1e-6)
                    )
            finally:
                QApplication.restoreOverrideCursor()
            self._stack_key = key
        st = self._stack
        if st is None:
            return
        threshold = self.keep.value() / 100
        self._polygons = sc.simplify(st, threshold, min_area=(0.05 if scene.units == "m" else 0.0))
        grey = (255 - np.clip(st.persistence, 0, 1) * 170).astype(np.uint8)
        self._beyond_item.setPixmap(QPixmap.fromImage(_qimage(np.dstack([grey] * 3))))
        u0, _v0, u1, v1 = st.extent
        self._beyond_item.setScale((u1 - u0) / grey.shape[1])
        self._beyond_item.setPos(u0, -v1)
        self._points_item.setPixmap(QPixmap())
        path = QPainterPath()
        path.setFillRule(Qt.FillRule.OddEvenFill)
        for poly in self._polygons:
            path.moveTo(poly[0, 0], -poly[0, 1])
            for x, y in poly[1:]:
                path.lineTo(x, -y)
            path.closeSubpath()
        self._poche_item.setPath(path)
        self.status.setText(f"{s.name}: {self._stack_summary()}")

    def _draw_beyond(self, view: sc.Beyond) -> None:
        u0, _v0, u1, v1 = view.extent
        _h, w = view.image.shape[:2]
        self._beyond_item.setPixmap(QPixmap.fromImage(_qimage(view.image)))
        self._beyond_item.setScale((u1 - u0) / w)
        self._beyond_item.setPos(u0, -v1)
        self._extent = view.extent

    def _draw_cut(self, cut: sc.Cut, styled, symbols) -> None:
        fills: dict[str, QPainterPath] = {}
        for n, loop in enumerate(cut.loops):
            cls = (
                styled.loop_classes[n]
                if styled is not None and n < len(styled.loop_classes)
                else "cut"
            )
            if not sc.STYLES.get(cls, sc.STYLES["cut"])[2]:
                continue
            poche = fills.setdefault(cls, QPainterPath())
            poche.setFillRule(Qt.FillRule.OddEvenFill)
            poche.moveTo(loop[0, 0], -loop[0, 1])
            for x, y in loop[1:]:
                poche.lineTo(x, -y)
            poche.closeSubpath()
        self._poche_item.setPath(QPainterPath())
        for cls, poche in fills.items():
            item = self.graphics.addPath(
                poche, QPen(Qt.PenStyle.NoPen), QBrush(QColor(sc.STYLES[cls][2]))
            )
            item.setZValue(2)
            self._cut_items.append(item)
        classes = styled.classes if styled is not None else np.full(len(cut.segments), "cut")
        for cls in dict.fromkeys(classes.tolist()):
            path = QPainterPath()
            for a, b in cut.segments[classes == cls]:
                path.moveTo(a[0], -a[1])
                path.lineTo(b[0], -b[1])
            colour, stroke, _fill = sc.STYLES.get(cls, sc.STYLES["other"])
            item = self.graphics.addPath(path, _cosmetic(QColor(colour), max(1.5, stroke * 4)))
            item.setZValue(5)
            self._cut_items.append(item)
        for cls, poly in symbols or []:
            path = QPainterPath(QPointF(poly[0, 0], -poly[0, 1]))
            for x, y in poly[1:]:
                path.lineTo(x, -y)
            colour, _stroke, _fill = sc.STYLES.get(cls, sc.STYLES["other"])
            item = self.graphics.addPath(path, _cosmetic(QColor(colour), 1.5))
            item.setZValue(6)
            self._cut_items.append(item)
        if len(cut.points) and getattr(self, "_extent", None) is not None:
            u0, _v0, u1, v1 = self._extent
            h, w = (
                self.view_beyond.image.shape[:2] if self.view_beyond is not None else (1000, 1000)
            )
            scale = w / max(u1 - u0, 1e-12)
            px = ((cut.points[:, 0] - u0) * scale).astype(int)
            py = ((v1 - cut.points[:, 1]) * scale).astype(int)
            ok = (px >= 0) & (px < w) & (py >= 0) & (py < h)
            rgba = np.zeros((h, w, 4), np.uint8)
            classes = getattr(self, "_point_classes", None)
            if classes is not None and len(classes) == len(cut.points):
                colour = np.array(
                    [QColor(sc.STYLES.get(c, sc.STYLES["other"])[0]).getRgb() for c in classes[ok]],
                    np.uint8,
                )
            else:
                colour = np.tile(np.array([17, 17, 17, 255], np.uint8), (int(ok.sum()), 1))
            for dx in (0, 1):
                for dy in (0, 1):
                    xx, yy = np.clip(px[ok] + dx, 0, w - 1), np.clip(py[ok] + dy, 0, h - 1)
                    rgba[yy, xx] = colour
            self._points_item.setPixmap(QPixmap.fromImage(_qimage(rgba)))
            self._points_item.setScale((u1 - u0) / w)
            self._points_item.setPos(u0, -v1)
        else:
            self._points_item.setPixmap(QPixmap())

    def _draw_marks(self, s: sc.SectionDef) -> None:
        """The other sections, where they cut this one."""
        extent = getattr(self, "_extent", None)
        if extent is None:
            return
        u0, v0, u1, v1 = extent
        font = QFont()
        font.setPointSizeF(9)
        font.setBold(True)
        for other in self.sections:
            if other is s:
                continue
            if s.kind == "horizontal" and other.kind == "vertical":
                _o, u, _v, n = sc.axes(other)
                length = max(u1 - u0, v1 - v0)
                a = np.array([other.x, other.y]) - u[:2] * length
                b = np.array([other.x, other.y]) + u[:2] * length
                pa, pb = sc.to_paper(np.array([[*a, s.height], [*b, s.height]]), s)[0]
                line = QPainterPath(QPointF(pa[0], -pa[1]))
                line.lineTo(pb[0], -pb[1])
                # arrow: the looking direction, at both ends of what is on paper
                mid = np.array([other.x, other.y])
                for end in (-1, 1):
                    tip = mid + u[:2] * end * 0.45 * length
                    arrow_from = sc.to_paper(np.array([[*tip, s.height]]), s)[0][0]
                    arrow_to = sc.to_paper(
                        np.array([[*(tip + n[:2] * 0.03 * length), s.height]]), s
                    )[0][0]
                    line.moveTo(arrow_from[0], -arrow_from[1])
                    line.lineTo(arrow_to[0], -arrow_to[1])
                label_at = sc.to_paper(np.array([[*(mid + u[:2] * 0.47 * length), s.height]]), s)[
                    0
                ][0]
            elif s.kind == "vertical" and other.kind == "horizontal":
                line = QPainterPath(QPointF(u0, -other.height))
                line.lineTo(u1, -other.height)
                label_at = np.array([u0, other.height])
            else:
                continue
            item = self.graphics.addPath(line, _cosmetic(MARK_COLOUR, 1.2, Qt.PenStyle.DashDotLine))
            item.setZValue(8)
            text = QGraphicsSimpleTextItem(other.name)
            text.setBrush(QBrush(MARK_COLOUR))
            text.setFont(font)
            text.setFlag(QGraphicsSimpleTextItem.GraphicsItemFlag.ItemIgnoresTransformations)
            text.setPos(label_at[0], -label_at[1])
            text.setZValue(9)
            self.graphics.addItem(text)
            self._mark_items += [item, text]

    def fit(self) -> None:
        extent = getattr(self, "_extent", None)
        if extent is None:
            return
        u0, v0, u1, v1 = extent
        rect = QRectF(u0, -v1, u1 - u0, v1 - v0)
        self.graphics.setSceneRect(
            rect.adjusted(-rect.width(), -rect.height(), rect.width(), rect.height())
        )
        self.view.fitInView(rect, Qt.AspectRatioMode.KeepAspectRatio)

    def _emit_overlay(self, settled: bool) -> None:
        s, scene = self.section, self.scene_data
        if s is None or scene is None or self.cut is None:
            self.overlay_changed.emit(None)
            return
        quad = sc.plane_quad(s, scene.lo, scene.hi)
        clip = None
        if self.clip.isChecked():
            origin, _u, _v, n = sc.axes(s)
            point = (
                origin
                if s.kind == "vertical"
                else np.array([*(scene.lo[:2] + scene.hi[:2]) / 2, s.height])
            )
            clip = (point, -n)  # hide the near side: the one the section is looked at from
        self.overlay_changed.emit(
            {"quad": quad, "segments": sc.cut_in_3d(self.cut, s), "clip": clip, "settled": settled}
        )

    # -- export ---------------------------------------------------------------------------

    def _export(self, kind: str) -> None:
        s, scene = self.section, self.scene_data
        if s is None or scene is None or self.cut is None or self.pick_save_path is None:
            return
        name = f"{scene.title or 'section'} - {s.name}".replace("/", "_")
        path = self.pick_save_path(f"Export {s.name}", f"{name}.{kind}", kind)
        if path is None:
            return
        styled = getattr(self, "_styled", None)
        symbols = getattr(self, "_symbols", None)
        if self.mode.currentData() == "stack" and self._stack is not None:
            if kind == "svg":
                sc.export_stack_svg(
                    Path(path),
                    s,
                    self._stack,
                    self._polygons,
                    scene.units,
                    int(self.scale_box.currentData()),
                    f"{scene.title} — {s.name}",
                    self.keep.value() / 100,
                )
            else:
                sc.export_stack_dxf(Path(path), self._polygons)
            self.status.setText(f"Exported {path}")
            return
        if kind == "svg":
            sc.export_svg(
                Path(path),
                s,
                self.cut,
                self.view_beyond,
                scene.units,
                int(self.scale_box.currentData()),
                title=f"{scene.title} — {s.name}",
                styled=styled,
                symbols=symbols,
            )
        else:
            sc.export_dxf(Path(path), s, self.cut, styled, symbols)
        self.status.setText(f"Exported {path}")
