"""Measurements in the map view: draw a line for its profile, a polygon
for its area and volume, and contour lines from the DEM; each with its
numbers in a small window and an export.

Drawing: click adds a point, double-click (or Enter) finishes,
right-click takes the last point back, Esc cancels. The view still pans
with a drag and zooms with the wheel.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from pathlib import Path

import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QColor, QFont, QPainter, QPainterPath, QPen, QPolygonF
from PySide6.QtWidgets import (
    QComboBox,
    QDialog,
    QDoubleSpinBox,
    QFormLayout,
    QGraphicsPathItem,
    QGraphicsScene,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QPushButton,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from hylomorph.reconstruction import measure
from hylomorph.reconstruction.mapping import DemInfo

LINE_COLOUR = QColor("#ff2d95")
POLY_COLOUR = QColor("#ffb000")
CONTOUR_COLOUR = QColor("#5a3a1a")


def _pen(colour: QColor, width: float = 2.0, dash: bool = False) -> QPen:
    pen = QPen(colour, width)
    pen.setCosmetic(True)
    if dash:
        pen.setStyle(Qt.PenStyle.DashLine)
    return pen


def length_text(value: float, units: str) -> str:
    if units != "m":
        return f"{value:.4g} units"
    return f"{value * 100:.1f} cm" if abs(value) < 1 else f"{value:,.2f} m"


def area_text(value: float, units: str) -> str:
    if units != "m":
        return f"{value:.4g} units²"
    return f"{value / 10000:,.3f} ha ({value:,.1f} m²)" if value >= 10000 else f"{value:,.2f} m²"


def volume_text(value: float, units: str) -> str:
    return f"{value:,.2f} m³" if units == "m" else f"{value:.4g} units³"


# --------------------------------------------------------------------- profile


class ProfileChart(QWidget):
    def __init__(self, prof: measure.Profile, units: str) -> None:
        super().__init__()
        self.prof = prof
        self.units = units
        self.setMinimumSize(640, 280)
        self.setMouseTracking(True)
        self.hover: float | None = None

    def _area(self) -> QRectF:
        return QRectF(70, 15, self.width() - 90, self.height() - 55)

    def mouseMoveEvent(self, event) -> None:
        area = self._area()
        t = (event.position().x() - area.left()) / max(area.width(), 1)
        self.hover = min(max(t, 0.0), 1.0) * self.prof.length if 0 <= t <= 1 else None
        self.update()

    def paintEvent(self, _event) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.fillRect(self.rect(), QColor("white"))
        area = self._area()
        z = self.prof.z
        ok = np.isfinite(z)
        if not ok.any():
            p.drawText(area, Qt.AlignmentFlag.AlignCenter, "No heights under the line")
            return
        lo, hi = float(np.nanmin(z)), float(np.nanmax(z))
        pad = max((hi - lo) * 0.1, 1e-3)
        lo, hi = lo - pad, hi + pad
        length = max(self.prof.length, 1e-9)

        def at(d: float, h: float) -> QPointF:
            return QPointF(
                area.left() + d / length * area.width(),
                area.bottom() - (h - lo) / (hi - lo) * area.height(),
            )

        p.setPen(_pen(QColor("#ddd"), 1))
        p.setFont(QFont("DejaVu Sans", 8))
        step = measure.nice_interval(lo, hi, 5)
        h = math.ceil(lo / step) * step
        while h <= hi:
            y = at(0, h).y()
            p.setPen(_pen(QColor("#e4e4e4"), 1))
            p.drawLine(QPointF(area.left(), y), QPointF(area.right(), y))
            p.setPen(QColor("#555"))
            p.drawText(
                QRectF(0, y - 8, 64, 16),
                Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter,
                f"{h:g}",
            )
            h += step
        dstep = measure.nice_interval(0, length, 8)
        d = 0.0
        while d <= length + 1e-9:
            x = at(d, lo).x()
            p.drawText(
                QRectF(x - 40, area.bottom() + 4, 80, 16), Qt.AlignmentFlag.AlignHCenter, f"{d:g}"
            )
            d += dstep
        p.drawText(
            QRectF(area.left(), self.height() - 18, area.width(), 16),
            Qt.AlignmentFlag.AlignHCenter,
            f"distance ({self.units})",
        )
        for v in self.prof.vertices[1:-1]:
            p.setPen(_pen(QColor("#bbb"), 1, dash=True))
            p.drawLine(at(v, lo), at(v, hi))
        path = QPainterPath()
        fill = QPolygonF()
        started = False
        for d, h in zip(self.prof.distance, z, strict=True):
            if not np.isfinite(h):
                started = False
                continue
            point = at(float(d), float(h))
            if started:
                path.lineTo(point)
            else:
                path.moveTo(point)
                started = True
            fill.append(point)
        p.setPen(_pen(QColor("#2c6fbb"), 2))
        p.drawPath(path)
        p.setPen(_pen(QColor("#888"), 1))
        p.drawRect(area)
        if self.hover is not None:
            i = int(np.searchsorted(self.prof.distance, self.hover))
            i = min(max(i, 0), len(z) - 1)
            x = at(float(self.prof.distance[i]), lo).x()
            p.setPen(_pen(QColor("#ff2d95"), 1))
            p.drawLine(QPointF(x, area.top()), QPointF(x, area.bottom()))
            text = f"{self.prof.distance[i]:.2f}: " + (
                f"{z[i]:.3f}" if np.isfinite(z[i]) else "no height"
            )
            p.setPen(QColor("black"))
            p.drawText(QPointF(min(x + 6, area.right() - 120), area.top() + 14), text)


class ProfileDialog(QDialog):
    def __init__(
        self, parent: QWidget, prof: measure.Profile, units: str, save: Callable[[str, str], None]
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("Profile")
        self.prof = prof
        layout = QVBoxLayout(self)
        layout.addWidget(ProfileChart(prof, units), 1)
        valid = prof.z[np.isfinite(prof.z)]
        rows = [
            ("Length (flat)", length_text(prof.length, units)),
            ("Length over the ground", length_text(prof.surface_length, units)),
            (
                "Climb / descent",
                f"{length_text(prof.climb, units)} / {length_text(prof.descent, units)}",
            ),
        ]
        if len(valid):
            rows += [
                ("Lowest / highest", f"{valid.min():.3f} / {valid.max():.3f}"),
                (
                    "Start → end",
                    (
                        f"{valid[0]:.3f} → {valid[-1]:.3f} (slope "
                        f"{(valid[-1] - valid[0]) / max(prof.length, 1e-9) * 100:+.1f}%)"
                    ),
                ),
            ]
        form = QFormLayout()
        for k, v in rows:
            form.addRow(k, QLabel(v))
        layout.addLayout(form)
        buttons = QHBoxLayout()
        export = QPushButton("Export CSV…")
        export.clicked.connect(lambda: save("profile.csv", prof.to_csv()))
        buttons.addWidget(export)
        buttons.addStretch(1)
        close = QPushButton("Close")
        close.clicked.connect(self.close)
        buttons.addWidget(close)
        layout.addLayout(buttons)
        self.resize(760, 470)


# ---------------------------------------------------------------------- volume


class VolumeDialog(QDialog):
    def __init__(
        self,
        parent: QWidget,
        z: np.ndarray,
        info: DemInfo,
        polygon: np.ndarray,
        units: str,
        save: Callable[[str, str], None],
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("Area and Volume")
        self.z, self.info, self.polygon, self.units, self.save = z, info, polygon, units, save
        layout = QVBoxLayout(self)
        form = QFormLayout()
        self.base = QComboBox()
        self.base.addItems(measure.BASES)
        self.base.setToolTip(
            "The surface the volume is measured from: a plane fitted to the heights along the "
            "outline (a stockpile on sloping ground), their mean, the lowest of them, or a typed "
            "level"
        )
        form.addRow("Base", self.base)
        self.level = QDoubleSpinBox()
        self.level.setRange(-1e6, 1e6)
        self.level.setDecimals(3)
        self.level.setEnabled(False)
        form.addRow("Custom level", self.level)
        layout.addLayout(form)
        self.result = QLabel()
        self.result.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        layout.addWidget(self.result)
        buttons = QHBoxLayout()
        export = QPushButton("Export CSV…")
        export.clicked.connect(self._export)
        buttons.addWidget(export)
        buttons.addStretch(1)
        close = QPushButton("Close")
        close.clicked.connect(self.close)
        buttons.addWidget(close)
        layout.addLayout(buttons)
        self.base.currentTextChanged.connect(self._update)
        self.level.valueChanged.connect(self._update)
        self.value: measure.VolumeResult | None = None
        self._update()

    def _update(self) -> None:
        custom = self.base.currentText() == "Custom level"
        self.level.setEnabled(custom)
        try:
            self.value = measure.volume(
                self.z,
                self.info,
                self.polygon,
                self.base.currentText(),
                self.level.value() if custom else None,
            )
        except ValueError as exc:
            self.value = None
            self.result.setText(str(exc))
            return
        v, u = self.value, self.units
        if not custom and v.base_level is not None:
            self.level.blockSignals(True)
            self.level.setValue(v.base_level)
            self.level.blockSignals(False)
        lines = [
            f"<b>Area</b> {area_text(v.area, u)} &nbsp; over the ground {area_text(v.surface_area, u)}",
            f"<b>Perimeter</b> {length_text(v.perimeter, u)}",
            f"<b>Volume above the base</b> (cut) {volume_text(v.cut, u)}",
            f"<b>Volume below the base</b> (fill) {volume_text(v.fill, u)}",
            f"<b>Net</b> {volume_text(v.net, u)}",
        ]
        if v.covered < 0.999:
            lines.append(
                f"<span style='color:#c0392b'>Only {v.covered * 100:.0f}% of the polygon has heights: the "
                "volume misses the rest.</span>"
            )
        self.result.setText("<br>".join(lines))

    def _export(self) -> None:
        if self.value is None:
            return
        v = self.value
        rows = [
            "quantity,value,units",
            f"area,{v.area:.4f},{self.units}2",
            f"surface_area,{v.surface_area:.4f},{self.units}2",
            f"perimeter,{v.perimeter:.4f},{self.units}",
            f"cut,{v.cut:.4f},{self.units}3",
            f"fill,{v.fill:.4f},{self.units}3",
            f"net,{v.net:.4f},{self.units}3",
            f"base,{v.base},",
            f"base_level,{v.base_level if v.base_level is not None else ''},{self.units}",
            f"covered,{v.covered:.4f},",
            "",
            "vertex,x,y",
        ]
        rows += [f"{i},{x:.4f},{y:.4f}" for i, (x, y) in enumerate(self.polygon)]
        self.save("volume.csv", "\n".join(rows) + "\n")


# -------------------------------------------------------------------- contours


class ContoursDialog(QDialog):
    def __init__(
        self,
        parent: QWidget,
        z: np.ndarray,
        info: DemInfo,
        units: str,
        epsg: int | None,
        show: Callable[[list[measure.Contour]], None],
        export: Callable[[str, Callable[[Path], None]], None],
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("Contour Lines")
        self.z, self.info, self.units, self.epsg, self.show_lines, self.export = (
            z,
            info,
            units,
            epsg,
            show,
            export,
        )
        self.lines: list[measure.Contour] = []
        layout = QVBoxLayout(self)
        form = QFormLayout()
        valid = z[(z != -32767.0) & np.isfinite(z)]
        lo, hi = (float(valid.min()), float(valid.max())) if len(valid) else (0.0, 1.0)
        self.interval = QDoubleSpinBox()
        self.interval.setRange(0.001, 1e5)
        self.interval.setDecimals(3)
        self.interval.setValue(measure.nice_interval(lo, hi))
        self.interval.setSuffix(f" {units}")
        form.addRow("Interval", self.interval)
        self.major = QSpinBox()
        self.major.setRange(1, 50)
        self.major.setValue(5)
        form.addRow("Major line every", self.major)
        self.smoothing = QDoubleSpinBox()
        self.smoothing.setRange(0, 20)
        self.smoothing.setValue(2.0)
        self.smoothing.setSuffix(" cells")
        self.smoothing.setToolTip("Smooth the DEM first: noise and small objects make ragged lines")
        form.addRow("Smoothing", self.smoothing)
        form.addRow("Heights", QLabel(f"{lo:.2f} … {hi:.2f} {units}"))
        layout.addLayout(form)
        self.info_label = QLabel()
        layout.addWidget(self.info_label)
        buttons = QHBoxLayout()
        build = QPushButton("Generate")
        build.setDefault(True)
        build.clicked.connect(self._build)
        buttons.addWidget(build)
        dxf = QPushButton("Export DXF…")
        dxf.clicked.connect(lambda: self._export("dxf"))
        buttons.addWidget(dxf)
        gj = QPushButton("Export GeoJSON…")
        gj.clicked.connect(lambda: self._export("geojson"))
        buttons.addWidget(gj)
        buttons.addStretch(1)
        close = QPushButton("Close")
        close.clicked.connect(self.close)
        buttons.addWidget(close)
        layout.addLayout(buttons)
        self._build()

    def _build(self) -> None:
        try:
            self.lines = measure.contours(
                self.z, self.info, self.interval.value(), self.major.value(), self.smoothing.value()
            )
        except ValueError as exc:
            QMessageBox.warning(self, "Contour Lines", str(exc))
            return
        levels = sorted({c.level for c in self.lines})
        points = sum(len(c.points) for c in self.lines)
        self.info_label.setText(
            f"{len(self.lines):,} lines on {len(levels)} levels, {points:,} points"
            + (f" ({levels[0]:g} … {levels[-1]:g})" if levels else "")
        )
        self.show_lines(self.lines)

    def _export(self, kind: str) -> None:
        if not self.lines:
            return
        if kind == "dxf":
            self.export("contours.dxf", lambda path: measure.contours_dxf(self.lines, path))
        else:
            self.export(
                "contours.geojson",
                lambda path: measure.contours_geojson(self.lines, path, self.epsg),
            )


# ------------------------------------------------------------------- drawing


class Drawing:
    """The shape being drawn and those finished, on the map scene
    (scene y = -north)."""

    def __init__(
        self,
        scene: QGraphicsScene,
        on_finish: Callable[[str, np.ndarray], None],
        on_status: Callable[[str], None],
        units: str,
    ) -> None:
        self.scene = scene
        self.on_finish = on_finish
        self.on_status = on_status
        self.units = units
        self.mode: str | None = None
        self.points: list[QPointF] = []
        self.cursor: QPointF | None = None
        self.item: QGraphicsPathItem | None = None
        self.finished: list[QGraphicsPathItem] = []
        self.contour_items: list[QGraphicsPathItem] = []

    def start(self, mode: str) -> None:
        self.cancel()
        self.mode = mode
        self.on_status(
            "Click to add points; double-click or Enter finishes, right-click undoes, Esc cancels."
        )

    def cancel(self) -> None:
        self.mode = None
        self.points = []
        if self.item is not None:
            self.scene.removeItem(self.item)
            self.item = None

    def clear(self) -> None:
        self.cancel()
        for item in self.finished + self.contour_items:
            self.scene.removeItem(item)
        self.finished = []
        self.contour_items = []

    def click(self, point: QPointF) -> None:
        if self.mode is None:
            return
        self.points.append(point)
        self._redraw()

    def undo(self) -> None:
        if self.points:
            self.points.pop()
            self._redraw()

    def move(self, point: QPointF) -> None:
        if self.mode is not None and self.points:
            self.cursor = point
            self._redraw()

    def finish(self) -> None:
        if self.mode is None:
            return
        need = 2 if self.mode == "line" else 3
        if len(self.points) < need:
            self.on_status(f"Draw at least {need} points.")
            return
        mode, pts = self.mode, np.array([[p.x(), -p.y()] for p in self.points])
        self.cursor = None
        self._redraw(final=True)
        self.finished.append(self.item)
        self.item = None
        self.mode = None
        self.points = []
        self.on_finish(mode, pts)

    def _redraw(self, final: bool = False) -> None:
        path = QPainterPath()
        pts = list(self.points) + ([self.cursor] if self.cursor is not None and not final else [])
        if pts:
            path.moveTo(pts[0])
            for p in pts[1:]:
                path.lineTo(p)
            if self.mode == "polygon" and len(pts) > 2:
                path.closeSubpath()
        colour = LINE_COLOUR if self.mode == "line" else POLY_COLOUR
        if self.item is None:
            self.item = self.scene.addPath(path, _pen(colour, 2.5))
            self.item.setZValue(20)
            if self.mode == "polygon":
                fill = QColor(colour)
                fill.setAlpha(50)
                self.item.setBrush(fill)
        else:
            self.item.setPath(path)
        flat = np.array([[p.x(), -p.y()] for p in pts])
        if len(flat) >= 2:
            if self.mode == "line":
                self.on_status(f"Length {length_text(measure.polyline_length(flat), self.units)}")
            elif len(flat) >= 3:
                self.on_status(
                    f"Area {area_text(measure.polygon_area(flat), self.units)}, perimeter "
                    f"{length_text(measure.polyline_length(flat, closed=True), self.units)}"
                )

    def show_contours(self, lines: list[measure.Contour]) -> None:
        for item in self.contour_items:
            self.scene.removeItem(item)
        self.contour_items = []
        for major in (False, True):
            path = QPainterPath()
            for c in lines:
                if c.major != major or len(c.points) < 2:
                    continue
                path.moveTo(QPointF(c.points[0, 0], -c.points[0, 1]))
                for x, y in c.points[1:]:
                    path.lineTo(QPointF(x, -y))
                if c.closed:
                    path.closeSubpath()
            item = self.scene.addPath(path, _pen(CONTOUR_COLOUR, 1.8 if major else 0.8))
            item.setZValue(15)
            self.contour_items.append(item)
