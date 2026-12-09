"""Drawing Studio: the model drawn as an elevation or in perspective, its
layers (photo, shadows, outline, structure, ornament, surface lines) and
its recognised parts each shown, faded or hidden, the light moved live."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace
from pathlib import Path

import numpy as np
from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QImage, QPixmap
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QFileDialog,
    QFormLayout,
    QGraphicsScene,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QScrollArea,
    QSlider,
    QSplitter,
    QVBoxLayout,
    QWidget,
)

from hylomorph.reconstruction import drawing_studio as ds
from hylomorph.ui.maps import _ZoomView
from hylomorph.ui.stratigraphy_panel import StratigraphyPanel

LAYERS = (
    ("photo", "Photo"),
    ("shadows", "Shadows"),
    ("units", "Units (stratigraphy)"),
    ("shapes", "Shapes"),
    ("outline", "Outline"),
    ("structure", "Structure"),
    ("ornament", "Ornament"),
    ("surface", "Surface lines"),
)


class _PickView(_ZoomView):
    """The zooming view, telling where a click (not a drag) fell."""

    def __init__(self, scene: QGraphicsScene, clicked: Callable[[float, float], None]) -> None:
        super().__init__(scene)
        self.clicked = clicked
        self._pressed = None
        #: Fit the drawing whenever the view is resized, until the user
        #: zooms or pans (a tab is laid out after the drawing is set).
        self.auto_fit = True

    def fit(self) -> None:
        items = self.scene().items()
        if items:
            self.fitInView(items[-1], Qt.AspectRatioMode.KeepAspectRatio)

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        if self.auto_fit:
            self.fit()

    def wheelEvent(self, event) -> None:
        self.auto_fit = False
        super().wheelEvent(event)

    def mousePressEvent(self, event) -> None:
        self._pressed = event.position()
        super().mousePressEvent(event)

    def mouseReleaseEvent(self, event) -> None:
        super().mouseReleaseEvent(event)
        if self._pressed is not None and (event.position() - self._pressed).manhattanLength() < 4:
            at = self.mapToScene(event.position().toPoint())
            self.clicked(at.x(), at.y())
        elif self._pressed is not None:
            self.auto_fit = False  # panned
        self._pressed = None


PREVIEW_STEP = 3  # shadows traced on every 3rd pixel while the light moves


def _slider(lo: int, hi: int, value: int) -> QSlider:
    s = QSlider(Qt.Orientation.Horizontal)
    s.setRange(lo, hi)
    s.setValue(value)
    return s


def _qimage(rgb: np.ndarray) -> QImage:
    rgb = np.ascontiguousarray(rgb)
    h, w = rgb.shape[:2]
    return QImage(rgb.data, w, h, 3 * w, QImage.Format.Format_RGB888).copy()


class DrawingStudio(QDialog):
    """`rebuild(settings, studio)` asks the main window to draw again
    from another view or projection (a background stage) and to call
    `set_studio` with the result."""

    def __init__(
        self,
        parent: QWidget,
        studio: ds.Studio,
        title: str,
        rebuild: Callable[[ds.StudioSettings, ds.Studio], None],
        out_dir: Path,
        on_reveal: Callable[[Path], None] | None = None,
        find_shapes: Callable[[ds.Studio], None] | None = None,
        open_tab: Callable | None = None,
        look: ds.Look | None = None,
    ) -> None:
        """`out_dir`: the studio's folder in the project, where it keeps
        itself (saved a moment after each change, and when closed);
        `open_tab(key, widget, title)` shows a window in the main window's
        tabs; `look`: how it was left."""
        super().__init__(parent)
        self.setWindowTitle(f"Drawing Studio — {title}")
        self.setWindowFlag(Qt.WindowType.WindowMaximizeButtonHint, True)
        self.resize(1500, 900)
        self.rebuild, self.out_dir, self.on_reveal = rebuild, out_dir, on_reveal
        self.find_shapes = find_shapes
        self.open_tab = open_tab
        self.look = look or ds.Look()
        self._autosave = QTimer(self)
        self._autosave.setSingleShot(True)
        self._autosave.setInterval(1500)
        self._autosave.timeout.connect(self.keep)
        self._inks: dict = {}
        self._fit_next = True

        self.scene = QGraphicsScene(self)
        self.view = _PickView(self.scene, self._clicked)
        self.item = self.scene.addPixmap(QPixmap())
        self.item.setTransformationMode(Qt.TransformationMode.SmoothTransformation)

        panel = QWidget()
        side = QVBoxLayout(panel)
        side.addWidget(self._view_box())
        side.addWidget(self._light_box())
        side.addWidget(self._layers_box())
        self.parts_box = QGroupBox("Parts")
        self.parts_layout = QVBoxLayout(self.parts_box)
        side.addWidget(self.parts_box)
        self.strat_panel = StratigraphyPanel(
            self._group_units, self._units_changed, self._unit_picked, open_tab=open_tab
        )
        side.addWidget(self.strat_panel)
        side.addStretch(1)
        buttons = QHBoxLayout()
        fit = QPushButton("Fit")
        fit.clicked.connect(self.fit)
        save = QPushButton("Export…")
        save.setToolTip(
            "drawing.png as shown, each layer as a PNG, the lines as SVG and DXF (true scale "
            "for an orthographic view), the units and the Harris matrix, to a folder of your "
            "choice (the studio itself is kept with the project as you work)"
        )
        save.clicked.connect(self.save)
        buttons.addWidget(fit)
        buttons.addWidget(save)
        side.addLayout(buttons)
        scroll = QScrollArea()
        scroll.setWidget(panel)
        scroll.setWidgetResizable(True)
        scroll.setMinimumWidth(380)

        split = QSplitter()
        split.addWidget(self.view)
        split.addWidget(scroll)
        split.setStretchFactor(0, 1)
        layout = QVBoxLayout(self)
        layout.addWidget(split)

        self._light_timer = QTimer(self)
        self._light_timer.setSingleShot(True)
        self._light_timer.setInterval(350)
        self._light_timer.timeout.connect(lambda: self._relight(1))
        self._restore_look = look is not None
        self.set_studio(studio)

    # ---------------------------------------------------------------- panels

    def _view_box(self) -> QGroupBox:
        box = QGroupBox("View")
        form = QFormLayout(box)
        self.view_combo = QComboBox()
        self.view_combo.addItem("Front: square to the façade", "Front")
        self.view_combo.addItem("As in the viewport", "Current")
        self.projection = QComboBox()
        self.projection.addItem("Orthographic (elevation)", "orthographic")
        self.projection.addItem("Perspective (vanishing point)", "perspective")
        self.fov = _slider(10, 90, 40)
        self.fov.setToolTip("Field of view: wider brings the eye nearer and the vanishing stronger")
        self.vp_x = _slider(-100, 100, 0)
        self.vp_y = _slider(-100, 100, 0)
        for s in (self.vp_x, self.vp_y):
            s.setToolTip("Where the eye stands before the façade: where lines going away meet")
        self.size_combo = QComboBox()
        for px in (1600, 2400, 3200, 4800):
            self.size_combo.addItem(f"{px} px", px)
        self.detail = QComboBox()
        from hylomorph.reconstruction.drawing import DETAIL_LEVELS

        self.detail.addItems(list(DETAIL_LEVELS))
        redraw = QPushButton("Draw again")
        redraw.setToolTip(
            "See the model again from this view (a few seconds; the layers are recomputed)"
        )
        redraw.clicked.connect(self._redraw)
        self.projection.currentIndexChanged.connect(self._perspective_controls)
        self.view_combo.currentIndexChanged.connect(self._perspective_controls)
        form.addRow("From:", self.view_combo)
        form.addRow("Projection:", self.projection)
        form.addRow("Field of view:", self.fov)
        form.addRow("Vanishing point ←→:", self.vp_x)
        form.addRow("Vanishing point ↓↑:", self.vp_y)
        form.addRow("Size:", self.size_combo)
        form.addRow("Surface detail:", self.detail)
        form.addRow(redraw)
        self._perspective_controls()
        return box

    def _perspective_controls(self) -> None:
        free = (
            self.projection.currentData() == "perspective"
            and self.view_combo.currentData() == "Front"
        )
        for w in (self.fov, self.vp_x, self.vp_y):
            w.setEnabled(free)

    def _light_box(self) -> QGroupBox:
        box = QGroupBox("Light")
        form = QFormLayout(box)
        self.light_angle = _slider(0, 359, int(ds.DEFAULT_LIGHT_ANGLE))
        self.light_angle.setToolTip(
            "Where the light comes from in the picture: 0 right, 90 above, "
            "135 upper left (the convention), 180 left"
        )
        self.light_elev = _slider(5, 85, round(ds.DEFAULT_LIGHT_ELEVATION))
        self.light_elev.setToolTip("How far the light comes from in front: low = long shadows")
        self.light_label = QLabel()
        classic = QPushButton("Classic 45°")
        classic.setToolTip(
            "From the upper left along a cube's diagonal: every shadow as long as the depth "
            "that casts it"
        )
        classic.clicked.connect(self._classic_light)
        for s in (self.light_angle, self.light_elev):
            s.valueChanged.connect(self._light_moved)
        form.addRow("From:", self.light_angle)
        form.addRow("Height:", self.light_elev)
        form.addRow(self.light_label, classic)
        return box

    def _layers_box(self) -> QGroupBox:
        box = QGroupBox("Layers")
        form = QFormLayout(box)
        self.layer_widgets = {}
        for key, name in LAYERS:
            check = QCheckBox(name)
            value = getattr(self.look, key)
            check.setChecked(value > 0)
            slider = _slider(0, 100, round((value if value > 0 else 1.0) * 100))
            check.toggled.connect(self._look_changed)
            slider.valueChanged.connect(self._look_changed)
            self.layer_widgets[key] = (check, slider)
            form.addRow(check, slider)
        self.sepia = QCheckBox("Ornament in sepia")
        self.sepia.setChecked(self.look.sepia_ornament)
        self.sepia.toggled.connect(self._look_changed)
        self.show_parts = QCheckBox("Show the parts found")
        self.show_parts.toggled.connect(self._refresh)
        self.widths = {}
        for key, label in (("structure", "Structure width"), ("ornament", "Ornament width")):
            s = _slider(1, 8, 3 if key == "structure" else 1)
            s.valueChanged.connect(self._widths_changed)
            self.widths[key] = s
            form.addRow(label + ":", s)
        form.addRow(self.sepia)
        form.addRow(self.show_parts)
        return box

    def _vocabulary(self):
        """(entries, kind of each name) of the shapes when found, else of the parts."""
        from hylomorph.reconstruction import parts as el
        from hylomorph.reconstruction import shapes as sh

        return sh.VOCABULARY if self.studio.layers.shapes else el.VOCABULARY

    def _named(self) -> dict[str, list]:
        """name -> [(kind, area share)] of the shapes, else of the parts."""
        layers = self.studio.layers
        out: dict[str, list] = {}
        if layers.shapes:
            total = max(int(layers.render.valid.sum()), 1)
            for shape in layers.shapes:
                out.setdefault(shape.name, []).append((shape.kind, shape.area / total))
        elif layers.elements is not None:
            for e in layers.elements.elements:
                out.setdefault(e.name, []).append((e.kind, e.area))
        return out

    def _fill_parts(self) -> None:
        while self.parts_layout.count():
            w = self.parts_layout.takeAt(0).widget()
            if w is not None:
                w.setParent(None)  # gone now, not at the next event loop turn
                w.deleteLater()
        self.part_widgets = {}
        from hylomorph import ai
        from hylomorph.reconstruction import parts as el

        layers = self.studio.layers
        if self.find_shapes is not None and ai.is_available():
            again = bool(layers.shapes)
            button = QPushButton(
                "Find the shapes again" if again else "Find the shapes (closed outlines)…"
            )
            button.setToolTip(
                "Every object as a closed shape: each ashlar, a door's leaves, a plate, a plaque, a "
                "knob; nested (the knob in its leaf), fitted as rectangles, circles or polygons, and "
                "named. SAM 2 and SigLIP 2 on the GPU: a few minutes (weights download once)."
            )
            button.clicked.connect(lambda: self.find_shapes(self.studio))
            self.parts_layout.addWidget(button)
        named = self._named()
        if not named:
            self.parts_layout.addWidget(
                QLabel("No parts recognised" if ai.is_available() else ai.missing_reason())
            )
            return
        what = f"{len(layers.shapes)} shapes" if layers.shapes else "What the AI recognised"
        self.parts_layout.addWidget(
            QLabel(
                f"<small>{what}: fade or hide them by name (what a hidden shape "
                "holds goes with it); pick another name if one is wrong.</small>"
            )
        )
        vocabulary = self._vocabulary()
        for kind in el.KINDS:
            rows = [(n, items) for n, items in named.items() if items[0][0] == kind]
            if not rows:
                continue
            self.parts_layout.addWidget(QLabel(f"<b>{el.KIND_NAMES[kind]}</b>"))
            for name, items in sorted(rows, key=lambda r: -sum(a for _k, a in r[1])):
                row = QWidget()
                h = QHBoxLayout(row)
                h.setContentsMargins(0, 0, 0, 0)
                count = f"{len(items)} × " if layers.shapes and len(items) > 1 else ""
                share = 100 * sum(a for _k, a in items)
                check = QCheckBox(
                    f"{count}{name} ({share:.0f}%)"
                    if share >= 1
                    else f"{count}{name} ({share:.1f}%)"
                )
                check.setChecked(self.look.elements.get(name, 1.0) > 0)
                slider = _slider(0, 100, int(100 * (self.look.elements.get(name, 1.0) or 1.0)))
                slider.setMaximumWidth(110)
                rename = QComboBox()
                rename.addItem("Rename…", None)
                for other, _k, _p in vocabulary:
                    if other != name:
                        rename.addItem(other, other)
                rename.setMaximumWidth(110)
                rename.activated.connect(
                    lambda _i, n=name, c=rename: self._rename(n, c.currentData())
                )
                check.toggled.connect(self._parts_changed)
                slider.valueChanged.connect(self._parts_changed)
                h.addWidget(check, 1)
                h.addWidget(slider)
                h.addWidget(rename)
                self.parts_layout.addWidget(row)
                self.part_widgets[name] = (check, slider)

    def set_shapes(self, shapes: list) -> None:
        """The shapes found for the current view."""
        self.studio.layers.set_shapes(shapes)
        self.look.elements = {}
        self._hidden = set()
        self.studio.layers.outline_shown({})
        for k in ("shapes", "shapes_ornament", "outline", "units"):
            self._inks.pop(k, None)
        self.look.selected_unit = None
        self.strat_panel.set_strat(None, bool(shapes))
        self._fill_parts()
        self._refresh()

    # ---------------------------------------------------------- stratigraphy

    def _group_units(self) -> None:
        from PySide6.QtWidgets import QApplication

        QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        try:
            self.studio.layers.strat = ds.group_studio_units(self.studio)
        finally:
            QApplication.restoreOverrideCursor()
        self.look.selected_unit = None
        self.strat_panel.set_strat(self.studio.layers.strat, True)
        check, _slider = self.layer_widgets["units"]
        check.setChecked(True)
        self._units_changed()

    def _units_changed(self) -> None:
        self._inks.pop("units", None)
        self._refresh()

    def _unit_picked(self, number: int | None) -> None:
        self.look.selected_unit = number
        self._units_changed()

    def _clicked(self, x: float, y: float) -> None:
        """A click on the drawing picks the unit there."""
        strat = self.studio.layers.strat
        if strat is None or self.look.units <= 0:
            return
        labels = strat.label_map(self.studio.layers.render.valid.shape)
        h, w = labels.shape
        if 0 <= x < w and 0 <= y < h and labels[int(y), int(x)] > 0:
            self.strat_panel.pick(int(labels[int(y), int(x)]))

    # ---------------------------------------------------------------- state

    def set_studio(self, studio: ds.Studio) -> None:
        self.studio = studio
        s = studio.layers.settings
        if self.size_combo.findData(s.long_side) < 0:
            self.size_combo.addItem(f"{s.long_side} px", s.long_side)
        for combo, value in (
            (self.view_combo, s.view),
            (self.projection, s.projection),
            (self.size_combo, s.long_side),
        ):
            combo.blockSignals(True)
            combo.setCurrentIndex(max(0, combo.findData(value)))
            combo.blockSignals(False)
        self.detail.setCurrentText(s.detail)
        self.fov.setValue(int(s.fov))
        self.vp_x.setValue(int(s.vanishing[0] * 100))
        self.vp_y.setValue(int(s.vanishing[1] * 100))
        self._perspective_controls()
        self._inks = {}
        self._fit_next = True
        if self._restore_look:  # opened again: as it was left
            self._restore_look = False
            self._show_look()
        else:
            self.look.selected_unit = None
        self.strat_panel.set_strat(studio.layers.strat, bool(studio.layers.shapes))
        self.strat_panel.pick(self.look.selected_unit)
        self._fill_parts()
        self._show_light_label()
        self._refresh()

    def _show_look(self) -> None:
        """The controls set to the look and light the studio was kept with."""
        for key, (check, slider) in self.layer_widgets.items():
            value = getattr(self.look, key)
            for w in (check, slider):
                w.blockSignals(True)
            check.setChecked(value > 0)
            if value > 0:
                slider.setValue(round(value * 100))
            for w in (check, slider):
                w.blockSignals(False)
        self.sepia.blockSignals(True)
        self.sepia.setChecked(self.look.sepia_ornament)
        self.sepia.blockSignals(False)
        s = self.studio.layers.settings
        for key, value in (("structure", s.structure_px), ("ornament", s.ornament_px)):
            self.widths[key].blockSignals(True)
            self.widths[key].setValue(value)
            self.widths[key].blockSignals(False)
        angle, elev = self.studio.light_angles
        for slider, value in ((self.light_angle, angle), (self.light_elev, elev)):
            slider.blockSignals(True)
            slider.setValue(round(value))
            slider.blockSignals(False)
        self._hidden = {n for n, v in self.look.elements.items() if v == 0}
        self.studio.layers.outline_shown(self.look.elements)

    # ------------------------------------------------------------- keeping

    def keep(self) -> None:
        """Save the studio in its folder (the project keeps it)."""
        self._autosave.stop()
        if getattr(self, "studio", None) is None:
            return
        from hylomorph.reconstruction import studio_session

        try:
            studio_session.save(self.studio, self.look, self.out_dir)
        except (OSError, ValueError) as exc:
            import logging

            logging.getLogger(__name__).warning(
                "Could not keep the drawing studio in %s: %s", self.out_dir, exc
            )

    def closeEvent(self, event) -> None:
        self._light_timer.stop()
        if self._light_timer.isActive() or self.studio.light_angles != (
            float(self.light_angle.value()),
            float(self.light_elev.value()),
        ):
            self._relight(1)
        self.keep()
        if self.strat_panel.matrix_window is not None:
            self.strat_panel.matrix_window.close()
        super().closeEvent(event)

    def _settings(self) -> ds.StudioSettings:
        return replace(
            self.studio.layers.settings,
            view=self.view_combo.currentData(),
            projection=self.projection.currentData(),
            fov=float(self.fov.value()),
            vanishing=(self.vp_x.value() / 100, self.vp_y.value() / 100),
            long_side=int(self.size_combo.currentData()),
            detail=self.detail.currentText(),
            structure_px=self.widths["structure"].value(),
            ornament_px=self.widths["ornament"].value(),
        )

    def _redraw(self) -> None:
        self.rebuild(self._settings(), self.studio)

    def _look_changed(self) -> None:
        for key, (check, slider) in self.layer_widgets.items():
            setattr(self.look, key, slider.value() / 100 if check.isChecked() else 0.0)
        self.look.sepia_ornament = self.sepia.isChecked()
        self._refresh()

    def _parts_changed(self) -> None:
        self.look.elements = {
            name: (slider.value() / 100 if check.isChecked() else 0.0)
            for name, (check, slider) in self.part_widgets.items()
        }
        hidden = {n for n, v in self.look.elements.items() if v == 0}
        if hidden != getattr(self, "_hidden", set()):
            self._hidden = hidden
            self.studio.layers.outline_shown(self.look.elements)
            self._inks.pop("outline", None)
        self._inks.pop("shapes", None)
        self._inks.pop("shapes_ornament", None)
        self._refresh()

    def _rename(self, old: str, new: str | None) -> None:
        if not new:
            return
        kind = next(k for n, k, _p in self._vocabulary() if n == new)
        layers = self.studio.layers
        for e in (layers.shapes or []) + (
            layers.elements.elements if layers.elements is not None else []
        ):
            if e.name == old:
                e.name, e.kind = new, kind
        self.look.elements.pop(old, None)
        self._fill_parts()
        self._parts_changed()

    def _widths_changed(self) -> None:
        self.studio.layers.settings.structure_px = self.widths["structure"].value()
        self.studio.layers.settings.ornament_px = self.widths["ornament"].value()
        self._inks = {}
        self._refresh()

    def _classic_light(self) -> None:
        for s, v in (
            (self.light_angle, ds.DEFAULT_LIGHT_ANGLE),
            (self.light_elev, ds.DEFAULT_LIGHT_ELEVATION),
        ):
            s.blockSignals(True)
            s.setValue(round(v))
            s.blockSignals(False)
        self._relight(1, (ds.DEFAULT_LIGHT_ANGLE, ds.DEFAULT_LIGHT_ELEVATION))

    def _light_moved(self) -> None:
        self._relight(PREVIEW_STEP)
        self._light_timer.start()

    def _relight(self, step: int, angles: tuple | None = None) -> None:
        angle, elev = angles or (float(self.light_angle.value()), float(self.light_elev.value()))
        self.studio.relight(angle, elev, step)
        self._show_light_label()
        self._refresh()

    def _show_light_label(self) -> None:
        a, e = self.studio.light_angles
        self.light_label.setText(f"{a:.0f}°, {e:.0f}° high")

    def _refresh(self) -> None:
        layers = self.studio.layers
        for k in ds.LINE_LAYERS:
            if k not in self._inks:
                self._inks[k] = layers.ink(k, look=self.look)
        if layers.strat is not None and self.look.units > 0 and "units" not in self._inks:
            self._inks["units"] = ds.units_ink(layers, self.look)
        rgb = ds.compose(layers, self.studio.darkness, self.look, self._inks)
        if self.show_parts.isChecked() and (layers.elements is not None or layers.shapes):
            rgb = self._tint_parts(rgb)
        self.item.setPixmap(QPixmap.fromImage(_qimage(rgb)))
        self._autosave.start()  # kept a moment after the last change
        self.scene.setSceneRect(self.item.boundingRect())
        if self._fit_next:
            self._fit_next = False
            self.view.auto_fit = True
            QTimer.singleShot(0, self.fit)

    def _tint_parts(self, rgb: np.ndarray) -> np.ndarray:
        import cv2

        layers = self.studio.layers
        if layers.shapes:  # the smallest shape at each pixel
            from hylomorph.reconstruction import shapes as sh

            if getattr(layers, "_owner", None) is None:
                layers._owner = sh.owner_map(layers.shapes, layers.render.valid.shape)
            labels, items = layers._owner, layers.shapes
            total = max(int(layers.render.valid.sum()), 1)
            shares = {s.id: s.area / total for s in items}
        else:
            labels, items = layers.elements.labels, layers.elements.elements
            shares = {e.id: e.area for e in items}
        rng = np.random.default_rng(7)
        n = max([e.id for e in items] + [0]) + 1
        palette = rng.integers(60, 230, size=(n + 1, 3)).astype(np.float32)
        tint = palette[np.where(labels >= 0, labels, n)]
        out = np.where((labels >= 0)[..., None], rgb * 0.55 + tint * 0.45, rgb).astype(np.uint8)
        scale = max(rgb.shape[:2]) / 2000
        for e in items:
            if shares[e.id] < 0.002:
                continue
            ys, xs = np.nonzero(labels == e.id)
            if len(xs) == 0:
                continue
            x, y = int(np.median(xs)), int(np.median(ys))
            cv2.putText(
                out,
                e.name,
                (x - int(40 * scale), y),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.9 * scale,
                (0, 0, 0),
                max(1, int(2 * scale)),
                cv2.LINE_AA,
            )
        return out

    def fit(self) -> None:
        self.view.fitInView(self.item, Qt.AspectRatioMode.KeepAspectRatio)

    def save(self) -> None:
        folder = QFileDialog.getExistingDirectory(
            self, "Save the drawing in", str(self.out_dir.parent)
        )
        if not folder:
            return
        out = Path(folder) / self.out_dir.name
        if (
            self.studio.light_angles
            != (float(self.light_angle.value()), float(self.light_elev.value()))
            or self._light_timer.isActive()
        ):
            self._light_timer.stop()
            self._relight(1)
        ds.save(self.studio.layers, self.studio.darkness, self.look, out, self.studio.light_angles)
        if self.on_reveal is not None:
            self.on_reveal(out)
