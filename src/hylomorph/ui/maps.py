"""Map dialogs: Build DEM, Build Orthomosaic settings, and the 2D map view.

The map view shows the orthomosaic and/or the DEM (hypsometric tint with
hillshade) from their previews, with zoom (wheel), pan (drag) and a
readout of the map coordinates and the DEM height under the cursor.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PySide6.QtCore import QPointF, Qt
from PySide6.QtGui import QImage, QPainter, QPixmap, QWheelEvent
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QDoubleSpinBox,
    QFormLayout,
    QGraphicsPixmapItem,
    QGraphicsScene,
    QGraphicsView,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QPushButton,
    QSlider,
    QVBoxLayout,
    QWidget,
)

from hylomorph.reconstruction import mapping


def _resolution_row(
    dialog: QDialog, units: str, auto_text: str
) -> tuple[QWidget, QCheckBox, QDoubleSpinBox]:
    auto = QCheckBox(auto_text, dialog)
    auto.setChecked(True)
    spin = QDoubleSpinBox(dialog)
    spin.setDecimals(4)
    spin.setRange(0.0001, 10000.0)
    spin.setValue(0.05 if units == "m" else 0.01)
    spin.setSuffix(f" {units}/pixel")
    spin.setEnabled(False)
    auto.toggled.connect(lambda on: spin.setEnabled(not on))
    row = QWidget(dialog)
    lay = QHBoxLayout(row)
    lay.setContentsMargins(0, 0, 0, 0)
    lay.addWidget(auto)
    lay.addWidget(spin, 1)
    return row, auto, spin


def ask_dem_settings(
    parent: QWidget,
    frame: mapping.MapFrame,
    has_dense: bool,
    has_mesh: bool,
    has_region: bool,
    points: int,
) -> tuple[mapping.DemSettings, bool] | None:
    """(settings, limit to the region box) or None if cancelled."""
    dialog = QDialog(parent)
    dialog.setWindowTitle("Build DEM")
    form = QFormLayout(dialog)
    intro = QLabel(
        "A digital elevation model: the height of the top surface (ground, roofs, trees) on a regular "
        "grid seen from above. It is the surface the orthomosaic is draped on."
    )
    intro.setWordWrap(True)
    intro.setMinimumWidth(460)
    form.addRow(intro)
    crs = QLabel(f"<b>{frame.crs_name}</b>" + (f" (EPSG:{frame.epsg})" if frame.epsg else ""))
    crs.setToolTip(
        "From the photos' GPS: east/north in metres, heights above the WGS 84 ellipsoid."
        if frame.epsg
        else "No GPS on the photos: the view's upright frame (the ground grid), "
        + ("in metres." if frame.units == "m" else "in model units (set the scale to get metres).")
    )
    form.addRow("Coordinate system:", crs)
    if frame.epsg and frame.fit_rms > 0.05:
        warn = QLabel(f"Map fit off by {frame.fit_rms:.2f} m over the site")
        form.addRow(warn)

    source = QComboBox(dialog)
    if has_dense:
        source.addItem(f"Dense cloud ({points:,} points)", "Dense cloud")
    if has_mesh:
        source.addItem("Mesh (the model's top surface)", "Mesh")
    form.addRow("Source data:", source)

    interpolation = QComboBox(dialog)
    interpolation.addItems(list(mapping.INTERPOLATION))
    interpolation.setCurrentText("Enabled")
    interpolation.setToolTip(
        "Disabled: only cells with data. Enabled: fill small holes from around them. "
        "Extrapolated: fill everything inside the map's bounds."
    )
    form.addRow("Interpolation:", interpolation)

    row, auto, spin = _resolution_row(dialog, frame.units, "Automatic (the cloud's point spacing)")
    form.addRow("Resolution:", row)

    region = QCheckBox("Only inside the region box", dialog)
    region.setChecked(False)
    region.setEnabled(has_region)
    form.addRow(region)

    estimate = QLabel(f"Estimated time: about {mapping.dem_estimate_seconds(points):.0f} s")
    estimate.setStyleSheet("color: gray;")
    form.addRow(estimate)
    buttons = QDialogButtonBox(
        QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel
    )
    buttons.accepted.connect(dialog.accept)
    buttons.rejected.connect(dialog.reject)
    form.addRow(buttons)
    if source.count() == 0 or dialog.exec() != QDialog.DialogCode.Accepted:
        return None
    settings = mapping.DemSettings(
        source=source.currentData(),
        interpolation=interpolation.currentText(),
        resolution=0.0 if auto.isChecked() else spin.value(),
    )
    return settings, region.isChecked()


def human_bytes(n: float) -> str:
    for unit in ("B", "KB", "MB", "GB"):
        if n < 1024 or unit == "GB":
            return f"{n:,.0f} {unit}" if unit in ("B", "KB") else f"{n:,.1f} {unit}"
        n /= 1024
    return f"{n:,.1f} GB"


def human_seconds(s: float) -> str:
    if s < 90:
        return f"{max(s, 1):.0f} s"
    if s < 5400:
        return f"{s / 60:.0f} min"
    return f"{s / 3600:.1f} h"


def human_length(value: float, units: str) -> str:
    if units == "m":
        if value < 0.01:
            return f"{value * 1000:.3g} mm"
        if value < 1:
            return f"{value * 100:.3g} cm"
        return f"{value:.3g} m"
    return f"{value:.4g} {units}"


def ask_ortho_settings(
    parent: QWidget,
    frame: mapping.MapFrame,
    dem: mapping.DemInfo | None,
    has_mesh: bool,
    has_masks: bool,
    has_dense: bool = False,
    has_region: bool = False,
    has_materials: bool = False,
    current_axes: np.ndarray | None = None,
    estimate=None,
) -> mapping.OrthoSettings | None:
    """`current_axes`: the viewport camera's rows (right, up, toward) in
    the map frame's axes. `estimate(settings)` -> mapping.OrthoEstimate,
    shown live."""
    from PySide6.QtCore import QTimer
    from PySide6.QtWidgets import QGroupBox, QLineEdit, QSpinBox

    dialog = QDialog(parent)
    dialog.setWindowTitle("Build Orthomosaic")
    form = QFormLayout(dialog)
    intro = QLabel(
        "An image of the site coloured from the photos and projected onto a surface, seen straight from one "
        "side with no perspective, so distances and areas can be measured on it. Each one is kept in its own "
        "folder in the chunk (Workflow > Orthomosaics… lists, opens, exports and deletes them)."
    )
    intro.setWordWrap(True)
    intro.setMinimumWidth(540)
    form.addRow(intro)

    name = QLineEdit(dialog)
    form.addRow("Name:", name)
    view = QComboBox(dialog)
    if current_axes is not None:
        view.addItem("Current view (the camera as on screen now)", "Current")
    for key in mapping.VIEWS:
        view.addItem(f"{key}{' (map, from above)' if key == 'Top' else ''}", key)
    view.setCurrentIndex(view.findData("Top"))
    view.setToolTip(
        "The side the image is seen from. Front looks along +Y, Left along +X, as the viewport's "
        "numpad views. Any side but Top is projected onto the model or the dense cloud."
    )
    form.addRow("View:", view)

    surface = QComboBox(dialog)
    surface.setToolTip(
        "What each pixel is projected onto. DEM, Mesh or Dense cloud: true orthophoto, raised things in their "
        "place. Plane: right after aligning, exact only where the ground is flat — buildings and trees lean."
    )
    form.addRow("Surface:", surface)
    plane_note = QLabel("Flat surface: good for fields and flat sites; raised things will lean.")
    plane_note.setStyleSheet("color: #b36b00;")
    form.addRow(plane_note)
    crs = QLabel(frame.crs_name)
    crs.setWordWrap(True)
    form.addRow("Coordinates:", crs)

    blending = QComboBox(dialog)
    blending.addItems(list(mapping.BLENDING))
    blending.setToolTip(
        "Mosaic: per area the photo that sees it best (most face-on, closest), with feathered seams "
        "— sharp, as in Metashape. Average: all photos blended (softer). Disabled: best photo, hard seams."
    )
    form.addRow("Blending mode:", blending)
    colour = QCheckBox("Colour correction (match the photos' brightness and colour)", dialog)
    colour.setChecked(True)
    form.addRow(colour)
    masks = QCheckBox("Use the photo masks", dialog)
    masks.setChecked(has_masks)
    masks.setEnabled(has_masks)
    form.addRow(masks)
    region = QCheckBox("Only inside the region box", dialog)
    region.setEnabled(has_region)
    region.setToolTip(
        "Builds the surface from what is inside the region only (not with an existing DEM: "
        "that has its own extent)."
    )
    form.addRow(region)
    row, auto, spin = _resolution_row(
        dialog, frame.units, "Automatic (the photos' pixel on the surface)"
    )
    form.addRow("Pixel size:", row)

    out_box = QGroupBox("Output", dialog)
    out_form = QFormLayout(out_box)
    fmt = QComboBox(out_box)
    fmt.addItem("TIFF (GeoTIFF when georeferenced; any size, lossless, transparency)", "TIFF")
    fmt.addItem("PNG (lossless, transparency; up to 400 Mpx)", "PNG")
    fmt.addItem("JPEG (small, lossy, no transparency: white background)", "JPEG")
    out_form.addRow("Format:", fmt)
    quality = QSpinBox(out_box)
    quality.setRange(10, 100)
    quality.setValue(90)
    quality.setSuffix(" %")
    out_form.addRow("JPEG quality:", quality)
    georef = QCheckBox(out_box)
    georef.setChecked(True)
    out_form.addRow(georef)
    mats = QCheckBox(
        "Materials layer (materials.tif: the material of each pixel, legend in materials.json)",
        out_box,
    )
    mats.setEnabled(has_materials)
    if not has_materials:
        mats.setToolTip("Detect materials first (Tools > Materials)")
    out_form.addRow(mats)
    form.addRow(out_box)

    est_box = QGroupBox("Estimate", dialog)
    est_form = QFormLayout(est_box)
    est = {key: QLabel("…") for key in ("size", "pixel", "quality", "time", "file", "photos")}
    for key, label in (
        ("size", "Image:"),
        ("pixel", "Pixel:"),
        ("quality", "Quality:"),
        ("time", "Time:"),
        ("file", "File size:"),
        ("photos", "Photos:"),
    ):
        est[key].setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        est_form.addRow(label, est[key])
    est_note = QLabel("")
    est_note.setWordWrap(True)
    est_note.setStyleSheet("color: #b36b00;")
    est_form.addRow(est_note)
    est_box.setVisible(estimate is not None)
    form.addRow(est_box)

    buttons = QDialogButtonBox(
        QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel
    )
    buttons.button(QDialogButtonBox.StandardButton.Ok).setText("Build")
    buttons.accepted.connect(dialog.accept)
    buttons.rejected.connect(dialog.reject)
    form.addRow(buttons)

    def settings() -> mapping.OrthoSettings:
        key = view.currentData()
        return mapping.OrthoSettings(
            surface=surface.currentData() or "Plane",
            resolution=0.0 if auto.isChecked() else spin.value(),
            blending=blending.currentText(),
            color_correction=colour.isChecked(),
            use_masks=masks.isChecked(),
            view=key,
            view_axes=np.asarray(current_axes).tolist()
            if key == "Current" and current_axes is not None
            else None,
            name=name.text().strip() or f"Orthomosaic {mapping.view_title(key)}",
            format=fmt.currentData(),
            jpeg_quality=quality.value(),
            georeference=georef.isChecked(),
            materials=mats.isChecked() and has_materials,
            region=region.isChecked() and has_region,
        )

    def top_view() -> bool:
        if view.currentData() == "Current":
            return bool(np.allclose(current_axes, np.eye(3), atol=1e-3))
        return view.currentData() == "Top"

    def fill_surfaces() -> None:
        previous = surface.currentData()
        surface.blockSignals(True)
        surface.clear()
        top = top_view()
        if top and dem is not None:
            surface.addItem(
                f"DEM ({dem.width:,} × {dem.height:,} at {dem.resolution:g} {frame.units})", "DEM"
            )
        if has_mesh:
            surface.addItem("Mesh (the model's surface facing the view)", "Mesh")
        if has_dense:
            surface.addItem("Dense cloud (its surface facing the view)", "Dense cloud")
        if top:
            surface.addItem(
                "Plane (flat ground from the tie points — no dense cloud needed)", "Plane"
            )
        if surface.count() == 0:
            surface.addItem("— build the model or the dense cloud for a side view —", None)
        index = surface.findData(previous)
        surface.setCurrentIndex(max(index, 0))
        surface.blockSignals(False)

    def refresh() -> None:
        top = top_view()
        plane_note.setVisible(surface.currentData() == "Plane")
        key = view.currentData()
        crs.setText(
            frame.crs_name + (f" (EPSG:{frame.epsg})" if frame.epsg else "")
            if top
            else f"{mapping.view_title(key)}: X right, Y up on the image, in {frame.units}, axes of "
            f"{frame.crs_name}"
        )
        quality.setEnabled(fmt.currentData() == "JPEG")
        world = {"TIFF": "GeoTIFF tags", "PNG": "world file (.pgw)", "JPEG": "world file (.jgw)"}[
            fmt.currentData()
        ]
        georef.setText(
            f"Georeference: {world}{' + .prj' if top and frame.epsg else ''} + georef.json (pixel → 3D)"
            if top
            else f"Georeference: {world.split(' (')[0]} in the view's coordinates + georef.json "
            "(pixel → 3D position)"
        )
        name.setPlaceholderText(f"Orthomosaic {mapping.view_title(key)}")
        ok = surface.currentData() is not None
        buttons.button(QDialogButtonBox.StandardButton.Ok).setEnabled(ok)
        timer.start()

    def update_estimate() -> None:
        if estimate is None or surface.currentData() is None:
            for label in est.values():
                label.setText("—")
            est_note.setText(
                "" if estimate is None else "Build the model or the dense cloud first."
            )
            return
        try:
            e = estimate(settings())
        except (ValueError, np.linalg.LinAlgError) as exc:
            est_note.setText(str(exc))
            return
        if e.width == 0:
            for label in est.values():
                label.setText("—")
            est_note.setText(e.note)
            return
        units = e.units
        est["size"].setText(
            f"{e.width:,} × {e.height:,} px ({e.megapixels:,.0f} Mpx), "
            f"{human_length(e.width * e.resolution, units)} × "
            f"{human_length(e.height * e.resolution, units)}, ~{100 * e.coverage:.0f}% covered"
        )
        photo = (
            f"; the photos give {human_length(e.photo_pixel, units)}" if e.photo_pixel > 0 else ""
        )
        est["pixel"].setText(f"{human_length(e.resolution, units)}/pixel{photo}")
        est["quality"].setText(e.quality)
        est["time"].setText(f"≈ {human_seconds(e.seconds)}")
        est["file"].setText(f"≈ {human_bytes(e.bytes)} ({fmt.currentData()})")
        est["photos"].setText(f"{e.photos} facing this side")
        est_note.setText(e.note)

    timer = QTimer(dialog)
    timer.setSingleShot(True)
    timer.setInterval(120)
    timer.timeout.connect(update_estimate)
    view.currentIndexChanged.connect(lambda _i: (fill_surfaces(), refresh()))
    for signal in (
        surface.currentIndexChanged,
        fmt.currentIndexChanged,
        quality.valueChanged,
        spin.valueChanged,
        mats.toggled,
        region.toggled,
        auto.toggled,
    ):
        signal.connect(lambda *_a: refresh())
    fill_surfaces()
    refresh()
    if dialog.exec() != QDialog.DialogCode.Accepted or surface.currentData() is None:
        return None
    return settings()


def _pixmap(path: Path) -> QPixmap | None:
    if not path.is_file():
        return None
    image = QImage(str(path))
    return None if image.isNull() else QPixmap.fromImage(image)


class _MapView(QGraphicsView):
    def __init__(self, scene: QGraphicsScene, on_move) -> None:
        super().__init__(scene)
        self.on_move = on_move
        self.drawing = None  # measure_tools.Drawing, set by the viewer
        self._press = None
        self.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
        self.setDragMode(QGraphicsView.DragMode.ScrollHandDrag)
        self.setTransformationAnchor(QGraphicsView.ViewportAnchor.AnchorUnderMouse)
        self.setMouseTracking(True)
        self.setBackgroundBrush(Qt.GlobalColor.white)

    def wheelEvent(self, event: QWheelEvent) -> None:
        factor = 1.25 if event.angleDelta().y() > 0 else 0.8
        self.scale(factor, factor)

    def mouseMoveEvent(self, event) -> None:
        super().mouseMoveEvent(event)
        point = self.mapToScene(event.position().toPoint())
        self.on_move(point)
        if self.drawing is not None:
            self.drawing.move(point)

    def mousePressEvent(self, event) -> None:
        self._press = event.position().toPoint()
        if (
            event.button() == Qt.MouseButton.RightButton
            and self.drawing is not None
            and self.drawing.mode
        ):
            self.drawing.undo()
            return
        super().mousePressEvent(event)

    def mouseReleaseEvent(self, event) -> None:
        super().mouseReleaseEvent(event)
        if (
            event.button() == Qt.MouseButton.LeftButton
            and self.drawing is not None
            and self._press is not None
            and (event.position().toPoint() - self._press).manhattanLength() < 4
        ):
            self.drawing.click(self.mapToScene(event.position().toPoint()))
        self._press = None

    def mouseDoubleClickEvent(self, event) -> None:
        if self.drawing is not None and self.drawing.mode:
            self.drawing.finish()
            return
        super().mouseDoubleClickEvent(event)

    def keyPressEvent(self, event) -> None:
        if self.drawing is not None and self.drawing.mode:
            if event.key() in (Qt.Key.Key_Return, Qt.Key.Key_Enter):
                self.drawing.finish()
                return
            if event.key() == Qt.Key.Key_Escape:
                self.drawing.cancel()
                return
        super().keyPressEvent(event)


class MapViewer(QDialog):
    """Orthomosaic and DEM in a 2D, top-down view, in map coordinates."""

    #: (key, widget, title): show a window in the main window's tabs.
    open_tab = None

    def __init__(
        self,
        parent: QWidget,
        dem_dir: Path | None,
        ortho_dir: Path | None,
        pick_folder=None,
        export_name: str = "map",
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("Map — DEM and Orthomosaic")
        self.pick_folder = pick_folder
        self.export_name = export_name
        self.resize(1100, 800)
        self.dem: np.ndarray | None = None
        self.dem_info: mapping.DemInfo | None = None
        self.ortho_info: mapping.OrthoInfo | None = None
        # Scene units: map units (x east, y = -north so north is up).
        scene = QGraphicsScene(self)
        self.layers: dict[str, QGraphicsPixmapItem] = {}
        if dem_dir is not None and (Path(dem_dir) / "dem.json").is_file():
            self.dem, self.dem_info = mapping.load_dem(dem_dir)
            self._add_layer(
                scene,
                "DEM",
                Path(dem_dir) / "dem_preview.png",
                self.dem_info.x0,
                self.dem_info.y0,
                self.dem_info.width * self.dem_info.resolution,
            )
        self.side = False
        if ortho_dir is not None and (Path(ortho_dir) / "ortho.json").is_file():
            self.ortho_info = mapping.load_ortho_info(ortho_dir)
            self.setWindowTitle(f"Map — {self.ortho_info.name or 'Orthomosaic'}")
            self.side = (
                mapping.MapFrame.from_json(self.ortho_info.frame).epsg is None
                and self.ortho_info.view != "Top"
            )
            if self.side:
                # A side view: the map's DEM is another plane; read depths
                # from the view's own surface instead.
                self.layers.pop("DEM", None)
                scene.clear()
                surface = Path(ortho_dir) / "surface"
                self.dem, self.dem_info = (
                    mapping.load_dem(surface) if (surface / "dem.json").is_file() else (None, None)
                )
            span = self.ortho_info.width * self.ortho_info.resolution
            self._add_layer(
                scene,
                "Orthomosaic",
                Path(ortho_dir) / "ortho_preview.png",
                self.ortho_info.x0,
                self.ortho_info.y0,
                span,
            )
            self._add_layer(
                scene,
                "Materials",
                Path(ortho_dir) / "materials_preview.png",
                self.ortho_info.x0,
                self.ortho_info.y0,
                span,
            )
        info = self.ortho_info if self.side else (self.dem_info or self.ortho_info)
        self.frame = mapping.MapFrame.from_json(info.frame) if info is not None else None

        self.view = _MapView(scene, self._readout)
        self.readout = QLabel("")
        self.readout.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)

        controls = QHBoxLayout()
        self.show_ortho = QCheckBox("Orthomosaic")
        self.show_dem = QCheckBox("DEM")
        self.show_materials = QCheckBox("Materials")
        for box, name in (
            (self.show_ortho, "Orthomosaic"),
            (self.show_dem, "DEM"),
            (self.show_materials, "Materials"),
        ):
            box.setEnabled(name in self.layers)
            box.setChecked(name in self.layers and name != "Materials")
            box.setVisible(name in self.layers or name != "Materials")
            box.toggled.connect(self._update_layers)
            controls.addWidget(box)
        controls.addWidget(QLabel("Overlay opacity:"))
        self.opacity = QSlider(Qt.Orientation.Horizontal)
        self.opacity.setRange(0, 100)
        self.opacity.setValue(45 if "Orthomosaic" in self.layers else 100)
        self.opacity.setMaximumWidth(140)
        self.opacity.valueChanged.connect(self._update_layers)
        controls.addWidget(self.opacity)
        controls.addStretch(1)
        fit = QPushButton("Fit")
        fit.clicked.connect(self.fit)
        controls.addWidget(fit)
        close = QPushButton("Close")
        close.clicked.connect(self.close)
        controls.addWidget(close)

        from hylomorph.ui import measure_tools

        units = self.frame.units if self.frame is not None else "units"
        self.drawing = measure_tools.Drawing(scene, self._measured, self.readout.setText, units)
        self.view.drawing = self.drawing
        tools = QHBoxLayout()
        tools.addWidget(QLabel("Measure:"))
        has_dem = self.dem is not None and not self.side
        for text, tip, slot, needs_dem in (
            (
                "Distance / Profile",
                "Draw a line: its length and the ground's profile under it",
                lambda: self.drawing.start("line"),
                False,
            ),
            (
                "Area / Volume",
                (
                    "Draw a polygon: its area, and with the DEM its surface and the volume above and "
                    "below a base"
                ),
                lambda: self.drawing.start("polygon"),
                False,
            ),
            (
                "Contour Lines…",
                "Contour lines from the DEM, shown here and exported as DXF or GeoJSON",
                self._contours,
                True,
            ),
            ("Clear", "Remove the drawn lines, polygons and contours", self.drawing.clear, False),
        ):
            button = QPushButton(text)
            button.setToolTip(tip if has_dem or not needs_dem else "Build a DEM (top view) first")
            button.setEnabled(has_dem or not needs_dem)
            button.clicked.connect(slot)
            button.clicked.connect(lambda: self.view.setFocus())
            tools.addWidget(button)
        tools.addStretch(1)
        self._tool_windows: list[QDialog] = []

        layout = QVBoxLayout(self)
        layout.addLayout(controls)
        layout.addLayout(tools)
        layout.addWidget(self.view, 1)
        crs = (
            self.frame.crs_name
            + (f" (EPSG:{self.frame.epsg})" if self.frame and self.frame.epsg else "")
            if self.frame
            else ""
        )
        footer = QLabel(crs)
        footer.setStyleSheet("color: gray;")
        bottom = QHBoxLayout()
        bottom.addWidget(self.readout, 1)
        bottom.addWidget(footer)
        layout.addLayout(bottom)
        self._update_layers()

    def _add_layer(
        self, scene: QGraphicsScene, name: str, path: Path, x0: float, y0: float, span: float
    ) -> None:
        pixmap = _pixmap(path)
        if pixmap is None:
            return
        item = scene.addPixmap(pixmap)
        item.setTransformationMode(Qt.TransformationMode.SmoothTransformation)
        item.setScale(span / pixmap.width())
        item.setPos(QPointF(x0, -y0))
        item.setZValue({"Orthomosaic": 0, "DEM": 1, "Materials": 2}[name])
        self.layers[name] = item

    def _update_layers(self) -> None:
        if "Orthomosaic" in self.layers:
            self.layers["Orthomosaic"].setVisible(self.show_ortho.isChecked())
        if "DEM" in self.layers:
            item = self.layers["DEM"]
            item.setVisible(self.show_dem.isChecked())
            item.setOpacity(self.opacity.value() / 100 if self.show_ortho.isChecked() else 1.0)
        if "Materials" in self.layers:
            item = self.layers["Materials"]
            item.setVisible(self.show_materials.isChecked())
            item.setOpacity(self.opacity.value() / 100 if self.show_ortho.isChecked() else 1.0)

    def fit(self) -> None:
        rect = self.view.scene().itemsBoundingRect()
        if not rect.isEmpty():
            self.view.fitInView(rect, Qt.AspectRatioMode.KeepAspectRatio)

    def showEvent(self, event) -> None:
        super().showEvent(event)
        self.fit()

    # -- measurements ------------------------------------------------------------

    def _save_text(self, name: str, text: str) -> None:
        self._export(name, lambda path: path.write_text(text))

    def _export(self, name: str, write) -> None:
        folder = self.pick_folder(self, "Export to folder") if self.pick_folder else None
        if folder is None:
            return
        path = Path(folder) / f"{self.export_name}_{name}"
        try:
            write(path)
        except OSError as exc:
            QMessageBox.warning(self, "Export", f"Could not write {path}: {exc}")
            return
        self.readout.setText(f"Saved {path}")

    def _measured(self, mode: str, points: np.ndarray) -> None:
        from hylomorph.reconstruction import measure
        from hylomorph.ui import measure_tools

        units = self.frame.units if self.frame is not None else "units"
        has_dem = self.dem is not None and self.dem_info is not None and not self.side
        if mode == "line":
            if not has_dem:
                self.readout.setText(
                    f"Length {measure_tools.length_text(measure.polyline_length(points), units)}"
                )
                return
            window = measure_tools.ProfileDialog(
                self, measure.profile(self.dem, self.dem_info, points), units, self._save_text
            )
        else:
            if not has_dem:
                self.readout.setText(
                    f"Area {measure_tools.area_text(measure.polygon_area(points), units)}"
                )
                return
            window = measure_tools.VolumeDialog(
                self, self.dem, self.dem_info, points, units, self._save_text
            )
        self._tool_windows.append(window)
        self._show_tool(
            window,
            f"tool:{id(window)}",
            window.windowTitle() or ("Profile" if mode == "line" else "Volume"),
        )

    def _show_tool(self, window, key: str, title: str) -> None:
        """A measuring window: in a tab of the main window when it has
        them (`open_tab`), else on its own."""
        if self.open_tab is not None:
            self.open_tab(key, window, title)
        else:
            window.show()

    def _contours(self) -> None:
        from hylomorph.ui import measure_tools

        units = self.frame.units if self.frame is not None else "units"
        window = measure_tools.ContoursDialog(
            self,
            self.dem,
            self.dem_info,
            units,
            self.frame.epsg if self.frame else None,
            self.drawing.show_contours,
            self._export,
        )
        self._tool_windows.append(window)
        self._show_tool(window, f"contours:{id(self)}", "Contours")

    def _readout(self, point: QPointF) -> None:
        if self.frame is None or (
            self.drawing is not None and self.drawing.mode and self.drawing.points
        ):
            return
        x, y = point.x(), -point.y()
        unit = self.frame.units
        if self.frame.epsg:
            text = f"E {x:,.2f}  N {y:,.2f} m"
        else:
            text = f"X {x:,.3f}  Y {y:,.3f} {unit}"
        if self.dem is not None and self.dem_info is not None:
            h = mapping.height_at(self.dem, self.dem_info, x, y)
            if h is not None:
                text += f"   {'depth' if self.side else 'height'} {h:,.2f} {unit}"
        self.readout.setText(text)


class OrthomosaicsDialog(QDialog):
    """The chunk's orthomosaics: open, export, rename, delete, build new.
    The callbacks belong to the main window, which owns the list."""

    def __init__(
        self,
        parent: QWidget,
        entries,
        on_open,
        on_export,
        on_rename,
        on_delete,
        on_new,
        on_reveal,
        on_drawing=None,
    ) -> None:
        from PySide6.QtWidgets import QAbstractItemView, QTreeWidget

        super().__init__(parent)
        self.setWindowTitle("Orthomosaics")
        self.resize(980, 420)
        self.entries: list[dict] = []
        self.tree = QTreeWidget(self)
        self.tree.setHeaderLabels(
            ["Name", "View", "Surface", "Pixel", "Image", "Format", "Size", "Created"]
        )
        self.tree.setRootIsDecorated(False)
        self.tree.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.tree.itemDoubleClicked.connect(lambda *_a: self._call(on_open))
        self.tree.itemSelectionChanged.connect(self._update_buttons)
        buttons = QHBoxLayout()
        self.actions: list[QPushButton] = []
        calls = [
            ("Open", on_open),
            ("Export…", on_export),
            ("Rename…", None),
            ("Show Folder", on_reveal),
            ("Delete", on_delete),
        ]
        if on_drawing is not None:
            calls.insert(2, ("Technical Drawing…", on_drawing))
        for text, call in calls:
            button = QPushButton(text, self)
            if text == "Rename…":
                button.clicked.connect(lambda _c=False, f=on_rename: self._rename(f))
            else:
                button.clicked.connect(lambda _c=False, f=call: self._call(f))
            buttons.addWidget(button)
            self.actions.append(button)
        buttons.addStretch(1)
        new = QPushButton("New…", self)
        new.clicked.connect(on_new)
        buttons.addWidget(new)
        close = QPushButton("Close", self)
        close.clicked.connect(self.close)
        buttons.addWidget(close)
        note = QLabel(
            "Deleting drops an orthomosaic from the chunk (Undo brings it back); its files go with "
            "File > Free Disk Space."
        )
        note.setStyleSheet("color: gray;")
        note.setWordWrap(True)
        layout = QVBoxLayout(self)
        layout.addWidget(self.tree, 1)
        layout.addLayout(buttons)
        layout.addWidget(note)
        self.set_entries(entries)

    def set_entries(self, entries: list[dict]) -> None:
        from PySide6.QtWidgets import QTreeWidgetItem

        selected = self.selected()
        self.entries = list(entries)
        self.tree.clear()
        for entry in self.entries:
            units = entry.get("units", "")
            item = QTreeWidgetItem(
                [
                    entry.get("name", ""),
                    mapping.view_title(entry.get("view", "Top")),
                    entry.get("surface", ""),
                    f"{human_length(entry['resolution'], units)}"
                    if entry.get("resolution")
                    else "",
                    f"{entry.get('width', 0):,} × {entry.get('height', 0):,}",
                    entry.get("format", ""),
                    human_bytes(entry.get("bytes", 0)),
                    entry.get("created", ""),
                ]
            )
            item.setData(0, Qt.ItemDataRole.UserRole, entry.get("id"))
            if not Path(entry.get("path", "")).is_dir():
                item.setToolTip(0, "Its files are gone")
                item.setForeground(0, Qt.GlobalColor.gray)
            self.tree.addTopLevelItem(item)
            if selected is not None and entry.get("id") == selected.get("id"):
                item.setSelected(True)
        for col in range(self.tree.columnCount()):
            self.tree.resizeColumnToContents(col)
        if self.tree.topLevelItemCount() and not self.tree.selectedItems():
            self.tree.topLevelItem(self.tree.topLevelItemCount() - 1).setSelected(True)
        self._update_buttons()

    def selected(self) -> dict | None:
        items = self.tree.selectedItems() if hasattr(self, "tree") else []
        if not items:
            return None
        key = items[0].data(0, Qt.ItemDataRole.UserRole)
        return next((e for e in self.entries if e.get("id") == key), None)

    def _update_buttons(self) -> None:
        for button in self.actions:
            button.setEnabled(self.selected() is not None)

    def _call(self, func) -> None:
        entry = self.selected()
        if entry is not None:
            func(entry)

    def _rename(self, func) -> None:
        from PySide6.QtWidgets import QInputDialog

        entry = self.selected()
        if entry is None:
            return
        text, ok = QInputDialog.getText(self, "Rename", "Name:", text=entry.get("name", ""))
        if ok and text.strip():
            func(entry, text.strip())


def ask_drawing_settings(parent: QWidget, title: str):
    """Settings of a technical drawing, or None if cancelled."""
    from PySide6.QtWidgets import QSpinBox

    from hylomorph import ai
    from hylomorph.reconstruction.drawing import DETAIL_LEVELS, DrawingSettings

    d = DrawingSettings()
    dialog = QDialog(parent)
    dialog.setWindowTitle("Technical Drawing")
    form = QFormLayout(dialog)
    form.addRow(
        QLabel(f"From <b>{title}</b>: its lines and shadows, as an elevation is drawn by hand.")
    )
    lines = QCheckBox("Outline and steps (where one surface stands in front of another)")
    lines.setChecked(d.lines)
    creases = QCheckBox("Creases (where the surface turns: arrises, mouldings)")
    creases.setChecked(d.creases)
    surface = QCheckBox("Lines of the surface from the photo: joints, slats, signs, handles (AI)")
    surface.setChecked(d.surface_lines and ai.is_available())
    surface.setEnabled(ai.is_available())
    surface.setToolTip(
        "A network trained to draw the lines a person would (Informative Drawings); "
        "creases of the model are kept where it sees a line too"
        if ai.is_available()
        else ai.missing_reason()
    )
    detail = QComboBox()
    detail.addItems(list(DETAIL_LEVELS))
    detail.setCurrentText(d.detail)
    detail.setToolTip(
        "Simple: the main joints and edges. Detailed: also lettering and the grain of things"
    )
    detail.setEnabled(surface.isChecked())
    surface.toggled.connect(detail.setEnabled)
    shadows = QCheckBox("Shadows of the 45° light (as wide as the depth that casts them)")
    shadows.setChecked(d.shadows)
    light = QComboBox()
    light.addItems(["upper left", "upper right"])
    light.setCurrentText(d.light)
    widths = []
    for value in (d.outline_px, d.step_px, d.crease_px):
        box = QSpinBox()
        box.setRange(1, 9)
        box.setValue(value)
        box.setSuffix(" px")
        widths.append(box)
    for widget in (lines, creases, surface):
        form.addRow(widget)
    form.addRow("Surface detail:", detail)
    form.addRow(shadows)
    form.addRow("Light from:", light)
    form.addRow("Outline width:", widths[0])
    form.addRow("Step width:", widths[1])
    form.addRow("Crease width:", widths[2])
    buttons = QDialogButtonBox(
        QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel
    )
    buttons.accepted.connect(dialog.accept)
    buttons.rejected.connect(dialog.reject)
    form.addRow(buttons)
    if dialog.exec() != QDialog.DialogCode.Accepted:
        return None
    return DrawingSettings(
        lines=lines.isChecked(),
        creases=creases.isChecked(),
        shadows=shadows.isChecked(),
        light=light.currentText(),
        outline_px=widths[0].value(),
        step_px=widths[1].value(),
        crease_px=widths[2].value(),
        surface_lines=surface.isChecked(),
        detail=detail.currentText(),
    )


class DrawingViewer(QDialog):
    """A technical drawing: on paper, over the photo, or the lines alone;
    wheel to zoom, drag to pan."""

    VIEWS = (
        ("Drawing", "drawing.png"),
        ("Over the photo", "drawing_photo.png"),
        ("Lines", "lines.png"),
        ("Lines of the model", "lines_geometry.png"),
        ("Lines of the surface", "lines_surface.png"),
    )

    def __init__(self, parent: QWidget, folder: Path, title: str, on_reveal=None) -> None:
        super().__init__(parent)
        self.folder = Path(folder)
        self.setWindowTitle(f"Technical Drawing — {title}")
        self.resize(1200, 800)
        self.scene = QGraphicsScene(self)
        self.view = _ZoomView(self.scene)
        self.item = self.scene.addPixmap(QPixmap())
        self.item.setTransformationMode(Qt.TransformationMode.SmoothTransformation)
        self.choice = QComboBox()
        for name, file in self.VIEWS:
            if (self.folder / file).is_file():
                self.choice.addItem(name, file)
        self.choice.currentIndexChanged.connect(self._show)
        top = QHBoxLayout()
        top.addWidget(QLabel("Show:"))
        top.addWidget(self.choice)
        top.addStretch(1)
        fit = QPushButton("Fit")
        fit.clicked.connect(self.fit)
        top.addWidget(fit)
        if on_reveal is not None:
            reveal = QPushButton("Show Folder")
            reveal.clicked.connect(lambda: on_reveal(self.folder))
            top.addWidget(reveal)
        close = QPushButton("Close")
        close.clicked.connect(self.close)
        top.addWidget(close)
        note = QLabel(
            "PNG files at the orthomosaic's scale, each with a world file (.pgw) for CAD and GIS."
        )
        note.setStyleSheet("color: gray;")
        layout = QVBoxLayout(self)
        layout.addLayout(top)
        layout.addWidget(self.view, 1)
        layout.addWidget(note)
        self._show()

    def _show(self) -> None:
        file = self.choice.currentData()
        pixmap = QPixmap(str(self.folder / file)) if file else QPixmap()
        if file.startswith("lines") and not pixmap.isNull():  # ink on white, not on transparent
            paper = QPixmap(pixmap.size())
            paper.fill(Qt.GlobalColor.white)
            painter = QPainter(paper)
            painter.drawPixmap(0, 0, pixmap)
            painter.end()
            pixmap = paper
        first = self.item.pixmap().isNull()
        self.item.setPixmap(pixmap)
        self.scene.setSceneRect(self.item.boundingRect())
        if first:
            self.fit()

    def fit(self) -> None:
        self.view.fitInView(self.item, Qt.AspectRatioMode.KeepAspectRatio)

    def showEvent(self, event) -> None:
        super().showEvent(event)
        self.fit()


class _ZoomView(QGraphicsView):
    def __init__(self, scene: QGraphicsScene) -> None:
        super().__init__(scene)
        self.setDragMode(QGraphicsView.DragMode.ScrollHandDrag)
        self.setTransformationAnchor(QGraphicsView.ViewportAnchor.AnchorUnderMouse)
        self.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)

    def wheelEvent(self, event: QWheelEvent) -> None:
        factor = 1.25 if event.angleDelta().y() > 0 else 0.8
        self.scale(factor, factor)
