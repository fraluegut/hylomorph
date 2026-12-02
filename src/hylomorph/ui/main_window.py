"""The main application window: menus, toolbar, docks and viewport."""

from __future__ import annotations

import logging
import re
import time
from pathlib import Path
from typing import ClassVar

import numpy as np
from PySide6.QtCore import Qt, QThread, QTimer
from PySide6.QtGui import QAction, QDragEnterEvent, QDropEvent, QKeySequence
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QDockWidget,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QHBoxLayout,
    QMainWindow,
    QMessageBox,
    QProgressDialog,
    QSpinBox,
    QTabWidget,
    QWidget,
)

from hylomorph.core.chunk import ReconstructionStatus
from hylomorph.core.exceptions import ImageImportError, ProjectError
from hylomorph.core.project import Project
from hylomorph.engines.colmap import mvs, sfm
from hylomorph.engines.colmap.mvs import DenseResult
from hylomorph.engines.colmap.sfm import AlignmentResult, CameraPose, SparsePointCloud
from hylomorph.reconstruction import meshing
from hylomorph.reconstruction.meshing import MeshResult
from hylomorph.resources import sample_photo_paths
from hylomorph.ui.panels.console_panel import ConsolePanel
from hylomorph.ui.panels.photos_panel import PhotosPanel
from hylomorph.ui.panels.properties_panel import PropertiesPanel
from hylomorph.ui.panels.quality_panel import QualityPanel
from hylomorph.ui.panels.workspace_panel import WorkspacePanel
from hylomorph.ui.viewport import CORNER_SIGNS, UP_AXIS_OPTIONS, Viewport
from hylomorph.ui.workers import StageWorker

logger = logging.getLogger(__name__)


class MainWindow(QMainWindow):
    def __init__(self) -> None:
        super().__init__()
        self.project: Project | None = None
        self._stage_thread: QThread | None = None
        self._stage_worker: StageWorker | None = None
        self._progress: QProgressDialog | None = None
        self._progress_timer: QTimer | None = None
        self._progress_base_text: str = ""
        self._progress_determinate: bool = False
        self._progress_stage_start: float = 0.0
        self._sparse_clouds: dict[str, SparsePointCloud] = {}  # chunk id -> sparse cloud
        self._camera_poses: dict[str, list[CameraPose]] = {}  # chunk id -> aligned camera poses
        self._dense_clouds: dict[str, SparsePointCloud] = {}  # chunk id -> dense cloud

        self.setWindowTitle("Hylomorph Studio — Beyond Geometry")
        self.resize(1440, 900)
        self.setAcceptDrops(True)

        self.viewport = Viewport()
        self.viewport.files_dropped.connect(self._import_photo_paths)
        self.viewport.points_delete_requested.connect(self._delete_points)
        self.viewport.region_changed.connect(self._on_region_changed)
        self.viewport.model_transform_changed.connect(self._on_model_transform_changed)
        self.setCentralWidget(self.viewport)

        self.workspace_panel = WorkspacePanel()
        self.properties_panel = PropertiesPanel()
        self.photos_panel = PhotosPanel()
        self.quality_panel = QualityPanel()
        self.console_panel = ConsolePanel()
        self.console_panel.install_as_root_handler()

        self._build_docks()
        self._build_actions()
        self._build_menus()
        self._build_toolbar()
        self._wire_selection()

        self.statusBar().showMessage("Ready")
        logger.info("Hylomorph Studio started")

        self._new_project_with_sample_data()
        self._update_action_states()

    # -- layout ---------------------------------------------------------

    def _build_docks(self) -> None:
        workspace_dock = QDockWidget("Workspace", self)
        workspace_dock.setWidget(self.workspace_panel)
        self.addDockWidget(Qt.DockWidgetArea.LeftDockWidgetArea, workspace_dock)

        properties_dock = QDockWidget("Properties", self)
        properties_dock.setWidget(self.properties_panel)
        self.addDockWidget(Qt.DockWidgetArea.RightDockWidgetArea, properties_dock)

        self.bottom_tabs = QTabWidget()
        self.bottom_tabs.addTab(self.photos_panel, "Photos")
        self.bottom_tabs.addTab(self.quality_panel, "Quality")
        self.bottom_tabs.addTab(self.console_panel, "Console")
        bottom_dock = QDockWidget("Dock", self)
        bottom_dock.setWidget(self.bottom_tabs)
        self.addDockWidget(Qt.DockWidgetArea.BottomDockWidgetArea, bottom_dock)

        self._docks = {
            "workspace": workspace_dock,
            "properties": properties_dock,
            "bottom": bottom_dock,
        }

    def _wire_selection(self) -> None:
        self.workspace_panel.image_selected.connect(self._show_image_properties)
        self.photos_panel.image_selected.connect(self._show_image_properties)

    def _show_image_properties(self, image_id: str) -> None:
        chunk = self.project.active_chunk if self.project else None
        if chunk is None:
            return
        image = chunk.images.get(image_id)
        if image is not None:
            self.properties_panel.show_image(image)

    # -- actions ----------------------------------------------------------

    def _build_actions(self) -> None:
        self.act_new = QAction("New Project", self, shortcut=QKeySequence.StandardKey.New)
        self.act_new.triggered.connect(self._new_project)

        self.act_open = QAction("Open Project…", self, shortcut=QKeySequence.StandardKey.Open)
        self.act_open.triggered.connect(self._open_project)

        self.act_save = QAction("Save Project", self, shortcut=QKeySequence.StandardKey.Save)
        self.act_save.triggered.connect(self._save_project)

        self.act_save_as = QAction("Save As…", self, shortcut=QKeySequence.StandardKey.SaveAs)
        self.act_save_as.triggered.connect(self._save_project_as)

        self.act_import_photos = QAction("Add Photos…", self)
        self.act_import_photos.triggered.connect(self._import_photos)

        self.act_align = QAction("Align Photos", self)
        self.act_align.triggered.connect(self._align_photos)

        self.act_build_dense = QAction("Build Dense Cloud", self)
        self.act_build_dense.triggered.connect(self._build_dense_cloud)

        self.act_build_mesh = QAction("Build Mesh", self)
        self.act_build_mesh.triggered.connect(self._build_mesh)

        self.act_exit = QAction("Exit", self, shortcut=QKeySequence.StandardKey.Quit)
        self.act_exit.triggered.connect(self.close)

        # Stages not yet implemented: visible, clearly disabled — never fake output.
        self.unimplemented_actions: list[QAction] = []
        for label in (
            "Optimize Cameras",
            "Refine Mesh",
            "Build Texture",
            "Batch Process",
        ):
            action = QAction(label, self)
            action.setEnabled(False)
            action.setToolTip("Not implemented yet")
            self.unimplemented_actions.append(action)

        self.experimental_menus: list[QAction] = []
        for label in (
            "Image Segmentation",
            "Material Detection",
            "Semantic Segmentation",
            "Depth Estimation",
        ):
            action = QAction(label, self)
            action.setEnabled(False)
            action.setToolTip("Experimental — not implemented yet")
            self.experimental_menus.append(action)

    def _build_menus(self) -> None:
        menubar = self.menuBar()

        file_menu = menubar.addMenu("&File")
        file_menu.addAction(self.act_new)
        file_menu.addAction(self.act_open)
        file_menu.addAction(self.act_save)
        file_menu.addAction(self.act_save_as)
        file_menu.addSeparator()
        file_menu.addAction(self.act_import_photos)
        file_menu.addSeparator()
        file_menu.addAction(self.act_exit)

        view_menu = menubar.addMenu("&View")
        for label, shortcut, kwarg in (
            ("Show Cameras", "C", "cameras"),
            ("Show Trackball", "T", "trackball"),
            ("Show Region", "R", "region"),
        ):
            action = QAction(label, self)
            action.setCheckable(True)
            action.setChecked(True)
            action.setShortcut(QKeySequence(shortcut))
            action.toggled.connect(lambda checked, k=kwarg: self.viewport.set_overlay_visibility(**{k: checked}))
            view_menu.addAction(action)
        view_menu.addSeparator()
        for dock in self._docks.values():
            view_menu.addAction(dock.toggleViewAction())

        workflow_menu = menubar.addMenu("&Workflow")
        workflow_menu.addAction(self.act_import_photos)
        workflow_menu.addAction(self.act_align)
        workflow_menu.addAction(self.act_build_dense)
        workflow_menu.addAction(self.act_build_mesh)
        for action in self.unimplemented_actions:
            workflow_menu.addAction(action)

        tools_menu = menubar.addMenu("&Tools")
        self.act_ground_plane = QAction("Define Ground Plane…", self)
        self.act_ground_plane.triggered.connect(self._define_ground_plane)
        tools_menu.addAction(self.act_ground_plane)

        self.act_roi = QAction("Set Region of Interest…", self)
        self.act_roi.triggered.connect(self._set_region_of_interest)
        tools_menu.addAction(self.act_roi)

        ai_menu = menubar.addMenu("&AI")
        for action in self.experimental_menus:
            ai_menu.addAction(action)

        help_menu = menubar.addMenu("&Help")
        about_action = QAction("About Hylomorph", self)
        about_action.triggered.connect(self._show_about)
        help_menu.addAction(about_action)

    def _build_toolbar(self) -> None:
        toolbar = self.addToolBar("Main")
        toolbar.setMovable(False)
        toolbar.addAction(self.act_new)
        toolbar.addAction(self.act_open)
        toolbar.addAction(self.act_save)
        toolbar.addSeparator()
        toolbar.addAction(self.act_import_photos)
        toolbar.addAction(self.act_align)
        toolbar.addAction(self.act_build_dense)
        toolbar.addAction(self.act_build_mesh)

    # -- project operations -------------------------------------------------

    def _new_project(self) -> None:
        self.project = Project.new()
        self._refresh_all()
        self.statusBar().showMessage(f"New project: {self.project.name}")

    def _new_project_with_sample_data(self) -> None:
        """Startup default: a fresh project preloaded with the bundled demo
        photo set, so the app shows real, working import/EXIF/viewport
        behaviour immediately instead of an empty shell."""
        self.project = Project.new("Handled Object (sample)")
        samples = sample_photo_paths()
        if samples:
            try:
                added = self.project.active_chunk.add_photos(samples)
                logger.info("Loaded %d bundled sample photo(s)", len(added))
            except ImageImportError as exc:
                logger.warning("Could not load bundled sample photos: %s", exc)
        self._refresh_all()
        self.statusBar().showMessage(f"New project: {self.project.name}")

    def _open_project(self) -> None:
        path_str, _ = QFileDialog.getOpenFileName(self, "Open Project", "", "Hylomorph Project (*.hyl)")
        if not path_str:
            return
        try:
            self.project = Project.open(Path(path_str))
        except ProjectError as exc:
            QMessageBox.critical(self, "Could not open project", str(exc))
            return
        self._refresh_all()
        self.statusBar().showMessage(f"Opened {path_str}")

    def _save_project(self) -> None:
        if self.project is None:
            return
        if self.project.manifest_path is None:
            self._save_project_as()
            return
        try:
            self.project.save()
        except ProjectError as exc:
            QMessageBox.critical(self, "Could not save project", str(exc))
            return
        self.statusBar().showMessage(f"Saved {self.project.manifest_path}")

    def _save_project_as(self) -> None:
        if self.project is None:
            return
        path_str, _ = QFileDialog.getSaveFileName(self, "Save Project As", "", "Hylomorph Project (*.hyl)")
        if not path_str:
            return
        path = Path(path_str)
        if path.suffix != ".hyl":
            path = path.with_suffix(".hyl")
        try:
            self.project.save_as(path)
        except ProjectError as exc:
            QMessageBox.critical(self, "Could not save project", str(exc))
            return
        self.statusBar().showMessage(f"Saved {path}")

    def _import_photos(self) -> None:
        if self.project is None or self.project.active_chunk is None:
            return
        paths_str, _ = QFileDialog.getOpenFileNames(
            self,
            "Add Photos",
            "",
            "Images (*.jpg *.jpeg *.png *.tif *.tiff *.bmp *.webp)",
        )
        if not paths_str:
            return
        self._import_photo_paths([Path(p) for p in paths_str])

    IMAGE_SUFFIXES: ClassVar[set[str]] = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp", ".webp"}

    def _import_photo_paths(self, paths: list[Path]) -> None:
        if self.project is None or self.project.active_chunk is None:
            return
        try:
            added = self.project.active_chunk.add_photos(paths)
        except ImageImportError as exc:
            QMessageBox.warning(self, "Import failed", str(exc))
            return
        self.project.mark_dirty()
        logger.info("Imported %d photo(s)", len(added))
        self._refresh_all()

    def dragEnterEvent(self, event: QDragEnterEvent) -> None:
        if event.mimeData().hasUrls():
            event.acceptProposedAction()

    def dropEvent(self, event: QDropEvent) -> None:
        paths = [
            Path(url.toLocalFile())
            for url in event.mimeData().urls()
            if url.isLocalFile() and Path(url.toLocalFile()).suffix.lower() in self.IMAGE_SUFFIXES
        ]
        if not paths:
            return
        event.acceptProposedAction()
        self._import_photo_paths(paths)

    def _run_stage(self, label: str, fn, args: tuple, on_succeeded, kwargs: dict | None = None) -> None:
        """Run an engine stage (align / dense / mesh) off the GUI thread.

        Makes it unmistakable that something is happening, not frozen: an
        animated progress dialog (it can only animate because the event loop
        stays free), a status-bar message, the Console tab raised so log
        lines stream in live, and the workflow actions disabled meanwhile.
        """
        if self._stage_thread is not None:
            QMessageBox.information(self, label, "Another stage is already running.")
            return

        self.bottom_tabs.setCurrentWidget(self.console_panel)
        self.console_panel.append_line(f"— {label} —")
        self.statusBar().showMessage(f"Processing: {label} — see Console for progress…")
        self._set_workflow_actions_enabled(False)

        self._progress = QProgressDialog(f"{label}…", None, 0, 0, self)
        self._progress.setWindowModality(Qt.WindowModality.WindowModal)
        self._progress.setCancelButton(None)
        self._progress.setMinimumDuration(0)
        self._progress.show()
        self._progress_base_text = f"{label}…"
        self._progress_determinate = False
        self._progress_stage_start = time.monotonic()
        self._progress_timer = QTimer(self)
        self._progress_timer.timeout.connect(self._tick_progress_dialog)
        self._progress_timer.start(1000)

        self._stage_thread = QThread(self)
        self._stage_worker = StageWorker(fn, *args, **(kwargs or {}))
        self._stage_worker.moveToThread(self._stage_thread)

        self._stage_thread.started.connect(self._stage_worker.run)
        self._stage_worker.log.connect(self.console_panel.append_line)
        self._stage_worker.log.connect(self._update_progress_dialog)
        self._stage_worker.succeeded.connect(on_succeeded)
        self._stage_worker.failed.connect(lambda msg: self._on_stage_failed(label, msg))
        self._stage_worker.finished.connect(self._on_stage_finished)

        self._stage_thread.start()

    _PROGRESS_RE = re.compile(r"(\d+)/(\d+) photos")

    def _update_progress_dialog(self, message: str) -> None:
        """Switch the progress dialog from a busy spinner to a real percentage
        while a log line reports actual counts (currently only feature
        extraction does — matching and SfM give COLMAP no such signal, so
        those stages fall back to a spinner plus a real elapsed-time
        counter from `_tick_progress_dialog`, never a fabricated percent)."""
        if self._progress is None:
            return
        match = self._PROGRESS_RE.search(message)
        if match:
            done, total = int(match.group(1)), int(match.group(2))
            self._progress.setRange(0, total)
            self._progress.setValue(done)
            self._progress_determinate = True
            self._progress.setLabelText(message)
        else:
            self._progress.setRange(0, 0)
            self._progress_determinate = False
            self._progress_base_text = message
            self._progress_stage_start = time.monotonic()
            self._progress.setLabelText(message)

    def _tick_progress_dialog(self) -> None:
        if self._progress is None or self._progress_determinate:
            return
        elapsed = int(time.monotonic() - self._progress_stage_start)
        self._progress.setLabelText(f"{self._progress_base_text} ({elapsed}s elapsed)")

    def _on_stage_failed(self, label: str, message: str) -> None:
        logger.error("%s failed: %s", label, message)
        QMessageBox.critical(self, f"{label} failed", message)

    def _on_stage_finished(self) -> None:
        if self._progress_timer is not None:
            self._progress_timer.stop()
            self._progress_timer = None
        if self._progress is not None:
            self._progress.close()
        self.statusBar().showMessage("Ready")

        if self._stage_thread is not None:
            self._stage_thread.quit()
            self._stage_thread.wait()
            self._stage_thread.deleteLater()
        self._stage_thread = None
        self._stage_worker = None
        self._update_action_states()

    def _align_photos(self) -> None:
        if self.project is None or self.project.active_chunk is None:
            return
        chunk = self.project.active_chunk
        if chunk.photo_count == 0:
            QMessageBox.information(self, "Align Photos", "Import photos before aligning.")
            return
        settings = self._ask_alignment_settings()
        if settings is None:
            return
        workspace = self.project.processing_dir / "sparse" / chunk.id
        self._run_stage(
            f"Aligning {chunk.photo_count} photo(s) in {chunk.name}",
            sfm.align_photos,
            (chunk, workspace),
            self._on_align_succeeded,
            kwargs={"settings": settings},
        )

    def _ask_alignment_settings(self) -> sfm.AlignmentSettings | None:
        """Metashape-style accuracy / key-point-limit prompt before aligning.

        COLMAP's defaults (max_num_features=8192, full resolution) still miss
        most points on a sparse, low-overlap or low-texture photo set, and
        there was previously no way to raise the per-photo feature budget
        without editing code.
        """
        dialog = QDialog(self)
        dialog.setWindowTitle("Align Photos")
        form = QFormLayout(dialog)

        accuracy_box = QComboBox(dialog)
        accuracy_box.addItems(list(sfm.ACCURACY_PRESETS.keys()))
        accuracy_box.setCurrentText("High")
        accuracy_box.setToolTip(
            "Higher accuracy keeps more image resolution before feature "
            "extraction — slower, but finds more tie points."
        )
        form.addRow("Accuracy:", accuracy_box)

        features_box = QSpinBox(dialog)
        features_box.setRange(1024, 65536)
        features_box.setSingleStep(1024)
        features_box.setValue(8192)
        features_box.setToolTip("Maximum key points extracted per photo (COLMAP default: 8192).")
        form.addRow("Key point limit:", features_box)

        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel, dialog
        )
        buttons.accepted.connect(dialog.accept)
        buttons.rejected.connect(dialog.reject)
        form.addRow(buttons)

        if dialog.exec() != QDialog.DialogCode.Accepted:
            return None
        return sfm.AlignmentSettings(
            accuracy=accuracy_box.currentText(), max_num_features=features_box.value()
        )

    def _on_align_succeeded(self, result: AlignmentResult) -> None:
        if self.project is None or self.project.active_chunk is None:
            return
        self.project.mark_dirty()
        chunk = self.project.active_chunk
        self._sparse_clouds[chunk.id] = result.point_cloud
        self._camera_poses[chunk.id] = result.camera_poses
        # A new alignment has a new arbitrary coordinate frame — the old
        # region and object orientation no longer mean anything in it.
        chunk.region_corners = None
        chunk.model_rotation = [[1.0, 0, 0], [0, 1.0, 0], [0, 0, 1.0]]
        chunk.model_translation = [0.0, 0.0, 0.0]
        logger.info(
            "Aligned %d/%d cameras, %d sparse points",
            result.cameras_aligned,
            result.cameras_total,
            result.sparse_point_count,
        )
        self._refresh_all()
        self.bottom_tabs.setCurrentWidget(self.quality_panel)

    def _build_dense_cloud(self) -> None:
        if self.project is None or self.project.active_chunk is None:
            return
        chunk = self.project.active_chunk
        if chunk.sparse_cloud_status != ReconstructionStatus.BUILT:
            QMessageBox.information(self, "Build Dense Cloud", "Align photos first.")
            return
        settings = self._ask_dense_settings()
        if settings is None:
            return
        workspace = self.project.processing_dir / "sparse" / chunk.id
        self._run_stage(
            f"Building dense cloud for {chunk.name}",
            mvs.dense_reconstruct,
            (chunk, workspace),
            self._on_dense_succeeded,
            kwargs={"settings": settings},
        )

    def _ask_dense_settings(self) -> mvs.DenseSettings | None:
        """Metashape-style Quality prompt before dense reconstruction.

        COLMAP's own default runs patch-match stereo at full image
        resolution with no way to trade it for speed — on a modern 24MP+
        camera that can mean many minutes per photo even on a fast GPU,
        with no prompt ever offered to lower it.
        """
        dialog = QDialog(self)
        dialog.setWindowTitle("Build Dense Cloud")
        form = QFormLayout(dialog)

        quality_box = QComboBox(dialog)
        quality_box.addItems(list(mvs.QUALITY_PRESETS.keys()))
        quality_box.setCurrentText("High")
        quality_box.setToolTip(
            "Higher quality keeps more image resolution during stereo matching — "
            "much slower per photo, especially on 20MP+ cameras. Medium or Low is "
            "usually enough to judge a reconstruction quickly."
        )
        form.addRow("Quality:", quality_box)

        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel, dialog
        )
        buttons.accepted.connect(dialog.accept)
        buttons.rejected.connect(dialog.reject)
        form.addRow(buttons)

        if dialog.exec() != QDialog.DialogCode.Accepted:
            return None
        return mvs.DenseSettings(quality=quality_box.currentText())

    def _define_ground_plane(self) -> None:
        """Set which reconstructed axis is "up", like Metashape's Define
        Ground Plane — COLMAP's reconstructions have no notion of a ground
        plane, so without this the grid and numpad views are arbitrary."""
        if self.project is None or self.project.active_chunk is None:
            return
        chunk = self.project.active_chunk

        dialog = QDialog(self)
        dialog.setWindowTitle("Define Ground Plane")
        form = QFormLayout(dialog)

        axis_box = QComboBox(dialog)
        axis_box.addItems(UP_AXIS_OPTIONS)
        axis_box.setCurrentText(chunk.up_axis)
        axis_box.setToolTip(
            "Which reconstructed axis points up in the real world. The "
            "viewport's ground grid and numpad views (Front/Right/Top) are "
            "rotated to match."
        )
        form.addRow("Up axis:", axis_box)

        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel, dialog
        )
        buttons.accepted.connect(dialog.accept)
        buttons.rejected.connect(dialog.reject)
        form.addRow(buttons)

        if dialog.exec() != QDialog.DialogCode.Accepted:
            return
        chunk.up_axis = axis_box.currentText()
        self.project.mark_dirty()
        self._refresh_all()

    def _set_region_of_interest(self) -> None:
        """Numeric version of the region: sets it to an exact axis-aligned
        box (model space). Corners moved individually in the viewport are
        shown here as their bounding box and replaced by it on OK."""
        if self.project is None or self.project.active_chunk is None:
            return
        chunk = self.project.active_chunk

        center, size = self.viewport.current_bounds() or ((0.0, 0.0, 0.0), (1.0, 1.0, 1.0))

        dialog = QDialog(self)
        dialog.setWindowTitle("Set Region of Interest")
        form = QFormLayout(dialog)

        enabled_box = QCheckBox("Clip viewport to this box", dialog)
        enabled_box.setChecked(chunk.region_corners is not None)
        form.addRow(enabled_box)

        center_spins = [QDoubleSpinBox(dialog) for _ in range(3)]
        size_spins = [QDoubleSpinBox(dialog) for _ in range(3)]
        center_row, size_row = QHBoxLayout(), QHBoxLayout()
        for spin, value, row in (
            *zip(center_spins, center, [center_row] * 3, strict=True),
            *zip(size_spins, size, [size_row] * 3, strict=True),
        ):
            spin.setRange(-1e6, 1e6)
            spin.setDecimals(3)
            spin.setValue(value)
            row.addWidget(spin)
        center_widget, size_widget = QWidget(dialog), QWidget(dialog)
        center_widget.setLayout(center_row)
        size_widget.setLayout(size_row)
        form.addRow("Center (X, Y, Z):", center_widget)
        form.addRow("Size (X, Y, Z):", size_widget)

        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel, dialog
        )
        buttons.accepted.connect(dialog.accept)
        buttons.rejected.connect(dialog.reject)
        form.addRow(buttons)

        if dialog.exec() != QDialog.DialogCode.Accepted:
            return
        if enabled_box.isChecked():
            c = np.array([s.value() for s in center_spins])
            half = np.array([s.value() for s in size_spins]) / 2.0
            chunk.region_corners = (CORNER_SIGNS * half + c).tolist()
        else:
            chunk.region_corners = None
        self.project.mark_dirty()
        self._refresh_all()

    def _on_dense_succeeded(self, result: DenseResult) -> None:
        if self.project is None or self.project.active_chunk is None:
            return
        self.project.mark_dirty()
        self._dense_clouds[self.project.active_chunk.id] = result.point_cloud
        logger.info("Dense cloud: %d points fused", result.point_count)
        self._refresh_all()
        self.bottom_tabs.setCurrentWidget(self.quality_panel)

    def _build_mesh(self) -> None:
        if self.project is None or self.project.active_chunk is None:
            return
        chunk = self.project.active_chunk
        point_cloud = self._dense_clouds.get(chunk.id) or self._sparse_clouds.get(chunk.id)
        if point_cloud is None:
            QMessageBox.information(self, "Build Mesh", "Build a dense cloud first.")
            return
        output_path = self.project.processing_dir / "meshes" / chunk.id / "poisson.ply"
        self._run_stage(
            f"Building mesh for {chunk.name}",
            meshing.build_mesh,
            (chunk, point_cloud, output_path),
            self._on_mesh_succeeded,
        )

    def _on_mesh_succeeded(self, result: MeshResult) -> None:
        if self.project is None:
            return
        self.project.mark_dirty()
        logger.info("Mesh: %d vertices, %d faces", result.vertex_count, result.face_count)
        self._refresh_all()
        self.bottom_tabs.setCurrentWidget(self.quality_panel)

    def _set_workflow_actions_enabled(self, enabled: bool) -> None:
        for action in (self.act_import_photos, self.act_align, self.act_build_dense, self.act_build_mesh):
            action.setEnabled(enabled)
        if enabled:
            self._update_action_states()

    def _update_action_states(self) -> None:
        """Enable each stage only when its engine is installed and its
        prerequisite stage has actually completed — never guess."""
        chunk = self.project.active_chunk if self.project else None

        self.act_align.setEnabled(sfm.is_available())
        self.act_align.setToolTip(
            "Run COLMAP feature extraction, matching and SfM"
            if sfm.is_available()
            else "Requires pycolmap — install with: pip install hylomorph[colmap]"
        )

        sparse_built = chunk is not None and chunk.sparse_cloud_status == ReconstructionStatus.BUILT
        self.act_build_dense.setEnabled(mvs.is_available() and sparse_built)
        if not mvs.is_available():
            self.act_build_dense.setToolTip(
                "Requires a CUDA-enabled pycolmap build — "
                "install with: pip install hylomorph[colmap-cuda] (needs an NVIDIA GPU)"
            )
        elif not sparse_built:
            self.act_build_dense.setToolTip("Run Align Photos first")
        else:
            self.act_build_dense.setToolTip("Run COLMAP dense stereo (GPU) and point fusion")

        has_cloud = chunk is not None and chunk.id in (self._dense_clouds | self._sparse_clouds)
        self.act_build_mesh.setEnabled(meshing.is_available() and has_cloud)
        if not meshing.is_available():
            self.act_build_mesh.setToolTip("Requires Open3D — install with: pip install hylomorph[mesh]")
        elif not has_cloud:
            self.act_build_mesh.setToolTip("Build a dense cloud first")
        else:
            self.act_build_mesh.setToolTip("Screened Poisson surface reconstruction")

    def _show_about(self) -> None:
        QMessageBox.about(
            self,
            "About Hylomorph",
            "<b>Hylomorph Studio</b><br>Beyond Geometry<br><br>"
            "Open-source photogrammetry, semantic reconstruction and material "
            "intelligence.",
        )

    def _on_region_changed(self, corners: list[list[float]] | None) -> None:
        """Persist a region edited inside the viewport (corner drag or
        first-time fit). Deliberately no _refresh_all: the viewport has
        already redrawn, and this can fire from within its own refresh."""
        if self.project is None or self.project.active_chunk is None:
            return
        self.project.active_chunk.region_corners = corners
        self.project.mark_dirty()

    def _on_model_transform_changed(self, rotation: list[list[float]], translation: list[float]) -> None:
        if self.project is None or self.project.active_chunk is None:
            return
        chunk = self.project.active_chunk
        chunk.model_rotation = rotation
        chunk.model_translation = translation
        self.project.mark_dirty()

    def _delete_points(self, indices: list[int]) -> None:
        """Permanently remove box-selected points (Ctrl+drag then Delete in
        the viewport) from whichever cloud is currently displayed — dense
        if built, else sparse, matching _refresh_all's own priority."""
        if self.project is None or self.project.active_chunk is None or not indices:
            return
        chunk = self.project.active_chunk
        cloud = self._dense_clouds.get(chunk.id) if chunk.id in self._dense_clouds else self._sparse_clouds.get(chunk.id)
        if cloud is None:
            return
        keep = np.ones(len(cloud.xyz), dtype=bool)
        keep[indices] = False
        cloud.xyz = [p for p, k in zip(cloud.xyz, keep, strict=True) if k]
        cloud.rgb = [c for c, k in zip(cloud.rgb, keep, strict=True) if k]

        if chunk.id in self._dense_clouds:
            chunk.dense_point_count = len(cloud.xyz)
        else:
            chunk.sparse_point_count = len(cloud.xyz)
        self.project.mark_dirty()
        logger.info("Deleted %d point(s)", len(indices))
        self._refresh_all()

    def _refresh_all(self) -> None:
        chunk = self.project.active_chunk if self.project else None
        point_cloud = (self._dense_clouds.get(chunk.id) or self._sparse_clouds.get(chunk.id)) if chunk else None
        self.workspace_panel.refresh(self.project)
        self.photos_panel.refresh(chunk)
        self.quality_panel.refresh(chunk)
        self.viewport.refresh(chunk, point_cloud, self._camera_poses.get(chunk.id) if chunk else None)
        self.properties_panel.clear()
        self._update_action_states()
