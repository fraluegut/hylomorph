"""The main application window: menus, toolbar, docks and viewport."""

from __future__ import annotations

import logging
import re
import time
from pathlib import Path
from typing import ClassVar

import numpy as np
from PySide6.QtCore import QSize, Qt, QThread, QTimer
from PySide6.QtGui import QAction, QActionGroup, QDragEnterEvent, QDropEvent, QKeySequence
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
from hylomorph.reconstruction import meshing, texturing
from hylomorph.reconstruction.meshing import MeshResult
from hylomorph.resources import sample_photo_paths
from hylomorph.ui.file_dialogs import pick_folder, pick_photos
from hylomorph.ui.icons import icon
from hylomorph.ui.panels.console_panel import ConsolePanel
from hylomorph.ui.panels.photos_panel import PhotosPanel
from hylomorph.ui.panels.properties_panel import PropertiesPanel
from hylomorph.ui.panels.quality_panel import QualityPanel
from hylomorph.ui.panels.workspace_panel import WorkspacePanel
from hylomorph.ui.viewport import UP_AXIS_OPTIONS, Viewport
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
        def make(text, slot=None, icon_name=None, shortcut=None, tip=None, checkable=False, enabled=True):
            action = QAction(text, self)
            if icon_name:
                action.setIcon(icon(icon_name))
            if shortcut:
                action.setShortcut(QKeySequence(shortcut))
            if slot:
                action.triggered.connect(slot)
            action.setCheckable(checkable)
            action.setEnabled(enabled)
            if tip or shortcut:
                label = tip or text.rstrip("…")
                keys = action.shortcut().toString(QKeySequence.SequenceFormat.NativeText)
                action.setToolTip(f"{label} ({keys})" if keys else label)
            return action

        # File
        self.act_new = make("New Project", self._new_project, "new_project", QKeySequence.StandardKey.New)
        self.act_open = make("Open Project…", self._open_project, "open_project", QKeySequence.StandardKey.Open)
        self.act_save = make("Save Project", self._save_project, "save_project", QKeySequence.StandardKey.Save)
        self.act_save_as = make("Save Project As…", self._save_project_as, shortcut=QKeySequence.StandardKey.SaveAs)
        self.act_exit = make("Exit", self.close, shortcut=QKeySequence.StandardKey.Quit)

        # Workflow (Metashape order and naming; unbuilt stages visible but disabled — never faked)
        self.act_import_photos = make("Add Photos…", self._import_photos, "add_photos")
        self.act_add_folder = make("Add Folder…", self._import_folder, "add_folder")
        self.act_align = make("Align Photos…", self._align_photos, "align_photos")
        self.act_build_dense = make("Build Point Cloud…", self._build_dense_cloud, "point_cloud")
        self.act_build_mesh = make("Build Model…", self._build_mesh, "build_model")
        not_yet = "Not implemented yet"
        self.act_build_texture = make("Build Texture…", self._build_texture, "build_texture")
        self.unimplemented_workflow = [
            make(label, tip=not_yet, enabled=False)
            for label in ("Build Tiled Model…", "Build DEM…", "Build Orthomosaic…", "Build Panorama…")
        ]
        self.unimplemented_chunks = [
            make(label, tip=not_yet, enabled=False) for label in ("Align Chunks…", "Merge Chunks…")
        ]
        self.act_batch = make("Batch Process…", icon_name="batch", tip=not_yet, enabled=False)
        self.act_optimize = make("Optimize Cameras…", tip=not_yet, enabled=False)
        self.act_refine = make("Refine Mesh…", tip=not_yet, enabled=False)

        # Edit
        self.act_undo = make("Undo", shortcut=QKeySequence.StandardKey.Undo, tip=not_yet, enabled=False)
        self.act_redo = make("Redo", shortcut=QKeySequence.StandardKey.Redo, tip=not_yet, enabled=False)
        self.act_delete = make(
            "Delete Selection", self.viewport.delete_selection, "delete", "Del", "Delete selected points"
        )

        # Model: navigation/selection tools (exclusive) and viewport overlays
        self.act_navigate = make("Navigation", lambda: self.viewport.set_tool_mode("navigate"), "navigate", "V",
                                 checkable=True)
        self.act_select_rect = make("Rectangle Selection", lambda: self.viewport.set_tool_mode("select"),
                                    "select_rect", "M", checkable=True)
        self.act_move_region = make("Move Region", lambda: self.viewport.set_tool_mode("move_region"),
                                    "move_region", "G", "Move Region — drag anywhere to move the box",
                                    checkable=True)
        self.act_navigate.setChecked(True)
        tool_group = QActionGroup(self)
        tool_group.setExclusive(True)
        tool_group.addAction(self.act_navigate)
        tool_group.addAction(self.act_select_rect)
        tool_group.addAction(self.act_move_region)

        def overlay(text, icon_name, key, kwarg, tip):
            action = make(text, icon_name=icon_name, shortcut=key, tip=tip, checkable=True)
            action.setChecked(True)
            action.toggled.connect(lambda checked: self.viewport.set_overlay_visibility(**{kwarg: checked}))
            return action

        self.act_show_gimbal = overlay("Rotate Object", "rotate_object", "T", "trackball",
                                       "Rotate Object — drag a gimbal ring")
        self.act_show_region = overlay("Resize Region", "region", "R", "region",
                                       "Show/resize region — drag a corner, or the orange center to move")
        self.act_show_cameras = overlay("Show Cameras", "show_cameras", "C", "cameras", "Show Cameras")
        self.act_show_texture = make("Model Textured", icon_name="textured", shortcut="X",
                                     tip="Show the model textured (off: solid colours)", checkable=True)
        self.act_show_texture.setChecked(True)
        self.act_show_texture.toggled.connect(self.viewport.set_show_texture)
        self.act_reset_region = make("Reset Region", self.viewport.reset_region,
                                     tip="Fit the region to the reconstruction again")

        self.act_zoom_in = make("Zoom In", lambda: self.viewport.zoom(0.8), "zoom_in", "+")
        self.act_zoom_out = make("Zoom Out", lambda: self.viewport.zoom(1.25), "zoom_out", "-")
        self.act_reset_view = make("Reset View", self.viewport.reset_view, "reset_view", "0")
        self.view_actions = {
            name: make(label, lambda checked=False, n=name: self.viewport.set_view(n), icon_name, tip=label)
            for name, label, icon_name in (
                ("top", "Top", "view_top"),
                ("bottom", "Bottom", None),
                ("front", "Front", "view_front"),
                ("back", "Back", None),
                ("right", "Right", None),
                ("left", "Left", None),
            )
        }

        self.act_ground_plane = make("Define Ground Plane…", self._define_ground_plane)
        self.act_roi = make("Set Region of Interest…", self._set_region_of_interest)

        self.experimental_menus = [
            make(label, tip="Experimental — not implemented yet", enabled=False)
            for label in ("Image Segmentation", "Material Detection", "Semantic Segmentation", "Depth Estimation")
        ]

    def _build_menus(self) -> None:
        menubar = self.menuBar()

        file_menu = menubar.addMenu("&File")
        file_menu.addActions([self.act_new, self.act_open, self.act_save, self.act_save_as])
        file_menu.addSeparator()
        file_menu.addActions([self.act_import_photos, self.act_add_folder])
        file_menu.addSeparator()
        file_menu.addAction(self.act_exit)

        edit_menu = menubar.addMenu("&Edit")
        edit_menu.addActions([self.act_undo, self.act_redo])
        edit_menu.addSeparator()
        edit_menu.addAction(self.act_delete)

        view_menu = menubar.addMenu("&View")
        view_menu.addActions([self.act_zoom_in, self.act_zoom_out, self.act_reset_view])
        predefined = view_menu.addMenu("Predefined Views")
        predefined.addActions(list(self.view_actions.values()))
        view_menu.addSeparator()
        view_menu.addActions([self.act_show_texture, self.act_show_cameras, self.act_show_gimbal, self.act_show_region])
        view_menu.addSeparator()
        panes = view_menu.addMenu("Panes")
        for dock in self._docks.values():
            panes.addAction(dock.toggleViewAction())

        workflow_menu = menubar.addMenu("&Workflow")
        workflow_menu.addActions([self.act_import_photos, self.act_add_folder])
        workflow_menu.addSeparator()
        workflow_menu.addActions([self.act_align, self.act_build_mesh, self.act_build_texture])
        workflow_menu.addActions(self.unimplemented_workflow[:1])  # Build Tiled Model
        workflow_menu.addAction(self.act_build_dense)
        workflow_menu.addActions(self.unimplemented_workflow[1:])  # DEM, Orthomosaic, Panorama
        workflow_menu.addSeparator()
        workflow_menu.addActions(self.unimplemented_chunks)
        workflow_menu.addSeparator()
        workflow_menu.addAction(self.act_batch)

        model_menu = menubar.addMenu("&Model")
        model_menu.addActions([self.act_navigate, self.act_select_rect, self.act_move_region])
        model_menu.addSeparator()
        model_menu.addActions([self.act_show_gimbal, self.act_show_region, self.act_reset_region])
        model_menu.addSeparator()
        model_menu.addAction(self.act_delete)

        tools_menu = menubar.addMenu("&Tools")
        tools_menu.addActions([self.act_ground_plane, self.act_roi])
        tools_menu.addSeparator()
        tools_menu.addActions([self.act_optimize, self.act_refine])

        ai_menu = menubar.addMenu("&AI")
        ai_menu.addActions(self.experimental_menus)

        help_menu = menubar.addMenu("&Help")
        about_action = QAction("About Hylomorph", self)
        about_action.triggered.connect(self._show_about)
        help_menu.addAction(about_action)

    def _build_toolbar(self) -> None:
        toolbar = self.addToolBar("Main")
        toolbar.setObjectName("main_toolbar")
        toolbar.setMovable(False)
        toolbar.setIconSize(QSize(22, 22))
        toolbar.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonIconOnly)
        groups = [
            [self.act_new, self.act_open, self.act_save],
            [self.act_import_photos, self.act_add_folder],
            [self.act_align, self.act_build_dense, self.act_build_mesh, self.act_build_texture],
            [self.act_navigate, self.act_select_rect, self.act_move_region, self.act_show_gimbal, self.act_show_region],
            [self.act_delete],
            [self.act_zoom_in, self.act_zoom_out, self.act_reset_view],
            [self.view_actions["top"], self.view_actions["front"]],
            [self.act_show_texture, self.act_show_cameras],
        ]
        for i, group in enumerate(groups):
            if i:
                toolbar.addSeparator()
            toolbar.addActions(group)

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
        paths = pick_photos(self, "Add Photos")
        if paths:
            self._import_photo_paths(paths)

    def _import_folder(self) -> None:
        if self.project is None or self.project.active_chunk is None:
            return
        folder = pick_folder(self, "Add Folder")
        if folder is None:
            return
        paths = self._images_in(folder, recursive=False)
        if not paths:
            # Cameras and drones often nest photos (DCIM/100MEDIA, 101MEDIA…).
            nested = self._images_in(folder, recursive=True)
            if nested and QMessageBox.question(
                self,
                "Add Folder",
                f"No photos directly in {folder.name}, but {len(nested)} in its subfolders. Add those?",
            ) == QMessageBox.StandardButton.Yes:
                paths = nested
        if not paths:
            self.statusBar().showMessage(f"No images found in {folder}", 5000)
            return
        self._import_photo_paths(paths)

    def _images_in(self, folder: Path, recursive: bool) -> list[Path]:
        candidates = folder.rglob("*") if recursive else folder.iterdir()
        try:
            return sorted(p for p in candidates if p.suffix.lower() in self.IMAGE_SUFFIXES and p.is_file())
        except OSError as exc:
            logger.warning("Could not list %s: %s", folder, exc)
            return []

    IMAGE_SUFFIXES: ClassVar[set[str]] = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp", ".webp"}

    def _import_photo_paths(self, paths: list[Path]) -> None:
        if self.project is None or self.project.active_chunk is None:
            return
        chunk = self.project.active_chunk
        already = {img.path.resolve() for img in chunk.images.values()}
        new_paths = [p for p in paths if p.resolve() not in already]
        skipped = len(paths) - len(new_paths)
        if skipped:
            logger.info("Skipped %d photo(s) already in the chunk", skipped)
        if not new_paths:
            self.statusBar().showMessage("Those photos are already in the chunk", 5000)
            return
        try:
            added = chunk.add_photos(new_paths)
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
        chunk = self.project.active_chunk if self.project else None
        if chunk is not None:
            for field in ("sparse_cloud_status", "dense_cloud_status", "mesh_status", "texture_status"):
                if getattr(chunk, field) == ReconstructionStatus.BUILDING:
                    setattr(chunk, field, ReconstructionStatus.FAILED)
            self._refresh_all()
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

        pairing_box = QComboBox(dialog)
        pairing_box.addItems(list(sfm.PAIR_PRESELECTION))
        pairing_box.setToolTip(
            "Which photo pairs are matched. Auto: GPS neighbours when the photos have GPS "
            f"(drones), every pair up to {sfm.AUTO_EXHAUSTIVE_LIMIT} photos, otherwise "
            "neighbours in file-name order. Exhaustive is the most thorough and the slowest."
        )
        form.addRow("Pair preselection:", pairing_box)

        mapper_box = QComboBox(dialog)
        mapper_box.addItems(list(sfm.MAPPERS))
        mapper_box.setToolTip(
            "Incremental: adds photos one by one; the most robust. "
            "Global (GLOMAP): solves all cameras at once; much faster on big sets."
        )
        form.addRow("Method:", mapper_box)

        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel, dialog
        )
        buttons.accepted.connect(dialog.accept)
        buttons.rejected.connect(dialog.reject)
        form.addRow(buttons)

        if dialog.exec() != QDialog.DialogCode.Accepted:
            return None
        return sfm.AlignmentSettings(
            accuracy=accuracy_box.currentText(),
            max_num_features=features_box.value(),
            pair_preselection=pairing_box.currentText(),
            mapper=mapper_box.currentText(),
        )

    def _on_align_succeeded(self, result: AlignmentResult) -> None:
        if self.project is None or self.project.active_chunk is None:
            return
        self.project.mark_dirty()
        chunk = self.project.active_chunk
        self._sparse_clouds[chunk.id] = result.point_cloud
        self._camera_poses[chunk.id] = result.camera_poses
        # Dense cloud, model and texture were in the old alignment's frame.
        self._dense_clouds.pop(chunk.id, None)
        chunk.dense_cloud_status = ReconstructionStatus.NOT_BUILT
        chunk.dense_point_count = 0
        chunk.mesh_status = ReconstructionStatus.NOT_BUILT
        chunk.mesh_path = None
        # A new alignment has a new arbitrary coordinate frame — the old
        # region and object orientation no longer mean anything in it.
        chunk.region_center = None
        chunk.region_size = None
        chunk.model_rotation = [[1.0, 0, 0], [0, 1.0, 0], [0, 0, 1.0]]
        chunk.model_translation = [0.0, 0.0, 0.0]
        chunk.texture_status = ReconstructionStatus.NOT_BUILT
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
        """Numeric version of the region box (display space, aligned with
        the ground grid)."""
        if self.project is None or self.project.active_chunk is None:
            return
        chunk = self.project.active_chunk

        center, size = self.viewport.current_bounds() or ((0.0, 0.0, 0.0), (1.0, 1.0, 1.0))

        dialog = QDialog(self)
        dialog.setWindowTitle("Set Region of Interest")
        form = QFormLayout(dialog)

        enabled_box = QCheckBox("Clip viewport to this box", dialog)
        enabled_box.setChecked(chunk.region_center is not None)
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
            chunk.region_center = [s.value() for s in center_spins]
            chunk.region_size = [max(s.value(), 1e-6) for s in size_spins]
        else:
            chunk.region_center = None
            chunk.region_size = None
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
        dense = self._dense_clouds.get(chunk.id)
        sparse = self._sparse_clouds.get(chunk.id)
        if dense is None and sparse is None:
            QMessageBox.information(self, "Build Model", "Align photos (and ideally build a point cloud) first.")
            return
        asked = self._ask_mesh_settings(dense, sparse)
        if asked is None:
            return
        settings, limit_to_region = asked
        point_cloud = dense if settings.source == "Dense cloud" and dense is not None else sparse
        if point_cloud is None:
            return
        if limit_to_region:
            mask = self.viewport.points_in_region(point_cloud.xyz)
            if mask is not None:
                point_cloud = point_cloud.subset(mask)
                settings.limited_to_region = True
        centers = [pose.center for pose in self._camera_poses.get(chunk.id, [])]
        output_path = self.project.processing_dir / "meshes" / chunk.id / "poisson.ply"
        self._run_stage(
            f"Building model for {chunk.name}",
            meshing.build_mesh,
            (chunk, point_cloud, output_path),
            self._on_mesh_succeeded,
            kwargs={"settings": settings, "camera_centers": centers or None},
        )

    def _ask_mesh_settings(
        self, dense: SparsePointCloud | None, sparse: SparsePointCloud | None
    ) -> tuple[meshing.MeshSettings, bool] | None:
        """Metashape-style Build Mesh dialog."""
        dialog = QDialog(self)
        dialog.setWindowTitle("Build Model")
        form = QFormLayout(dialog)

        source_box = QComboBox(dialog)
        if dense is not None:
            source_box.addItem(f"Dense cloud ({len(dense):,} points)", "Dense cloud")
        if sparse is not None:
            source_box.addItem(f"Sparse cloud / tie points ({len(sparse):,} points)", "Sparse cloud")
        form.addRow("Source data:", source_box)

        surface_box = QComboBox(dialog)
        surface_box.addItem("Arbitrary (3D)")
        surface_box.setEnabled(False)
        surface_box.setToolTip("Height field (2.5D) is not implemented yet")
        form.addRow("Surface type:", surface_box)

        face_box = QComboBox(dialog)
        custom_spin = QSpinBox(dialog)
        custom_spin.setRange(1_000, 50_000_000)
        custom_spin.setSingleStep(50_000)
        custom_spin.setValue(200_000)
        custom_spin.setGroupSeparatorShown(True)

        def refresh_face_labels() -> None:
            cloud = dense if source_box.currentData() == "Dense cloud" else sparse
            n = len(cloud) if cloud is not None else 0
            current = face_box.currentData() or "Medium"
            face_box.clear()
            for name in meshing.FACE_COUNT_PRESETS:
                faces = meshing.target_face_count(n, meshing.MeshSettings(face_count=name))
                face_box.addItem(f"{name} ({faces:,})", name)
            face_box.addItem("Custom", "Custom")
            face_box.setCurrentIndex(max(face_box.findData(current), 0))

        refresh_face_labels()
        source_box.currentIndexChanged.connect(refresh_face_labels)
        face_box.currentIndexChanged.connect(lambda: custom_spin.setEnabled(face_box.currentData() == "Custom"))
        custom_spin.setEnabled(False)
        face_box.setToolTip("Maximum number of faces; the Poisson surface is decimated down to it")
        form.addRow("Face count:", face_box)
        form.addRow("Custom face count:", custom_spin)

        interpolation_box = QComboBox(dialog)
        interpolation_box.addItems(list(meshing.INTERPOLATION_MODES))
        interpolation_box.setCurrentText("Enabled")
        interpolation_box.setToolTip(
            "Disabled: only surface close to points (holes stay open). "
            "Enabled: small gaps filled. Extrapolated: closed, watertight surface."
        )
        form.addRow("Interpolation:", interpolation_box)

        colors_box = QCheckBox("Calculate vertex colors", dialog)
        colors_box.setChecked(True)
        form.addRow(colors_box)

        region_box = QCheckBox("Build only inside the region box", dialog)
        has_region = self.viewport.points_in_region(np.zeros((1, 3))) is not None
        region_box.setChecked(has_region)
        region_box.setEnabled(has_region)
        form.addRow(region_box)

        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel, dialog
        )
        buttons.accepted.connect(dialog.accept)
        buttons.rejected.connect(dialog.reject)
        form.addRow(buttons)
        if dialog.exec() != QDialog.DialogCode.Accepted:
            return None
        settings = meshing.MeshSettings(
            source=source_box.currentData(),
            face_count=face_box.currentData(),
            custom_face_count=custom_spin.value(),
            interpolation=interpolation_box.currentText(),
            vertex_colors=colors_box.isChecked(),
        )
        return settings, region_box.isChecked()

    def _on_mesh_succeeded(self, result: MeshResult) -> None:
        if self.project is None:
            return
        if self.project.active_chunk is not None:
            # The old texture's UVs belong to the previous mesh.
            self.project.active_chunk.texture_status = ReconstructionStatus.NOT_BUILT
        self.project.mark_dirty()
        logger.info("Mesh: %d vertices, %d faces", result.vertex_count, result.face_count)
        self._refresh_all()
        self.bottom_tabs.setCurrentWidget(self.quality_panel)

    def _build_texture(self) -> None:
        if self.project is None or self.project.active_chunk is None:
            return
        chunk = self.project.active_chunk
        if chunk.mesh_status != ReconstructionStatus.BUILT or not chunk.mesh_path:
            QMessageBox.information(self, "Build Texture", "Build the model first.")
            return
        settings = self._ask_texture_settings()
        if settings is None:
            return
        self._run_stage(
            f"Building texture for {chunk.name}",
            texturing.build_texture,
            (
                chunk,
                Path(chunk.mesh_path),
                self.project.processing_dir / "sparse" / chunk.id,
                self.project.processing_dir / "textures" / chunk.id,
            ),
            self._on_texture_succeeded,
            kwargs={"settings": settings},
        )

    def _ask_texture_settings(self) -> texturing.TextureSettings | None:
        dialog = QDialog(self)
        dialog.setWindowTitle("Build Texture")
        form = QFormLayout(dialog)
        mapping = QComboBox(dialog)
        mapping.addItem("Generic")
        mapping.setEnabled(False)
        form.addRow("Mapping mode:", mapping)
        blending = QComboBox(dialog)
        blending.addItem("Mosaic (best photo per face)")
        blending.setEnabled(False)
        blending.setToolTip("Average and other blending modes are not implemented yet")
        form.addRow("Blending mode:", blending)
        size_box = QComboBox(dialog)
        for size in texturing.TEXTURE_SIZES:
            size_box.addItem(f"{size} x {size}", size)
        size_box.setCurrentIndex(texturing.TEXTURE_SIZES.index(4096))
        size_box.setToolTip("Bigger keeps more photo detail; 8192 needs ~256 MB of video memory")
        form.addRow("Texture size:", size_box)
        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel, dialog
        )
        buttons.accepted.connect(dialog.accept)
        buttons.rejected.connect(dialog.reject)
        form.addRow(buttons)
        if dialog.exec() != QDialog.DialogCode.Accepted:
            return None
        return texturing.TextureSettings(texture_size=int(size_box.currentData()))

    def _on_texture_succeeded(self, result: texturing.TextureResult) -> None:
        if self.project is None:
            return
        self.project.mark_dirty()
        logger.info(
            "Texture: %dx%d, %d patches, %.1f%% of faces seen — exported to %s",
            result.texture_size,
            result.texture_size,
            result.chart_count,
            result.textured_face_fraction * 100,
            result.output_dir / texturing.OBJ_NAME,
        )
        self.act_show_texture.setChecked(True)
        self._refresh_all()

    def _set_workflow_actions_enabled(self, enabled: bool) -> None:
        for action in (
            self.act_import_photos,
            self.act_add_folder,
            self.act_align,
            self.act_build_dense,
            self.act_build_mesh,
            self.act_build_texture,
        ):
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

        mesh_built = chunk is not None and chunk.mesh_status == ReconstructionStatus.BUILT and sparse_built
        self.act_build_texture.setEnabled(texturing.is_available() and mesh_built)
        if not texturing.is_available():
            self.act_build_texture.setToolTip("Requires Open3D and pycolmap — pip install hylomorph[mesh,colmap]")
        elif not mesh_built:
            self.act_build_texture.setToolTip("Build Model first")
        else:
            self.act_build_texture.setToolTip("Texture the model from the aligned photos (mosaic)")

    def _show_about(self) -> None:
        QMessageBox.about(
            self,
            "About Hylomorph",
            "<b>Hylomorph Studio</b><br>Beyond Geometry<br><br>"
            "Open-source photogrammetry, semantic reconstruction and material "
            "intelligence.",
        )

    def _on_region_changed(self, region: tuple[list[float], list[float]] | None) -> None:
        """Persist a region (center, size) edited inside the viewport (drag
        or first-time fit). Deliberately no _refresh_all: the viewport has
        already redrawn, and this can fire from within its own refresh."""
        if self.project is None or self.project.active_chunk is None:
            return
        chunk = self.project.active_chunk
        chunk.region_center, chunk.region_size = region if region is not None else (None, None)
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
        keep = np.ones(len(cloud), dtype=bool)
        keep[indices] = False
        cloud = cloud.subset(keep)

        if chunk.id in self._dense_clouds:
            self._dense_clouds[chunk.id] = cloud
            chunk.dense_point_count = len(cloud)
        else:
            self._sparse_clouds[chunk.id] = cloud
            chunk.sparse_point_count = len(cloud)
        self.project.mark_dirty()
        logger.info("Deleted %d point(s)", len(indices))
        self._refresh_all()

    def _refresh_all(self) -> None:
        chunk = self.project.active_chunk if self.project else None
        point_cloud = None
        if chunk is not None:
            point_cloud = self._dense_clouds.get(chunk.id)
            if point_cloud is None or len(point_cloud) == 0:
                point_cloud = self._sparse_clouds.get(chunk.id)
        self.workspace_panel.refresh(self.project)
        self.photos_panel.refresh(chunk)
        self.quality_panel.refresh(chunk)
        self.viewport.refresh(chunk, point_cloud, self._camera_poses.get(chunk.id) if chunk else None)
        self.properties_panel.clear()
        self._update_action_states()
