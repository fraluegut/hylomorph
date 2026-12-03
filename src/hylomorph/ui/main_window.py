"""The main application window: menus, toolbar, docks and viewport."""

from __future__ import annotations

import logging
import re
import time
from pathlib import Path
from typing import ClassVar

import numpy as np
from PySide6.QtCore import QSize, Qt, QThread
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
    QLabel,
    QListWidget,
    QListWidgetItem,
    QMainWindow,
    QMenu,
    QMessageBox,
    QSpinBox,
    QTabWidget,
    QToolButton,
    QWidget,
)

from hylomorph.core import photo_sets
from hylomorph.core.chunk import ORIGINAL_PHOTO_SET, ReconstructionStatus, staged_names
from hylomorph.core.exceptions import ImageImportError, ProjectError
from hylomorph.core.project import Project
from hylomorph.engines import estimates
from hylomorph.engines.colmap import mvs, sfm
from hylomorph.engines.colmap.mvs import DenseResult
from hylomorph.engines.colmap.sfm import AlignmentResult, CameraPose, SparsePointCloud
from hylomorph.reconstruction import meshing, texturing
from hylomorph.reconstruction.meshing import MeshResult
from hylomorph.resources import sample_photo_paths
from hylomorph.ui import open_project, recent_projects
from hylomorph.ui.dialogs import (
    DenseCloudDialog,
    PhotoCopiesDialog,
    format_bytes,
    format_duration,
    record_patch_match_timing,
    record_stage_time,
    stage_factor,
)
from hylomorph.ui.file_dialogs import pick_folder, pick_photos
from hylomorph.ui.icons import icon
from hylomorph.ui.panels.console_panel import ConsolePanel
from hylomorph.ui.panels.photos_panel import PhotosPanel
from hylomorph.ui.panels.properties_panel import PropertiesPanel
from hylomorph.ui.panels.quality_panel import QualityPanel
from hylomorph.ui.panels.workspace_panel import WorkspacePanel
from hylomorph.ui.progress import StageProgressDialog
from hylomorph.ui.viewport import UP_AXIS_OPTIONS, Viewport
from hylomorph.ui.workers import StageWorker

logger = logging.getLogger(__name__)


class MainWindow(QMainWindow):
    def __init__(self) -> None:
        super().__init__()
        self.project: Project | None = None
        self._stage_thread: QThread | None = None
        self._stage_worker: StageWorker | None = None
        self._stage_started = 0.0
        self._progress: StageProgressDialog | None = None
        self._step_started = 0.0
        self._stage_estimate: tuple[str, float] | None = None  # (calibration key, model seconds)
        self._stage_ok = False
        self._sparse_clouds: dict[str, SparsePointCloud] = {}  # chunk id -> sparse cloud
        self._camera_poses: dict[str, list[CameraPose]] = {}  # chunk id -> aligned camera poses
        self._dense_clouds: dict[str, SparsePointCloud] = {}  # chunk id -> dense cloud
        self._opening_path: Path | None = None
        self._result_cache: dict[tuple, object] = {}  # (kind, path) -> loaded result
        self._refreshing = False

        self.setWindowTitle("Hylomorph Studio — Beyond Geometry")
        self.resize(1440, 900)
        self.setAcceptDrops(True)

        self.viewport = Viewport()
        self.viewport.files_dropped.connect(self._import_photo_paths)
        self.viewport.points_delete_requested.connect(self._delete_points)
        self.viewport.region_changed.connect(self._on_region_changed)
        self.viewport.ground_changed.connect(self._on_ground_changed)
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
        self.workspace_panel.display_mode_requested.connect(self._set_display_mode)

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
        self.act_build_dense = make("Build Dense Cloud…", self._build_dense_cloud, "point_cloud")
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
        self.act_undo = make("Undo", self._undo, shortcut=QKeySequence.StandardKey.Undo, enabled=False)
        self.act_redo = make("Redo", self._redo, shortcut="Ctrl+Y", enabled=False)
        self.act_redo.setShortcuts([QKeySequence("Ctrl+Y"), QKeySequence("Ctrl+Shift+Z")])
        self.act_history = make("History…", self._show_history, tip="Every step, to go back or forward")
        self.act_photo_copies = make("Photo Copies (lighter files)…", self._photo_copies,
                                     tip="Reduced copies of the photos; the originals are never changed")
        self.act_free_space = make("Free Disk Space…", self._free_disk_space,
                                   tip="Delete results no history step uses")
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
        # What the viewport shows (Metashape's view buttons); exclusive.
        self.display_actions = {
            mode: make(label, lambda checked=False, m=mode: self._set_display_mode(m), icon_name,
                       shortcut, tip, checkable=True)
            for mode, label, icon_name, shortcut, tip in (
                ("tie_points", "Tie Points", "view_tie_points", None, "Show tie points (sparse cloud)"),
                ("dense_cloud", "Dense Cloud", "view_dense_cloud", None, "Show the dense point cloud"),
                ("solid", "Model Solid", "view_solid", None, "Show the 3D model, shaded"),
                ("textured", "Model Textured", "textured", "X", "Show the 3D model with its texture"),
            )
        }
        display_group = QActionGroup(self)
        display_group.setExclusive(True)
        for action in self.display_actions.values():
            display_group.addAction(action)
        self.display_actions["tie_points"].setChecked(True)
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
        self.act_ground_lowest = make("Ground to Lowest Points", self._ground_to_lowest,
                                      tip="Move the ground grid down (or up) to just under the model. "
                                          "You can also drag the orange handles on the grid's edges.")
        self.act_ground_reset = make("Reset Ground Height", lambda: self._set_ground_level(0.0))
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
        self.recent_menu = file_menu.addMenu("Recent Projects")
        self._recent_actions_anchor = file_menu.addSeparator()
        file_menu.addAction(self.act_exit)
        self._file_menu = file_menu
        self._recent_file_actions: list[QAction] = []
        self._rebuild_recent_menu()

        edit_menu = menubar.addMenu("&Edit")
        edit_menu.addActions([self.act_undo, self.act_redo, self.act_history])
        edit_menu.addSeparator()
        edit_menu.addAction(self.act_delete)

        view_menu = menubar.addMenu("&View")
        view_menu.addActions([self.act_zoom_in, self.act_zoom_out, self.act_reset_view])
        predefined = view_menu.addMenu("Predefined Views")
        predefined.addActions(list(self.view_actions.values()))
        view_menu.addSeparator()
        view_menu.addActions(list(self.display_actions.values()))
        view_menu.addSeparator()
        view_menu.addActions([self.act_show_cameras, self.act_show_gimbal, self.act_show_region])
        view_menu.addSeparator()
        panes = view_menu.addMenu("Panes")
        for dock in self._docks.values():
            panes.addAction(dock.toggleViewAction())

        workflow_menu = menubar.addMenu("&Workflow")
        workflow_menu.addActions([self.act_import_photos, self.act_add_folder])
        workflow_menu.addSeparator()
        # Processing order: tie points -> dense cloud -> model -> texture.
        workflow_menu.addActions([self.act_align, self.act_build_dense, self.act_build_mesh, self.act_build_texture])
        workflow_menu.addActions(self.unimplemented_workflow)  # Tiled Model, DEM, Orthomosaic, Panorama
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
        tools_menu.addActions([self.act_ground_plane, self.act_ground_lowest, self.act_ground_reset, self.act_roi])
        tools_menu.addSeparator()
        tools_menu.addActions([self.act_photo_copies, self.act_free_space])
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
            list(self.display_actions.values()),
            [self.act_show_cameras],
        ]
        for i, group in enumerate(groups):
            if i:
                toolbar.addSeparator()
            toolbar.addActions(group)

        # Arrow next to Open: the recent projects.
        open_button = toolbar.widgetForAction(self.act_open)
        if isinstance(open_button, QToolButton):
            self._open_button_menu = QMenu(open_button)
            open_button.setMenu(self._open_button_menu)
            open_button.setPopupMode(QToolButton.ToolButtonPopupMode.MenuButtonPopup)
            self._rebuild_recent_menu()

    # -- project operations -------------------------------------------------

    def _rebuild_recent_menu(self) -> None:
        """Last 4 projects: in File > Recent Projects, directly in the File
        menu (Alt+1…4), and under the toolbar Open button's arrow."""
        paths = recent_projects.load()
        for menu in (self.recent_menu, getattr(self, "_open_button_menu", None)):
            if menu is None:
                continue
            menu.clear()
            for path in paths:
                action = menu.addAction(f"{path.stem}   —   {path.parent}")
                action.setToolTip(str(path))
                action.triggered.connect(lambda checked=False, p=path: self._open_project_path(p))
            if not paths:
                menu.addAction("No recent projects").setEnabled(False)
            else:
                menu.addSeparator()
                menu.addAction("Clear List", self._clear_recent)
        self.recent_menu.setEnabled(True)

        for action in self._recent_file_actions:
            self._file_menu.removeAction(action)
        self._recent_file_actions = []
        for i, path in enumerate(paths, start=1):
            action = QAction(f"&{i}  {path.stem}", self)
            action.setShortcut(QKeySequence(f"Alt+{i}"))
            action.setToolTip(str(path))
            action.triggered.connect(lambda checked=False, p=path: self._open_project_path(p))
            self._file_menu.insertAction(self._recent_actions_anchor, action)
            self._recent_file_actions.append(action)

    def _clear_recent(self) -> None:
        recent_projects.clear()
        self._rebuild_recent_menu()

    _CACHE_LIMIT = 8

    def _cached(self, key: tuple, load):
        """Loaded results by (kind, path) — undo/redo flips between a few
        versions, so keep the last ones in memory instead of re-reading."""
        if key in self._result_cache:
            value = self._result_cache.pop(key)
        else:
            value = load()
            if value is None:
                return None
        self._result_cache[key] = value
        while len(self._result_cache) > self._CACHE_LIMIT:
            self._result_cache.pop(next(iter(self._result_cache)))
        return value

    def _load_saved_results(self) -> None:
        """Make the in-memory tie points / cameras / dense cloud match the
        paths the project currently points at (after opening, undo, redo)."""
        if self.project is None:
            return
        for chunk in self.project.manifest.chunks.values():
            model_dir = chunk.sparse_model_dir if chunk.sparse_cloud_status == ReconstructionStatus.BUILT else None
            loaded = self._cached(("sparse", model_dir), lambda d=model_dir: sfm.load_alignment(Path(d))) if model_dir else None
            if loaded is None:
                if model_dir:
                    logger.warning("%s: the alignment %s is missing on disk", chunk.name, model_dir)
                    chunk.sparse_cloud_status = ReconstructionStatus.NOT_BUILT
                self._sparse_clouds.pop(chunk.id, None)
                self._camera_poses.pop(chunk.id, None)
            else:
                self._sparse_clouds[chunk.id], self._camera_poses[chunk.id] = loaded

            dense_path = chunk.dense_cloud_path if chunk.dense_cloud_status == ReconstructionStatus.BUILT else None
            dense = self._cached(("dense", dense_path), lambda d=dense_path: mvs.load_dense_cloud(Path(d))) if dense_path else None
            if dense is None:
                if dense_path:
                    logger.warning("%s: the dense cloud %s is missing on disk", chunk.name, dense_path)
                    chunk.dense_cloud_status = ReconstructionStatus.NOT_BUILT
                self._dense_clouds.pop(chunk.id, None)
            else:
                self._dense_clouds[chunk.id] = dense

    # -- undo / redo ----------------------------------------------------------

    def _commit(self, label: str) -> None:
        if self.project is not None:
            self.project.commit(label)
            self._update_history_actions()

    def _undo(self) -> None:
        self._apply_history(self.project.history.undo if self.project else None)

    def _redo(self) -> None:
        self._apply_history(self.project.history.redo if self.project else None)

    def _apply_history(self, step) -> None:
        if step is None:
            return
        if self._stage_thread is not None:
            QMessageBox.information(self, "Undo", "Wait for the running stage to finish (or cancel it).")
            return
        state = step()
        if state is None:
            return
        self.project.restore(state)
        self._load_saved_results()
        self._refresh_all()
        self._update_history_actions()

    def _update_history_actions(self) -> None:
        history = self.project.history if self.project else None
        undo_label = history.undo_label if history else None
        redo_label = history.redo_label if history else None
        self.act_undo.setEnabled(undo_label is not None and self._stage_thread is None)
        self.act_redo.setEnabled(redo_label is not None and self._stage_thread is None)
        self.act_undo.setText(f"Undo {undo_label}" if undo_label else "Undo")
        self.act_redo.setText(f"Redo {redo_label}" if redo_label else "Redo")
        self.act_undo.setToolTip(self.act_undo.text() + " (Ctrl+Z)")
        self.act_redo.setToolTip(self.act_redo.text() + " (Ctrl+Y)")
        self.act_history.setEnabled(history is not None)

    def _show_history(self) -> None:
        """Every recorded step; double-click one to go back (or forward) to it."""
        if self.project is None:
            return
        dialog = QDialog(self)
        dialog.setWindowTitle("History")
        dialog.resize(520, 480)
        layout = QFormLayout(dialog)
        listing = QListWidget(dialog)
        for label, timestamp, current in self.project.history.entries():
            item = QListWidgetItem(f"{time.strftime('%d/%m %H:%M:%S', time.localtime(timestamp))}   {label}")
            if current:
                font = item.font()
                font.setBold(True)
                item.setFont(font)
                item.setText(item.text() + "   ← current")
            listing.addItem(item)
        listing.scrollToBottom()
        layout.addRow(QLabel("Double-click a step to return to it. Nothing is lost: you can move forward again."))
        layout.addRow(listing)

        def jump(item: QListWidgetItem) -> None:
            index = listing.row(item)
            dialog.accept()
            self._apply_history(lambda: self.project.history.jump(index))

        listing.itemDoubleClicked.connect(jump)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Close, dialog)
        buttons.rejected.connect(dialog.reject)
        layout.addRow(buttons)
        dialog.exec()

    def _available_display_modes(self) -> set[str]:
        chunk = self.project.active_chunk if self.project else None
        if chunk is None:
            return set()
        modes = set()
        if chunk.sparse_cloud_status == ReconstructionStatus.BUILT and chunk.id in self._sparse_clouds:
            modes.add("tie_points")
        if chunk.dense_cloud_status == ReconstructionStatus.BUILT and chunk.id in self._dense_clouds:
            modes.add("dense_cloud")
        if chunk.mesh_status == ReconstructionStatus.BUILT and chunk.mesh_path:
            modes.add("solid")
            if chunk.texture_status == ReconstructionStatus.BUILT:
                modes.add("textured")
        return modes

    def _set_display_mode(self, mode: str) -> None:
        if mode not in self._available_display_modes():
            # Keep the button state honest: re-check the view actually shown.
            self.display_actions[self.viewport.display_mode].setChecked(True)
            return
        self.display_actions[mode].setChecked(True)
        self.viewport.set_display_mode(mode)

    def _show_best_view(self) -> None:
        """Switch to the most processed result (after opening a project)."""
        available = self._available_display_modes()
        for mode in ("textured", "solid", "dense_cloud", "tie_points"):
            if mode in available:
                self._set_display_mode(mode)
                return

    def _new_project(self) -> None:
        self.project = Project.new()
        self._refresh_all()
        self._update_history_actions()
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
        self.project.history.reset("New project", self.project.snapshot())
        self._refresh_all()
        self.statusBar().showMessage(f"New project: {self.project.name}")

    def _open_project(self) -> None:
        path_str, _ = QFileDialog.getOpenFileName(self, "Open Project", "", "Hylomorph Project (*.hyl)")
        if path_str:
            self._open_project_path(Path(path_str))

    def _open_project_path(self, path: Path) -> None:
        """Open in the background (loading clouds and photo previews can
        take a while) behind the progress dialog; the window stays live."""
        if self._stage_thread is not None:
            QMessageBox.information(self, "Open Project", "Wait for the running stage to finish.")
            return
        if not path.is_file():
            QMessageBox.critical(self, "Could not open project", f"{path} does not exist.")
            recent_projects.forget(path)
            self._rebuild_recent_menu()
            return
        seconds = open_project.estimate_seconds(path)
        self._opening_path = path
        self._run_stage(
            f"Open Project — {path.name}",
            open_project.open_project,
            (path,),
            # A bound method, not a lambda: a lambda would run on the
            # worker thread (it has no thread affinity) and touch widgets there.
            self._on_project_opened,
            estimate=("open", seconds) if seconds else None,
            log_dir=path.parent / f"{path.stem}_data" / "logs",
        )

    def _on_project_opened(self, opened: open_project.OpenedProject) -> None:
        path = self._opening_path
        self.project = opened.project
        self._result_cache.clear()
        self._result_cache.update(opened.results)
        recent_projects.remember(path)
        self._rebuild_recent_menu()
        self._sparse_clouds.clear()
        self._dense_clouds.clear()
        self._camera_poses.clear()
        self._refresh_all()
        self._update_history_actions()
        self._show_best_view()
        self.statusBar().showMessage(f"Opened {path}")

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
        recent_projects.remember(path)
        self._rebuild_recent_menu()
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
        logger.info("Imported %d photo(s)", len(added))
        self._commit(f"Add {len(added)} photo(s)")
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

    def _run_stage(
        self,
        label: str,
        fn,
        args: tuple,
        on_succeeded,
        kwargs: dict | None = None,
        estimate: tuple[str, float] | None = None,
        log_dir: Path | None = None,
    ) -> None:
        """Run an engine stage off the GUI thread, with a progress dialog
        (overall bar from the time estimate, step bar from real counts),
        live Console output, a log file and a Cancel button.

        `estimate` is (calibration key, model seconds): the dialog shows the
        model times this PC's learned factor, and a successful run updates
        that factor.
        """
        if self._stage_thread is not None:
            QMessageBox.information(self, label, "Another stage is already running.")
            return

        self.bottom_tabs.setCurrentWidget(self.console_panel)
        stamp = time.strftime("%Y%m%d_%H%M%S")
        slug = re.sub(r"[^A-Za-z0-9]+", "_", label).strip("_").lower()[:48]
        logs = log_dir or (self.project.processing_dir / "logs" if self.project else None)
        if logs is not None:
            self.console_panel.start_file(logs / f"{stamp}_{slug}.log")
        self.console_panel.append_stage(f"— {label} —")
        self.statusBar().showMessage(f"Processing: {label} — see Console for progress…")
        self._set_workflow_actions_enabled(False)

        self._stage_estimate = estimate
        shown = estimate[1] * stage_factor(estimate[0]) if estimate else None
        if shown:
            self.console_panel.append_stage(f"Estimated time: {format_duration(shown)}")

        self._stage_started = time.monotonic()
        self._stage_ok = False
        self._stage_thread = QThread(self)
        self._stage_worker = StageWorker(fn, *args, **(kwargs or {}))
        self._stage_worker.moveToThread(self._stage_thread)
        self._stage_label = label

        self._progress = StageProgressDialog(label, shown, self._stage_worker.cancellable, self)
        self._progress.cancel_requested.connect(self._cancel_stage)
        self._progress.show()
        self._step_started = time.monotonic()

        self._stage_thread.started.connect(self._stage_worker.run)
        self._stage_worker.log.connect(self.console_panel.append_stage)
        self._stage_worker.log.connect(self._update_progress_dialog)
        self._stage_worker.native_log.connect(self.console_panel.append_native)
        self._stage_worker.progress_hint.connect(self._update_progress_dialog)
        self._stage_worker.succeeded.connect(self._mark_stage_ok)
        self._stage_worker.succeeded.connect(on_succeeded)
        self._stage_worker.failed.connect(self._on_stage_failed)  # bound method: runs on the GUI thread
        self._stage_worker.cancelled.connect(self._on_stage_cancelled)
        self._stage_worker.finished.connect(self._on_stage_finished)

        self._stage_thread.start()
        self._update_history_actions()  # no undo while a stage runs

    def _mark_stage_ok(self, _result) -> None:
        self._stage_ok = True

    _PROGRESS_RE = re.compile(r"(\d+)/(\d+) (?:photos|blocks)")

    def _update_progress_dialog(self, message: str) -> None:
        """Step bar: a real fraction when the message carries counts
        ("12/148 photos"), the sliding-bricks animation otherwise."""
        if self._progress is None:
            return
        match = self._PROGRESS_RE.search(message)
        if match:
            self._progress.set_step(message, int(match.group(1)), int(match.group(2)))
        else:
            self._progress.set_step(message)

    def _cancel_stage(self) -> None:
        if self._stage_worker is None:
            return
        self._stage_worker.cancel()
        if self._progress is not None:
            self._progress.set_cancelling()
        self.console_panel.append_stage("Cancel requested…")

    def _on_stage_cancelled(self) -> None:
        """Nothing a cancelled stage wrote becomes current: go back to the
        last recorded state (its partial folder is left for Free Disk Space)."""
        self.console_panel.append_stage(f"— {self._stage_label}: cancelled —")
        if self.project is not None:
            state = self.project.history.current()
            if state is not None:
                self.project.restore(state)
        self._refresh_all()
        self.statusBar().showMessage(f"{self._stage_label}: cancelled", 8000)

    def _on_stage_failed(self, message: str) -> None:
        label = self._stage_label
        logger.error("%s failed: %s", label, message)
        chunk = self.project.active_chunk if self.project else None
        if chunk is not None:
            for field in ("sparse_cloud_status", "dense_cloud_status", "mesh_status", "texture_status"):
                if getattr(chunk, field) == ReconstructionStatus.BUILDING:
                    setattr(chunk, field, ReconstructionStatus.FAILED)
            self._refresh_all()
        QMessageBox.critical(self, f"{label} failed", message)

    def _on_stage_finished(self) -> None:
        elapsed = time.monotonic() - self._stage_started
        self.console_panel.append_stage(f"— finished in {elapsed // 60:.0f} min {elapsed % 60:.0f} s —")
        self.console_panel.stop_file()
        if self._stage_ok and self._stage_estimate is not None:
            record_stage_time(self._stage_estimate[0], elapsed, self._stage_estimate[1])
        if self._progress is not None:
            self._progress.finish()
            self._progress.close()
            self._progress.deleteLater()
            self._progress = None
        self.statusBar().showMessage("Ready")

        if self._stage_thread is not None:
            self._stage_thread.quit()
            self._stage_thread.wait()
            self._stage_thread.deleteLater()
        self._stage_thread = None
        self._stage_worker = None
        self._update_action_states()
        self._update_history_actions()

    @staticmethod
    def _version_name(prefix: str) -> str:
        return f"{prefix}_{time.strftime('%Y%m%d_%H%M%S')}"

    def _align_photos(self) -> None:
        if self.project is None or self.project.active_chunk is None:
            return
        chunk = self.project.active_chunk
        if chunk.photo_count == 0:
            QMessageBox.information(self, "Align Photos", "Import photos before aligning.")
            return
        settings = self._ask_alignment_settings(chunk)
        if settings is None:
            return
        root = self.project.processing_dir
        workspace = root / "sparse" / chunk.id / self._version_name("align")
        staging = root / "images" / chunk.id / "original"
        photo_set = chunk.photo_sets.get(chunk.active_photo_set)
        self._run_stage(
            f"Aligning {chunk.photo_count} photo(s) in {chunk.name}",
            sfm.align_photos,
            (chunk, workspace, staging),
            self._on_align_succeeded,
            kwargs={"settings": settings, "photo_set": photo_set},
            estimate=("align", sum(self._align_estimate_parts(chunk, settings, chunk.active_photo_set).values())),
        )

    def _align_estimate_parts(self, chunk, settings: sfm.AlignmentSettings, photo_set_id: str) -> dict[str, float]:
        photo_set = chunk.photo_sets.get(photo_set_id)
        staging = self.project.processing_dir / "images" / chunk.id / "original"
        names = staged_names(chunk)
        copy_needed = photo_set is None and not all((staging / names[i]).exists() for i in chunk.images)
        return estimates.align_parts(
            chunk,
            sfm.ACCURACY_PRESETS.get(settings.accuracy, -1),
            settings.max_num_features,
            settings.pair_preselection,
            settings.mapper,
            photo_max_size=photo_set.max_size if photo_set else -1,
            copy_needed=copy_needed,
        )

    def _ask_alignment_settings(self, chunk) -> sfm.AlignmentSettings | None:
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

        photos_box = QComboBox(dialog)
        photos_box.addItem(
            f"Original files ({format_bytes(photo_sets.original_bytes(chunk))})", ORIGINAL_PHOTO_SET
        )
        for photo_set in chunk.photo_sets.values():
            photos_box.addItem(f"Copy: {photo_set.label} ({format_bytes(photo_set.total_bytes)})", photo_set.id)
        photos_box.setCurrentIndex(max(photos_box.findData(chunk.active_photo_set), 0))
        photos_box.setToolTip(
            "Which files to align: the originals, or a lighter copy made with "
            "Tools > Photo Copies (the originals are never changed)."
        )
        form.addRow("Photos:", photos_box)

        estimate_label = QLabel(dialog)
        estimate_label.setWordWrap(True)
        estimate_label.setMinimumWidth(420)
        form.addRow("Estimated time:", estimate_label)

        def current_settings() -> sfm.AlignmentSettings:
            return sfm.AlignmentSettings(
                accuracy=accuracy_box.currentText(),
                max_num_features=features_box.value(),
                pair_preselection=pairing_box.currentText(),
                mapper=mapper_box.currentText(),
            )

        def update_estimate() -> None:
            parts = self._align_estimate_parts(chunk, current_settings(), photos_box.currentData())
            factor = stage_factor("align")
            total = sum(parts.values()) * factor
            detail = ", ".join(f"{name} {format_duration(sec * factor)}" for name, sec in parts.items())
            estimate_label.setText(f"<b>{format_duration(total)}</b><br><small>{detail}</small>")

        for box in (accuracy_box, pairing_box, mapper_box, photos_box):
            box.currentIndexChanged.connect(update_estimate)
        features_box.valueChanged.connect(update_estimate)
        update_estimate()

        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel, dialog
        )
        buttons.accepted.connect(dialog.accept)
        buttons.rejected.connect(dialog.reject)
        form.addRow(buttons)

        if dialog.exec() != QDialog.DialogCode.Accepted:
            return None
        chunk.active_photo_set = photos_box.currentData()
        return sfm.AlignmentSettings(
            accuracy=accuracy_box.currentText(),
            max_num_features=features_box.value(),
            pair_preselection=pairing_box.currentText(),
            mapper=mapper_box.currentText(),
        )

    def _on_align_succeeded(self, result: AlignmentResult) -> None:
        if self.project is None or self.project.active_chunk is None:
            return
        chunk = self.project.active_chunk
        chunk.alignment_dir = str(result.sparse_path.parent)
        chunk.sparse_model_dir = str(result.model_dir) if result.model_dir else None
        chunk.alignment_image_dir = str(result.image_dir) if result.image_dir else None
        chunk.alignment_photo_set = chunk.active_photo_set
        if result.model_dir is not None:
            self._result_cache[("sparse", str(result.model_dir))] = (result.point_cloud, result.camera_poses)
        # Dense cloud, model and texture were in the old alignment's frame
        # (they stay on disk: undo brings them back).
        chunk.dense_cloud_status = ReconstructionStatus.NOT_BUILT
        chunk.dense_point_count = 0
        chunk.dense_dir = chunk.dense_cloud_path = chunk.dense_quality = None
        chunk.mesh_status = ReconstructionStatus.NOT_BUILT
        chunk.mesh_path = None
        chunk.texture_dir = None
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
        self._commit("Align Photos")
        self._refresh_all()
        self._set_display_mode("tie_points")
        self.bottom_tabs.setCurrentWidget(self.quality_panel)

    def _build_dense_cloud(self) -> None:
        if self.project is None or self.project.active_chunk is None:
            return
        chunk = self.project.active_chunk
        if chunk.sparse_cloud_status != ReconstructionStatus.BUILT or not chunk.sparse_model_dir:
            QMessageBox.information(self, "Build Dense Cloud", "Align photos first.")
            return
        dialog = DenseCloudDialog(chunk, self)
        if dialog.exec() != QDialog.DialogCode.Accepted:
            return
        if dialog.open_photo_copies:
            self._photo_copies()
            return
        dense_dir = Path(chunk.alignment_dir or self.project.processing_dir) / self._version_name(
            f"dense_{dialog.chosen_quality.lower()}"
        )
        self._run_stage(
            f"Building dense cloud ({dialog.chosen_quality}) for {chunk.name}",
            mvs.dense_reconstruct,
            (chunk, Path(chunk.sparse_model_dir), Path(chunk.alignment_image_dir or ""), dense_dir),
            self._on_dense_succeeded,
            kwargs={"settings": mvs.DenseSettings(quality=dialog.chosen_quality)},
            estimate=("dense", dialog.model_seconds.get(dialog.chosen_quality, 0.0)),
        )

    # -- photo copies & disk ------------------------------------------------------

    def _photo_copies(self) -> None:
        if self.project is None or self.project.active_chunk is None:
            return
        chunk = self.project.active_chunk
        if chunk.photo_count == 0:
            QMessageBox.information(self, "Photo Copies", "Import photos first.")
            return
        dialog = PhotoCopiesDialog(chunk, self)
        if dialog.exec() != QDialog.DialogCode.Accepted or dialog.action is None:
            return
        kind, value = dialog.action
        if kind == "use":
            chunk.active_photo_set = str(value)
            self._commit("Choose photos for alignment")
            self.statusBar().showMessage("The next Align Photos will use these photos.", 8000)
        elif kind == "delete":
            photo_set = chunk.photo_sets.get(str(value))
            if photo_set is None:
                return
            if chunk.alignment_photo_set == photo_set.id and chunk.sparse_cloud_status == ReconstructionStatus.BUILT:
                QMessageBox.information(
                    self, "Photo Copies", "The current alignment uses this copy; align with other photos first."
                )
                return
            del chunk.photo_sets[photo_set.id]
            if chunk.active_photo_set == photo_set.id:
                chunk.active_photo_set = ORIGINAL_PHOTO_SET
            # The files stay until Free Disk Space, so undo can bring the copy back.
            self._commit(f"Remove photo copy ({photo_set.label})")
            self._refresh_all()
        elif kind == "create":
            self._run_stage(
                f"Creating a lighter copy of {chunk.photo_count} photos",
                photo_sets.create_photo_set,
                (chunk, self.project.processing_dir / "photo_sets" / chunk.id, int(value)),
                self._on_photo_set_created,
                estimate=("photo_copy", estimates.photo_copy_seconds(chunk)),
            )

    def _on_photo_set_created(self, photo_set) -> None:
        if self.project is None or self.project.active_chunk is None:
            return
        chunk = self.project.active_chunk
        chunk.photo_sets[photo_set.id] = photo_set
        chunk.active_photo_set = photo_set.id
        self._commit(f"Create photo copy ({photo_set.label})")
        self._refresh_all()
        QMessageBox.information(
            self,
            "Photo Copies",
            f"Copy created ({photo_set.label}, {format_bytes(photo_set.total_bytes)}) in\n{photo_set.directory}\n\n"
            "The next Align Photos will use it. The original files are unchanged; "
            "switch back to them in Tools > Photo Copies or in the Align Photos dialog.",
        )

    def _free_disk_space(self) -> None:
        """Delete result folders that no history step points at — and,
        if asked, the undo history itself so older results can go too."""
        if self.project is None or self._stage_thread is not None:
            return
        from hylomorph.core import storage

        root = self.project.processing_dir
        unused = storage.unreferenced(root, self.project.history.all_states() + [self.project.snapshot()])
        old = storage.unreferenced(root, [self.project.snapshot()])
        unused_bytes = sum(storage.size_of(p) for p in unused)
        old_bytes = sum(storage.size_of(p) for p in old)
        box = QMessageBox(self)
        box.setWindowTitle("Free Disk Space")
        box.setText(
            f"Results no undo step uses: <b>{format_bytes(unused_bytes)}</b> in {len(unused)} folder(s) "
            "(e.g. cancelled runs).<br><br>"
            f"Keeping only the current state (this clears Undo/Redo) would free "
            f"<b>{format_bytes(old_bytes)}</b> in {len(old)} folder(s).<br><br>"
            "Original photos are never deleted."
        )
        unused_button = box.addButton("Delete unused only", QMessageBox.ButtonRole.AcceptRole)
        all_button = box.addButton("Keep only current state", QMessageBox.ButtonRole.DestructiveRole)
        box.addButton(QMessageBox.StandardButton.Cancel)
        box.exec()
        if box.clickedButton() is unused_button:
            storage.delete(unused)
            freed = unused_bytes
        elif box.clickedButton() is all_button:
            self.project.history.keep_only_current()
            storage.delete(old)
            freed = old_bytes
            self._result_cache.clear()
            self._update_history_actions()
        else:
            return
        self.statusBar().showMessage(f"Freed {format_bytes(freed)}", 8000)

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
        self._commit("Define Ground Plane")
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
        self._commit("Set Region of Interest")
        self._refresh_all()

    def _on_dense_succeeded(self, result: DenseResult) -> None:
        if self.project is None or self.project.active_chunk is None:
            return
        chunk = self.project.active_chunk
        chunk.dense_dir = str(result.dense_dir)
        chunk.dense_cloud_path = str(result.fused_ply_path)
        chunk.dense_quality = result.quality
        self._result_cache[("dense", chunk.dense_cloud_path)] = result.point_cloud
        record_patch_match_timing(result.patch_match_seconds, result.work_units)
        logger.info("Dense cloud: %d points fused", result.point_count)
        self._commit(f"Build Dense Cloud ({result.quality})")
        self._refresh_all()
        self._set_display_mode("dense_cloud")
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
        if dense is None and self.act_build_dense.isEnabled():
            answer = QMessageBox.question(
                self,
                "Build Model",
                "There is no dense cloud yet. A model built from the tie points alone "
                f"({len(sparse):,} points) will be coarse.\n\n"
                "Build the dense cloud first? (Recommended — then run Build Model again.)",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No | QMessageBox.StandardButton.Cancel,
            )
            if answer == QMessageBox.StandardButton.Yes:
                self._build_dense_cloud()
                return
            if answer != QMessageBox.StandardButton.No:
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
        output_path = self.project.processing_dir / "meshes" / chunk.id / f"{self._version_name('model')}.ply"
        self._run_stage(
            f"Building model for {chunk.name}",
            meshing.build_mesh,
            (chunk, point_cloud, output_path),
            self._on_mesh_succeeded,
            kwargs={"settings": settings, "camera_centers": centers or None},
            estimate=("mesh", estimates.mesh_seconds(len(point_cloud))),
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

        estimate_label = QLabel(dialog)

        def update_estimate() -> None:
            cloud = dense if source_box.currentData() == "Dense cloud" else sparse
            n = len(cloud) if cloud is not None else 0
            if region_box.isChecked() and cloud is not None and n:
                mask = self.viewport.points_in_region(cloud.xyz)
                n = int(mask.sum()) if mask is not None else n
            seconds = estimates.mesh_seconds(n) * stage_factor("mesh")
            estimate_label.setText(f"<b>{format_duration(seconds)}</b> for {n:,} points")

        source_box.currentIndexChanged.connect(update_estimate)
        region_box.toggled.connect(update_estimate)
        update_estimate()
        form.addRow("Estimated time:", estimate_label)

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
            self.project.active_chunk.texture_dir = None
        logger.info("Mesh: %d vertices, %d faces", result.vertex_count, result.face_count)
        self._commit(f"Build Model ({result.face_count:,} faces)")
        self._refresh_all()
        self._set_display_mode("solid")
        self.bottom_tabs.setCurrentWidget(self.quality_panel)

    def _build_texture(self) -> None:
        if self.project is None or self.project.active_chunk is None:
            return
        chunk = self.project.active_chunk
        if chunk.mesh_status != ReconstructionStatus.BUILT or not chunk.mesh_path:
            QMessageBox.information(self, "Build Texture", "Build the model first.")
            return
        settings = self._ask_texture_settings(chunk)
        if settings is None:
            return
        self._run_stage(
            f"Building texture for {chunk.name}",
            texturing.build_texture,
            (
                chunk,
                Path(chunk.mesh_path),
                Path(chunk.sparse_model_dir or ""),
                Path(chunk.alignment_image_dir or ""),
                # The dense cloud's undistorted photos when there are some;
                # otherwise one shared set per alignment.
                Path(chunk.dense_dir) if chunk.dense_dir else Path(chunk.alignment_dir or "") / "texture_views",
                self.project.processing_dir / "textures" / chunk.id / self._version_name("texture"),
            ),
            self._on_texture_succeeded,
            kwargs={"settings": settings},
            estimate=("texture", self._texture_model_seconds(chunk, settings.texture_size)),
        )

    def _texture_model_seconds(self, chunk, texture_size: int) -> float:
        return estimates.texture_seconds(chunk.camera_count_aligned, chunk.mesh_face_count, texture_size)

    def _ask_texture_settings(self, chunk) -> texturing.TextureSettings | None:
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
        estimate_label = QLabel(dialog)

        def update_estimate() -> None:
            seconds = self._texture_model_seconds(chunk, int(size_box.currentData())) * stage_factor("texture")
            estimate_label.setText(
                f"<b>{format_duration(seconds)}</b> for {chunk.camera_count_aligned} photos, "
                f"{chunk.mesh_face_count:,} faces"
            )

        size_box.currentIndexChanged.connect(update_estimate)
        update_estimate()
        form.addRow("Estimated time:", estimate_label)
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
        self._commit(f"Build Texture ({result.texture_size}px)")
        logger.info(
            "Texture: %dx%d, %d patches, %.1f%% of faces seen — exported to %s",
            result.texture_size,
            result.texture_size,
            result.chart_count,
            result.textured_face_fraction * 100,
            result.output_dir / texturing.OBJ_NAME,
        )
        self._refresh_all()
        self._set_display_mode("textured")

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

        available = self._available_display_modes()
        for mode, action in self.display_actions.items():
            action.setEnabled(mode in available)
        if self.viewport.display_mode not in available and available:
            self._show_best_view()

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
        if not self._refreshing:  # an automatic fit while redrawing is not a user step
            self._commit("Edit Region")

    def _on_ground_changed(self, level: float) -> None:
        """The ground grid was dragged by one of its edge handles."""
        if self.project is None or self.project.active_chunk is None:
            return
        self.project.active_chunk.ground_level = level
        self.project.mark_dirty()
        self._commit("Move Ground")
        self.statusBar().showMessage(f"Ground height: {level:+.3f}", 5000)

    def _set_ground_level(self, level: float) -> None:
        if self.project is None or self.project.active_chunk is None:
            return
        self.viewport.set_ground_level(level)
        self._on_ground_changed(level)

    def _ground_to_lowest(self) -> None:
        level = self.viewport.lowest_points_level()
        if level is None:
            self.statusBar().showMessage("Nothing drawn yet to put the ground under.", 5000)
            return
        self._set_ground_level(level)

    def _on_model_transform_changed(self, rotation: list[list[float]], translation: list[float]) -> None:
        if self.project is None or self.project.active_chunk is None:
            return
        chunk = self.project.active_chunk
        chunk.model_rotation = rotation
        chunk.model_translation = translation
        self._commit("Rotate Object")

    def _delete_points(self, indices: list[int]) -> None:
        """Permanently remove box-selected points (Ctrl+drag then Delete in
        the viewport) from whichever cloud is currently displayed — dense
        if built, else sparse, matching _refresh_all's own priority."""
        if self.project is None or self.project.active_chunk is None or not indices:
            return
        chunk = self.project.active_chunk
        kind = self.viewport.displayed_cloud_kind
        cloud = (self._dense_clouds if kind == "dense" else self._sparse_clouds).get(chunk.id)
        if cloud is None or kind is None:
            return
        keep = np.ones(len(cloud), dtype=bool)
        keep[indices] = False
        edited = cloud.subset(keep)

        # Written as a new file next to the old one, never over it: undo
        # simply points back at the previous file.
        stamp = self._version_name("edit")
        try:
            if kind == "dense":
                path = Path(chunk.dense_dir or self.project.processing_dir) / f"{stamp}.ply"
                mvs.write_ply_points(edited, path)
                chunk.dense_cloud_path = str(path)
                chunk.dense_point_count = len(edited)
                self._result_cache[("dense", str(path))] = edited
            else:
                if cloud.ids is None or not chunk.sparse_model_dir:
                    return
                removed_ids = cloud.ids[~keep]
                path = Path(chunk.alignment_dir or self.project.processing_dir) / f"sparse_{stamp}"
                sfm.write_without_points(Path(chunk.sparse_model_dir), removed_ids, path)
                chunk.sparse_model_dir = str(path)
                chunk.sparse_point_count = len(edited)
                self._result_cache[("sparse", str(path))] = (edited, self._camera_poses.get(chunk.id, []))
        except Exception as exc:  # noqa: BLE001 — report, keep the old cloud
            QMessageBox.warning(self, "Delete Points", f"Could not save the edited cloud: {exc}")
            return
        logger.info("Deleted %d point(s)", len(indices))
        self._commit(f"Delete {len(indices):,} points")
        self._refresh_all()

    def _refresh_all(self) -> None:
        self._refreshing = True
        try:
            self._refresh_all_inner()
        finally:
            self._refreshing = False

    def _refresh_all_inner(self) -> None:
        self._load_saved_results()
        chunk = self.project.active_chunk if self.project else None
        self.workspace_panel.refresh(self.project)
        self.photos_panel.refresh(chunk)
        self.quality_panel.refresh(chunk)
        self.viewport.refresh(
            chunk,
            self._sparse_clouds.get(chunk.id) if chunk else None,
            self._dense_clouds.get(chunk.id) if chunk else None,
            self._camera_poses.get(chunk.id) if chunk else None,
        )
        self.properties_panel.clear()
        self._update_action_states()
