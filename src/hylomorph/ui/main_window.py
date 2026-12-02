"""The main application window: menus, toolbar, docks and viewport."""

from __future__ import annotations

import logging
from pathlib import Path

from PySide6.QtCore import Qt, QThread
from PySide6.QtGui import QAction, QKeySequence
from PySide6.QtWidgets import (
    QDockWidget,
    QFileDialog,
    QMainWindow,
    QMessageBox,
    QProgressDialog,
    QTabWidget,
)

from hylomorph.core.exceptions import ImageImportError, ProjectError
from hylomorph.core.project import Project
from hylomorph.engines.colmap import sfm
from hylomorph.engines.colmap.sfm import AlignmentResult, SparsePointCloud
from hylomorph.resources import sample_photo_paths
from hylomorph.ui.panels.console_panel import ConsolePanel
from hylomorph.ui.panels.photos_panel import PhotosPanel
from hylomorph.ui.panels.properties_panel import PropertiesPanel
from hylomorph.ui.panels.quality_panel import QualityPanel
from hylomorph.ui.panels.workspace_panel import WorkspacePanel
from hylomorph.ui.viewport import Viewport
from hylomorph.ui.workers import AlignWorker

logger = logging.getLogger(__name__)


class MainWindow(QMainWindow):
    def __init__(self) -> None:
        super().__init__()
        self.project: Project | None = None
        self._align_thread: QThread | None = None
        self._align_worker: AlignWorker | None = None
        self._progress: QProgressDialog | None = None
        self._point_clouds: dict[str, SparsePointCloud] = {}  # chunk id -> sparse cloud

        self.setWindowTitle("Hylomorph Studio — Beyond Geometry")
        self.resize(1440, 900)

        self.viewport = Viewport()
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
        self.act_align.setEnabled(sfm.is_available())
        self.act_align.setToolTip(
            "Run COLMAP feature extraction, matching and SfM"
            if sfm.is_available()
            else "Requires pycolmap — install with: pip install hylomorph[colmap]"
        )
        self.act_align.triggered.connect(self._align_photos)

        self.act_exit = QAction("Exit", self, shortcut=QKeySequence.StandardKey.Quit)
        self.act_exit.triggered.connect(self.close)

        # Stages not yet implemented: visible, clearly disabled — never fake output.
        self.unimplemented_actions: list[QAction] = []
        for label in (
            "Optimize Cameras",
            "Build Depth Maps",
            "Build Point Cloud",
            "Build Mesh",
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
        for dock in self._docks.values():
            view_menu.addAction(dock.toggleViewAction())

        workflow_menu = menubar.addMenu("&Workflow")
        workflow_menu.addAction(self.act_import_photos)
        workflow_menu.addAction(self.act_align)
        for action in self.unimplemented_actions:
            workflow_menu.addAction(action)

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

    # -- project operations -------------------------------------------------

    def _new_project(self) -> None:
        self.project = Project.new()
        self._refresh_all()
        self.statusBar().showMessage(f"New project: {self.project.name}")

    def _new_project_with_sample_data(self) -> None:
        """Startup default: a fresh project preloaded with the bundled demo
        photo set, so the app shows real, working import/EXIF/viewport
        behaviour immediately instead of an empty shell."""
        self.project = Project.new("South Building (sample)")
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
        try:
            added = self.project.active_chunk.add_photos([Path(p) for p in paths_str])
        except ImageImportError as exc:
            QMessageBox.warning(self, "Import failed", str(exc))
            return
        self.project.mark_dirty()
        logger.info("Imported %d photo(s)", len(added))
        self._refresh_all()

    def _align_photos(self) -> None:
        if self.project is None or self.project.active_chunk is None:
            return
        chunk = self.project.active_chunk
        if chunk.photo_count == 0:
            QMessageBox.information(self, "Align Photos", "Import photos before aligning.")
            return
        if self._align_thread is not None:
            return  # already running

        # Make it unmistakable that something is happening, not frozen:
        # a live progress dialog, a status-bar message, the Console tab
        # raised so log lines stream in, and both triggering actions disabled.
        self.bottom_tabs.setCurrentWidget(self.console_panel)
        self.console_panel.append_line(f"— Aligning {chunk.photo_count} photo(s) in {chunk.name} —")
        self.statusBar().showMessage("Processing: Align Photos — see Console for progress…")
        self.act_align.setEnabled(False)
        self.act_import_photos.setEnabled(False)

        self._progress = QProgressDialog("Running COLMAP feature extraction and SfM…", None, 0, 0, self)
        self._progress.setWindowModality(Qt.WindowModality.WindowModal)
        self._progress.setCancelButton(None)
        self._progress.setMinimumDuration(0)
        self._progress.show()

        workspace = self.project.processing_dir / "sparse" / chunk.id
        self._align_thread = QThread(self)
        self._align_worker = AlignWorker(chunk, workspace)
        self._align_worker.moveToThread(self._align_thread)

        self._align_thread.started.connect(self._align_worker.run)
        self._align_worker.log.connect(self.console_panel.append_line)
        self._align_worker.succeeded.connect(self._on_align_succeeded)
        self._align_worker.failed.connect(self._on_align_failed)
        self._align_worker.finished.connect(self._on_align_finished)

        self._align_thread.start()

    def _on_align_succeeded(self, result: AlignmentResult) -> None:
        if self.project is None or self.project.active_chunk is None:
            return
        self.project.mark_dirty()
        self._point_clouds[self.project.active_chunk.id] = result.point_cloud
        logger.info(
            "Aligned %d/%d cameras, %d sparse points",
            result.cameras_aligned,
            result.cameras_total,
            result.sparse_point_count,
        )
        self._refresh_all()
        self.bottom_tabs.setCurrentWidget(self.quality_panel)

    def _on_align_failed(self, message: str) -> None:
        logger.error("Alignment failed: %s", message)
        QMessageBox.critical(self, "Alignment failed", message)

    def _on_align_finished(self) -> None:
        self._progress.close()
        self.act_align.setEnabled(sfm.is_available())
        self.act_import_photos.setEnabled(True)
        self.statusBar().showMessage("Ready")

        if self._align_thread is not None:
            self._align_thread.quit()
            self._align_thread.wait()
            self._align_thread.deleteLater()
        self._align_thread = None
        self._align_worker = None

    def _show_about(self) -> None:
        QMessageBox.about(
            self,
            "About Hylomorph",
            "<b>Hylomorph Studio</b><br>Beyond Geometry<br><br>"
            "Open-source photogrammetry, semantic reconstruction and material "
            "intelligence.",
        )

    def _refresh_all(self) -> None:
        chunk = self.project.active_chunk if self.project else None
        point_cloud = self._point_clouds.get(chunk.id) if chunk else None
        self.workspace_panel.refresh(self.project)
        self.photos_panel.refresh(chunk)
        self.quality_panel.refresh(chunk)
        self.viewport.refresh(chunk, point_cloud)
        self.properties_panel.clear()
