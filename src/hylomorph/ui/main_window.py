"""The main application window: menus, toolbar, docks and viewport."""

from __future__ import annotations

import logging
import math
import re
import subprocess
import sys
import time
from pathlib import Path
from typing import ClassVar
from uuid import uuid4

import numpy as np
from PySide6.QtCore import QProcess, QSettings, QSize, Qt, QThread, QTimer, Signal
from PySide6.QtGui import (
    QAction,
    QActionGroup,
    QDragEnterEvent,
    QDropEvent,
    QImage,
    QKeySequence,
    QPixmap,
)
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QDockWidget,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QGridLayout,
    QHBoxLayout,
    QInputDialog,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMainWindow,
    QMenu,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QSpinBox,
    QTabWidget,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from hylomorph import __version__, ai
from hylomorph.core import batch, flow_report, gcp, georef, photo_sets, provenance
from hylomorph.core import graph as processing_graph
from hylomorph.core.chunk import ORIGINAL_PHOTO_SET, ReconstructionStatus, staged_names
from hylomorph.core.exceptions import ImageImportError, ProjectError
from hylomorph.core.image import AlignmentStatus
from hylomorph.core.project import Project
from hylomorph.engines import estimates
from hylomorph.engines.colmap import mvs, refine, sfm
from hylomorph.engines.colmap.mvs import DenseResult
from hylomorph.engines.colmap.sfm import AlignmentResult, CameraPose, SparsePointCloud
from hylomorph.reconstruction import (
    cleaning,
    enhance,
    export,
    mapping,
    masks,
    materials,
    meshing,
    pbr,
    precision,
    refine_mesh,
    retopology,
    segmentation,
    texturing,
)
from hylomorph.reconstruction.meshing import MeshResult
from hylomorph.resources import sample_photo_paths
from hylomorph.ui import first_run, i18n, lighting, maps, open_project, recent_projects, theme
from hylomorph.ui import markers as markers_ui
from hylomorph.ui.batch_dialog import BatchDialog
from hylomorph.ui.dialogs import (
    DenseCloudDialog,
    PhotoCopiesDialog,
    format_bytes,
    format_duration,
    record_patch_match_timing,
    record_stage_time,
    seconds_per_unit,
    stage_factor,
)
from hylomorph.ui.estimate_ui import LiveEstimate
from hylomorph.ui.file_dialogs import pick_file, pick_folder, pick_photos
from hylomorph.ui.graph_editor import GraphEditor
from hylomorph.ui.icons import icon
from hylomorph.ui.panels.console_panel import ConsolePanel
from hylomorph.ui.panels.materials_panel import MaterialsPanel
from hylomorph.ui.panels.photos_panel import PhotosPanel
from hylomorph.ui.panels.precision_panel import PrecisionPanel
from hylomorph.ui.panels.properties_panel import PropertiesPanel
from hylomorph.ui.panels.quality_panel import QualityPanel
from hylomorph.ui.panels.workspace_panel import WorkspacePanel
from hylomorph.ui.progress import StageProgressDialog
from hylomorph.ui.script_editor import ScriptEditor
from hylomorph.ui.task_manager import (
    ERROR,
    RUNNING,
    SKIPPED,
    STOPPED,
    SUCCESS,
    TaskList,
    TaskManagerPanel,
)
from hylomorph.ui.viewport import UP_AXIS_OPTIONS, Viewport, rotation_for_up_axis
from hylomorph.ui.workers import StageWorker

logger = logging.getLogger(__name__)

def load_plugins() -> list:
    """Custom nodes from the plugins folders, loaded once per process."""
    from hylomorph.core import plugins

    return plugins.load_once()


AUTHOR = "Francisco Javier Luengo Gutiérrez (fraluegut)"
REPOSITORY_URL = "https://github.com/fraluegut/hylomorph"
#: Material Shading shows a material's PBR normal map where its label is
#: at least this confident.
DETAIL_MIN_CONFIDENCE = 0.5


class MainWindow(QMainWindow):
    #: A batch ended: [(chunk name, job kind, status, note)], status done / failed / skipped / cancelled.
    batch_finished = Signal(list)
    #: An Open Project ended (True: opened).
    project_opened = Signal(bool)

    def __init__(self, sample_project: bool = True) -> None:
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
        #: Run once the current stage has fully finished (progress closed).
        self._after_stage = None
        self._stage_step: dict | None = None
        self._replay: dict | None = None
        self._graph_editor: GraphEditor | None = None
        self._orthos_dialog: maps.OrthomosaicsDialog | None = None
        self._flow_export_target: Path | None = None
        self._flow_view: bytes | None = None
        self._step_awaits_commit = False
        #: Batch Process run: steps, position, results (None when idle).
        self._batch: dict | None = None
        self._batch_jobs: list[batch.BatchJob] = []
        self._clean_target: tuple[str, int] | None = None  # (cloud kind, point count)
        #: Detected surfaces: (cloud object they were computed for, result).
        self._segmentation: tuple[object, segmentation.Segmentation] | None = None
        self._segment_target = None
        self._pending_pick: int | None = None
        self._refine_label = ""
        self._last_measurement: float | None = None
        #: The surface picked last (for refining it): (segmentation, label).
        self.picked_surface: tuple[segmentation.Segmentation, int] | None = None
        self._result_cache: dict[tuple, object] = {}  # (kind, path) -> loaded result
        #: Materials of the active chunk, as loaded from its files.
        self._mat_sites: materials.SiteFeatures | None = None
        self._mat_map: materials.MaterialMap | None = None
        #: (PBR folder, normal-map atlas, {material name: (layer, repeats per unit)})
        self._detail: tuple[str | None, np.ndarray | None, dict] = (None, None, {})
        self._mat_paths: tuple[str | None, str | None] = (None, None)
        self._mat_point_site: tuple[int, np.ndarray] | None = None  # (id(cloud), site of each point)
        self._mat_tree = None
        self._mat_stroke = False
        self._mat_target: tuple | None = None
        self._pbr_chunk: str | None = None  # (chunk id, dense path, cloud) of a running detection
        self._refreshing = False

        self.setWindowTitle(f"Hylomorph Studio {__version__} — Beyond Geometry")
        from hylomorph.ui.branding import app_icon

        self.setWindowIcon(app_icon())
        self.resize(1440, 900)
        self.setAcceptDrops(True)

        self.viewport = Viewport()
        self.viewport.files_dropped.connect(self._import_files)
        self.viewport.points_delete_requested.connect(self._delete_points)
        self.viewport.region_changed.connect(self._on_region_changed)
        self.viewport.region_remove_requested.connect(self._remove_region)
        self.viewport.ground_changed.connect(self._on_ground_changed)
        self.viewport.point_picked.connect(self._on_point_picked)
        self.viewport.point_painted.connect(self._on_point_painted)
        self.viewport.paint_finished.connect(self._on_paint_finished)
        self.viewport.measured.connect(self._on_measured)
        self.viewport.model_transform_changed.connect(self._on_model_transform_changed)
        from hylomorph.ui.documents import DocumentTabs

        self.documents = DocumentTabs(self.viewport)
        self.setCentralWidget(self.documents)

        self.workspace_panel = WorkspacePanel()
        self.properties_panel = PropertiesPanel()
        self.photos_panel = PhotosPanel()
        self.quality_panel = QualityPanel()
        self.console_panel = ConsolePanel()
        self.tasks = TaskList(self)
        self._stage_task = None
        self._stage_log: Path | None = None
        self._stage_cancelled = False
        self._stage_error = ""
        self.materials_panel = MaterialsPanel()
        self.precision_panel = PrecisionPanel()
        #: (precision.npz path, map) of the active chunk's dense cloud.
        self._precision: tuple[str, precision.PrecisionMap] | None = None
        self._precision_vertex_cache: tuple | None = None
        #: (key, ZoneMap) of the active chunk's architecture zones.
        self._zones_cache: tuple | None = None
        self._zone_target: float | None = None
        self.console_panel.install_as_root_handler()

        for path, error in load_plugins():
            if error:
                logger.warning("Plugin %s not loaded: %s", path, error)
            else:
                logger.info("Plugin loaded: %s", path.name)
        self._build_docks()
        self._build_actions()
        self._build_menus()
        self._build_toolbar()
        self._wire_selection()

        self.statusBar().showMessage("Ready")
        logger.info("Hylomorph Studio started")

        if sample_project:
            self._new_project_with_sample_data()
        else:
            self._new_project()
        self._update_action_states()
        saved_theme = QSettings("Hylomorph", "Hylomorph Studio").value("view/theme", "Dark")
        if saved_theme != "Dark":
            self._set_theme(str(saved_theme), save=False)

    # -- layout ---------------------------------------------------------

    def _build_docks(self) -> None:
        workspace_dock = QDockWidget("Workspace", self)
        workspace_dock.setWidget(self.workspace_panel)
        self.addDockWidget(Qt.DockWidgetArea.LeftDockWidgetArea, workspace_dock)

        properties_dock = QDockWidget("Properties", self)
        properties_dock.setWidget(self.properties_panel)
        self.addDockWidget(Qt.DockWidgetArea.RightDockWidgetArea, properties_dock)

        materials_dock = QDockWidget("Materials", self)
        materials_dock.setWidget(self.materials_panel)
        self.addDockWidget(Qt.DockWidgetArea.RightDockWidgetArea, materials_dock)
        self.tabifyDockWidget(properties_dock, materials_dock)
        from hylomorph.ui.panels.resources_panel import ResourcesPanel, referenced_paths

        self.resources_panel = ResourcesPanel()
        self.resources_panel.project_source = lambda: (
            self.project.processing_dir if self.project else None,
            [img.path for chunk in self.project.manifest.chunks.values() for img in chunk.images.values()]
            if self.project else [],
            referenced_paths(self.project.manifest) if self.project else [],
        )
        self.resources_panel.memory_source = self._memory_items
        resources_dock = QDockWidget("Resources", self)
        resources_dock.setObjectName("resources_dock")
        resources_dock.setWidget(self.resources_panel)
        self.addDockWidget(Qt.DockWidgetArea.RightDockWidgetArea, resources_dock)
        self.tabifyDockWidget(properties_dock, resources_dock)
        properties_dock.raise_()

        self.bottom_tabs = QTabWidget()
        self.graph_editor = GraphEditor(None, processing_graph.Graph(), self._graph_state, self._run_graph_jobs,
                                        get_log=self._node_log)
        self.graph_editor.changed.connect(self._graph_changed)
        self.graph_editor.show_requested.connect(self._set_display_mode)
        self.graph_editor.display_source = lambda: self.viewport.display_mode
        self.graph_editor.progress_source = self._running_progress
        self._graph_editor = self.graph_editor
        self.task_manager = TaskManagerPanel(self.tasks)
        self.task_manager.stop_requested.connect(self._cancel_stage)
        self.task_manager.task_activated.connect(self._show_task_node)
        self.script_editor = ScriptEditor(self._script_names)
        self.bottom_tabs.addTab(self.photos_panel, "Photos")
        self.bottom_tabs.addTab(self.graph_editor, "Graph Editor")
        self.bottom_tabs.addTab(self.task_manager, "Task Manager")
        self.bottom_tabs.addTab(self.script_editor, "Script Editor")
        self.markers_panel = markers_ui.MarkersPanel()
        self.markers_panel.import_requested.connect(self._import_markers)
        self.markers_panel.add_requested.connect(self._add_marker)
        self.markers_panel.remove_requested.connect(self._remove_markers)
        self.markers_panel.place_requested.connect(self._place_marker)
        self.markers_panel.update_requested.connect(lambda: self._update_gcp(commit=True))
        self.markers_panel.optimize_requested.connect(self._optimize_cameras)
        self.markers_panel.export_requested.connect(self._export_marker_errors)
        self.markers_panel.edited.connect(self._edit_marker)
        self.bottom_tabs.addTab(self.markers_panel, "Control")
        self._gcp_results: dict[str, gcp.MarkerResult] = {}
        self._gcp_cameras_cache: tuple[str, gcp.Cameras] | None = None
        self.bottom_tabs.addTab(self.quality_panel, "Quality")
        self.bottom_tabs.addTab(self.precision_panel, "Precision")
        self.bottom_tabs.addTab(self.console_panel, "Console")
        bottom_dock = QDockWidget("Dock", self)
        bottom_dock.setWidget(self.bottom_tabs)
        self.addDockWidget(Qt.DockWidgetArea.BottomDockWidgetArea, bottom_dock)

        from hylomorph.ui.sections_panel import SectionsPanel

        self.sections_panel = SectionsPanel(self._pick_save_path)
        self.sections_panel.overlay_changed.connect(self._section_overlay)
        self.sections_panel.sections_changed.connect(self._sections_edited)
        self.sections_panel.elements_requested.connect(self._detect_elements)
        sections_dock = QDockWidget("Sections", self)
        sections_dock.setObjectName("sections_dock")
        sections_dock.setWidget(self.sections_panel)
        self.addDockWidget(Qt.DockWidgetArea.RightDockWidgetArea, sections_dock)
        self.tabifyDockWidget(properties_dock, sections_dock)
        properties_dock.raise_()
        sections_dock.hide()
        sections_dock.visibilityChanged.connect(self._sections_visibility)
        self._sections_key = None

        self._docks = {
            "sections": sections_dock,
            "workspace": workspace_dock,
            "properties": properties_dock,
            "bottom": bottom_dock,
            "materials": materials_dock,
            "resources": resources_dock,
        }

    def _wire_selection(self) -> None:
        self.workspace_panel.image_selected.connect(self._show_image_properties)
        self.photos_panel.image_selected.connect(self._show_image_properties)
        self.photos_panel.image_activated.connect(self._show_photo_mask)
        self.photos_panel.selection_changed.connect(self._on_photos_selected)
        self.photos_panel.details_shown.connect(self._fill_photo_stats)
        self.viewport.camera_clicked.connect(self._on_camera_clicked)
        self.workspace_panel.display_mode_requested.connect(self._set_display_mode)
        self.workspace_panel.chunk_activated.connect(self._activate_chunk)
        self.workspace_panel.chunk_add_requested.connect(self._add_chunk)
        self.workspace_panel.chunk_rename_requested.connect(self._rename_chunk)
        self.workspace_panel.chunk_duplicate_requested.connect(self._duplicate_chunk)
        self.workspace_panel.chunk_remove_requested.connect(self._remove_chunk)
        self.workspace_panel.image_activated.connect(self._show_photo_mask)
        self.workspace_panel.document_requested.connect(self._open_document)
        self.workspace_panel.drawing_rename_requested.connect(self._rename_kept_drawing)
        self.workspace_panel.drawing_remove_requested.connect(self._remove_kept_drawing)
        panel = self.materials_panel
        panel.detect_requested.connect(self._detect_materials)
        panel.classify_requested.connect(self._reclassify_materials)
        panel.add_requested.connect(self._add_material)
        panel.remove_requested.connect(self._remove_material)
        panel.renamed.connect(self._rename_material)
        panel.kind_changed.connect(self._set_material_kind)
        panel.paint_toggled.connect(self._on_paint_toggled)
        panel.assign_selection_requested.connect(self._assign_selection_to_material)
        panel.clear_examples_requested.connect(self._clear_material_examples)
        panel.select_requested.connect(self._select_material)
        panel.pbr_requested.connect(self._build_pbr)

    # -- photos <-> cameras, photo stats, theme ---------------------------

    def _colmap_names(self, chunk) -> dict[str, str]:
        """image id -> the name the alignment gave it."""
        return {image_id: name for name, image_id in masks.alignment_names(chunk).items()}

    def _on_photos_selected(self, image_ids: list) -> None:
        chunk = self.project.active_chunk if self.project else None
        if chunk is None:
            return
        names = self._colmap_names(chunk)
        self.viewport.set_selected_cameras(names[i] for i in image_ids if i in names)

    def _on_camera_clicked(self, name: str, add: bool) -> None:
        chunk = self.project.active_chunk if self.project else None
        if chunk is None:
            return
        image_id = masks.alignment_names(chunk).get(name)
        if image_id is None:
            return
        selected = list(self.photos_panel.selected_ids())
        if add:
            selected = [i for i in selected if i != image_id] if image_id in selected else [*selected, image_id]
        else:
            selected = [image_id]
        self.bottom_tabs.setCurrentWidget(self.photos_panel)
        self.photos_panel.select_ids(selected)

    def _fill_photo_stats(self) -> None:
        """Alignment quality per photo for the detail view (computed once
        per alignment, kept next to it as photo_stats.json)."""
        import json
        from dataclasses import asdict

        chunk = self.project.active_chunk if self.project else None
        if chunk is None or self.photos_panel.mode != "details":
            return
        if not chunk.sparse_model_dir or chunk.sparse_cloud_status != ReconstructionStatus.BUILT:
            self.photos_panel.set_stats({}, "")
            return
        units = "m" if chunk.metres_per_unit else "units"
        key = (chunk.sparse_model_dir, chunk.metres_per_unit)
        if getattr(self, "_photo_stats_key", None) == key:
            self.photos_panel.set_stats(self._photo_stats_cache, units)
            return
        from hylomorph.core import photo_stats

        cache = Path(chunk.sparse_model_dir) / "photo_stats.json"
        stats = None
        try:
            data = json.loads(cache.read_text())
            if data.get("metres_per_unit") == chunk.metres_per_unit:
                stats = {k: photo_stats.PhotoStats(**v) for k, v in data["photos"].items()}
        except (OSError, ValueError, KeyError, TypeError):
            stats = None
        if stats is None:
            self.statusBar().showMessage("Computing per-photo alignment quality…")
            QApplication.processEvents()
            names = masks.alignment_names(chunk)
            widths = {}
            for name, image_id in names.items():
                image = chunk.images.get(image_id)
                if image is not None and image.width:
                    widths[name] = image.width
            try:
                stats = photo_stats.photo_stats(chunk.sparse_model_dir, widths, chunk.metres_per_unit)
            except Exception as exc:  # noqa: BLE001 — a broken model must not break the panel
                logger.warning("Photo stats: %s", exc)
                stats = {}
            try:
                cache.write_text(json.dumps({"metres_per_unit": chunk.metres_per_unit,
                                             "photos": {k: asdict(v) for k, v in stats.items()}}))
            except OSError:
                pass
            self.statusBar().clearMessage()
        names = masks.alignment_names(chunk)
        by_id = {names[name]: value for name, value in stats.items() if name in names}
        self._photo_stats_key, self._photo_stats_cache = key, by_id
        self.photos_panel.set_stats(by_id, units)

    def check_for_updates(self, quiet: bool) -> None:
        """Look for a newer version (ui/updates_ui.py); `quiet`: say
        nothing unless there is one."""
        from hylomorph.ui.updates_ui import UpdateChecker

        if getattr(self, "_update_checker", None) is None:
            self._update_checker = UpdateChecker(self)
        self._update_checker.check(quiet)

    def _set_language(self, code: str) -> None:
        """Saved for the next start: the texts are laid over the widgets
        as they are built."""
        if code == i18n.saved_language():
            return
        i18n.save_language(code)
        box = QMessageBox(self)
        box.setWindowTitle(i18n.tr("Language"))
        box.setText(i18n.catalog(code).get("The new language is used from the next start of Hylomorph.",
                                          "The new language is used from the next start of Hylomorph."))
        restart = box.addButton(i18n.tr("Restart Now"), QMessageBox.ButtonRole.AcceptRole)
        box.addButton(i18n.tr("Later"), QMessageBox.ButtonRole.RejectRole)
        box.exec()
        if box.clickedButton() is restart and self.close():
            from hylomorph import updates

            launcher = updates.launcher_path()
            program, args = (str(launcher), []) if launcher else (sys.executable, ["-m", "hylomorph.cli.main"])
            QProcess.startDetached(program, args)
            QApplication.quit()

    def _set_theme(self, name: str, save: bool = True) -> None:
        app = QApplication.instance()
        theme.apply(app, name)
        if save:
            QSettings("Hylomorph", "Hylomorph Studio").setValue("view/theme", name)
        if name in getattr(self, "theme_actions", {}):
            self.theme_actions[name].setChecked(True)
        self.viewport.apply_theme(theme.COLORS["viewport"])
        self.graph_editor.apply_theme()
        self.photos_panel.apply_theme()
        for panel in (self.materials_panel, self.quality_panel, self.precision_panel):
            for label in panel.findChildren(QLabel):
                if "color:" in label.styleSheet() and "padding" in label.styleSheet():
                    label.setStyleSheet(re.sub(r"color: #[0-9A-Fa-f]{6}", f"color: {theme.COLORS['text_secondary']}",
                                               label.styleSheet()))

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
        self.act_extend_alignment = make(
            "Add Photos to Alignment…", self._extend_alignment,
            tip="Align only the photos added since the last alignment, into it: the cameras already aligned "
                "stay where they are, so the region, scale and markers stay valid")
        self.act_enhance = make(
            "Enhance Photos (AI)…", self._enhance_photos,
            tip="A new set of the photos with exposure evened out, noise removed, or (for the texture only) "
                "deblurred and upscaled; checked against the alignment")
        self.act_compare_enhancements = make(
            "Compare Enhancements…", self._compare_enhancements,
            tip="Reconstruct the photos once per enhancement with the same settings and compare cameras aligned, "
                "reprojection error, points and distances to the control or a reference")
        self.act_build_dense = make("Build Dense Cloud…", self._build_dense_cloud, "point_cloud")
        self.act_build_mesh = make("Build Model…", self._build_mesh, "build_model")
        self.act_build_texture = make("Build Texture…", self._build_texture, "build_texture")
        self.act_build_splats = make(
            "Build Gaussian Splats…", self._build_splats,
            tip="3D Gaussian Splatting on the GPU: a photographic view of the scene to look at and fly through "
                "(not a surface: measure on the dense cloud or the model)")
        self.act_export_splats = make("Export Gaussian Splats…", self._export_splats,
                                      tip="The splats as .ply (SuperSplat, Postshot, Blender…) or .splat (web viewers)")
        self.act_clean_model = make("Clean Model…", self._clean_model, "clean_model",
                                    tip="A light model: flat walls, ground and roofs become a few flat "
                                        "triangles with sharp edges; relief keeps its detail")
        self.act_build_dem = make("Build DEM…", self._build_dem, tip="Digital elevation model: the height of "
                                  "ground, roofs and trees on a grid seen from above (GeoTIFF)")
        self.act_build_ortho = make("Build Orthomosaic…", self._build_orthomosaic,
                                    tip="An image of the site from the photos with no perspective, true to "
                                        "scale: from above (a map) or from any side or the current view")
        self.act_floor_plan = make("Sections…", self._show_sections,
                                   tip="Plans and sections: a cutting plane moved through the model, the cut "
                                       "drawn live (walls, doors, windows when recognised); export SVG / DXF")
        self.act_technical_drawing = make(
            "Technical Drawing…", lambda: self._technical_drawing(),
            tip="An elevation drawn as by hand from an orthomosaic seen from a side: outline, steps and creases "
                "of the model, and the shadows of the 45° light that explain its relief")
        self.act_drawing_studio = make(
            "Drawing Studio…", self._drawing_studio,
            tip="The model drawn as an elevation or in perspective: outline, structure, ornament and surface "
                "lines, shadows of a light you move, the parts recognised (columns, mouldings, signs…), each "
                "shown, faded or hidden; PNG, SVG and DXF")
        self.act_orthomosaics = make("Orthomosaics…", self._show_orthomosaics,
                                     tip="The chunk's orthomosaics: open, export, rename, delete")
        self.act_graph = make("Processing Graph…", self._show_graph, shortcut="Ctrl+G",
                              tip="The processing as linked nodes (as in Meshroom): engines and settings per "
                                  "stage, what is done or outdated, compute what is needed")
        self.act_export_flow = make("Export Processing Report…", self._export_flow,
                                    tip="The photos (with fingerprints) and every step with its settings, "
                                        "engine and results: a flow file anyone can replay, and an HTML report")
        self.act_replay_flow = make("Replay Processing Flow…", self._replay_flow,
                                    tip="Run a recorded flow again on the same original photos")
        self.act_compare_flows = make("Compare Flows…", self._compare_flows,
                                      tip="Two flows side by side: settings that differ and results")
        self.act_show_map = make("Show Map…", self._show_map, tip="The orthomosaic and DEM in a 2D map view")
        self.act_export_dem = make("Export DEM…", lambda: self._export_map("dem"),
                                   tip="GeoTIFF with world file (.tfw) and projection (.prj)")
        self.act_export_ortho = make("Export Orthomosaic…", lambda: self._export_map("ortho"),
                                     tip="GeoTIFF with world file (.tfw) and projection (.prj)")
        self.act_report = make("Accuracy Report…", self._export_report,
                               tip="PDF as Metashape's processing report: survey data, image overlap, camera "
                                   "calibration, camera and ground control errors, products, processing steps")
        self.act_export_points = make("Export Points…", self._export_points,
                                      tip="The dense cloud or tie points in map coordinates: LAS / LAZ (with the "
                                          "coordinate system), PLY, XYZ")
        self.act_export_tiles = make("Export Tiled Model…", self._export_tiles,
                                     tip="The textured model as Cesium 3D Tiles (levels of detail, georeferenced): "
                                         "for CesiumJS, Cesium ion, QGIS, Unreal / Unity")
        self.act_build_panorama = make(
            "Build Panorama…", self._build_panorama,
            tip="Stitch photos taken turning on the spot into one image (spherical, cylindrical or flat); "
                "needs no alignment")
        self.act_photometric = make(
            "Photometric Stereo…", self._photometric_stereo,
            tip="Normal map, albedo and height map from photos taken from one spot under lights from known "
                "directions (a light file, or a chrome sphere in the photos)")
        self.unimplemented_workflow = [self.act_export_tiles, self.act_build_panorama]
        self.act_calibrate_lens = make(
            "Calibrate Lens (Chessboard)…", self._calibrate_lens,
            tip="Focal length and distortion from photos of a printed chessboard; used when aligning photos "
                "from the same camera (held fixed, or as a start)")
        self.act_detect_targets = make(
            "Detect Coded Targets…", self._detect_targets,
            tip="Find printed AprilTag / ArUco targets in the photos: markers placed automatically; with their "
                "printed size, the model's real size")
        self.act_print_targets = make("Save Printable Targets…", self._print_targets,
                                      tip="PNG targets to print (AprilTag 36h11 by default)")
        self.act_farm = make("Submit Batch to Render Farm…", self._submit_to_farm,
                             tip="Run the batch on a render farm (Deadline, SLURM) or another machine: the "
                                 "command line with the saved project and batch")
        self.act_import_video = make(
            "Import Video…", self._import_video,
            tip="Photos from a video: the sharpest frame of each stretch, skipping where the camera stands still "
                "(as Meshroom's keyframe selection)")
        self.act_export_cameras = make(
            "Export Cameras…", self._export_cameras,
            tip="The aligned cameras for 3D and compositing programs (matchmoving): USD, a Blender script, a "
                "Nuke .chan; optionally the photos undistorted")
        self.act_merge_brackets = make(
            "Merge Exposure Brackets…", self._merge_brackets,
            tip="Fuse each bracket of exposures (found from the EXIF) into one photo with detail in shadows "
                "and highlights: a new chunk with the fused photos")
        self.act_add_chunk = make("Add Chunk", self._add_chunk, tip="A new, empty chunk (made active)")
        self.act_align_chunks = make("Align Chunks…", self._align_chunks,
                                     tip="Put chunks in one frame: by shared photos, markers or georeference")
        self.act_merge_chunks = make("Merge Chunks…", self._merge_chunks,
                                     tip="A new chunk from aligned chunks: photos, one alignment, dense clouds, "
                                         "markers")
        self.unimplemented_chunks = [self.act_add_chunk, self.act_align_chunks, self.act_merge_chunks]
        self.act_batch = make("Batch Process…", self._batch_process, icon_name="batch",
                              tip="Run a list of jobs (align, dense cloud, model, texture, DEM, "
                                  "orthomosaic, export…) unattended")
        self.act_optimize = make("Optimize Cameras…", lambda: self._optimize_cameras(),
                                 tip="Adjust cameras and calibration with the control markers (Control tab)")
        self.act_refine = make("Refine Mesh…", self._refine_mesh,
                               tip="Move the model's surface to where the photos agree best (photo-consistency): "
                                   "sharper edges and detail; the model is subdivided where it is coarse")

        # Edit
        self.act_undo = make("Undo", self._undo, shortcut=QKeySequence.StandardKey.Undo, enabled=False)
        self.act_redo = make("Redo", self._redo, shortcut="Ctrl+Y", enabled=False)
        self.act_redo.setShortcuts([QKeySequence("Ctrl+Y"), QKeySequence("Ctrl+Shift+Z")])
        self.act_history = make("History…", self._show_history, tip="Every step, to go back or forward")
        self.act_photo_copies = make("Photo Copies (lighter files)…", self._photo_copies,
                                     tip="Reduced copies of the photos; the originals are never changed")
        self.act_free_space = make("Free Disk Space…", self._free_disk_space,
                                   tip="Delete results no history step uses")
        self.act_clean = make("Clean Floating Points…", self._clean_floating_points,
                              tip="Find noise and small blobs floating in the air, show them in red, "
                                  "and delete them (undoable)")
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
        self.act_pick_surface = make("Pick Surface", self._activate_pick_surface, "pick_surface", "S",
                                     "Pick Surface — click a wall, the ground or a tree to highlight it "
                                     "(detects surfaces the first time)", checkable=True)
        self.act_measure = make("Measure Distance", self._activate_measure, "measure", "D",
                                "Measure Distance — click two points", checkable=True)
        self.act_paint_material = make("Paint Material", self._activate_paint_material, "paint", "P",
                                       "Paint Material — drag on the cloud to mark examples of the material "
                                       "selected in the Materials panel", checkable=True)
        self.act_scale_gps = make("Scale && Orient from GPS…", self._scale_from_gps,
                                  tip="Real size (metres) and up/north from the photos' GPS positions")
        self.act_scale_measure = make("Set Scale from Measurement…", self._scale_from_measurement,
                                      tip="Give the real length of the last measured distance", enabled=False)
        self.act_navigate.setChecked(True)
        tool_group = QActionGroup(self)
        tool_group.setExclusive(True)
        tool_group.addAction(self.act_navigate)
        tool_group.addAction(self.act_select_rect)
        tool_group.addAction(self.act_move_region)
        tool_group.addAction(self.act_pick_surface)
        tool_group.addAction(self.act_measure)
        tool_group.addAction(self.act_paint_material)
        self.act_detect_surfaces = make("Detect Surfaces && Vegetation", self._detect_surfaces, "surfaces",
                                        tip="Find walls, ground, roofs and trees in the point cloud "
                                            "and colour the cloud by them")
        self.act_show_surfaces = make("Colour by Surface", self._toggle_surface_colours, checkable=True,
                                      tip="Show the detected surfaces instead of the photo colours")
        self.act_refine_surface = make("Refine Picked Surface…", self._refine_surface, "refine_surface",
                                       tip="Rebuild the dense cloud of the picked wall/roof at full detail, "
                                           "from the photos that see it best")
        self.act_select_vegetation = make("Select Vegetation", self._select_vegetation,
                                          tip="Highlight the points detected as trees and bushes "
                                              "(Delete removes them)")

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
        self.act_show_colors = make("Colour", icon_name="colors", shortcut="K", checkable=True,
                                    tip="Colour (K) — off shows points, model and texture in grey, "
                                        "to judge the shape alone")
        self.act_show_colors.setChecked(True)
        self.act_show_colors.toggled.connect(self.viewport.set_show_colors)
        self.act_material_shading = make(
            "Material Shading", checkable=True,
            tip="Light the textured model as materials, like Blender's Eevee: gloss and metal respond to "
                "the angle of view under a sky and a sun. Off: the photos' own lighting, unlit")
        self.act_material_shading.toggled.connect(self.viewport.set_material_shading)
        self._update_material_source()
        self.act_adaptive_points = make(
            "Adaptive Point Size", checkable=True,
            tip="Points as wide as the gaps between them, so thin parts of a cloud read as surface at any "
                "zoom; off: a fixed size on screen")
        adaptive = QSettings("Hylomorph", "Hylomorph Studio").value("view/adaptive_point_size", True, type=bool)
        self.act_adaptive_points.setChecked(adaptive)
        self.viewport.set_adaptive_point_size(adaptive)
        self.act_adaptive_points.toggled.connect(self.viewport.set_adaptive_point_size)
        self.act_adaptive_points.toggled.connect(lambda on: QSettings("Hylomorph", "Hylomorph Studio").setValue(
            "view/adaptive_point_size", bool(on)))
        self.act_fly = make("Fly Mode", shortcut="F", checkable=True,
                            tip="Fly through the scene: W/S forward and back, A/D sideways, Q/E down and up, "
                                "Shift faster, wheel sets the speed, left-drag looks around; Esc leaves")
        self.act_fly.toggled.connect(self.viewport.set_fly_mode)
        self.viewport.fly_mode_changed.connect(self.act_fly.setChecked)
        self.act_wireframe = make("Wireframe", shortcut="W", checkable=True,
                                  tip="Wireframe (W) — draw the model's triangles")
        self.act_wireframe.toggled.connect(self.viewport.set_wireframe)
        self.act_show_detail = make("Colour by Detail", checkable=True, enabled=False,
                                    tip="Show what Clean Model kept: flat (blue), edges (yellow), corners "
                                        "(orange), relief (red), free shapes (grey), vegetation (green)")
        self.act_show_detail.toggled.connect(self._toggle_detail_colours)
        self.act_import_masks = make("Import Masks…", self._import_masks,
                                     tip="Mask parts of the photos (background, sky, people): from the model, "
                                         "the region, mask files or the photos' alpha")
        self.act_show_masks = make("Show Masks…", self._show_masks, tip="The photos with their masked parts shaded")
        self.act_use_masks = make("Apply Masks in Processing", checkable=True,
                                  tip="Masked areas give no tie points (Align), no dense points and no texture")
        self.act_use_masks.setChecked(True)
        self.act_use_masks.toggled.connect(self._set_masks_enabled)
        self.act_clear_masks = make("Clear Masks", self._clear_masks, tip="Remove all masks (Undo brings them back)")
        self.act_analyse_precision = make("Analyse Precision", self._analyse_precision,
                                          tip="Which zones are measured well and which poorly: photos per point, "
                                              "pixel size, view angles, noise and estimated precision")
        self.precision_panel.analyse_requested.connect(self._analyse_precision)
        self.precision_panel.measure_changed.connect(lambda _m: self._update_precision_view())
        self.precision_panel.colour_toggled.connect(self._toggle_precision_colours)
        self.precision_panel.select_requested.connect(self._select_imprecise)
        self.precision_panel.threshold.editingFinished.connect(
            lambda: self._zone_target_changed(self.precision_panel.threshold.value()))
        # What the viewport shows (Metashape's view buttons); exclusive.
        self.display_actions = {
            mode: make(label, lambda checked=False, m=mode: self._set_display_mode(m), icon_name,
                       shortcut, tip, checkable=True)
            for mode, label, icon_name, shortcut, tip in (
                ("tie_points", "Tie Points", "view_tie_points", None, "Show tie points (sparse cloud)"),
                ("dense_cloud", "Dense Cloud", "view_dense_cloud", None, "Show the dense point cloud"),
                ("solid", "Model Solid", "view_solid", None, "Show the 3D model, shaded"),
                ("textured", "Model Textured", "textured", "X", "Show the 3D model with its texture"),
                ("splats", "Gaussian Splats", None, None, "Show the Gaussian splats (fly through with F)"),
            )
        }
        display_group = QActionGroup(self)
        display_group.setExclusive(True)
        for action in self.display_actions.values():
            display_group.addAction(action)
        self.display_actions["tie_points"].setChecked(True)
        self.act_reset_region = make("Fit Region to Main Body", self.viewport.reset_region,
                                     tip="Fit the region to the bulk of the reconstruction, "
                                         "leaving far-off stray points out")
        self.act_fit_region_all = make("Fit Region to Everything", lambda: self.viewport.reset_region(everything=True),
                                       tip="Fit the region around every point and the model: nothing left out")
        self.act_remove_region = make("Remove Region", self._remove_region,
                                      tip="No region: everything is shown and nothing is clipped "
                                          "(Resize Region or a Fit brings one back)")

        self.act_zoom_in = make("Zoom In", lambda: self.viewport.zoom(0.8), "zoom_in", "+")
        self.act_zoom_out = make("Zoom Out", lambda: self.viewport.zoom(1.25), "zoom_out", "-")
        self.act_reset_view = make("Reset View", self.viewport.reset_view, "reset_view", "0")
        self.act_center_view = make("Center View", lambda: self.viewport.center_view(None),
                                    tip="Orbit around the middle of the region (right-click a point: around it)")
        self.act_orthographic = make("Orthographic", lambda: self.viewport.set_orthographic(
            not self.viewport.orthographic), shortcut="5",
            tip="Perspective / orthographic projection (no perspective: parallel lines stay parallel)")
        self.act_orthographic.setCheckable(True)
        self.viewport.projection_changed.connect(self.act_orthographic.setChecked)
        self.view_actions = {
            name: make(i18n.tr(label, "view"), lambda checked=False, n=name: self.viewport.set_view(n), icon_name,
                       tip=i18n.tr(label, "view"))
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

        self.act_detect_materials = make("Detect Materials", self._detect_materials, "materials",
                                         tip="Recognise metal, wood, sand, plaster, tiles… on the dense cloud "
                                             "from the photos (DINOv2 + SigLIP, on the GPU)")
        self.act_show_materials = make("Colour by Material", self._toggle_material_colours, checkable=True,
                                       tip="Show the materials instead of the photo colours "
                                           "(darker = less sure)")
        self.act_reclassify_materials = make("Reclassify Materials", self._reclassify_materials,
                                             tip="Learn from the painted examples and label the model again")
        self.act_build_pbr = make("Build PBR Textures…", self._build_pbr,
                                  tip="A tileable texture set per material (colour, normal, roughness, height) "
                                      "at real scale, from the photos — for Blender")
        self.act_show_pbr = make("Show PBR Textures", self._show_pbr_results,
                                 tip="Preview the last PBR texture sets")
        self.act_export_blender = make("Export Model for Blender…", self._export_for_blender,
                                       tip="glTF model in metres with one PBR material per material found, "
                                           "plus a Blender script that sets the materials up")
        self.experimental_menus = [
            make(label, tip="Experimental — not implemented yet", enabled=False)
            for label in ("Image Segmentation", "Semantic Segmentation", "Depth Estimation")
        ]

    def _build_menus(self) -> None:
        menubar = self.menuBar()

        file_menu = menubar.addMenu("&File")
        file_menu.addActions([self.act_new, self.act_open, self.act_save, self.act_save_as])
        file_menu.addSeparator()
        file_menu.addActions([self.act_import_photos, self.act_add_folder, self.act_import_video])
        file_menu.addSeparator()
        file_menu.addActions([self.act_export_blender, self.act_export_cameras, self.act_export_splats])
        file_menu.addActions([self.act_export_points, self.act_export_tiles, self.act_export_dem,
                              self.act_export_ortho, self.act_report])
        file_menu.addSeparator()
        file_menu.addActions([self.act_export_flow, self.act_replay_flow])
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
        view_menu.addActions([self.act_zoom_in, self.act_zoom_out, self.act_reset_view, self.act_center_view,
                              self.act_orthographic, self.act_fly])
        predefined = view_menu.addMenu("Predefined Views")
        predefined.addActions(list(self.view_actions.values()))
        view_menu.addSeparator()
        view_menu.addActions(list(self.display_actions.values()))
        view_menu.addActions([self.act_show_colors, self.act_adaptive_points, self.act_material_shading,
                              self.act_wireframe, self.act_show_detail])
        view_menu.addSeparator()
        view_menu.addActions([self.act_show_cameras, self.act_show_gimbal, self.act_show_region])
        view_menu.addAction(self.act_show_map)
        theme_menu = view_menu.addMenu("Theme")
        theme_group = QActionGroup(self)
        saved_theme = QSettings("Hylomorph", "Hylomorph Studio").value("view/theme", "Dark")
        self.theme_actions = {}
        for name in theme.THEMES:
            action = theme_menu.addAction(i18n.tr(name, "theme"))
            action.setCheckable(True)
            action.setChecked(name == saved_theme)
            action.triggered.connect(lambda _c=False, n=name: self._set_theme(n))
            theme_group.addAction(action)
            self.theme_actions[name] = action
        language_menu = view_menu.addMenu("Language")
        language_group = QActionGroup(self)
        for code, name in i18n.LANGUAGES.items():
            action = language_menu.addAction(name)
            action.setCheckable(True)
            action.setChecked(code == i18n.current)
            action.triggered.connect(lambda _c=False, c=code: self._set_language(c))
            language_group.addAction(action)
        light_menu = view_menu.addMenu("Lighting")
        light_group = QActionGroup(self)
        saved = QSettings("Hylomorph", "Hylomorph Studio").value("view/lighting", lighting.DEFAULT_LEVEL)
        if saved not in lighting.LEVELS:
            saved = lighting.DEFAULT_LEVEL
        for name, value in lighting.LEVELS.items():
            action = QAction(name, self, checkable=True)
            action.setChecked(name == saved)
            action.triggered.connect(lambda _checked=False, n=name, v=value: self._set_lighting(n, v))
            light_group.addAction(action)
            light_menu.addAction(action)
        self.viewport.set_light_strength(lighting.LEVELS[saved])
        view_menu.addSeparator()
        panes = view_menu.addMenu("Panes")
        for dock in self._docks.values():
            panes.addAction(dock.toggleViewAction())

        workflow_menu = menubar.addMenu("&Workflow")
        workflow_menu.addActions([self.act_import_photos, self.act_add_folder, self.act_import_video])
        workflow_menu.addSeparator()
        workflow_menu.addAction(self.act_enhance)
        # Processing order: tie points -> dense cloud -> model -> texture.
        workflow_menu.addActions([self.act_align, self.act_extend_alignment, self.act_build_dense,
                                  self.act_build_mesh, self.act_clean_model, self.act_build_texture,
                                  self.act_build_splats])
        workflow_menu.addAction(self.unimplemented_workflow[0])  # Tiled Model
        workflow_menu.addActions([self.act_build_dem, self.act_build_ortho, self.act_orthomosaics])
        workflow_menu.addAction(self.unimplemented_workflow[1])  # Panorama
        workflow_menu.addAction(self.act_photometric)
        workflow_menu.addSeparator()
        workflow_menu.addActions(self.unimplemented_chunks)
        workflow_menu.addSeparator()
        workflow_menu.addActions([self.act_batch, self.act_graph, self.act_farm])
        self.plugins_menu = workflow_menu.addMenu("Custom Nodes")
        self._rebuild_plugins_menu()

        model_menu = menubar.addMenu("&Model")
        model_menu.addActions(
            [self.act_navigate, self.act_select_rect, self.act_move_region, self.act_pick_surface, self.act_measure]
        )
        model_menu.addSeparator()
        model_menu.addActions([self.act_show_gimbal, self.act_show_region])
        region_menu = model_menu.addMenu("Region")
        region_menu.addActions([self.act_reset_region, self.act_fit_region_all, self.act_remove_region])
        model_menu.addSeparator()
        model_menu.addActions([self.act_clean, self.act_delete])
        model_menu.addSeparator()
        model_menu.addActions(
            [self.act_detect_surfaces, self.act_show_surfaces, self.act_select_vegetation, self.act_refine_surface]
        )
        model_menu.addSeparator()
        model_menu.addActions([self.act_clean_model, self.act_show_detail, self.act_wireframe])
        model_menu.addSeparator()
        model_menu.addAction(self.act_analyse_precision)

        tools_menu = menubar.addMenu("&Tools")
        tools_menu.addActions([self.act_ground_plane, self.act_ground_lowest, self.act_ground_reset, self.act_roi])
        tools_menu.addSeparator()
        tools_menu.addActions([self.act_measure, self.act_scale_gps, self.act_scale_measure])
        tools_menu.addSeparator()
        tools_menu.addActions([self.act_clean, self.act_detect_surfaces, self.act_analyse_precision,
                               self.act_floor_plan, self.act_technical_drawing, self.act_drawing_studio])
        tools_menu.addSeparator()
        masks_menu = tools_menu.addMenu("Masks")
        masks_menu.addActions([self.act_import_masks, self.act_show_masks, self.act_use_masks, self.act_clear_masks])
        tools_menu.addSeparator()
        tools_menu.addActions([self.act_photo_copies, self.act_enhance, self.act_compare_enhancements, self.act_merge_brackets, self.act_free_space])
        tools_menu.addSeparator()
        tools_menu.addActions([self.act_calibrate_lens, self.act_detect_targets, self.act_print_targets])
        tools_menu.addSeparator()
        tools_menu.addAction(self.act_compare_flows)
        tools_menu.addSeparator()
        tools_menu.addActions([self.act_optimize, self.act_refine])

        ai_menu = menubar.addMenu("&AI")
        ai_menu.addActions([self.act_detect_materials, self.act_show_materials, self.act_paint_material,
                            self.act_reclassify_materials, self.act_build_pbr, self.act_show_pbr])
        ai_menu.addSeparator()
        ai_menu.addActions(self.experimental_menus)

        help_menu = menubar.addMenu("&Help")
        self.act_check_updates = QAction("Check for Updates…", self)
        self.act_check_updates.triggered.connect(lambda: self.check_for_updates(quiet=False))
        help_menu.addAction(self.act_check_updates)
        self.act_updates_at_start = QAction("Check for Updates at Start", self, checkable=True)
        self.act_updates_at_start.setToolTip(
            "Look for a newer version each time Hylomorph opens (a small request to GitHub)")
        self.act_updates_at_start.setChecked(first_run.check_at_start())
        self.act_updates_at_start.toggled.connect(first_run.set_check_at_start)
        help_menu.addAction(self.act_updates_at_start)
        help_menu.addSeparator()
        self.act_github = QAction("Hylomorph on GitHub", self)
        self.act_github.setToolTip(REPOSITORY_URL)
        self.act_github.triggered.connect(self._open_repository)
        help_menu.addAction(self.act_github)
        help_menu.addSeparator()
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
            [
                self.act_navigate,
                self.act_select_rect,
                self.act_move_region,
                self.act_pick_surface,
                self.act_measure,
                self.act_show_gimbal,
                self.act_show_region,
            ],
            [self.act_detect_surfaces, self.act_refine_surface],
            [self.act_delete],
            [self.act_zoom_in, self.act_zoom_out, self.act_reset_view],
            [self.view_actions["top"], self.view_actions["front"]],
            [*self.display_actions.values(), self.act_show_colors],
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
            self._record_commit(label)
            self.project.commit(label)
            self._update_history_actions()

    def _record_commit(self, label: str) -> None:
        """Add the edit behind a commit to the chunk's processing record,
        unless a recorded stage just did (its step is already there)."""
        if self._step_awaits_commit:
            self._step_awaits_commit = False
            return
        chunk = self.project.active_chunk
        if chunk is None:
            return
        if label in ("Set Scale", "Scale from GPS") and chunk.metres_per_unit:
            step = provenance.make_step("Set Scale", {"metres_per_unit": chunk.metres_per_unit}, None, time.time(),
                                        0.0, None, {"from": label})
        elif label == "Choose photos for alignment":
            photo_set = chunk.photo_sets.get(chunk.active_photo_set)
            step = provenance.make_step("Photo Copy", {"max_size": photo_set.max_size if photo_set else -1}, None,
                                        time.time(), 0.0, None, {"photos": photo_set.label if photo_set else "originals"})
        elif label.startswith("Add ") and label.endswith("photo(s)"):
            step = provenance.manual_step(label)
            step["input"] = True
        else:
            step = provenance.manual_step(label)
        chunk.processing_steps.append(step)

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
        if (chunk.splats_status == ReconstructionStatus.BUILT and chunk.splats_path
                and Path(chunk.splats_path).exists() and modes & {"tie_points", "dense_cloud"}):
            modes.add("splats")
        return modes

    def _set_lighting(self, name: str, value: float) -> None:
        """Brightness of the solid model's lights (View > Lighting), remembered."""
        self.viewport.set_light_strength(value)
        QSettings("Hylomorph", "Hylomorph Studio").setValue("view/lighting", name)

    def _set_display_mode(self, mode: str) -> None:
        if mode not in self._available_display_modes():
            # Keep the button state honest: re-check the view actually shown.
            self.display_actions[self.viewport.display_mode].setChecked(True)
            return
        self.display_actions[mode].setChecked(True)
        self.viewport.set_display_mode(mode)
        self.graph_editor.scene.update()

    def _show_best_view(self) -> None:
        """Switch to the most processed result (after opening a project)."""
        available = self._available_display_modes()
        for mode in ("textured", "solid", "dense_cloud", "tie_points"):
            if mode in available:
                self._set_display_mode(mode)
                return

    def _new_project(self) -> None:
        self.documents.close_all()
        self.project = Project.new()
        self._refresh_all()
        self._update_history_actions()
        self.statusBar().showMessage(f"New project: {self.project.name}")

    def _new_project_with_sample_data(self) -> None:
        """Startup default: a fresh project preloaded with the bundled demo
        photo set, so the app shows real, working import/EXIF/viewport
        behaviour immediately instead of an empty shell."""
        self.documents.close_all()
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

    #: Run without anyone at the screen (the command line): no dialogs are waited on.
    headless = False

    def _open_project_path(self, path: Path) -> None:
        """Open in the background (loading clouds and photo previews can
        take a while) behind the progress dialog; the window stays live."""
        if self._stage_thread is not None:
            QMessageBox.information(self, "Open Project", "Wait for the running stage to finish.")
            return
        if not path.is_file():
            if not self.headless:
                QMessageBox.critical(self, "Could not open project", f"{path} does not exist.")
            recent_projects.forget(path)
            self._rebuild_recent_menu()
            self.project_opened.emit(False)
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
        self.documents.close_all()  # a studio saves itself as it closes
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
        self.project_opened.emit(True)
        self.resources_panel.project_changed()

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
            self._import_files(paths)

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
        dropped = [Path(url.toLocalFile()) for url in event.mimeData().urls() if url.isLocalFile()]
        self._import_files(dropped)
        if dropped:
            event.acceptProposedAction()

    def _import_files(self, files: list[Path]) -> None:
        """Files picked in Add Photos or dropped on the window: photos are
        added, a video goes to Import Video (its keyframes; one video at a
        time), anything else is named and left out."""
        from hylomorph.reconstruction.video import VIDEO_SUFFIXES

        photos = [p for p in files if p.suffix.lower() in self.IMAGE_SUFFIXES]
        videos = [p for p in files if p.suffix.lower() in VIDEO_SUFFIXES]
        other = [p for p in files if p not in photos and p not in videos]
        if other:
            self.statusBar().showMessage(
                f"Not a photo or video, left out: {', '.join(p.name for p in other[:3])}"
                + (f" and {len(other) - 3} more" if len(other) > 3 else ""), 8000)
        if photos:
            self._import_photo_paths(photos)
        if videos:
            if len(videos) > 1:
                QMessageBox.information(self, "Import Video", f"One video at a time: importing {videos[0].name}; "
                                        "add the others afterwards.")
            self._import_video(videos[0])

    def _run_stage(
        self,
        label: str,
        fn,
        args: tuple,
        on_succeeded,
        kwargs: dict | None = None,
        estimate: tuple[str, float] | None = None,
        log_dir: Path | None = None,
        step: tuple[str, object, dict | None] | None = None,
        live=None,
    ) -> None:
        """Run an engine stage off the GUI thread, with a progress dialog
        (overall bar from the time estimate, step bar from real counts),
        live Console output, a log file and a Cancel button.

        `estimate` is (calibration key, model seconds): the dialog shows the
        model times this PC's learned factor, and a successful run updates
        that factor. `live`: a GUI-side handler for what the stage sends
        to its `preview` callback (the model as it forms); the viewport's
        live picture is let go when the stage ends.
        """
        if self._stage_thread is not None:
            QMessageBox.information(self, label, "Another stage is already running.")
            return

        self.bottom_tabs.setCurrentWidget(self.console_panel)
        stamp = time.strftime("%Y%m%d_%H%M%S")
        slug = re.sub(r"[^A-Za-z0-9]+", "_", label).strip("_").lower()[:48]
        logs = log_dir or (self.project.processing_dir / "logs" if self.project else None)
        self._stage_log = logs / f"{stamp}_{slug}.log" if logs is not None else None
        if self._stage_log is not None:
            self.console_panel.start_file(self._stage_log)
        self.console_panel.append_stage(f"— {label} —")
        self.statusBar().showMessage(f"Processing: {label} — see Console for progress…")
        self._set_workflow_actions_enabled(False)

        self._stage_estimate = estimate
        # Processing record: (stage, settings, context) of a main stage, so a
        # success adds a step to the chunk's flow (core.provenance).
        self._stage_step = None
        if step is not None and self.project is not None and self.project.active_chunk is not None:
            self._stage_step = {"stage": step[0], "settings": step[1], "context": step[2],
                                "chunk": self.project.active_chunk.id, "started": time.time()}
            if sfm.is_available():
                import pycolmap

                pycolmap.set_random_seed(provenance.SEED)
        shown = estimate[1] * stage_factor(estimate[0]) if estimate else None
        if shown:
            self.console_panel.append_stage(f"Estimated time: {format_duration(shown)}")
        self._stage_cancelled, self._stage_error = False, ""
        chunk_name = self.project.active_chunk.name if self.project and self.project.active_chunk else ""
        running = self.tasks.running() if self._batch is not None else None
        if running is not None:
            self._stage_task = None  # the batch's task: the batch closes it
            self.tasks.update(running, log=self._stage_log, estimate=shown, fraction=None)
        else:
            self._stage_task = self.tasks.add(step[0] if step else label, chunk_name, state=RUNNING)
            self.tasks.update(self._stage_task, log=self._stage_log, estimate=shown)

        self._stage_started = time.monotonic()
        self._stage_ok = False
        self._stage_thread = QThread(self)
        self._stage_worker = StageWorker(fn, *args, **(kwargs or {}))
        self._stage_worker.moveToThread(self._stage_thread)
        self._stage_label = label
        if live is not None:
            self._stage_worker.show_live(live)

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

    def _mark_stage_ok(self, result) -> None:
        self._stage_ok = True
        record, self._stage_step = self._stage_step, None
        chunk = self.project.manifest.chunks.get(record["chunk"]) if record and self.project else None
        if chunk is not None:
            chunk.processing_steps.append(provenance.make_step(
                record["stage"], record["settings"], result, record["started"],
                time.time() - record["started"], provenance.SEED, record["context"]))
            if self._stage_log is not None:
                chunk.processing_steps[-1]["log"] = str(self._stage_log)
            self._step_awaits_commit = True

    _PROGRESS_RE = re.compile(r"(\d+)/(\d+) (?:photos|blocks|iterations)")

    def _update_progress_dialog(self, message: str) -> None:
        """Step bar: a real fraction when the message carries counts
        ("12/148 photos"), the sliding-bricks animation otherwise."""
        if self._progress is None:
            return
        match = self._PROGRESS_RE.search(message)
        task = self.tasks.running()
        if task is not None and match and int(match.group(2)):
            task.fraction = min(1.0, int(match.group(1)) / int(match.group(2)))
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
        self._stage_cancelled = True
        if self._batch is not None:
            self._batch["cancelled"] = True

    def _on_stage_failed(self, message: str) -> None:
        label = self._stage_label
        self._stage_error = message
        logger.error("%s failed: %s", label, message)
        chunk = self.project.active_chunk if self.project else None
        if chunk is not None:
            for field in ("sparse_cloud_status", "dense_cloud_status", "mesh_status", "texture_status"):
                if getattr(chunk, field) == ReconstructionStatus.BUILDING:
                    setattr(chunk, field, ReconstructionStatus.FAILED)
            self._refresh_all()
        if label.startswith("Open Project"):
            self.project_opened.emit(False)
        if self._batch is not None:
            self._batch["error"] = message
            self.console_panel.append_stage(f"Batch: {label} failed: {message}")
        elif not self.headless:
            QMessageBox.critical(self, f"{label} failed", message)

    def _memory_items(self) -> list[tuple[str, int]]:
        """What this session holds in memory: loaded clouds and results."""
        def size(value, depth: int = 0) -> int:
            if isinstance(value, np.ndarray):
                return int(value.nbytes)
            if depth > 2:
                return 0
            if isinstance(value, (tuple, list)):
                return sum(size(v, depth + 1) for v in value)
            if isinstance(value, dict):
                return sum(size(v, depth + 1) for v in value.values())
            if hasattr(value, "__dict__"):
                return sum(size(v, depth + 1) for v in vars(value).values())
            return 0

        names = {"dense": "Dense clouds", "sparse": "Tie points and cameras", "mesh": "Models"}
        out: dict[str, int] = {}
        for key, value in self._result_cache.items():
            kind = names.get(key[0], "Other results") if isinstance(key, tuple) and key else "Other results"
            out[kind] = out.get(kind, 0) + size(value)
        if self._precision is not None:
            out["Precision map"] = size(self._precision[1])
        return sorted(out.items(), key=lambda kv: -kv[1])

    def _on_stage_finished(self) -> None:
        elapsed = time.monotonic() - self._stage_started
        self.console_panel.append_stage(f"— finished in {elapsed // 60:.0f} min {elapsed % 60:.0f} s —")
        self.console_panel.stop_file()
        if self._stage_ok and self._stage_estimate is not None:
            record_stage_time(self._stage_estimate[0], elapsed, self._stage_estimate[1])
        self.resources_panel.project_changed()
        if self._progress is not None:
            self._progress.finish()
            self._progress.close()
            self._progress.deleteLater()
            self._progress = None
        self.statusBar().showMessage("Ready")
        task, self._stage_task = self._stage_task, None
        if task is not None:
            state = SUCCESS if self._stage_ok else STOPPED if self._stage_cancelled else ERROR
            self.tasks.finish(task, state, self._stage_error)

        if self._stage_thread is not None:
            self._stage_thread.quit()
            self._stage_thread.wait()
            self._stage_thread.deleteLater()
        self._stage_thread = None
        self._stage_worker = None
        self.viewport.end_live()
        self._update_action_states()
        self._update_history_actions()
        after, self._after_stage = self._after_stage, None
        if after is not None:
            after()
        if self._batch is not None and self._batch.get("running"):
            self._batch_step_done(self._stage_ok)

    @staticmethod
    def _version_name(prefix: str) -> str:
        return f"{prefix}_{time.strftime('%Y%m%d_%H%M%S')}"

    def _align_photos(self) -> None:
        if self.project is None or self.project.active_chunk is None:
            return
        chunk = self.project.active_chunk
        if chunk.photo_count == 0:
            self._notice("Align Photos", "Import photos before aligning.")
            return
        settings = self._preset("Align Photos") or self._ask_alignment_settings(chunk)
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
            step=("Align Photos", settings, {"photos": photo_set.label if photo_set is not None else "originals"}),
            kwargs={"settings": settings, "photo_set": photo_set},
            estimate=("align", sum(self._align_estimate_parts(chunk, settings, chunk.active_photo_set).values())),
            live=self.viewport.show_live_alignment if self._show_while_building() else None,
        )

    def _extend_alignment(self) -> None:
        """Add the photos imported since the last alignment to it."""
        if self.project is None or self.project.active_chunk is None:
            return
        chunk = self.project.active_chunk
        new = [img for img in chunk.images.values() if img.alignment_status == AlignmentStatus.PENDING]
        if not chunk.alignment_dir or not new:
            self._notice("Add Photos to Alignment", "Align photos first, then add photos to the chunk.")
            return
        if chunk.active_photo_set != chunk.alignment_photo_set:
            chunk.active_photo_set = chunk.alignment_photo_set or ORIGINAL_PHOTO_SET
        settings = self._preset("Align Photos") or self._ask_alignment_settings(chunk)
        if settings is None:
            return
        root = self.project.processing_dir
        workspace = root / "sparse" / chunk.id / self._version_name("align_add")
        staging = root / "images" / chunk.id / "original"
        photo_set = chunk.photo_sets.get(chunk.active_photo_set)
        self._run_stage(
            f"Adding {len(new)} photo(s) to the alignment of {chunk.name}",
            sfm.align_photos,
            (chunk, workspace, staging),
            lambda result: self._on_align_succeeded(result, extended=True),
            step=("Add Photos to Alignment", settings, {"photos": len(new)}),
            kwargs={"settings": settings, "photo_set": photo_set, "extend": Path(chunk.alignment_dir)},
            live=self.viewport.show_live_alignment if self._show_while_building() else None,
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
        for name in sfm.ACCURACY_PRESETS:
            accuracy_box.addItem(name, name)
        accuracy_box.setCurrentIndex(accuracy_box.findData("High"))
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
        for name in sfm.PAIR_PRESELECTION:
            pairing_box.addItem(name, name)
        pairing_box.setToolTip(
            "Which photo pairs are matched. Auto: GPS neighbours when the photos have GPS "
            f"(drones), every pair up to {sfm.AUTO_EXHAUSTIVE_LIMIT} photos, otherwise the vocabulary tree "
            "(each photo with those that look most like it, downloaded once). Sequential: neighbours in "
            "file-name order (video, walks). Exhaustive is the most thorough and the slowest."
        )
        form.addRow("Pair preselection:", pairing_box)

        lens_box = QComboBox(dialog)
        lens_box.addItems(list(sfm.CAMERA_MODELS))
        lens_box.setToolTip(
            "Lens model per camera. Auto: fisheye when the 35 mm focal length is under "
            f"{sfm.FISHEYE_35MM:.0f} mm, spherical for 2:1 360° photos, otherwise standard "
            "(pinhole with distortion). Spherical photos align, but dense clouds need standard or fisheye."
        )
        form.addRow("Lens:", lens_box)

        mapper_box = QComboBox(dialog)
        for name in sfm.MAPPERS:
            mapper_box.addItem(name, name)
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

        def current_settings() -> sfm.AlignmentSettings:
            return sfm.AlignmentSettings(
                accuracy=accuracy_box.currentData(),
                max_num_features=features_box.value(),
                pair_preselection=pairing_box.currentData(),
                mapper=mapper_box.currentData(),
                camera_model=lens_box.currentText(),
            )

        live = LiveEstimate("align", lambda: self._align_estimate_parts(chunk, current_settings(),
                                                                         photos_box.currentData()), form)
        live.label.setMinimumWidth(420)
        live.per_item(accuracy_box, pairing_box, mapper_box, photos_box).watch(features_box).update()
        watch = self._show_while_building_box(
            dialog, "cameras and points appear in the 3D view as each photo is added (incremental method)")
        mapper_box.currentIndexChanged.connect(lambda: watch.setEnabled(mapper_box.currentData() != "Global"))
        watch.setEnabled(mapper_box.currentData() != "Global")
        form.addRow("", watch)

        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel, dialog
        )
        buttons.accepted.connect(dialog.accept)
        buttons.rejected.connect(dialog.reject)
        form.addRow(buttons)

        if dialog.exec() != QDialog.DialogCode.Accepted:
            return None
        chunk.active_photo_set = photos_box.currentData()
        return current_settings()

    def _on_align_succeeded(self, result: AlignmentResult, extended: bool = False) -> None:
        if self.project is None or self.project.active_chunk is None:
            return
        chunk = self.project.active_chunk
        chunk.alignment_dir = str(result.sparse_path.parent)
        chunk.sparse_model_dir = str(result.model_dir) if result.model_dir else None
        chunk.alignment_image_dir = str(result.image_dir) if result.image_dir else None
        chunk.alignment_photo_set = chunk.active_photo_set
        if result.model_dir is not None:
            self._result_cache[("sparse", str(result.model_dir))] = (result.point_cloud, result.camera_poses)
        if extended:
            # Same frame: the region, orientation, scale, markers and what was
            # built from the old cameras all stay valid (rebuild them to use
            # the new photos too).
            logger.info("Alignment extended: %d/%d cameras, %d sparse points",
                        result.cameras_aligned, result.cameras_total, result.sparse_point_count)
            self._commit("Add Photos to Alignment")
            self._refresh_all()
            self._set_display_mode("tie_points")
            return
        # Dense cloud, model and texture were in the old alignment's frame
        # (they stay on disk: undo brings them back).
        chunk.dense_cloud_status = ReconstructionStatus.NOT_BUILT
        chunk.dense_point_count = 0
        chunk.dense_dir = chunk.dense_cloud_path = chunk.dense_quality = None
        chunk.mesh_status = ReconstructionStatus.NOT_BUILT
        chunk.mesh_path = chunk.mesh_detail_path = None
        chunk.texture_dir = None
        # A new alignment has a new arbitrary coordinate frame — the old
        # region and object orientation no longer mean anything in it.
        chunk.region_center = None
        chunk.region_size = None
        chunk.region_removed = False
        chunk.model_rotation = [[1.0, 0, 0], [0, 1.0, 0], [0, 0, 1.0]]
        chunk.model_translation = [0.0, 0.0, 0.0]
        chunk.texture_status = ReconstructionStatus.NOT_BUILT
        chunk.ground_level = 0.0
        logger.info(
            "Aligned %d/%d cameras, %d sparse points",
            result.cameras_aligned,
            result.cameras_total,
            result.sparse_point_count,
        )
        # A new alignment has a new size too: take it from the photos' GPS
        # when they have it (drones), else it is unknown until measured.
        chunk.metres_per_unit = chunk.scale_source = None
        fit = georef.gps_fit_for_chunk(chunk, result.camera_poses) if result.camera_poses else None
        if fit is not None:
            chunk.metres_per_unit = fit.scale
            chunk.scale_source = f"GPS ({fit.used} photos, {fit.rms:.2f} m RMS)"
            logger.info(
                "Scale from the photos' GPS: 1 unit = %.4g m (%d photos, %.2f m RMS, ~%.2f%%). "
                "Tools > Scale & Orient from GPS also levels the model.",
                fit.scale, fit.used, fit.rms, fit.relative_error * 100,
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
            self._notice("Build Dense Cloud", "Align photos first.")
            return
        preset = self._preset("Build Dense Cloud")
        if preset is not None:
            quality, estimate = preset.quality, None
            fill_holes = bool(getattr(preset, "fill_holes", False))
            remove_highlights = bool(getattr(preset, "remove_highlights", False))
        else:
            dialog = DenseCloudDialog(chunk, self)
            if dialog.exec() != QDialog.DialogCode.Accepted:
                return
            if dialog.open_photo_copies:
                self._photo_copies()
                return
            quality = dialog.chosen_quality
            fill_holes = dialog.fill_holes
            remove_highlights = dialog.remove_highlights
            estimate = ("dense", dialog.model_seconds.get(quality, 0.0))
        dense_dir = Path(chunk.alignment_dir or self.project.processing_dir) / self._version_name(
            f"dense_{quality.lower()}"
        )
        settings = mvs.DenseSettings(quality=quality, fill_holes=fill_holes, remove_highlights=remove_highlights)
        self._run_stage(
            f"Building dense cloud ({quality}) for {chunk.name}",
            mvs.dense_reconstruct,
            (chunk, Path(chunk.sparse_model_dir), Path(chunk.alignment_image_dir or ""), dense_dir),
            self._on_dense_succeeded,
            step=("Build Dense Cloud", settings, None),
            kwargs={"settings": settings},
            estimate=estimate,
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
            self._create_photo_copy(int(value))

    def _enhance_photos(self) -> None:
        if self.project is None or self.project.active_chunk is None:
            return
        from hylomorph.ui.enhance_dialog import EnhanceDialog

        chunk = self.project.active_chunk
        if chunk.photo_count == 0:
            self._notice("Enhance Photos", "Import photos first.")
            return
        settings, check = self._preset("Enhance Photos"), True
        if settings is None:
            dialog = EnhanceDialog(chunk, self)
            if dialog.exec() != QDialog.DialogCode.Accepted:
                return
            settings, check = dialog.settings(), dialog.check.isChecked()
        self._run_stage(
            f"Enhancing {chunk.photo_count} photos ({settings.branch})",
            enhance.enhance_and_check,
            (chunk, self.project.processing_dir / "photo_sets" / chunk.id),
            self._on_photos_enhanced,
            step=("Enhance Photos", settings, {"photos": "originals"}),
            kwargs={"settings": settings, "check_consistency": check},
            estimate=("enhance", enhance.estimate_seconds(settings, chunk.photo_count, *estimates.typical_size(chunk),
                                                          check)),
        )

    def _on_photos_enhanced(self, result) -> None:
        if self.project is None or self.project.active_chunk is None:
            return
        chunk = self.project.active_chunk
        photo_set = result.photo_set
        chunk.photo_sets[photo_set.id] = photo_set
        if photo_set.branch == "visual":
            chunk.texture_photo_set = photo_set.id
            use = "Build Texture will use them; the alignment and the dense cloud keep their photos."
        else:
            chunk.active_photo_set = photo_set.id
            use = "The next Align Photos will use them (Tools > Photo Copies switches back)."
        self._commit(f"Enhance Photos ({photo_set.label})")
        self._refresh_all()
        checked = f"\n\nConsistency: {enhance.describe(result.consistency)}" if result.consistency else ""
        self.console_panel.append_stage(f"Enhanced photos: {photo_set.label}. {use}{checked.strip()}")
        if self._batch is not None:
            return
        QMessageBox.information(
            self, "Enhance Photos",
            f"{result.photos} photos enhanced in {format_duration(result.seconds)} "
            f"({format_bytes(photo_set.total_bytes)}"
            + (f", up to {result.peak_vram_mb:,.0f} MB of GPU memory" if result.peak_vram_mb else "")
            + f").\n{use}{checked}\n\nReport: {result.report_path}",
        )

    def _compare_enhancements(self) -> None:
        if self.project is None or self.project.active_chunk is None:
            return
        from hylomorph.reconstruction import enhance_benchmark
        from hylomorph.ui.enhance_dialog import BenchmarkDialog

        chunk = self.project.active_chunk
        if chunk.photo_count < 3:
            self._notice("Compare Enhancements", "Import the photos first.")
            return
        dialog = BenchmarkDialog(chunk, self)
        if dialog.exec() != QDialog.DialogCode.Accepted:
            return
        settings = dialog.settings()
        self._run_stage(
            f"Comparing {len(settings.variants)} enhancement(s) on {chunk.name}",
            enhance_benchmark.run,
            (chunk, self.project.processing_dir / "benchmarks" / chunk.id),
            self._on_enhancements_compared,
            kwargs={"settings": settings},
            estimate=("benchmark", sum(enhance_benchmark.estimate_parts(chunk, settings, seconds_per_unit()[0]).values())),
        )

    def _on_enhancements_compared(self, result) -> None:
        from hylomorph.ui.enhance_dialog import BenchmarkResultDialog

        self.console_panel.append_stage(f"Enhancement comparison written to {result.csv_path}")
        if self._batch is None:
            BenchmarkResultDialog(result, self).exec()

    def _create_photo_copy(self, max_size: int) -> None:
        chunk = self.project.active_chunk
        self._run_stage(
            f"Creating a lighter copy of {chunk.photo_count} photos",
            photo_sets.create_photo_set,
            (chunk, self.project.processing_dir / "photo_sets" / chunk.id, int(max_size)),
            self._on_photo_set_created,
            step=("Photo Copy", {"max_size": int(max_size)}, None),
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
        if self._batch is not None:
            return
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

    def _remove_region(self) -> None:
        """No region box: nothing clipped, nothing fitted again on its own."""
        if self.project is None or self.project.active_chunk is None:
            return
        chunk = self.project.active_chunk
        chunk.region_center = chunk.region_size = None
        chunk.region_removed = True
        self._commit("Remove Region")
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
        chunk.region_removed = not enabled_box.isChecked()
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
            self._notice("Build Model", "Align photos (and ideally build a point cloud) first.")
            return
        preset = self._preset("Build Model")
        if dense is None and self.act_build_dense.isEnabled() and preset is None:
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
        asked = (preset, False) if preset is not None else self._ask_mesh_settings(dense, sparse)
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
            step=("Build Model", settings, None),
            kwargs={"settings": settings, "camera_centers": centers or None},
            estimate=("mesh", estimates.mesh_seconds(len(point_cloud), settings.method, settings.face_count)),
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

        method_box = QComboBox(dialog)
        for name in meshing.METHODS:
            method_box.addItem(name, name)
        method_box.setToolTip(
            "Poisson: a smooth closed surface fitted to the points (objects shot all round).\n"
            "Delaunay (visibility): the space each photo saw through is empty, the surface is where the "
            "lines of sight stop: sharp edges and flat faces, open where nothing was seen (buildings, "
            "facades, terrain, rooms). Dense cloud only; as in Meshroom.")
        form.addRow("Method:", method_box)

        def method_needs_dense() -> None:
            delaunay_chosen = method_box.currentData().startswith("Delaunay")
            if delaunay_chosen and source_box.findData("Dense cloud") >= 0:
                source_box.setCurrentIndex(source_box.findData("Dense cloud"))
            source_box.setEnabled(not delaunay_chosen)

        method_box.currentIndexChanged.connect(method_needs_dense)
        method_box.setEnabled(dense is not None)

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
        face_box.setToolTip("Maximum number of faces; the surface is decimated down to it")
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

        region_counts: dict[str, int] = {}

        def points_used() -> int:
            cloud = dense if source_box.currentData() == "Dense cloud" else sparse
            n = len(cloud) if cloud is not None else 0
            if region_box.isChecked() and cloud is not None and n:
                key = source_box.currentData()
                if key not in region_counts:
                    mask = self.viewport.points_in_region(cloud.xyz)
                    region_counts[key] = int(mask.sum()) if mask is not None else n
                n = region_counts[key]
            return n

        live = LiveEstimate(
            "mesh",
            lambda: estimates.mesh_seconds(points_used(), method_box.currentData(), face_box.currentData() or "Medium"),
            form, note=lambda: f"for {points_used():,} points",
        )
        live.per_item(source_box, method_box, face_box).watch(region_box).update()

        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel, dialog
        )
        buttons.accepted.connect(dialog.accept)
        buttons.rejected.connect(dialog.reject)
        form.addRow(buttons)
        if dialog.exec() != QDialog.DialogCode.Accepted:
            return None
        settings = meshing.MeshSettings(
            method=method_box.currentData(),
            source=source_box.currentData(),
            face_count=face_box.currentData(),
            custom_face_count=custom_spin.value(),
            interpolation=interpolation_box.currentText(),
            vertex_colors=colors_box.isChecked(),
        )
        return settings, region_box.isChecked()

    def _refine_mesh(self) -> None:
        if self.project is None or self.project.active_chunk is None:
            return
        chunk = self.project.active_chunk
        if not chunk.mesh_path or chunk.sparse_cloud_status != ReconstructionStatus.BUILT:
            self._notice("Refine Mesh", "Build a model first.")
            return
        settings = self._preset("Refine Mesh")
        if settings is None:
            dialog = QDialog(self)
            dialog.setWindowTitle("Refine Mesh")
            form = QFormLayout(dialog)
            intro = QLabel("Each vertex moves along its normal to where the photos agree best (normalised cross "
                           "correlation between the best photo and its neighbours). Edges covering many pixels "
                           "are subdivided first. Slow on big models: minutes.")
            intro.setWordWrap(True)
            form.addRow(intro)
            rounds = QSpinBox(dialog)
            rounds.setRange(1, 5)
            rounds.setValue(2)
            rounds.setToolTip("Each round searches half as far as the one before")
            form.addRow("Rounds:", rounds)
            search = QDoubleSpinBox(dialog)
            search.setRange(0.2, 10)
            search.setValue(1.5)
            search.setToolTip("How far the first round searches, in mean edge lengths")
            form.addRow("Search:", search)
            LiveEstimate("refine_mesh", lambda: estimates.refine_mesh_seconds(
                chunk.mesh_face_count, chunk.camera_count_aligned, rounds.value()), form,
                note=lambda: f"for {chunk.mesh_face_count:,} faces").watch(rounds).update()
            buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
            buttons.accepted.connect(dialog.accept)
            buttons.rejected.connect(dialog.reject)
            form.addRow(buttons)
            if dialog.exec() != QDialog.DialogCode.Accepted:
                return
            settings = refine_mesh.RefineSettings(rounds=rounds.value(), search=search.value())
        output_path = self.project.processing_dir / "meshes" / chunk.id / f"{self._version_name('refined')}.ply"
        self._run_stage(
            f"Refining the model of {chunk.name}",
            refine_mesh.refine_chunk,
            (chunk, output_path),
            self._on_mesh_succeeded,
            step=("Refine Mesh", settings, None),
            kwargs={"settings": settings},
            estimate=("refine_mesh", estimates.refine_mesh_seconds(chunk.mesh_face_count, chunk.camera_count_aligned,
                                                                   settings.rounds)),
        )

    def _build_splats(self) -> None:
        if self.project is None or self.project.active_chunk is None:
            return
        from hylomorph.reconstruction import splats as splats_module

        chunk = self.project.active_chunk
        if chunk.sparse_cloud_status != ReconstructionStatus.BUILT or not chunk.sparse_model_dir:
            self._notice("Build Gaussian Splats", "Align the photos first.")
            return
        ok, why = splats_module.is_available()
        if not ok:
            self._notice("Build Gaussian Splats", f"Gaussian splatting {why}.")
            return
        settings = self._preset("Build Gaussian Splats")
        if settings is None:
            dialog = QDialog(self)
            dialog.setWindowTitle("Build Gaussian Splats")
            form = QFormLayout(dialog)
            seed = "the dense cloud" if chunk.dense_cloud_path else "the tie points (a dense cloud first gives more detail)"
            intro = QLabel(f"Fit millions of small coloured, see-through ellipsoids to the {chunk.camera_count_aligned} "
                           f"aligned photos, starting from {seed}. A photographic view to look at and fly through; "
                           "not a surface for measuring.")
            intro.setWordWrap(True)
            form.addRow(intro)
            quality = QComboBox(dialog)
            for name, steps in splats_module.QUALITY_ITERATIONS.items():
                quality.addItem(f"{name} ({steps:,} steps)", name)
            quality.setCurrentIndex(1)
            form.addRow("Quality:", quality)
            cap = QSpinBox(dialog)
            cap.setRange(50_000, 10_000_000)
            cap.setSingleStep(250_000)
            cap.setValue(1_500_000)
            cap.setGroupSeparatorShown(True)
            cap.setToolTip("Growth stops here (about 250 bytes each, on the GPU while training)")
            form.addRow("Most Gaussians:", cap)
            size = QSpinBox(dialog)
            size.setRange(400, 8000)
            size.setValue(1600)
            size.setSuffix(" px")
            size.setToolTip("Photos are scaled to this longest side for training (bigger: sharper, slower, more memory)")
            form.addRow("Photo size:", size)
            live = LiveEstimate("splats", lambda: self._splat_model_seconds(
                chunk, splats_module.QUALITY_ITERATIONS[quality.currentData()], size.value(), cap.value()), form)
            live.label.setMinimumWidth(380)
            live.per_item(quality).watch(cap, size).update()
            watch = self._show_while_building_box(dialog, "the splats sharpen in the 3D view as they train")
            form.addRow("", watch)
            buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
            buttons.accepted.connect(dialog.accept)
            buttons.rejected.connect(dialog.reject)
            form.addRow(buttons)
            if dialog.exec() != QDialog.DialogCode.Accepted:
                return
            settings = splats_module.SplatSettings(quality=quality.currentData(), max_gaussians=cap.value(),
                                                   max_image_size=size.value())
        output_dir = self.project.processing_dir / "splats" / chunk.id / self._version_name("splats")
        self._run_stage(
            f"Building Gaussian splats of {chunk.name}",
            splats_module.train_chunk,
            (chunk, output_dir),
            self._on_splats_built,
            step=("Build Gaussian Splats", settings, None),
            kwargs={"settings": settings},
            estimate=("splats", self._splat_model_seconds(chunk, settings.steps(), settings.max_image_size,
                                                          settings.max_gaussians)),
            live=self.viewport.show_live_splats if self._show_while_building() else None,
        )

    @staticmethod
    def _show_while_building() -> bool:
        """Draw the model as it forms (splats, alignment…)? One setting
        for every stage that can."""
        return QSettings("Hylomorph", "Hylomorph Studio").value("live/show_while_building", True, type=bool)

    def _show_while_building_box(self, parent, what: str) -> QCheckBox:
        box = QCheckBox("Show while building", parent)
        box.setToolTip(f"Watch the result form: {what}. Costs a little time.")
        box.setChecked(self._show_while_building())
        box.toggled.connect(lambda on: QSettings("Hylomorph", "Hylomorph Studio").setValue(
            "live/show_while_building", bool(on)))
        return box

    @staticmethod
    def _splat_model_seconds(chunk, steps: int, image_size: int, max_gaussians: int) -> float:
        width, height = estimates.typical_size(chunk)
        aspect = min(width, height) / max(width, height) if width and height else 0.75
        return estimates.splat_seconds(steps, image_size, max_gaussians, chunk.camera_count_aligned, aspect)

    def _on_splats_built(self, result) -> None:
        if self.project is None or self.project.active_chunk is None:
            return
        chunk = self.project.active_chunk
        chunk.splats_path = str(result.ply_path)
        chunk.splats_count = result.gaussian_count
        chunk.splats_status = ReconstructionStatus.BUILT
        self._commit(f"Build Gaussian Splats ({result.gaussian_count:,})")
        self._refresh_all()
        self._set_display_mode("splats")
        if self.viewport.splat_note:
            self.console_panel.append_stage(f"Splats shown as points: {self.viewport.splat_note}")

    def _export_splats(self) -> None:
        chunk = self.project.active_chunk if self.project else None
        if chunk is None or not chunk.splats_path:
            return
        from hylomorph.reconstruction import splats as splats_module

        path, _ = QFileDialog.getSaveFileName(self, "Export Gaussian Splats", f"{chunk.name}_splats.ply",
                                              "Gaussian splats (*.ply);;Web viewers (*.splat)")
        if not path:
            return
        try:
            written = splats_module.export(Path(chunk.splats_path), Path(path))
        except (OSError, ValueError, RuntimeError) as exc:
            QMessageBox.warning(self, "Export Gaussian Splats", str(exc))
            return
        self.statusBar().showMessage(f"Exported {written}", 10000)

    def _on_mesh_succeeded(self, result: MeshResult) -> None:
        if self.project is None:
            return
        if self.project.active_chunk is not None:
            # The old texture's UVs belong to the previous mesh.
            self.project.active_chunk.texture_status = ReconstructionStatus.NOT_BUILT
            self.project.active_chunk.texture_dir = None
            self.project.active_chunk.mesh_detail_path = None
        logger.info("Mesh: %d vertices, %d faces", result.vertex_count, result.face_count)
        self._commit(f"Build Model ({result.face_count:,} faces)")
        self._refresh_all()
        self._set_display_mode("solid")
        self.bottom_tabs.setCurrentWidget(self.quality_panel)

    # ------------------------------------------------------------------ masks

    def _import_masks(self) -> None:
        chunk = self.project.active_chunk if self.project else None
        if chunk is None or chunk.photo_count == 0:
            return
        asked = self._ask_mask_settings(chunk)
        if asked is None:
            return
        kwargs = asked
        out_dir = self.project.processing_dir / "masks" / chunk.id / self._version_name("masks")
        method = kwargs.pop("method")
        count = len(kwargs["image_ids"]) if kwargs.get("image_ids") else chunk.photo_count
        self._run_stage(
            f"Import Masks ({method})",
            masks.import_masks,
            (chunk, method, out_dir),
            self._on_masks_imported,
            kwargs=kwargs,
            estimate=("masks", estimates.mask_seconds(method, count)),
        )

    def _ask_mask_settings(self, chunk) -> dict | None:
        dialog = QDialog(self)
        dialog.setWindowTitle("Import Masks")
        form = QFormLayout(dialog)
        intro = QLabel(
            "Masked parts of the photos (shaded) give no tie points when aligning, no dense points and no "
            "texture. Mask the background, the sky, people walking by or a turntable."
        )
        intro.setWordWrap(True)
        intro.setMinimumWidth(480)
        form.addRow(intro)

        has_alignment = bool(chunk.sparse_model_dir) and chunk.sparse_cloud_status == ReconstructionStatus.BUILT
        has_mesh = has_alignment and chunk.mesh_status == ReconstructionStatus.BUILT and bool(chunk.mesh_path)
        has_region = has_alignment and self.viewport.region_corners_in_cloud() is not None
        method_box = QComboBox(dialog)
        notes = {
            "From Model": "Keep what the current model covers in each photo"
            + ("" if has_mesh else " (needs Align Photos and Build Model)"),
            "From Region": "Keep what lies inside the region box" + ("" if has_region else " (needs the region and an alignment)"),
            "From File": "Mask images made elsewhere, named after the photos",
            "From Alpha": "The photos' own transparency (PNG/TIFF with alpha)",
        }
        available = {"From Model": has_mesh, "From Region": has_region, "From File": True, "From Alpha": True}
        for method in masks.METHODS:
            method_box.addItem(method, method)
            index = method_box.count() - 1
            method_box.setItemData(index, notes[method], Qt.ItemDataRole.ToolTipRole)
            if not available[method]:
                method_box.model().item(index).setEnabled(False)
        method_box.setCurrentIndex(next(i for i, m in enumerate(masks.METHODS) if available[m]))
        form.addRow("Method:", method_box)
        note = QLabel(dialog)
        note.setWordWrap(True)
        note.setStyleSheet("color: gray;")
        form.addRow(note)

        operation_box = QComboBox(dialog)
        operation_box.addItems(list(masks.OPERATIONS))
        operation_box.setToolTip("Replacement: new masks only. Union: mask both. Intersection: mask only where "
                                 "both mask. Difference: unmask what the new ones mask.")
        operation_box.setEnabled(bool(chunk.masks_dir))
        form.addRow("Operation:", operation_box)

        selected = [i for i in self.photos_panel.selected_ids() if i in chunk.images]
        scope_box = QComboBox(dialog)
        scope_box.addItem(f"All photos ({chunk.photo_count})", "all")
        if selected:
            scope_box.addItem(f"Selected photos ({len(selected)})", "selected")
        form.addRow("Apply to:", scope_box)

        folder_row = QHBoxLayout()
        folder_edit = QLineEdit(dialog)
        folder_button = QPushButton("Browse…", dialog)
        folder_row.addWidget(folder_edit, 1)
        folder_row.addWidget(folder_button)

        def browse() -> None:
            folder = pick_folder(self, "Folder with mask files")
            if folder is not None:
                folder_edit.setText(str(folder))

        folder_button.clicked.connect(browse)
        form.addRow("Mask folder:", folder_row)
        template_edit = QLineEdit(masks.DEFAULT_TEMPLATE, dialog)
        template_edit.setToolTip("{filename} = photo name without extension, {name} = with it. "
                                 "E.g. {filename}_mask.png or {name}.png")
        form.addRow("File name:", template_edit)
        invert_box = QCheckBox("Invert (white = masked)", dialog)
        form.addRow(invert_box)
        dilate_spin = QSpinBox(dialog)
        dilate_spin.setRange(0, 50)
        dilate_spin.setValue(6)
        dilate_spin.setSuffix(" px")
        dilate_spin.setToolTip("Grow the kept area a little, so the subject's edges are not cut off")
        form.addRow("Margin:", dilate_spin)

        def update() -> None:
            method = method_box.currentData()
            note.setText(notes[method])
            file_based = method == "From File"
            for widget in (folder_edit, folder_button, template_edit, invert_box):
                widget.setEnabled(file_based)
            dilate_spin.setEnabled(method in ("From Model", "From Region"))

        method_box.currentIndexChanged.connect(update)
        update()

        def mask_photos() -> int:
            return len(selected) if scope_box.currentData() == "selected" else chunk.photo_count

        LiveEstimate("masks", lambda: estimates.mask_seconds(method_box.currentData(), mask_photos()), form,
                     note=lambda: f"for {mask_photos()} photos").per_item(method_box, scope_box).update()

        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel, dialog)
        buttons.accepted.connect(dialog.accept)
        buttons.rejected.connect(dialog.reject)
        form.addRow(buttons)
        while True:
            if dialog.exec() != QDialog.DialogCode.Accepted:
                return None
            method = method_box.currentData()
            if method == "From File" and not Path(folder_edit.text()).is_dir():
                QMessageBox.information(self, "Import Masks", "Choose the folder with the mask files.")
                continue
            break
        model_dir = Path(chunk.sparse_model_dir) if chunk.sparse_model_dir else None
        return {
            "method": method,
            "operation": operation_box.currentText() if chunk.masks_dir else "Replacement",
            "image_ids": selected if scope_box.currentData() == "selected" else None,
            "model_dir": model_dir,
            "mesh_path": Path(chunk.mesh_path) if has_mesh else None,
            "region_corners": self.viewport.region_corners_in_cloud() if method == "From Region" else None,
            "folder": Path(folder_edit.text()) if method == "From File" else None,
            "template": template_edit.text().strip() or masks.DEFAULT_TEMPLATE,
            "invert": invert_box.isChecked(),
            "dilate_px": dilate_spin.value(),
        }

    def _on_masks_imported(self, result: masks.MaskResult) -> None:
        chunk = self.project.active_chunk if self.project else None
        if chunk is None:
            return
        chunk.masks_dir = str(result.masks_dir)
        chunk.masks_enabled = True
        self._commit(f"Import Masks ({result.method})")
        self._refresh_all()
        missing = f" {result.missing} photo(s) got none (no file / not aligned)." if result.missing else ""
        self.statusBar().showMessage(
            f"{result.changed} masks made; {result.photos} photos have a mask; on average "
            f"{100 * result.kept_share:.0f}% of each is kept.{missing} They apply to Align Photos, "
            "Build Point Cloud and Build Texture.", 15000
        )
        self._show_masks()

    def _set_masks_enabled(self, on: bool) -> None:
        chunk = self.project.active_chunk if self.project else None
        if chunk is None or chunk.masks_enabled == on:
            return
        chunk.masks_enabled = on
        self._commit("Apply masks" if on else "Ignore masks")

    def _clear_masks(self) -> None:
        chunk = self.project.active_chunk if self.project else None
        if chunk is None or not chunk.masks_dir:
            return
        chunk.masks_dir = None
        self._commit("Clear Masks")
        self._refresh_all()

    def _show_masks(self) -> None:
        chunk = self.project.active_chunk if self.project else None
        if chunk is None or not chunk.masks_dir:
            return
        ids = sorted(masks.masked_ids(chunk.masks_dir) & set(chunk.images), key=lambda i: chunk.images[i].name)
        shown = ids[:48]
        dialog = QDialog(self)
        dialog.setWindowTitle(f"Masks — {len(ids)} photos")
        dialog.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        layout = QVBoxLayout(dialog)
        head = QLabel(
            "Shaded = masked (left out of alignment, dense cloud and texture)."
            + (f" Showing the first {len(shown)}." if len(ids) > len(shown) else "")
            + " Double-click a photo in the Photos panel to see it large."
        )
        head.setWordWrap(True)
        layout.addWidget(head)
        area = QScrollArea(dialog)
        area.setWidgetResizable(True)
        inner = QWidget()
        grid = QGridLayout(inner)
        QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        try:
            for k, image_id in enumerate(shown):
                image = chunk.images[image_id]
                try:
                    rgb = masks.preview(image.path, masks.load_mask(chunk.masks_dir, image_id), 240)
                except OSError:
                    continue
                label = QLabel()
                label.setPixmap(QPixmap.fromImage(QImage(rgb.data, rgb.shape[1], rgb.shape[0], 3 * rgb.shape[1],
                                                         QImage.Format.Format_RGB888).copy()))
                label.setToolTip(image.name)
                caption = QLabel(image.name)
                caption.setAlignment(Qt.AlignmentFlag.AlignCenter)
                grid.addWidget(label, 2 * (k // 4), k % 4)
                grid.addWidget(caption, 2 * (k // 4) + 1, k % 4)
        finally:
            QApplication.restoreOverrideCursor()
        area.setWidget(inner)
        layout.addWidget(area, 1)
        self.documents.open(f"masks:{chunk.id}", dialog, "Masks")

    def _show_photo_mask(self, image_id: str) -> None:
        """A photo (its mask shaded, if any) in a tab."""
        chunks = list(self.project.manifest.chunks.values()) if self.project else []
        chunk = next((c for c in chunks if image_id in c.images), None)
        if chunk is None:
            return
        image = chunk.images[image_id]
        keep = masks.load_mask(chunk.masks_dir, image_id)
        try:
            rgb = masks.preview(image.path, keep, 3000)
        except OSError:
            return
        from hylomorph.ui.documents import ImagePage

        caption = f"{image.name} ({image.width} × {image.height})" + (
            f" — mask: {100 * keep.mean():.0f}% kept (shaded = left out)" if keep is not None else "")
        self.documents.open(f"photo:{chunk.id}:{image_id}", ImagePage(rgb, caption), image.name, str(image.path))

    # -------------------------------------------------------------- precision

    def _analyse_precision(self) -> None:
        chunk = self.project.active_chunk if self.project else None
        if chunk is None:
            return
        dense = self._dense_clouds.get(chunk.id)
        if dense is None or not chunk.sparse_model_dir:
            self._notice("Analyse Precision", "Build the dense cloud first.")
            return
        preset = mvs.QUALITY_PRESETS.get(chunk.dense_quality or "")
        matching = preset.max_image_size if preset is not None else None
        self._run_stage(
            "Analyse Precision",
            precision.analyse,
            (dense.xyz, Path(chunk.sparse_model_dir), chunk.dense_cloud_path or "", matching),
            self._on_precision_analysed,
            step=("Analyse Precision", None, {"matching_size": matching}),
            estimate=("precision", precision.estimate_seconds(len(dense), chunk.camera_count_aligned)),
        )

    def _on_precision_analysed(self, result: precision.PrecisionMap) -> None:
        chunk = self.project.active_chunk if self.project else None
        if chunk is None or not chunk.dense_cloud_path:
            return
        path = Path(chunk.dense_cloud_path).parent / f"{self._version_name('precision')}.npz"
        result.save(path)
        chunk.precision_path = str(path)
        self._precision = (str(path), result)
        self._precision_vertex_cache = None
        self._commit("Analyse Precision")
        self.precision_panel.colour.setChecked(True)
        self._refresh_all()
        self.bottom_tabs.setCurrentWidget(self.precision_panel)

    def _sync_precision(self, chunk) -> None:
        """Load the chunk's precision map; drop it when it belongs to
        another cloud (points deleted, refined, a new dense cloud)."""
        path = chunk.precision_path if chunk is not None else None
        if not path:
            self._precision = None
        elif self._precision is None or self._precision[0] != path:
            try:
                self._precision = (path, precision.PrecisionMap.load(Path(path)))
            except (OSError, KeyError, ValueError):
                self._precision = None
            self._precision_vertex_cache = None
        self._update_precision_view()

    def _current_precision(self) -> precision.PrecisionMap | None:
        chunk = self.project.active_chunk if self.project else None
        dense = self._dense_clouds.get(chunk.id) if chunk is not None else None
        if self._precision is None or dense is None:
            return None
        map_ = self._precision[1]
        if len(map_) != len(dense) or (map_.cloud_path and map_.cloud_path != chunk.dense_cloud_path):
            return None
        return map_

    def _precision_unit(self, measure: str) -> tuple[str, float]:
        """(unit label, factor from cloud units) for showing a measure."""
        kind = precision.MEASURES[measure][1]
        chunk = self.project.active_chunk if self.project else None
        if kind == "length":
            if chunk is not None and chunk.metres_per_unit:
                return "mm", chunk.metres_per_unit * 1000
            return "units", 1.0
        return ("photos", 1.0) if kind == "count" else ("°", 1.0)

    def _precision_values(self, measure: str) -> tuple[np.ndarray, str] | None:
        """Values of a measure for what is on screen: per cloud point, or
        per model vertex when a model is shown."""
        map_ = self._current_precision()
        if map_ is None:
            return None
        chunk = self.project.active_chunk
        on_model = self.viewport.displayed_cloud_kind is None and chunk.mesh_path and \
            chunk.mesh_status == ReconstructionStatus.BUILT
        if not on_model:
            if measure == "model_distance":
                return None
            return map_.values(measure), "cloud"
        key = (chunk.mesh_path, measure, id(map_))
        if self._precision_vertex_cache is None or self._precision_vertex_cache[0] != key:
            mesh = self.viewport._load_mesh(chunk.mesh_path)
            if mesh is None:
                return None
            dense = self._dense_clouds[chunk.id]
            values = precision.vertex_values(map_, dense.xyz, mesh[0], measure)
            self._precision_vertex_cache = (key, values)
        return self._precision_vertex_cache[1], "model"

    def _zones(self):
        """The active chunk's zone map (architecture zones and what each
        needs), or None without a precision analysis."""
        from hylomorph.reconstruction import elements, zones

        map_ = self._current_precision()
        chunk = self.project.active_chunk if self.project else None
        if map_ is None or chunk is None:
            return None
        has_elements = bool(chunk.elements_path) and chunk.elements_cloud_path == chunk.dense_cloud_path \
            and Path(chunk.elements_path).is_file()
        key = (id(map_), self._zone_target, chunk.elements_path if has_elements else None)
        if self._zones_cache is not None and self._zones_cache[0] == key:
            return self._zones_cache[1]
        QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        try:
            dense = self._dense_clouds[chunk.id]
            frame = self._map_frame(chunk)
            linear = np.asarray(frame.linear, np.float64)
            scale = abs(np.linalg.det(linear)) ** (1 / 3)
            xyz = frame.to_plane(np.asarray(dense.xyz, np.float64))
            normals = None
            if dense.normals is not None:
                normals = np.asarray(dense.normals, np.float64) @ linear.T
                normals /= np.maximum(np.linalg.norm(normals, axis=1), 1e-12)[:, None]
            scaled = precision.PrecisionMap(map_.views, map_.gsd * scale, map_.gsd_best * scale, map_.angle,
                                            map_.noise * scale, map_.precision * scale, map_.sigma_px)
            labels = None
            if has_elements:
                labels = elements.SectionStyler(elements.ElementMap.load(Path(chunk.elements_path))).labels_at(xyz)
            metres = frame.units == "m"
            target = None if self._zone_target is None else self._zone_target
            zmap = zones.for_cloud(xyz, normals, dense.rgb, scaled, metres, target,
                                   self._full_resolution_gain(chunk), labels)
            self._zone_target = zmap.target
            key = (id(map_), self._zone_target, chunk.elements_path if has_elements else None)
            self._zones_cache = (key, zmap, "m" if metres else "units")
        finally:
            QApplication.restoreOverrideCursor()
        return zmap

    def _full_resolution_gain(self, chunk) -> float:
        """How much finer full-resolution matching is than the dense
        cloud's: aligned photo size over the matching size."""
        preset = mvs.QUALITY_PRESETS.get(chunk.dense_quality or "")
        if preset is None or preset.max_image_size <= 0 or not chunk.sparse_model_dir:
            return 1.0
        try:
            import pycolmap

            cameras = pycolmap.Reconstruction(chunk.sparse_model_dir).cameras.values()
            longest = max(max(c.width, c.height) for c in cameras)
        except Exception:  # noqa: BLE001 - no model on disk
            return 1.0
        return max(longest / preset.max_image_size, 1.0)

    def _update_zones_view(self) -> None:
        from hylomorph.reconstruction import zones

        zmap = self._zones()
        panel = self.precision_panel
        if zmap is None:
            panel.set_data(None)
            return
        units = self._zones_cache[2]
        factor, unit = (1000.0, "mm") if units == "m" else (1.0, "units")
        areas = zmap.areas()
        arch = sum(v for k, v in areas.items() if k != "ignored") or 1.0
        rows = []
        for k in zones.STATES:
            if areas[k] <= 0:
                continue
            share = areas[k] / (arch if k != "ignored" else sum(areas.values()))
            area = f"{areas[k]:,.0f} m²" if units == "m" else f"{areas[k]:.3g} units²"
            rows.append((f"{zones.STATE_LABELS[k]} ({area})", share, zones.STATE_COLOURS[k]))
        refine = areas["refine"] / arch
        photos = (areas["photos"] + areas["unseen"]) / arch
        gain = self._full_resolution_gain(self.project.active_chunk)
        panel.set_data(
            f"<b>Architecture zones</b> ({zmap.size * factor / 1000 if units == 'm' else zmap.size:.3g} "
            f"{'m' if units == 'm' else 'units'} cubes): target ±{zmap.target * factor:.3g} {unit}. "
            f"{100 * (1 - refine - photos):.0f}% within it; {100 * refine:.0f}% would reach it matched at full "
            f"resolution ({gain:.1f}× finer pixel; <i>Select To Refine</i> shows them); "
            f"{100 * photos:.0f}% need more photos (closer, or from other sides). Vegetation and open ground "
            "are left out (shares of the architecture; 'not architecture' of all).",
            rows,
        )
        panel.threshold.setDecimals(0 if unit == "mm" else 4)
        panel.set_threshold_unit(f"{unit} target", round(zmap.target * factor, 0 if unit == "mm" else 4))
        if panel.colour.isChecked():
            self._apply_precision_colours()

    def _zone_target_changed(self, value: float) -> None:
        if self.precision_panel.current_measure() != "zones" or self._zones_cache is None:
            return
        factor = 1000.0 if self._zones_cache[2] == "m" else 1.0
        if value > 0:
            self._zone_target = value / factor
            self._update_zones_view()

    def _update_precision_view(self) -> None:
        measure = self.precision_panel.current_measure()
        self.precision_panel.select_button.setText("Select To Refine" if measure == "zones" else "Select Worse")
        chunk = self.project.active_chunk if self.project else None
        if measure == "zones" and self._current_precision() is not None:
            self._update_zones_view()
            return
        if chunk is not None and chunk.precision_path and self._current_precision() is None:
            self.precision_panel.set_data(None)
            self.precision_panel.summary.setText(
                "The cloud changed since the last analysis (points deleted, refined or rebuilt): "
                "Analyse Precision again."
            )
            return
        got = self._precision_values(measure)
        map_ = self._current_precision()
        if got is None or map_ is None:
            self.precision_panel.set_data(None)
            if map_ is not None and measure == "model_distance":
                self.precision_panel.set_data("Distance to the cloud is measured on a model: show the model "
                                              "(Solid) to see it.", [])
            return
        values, where = got
        unit, factor = self._precision_unit(measure)
        metres = chunk.metres_per_unit if precision.MEASURES[measure][1] == "length" else None
        rows = precision.bands(measure, values, metres)
        finite = values[np.isfinite(values)]
        median = float(np.median(finite)) * factor if len(finite) else float("nan")
        label = precision.MEASURES[measure][0]
        note = {
            "precision": f"From pixel size, view angles and photos per point; σ = {map_.sigma_px:.2f} px "
                         "(alignment reprojection error, at least 0.5 px).",
            "views": "Like Metashape's confidence: photos that see the point unhidden.",
            "gsd": "Size of one pixel of the dense matching on the surface (smaller is better).",
            "angle": "Spread of the viewing rays: small spread means poor depth.",
            "noise": "Scatter about the local plane: real noise on smooth surfaces; includes roughness "
                     "on gravel or foliage.",
            "model_distance": "Model surface far from any measured point was invented (filled holes, "
                              "extrapolation).",
        }[measure]
        self.precision_panel.set_data(
            f"<b>{label}</b> on the {where}: median {median:.3g} {unit}. {note}", rows
        )
        if precision.MEASURES[measure][1] == "length":
            p90 = float(np.percentile(finite, 90)) * factor if len(finite) else 1.0
            self.precision_panel.threshold.setDecimals(1 if unit == "mm" else 4)
            self.precision_panel.set_threshold_unit(unit, round(p90, 1 if unit == "mm" else 4))
        elif measure == "views":
            self.precision_panel.threshold.setDecimals(0)
            self.precision_panel.set_threshold_unit("photos or fewer", 3)
        else:
            self.precision_panel.threshold.setDecimals(0)
            self.precision_panel.set_threshold_unit("° or less", 10)
        if self.precision_panel.colour.isChecked():
            self._apply_precision_colours()

    def _apply_precision_colours(self) -> None:
        measure = self.precision_panel.current_measure()
        if measure == "zones":
            zmap = self._zones()
            if zmap is None:
                return
            rgba = zmap.colours()
            chunk = self.project.active_chunk
            on_model = self.viewport.displayed_cloud_kind is None and chunk.mesh_path and \
                chunk.mesh_status == ReconstructionStatus.BUILT
            if not on_model:
                self.viewport.set_point_overlay(rgba)
                return
            mesh = self.viewport._load_mesh(chunk.mesh_path)
            if mesh is not None:
                from scipy.spatial import cKDTree

                _, nearest = cKDTree(np.asarray(self._dense_clouds[chunk.id].xyz)).query(mesh[0], k=1, workers=-1)
                self.viewport.set_mesh_colors(rgba[nearest, :3])
            return
        got = self._precision_values(measure)
        if got is None:
            return
        values, where = got
        map_ = self._current_precision()
        if where == "cloud":
            unseen = map_.views == 0
            self.viewport.set_point_overlay(precision.colors(measure, values, unseen=unseen))
        else:
            self.viewport.set_mesh_colors(precision.colors(measure, values)[:, :3])

    def _toggle_precision_colours(self, checked: bool) -> None:
        if not checked:
            self.viewport.set_point_overlay(None)
            self.viewport.set_mesh_colors(None)
            if self.act_show_detail.isChecked():
                self._toggle_detail_colours(True)
            return
        self.act_show_materials.setChecked(False)
        self.act_show_surfaces.setChecked(False)
        self.act_show_detail.setChecked(False)
        self._apply_precision_colours()

    def _select_imprecise(self, threshold: float) -> None:
        map_ = self._current_precision()
        if map_ is None:
            return
        measure = self.precision_panel.current_measure()
        if measure == "model_distance":
            QMessageBox.information(self, "Select Worse", "Selection works on the cloud: pick another measure.")
            return
        if measure == "zones":
            zmap = self._zones()
            if zmap is None or self._ensure_cloud_view() is None:
                return
            chosen = np.zeros(len(zmap.count), bool)
            chosen[zmap.worst(0.8)] = True
            mask = chosen[zmap.point_zone]
            shown = self.viewport.highlight_points(mask, (1.0, 0.1, 0.9, 1.0))
            area = float(zmap.area[chosen].sum())
            self.statusBar().showMessage(
                f"{int(chosen.sum()):,} zones to refine ({area:,.0f} of "
                f"{zmap.areas()['refine']:,.0f} to refine, the 80% that gains most; {shown:,} points on "
                "screen). Refine Picked Surface (S on one of them) rebuilds a surface at full detail.", 15000
            )
            return
        if self._ensure_cloud_view() is None:
            return
        unit, factor = self._precision_unit(measure)
        values = map_.values(measure) * factor
        better_high = precision.MEASURES[measure][2]
        mask = values <= threshold if better_high else ~(values <= threshold)
        shown = self.viewport.highlight_points(mask, (1.0, 0.1, 0.9, 1.0))
        self.statusBar().showMessage(
            f"{int(mask.sum()):,} points worse than {threshold:g} {unit} ({shown:,} on screen). "
            "Delete removes them; Refine Picked Surface rebuilds a zone at full detail.", 10000
        )

    # ------------------------------------------------------------ clean model

    def _clean_model(self) -> None:
        if self.project is None or self.project.active_chunk is None:
            return
        chunk = self.project.active_chunk
        dense = self._dense_clouds.get(chunk.id)
        if dense is None:
            self._notice("Clean Model", "Build the dense cloud first.")
            return
        asked = self._preset("Clean Model") or self._ask_clean_settings(chunk, dense)
        if asked is None:
            return
        settings = asked
        cloud = dense
        if settings.limited_to_region:
            mask = self.viewport.points_in_region(cloud.xyz)
            if mask is not None:
                cloud = cloud.subset(mask)
            else:
                settings.limited_to_region = False
        # The surfaces already detected on this very cloud save a step.
        found = self._segmentation[1] if self._segmentation is not None and self._segmentation[0] is dense else None
        if found is not None and len(found.labels) != len(cloud):
            found = None
        source = Path(chunk.mesh_path) if chunk.mesh_path and chunk.mesh_status == ReconstructionStatus.BUILT else None
        centers = [pose.center for pose in self._camera_poses.get(chunk.id, [])]
        output_path = self.project.processing_dir / "meshes" / chunk.id / f"{self._version_name('model_clean')}.ply"
        self._run_stage(
            f"Cleaning model for {chunk.name}",
            retopology.clean_model,
            (cloud, output_path, settings, self.viewport.up_in_cloud()),
            self._on_model_cleaned,
            step=("Clean Model", settings, {"start_from": "dense cloud" if settings.rebuild or source is None else "current model"}),
            kwargs={"source_mesh": source, "segmentation": found, "camera_centers": centers or None},
            estimate=("clean_model", retopology.estimate_seconds(len(cloud), settings.rebuild or source is None)),
        )

    def _ask_clean_settings(self, chunk, dense: SparsePointCloud) -> retopology.CleanSettings | None:
        dialog = QDialog(self)
        dialog.setWindowTitle("Clean Model")
        form = QFormLayout(dialog)
        intro = QLabel(
            "Makes a light model the way a modeller would: walls, ground and roofs found in the dense cloud "
            "become flat, with a few large triangles and straight, sharp edges. Relief the cloud confirms "
            "(chips, cracks, steps) keeps its triangles. Vegetation is simplified more."
        )
        intro.setWordWrap(True)
        intro.setMinimumWidth(460)
        form.addRow(intro)

        source_box = QComboBox(dialog)
        source_box.addItem("Rebuild at full detail from the dense cloud (recommended)", True)
        has_mesh = chunk.mesh_status == ReconstructionStatus.BUILT and bool(chunk.mesh_path)
        if has_mesh:
            source_box.addItem(f"Simplify the current model ({chunk.mesh_face_count:,} faces)", False)
        source_box.setToolTip(
            "A full-detail surface keeps small relief that an already-decimated model has lost"
        )
        form.addRow("Start from:", source_box)

        detail_box = QComboBox(dialog)
        unit = chunk.metres_per_unit
        for name, factor in retopology.DETAIL_FACTORS.items():
            detail_box.addItem(f"{name} ({factor:g}× the cloud's noise)", name)
        detail_box.setCurrentIndex(1)
        detail_box.setToolTip(
            "How far the model may move from the measured surface where it is not flat. The cloud's noise "
            "is measured on its flat surfaces" + (", in metres once the scale is known" if unit is None else "")
        )
        form.addRow("Detail:", detail_box)

        flatten_box = QCheckBox("Flatten walls, ground and roofs", dialog)
        flatten_box.setChecked(True)
        edges_box = QCheckBox("Sharp edges and corners where surfaces meet", dialog)
        edges_box.setChecked(True)
        flatten_box.toggled.connect(edges_box.setEnabled)
        vegetation_box = QCheckBox("Simplify vegetation more", dialog)
        vegetation_box.setChecked(True)
        for box in (flatten_box, edges_box, vegetation_box):
            form.addRow(box)

        interpolation_box = QComboBox(dialog)
        interpolation_box.addItems(list(meshing.INTERPOLATION_MODES))
        interpolation_box.setCurrentText("Enabled")
        interpolation_box.setToolTip("For the rebuilt surface: as in Build Model")
        source_box.currentIndexChanged.connect(lambda: interpolation_box.setEnabled(bool(source_box.currentData())))
        form.addRow("Interpolation:", interpolation_box)

        region_box = QCheckBox("Only inside the region box", dialog)
        has_region = self.viewport.points_in_region(np.zeros((1, 3))) is not None
        region_box.setChecked(has_region)
        region_box.setEnabled(has_region)
        form.addRow(region_box)

        in_region: list[int] = []

        def points_used() -> int:
            if not region_box.isChecked():
                return len(dense)
            if not in_region:
                mask = self.viewport.points_in_region(dense.xyz)
                in_region.append(int(mask.sum()) if mask is not None else len(dense))
            return in_region[0]

        live = LiveEstimate("clean_model",
                            lambda: retopology.estimate_seconds(points_used(), bool(source_box.currentData())),
                            form, note=lambda: f"for {points_used():,} points")
        live.per_item(source_box).watch(region_box).update()

        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel, dialog)
        buttons.accepted.connect(dialog.accept)
        buttons.rejected.connect(dialog.reject)
        form.addRow(buttons)
        if dialog.exec() != QDialog.DialogCode.Accepted:
            return None
        return retopology.CleanSettings(
            detail=detail_box.currentData(),
            flatten=flatten_box.isChecked(),
            sharp_edges=edges_box.isChecked() and flatten_box.isChecked(),
            coarse_vegetation=vegetation_box.isChecked(),
            rebuild=bool(source_box.currentData()),
            interpolation=interpolation_box.currentText(),
            limited_to_region=region_box.isChecked(),
        )

    def _on_model_cleaned(self, result: retopology.CleanResult) -> None:
        if self.project is None or self.project.active_chunk is None:
            return
        chunk = self.project.active_chunk
        chunk.mesh_status = ReconstructionStatus.BUILT
        chunk.mesh_path = str(result.mesh_path)
        chunk.mesh_detail_path = str(result.classes_path)
        chunk.mesh_vertex_count = result.vertices_after
        chunk.mesh_face_count = result.faces_after
        # The old texture's UVs belong to the previous mesh.
        chunk.texture_status = ReconstructionStatus.NOT_BUILT
        chunk.texture_dir = None
        self._commit(f"Clean Model ({result.faces_after:,} faces)")
        self._refresh_all()
        self._set_display_mode("solid")
        self.act_wireframe.setChecked(True)
        self.act_show_detail.setChecked(True)

        def length(value: float) -> str:
            if chunk.metres_per_unit:
                return f"{value * chunk.metres_per_unit * 1000:.1f} mm"
            return f"{value:.3g} units"

        share = result.class_share
        parts = [f"{100 * share[name]:.0f}% {name}" for name in retopology.CLASS_NAMES if share.get(name, 0) >= 0.005]
        box = QMessageBox(
            QMessageBox.Icon.Information,
            "Clean Model",
            f"{result.faces_before:,} → {result.faces_after:,} faces "
            f"({100 * result.faces_after / max(result.faces_before, 1):.1f}%), in {format_duration(result.seconds)}.\n\n"
            f"{result.planes} flat surfaces; {result.relief_patches} relief patches kept.\n"
            f"Measured noise {length(result.noise)}; tolerance {length(result.tolerance)}.\n"
            f"Surface before cleaning: {', '.join(parts)}.\n\n"
            "Colour by Detail and Wireframe (W) show what was kept. Undo brings the previous model back.",
            QMessageBox.StandardButton.Ok,
            self,
        )
        box.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        box.setModal(False)
        box.show()

    def _detail_classes(self, chunk) -> np.ndarray | None:
        """The current mesh's Clean Model classes, if it has them."""
        path = getattr(chunk, "mesh_detail_path", None) if chunk is not None else None
        if not path or chunk.mesh_status != ReconstructionStatus.BUILT:
            return None
        cached = getattr(self, "_detail_cache", None)
        if cached is not None and cached[0] == path:
            return cached[1]
        try:
            classes = np.load(path)["classes"]
        except (OSError, KeyError, ValueError):
            return None
        self._detail_cache = (path, classes)
        return classes

    def _toggle_detail_colours(self, checked: bool) -> None:
        if checked:
            self.precision_panel.colour.setChecked(False)
        chunk = self.project.active_chunk if self.project else None
        classes = self._detail_classes(chunk) if checked else None
        self.viewport.set_mesh_colors(retopology.class_colors(classes) if classes is not None else None)
        if classes is not None and self.viewport.display_mode not in ("solid",):
            self._set_display_mode("solid")

    def _build_texture(self) -> None:
        if self.project is None or self.project.active_chunk is None:
            return
        chunk = self.project.active_chunk
        if chunk.mesh_status != ReconstructionStatus.BUILT or not chunk.mesh_path:
            self._notice("Build Texture", "Build the model first.")
            return
        settings = self._preset("Build Texture") or self._ask_texture_settings(chunk)
        if settings is None:
            return
        model_dir, image_dir = Path(chunk.sparse_model_dir or ""), Path(chunk.alignment_image_dir or "")
        # The dense cloud's undistorted photos when there are some;
        # otherwise one shared set per alignment.
        views_dir = Path(chunk.dense_dir) if chunk.dense_dir else Path(chunk.alignment_dir or "") / "texture_views"
        texture_set = chunk.photo_sets.get(chunk.texture_photo_set or "")
        if texture_set is not None:
            try:
                model_dir, image_dir, views_dir = enhance.texture_sources(
                    model_dir, Path(texture_set.directory), Path(chunk.alignment_dir or texture_set.directory)
                    / f"texture_{texture_set.id}")
            except (FileNotFoundError, ValueError) as error:
                self._notice("Build Texture", f"The photos '{texture_set.label}' cannot be used: {error}")
                return
        self._run_stage(
            f"Building texture for {chunk.name}",
            texturing.build_texture,
            (
                chunk,
                Path(chunk.mesh_path),
                model_dir,
                image_dir,
                views_dir,
                self.project.processing_dir / "textures" / chunk.id / self._version_name("texture"),
            ),
            self._on_texture_succeeded,
            step=("Build Texture", settings, None),
            kwargs={"settings": settings},
            estimate=(
                "texture",
                self._texture_model_seconds(
                    chunk, settings.texture_size, settings.texture_count, settings.color_correction
                ),
            ),
        )

    def _texture_pages(self, chunk, texture_size: int, requested: int = 0) -> int:
        photo_set = chunk.photo_sets.get(chunk.alignment_photo_set)
        width, height = estimates.typical_size(chunk)
        if photo_set is not None and photo_set.max_size > 0 and max(width, height) > photo_set.max_size:
            ratio = photo_set.max_size / max(width, height)
            width, height = width * ratio, height * ratio
        return estimates.texture_pages(chunk.camera_count_aligned, width * height / 1e6, texture_size, requested)

    def _texture_model_seconds(
        self, chunk, texture_size: int, requested_pages: int = 0, color_correction: bool = True
    ) -> float:
        return estimates.texture_seconds(
            chunk.camera_count_aligned,
            chunk.mesh_face_count,
            texture_size,
            self._texture_pages(chunk, texture_size, requested_pages),
            color_correction,
        )

    def _ask_texture_settings(self, chunk) -> texturing.TextureSettings | None:
        dialog = QDialog(self)
        dialog.setWindowTitle("Build Texture")
        form = QFormLayout(dialog)
        mapping = QComboBox(dialog)
        mapping.addItem("Generic")
        mapping.setEnabled(False)
        form.addRow("Mapping mode:", mapping)
        blending = QComboBox(dialog)
        blending.addItem("Mosaic (best photo per face, seams levelled)")
        blending.setEnabled(False)
        form.addRow("Blending mode:", blending)
        size_box = QComboBox(dialog)
        for size in texturing.TEXTURE_SIZES:
            size_box.addItem(f"{size} x {size}", size)
        size_box.setCurrentIndex(texturing.TEXTURE_SIZES.index(4096))
        size_box.setToolTip("Bigger keeps more photo detail; 8192 needs ~256 MB of video memory")
        form.addRow("Texture size:", size_box)
        count_box = QComboBox(dialog)
        count_box.addItem("Automatic (keep the photos' full resolution)", 0)
        for count in (1, 2, 4, 8):
            count_box.addItem(str(count), count)
        count_box.setToolTip(
            "How many texture images. More pages keep more photo detail; one page is easiest to "
            "use elsewhere but shrinks the photos to fit."
        )
        form.addRow("Texture count:", count_box)
        color_box = QCheckBox("Even out colours between photos and level seams", dialog)
        color_box.setChecked(True)
        color_box.setToolTip(
            "Fits a brightness/white-balance gain per photo and smooths what is left at each seam, "
            "so the texture looks like one photo instead of a patchwork."
        )
        form.addRow("Colour correction:", color_box)
        photos_box = QComboBox(dialog)
        photos_box.addItem("The alignment's photos", "")
        for photo_set in chunk.photo_sets.values():
            if photo_set.kind == "enhanced":
                photos_box.addItem(photo_set.label, photo_set.id)
        photos_box.setCurrentIndex(max(photos_box.findData(chunk.texture_photo_set or ""), 0))
        photos_box.setToolTip("An enhanced set (Enhance Photos, visual branch) gives the texture its detail; "
                              "the cameras are scaled to match upscaled photos")
        if photos_box.count() > 1:
            form.addRow("Photos:", photos_box)
        def pages_note() -> str:
            pages = self._texture_pages(chunk, int(size_box.currentData()), int(count_box.currentData()))
            return (f"for {chunk.camera_count_aligned} photos, {chunk.mesh_face_count:,} faces, "
                    f"~{pages} page{'s' if pages > 1 else ''}")

        live = LiveEstimate(
            "texture",
            lambda: self._texture_model_seconds(chunk, int(size_box.currentData()), int(count_box.currentData()),
                                                color_box.isChecked()),
            form, note=pages_note,
        )
        live.per_item(size_box, count_box).watch(color_box).update()
        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel, dialog
        )
        buttons.accepted.connect(dialog.accept)
        buttons.rejected.connect(dialog.reject)
        form.addRow(buttons)
        if dialog.exec() != QDialog.DialogCode.Accepted:
            return None
        chunk.texture_photo_set = photos_box.currentData() or None
        return texturing.TextureSettings(
            texture_size=int(size_box.currentData()),
            color_correction=color_box.isChecked(),
            texture_count=int(count_box.currentData()),
        )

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

        has_photos = chunk is not None and chunk.photo_count > 0
        self.act_enhance.setEnabled(has_photos)
        self.act_compare_enhancements.setEnabled(has_photos and sfm.is_available())
        sparse_built = chunk is not None and chunk.sparse_cloud_status == ReconstructionStatus.BUILT
        self.act_extend_alignment.setEnabled(
            sfm.is_available() and sparse_built and bool(chunk.alignment_dir)
            and any(img.alignment_status == AlignmentStatus.PENDING for img in chunk.images.values()))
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

        dense_ready = chunk is not None and chunk.id in self._dense_clouds
        self.act_clean_model.setEnabled(meshing.is_available() and dense_ready)
        try:
            import cv2  # noqa: F401

            vision = True
        except ImportError:
            vision = False
        for action in (self.act_calibrate_lens, self.act_detect_targets, self.act_print_targets,
                       self.act_merge_brackets, self.act_build_panorama, self.act_import_video):
            action.setEnabled(vision and chunk is not None)
            if not vision:
                action.setToolTip("Needs the vision extra: uv sync --extra vision")
        self.act_photometric.setEnabled(chunk is not None)
        from hylomorph.reconstruction import splats as splats_module

        splats_ok, splats_why = splats_module.is_available()
        aligned = chunk is not None and chunk.sparse_cloud_status == ReconstructionStatus.BUILT
        self.act_build_splats.setEnabled(splats_ok and aligned)
        if not splats_ok:
            self.act_build_splats.setToolTip(f"Gaussian splatting {splats_why}")
        self.act_export_splats.setEnabled(chunk is not None and chunk.splats_status == ReconstructionStatus.BUILT
                                          and bool(chunk.splats_path))
        self.act_refine.setEnabled(meshing.is_available() and chunk is not None and bool(chunk.mesh_path)
                                   and chunk.sparse_cloud_status == ReconstructionStatus.BUILT)
        if not meshing.is_available():
            self.act_clean_model.setToolTip("Requires Open3D — install with: pip install hylomorph[mesh]")
        elif not dense_ready:
            self.act_clean_model.setToolTip("Build the dense cloud first")
        else:
            self.act_clean_model.setToolTip(
                "A light model: flat walls, ground and roofs become a few flat triangles with sharp edges; "
                "relief keeps its detail"
            )
        can_analyse = dense_ready and bool(chunk.sparse_model_dir)
        self.act_analyse_precision.setEnabled(can_analyse)
        self.precision_panel.analyse_button.setEnabled(can_analyse)
        self.act_analyse_precision.setToolTip(
            "Which zones are measured well and which poorly: photos per point, pixel size, view angles, noise "
            "and estimated precision" if can_analyse else "Build the dense cloud first"
        )
        has_photos = chunk is not None and chunk.photo_count > 0
        has_masks = has_photos and bool(chunk.masks_dir)
        self.act_import_masks.setEnabled(has_photos)
        for action in (self.act_show_masks, self.act_use_masks, self.act_clear_masks):
            action.setEnabled(has_masks)
        if chunk is not None:
            self.act_use_masks.blockSignals(True)
            self.act_use_masks.setChecked(chunk.masks_enabled)
            self.act_use_masks.blockSignals(False)
        self.act_show_detail.setEnabled(self._detail_classes(chunk) is not None)
        if not self.act_show_detail.isEnabled() and self.act_show_detail.isChecked():
            self.act_show_detail.setChecked(False)

        mesh_built = chunk is not None and chunk.mesh_status == ReconstructionStatus.BUILT and sparse_built
        self.act_build_texture.setEnabled(texturing.is_available() and mesh_built)
        if not texturing.is_available():
            self.act_build_texture.setToolTip("Requires Open3D and pycolmap — pip install hylomorph[mesh,colmap]")
        elif not mesh_built:
            self.act_build_texture.setToolTip("Build Model first")
        else:
            self.act_build_texture.setToolTip("Texture the model from the aligned photos (mosaic)")

        dense_built = chunk is not None and chunk.dense_cloud_status == ReconstructionStatus.BUILT
        self.act_detect_materials.setEnabled(ai.is_available() and dense_built and sparse_built)
        self.materials_panel.detect_button.setEnabled(self.act_detect_materials.isEnabled())
        if not ai.is_available():
            self.act_detect_materials.setToolTip(ai.missing_reason())
        elif not dense_built:
            self.act_detect_materials.setToolTip("Build the dense cloud first")
        else:
            self.act_detect_materials.setToolTip(
                "Recognise metal, wood, sand, plaster, tiles… on the dense cloud from the photos "
                "(DINOv2 + SigLIP 2, on the GPU)"
            )
        has_materials = self._mat_map is not None
        for action in (self.act_show_materials, self.act_paint_material, self.act_reclassify_materials,
                       self.act_build_pbr):
            action.setEnabled(has_materials)
        self.act_export_blender.setEnabled(meshing.is_available() and chunk is not None
                                           and chunk.mesh_status == ReconstructionStatus.BUILT
                                           and bool(chunk.mesh_path))
        self.act_show_pbr.setEnabled(
            chunk is not None and bool(chunk.materials_pbr_dir) and Path(chunk.materials_pbr_dir or "").is_dir()
        )
        has_dense = chunk is not None and chunk.id in self._dense_clouds
        has_mesh = chunk is not None and chunk.mesh_status == ReconstructionStatus.BUILT and bool(chunk.mesh_path)
        self.act_build_dem.setEnabled(has_dense or has_mesh)
        self.act_build_dem.setToolTip(self.act_build_dem.toolTip() if has_dense or has_mesh
                                      else "Build the dense cloud (or a model) first")
        has_dem = self._map_dir(chunk, "dem") is not None
        has_ortho = self._map_dir(chunk, "ortho") is not None
        self.act_build_ortho.setEnabled(chunk is not None and bool(chunk.sparse_model_dir)
                                        and chunk.sparse_cloud_status == ReconstructionStatus.BUILT)
        self.act_show_map.setEnabled(has_dem or has_ortho)
        self.act_export_dem.setEnabled(has_dem)
        self.act_export_ortho.setEnabled(has_ortho)
        self.act_report.setEnabled(self._gcp_model(chunk) is not None)
        self.act_export_points.setEnabled(chunk is not None and (chunk.id in self._dense_clouds
                                                                 or chunk.id in self._sparse_clouds))
        self.act_export_tiles.setEnabled(chunk is not None and chunk.texture_status == ReconstructionStatus.BUILT
                                         and bool(chunk.texture_dir)
                                         and (Path(chunk.texture_dir or "") / "viewport.npz").is_file())
        self.act_optimize.setEnabled(self._gcp_model(chunk) is not None and bool(chunk.markers))
        several = self.project is not None and len(self.project.manifest.chunks) > 1
        self.act_add_chunk.setEnabled(self.project is not None)
        self.act_align_chunks.setEnabled(several)
        self.act_merge_chunks.setEnabled(several)
        self.act_orthomosaics.setEnabled(chunk is not None and bool(self._ortho_entries(chunk)))
        self.act_floor_plan.setEnabled(has_dense or (chunk is not None and bool(chunk.mesh_path)))

        available = self._available_display_modes()
        for mode, action in self.display_actions.items():
            action.setEnabled(mode in available)
        if self.viewport.display_mode not in available and available:
            self._show_best_view()

    # -- batch process ----------------------------------------------------

    def _notice(self, title: str, text: str) -> None:
        """A 'cannot do this yet' message: a dialog, or in a batch a note
        for the report (a batch never waits on a dialog)."""
        if self._batch is not None:
            self._batch["error"] = text
            self.console_panel.append_stage(f"Batch: {title}: {text}")
        else:
            QMessageBox.information(self, title, text)

    def _preset(self, kind: str):
        """The running batch job's settings for this stage, or None."""
        if self._batch is None or self._batch.get("job") is None or self._batch["job"].kind != kind:
            return None
        return self._batch["job"].settings()

    def _batch_process(self) -> None:
        if self.project is None:
            return
        if not self._batch_jobs:
            self._batch_jobs = [batch.BatchJob(kind) for kind in (
                "Align Photos", "Build Dense Cloud", "Build Model", "Build Texture", "Save Project")]
        dialog = BatchDialog(self._batch_jobs, len(self.project.manifest.chunks), self)
        if dialog.exec() != QDialog.DialogCode.Accepted:
            return
        self._batch_jobs = dialog.jobs
        self._start_batch(self._batch_jobs)

    def _start_batch(self, jobs: list[batch.BatchJob], title: str = "Batch Process") -> None:
        chunk_ids = list(self.project.manifest.chunks)
        steps = batch.plan(jobs, chunk_ids, self.project.manifest.active_chunk_id)
        if not steps:
            return
        chunks = self.project.manifest.chunks
        task_list = [self.tasks.add(job.kind, chunks[cid].name if cid in chunks else "", batch=title)
                     for cid, job in steps]
        self._batch = {"title": title, "steps": steps, "index": -1, "results": [], "failed": set(), "running": False,
                       "job": None, "started": time.monotonic(),
                       "home": self.project.manifest.active_chunk_id, "tasks": task_list}
        self.bottom_tabs.setCurrentWidget(self.console_panel)
        self.console_panel.append_stage(f"— {title}: {len(steps)} step(s) —")
        QTimer.singleShot(0, self._batch_next)

    def _batch_next(self) -> None:
        run = self._batch
        if run is None:
            return
        run["index"] += 1
        if run.get("cancelled") or run["index"] >= len(run["steps"]):
            self._batch_finish()
            return
        chunk_id, job = run["steps"][run["index"]]
        manifest = self.project.manifest
        if chunk_id is not None:
            if chunk_id not in manifest.chunks:
                self._batch_record(chunk_id, job, "skipped", "chunk removed")
                QTimer.singleShot(0, self._batch_next)
                return
            if chunk_id in run["failed"]:
                self._batch_record(chunk_id, job, "skipped", "an earlier job failed on this chunk")
                QTimer.singleShot(0, self._batch_next)
                return
            if manifest.active_chunk_id != chunk_id:
                manifest.active_chunk_id = chunk_id
                self._refresh_all()
        run.update(job=job, error=None, chunk=chunk_id, running=True)
        self.tasks.start(run["tasks"][run["index"]])
        if self._graph_editor is not None:
            self._graph_editor.set_running(job.kind)
        self.console_panel.append_stage(f"Batch step {run['index'] + 1}/{len(run['steps'])}: {job.kind}"
                                        + (f" on {manifest.chunks[chunk_id].name}" if chunk_id else ""))
        handlers = {
            "Align Photos": self._align_photos,
            "Build Dense Cloud": self._build_dense_cloud,
            "Build Model": self._build_mesh,
            "Clean Model": self._clean_model,
            "Refine Mesh": self._refine_mesh,
            "Build Texture": self._build_texture,
            "Build Gaussian Splats": self._build_splats,
            "Enhance Photos": self._enhance_photos,
            "Build DEM": self._build_dem,
            "Build Orthomosaic": self._build_orthomosaic,
            "Analyse Precision": self._analyse_precision,
        }
        # Whatever goes wrong in a step is reported, never left hanging.
        try:
            if job.kind in handlers:
                handlers[job.kind]()
                if self._stage_thread is None:  # did not start: a missing prerequisite
                    self._batch_step_done(False)
                return
            ok = True
            if job.kind == "Photo Copy":
                chunk = self.project.active_chunk
                size = int(job.values["max_size"])
                same = [ps for ps in chunk.photo_sets.values() if ps.max_size == size and Path(ps.directory).is_dir()]
                if size > 0 and not same:
                    self._create_photo_copy(size)  # a stage: the batch goes on when it ends
                    if self._stage_thread is not None:
                        return
                    ok = False
                else:
                    chunk.active_photo_set = same[0].id if size > 0 else ORIGINAL_PHOTO_SET
                    self._commit("Choose photos for alignment")
            elif job.kind == "Set Scale":
                self.project.active_chunk.metres_per_unit = float(job.values["metres_per_unit"])
                self.project.active_chunk.scale_source = "Replayed flow"
                self._commit("Set Scale")
                self._refresh_all()
            elif job.kind in ("Export DEM", "Export Orthomosaic"):
                ok = self._batch_export(job)
            elif job.kind == "Export Cameras":
                ok = self._batch_export_cameras(job)
            elif job.kind in self._plugin_names():
                self._run_plugin(job.kind, job.values)
                if self._stage_thread is not None:
                    return
                ok = False
            elif job.kind == "Save Project":
                if self.project.manifest_path is None:
                    run["error"] = "the project has never been saved: use Save Project As first"
                    ok = False
                else:
                    self.project.save()
        except Exception as exc:  # one failed step must not stop the report
            logger.exception("Batch step %s failed", job.kind)
            run["error"] = str(exc) or type(exc).__name__
            ok = False
        if self._stage_thread is None:
            self._batch_step_done(ok)

    def _batch_export(self, job: batch.BatchJob) -> bool:
        chunk = self.project.active_chunk
        kind = "dem" if job.kind == "Export DEM" else "ortho"
        source = self._map_dir(chunk, kind)
        if source is None:
            self._batch["error"] = f"no {'DEM' if kind == 'dem' else 'orthomosaic'} to export"
            return False
        name = f"{chunk.name}_{'dem' if kind == 'dem' else 'orthomosaic'}"
        try:
            folder = Path(job.values["folder"])
            written = (mapping.export_raster(source / "dem.tif", folder, name) if kind == "dem"
                       else mapping.export_orthomosaic(source, folder, name))
        except (OSError, ValueError) as exc:
            self._batch["error"] = str(exc)
            return False
        self.console_panel.append_stage(f"Exported {', '.join(p.name for p in written)}")
        return True

    def _batch_export_cameras(self, job: batch.BatchJob) -> bool:
        from hylomorph.reconstruction import camera_export

        chunk = self.project.active_chunk
        if not chunk.sparse_model_dir or not chunk.alignment_image_dir:
            self._batch["error"] = "not aligned"
            return False
        frame = self._map_frame(chunk)
        transform = np.eye(4)
        transform[:3, :3], transform[:3, 3] = frame.linear, frame.offset
        folder = Path(job.values["folder"] or self.project.processing_dir / "exports") / (
            f"{chunk.name.replace(' ', '_')}_cameras")
        files = camera_export.export_cameras(
            Path(chunk.sparse_model_dir), Path(chunk.alignment_image_dir), folder,
            camera_export.ExportCamerasSettings(undistort=bool(job.values.get("undistort")), transform=transform.tolist(),
                                                metres_per_unit=1.0 if frame.units == "m" else None))
        self.console_panel.append_stage(f"Exported {', '.join(p.name for p in files)} to {folder}")
        return True

    def _batch_step_done(self, ok: bool) -> None:
        run = self._batch
        if run is None or not run.get("running"):
            return
        run["running"] = False
        chunk_id, job = run["chunk"], run["job"]
        if run.get("cancelled"):
            self._batch_record(chunk_id, job, "cancelled", "")
        elif ok:
            self._batch_record(chunk_id, job, "done", "")
        else:
            self._batch_record(chunk_id, job, "failed", run.get("error") or "")
            if chunk_id is not None:
                run["failed"].add(chunk_id)
        run["job"] = None
        QTimer.singleShot(0, self._batch_next)

    def _batch_record(self, chunk_id, job: batch.BatchJob, status: str, note: str) -> None:
        chunk = self.project.manifest.chunks.get(chunk_id) if chunk_id else None
        tasks = self._batch.get("tasks") or []
        if 0 <= self._batch["index"] < len(tasks):
            state = {"done": SUCCESS, "failed": ERROR, "cancelled": STOPPED, "skipped": SKIPPED}.get(status, ERROR)
            self.tasks.finish(tasks[self._batch["index"]], state, note)
        self._batch["results"].append((chunk.name if chunk else "", job.kind, status, note))

    def _batch_finish(self) -> None:
        run, self._batch = self._batch, None
        if run is None:
            return
        if self._graph_editor is not None:
            self._graph_editor.set_running(None)
        for task in run.get("tasks") or []:
            if task.state not in (SUCCESS, ERROR, SKIPPED, STOPPED):
                self.tasks.finish(task, STOPPED, "the batch was stopped")
        home = run.get("home")
        if home in self.project.manifest.chunks and self.project.manifest.active_chunk_id != home:
            self.project.manifest.active_chunk_id = home
            self._refresh_all()
        elapsed = time.monotonic() - run["started"]
        done = sum(1 for r in run["results"] if r[2] == "done")
        lines = []
        for chunk_name, kind, status, note in run["results"]:
            where = f" ({chunk_name})" if chunk_name and len(self.project.manifest.chunks) > 1 else ""
            lines.append(f"{'✓' if status == 'done' else '✗'} {kind}{where}: {status}" + (f" — {note}" if note else ""))
        self.console_panel.append_stage(f"— {run['title']}: {done}/{len(run['results'])} done in "
                                        f"{format_duration(elapsed)} —")
        for line in lines:
            self.console_panel.append_stage(line)
        box = QMessageBox(QMessageBox.Icon.Information if done == len(run["results"]) else QMessageBox.Icon.Warning,
                          run["title"],
                          f"{done} of {len(run['results'])} step(s) done in {format_duration(elapsed)}.",
                          QMessageBox.StandardButton.Ok, self)
        box.setDetailedText("\n".join(lines))
        box.setInformativeText("\n".join(lines[:12]) + ("\n…" if len(lines) > 12 else ""))
        box.setModal(False)
        if not self.headless:
            box.show()
        self._update_action_states()
        self.batch_finished.emit(list(run["results"]))

    # -- processing graph ---------------------------------------------------

    def _running_progress(self) -> float | None:
        task = self.tasks.running()
        return task.progress() if task is not None else None

    def _node_log(self, node, state: dict) -> Path | None:
        """The log of a graph node: its run now, or its last run."""
        running = self.tasks.running()
        if running is not None and running.node == node.kind and running.log is not None:
            return running.log
        step = state.get("step") or {}
        if step.get("log"):
            return Path(step["log"])
        for task in reversed(self.tasks.tasks):
            if task.node == node.kind and task.log is not None:
                return task.log
        return None

    def _show_task_node(self, kind: str) -> None:
        self._show_graph()
        self.graph_editor.select_kind(kind)

    def _script_names(self) -> dict:
        import hylomorph

        return {"window": self, "project": self.project,
                "chunk": self.project.active_chunk if self.project else None,
                "graph": self.graph_editor.graph, "editor": self.graph_editor,
                "compute": self.graph_editor.compute_kinds, "np": np, "hylomorph": hylomorph}

    def _show_graph(self) -> None:
        """Workflow > Processing Graph: the Graph Editor tab of the bottom dock."""
        self._sync_graph()
        self._docks["bottom"].show()
        self._docks["bottom"].raise_()
        self.bottom_tabs.setCurrentWidget(self.graph_editor)

    def _chunk_graph(self, chunk) -> processing_graph.Graph:
        if chunk.graph:
            try:
                return processing_graph.Graph.from_json(chunk.graph)
            except (ValueError, TypeError, KeyError):
                pass
        done = [s for s in chunk.processing_steps if s.get("replayable")]
        return (processing_graph.from_steps(chunk.processing_steps) if done
                else processing_graph.from_template("3D model (textured)"))

    def _sync_graph(self) -> None:
        """The Graph Editor tab shows the active chunk's graph (another chunk, or
        undo changed it)."""
        chunk = self.project.active_chunk if self.project else None
        if chunk is None:
            self.graph_editor.load_graph(processing_graph.Graph())
            self._graph_chunk = None
            return
        if getattr(self, "_graph_chunk", None) == chunk.id and chunk.graph == self.graph_editor.graph.to_json():
            self.graph_editor.refresh()
            return
        graph = self._chunk_graph(chunk)
        if chunk.graph is None:
            chunk.graph = graph.to_json()  # kept from now on (not an edit: no undo step)
        self._graph_chunk = chunk.id
        self.graph_editor.load_graph(graph)

    def _graph_state(self) -> tuple[list, int]:
        project = getattr(self, "project", None)
        chunk = project.active_chunk if project else None
        return (list(chunk.processing_steps), chunk.photo_count) if chunk is not None else ([], 0)

    def _graph_changed(self, data: dict) -> None:
        chunk = self.project.active_chunk if self.project else None
        if chunk is not None:
            chunk.graph = data
            self.project.mark_dirty()

    def _run_graph_jobs(self, jobs: list[batch.BatchJob], title: str) -> None:
        if self._stage_thread is not None or self._batch is not None:
            QMessageBox.information(self, title, "Another stage is already running.")
            return
        self.console_panel.append_stage(f"{title}: " + ", ".join(j.kind for j in jobs))
        self._start_batch(jobs, title)

    # -- processing flow: record, report, replay, compare -------------------

    def _export_flow(self) -> None:
        chunk = self.project.active_chunk if self.project else None
        if chunk is None or chunk.photo_count == 0:
            QMessageBox.information(self, "Export Processing Report", "Import photos first.")
            return
        folder = pick_folder(self, "Folder for the flow file and the report")
        if folder is None:
            return
        self._flow_export_target = Path(folder)
        self._flow_view = self._viewport_jpeg()
        self._run_stage("Fingerprinting the photos", provenance.photo_manifest, (chunk,), self._on_flow_photos)

    def _viewport_jpeg(self) -> bytes | None:
        """The 3D view as it is now, as JPEG bytes, for the report."""
        from PySide6.QtCore import QBuffer, QIODevice

        image = self.viewport.grab().toImage()
        if image.isNull():
            return None
        buffer = QBuffer()
        buffer.open(QIODevice.OpenModeFlag.WriteOnly)
        image.save(buffer, "JPG", 85)
        return bytes(buffer.data())

    def _on_flow_photos(self, photos: list) -> None:
        chunk = self.project.active_chunk
        folder = self._flow_export_target
        stem = re.sub(r"[^A-Za-z0-9_-]+", "_", f"{self.project.name}_{chunk.name}").strip("_") or "flow"
        flow = provenance.build_flow(self.project.name, chunk, photos)
        images: dict[str, bytes] = {}
        if self._flow_view:
            images["3D view"] = self._flow_view
        for kind, name, preview in (("ortho", "Orthomosaic", "ortho_preview.png"), ("dem", "DEM", "dem_preview.png")):
            directory = self._map_dir(chunk, kind)
            data = flow_report.preview_jpeg(directory / preview) if directory else None
            if data:
                images[name] = data
        try:
            folder.mkdir(parents=True, exist_ok=True)
            flow_path = folder / f"{stem}.hylflow"
            provenance.save_flow(flow_path, flow)
            report_path = folder / f"{stem}_report.html"
            report_path.write_text(flow_report.render_report(flow, images, flow_path.name), encoding="utf-8")
        except OSError as exc:
            QMessageBox.warning(self, "Export Processing Report", f"Could not write: {exc}")
            return
        self.console_panel.append_stage(f"Flow: {flow_path}\nReport: {report_path}")
        self._open_file(report_path)
        manual = sum(1 for s in flow["steps"] if not s.get("replayable") and not s.get("input"))
        self.statusBar().showMessage(
            f"Exported {flow_path.name} and {report_path.name} ({len(flow['steps'])} steps"
            + (f", {manual} manual" if manual else "") + ")", 15000)

    def _open_file(self, path: Path) -> None:
        """Open in the system's viewer (Windows' under WSL)."""
        import shutil
        import subprocess

        try:
            if shutil.which("wslview"):
                subprocess.Popen(["wslview", str(path)])
                return
            if shutil.which("explorer.exe") and shutil.which("wslpath"):
                win = subprocess.run(["wslpath", "-w", str(path)], capture_output=True, text=True, check=False)
                subprocess.Popen(["explorer.exe", win.stdout.strip()])
                return
        except OSError:
            pass
        from PySide6.QtCore import QUrl
        from PySide6.QtGui import QDesktopServices

        QDesktopServices.openUrl(QUrl.fromLocalFile(str(path)))

    def _pick_flow_file(self, title: str) -> Path | None:
        from PySide6.QtWidgets import QFileDialog

        path, _ = QFileDialog.getOpenFileName(self, title, "", "Processing flow (*.hylflow);;All files (*)")
        return Path(path) if path else None

    def _replay_flow(self) -> None:
        chunk = self.project.active_chunk if self.project else None
        if chunk is None:
            return
        path = self._pick_flow_file("Replay Processing Flow")
        if path is None:
            return
        try:
            flow = provenance.load_flow(path)
        except (OSError, ValueError) as exc:
            QMessageBox.warning(self, "Replay Processing Flow", f"Could not read the flow: {exc}")
            return
        jobs, manual = provenance.replay_plan(flow)
        if not jobs:
            QMessageBox.information(self, "Replay Processing Flow", "The flow has no steps that can be replayed.")
            return
        listing = "\n".join(f"{n}. {stage}" for n, (stage, _s) in enumerate(jobs, 1))
        text = (f"{len(flow.get('photos', []))} photos, {len(jobs)} step(s) to run with the recorded settings "
                f"and seed:\n\n{listing}")
        if manual:
            text += ("\n\nNot replayable (manual edits, repeat them by hand if needed): "
                     + ", ".join(s.get("stage", "") for s in manual[:10]) + ("…" if len(manual) > 10 else ""))
        if chunk.photo_count == 0:
            text += "\n\nNext, choose the folder with the original photos: they are matched by fingerprint."
        else:
            text += "\n\nThe chunk's photos are checked against the flow's fingerprints first."
        answer = QMessageBox.question(self, "Replay Processing Flow", text,
                                      QMessageBox.StandardButton.Ok | QMessageBox.StandardButton.Cancel)
        if answer != QMessageBox.StandardButton.Ok:
            return
        self._replay = {"flow": flow, "jobs": jobs, "name": path.name}
        if chunk.photo_count == 0:
            folder = pick_folder(self, "Folder with the original photos")
            if folder is None:
                return
            self._run_stage("Fingerprinting the photos", provenance.hash_folder, (Path(folder),),
                            self._on_replay_folder_hashed)
        else:
            self._run_stage("Fingerprinting the photos", provenance.photo_manifest, (chunk,),
                            self._on_replay_chunk_hashed)

    def _on_replay_folder_hashed(self, available: dict) -> None:
        flow = self._replay["flow"]
        found, missing = provenance.match_photos(flow, available)
        if not found:
            QMessageBox.warning(self, "Replay Processing Flow", "None of the flow's photos are in that folder.")
            return
        if missing and not self._replay_accepts_missing(missing, len(flow["photos"])):
            return
        self._import_photo_paths(found)
        self._after_stage = self._replay_run

    def _on_replay_chunk_hashed(self, photos: list) -> None:
        flow = self._replay["flow"]
        have = {p["sha256"]: Path(p["name"]) for p in photos if p.get("sha256")}
        _found, missing = provenance.match_photos(flow, have)
        expected = {p.get("sha256") for p in flow.get("photos", [])}
        extra = sum(1 for p in photos if p.get("sha256") not in expected)
        if extra:
            QMessageBox.warning(self, "Replay Processing Flow",
                                f"The chunk has {extra} photo(s) that are not in the flow: the result would "
                                "differ. Replay into a new project or chunk with only the flow's photos.")
            return
        if missing and not self._replay_accepts_missing(missing, len(flow["photos"])):
            return
        self._after_stage = self._replay_run

    def _replay_accepts_missing(self, missing: list[str], total: int) -> bool:
        names = ", ".join(missing[:8]) + ("…" if len(missing) > 8 else "")
        answer = QMessageBox.question(
            self, "Replay Processing Flow",
            f"{len(missing)} of {total} photos were not found ({names}). Replaying without them will give a "
            "different result. Replay anyway?",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No)
        return answer == QMessageBox.StandardButton.Yes

    def _replay_run(self) -> None:
        replay, self._replay = self._replay, None
        if replay is None:
            return
        jobs = [batch.BatchJob(stage, settings, all_chunks=False) for stage, settings in replay["jobs"]]
        self._start_batch(jobs, f"Replay of {replay['name']}")

    def _compare_flows(self) -> None:
        first = self._pick_flow_file("Compare Flows — first flow (A)")
        if first is None:
            return
        second = self._pick_flow_file("Compare Flows — second flow (B)")
        if second is None:
            return
        try:
            a, b = provenance.load_flow(first), provenance.load_flow(second)
        except (OSError, ValueError) as exc:
            QMessageBox.warning(self, "Compare Flows", f"Could not read the flows: {exc}")
            return
        out = second.with_name(f"compare_{first.stem}_vs_{second.stem}.html")
        try:
            out.write_text(flow_report.render_comparison(a, b, first.name, second.name), encoding="utf-8")
        except OSError as exc:
            QMessageBox.warning(self, "Compare Flows", f"Could not write the comparison: {exc}")
            return
        self._open_file(out)
        self.statusBar().showMessage(f"Comparison written to {out}", 15000)

    # -- maps: DEM and orthomosaic ----------------------------------------

    @staticmethod
    def _map_dir(chunk, kind: str) -> Path | None:
        path = (chunk.dem_path if kind == "dem" else chunk.ortho_path) if chunk is not None else None
        name = "dem.json" if kind == "dem" else "ortho.json"
        return Path(path) if path and (Path(path) / name).is_file() else None

    def _map_frame(self, chunk) -> mapping.MapFrame:
        return mapping.map_frame(chunk, self._camera_poses.get(chunk.id), self.viewport.display_transform())

    def _build_dem(self) -> None:
        chunk = self.project.active_chunk if self.project else None
        if chunk is None:
            return
        dense = self._dense_clouds.get(chunk.id)
        has_mesh = chunk.mesh_status == ReconstructionStatus.BUILT and bool(chunk.mesh_path)
        if dense is None and not has_mesh:
            self._notice("Build DEM", "Build the dense cloud (or a model) first.")
            return
        frame = self._map_frame(chunk)
        corners = self.viewport.region_corners_in_cloud()
        preset = self._preset("Build DEM")
        if preset is not None and preset.source == "Mesh" and not has_mesh:
            preset.source = "Dense cloud"
        if preset is not None and preset.source == "Dense cloud" and dense is None:
            preset.source = "Mesh"
        answer = (preset, False) if preset is not None else maps.ask_dem_settings(
            self, frame, dense is not None, has_mesh, corners is not None, len(dense) if dense is not None else 0)
        if answer is None:
            return
        settings, in_region = answer
        if in_region and corners is not None:
            xy = frame.to_plane(corners)[:, :2]
            settings.bounds = (*xy.min(axis=0), *xy.max(axis=0))
        out_dir = self.project.processing_dir / "maps" / chunk.id / self._version_name("dem")
        xyz = dense.xyz if dense is not None and settings.source == "Dense cloud" else None
        self._run_stage(
            "Build DEM",
            mapping.build_dem,
            (xyz, Path(chunk.mesh_path) if has_mesh else None, frame, out_dir, settings),
            self._on_dem_built,
            step=("Build DEM", settings, {"units": frame.units, "coordinates": frame.crs_name}),
            estimate=("dem", mapping.dem_estimate_seconds(len(dense) if dense is not None else 1_000_000)),
        )

    def _on_dem_built(self, result: mapping.DemResult) -> None:
        chunk = self.project.active_chunk if self.project else None
        if chunk is None:
            return
        chunk.dem_path = str(result.out_dir)
        self._commit("Build DEM")
        self._update_action_states()
        info = result.info
        units = mapping.MapFrame.from_json(info.frame).units
        self.statusBar().showMessage(
            f"DEM: {info.width:,} × {info.height:,} at {info.resolution:g} {units}/pixel, heights "
            f"{info.zmin:.2f}–{info.zmax:.2f} {units}", 15000)
        if self._batch is None:
            self._show_map()

    def _build_orthomosaic(self) -> None:
        chunk = self.project.active_chunk if self.project else None
        if chunk is None or not chunk.sparse_model_dir or chunk.sparse_cloud_status != ReconstructionStatus.BUILT:
            self._notice("Build Orthomosaic", "Align the photos first.")
            return
        dem_dir = self._map_dir(chunk, "dem")
        info = mapping.load_dem(dem_dir)[1] if dem_dir is not None else None
        has_mesh = chunk.mesh_status == ReconstructionStatus.BUILT and bool(chunk.mesh_path)
        has_masks = bool(chunk.masks_dir) and chunk.masks_enabled
        dense = self._dense_clouds.get(chunk.id)
        sparse = self._sparse_clouds.get(chunk.id)
        corners = self.viewport.region_corners_in_cloud()
        has_materials = self._mat_sites is not None and self._mat_map is not None
        frame = self._map_frame(chunk)
        settings = self._preset("Build Orthomosaic")
        if settings is not None:
            # A batch asks for a surface that may not exist: the next best.
            top = settings.view == "Top" and settings.view_axes is None
            available = [s for s, ok in (("DEM", info is not None and top), ("Mesh", has_mesh),
                                         ("Dense cloud", dense is not None), ("Plane", top)) if ok]
            if not available:
                self._notice("Build Orthomosaic", "A side view needs the model or the dense cloud.")
                return
            if settings.surface not in available:
                settings.surface = available[0]
            settings.materials = settings.materials and has_materials
            settings.region = settings.region and corners is not None
        else:
            current = self._current_view_axes(frame)
            settings = maps.ask_ortho_settings(
                self, frame, info, has_mesh, has_masks, has_dense=dense is not None, has_region=corners is not None,
                has_materials=has_materials, current_axes=current,
                estimate=self._ortho_estimator(chunk, frame, info, dense, sparse, corners))
        if settings is None:
            return
        name = settings.name or f"Orthomosaic {mapping.view_title(settings.view)}"
        settings.name = name
        out_dir = self._ortho_folder(chunk, name)
        try:
            estimate = self._ortho_estimator(chunk, frame, info, dense, sparse, corners)(settings).seconds
        except (ValueError, np.linalg.LinAlgError):
            estimate = mapping.ortho_estimate_seconds(100.0, chunk.camera_count_aligned)
        self._run_stage(
            "Build Orthomosaic",
            mapping.orthomosaic,
            (chunk, Path(chunk.sparse_model_dir), out_dir, settings),
            self._on_ortho_built,
            step=("Build Orthomosaic", settings, {"units": frame.units, "coordinates": frame.crs_name}),
            kwargs={"dem_dir": dem_dir, "frame": frame, "mesh_path": Path(chunk.mesh_path) if has_mesh else None,
                    "tie_points": sparse.xyz if sparse is not None else None,
                    "dense_points": dense.xyz if dense is not None else None,
                    "region": corners,
                    "materials": (self._mat_sites, self._mat_map) if settings.materials and has_materials else None},
            estimate=("ortho", estimate),
        )

    def _export_points(self) -> None:
        chunk = self.project.active_chunk if self.project else None
        if chunk is None:
            return
        from hylomorph.reconstruction import standard_export

        sources = [name for name, store in (("Dense cloud", self._dense_clouds), ("Tie points", self._sparse_clouds))
                   if chunk.id in store]
        if not sources:
            return
        frame = self._map_frame(chunk)
        dialog = QDialog(self)
        dialog.setWindowTitle("Export Points")
        form = QFormLayout(dialog)
        source = QComboBox()
        source.addItems(sources)
        form.addRow("Points", source)
        fmt = QComboBox()
        fmt.addItems(standard_export.POINT_FORMATS)
        form.addRow("Format", fmt)
        crs = frame.crs_name + (f" (EPSG:{frame.epsg})" if frame.epsg else "")
        form.addRow("Coordinates", QLabel(crs if frame.units == "m" else f"{crs}, no real size"))
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        buttons.accepted.connect(dialog.accept)
        buttons.rejected.connect(dialog.reject)
        form.addRow(buttons)
        if not dialog.exec():
            return
        folder = pick_folder(self, "Export points to folder")
        if folder is None:
            return
        cloud = (self._dense_clouds if source.currentText() == "Dense cloud" else self._sparse_clouds)[chunk.id]
        kind = "dense" if source.currentText() == "Dense cloud" else "tie_points"
        path = folder / f"{chunk.name}_{kind}{standard_export.SUFFIX[fmt.currentText()]}"
        self._run_stage("Export Points", standard_export.export_points,
                        (cloud.xyz, cloud.rgb, cloud.normals, frame, path, fmt.currentText()),
                        lambda written: self.statusBar().showMessage(f"Exported {written}", 20000))

    def _export_tiles(self) -> None:
        chunk = self.project.active_chunk if self.project else None
        if chunk is None or not chunk.texture_dir:
            return
        from hylomorph.reconstruction import standard_export

        folder = pick_folder(self, "Export 3D Tiles to folder")
        if folder is None:
            return
        out = folder / f"{chunk.name}_3dtiles"
        if out.exists() and any(out.iterdir()):
            answer = QMessageBox.question(self, "Export Tiled Model", f"{out} is not empty. Write into it anyway?")
            if answer != QMessageBox.StandardButton.Yes:
                return
        self._run_stage("Export Tiled Model", standard_export.export_tiles,
                        (Path(chunk.texture_dir), self._map_frame(chunk), None, out), self._on_tiles_exported)

    def _on_tiles_exported(self, result) -> None:
        where = "georeferenced" if result.georeferenced else "local coordinates (no map system)"
        logger.info("3D Tiles: %d tiles, %d levels, %d faces, %s, in %s", result.tiles, result.depth + 1,
                    result.faces, where, result.folder)
        self.statusBar().showMessage(f"3D Tiles written to {result.folder} ({result.tiles} tiles, {where})", 20000)

    def _export_report(self) -> None:
        chunk = self.project.active_chunk if self.project else None
        model = self._gcp_model(chunk)
        if model is None:
            return
        folder = pick_folder(self, "Save the accuracy report in folder")
        if folder is None:
            return
        from hylomorph.core import accuracy
        from hylomorph.ui import accuracy_report

        path = folder / f"{chunk.name}_report.pdf"
        QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        try:
            data = accuracy.gather(self.project.name, chunk, model, self._map_frame(chunk))
            accuracy_report.write_pdf(data, path, f"{chunk.name} — Accuracy Report")
        except (OSError, ValueError, RuntimeError) as exc:
            QMessageBox.warning(self, "Accuracy Report", f"Could not write the report: {exc}")
            return
        finally:
            QApplication.restoreOverrideCursor()
        logger.info("Accuracy report written to %s", path)
        self.statusBar().showMessage(f"Report saved: {path}", 20000)

    # -- chunks ------------------------------------------------------------------

    def _chunk_busy(self, title: str) -> bool:
        if self._stage_thread is not None:
            QMessageBox.information(self, title, "Wait for the running stage to finish.")
            return True
        return False

    # -- video, cameras, brackets, panoramas ---------------------------------

    def _import_video(self, path: Path | None = None) -> None:
        """Keyframes of a video as photos; asks for the video unless given
        (dropped on the window)."""
        chunk = self.project.active_chunk if self.project else None
        if chunk is None:
            return
        from hylomorph.reconstruction import video

        if path is None:
            path = pick_file(self, "Import Video", "Video", tuple(f"*{x}" for x in sorted(video.VIDEO_SUFFIXES)))
        if path is None:
            return
        try:
            info = video.probe(path)
        except Exception as exc:  # noqa: BLE001 — any decoder problem is reported
            QMessageBox.warning(self, "Import Video", f"Could not read {path.name}: {exc}")
            return
        dialog = QDialog(self)
        dialog.setWindowTitle("Import Video")
        form = QFormLayout(dialog)
        form.addRow(QLabel(f"{path.name}: {info.width}×{info.height}, {info.fps:.1f} fps, "
                           f"{info.frames / max(info.fps, 1):.0f} s ({info.frames:,} frames)"))
        frames = QSpinBox(dialog)
        frames.setRange(10, 5000)
        frames.setValue(min(150, max(10, info.frames // 10)))
        frames.setToolTip("At most this many frames: the sharpest of each stretch of the video")
        form.addRow("Frames:", frames)
        focal = QDoubleSpinBox(dialog)
        focal.setRange(0, 400)
        focal.setDecimals(1)
        focal.setSpecialValueText("unknown")
        focal.setSuffix(" mm")
        focal.setToolTip("The lens in 35 mm terms, if known (phones: ~26 mm main camera); written to the frames' "
                         "EXIF so the alignment starts from it")
        form.addRow("Focal (35 mm):", focal)
        size = QSpinBox(dialog)
        size.setRange(-1, 8192)
        size.setValue(-1)
        size.setSpecialValueText("video size")
        form.addRow("Longest side:", size)

        def video_model() -> float:
            return estimates.video_seconds(info.frames, frames.value(),
                                           estimates.scaled_megapixels(info.width, info.height, size.value()))

        LiveEstimate("video", video_model, form).watch(frames, size).update()
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        buttons.accepted.connect(dialog.accept)
        buttons.rejected.connect(dialog.reject)
        form.addRow(buttons)
        if dialog.exec() != QDialog.DialogCode.Accepted:
            return
        settings = video.VideoSettings(max_frames=frames.value(), focal_35mm=focal.value(), max_size=size.value())
        out = self.project.processing_dir / "video" / chunk.id / self._version_name(path.stem.replace(" ", "_"))
        self._run_stage(f"Importing video {path.name}", video.extract_keyframes, (path, out),
                        self._on_video_imported, kwargs={"settings": settings}, estimate=("video", video_model()))

    def _on_video_imported(self, frames: list) -> None:
        self._import_photo_paths([Path(p) for p in frames])
        logger.info("Video frames imported: align them with pair preselection Sequential (frames in order) "
                    "or Vocabulary tree.")

    def _export_cameras(self) -> None:
        chunk = self.project.active_chunk if self.project else None
        if chunk is None or not chunk.sparse_model_dir or not chunk.alignment_image_dir:
            self._notice("Export Cameras", "Align photos first.")
            return
        from hylomorph.reconstruction import camera_export

        dialog = QDialog(self)
        dialog.setWindowTitle("Export Cameras")
        form = QFormLayout(dialog)
        boxes = {}
        notes = {"USD": "cameras.usda — Blender, Houdini, Maya, Nuke, Unreal (cameras, animated camera, tie points)",
                 "Blender": "cameras_blender.py — run in Blender's Scripting tab (photos as backgrounds)",
                 "Nuke": "camera.chan — import on a Camera node (rotation order ZXY)"}
        for name in camera_export.FORMATS:
            box = QCheckBox(f"{name}: {notes[name]}", dialog)
            box.setChecked(True)
            boxes[name] = box
            form.addRow(box)
        undistort = QCheckBox("Also undistort the photos (and write the cameras for them)", dialog)
        undistort.setToolTip("3D programs use pinhole cameras: with the lens distortion removed from the photos, "
                             "a render lines up with them exactly")
        form.addRow(undistort)
        frame = self._map_frame(chunk)
        form.addRow(QLabel("Frame: " + (f"{frame.crs_name}, metres" if frame.units == "m"
                                         else "the alignment's (no real size)")))
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        buttons.accepted.connect(dialog.accept)
        buttons.rejected.connect(dialog.reject)
        form.addRow(buttons)
        if dialog.exec() != QDialog.DialogCode.Accepted:
            return
        folder = pick_folder(self, "Export cameras to folder")
        if folder is None:
            return
        transform = np.eye(4)
        transform[:3, :3] = frame.linear
        transform[:3, 3] = frame.offset
        poses = self._camera_poses.get(chunk.id) or []
        if poses:  # far from the origin (map coordinates): shift next to it, 3D programs lose precision out there
            centre = frame.to_plane(np.array([p.center for p in poses])).mean(axis=0)
            if np.abs(centre).max() > 1e4:
                origin = np.round(centre / 100) * 100
                transform[:3, 3] -= origin
                logger.info("Cameras exported relative to %s (map coordinates minus this origin)", origin.tolist())
        settings = camera_export.ExportCamerasSettings(
            formats=[n for n, b in boxes.items() if b.isChecked()], undistort=undistort.isChecked(),
            transform=transform.tolist(), metres_per_unit=1.0 if frame.units == "m" else None)
        out = folder / f"{chunk.name.replace(' ', '_')}_cameras"
        self._run_stage("Export Cameras", camera_export.export_cameras,
                        (Path(chunk.sparse_model_dir), Path(chunk.alignment_image_dir), out),
                        lambda files: self.statusBar().showMessage(f"Cameras exported to {out}", 20000),
                        kwargs={"settings": settings})

    def _merge_brackets(self) -> None:
        chunk = self.project.active_chunk if self.project else None
        if chunk is None or chunk.photo_count < 2:
            return
        from hylomorph.reconstruction import hdr

        shots = [hdr.Shot(img.path, hdr.exposure_seconds(img.exif.exposure_time),
                          hdr._taken(img.exif.datetime_original)) for img in chunk.images.values()]
        groups = hdr.group_brackets(shots)
        brackets = [g for g in groups if len(g) > 1]
        if not brackets:
            self._notice("Merge Exposure Brackets", "No brackets found: no consecutive photos with different "
                         "exposure times.")
            return
        answer = QMessageBox.question(
            self, "Merge Exposure Brackets",
            f"{len(brackets)} bracket(s) found ({sum(len(g) for g in brackets)} photos), "
            f"{len(groups) - len(brackets)} single photo(s).\n\nFuse each bracket into one photo, in a new chunk?")
        if answer != QMessageBox.StandardButton.Yes:
            return
        out = self.project.processing_dir / "hdr" / chunk.id / self._version_name("brackets")
        name = f"{chunk.name} (merged exposures)"
        self._run_stage("Merging exposure brackets", hdr.merge_brackets, (shots, out),
                        lambda paths: self._new_chunk_with_photos(name, paths))

    def _new_chunk_with_photos(self, name: str, paths: list) -> None:
        from hylomorph.core.chunk import Chunk

        chunk = Chunk(name=name)
        chunk.add_photos([Path(p) for p in paths])
        self.project.manifest.chunks[chunk.id] = chunk
        self.project.manifest.active_chunk_id = chunk.id
        self._commit(f"Add {chunk.name}")
        self._refresh_all()

    def _build_panorama(self) -> None:
        chunk = self.project.active_chunk if self.project else None
        if chunk is None or chunk.photo_count < 2:
            self._notice("Build Panorama", "Add the photos of the panorama first (at least two).")
            return
        from hylomorph.reconstruction import panorama

        dialog = QDialog(self)
        dialog.setWindowTitle("Build Panorama")
        form = QFormLayout(dialog)
        intro = QLabel(f"Stitch the chunk's {chunk.photo_count} photos, taken turning on the spot, into one image.")
        intro.setWordWrap(True)
        form.addRow(intro)
        projection = QComboBox(dialog)
        for name in panorama.PROJECTIONS:
            projection.addItem(name, name)
        projection.setToolTip("Spherical: wide and full-turn panoramas. Cylindrical: a horizontal sweep. "
                              "Plane: a few photos of a flat scene")
        form.addRow("Projection:", projection)
        size = QSpinBox(dialog)
        size.setRange(500, 10000)
        size.setValue(2000)
        size.setToolTip("Photos are scaled to this longest side first (bigger: sharper, slower)")
        form.addRow("Photo size:", size)
        width, height = estimates.typical_size(chunk)

        def panorama_model() -> float:
            return estimates.panorama_seconds(chunk.photo_count, estimates.scaled_megapixels(width, height, size.value()))

        LiveEstimate("panorama", panorama_model, form).watch(size).update()
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        buttons.accepted.connect(dialog.accept)
        buttons.rejected.connect(dialog.reject)
        form.addRow(buttons)
        if dialog.exec() != QDialog.DialogCode.Accepted:
            return
        photos = sorted((img.path for img in chunk.images.values()), key=lambda p: p.name)
        out = self.project.processing_dir / "panoramas" / chunk.id / f"{self._version_name('panorama')}.jpg"
        settings = panorama.PanoramaSettings(projection=projection.currentData(), work_size=size.value())
        self._run_stage("Building panorama", panorama.build_panorama, (photos, out), self._on_panorama_built,
                        kwargs={"settings": settings}, estimate=("panorama", panorama_model()))

    def _on_panorama_built(self, path) -> None:
        from PySide6.QtCore import QUrl
        from PySide6.QtGui import QDesktopServices

        logger.info("Panorama written to %s", path)
        self.statusBar().showMessage(f"Panorama: {path}", 30000)
        if not self.headless:
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(path)))

    def _photometric_stereo(self) -> None:
        chunk = self.project.active_chunk if self.project else None
        if chunk is None or chunk.photo_count < 3:
            self._notice("Photometric Stereo", "Add the photos first: at least three, taken from one spot, each "
                                               "lit from another direction.")
            return
        from hylomorph.reconstruction import photometric_stereo as ps

        dialog = QDialog(self)
        dialog.setWindowTitle("Photometric Stereo")
        form = QFormLayout(dialog)
        intro = QLabel(f"The shape of a surface from the chunk's {chunk.photo_count} photos: the camera still, "
                       "the light moved. Works on matte surfaces; shadows and highlights are left out.")
        intro.setWordWrap(True)
        form.addRow(intro)
        source = QComboBox(dialog)
        source.addItems(["Light file (.lp / .json)", "Chrome sphere in the photos"])
        form.addRow("Light directions:", source)
        light_file = QLineEdit(dialog)
        light_file.setPlaceholderText("photo x y z per line (x right, y up, z towards the camera)")
        browse = QPushButton("Browse…", dialog)
        browse.clicked.connect(lambda: light_file.setText(QFileDialog.getOpenFileName(
            dialog, "Light Directions", "", "Light file (*.lp *.json);;All files (*)")[0] or light_file.text()))
        row = QHBoxLayout()
        row.addWidget(light_file)
        row.addWidget(browse)
        form.addRow("Light file:", row)
        sphere = []
        for label in ("Sphere centre x:", "Sphere centre y:", "Sphere radius:"):
            spin = QDoubleSpinBox(dialog)
            spin.setRange(0, 100000)
            spin.setDecimals(1)
            spin.setSuffix(" px")
            spin.setToolTip("In the photos' own pixels")
            form.addRow(label, spin)
            sphere.append(spin)
        size = QSpinBox(dialog)
        size.setRange(-1, 20000)
        size.setValue(2000)
        size.setSpecialValueText("Original")
        form.addRow("Photo size:", size)
        height = QCheckBox("Height map from the normals", dialog)
        height.setChecked(True)
        form.addRow(height)
        ps_width, ps_height = estimates.typical_size(chunk)

        def photometric_model() -> float:
            return estimates.photometric_seconds(chunk.photo_count, estimates.scaled_megapixels(
                ps_width, ps_height, size.value()), height.isChecked())

        LiveEstimate("photometric", photometric_model, form).watch(size, height).update()

        def switch() -> None:
            by_file = source.currentIndex() == 0
            light_file.setEnabled(by_file)
            browse.setEnabled(by_file)
            for spin in sphere:
                spin.setEnabled(not by_file)

        source.currentIndexChanged.connect(switch)
        switch()
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        buttons.accepted.connect(dialog.accept)
        buttons.rejected.connect(dialog.reject)
        form.addRow(buttons)
        if dialog.exec() != QDialog.DialogCode.Accepted:
            return
        kwargs: dict = {"settings": ps.PhotometricSettings(max_size=size.value(), height_map=height.isChecked())}
        if source.currentIndex() == 0:
            try:
                kwargs["lights"] = ps.read_lights(Path(light_file.text()))
            except (OSError, ValueError) as exc:
                QMessageBox.warning(self, "Photometric Stereo", f"Could not read the light file: {exc}")
                return
        else:
            if sphere[2].value() <= 0:
                QMessageBox.warning(self, "Photometric Stereo", "Give the chrome sphere's centre and radius.")
                return
            kwargs["sphere"] = tuple(spin.value() for spin in sphere)
        photos = [img.path for img in chunk.images.values()]
        out = self.project.processing_dir / "photometric" / chunk.id / self._version_name("photometric")
        self._run_stage("Photometric stereo", ps.photometric_stereo, (photos, out), self._on_photometric_done,
                        kwargs=kwargs, estimate=("photometric", photometric_model()))

    def _on_photometric_done(self, result) -> None:
        from PySide6.QtCore import QUrl
        from PySide6.QtGui import QDesktopServices

        logger.info("Photometric stereo: %d pixels from %d lights, in %s", result.pixels, result.lights,
                    result.normal_map.parent)
        self.statusBar().showMessage(f"Normal map: {result.normal_map}", 30000)
        if not self.headless:
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(result.normal_map.parent)))

    def _calibrate_lens(self) -> None:
        chunk = self.project.active_chunk if self.project else None
        if chunk is None:
            return
        from hylomorph.core.image import Image
        from hylomorph.reconstruction import lens_calibration

        paths = pick_photos(self, "Chessboard photos")
        if not paths:
            return
        dialog = QDialog(self)
        dialog.setWindowTitle("Calibrate Lens")
        form = QFormLayout(dialog)
        intro = QLabel(f"{len(paths)} photo(s) of a printed chessboard, from varied angles, the board covering "
                       "different parts of the frame. Count the inner corners (where four squares meet).")
        intro.setWordWrap(True)
        form.addRow(intro)
        cols, rows = QSpinBox(dialog), QSpinBox(dialog)
        for box, value in ((cols, 9), (rows, 6)):
            box.setRange(3, 40)
            box.setValue(value)
        form.addRow("Inner corners across:", cols)
        form.addRow("Inner corners down:", rows)
        fixed = QCheckBox("Hold the calibration fixed when aligning", dialog)
        fixed.setChecked(True)
        fixed.setToolTip("Unticked: the alignment starts from it and refines it")
        form.addRow(fixed)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        buttons.accepted.connect(dialog.accept)
        buttons.rejected.connect(dialog.reject)
        LiveEstimate("lens_calibration", lambda: estimates.lens_calibration_seconds(len(paths)), form).update()
        form.addRow(buttons)
        if dialog.exec() != QDialog.DialogCode.Accepted:
            return
        try:
            exif = Image.from_file(paths[0], "x").exif
            camera = (exif.camera_make, exif.camera_model)
        except Exception:  # noqa: BLE001 — no EXIF: the calibration applies by image size only
            camera = (None, None)
        hold = fixed.isChecked()

        def done(cal) -> None:
            cal.fixed = hold
            kept = [c for c in chunk.lens_calibrations
                    if not (c.get("camera_model") == cal.camera_model and c.get("width") == cal.width
                            and c.get("height") == cal.height)]
            chunk.lens_calibrations = [*kept, cal.to_json()]
            self._commit("Calibrate Lens")
            logger.info("Lens calibration for %s: focal %.1f px, k1 %.4f, k2 %.4f, %.2f px RMS on %d photos — "
                        "used by the next Align Photos", cal.camera_model or "this camera", cal.params[0],
                        cal.params[4], cal.params[5], cal.rms, cal.photos)
            self.statusBar().showMessage("Lens calibrated: Align Photos will use it", 15000)

        self._run_stage("Calibrating the lens", lens_calibration.calibrate, (paths, (cols.value(), rows.value())),
                        done, kwargs={"camera": camera},
                        estimate=("lens_calibration", estimates.lens_calibration_seconds(len(paths))))

    def _detect_targets(self) -> None:
        chunk = self.project.active_chunk if self.project else None
        if chunk is None or chunk.photo_count == 0:
            return
        from hylomorph.reconstruction import coded_targets

        dialog = QDialog(self)
        dialog.setWindowTitle("Detect Coded Targets")
        form = QFormLayout(dialog)
        family = QComboBox(dialog)
        family.addItems(list(coded_targets.DICTIONARIES))
        form.addRow("Targets:", family)
        size = QDoubleSpinBox(dialog)
        size.setRange(0, 10000)
        size.setDecimals(1)
        size.setSuffix(" mm")
        size.setSpecialValueText("unknown")
        size.setToolTip("Printed size of the black square (edge to edge). With it, and the photos aligned, the "
                        "targets give the model's real size")
        form.addRow("Printed size:", size)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        buttons.accepted.connect(dialog.accept)
        buttons.rejected.connect(dialog.reject)
        LiveEstimate("targets", lambda: estimates.targets_seconds(chunk.photo_count), form,
                     note=lambda: f"for {chunk.photo_count} photos").update()
        form.addRow(buttons)
        if dialog.exec() != QDialog.DialogCode.Accepted:
            return
        photos = {image_id: img.path for image_id, img in chunk.images.items()}
        model_dir = Path(chunk.sparse_model_dir) if chunk.sparse_model_dir else None

        def done(result) -> None:
            found, scale = result
            chunk.markers, added, updated = coded_targets.to_markers(found, chunk.markers)
            text = f"{len(found)} target(s): {added} new marker(s), {updated} updated."
            if scale is not None:
                chunk.metres_per_unit = scale.metres_per_unit
                chunk.scale_source = (f"Coded targets ({scale.targets} targets, {scale.edges} edges, "
                                      f"±{scale.spread * 100:.1f}%)")
                text += f" Scale: 1 unit = {scale.metres_per_unit:.5g} m (±{scale.spread * 100:.1f}%)."
            self._commit("Detect Coded Targets")
            self._refresh_all()
            logger.info(text)
            self.statusBar().showMessage(text, 20000)

        self._run_stage("Detecting coded targets", coded_targets.detect_and_scale,
                        (chunk, photos, family.currentText(), size.value() / 1000, model_dir), done,
                        estimate=("targets", estimates.targets_seconds(len(photos))))

    def _print_targets(self) -> None:
        from hylomorph.reconstruction import coded_targets

        folder = pick_folder(self, "Save targets to folder")
        if folder is None:
            return
        import cv2

        for tag in range(12):
            cv2.imwrite(str(folder / f"apriltag36h11_{tag:02d}.png"), coded_targets.render_tag(tag, size_px=800))
        self.statusBar().showMessage(f"12 AprilTag 36h11 targets (ids 0-11) saved to {folder}", 15000)

    # -- custom nodes and render farm -------------------------------------------

    @staticmethod
    def _plugin_names() -> set[str]:
        from hylomorph.core import plugins

        return set(plugins.PLUGINS)

    def _rebuild_plugins_menu(self) -> None:
        from hylomorph.core import plugins

        menu = self.plugins_menu
        menu.clear()
        for name in sorted(plugins.PLUGINS):
            menu.addAction(name, lambda n=name: self._run_plugin(n, dict(batch.default_values(n))))
        if plugins.PLUGINS:
            menu.addSeparator()
        menu.addAction("Open Plugins Folder", self._open_plugins_folder)
        menu.addAction("Write Example Plugin", self._write_example_plugin)

    def _open_plugins_folder(self) -> None:
        from PySide6.QtCore import QUrl
        from PySide6.QtGui import QDesktopServices

        from hylomorph.core import plugins

        folder = plugins.plugin_dirs()[0]
        folder.mkdir(parents=True, exist_ok=True)
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(folder)))

    def _write_example_plugin(self) -> None:
        from hylomorph.core import plugins

        folder = plugins.plugin_dirs()[0]
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / "thin_dense_cloud.py"
        if not path.exists():
            path.write_text(plugins.EXAMPLE)
        QMessageBox.information(self, "Custom Nodes", f"Example written to {path}.\n\nPlugins are Python files you "
                                "write or trust: they run with your rights. Restart Hylomorph to load it (it then "
                                "appears in Add Node, Batch Process and the command line).")

    def _run_plugin(self, name: str, values: dict) -> None:
        chunk = self.project.active_chunk if self.project else None
        if chunk is None:
            return
        from hylomorph.core import plugins

        context = plugins.PluginContext(
            chunk_name=chunk.name,
            output_dir=self.project.processing_dir / "plugins" / chunk.id / self._version_name(
                "".join(c if c.isalnum() else "_" for c in name).lower()),
            photos={i: img.path for i, img in chunk.images.items()},
            sparse_model_dir=Path(chunk.sparse_model_dir) if chunk.sparse_model_dir else None,
            image_dir=Path(chunk.alignment_image_dir) if chunk.alignment_image_dir else None,
            dense_cloud_path=Path(chunk.dense_cloud_path) if chunk.dense_cloud_path else None,
            mesh_path=Path(chunk.mesh_path) if chunk.mesh_path else None,
            texture_dir=Path(chunk.texture_dir) if chunk.texture_dir else None,
            metres_per_unit=chunk.metres_per_unit,
        )

        def done(result: dict) -> None:
            if "dense_cloud_path" in result:
                chunk.dense_cloud_path = result["dense_cloud_path"]
                chunk.dense_cloud_status = ReconstructionStatus.BUILT
            if "mesh_path" in result:
                chunk.mesh_path = result["mesh_path"]
                chunk.mesh_status = ReconstructionStatus.BUILT
                chunk.texture_status = ReconstructionStatus.NOT_BUILT
                chunk.texture_dir = chunk.mesh_detail_path = None
            self._load_saved_results()
            if chunk.id in self._dense_clouds:
                chunk.dense_point_count = len(self._dense_clouds[chunk.id])
            self._commit(name)
            self._refresh_all()

        self._run_stage(name, plugins.run, (name, context, values), done, step=(name, dict(values), None))

    def _submit_to_farm(self) -> None:
        if self.project is None:
            return
        from hylomorph.core import farm

        if self.project.manifest_path is None:
            self._notice("Render Farm", "Save the project first, on a drive the farm machines can reach.")
            return
        jobs = self._batch_jobs or [batch.BatchJob(kind) for kind in (
            "Align Photos", "Build Dense Cloud", "Build Model", "Build Texture", "Save Project")]
        dialog = QDialog(self)
        dialog.setWindowTitle("Submit Batch to Render Farm")
        form = QFormLayout(dialog)
        intro = QLabel(f"Runs the batch ({', '.join(j.kind for j in jobs if j.enabled)}) on the project "
                       f"{self.project.manifest_path} with the command line on a farm machine: Hylomorph must "
                       "be installed there and the project's folder reachable at the same path. Edit the jobs "
                       "in Batch Process first.")
        intro.setWordWrap(True)
        form.addRow(intro)
        kind = QComboBox(dialog)
        kind.addItems(list(farm.FARMS))
        form.addRow("Farm:", kind)
        name = QLineEdit(f"Hylomorph {self.project.name}", dialog)
        form.addRow("Job name:", name)
        pool = QLineEdit(dialog)
        pool.setPlaceholderText("pool (Deadline) / partition (SLURM), optional")
        form.addRow("Pool:", pool)
        gpus = QSpinBox(dialog)
        gpus.setRange(0, 8)
        gpus.setValue(1)
        form.addRow("GPUs:", gpus)
        exe = QLineEdit(dialog)
        exe.setPlaceholderText(" ".join(farm.executable()))
        exe.setToolTip("The command that starts Hylomorph on the farm machines, if not the same as here")
        form.addRow("Command:", exe)
        submit = QCheckBox("Submit now (deadlinecommand / sbatch on this machine); otherwise only write the files")
        submit.setChecked(True)
        form.addRow(submit)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        buttons.accepted.connect(dialog.accept)
        buttons.rejected.connect(dialog.reject)
        form.addRow(buttons)
        if dialog.exec() != QDialog.DialogCode.Accepted:
            return
        self.project.save()
        settings = farm.FarmSettings(farm=kind.currentText(), name=name.text() or "Hylomorph", pool=pool.text(),
                                     gpus=gpus.value(), executable=exe.text(), submit=submit.isChecked())
        try:
            job = farm.prepare(self.project.manifest_path, jobs, settings)
        except (OSError, subprocess.SubprocessError) as exc:
            QMessageBox.warning(self, "Render Farm", str(exc))
            return
        state = "Submitted." if job.submitted else "Files written (not submitted)."
        for item in jobs:
            self.tasks.add(item.kind, "all chunks" if item.all_chunks else self.project.active_chunk.name,
                           mode="FARM", batch=settings.name,
                           note=(f"submitted to {settings.farm}" if job.submitted else f"written to {job.folder}"))
        QMessageBox.information(self, "Render Farm", f"{state}\n\n{job.output}\n\nFolder: {job.folder}\n"
                                f"Command: {' '.join(job.command)}")

    def _add_chunk(self) -> None:
        if self.project is None or self._chunk_busy("Add Chunk"):
            return
        from hylomorph.core.chunk import Chunk

        taken = {c.name for c in self.project.manifest.chunks.values()}
        n = len(taken) + 1
        while f"Chunk {n}" in taken:
            n += 1
        chunk = Chunk(name=f"Chunk {n}")
        self.project.manifest.chunks[chunk.id] = chunk
        self.project.manifest.active_chunk_id = chunk.id
        self._commit(f"Add {chunk.name}")
        self._refresh_all()

    def _activate_chunk(self, chunk_id: str) -> None:
        if self.project is None or chunk_id == self.project.manifest.active_chunk_id:
            return
        if self._chunk_busy("Chunks") or chunk_id not in self.project.manifest.chunks:
            return
        self.project.manifest.active_chunk_id = chunk_id
        self.project.dirty = True
        self._refresh_all()
        self.statusBar().showMessage(f"Active chunk: {self.project.active_chunk.name}", 5000)

    def _rename_chunk(self, chunk_id: str) -> None:
        chunk = self.project.manifest.chunks.get(chunk_id) if self.project else None
        if chunk is None:
            return
        name, ok = QInputDialog.getText(self, "Rename Chunk", "Name:", text=chunk.name)
        if ok and name.strip() and name.strip() != chunk.name:
            chunk.name = name.strip()
            self._commit(f"Rename chunk to {chunk.name}")
            self._refresh_all()

    def _duplicate_chunk(self, chunk_id: str) -> None:
        chunk = self.project.manifest.chunks.get(chunk_id) if self.project else None
        if chunk is None or self._chunk_busy("Duplicate Chunk"):
            return
        copy = chunk.model_copy(deep=True, update={"id": uuid4().hex[:8], "name": f"{chunk.name} copy"})
        copy.chunk_alignment = None
        self.project.manifest.chunks[copy.id] = copy
        self.project.manifest.active_chunk_id = copy.id
        self._commit(f"Duplicate {chunk.name}")
        self._refresh_all()

    def _remove_chunk(self, chunk_id: str) -> None:
        manifest = self.project.manifest if self.project else None
        chunk = manifest.chunks.get(chunk_id) if manifest else None
        if chunk is None or self._chunk_busy("Remove Chunk"):
            return
        if len(manifest.chunks) == 1:
            QMessageBox.information(self, "Remove Chunk", "A project keeps at least one chunk.")
            return
        answer = QMessageBox.question(self, "Remove Chunk", f"Remove “{chunk.name}” from the project? "
                                      "(Undo brings it back; its files stay until Free Disk Space.)")
        if answer != QMessageBox.StandardButton.Yes:
            return
        manifest.chunks.pop(chunk_id)
        if manifest.active_chunk_id == chunk_id:
            manifest.active_chunk_id = next(iter(manifest.chunks))
        self._commit(f"Remove {chunk.name}")
        self._refresh_all()

    def _chunk_rows(self, note) -> list[tuple[str, str, str, bool]]:
        rows = []
        for chunk in self.project.manifest.chunks.values():
            text, ok = note(chunk)
            rows.append((chunk.id, chunk.name, text, ok))
        return rows

    def _align_chunks(self) -> None:
        if self.project is None or self._chunk_busy("Align Chunks"):
            return
        from hylomorph.core import merge
        from hylomorph.ui import chunks_dialogs

        def note(chunk) -> tuple[str, bool]:
            aligned = self._gcp_model(chunk) is not None
            return (f"{chunk.camera_count_aligned} cameras" if aligned else "not aligned"), aligned

        choice = chunks_dialogs.ask_align_chunks(self, self._chunk_rows(note), self.project.manifest.active_chunk_id)
        if choice is None or not choice["chunks"]:
            return
        chunks = self.project.manifest.chunks
        reference = chunks[choice["reference"]]
        lines, done = [], 0
        QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        try:
            ref_frame = self._map_frame(reference) if choice["method"] == "Georeference" else None
            for chunk_id in choice["chunks"]:
                other = chunks[chunk_id]
                try:
                    if choice["method"] == "Cameras":
                        result = merge.align_by_cameras(reference, other)
                    elif choice["method"] == "Markers":
                        result = merge.align_by_markers(reference, other)
                    else:
                        poses = sfm.load_alignment(Path(other.sparse_model_dir))[1]
                        frame = mapping.map_frame(other, poses, self.viewport.display_transform())
                        result = merge.align_by_georeference(reference, other, ref_frame, frame)
                except (ValueError, OSError, RuntimeError) as exc:
                    lines.append(f"✗ {other.name}: {exc}")
                    continue
                other.chunk_alignment = result.to_json()
                done += 1
                unit = "m" if reference.metres_per_unit else "units"
                rms = result.rms * (reference.metres_per_unit or 1.0)
                lines.append(f"✓ {other.name}: scale {result.scale:.4g}, {result.pairs} pairs, RMS {rms:.3g} {unit}")
        finally:
            QApplication.restoreOverrideCursor()
        reference.chunk_alignment = merge.identity(reference.id, reference.sparse_model_dir).to_json()
        if done:
            self._commit(f"Align Chunks to {reference.name}")
        logger.info("Align Chunks (%s) to %s:\n%s", choice["method"], reference.name, "\n".join(lines))
        QMessageBox.information(self, "Align Chunks", f"Reference: {reference.name}\n\n" + "\n".join(lines))
        self._update_action_states()

    def _merge_chunks(self) -> None:
        if self.project is None or self._chunk_busy("Merge Chunks"):
            return
        from hylomorph.core import merge
        from hylomorph.ui import chunks_dialogs

        chunks = self.project.manifest.chunks

        def current(chunk) -> merge.ChunkAlignment | None:
            data = chunk.chunk_alignment
            if not data or data.get("model_dir") != str(chunk.sparse_model_dir) or not self._gcp_model(chunk):
                return None
            return merge.ChunkAlignment.from_json(data)

        def note(chunk) -> tuple[str, bool]:
            align = current(chunk)
            if align is None:
                return "not aligned (Align Chunks)", False
            if align.reference == chunk.id:
                return "reference", True
            ref = chunks.get(align.reference)
            return f"aligned to {ref.name if ref else '?'} by {align.method.lower()}", ref is not None

        choice = chunks_dialogs.ask_merge_chunks(self, self._chunk_rows(note), "Merged Chunk")
        if choice is None:
            return
        picked = [chunks[i] for i in choice["chunks"]]
        aligns = {c.id: current(c) for c in picked}
        references = {a.reference for a in aligns.values() if a is not None}
        if len(picked) < 2 or len(references) != 1:
            QMessageBox.information(self, "Merge Chunks", "Choose two chunks or more aligned to one reference.")
            return
        ref_id = references.pop()
        if ref_id not in aligns:
            aligns[ref_id] = merge.identity(ref_id, chunks[ref_id].sparse_model_dir)
            picked.insert(0, chunks[ref_id])
        picked.sort(key=lambda c: c.id != ref_id)  # the reference first
        self._run_stage("Merge Chunks", merge.merge,
                        (picked, aligns, self.project.processing_dir, choice["name"], choice["dense"]),
                        self._on_chunks_merged)

    def _on_chunks_merged(self, result) -> None:
        chunk = result.chunk
        self.project.manifest.chunks[chunk.id] = chunk
        self.project.manifest.active_chunk_id = chunk.id
        logger.info("Merged chunk %s: %d photos, %d cameras, %d tie points, %d dense points, %d markers",
                    chunk.name, result.images, result.cameras, result.tie_points, result.dense_points,
                    result.markers)
        self._commit("Merge Chunks")
        self._refresh_all()

    # -- ground control --------------------------------------------------------

    def _gcp_chunk(self):
        return self.project.active_chunk if self.project else None

    @staticmethod
    def _gcp_model(chunk) -> str | None:
        if chunk is None or not chunk.sparse_model_dir or chunk.sparse_cloud_status != ReconstructionStatus.BUILT:
            return None
        return chunk.sparse_model_dir

    def _gcp_cameras(self, chunk) -> gcp.Cameras | None:
        model = self._gcp_model(chunk)
        if model is None:
            return None
        if self._gcp_cameras_cache is None or self._gcp_cameras_cache[0] != model:
            self._gcp_cameras_cache = (model, gcp.Cameras(chunk, model))
        return self._gcp_cameras_cache[1]

    def _markers(self, chunk) -> list[gcp.Marker]:
        return [gcp.Marker.from_json(m) for m in chunk.markers] if chunk is not None else []

    def _sync_markers(self) -> None:
        """Table from the chunk; errors from its fit (recomputed when the
        fit belongs to another alignment or the markers changed)."""
        chunk = self._gcp_chunk()
        markers = self._markers(chunk)
        fit = None
        if chunk is not None and chunk.gcp_fit and chunk.gcp_fit.get("model_dir") == chunk.sparse_model_dir:
            fit = gcp.GcpFit.from_json(chunk.gcp_fit)
            self._gcp_results = {r["id"]: gcp.MarkerResult(**r) for r in fit.results}
        else:
            self._gcp_results = {}
        crs = gcp.crs_label((chunk.marker_crs or {}).get("epsg")) if chunk is not None and chunk.markers else ""
        note = ""
        if chunk is not None and chunk.gcp_fit and fit is None and self._gcp_model(chunk):
            note = "The alignment changed since the last fit: press Update."
        self.markers_panel.set_data(markers, self._gcp_results, fit, crs, self._gcp_model(chunk) is not None, note)
        drawn = []
        for m in markers:
            r = self._gcp_results.get(m.id)
            if r is not None and r.triangulated is not None:
                colour = (0.2, 0.85, 0.45, 1.0) if m.kind == gcp.CONTROL else (0.3, 0.6, 1.0, 1.0)
                drawn.append((np.asarray(r.triangulated), m.label, colour if m.enabled else (0.6, 0.6, 0.6, 1.0)))
        self.viewport.set_markers(drawn)

    def _store_markers(self, chunk, markers: list[gcp.Marker]) -> None:
        chunk.markers = [m.to_json() for m in markers]

    def _update_gcp(self, commit: bool = True, label: str = "Update ground control") -> None:
        chunk = self._gcp_chunk()
        cams = self._gcp_cameras(chunk)
        if chunk is None or cams is None:
            return
        markers = self._markers(chunk)
        located = {m.id: cams.locate(m) for m in markers}
        crs = chunk.marker_crs or {}
        fit, _results = gcp.fit(markers, located, crs.get("epsg"), crs.get("name") or gcp.crs_label(None),
                                chunk.sparse_model_dir)
        chunk.gcp_fit = fit.to_json() if fit is not None else None
        if fit is not None:
            chunk.metres_per_unit = fit.scale
            chunk.scale_source = f"GCP ({fit.control_count} control markers, {fit.control_rmse[3]:.3f} m RMSE)"
            logger.info("Ground control: %d control markers, RMSE %.3f m%s", fit.control_count, fit.control_rmse[3],
                        f"; checkpoints RMSE {fit.check_rmse[3]:.3f} m" if fit.check_rmse else "")
        if commit:
            self._commit(label)
        self._sync_markers()
        self._update_action_states()

    def _import_markers(self) -> None:
        chunk = self._gcp_chunk()
        if chunk is None:
            return
        path = pick_file(self, "Import Markers", "Coordinates", ("*.csv", "*.txt"))
        if path is None:
            return
        try:
            text = path.read_text(encoding="utf-8-sig", errors="replace")
        except OSError as exc:
            QMessageBox.warning(self, "Import Markers", f"Could not read {path}: {exc}")
            return
        rows = gcp.parse_csv(text)
        if not rows:
            QMessageBox.warning(self, "Import Markers", "No rows of label, X, Y, Z found in the file.")
            return
        first = rows[0]
        choice = markers_ui.ask_import(self, len(rows), f"{first[0]}: {first[1]:g}, {first[2]:g}, {first[3]:g}")
        if choice is None:
            return
        epsg = choice["epsg"]
        converted = []
        for label, a, b, c, accuracy in rows:
            if choice["crs"] == "geographic":
                x, y, z, epsg = gcp.geographic_to_utm(a, b, c)
            else:
                x, y, z = a, b, c
            converted.append((label, [x, y, z], accuracy))
        old = chunk.marker_crs or {}
        if chunk.markers and old.get("epsg") != epsg:
            answer = QMessageBox.question(
                self, "Import Markers",
                f"The chunk's markers are in {gcp.crs_label(old.get('epsg'))}; these are in {gcp.crs_label(epsg)}. "
                "Replace all markers' coordinates system (existing coordinates are kept as they are)?")
            if answer != QMessageBox.StandardButton.Yes:
                return
        markers = self._markers(chunk)
        by_label = {m.label: m for m in markers}
        added = updated = 0
        for label, xyz, accuracy in converted:
            if label in by_label:
                by_label[label].position = xyz
                by_label[label].accuracy = accuracy
                updated += 1
            else:
                markers.append(gcp.Marker(uuid4().hex[:10], label, choice["kind"], xyz, accuracy, True, {}))
                added += 1
        self._store_markers(chunk, markers)
        chunk.marker_crs = {"epsg": epsg, "name": gcp.crs_label(epsg)}
        self._commit(f"Import {added + updated} markers")
        self.bottom_tabs.setCurrentWidget(self.markers_panel)
        self._sync_markers()
        guided = " Place them on the photos (guided: where the GPS puts them)." if self._marker_frame(chunk) else ""
        self.statusBar().showMessage(f"Markers: {added} added, {updated} updated.{guided}", 15000)

    def _add_marker(self) -> None:
        chunk = self._gcp_chunk()
        if chunk is None:
            return
        markers = self._markers(chunk)
        taken = {m.label for m in markers}
        n = len(markers) + 1
        while f"point {n}" in taken:
            n += 1
        markers.append(gcp.Marker(uuid4().hex[:10], f"point {n}", gcp.CONTROL, None, None, True, {}))
        self._store_markers(chunk, markers)
        self._commit("Add marker")
        self._sync_markers()
        self.markers_panel.select(markers[-1].id)

    def _remove_markers(self, ids: list[str]) -> None:
        chunk = self._gcp_chunk()
        if chunk is None or not ids:
            return
        self._store_markers(chunk, [m for m in self._markers(chunk) if m.id not in ids])
        if self._gcp_model(chunk):
            self._update_gcp(commit=False)
        self._commit(f"Remove {len(ids)} marker(s)")
        self._sync_markers()

    def _edit_marker(self, marker_id: str, name: str, value) -> None:
        chunk = self._gcp_chunk()
        if chunk is None:
            return
        markers = self._markers(chunk)
        marker = next((m for m in markers if m.id == marker_id), None)
        if marker is None:
            return
        if value == "invalid":
            self._sync_markers()
            return
        if name in ("x", "y", "z"):
            axis = "xyz".index(name)
            if value is None:  # a cleared coordinate: no surveyed position
                marker.position = None
            else:
                position = list(marker.position or [0.0, 0.0, 0.0])
                position[axis] = value
                marker.position = position
        else:
            setattr(marker, name, value)
        self._store_markers(chunk, markers)
        if self._gcp_model(chunk) and name != "label":
            self._update_gcp(commit=False)
        self._commit(f"Edit marker {marker.label}")
        self._sync_markers()

    def _marker_frame(self, chunk) -> mapping.MapFrame | None:
        """A georeferenced frame in the markers' system, to put surveyed
        coordinates in the cloud before any placement (guided placement)."""
        if chunk is None or not self._gcp_model(chunk):
            return None
        frame = self._map_frame(chunk)
        epsg = (chunk.marker_crs or {}).get("epsg")
        if frame.epsg is None or epsg is None or frame.epsg != epsg:
            gcp_frame = mapping.gcp_frame(chunk)
            return gcp_frame
        return frame

    def _predict_marker(self, chunk, marker: gcp.Marker) -> dict[str, tuple[float, float]]:
        cams = self._gcp_cameras(chunk)
        if cams is None:
            return {}
        point, _err = cams.locate(marker)
        if point is None and marker.position is not None:
            frame = self._marker_frame(chunk)
            if frame is not None:
                point = frame.to_cloud(np.asarray([marker.position], dtype=np.float64))[0]
        return cams.suggest(point) if point is not None else {}

    def _place_marker(self, marker_id: str) -> None:
        chunk = self._gcp_chunk()
        if chunk is None or self._gcp_cameras(chunk) is None:
            return
        marker = next((m for m in self._markers(chunk) if m.id == marker_id), None)
        if marker is None:
            return
        changed = []

        def on_change(image_id: str, xy: list[float] | None) -> gcp.Marker:
            markers = self._markers(chunk)
            current = next(m for m in markers if m.id == marker_id)
            if xy is None:
                current.projections.pop(image_id, None)
            else:
                current.projections[image_id] = [float(xy[0]), float(xy[1])]
            self._store_markers(chunk, markers)
            changed.append(image_id)
            self._update_gcp(commit=False)
            return current

        dialog = markers_ui.PlacementDialog(self, marker, markers_ui.photo_list(chunk),
                                            lambda m: self._predict_marker(chunk, m), on_change)
        dialog.exec()
        if changed:
            self._commit(f"Place marker {marker.label}")
            self._sync_markers()

    def _optimize_cameras(self) -> None:
        chunk = self._gcp_chunk()
        if chunk is None or self._gcp_model(chunk) is None:
            return
        self._update_gcp(commit=False)
        if not chunk.gcp_fit:
            QMessageBox.information(self, "Optimize Cameras",
                                    f"Place at least {gcp.MIN_CONTROL} control markers with coordinates on two "
                                    "photos or more each, then try again.")
            return
        fit = gcp.GcpFit.from_json(chunk.gcp_fit)
        out = Path(chunk.alignment_dir or self.project.processing_dir) / f"sparse_{self._version_name('edit_gcp')}"
        self._gcp_before = (fit.control_rmse, fit.check_rmse)
        self._run_stage("Optimize Cameras", gcp.optimize_cameras, (chunk, chunk.sparse_model_dir, out, fit),
                        self._on_cameras_optimized)

    def _on_cameras_optimized(self, result) -> None:
        out, info = result
        chunk = self._gcp_chunk()
        if chunk is None:
            return
        chunk.sparse_model_dir = str(out)
        self._load_saved_results()
        self._update_gcp(commit=False)
        fit = gcp.GcpFit.from_json(chunk.gcp_fit) if chunk.gcp_fit else None
        before = getattr(self, "_gcp_before", (None, None))
        if fit is not None:
            text = f"Control RMSE {before[0][3]:.3f} → {fit.control_rmse[3]:.3f} m"
            if fit.check_rmse and before[1]:
                text += f", checkpoints {before[1][3]:.3f} → {fit.check_rmse[3]:.3f} m"
            logger.info("Optimize Cameras: %s; markers seen %.2f → %.2f px", text,
                        info["marker_error_before_px"], info["marker_error_after_px"])
            self.statusBar().showMessage(f"Cameras optimized. {text}", 20000)
        self._commit("Optimize Cameras")
        self._refresh_all()
        self.bottom_tabs.setCurrentWidget(self.markers_panel)

    def _export_marker_errors(self) -> None:
        chunk = self._gcp_chunk()
        if chunk is None or not chunk.markers:
            return
        folder = pick_folder(self, "Export marker errors to folder")
        if folder is None:
            return
        markers = self._markers(chunk)
        results = [self._gcp_results.get(m.id) or gcp.MarkerResult(m.id, m.label, m.kind, None, None, None, None,
                                                                   len(m.projections)) for m in markers]
        path = gcp.export_errors_csv(results, folder / f"{chunk.name}_markers.csv")
        self.statusBar().showMessage(f"Exported {path}", 15000)

    # -- sections -------------------------------------------------------------------

    def _pick_save_path(self, title: str, name: str, suffix: str) -> Path | None:
        start = str(Path(QSettings().value("sections/last_dir", str(Path.home()))) / name)
        path, _ = QFileDialog.getSaveFileName(self, title, start, f"{suffix.upper()} (*.{suffix})")
        if not path:
            return None
        path = Path(path)
        if path.suffix.lower() != f".{suffix}":
            path = path.with_suffix(f".{suffix}")
        QSettings().setValue("sections/last_dir", str(path.parent))
        return path

    def _show_sections(self) -> None:
        dock = self._docks["sections"]
        first = not dock.isVisible() and not getattr(self, "_sections_shown", False)
        dock.show()
        dock.raise_()
        if first and not dock.isFloating():
            # Room to draw: the whole right column, wide.
            self._sections_shown = True
            self.resizeDocks([dock], [max(720, self.width() // 3)], Qt.Orientation.Horizontal)
            self.resizeDocks([dock], [int(self.height() * 0.7)], Qt.Orientation.Vertical)
        self._refresh_sections(force=True)

    def _sections_visibility(self, visible: bool) -> None:
        if visible:
            self._refresh_sections()
        else:
            self._section_overlay(None)

    def _section_scene(self, chunk):
        """The model and the dense cloud in the map frame, for cutting."""
        from scipy.spatial import cKDTree

        from hylomorph.ui.sections_panel import SectionScene

        frame = self._map_frame(chunk)
        dense = self._dense_clouds.get(chunk.id)
        vertices = faces = points = colours = mesh = keep_points = None
        if chunk.mesh_status == ReconstructionStatus.BUILT and chunk.mesh_path and Path(chunk.mesh_path).is_file():
            mesh = self.viewport._load_mesh(str(chunk.mesh_path))
            if mesh is not None:
                vertices, faces = frame.to_plane(mesh[0]), mesh[1]
        if dense is not None and len(dense.xyz):
            xyz, rgb = np.asarray(dense.xyz), np.asarray(dense.rgb)
            keep_points = np.arange(len(xyz))
            region = self.viewport.points_in_region(xyz)
            if region is not None and region.any():
                keep_points = keep_points[region]
            if len(keep_points) > 4_000_000:
                keep_points = np.sort(np.random.default_rng(0).choice(keep_points, 4_000_000, replace=False))
            xyz, rgb = xyz[keep_points], rgb[keep_points]
            points, colours = frame.to_plane(xyz), rgb
        if vertices is None and points is None:
            return None
        shown = points if points is not None else vertices
        sample = shown[np.random.default_rng(1).choice(len(shown), min(len(shown), 20000), replace=False)]
        spacing = float(np.median(cKDTree(sample).query(sample, k=2)[0][:, 1])) * \
            math.sqrt(len(sample) / max(len(shown), 1)) if len(sample) > 2 else 0.01
        lo, hi = np.percentile(shown, 0.5, axis=0), np.percentile(shown, 99.5, axis=0)
        scene = SectionScene(vertices, faces, points, colours, max(spacing, 1e-6), frame.units,
                             float(np.percentile(shown[:, 2], 1)), lo, hi, chunk.name,
                             self._main_direction(vertices, faces) if vertices is not None else None)
        self._shape_classes(scene, mesh[2] if vertices is not None else None,
                            dense.normals if dense is not None else None, frame, keep_points)
        return scene

    @staticmethod
    def _shape_classes(scene, vertex_colours, cloud_normals, frame, keep_points) -> None:
        """What each face and point is from its shape alone: upright wall,
        flat low floor, high roof, green vegetation."""
        from hylomorph.reconstruction import elements
        from hylomorph.reconstruction import sections as sc

        unit = 1.0 if scene.units == "m" else scene.spacing / 0.02
        shown = scene.points if scene.points is not None else scene.vertices
        ground = elements.ground_heights(shown, 0.5 * unit, 30.0 * unit)
        if scene.vertices is not None:
            tri = scene.vertices[scene.faces]
            centre = tri.mean(axis=1)
            normal = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
            normal /= np.maximum(np.linalg.norm(normal, axis=1), 1e-12)[:, None]
            colour = np.asarray(vertex_colours)[scene.faces].mean(axis=1) if vertex_colours is not None else None
            scene.face_class = sc.geometric_classes(normal, colour, centre[:, 2] - ground(centre), unit)
            vertex_class = np.full(len(scene.vertices), sc.CLASS_INDEX["other"], np.int8)
            vertex_class[scene.faces.ravel()] = np.repeat(scene.face_class, 3)
            scene.vertex_class = vertex_class
        if scene.points is not None:
            normals = None
            if cloud_normals is not None and keep_points is not None:
                normals = np.asarray(cloud_normals)[keep_points] @ np.asarray(frame.linear, np.float64).T
                normals /= np.maximum(np.linalg.norm(normals, axis=1), 1e-12)[:, None]
            scene.point_class = sc.geometric_classes(normals, scene.colours,
                                                     scene.points[:, 2] - ground(scene.points), unit)

    @staticmethod
    def _main_direction(vertices: np.ndarray, faces: np.ndarray) -> float | None:
        """The walls' main direction (degrees from east): the peak of the
        horizontal face normals, folded to 90°, weighted by area."""
        tri = vertices[faces]
        normal = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
        area = np.linalg.norm(normal, axis=1)
        unit = normal / np.maximum(area, 1e-12)[:, None]
        wall = np.abs(unit[:, 2]) < 0.3
        if wall.sum() < 10:
            return None
        angle = np.degrees(np.arctan2(unit[wall, 1], unit[wall, 0])) % 90
        hist, edges = np.histogram(angle, bins=90, range=(0, 90), weights=area[wall])
        smooth = hist + np.roll(hist, 1) + np.roll(hist, -1)
        peak = float(edges[int(np.argmax(smooth))] + 0.5)
        return (peak + 90) % 180 - 90  # the walls run across their normals

    def _refresh_sections(self, force: bool = False) -> None:
        dock = self._docks.get("sections") if hasattr(self, "_docks") else None
        if dock is None or not dock.isVisible():
            return
        chunk = self.project.active_chunk if self.project else None
        if chunk is None:
            self.sections_panel.set_scene(None)
            self._sections_key = None
            return
        dense = self._dense_clouds.get(chunk.id)
        frame = self._map_frame(chunk)
        key = (chunk.id, id(dense), chunk.mesh_path, frame.linear.tobytes(), frame.offset.tobytes())
        if not force and key == self._sections_key:
            return
        QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        try:
            scene = self._section_scene(chunk)
        finally:
            QApplication.restoreOverrideCursor()
        self._sections_key = key
        self._section_frame = frame
        self.sections_panel.classify = None
        self.sections_panel.set_scene(scene, chunk.sections)
        self._apply_elements(chunk)

    def _apply_elements(self, chunk) -> None:
        """Colour the sections by the chunk's building elements, when found
        on the dense cloud in use."""
        from hylomorph.reconstruction import elements

        path = chunk.elements_path
        if not path or not Path(path).is_file() or chunk.elements_cloud_path != chunk.dense_cloud_path:
            self.sections_panel.set_elements(None, "")
            return
        cached = getattr(self, "_elements_cache", None)
        if cached is None or cached[0] != path:
            emap = elements.ElementMap.load(Path(path))
            cached = (path, elements.SectionStyler(emap))
            self._elements_cache = cached
        styler = cached[1]
        panel = self.sections_panel
        scene = panel.scene_data
        if scene is not None and scene.classes_from != "photos":
            # The photos' elements replace the shape's, where a site is near.
            from hylomorph.reconstruction import sections as sc

            QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
            try:
                if scene.vertices is not None:
                    tri = scene.vertices[scene.faces]
                    found = styler.labels_at(tri.mean(axis=1))
                    scene.face_class = np.where(found >= 0, found, scene.face_class).astype(np.int8)
                    vertex_class = scene.vertex_class.copy()
                    vertex_class[scene.faces.ravel()] = np.repeat(scene.face_class, 3)
                    scene.vertex_class = vertex_class
                if scene.points is not None:
                    found = styler.labels_at(scene.points)
                    scene.point_class = np.where(found >= 0, found, scene.point_class).astype(np.int8)
                scene.classes_from = "photos"
                assert sc.CLASS_KEYS == tuple(elements.KEYS)
            finally:
                QApplication.restoreOverrideCursor()

        def classify(cut, section, _source, classes):
            return styler.mark(cut, section, classes)

        panel.set_elements(classify, styler.emap.summary())

    def _detect_elements(self) -> None:
        from hylomorph.reconstruction import elements

        chunk = self.project.active_chunk if self.project else None
        title = "Recognise Elements"
        if chunk is None:
            return
        if not ai.is_available():
            QMessageBox.information(self, title, ai.missing_reason())
            return
        dense = self._dense_clouds.get(chunk.id)
        if dense is None or chunk.dense_cloud_status != ReconstructionStatus.BUILT:
            QMessageBox.information(self, title, "Build the dense cloud first: elements are found on its points.")
            return
        if not chunk.sparse_model_dir or not chunk.alignment_image_dir:
            QMessageBox.information(self, title, "Needs the alignment (Align Photos).")
            return
        reuse = (chunk.materials_features_path and chunk.materials_cloud_path == chunk.dense_cloud_path
                 and Path(chunk.materials_features_path).is_file())
        work = self.project.processing_dir / "elements" / chunk.id / self._version_name("elements")
        self._elements_target = (chunk.id, chunk.dense_cloud_path)
        if not self._ai_models_cached():
            self.console_panel.append_stage(
                "First use: downloading the DINOv2 and SigLIP 2 models (~5 GB, once) — this adds a few minutes.")
        images = chunk.camera_count_aligned or len(chunk.images)
        self._run_stage(
            title,
            elements.detect_elements,
            (dense.xyz, dense.rgb, self._map_frame(chunk), Path(chunk.sparse_model_dir),
             Path(chunk.alignment_image_dir), work),
            self._on_elements_detected,
            kwargs={"features_path": Path(chunk.materials_features_path) if reuse else None},
            estimate=("elements", materials.estimate_seconds(images, cached=bool(reuse)) + 30),
        )

    def _on_elements_detected(self, result) -> None:
        emap, path, features = result
        chunk = self.project.active_chunk if self.project else None
        if chunk is None or (chunk.id, chunk.dense_cloud_path) != getattr(self, "_elements_target", None):
            return
        chunk.elements_path = str(path)
        chunk.elements_cloud_path = chunk.dense_cloud_path
        if not chunk.materials_features_path or chunk.materials_cloud_path != chunk.dense_cloud_path:
            # The same photo features serve Detect Materials later.
            chunk.materials_features_path = str(features)
            chunk.materials_cloud_path = chunk.dense_cloud_path
        self._commit("Recognise Elements")
        self.console_panel.append_stage(f"Elements: {emap.summary()}")
        self._apply_elements(chunk)

    def _sections_edited(self, sections: list) -> None:
        chunk = self.project.active_chunk if self.project else None
        if chunk is None or chunk.sections == sections:
            return
        chunk.sections = sections
        self.project.mark_dirty()

    def _section_overlay(self, shapes) -> None:
        if shapes is None:
            self.viewport.set_plan_overlay([], np.zeros((0, 2, 3)), None, 0.0)
            self.viewport.set_section(None)
            return
        frame = getattr(self, "_section_frame", None)
        if frame is None:
            return
        segments = shapes["segments"]
        self.viewport.set_plan_overlay([], frame.to_cloud(segments.reshape(-1, 3)).reshape(-1, 2, 3),
                                       frame.to_cloud(shapes["quad"]), 1.0)
        if shapes["settled"]:
            if shapes["clip"] is None:
                self.viewport.set_section(None)
            else:
                point, normal = shapes["clip"]
                self.viewport.set_section(frame.to_cloud(point[None])[0],
                                          np.asarray(frame.linear, dtype=np.float64).T @ normal)

    def _current_view_axes(self, frame: mapping.MapFrame) -> np.ndarray | None:
        """The viewport camera's rows (right, up, toward) in the map frame."""
        try:
            opts = self.viewport.gl_view.opts
            rows = mapping.view_axes(float(opts["elevation"]), float(opts["azimuth"]))
            rotation, _t = self.viewport.display_transform()
            return mapping.rows_in_frame(frame, rows @ np.asarray(rotation, dtype=np.float64))
        except (AttributeError, KeyError, ValueError, np.linalg.LinAlgError):
            return None

    def _ortho_estimator(self, chunk, frame, dem_info, dense, sparse, corners):
        """settings -> mapping.OrthoEstimate, from samples of the surfaces
        and the aligned cameras (read once)."""
        rng = np.random.default_rng(0)

        def sample(xyz):
            if xyz is None or len(xyz) == 0:
                return None
            xyz = np.asarray(xyz)
            # the bounds follow the density as the build sees it: keep most points
            return xyz[rng.choice(len(xyz), 3_000_000, replace=False)] if len(xyz) > 3_000_000 else xyz

        samples = {"Dense cloud": sample(dense.xyz) if dense is not None else None,
                   "Plane": sample(sparse.xyz) if sparse is not None else None}
        counts = {"Dense cloud": len(dense.xyz) if dense is not None else 0}
        mesh_cache: dict[str, np.ndarray | None] = {}

        def mesh_vertices():
            if "v" not in mesh_cache:
                mesh_cache["v"] = None
                if chunk.mesh_path and Path(chunk.mesh_path).is_file():
                    import open3d as o3d

                    vertices = np.asarray(o3d.io.read_triangle_mesh(str(chunk.mesh_path)).vertices)
                    counts["Mesh"] = len(vertices)
                    mesh_cache["v"] = sample(vertices)
            return mesh_cache["v"]

        from hylomorph.reconstruction.masks import alignment_names, photo_size

        cameras = []
        names = alignment_names(chunk)
        for pose in self._camera_poses.get(chunk.id) or []:
            image_id = names.get(pose.image_name)
            try:
                width = photo_size(chunk, image_id)[0] if image_id in chunk.images else pose.width
            except OSError:
                width = pose.width
            cameras.append(mapping.EstimateCamera(np.asarray(pose.center, dtype=np.float64),
                                                  np.asarray(pose.world_from_cam, dtype=np.float64),
                                                  pose.width, pose.height, pose.focal, width / max(pose.width, 1)))
        voxel = self._mat_sites.voxel if self._mat_sites is not None else None

        def estimate(settings: mapping.OrthoSettings) -> mapping.OrthoEstimate:
            if settings.surface == "Mesh":
                points = mesh_vertices()
            elif settings.surface == "DEM" and dem_info is not None:
                points = samples["Dense cloud"] if samples["Dense cloud"] is not None else samples["Plane"]
                if points is None:
                    points = sample(frame.to_cloud(np.array([[*dem_info.bounds[:2], dem_info.zmin],
                                                             [*dem_info.bounds[2:], dem_info.zmax]])))
            else:
                points = samples.get(settings.surface)
            if points is None:
                points = samples["Plane"]
            if points is None:
                raise ValueError("No surface to estimate from")
            return mapping.estimate_orthomosaic(points, frame, cameras, settings, corners,
                                                counts.get(settings.surface, len(points)), voxel)

        return estimate

    def _ortho_folder(self, chunk, name: str) -> Path:
        """maps/<chunk>/orthomosaics/<name>, never an existing one."""
        root = self.project.processing_dir / "maps" / chunk.id / "orthomosaics"
        clean = "".join(c if c.isalnum() or c in " -_()" else "_" for c in name).strip() or "Orthomosaic"
        folder, n = root / clean, 2
        while folder.exists():
            folder, n = root / f"{clean} ({n})", n + 1
        return folder

    def _on_ortho_built(self, result: mapping.OrthoResult) -> None:
        chunk = self.project.active_chunk if self.project else None
        if chunk is None:
            return
        info = result.info
        units = mapping.MapFrame.from_json(info.frame).units
        chunk.orthomosaics = [*self._ortho_entries(chunk), self._ortho_entry(result.out_dir, info, units)]
        chunk.ortho_path = str(result.out_dir)
        self._commit(f"Build Orthomosaic ({info.name})")
        self._update_action_states()
        self.statusBar().showMessage(
            f"{info.name}: {info.width:,} × {info.height:,} at {info.resolution:g} {units}/pixel from "
            f"{info.photos_used} photos, {maps.human_bytes(info.bytes)}", 15000)
        if self._orthos_dialog is not None:
            self._orthos_dialog.set_entries(self._ortho_entries(chunk))
        if self._batch is None:
            self._open_orthomosaic(chunk.orthomosaics[-1])

    @staticmethod
    def _ortho_entry(out_dir: Path, info: mapping.OrthoInfo, units: str) -> dict:
        return {"id": uuid4().hex[:8], "name": info.name or "Orthomosaic", "view": info.view, "path": str(out_dir),
                "surface": info.surface, "created": time.strftime("%Y-%m-%d %H:%M"), "format": info.format,
                "resolution": info.resolution, "units": units, "width": info.width, "height": info.height,
                "bytes": info.bytes}

    def _ortho_entries(self, chunk) -> list[dict]:
        """The chunk's orthomosaics; one built before the list existed
        (ortho_path only) shows as a Top view."""
        entries = list(chunk.orthomosaics) if chunk is not None else []
        if chunk is not None and chunk.ortho_path and not any(e["path"] == chunk.ortho_path for e in entries):
            directory = self._map_dir(chunk, "ortho")
            if directory is not None:
                try:
                    info = mapping.load_ortho_info(directory)
                    units = mapping.MapFrame.from_json(info.frame).units
                    entry = self._ortho_entry(directory, info, units)
                    entry["name"] = info.name or "Orthomosaic Top view"
                    entries.insert(0, entry)
                except (OSError, ValueError, TypeError, KeyError):
                    pass
        return entries

    def _show_orthomosaics(self) -> None:
        chunk = self.project.active_chunk if self.project else None
        if chunk is None:
            return
        if self._orthos_dialog is not None:
            self._orthos_dialog.set_entries(self._ortho_entries(chunk))
            self.documents.setCurrentWidget(self._orthos_dialog)
            return
        dialog = maps.OrthomosaicsDialog(
            self, self._ortho_entries(chunk), self._open_orthomosaic, self._export_orthomosaic,
            self._rename_orthomosaic, self._delete_orthomosaic, self._build_orthomosaic,
            lambda entry: self._open_file(Path(entry["path"])), self._technical_drawing)
        dialog.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        dialog.destroyed.connect(lambda *_a: setattr(self, "_orthos_dialog", None))
        self._orthos_dialog = dialog
        self.documents.open(f"orthos:{chunk.id}", dialog, "Orthomosaics")

    def _technical_drawing(self, entry: dict | None = None) -> None:
        """Lines and 45° shadows of an orthomosaic (the one given, the one
        selected in Orthomosaics, else the newest seen from a side)."""
        chunk = self.project.active_chunk if self.project else None
        title = "Technical Drawing"
        if chunk is None:
            return
        if entry is None:
            entries = [e for e in self._ortho_entries(chunk) if Path(e.get("path", "")).is_dir()]
            selected = self._orthos_dialog.selected() if self._orthos_dialog is not None else None
            sides = [e for e in entries if e.get("view", "Top") != "Top"]
            entry = selected or (sides or entries or [None])[-1]
        if entry is None:
            self._notice(title, "Build an orthomosaic first: stand in front of what to draw, then Build "
                                "Orthomosaic… seen from the Current view, on the model.")
            return
        settings = maps.ask_drawing_settings(self, entry.get("name", "the orthomosaic"))
        if settings is None:
            return
        from hylomorph.reconstruction import drawing

        has_mesh = chunk.mesh_status == ReconstructionStatus.BUILT and bool(chunk.mesh_path) and \
            Path(chunk.mesh_path).is_file()
        dense = self._dense_clouds.get(chunk.id)
        out = Path(entry["path"]) / self._version_name("drawing")
        self._drawing_entry = entry
        self._run_stage(
            title, drawing.make_drawing, (Path(entry["path"]), out, settings), self._on_drawing_made,
            kwargs={"mesh_path": Path(chunk.mesh_path) if has_mesh else None,
                    "points": dense.xyz if dense is not None and not has_mesh else None},
            estimate=("drawing", 3.0 + entry.get("width", 2000) * entry.get("height", 2000) * 1.5e-6),
        )

    def _drawing_view(self):
        """The viewport's camera in model coordinates (drawing_studio.ViewSpec)."""
        from hylomorph.reconstruction import drawing_studio as ds

        opts = self.viewport.gl_view.opts
        rotation, translation = (np.asarray(a, dtype=np.float64) for a in self.viewport.display_transform())
        rows = mapping.view_axes(float(opts["elevation"]), float(opts["azimuth"])) @ rotation
        camera = self.viewport.gl_view.cameraPosition()
        eye = rotation.T @ (np.array([camera.x(), camera.y(), camera.z()]) - translation)
        chunk = self.project.active_chunk if self.project else None
        centres = [p.center for p in self._camera_poses.get(chunk.id, [])] if chunk is not None else []
        return ds.ViewSpec(rows, eye, rotation.T @ np.array([0.0, 0.0, 1.0]),
                           np.asarray(centres, dtype=np.float64) if centres else None)

    def _drawing_studio(self, settings=None, studio=None) -> None:
        """Drawing Studio: from the textured model (else the mesh), seen
        square to the façade before the viewport's camera."""
        from hylomorph.reconstruction import drawing_studio as ds

        chunk = self.project.active_chunk if self.project else None
        title = "Drawing Studio"
        if chunk is None:
            return
        texture_dir, mesh = self._studio_sources(chunk)
        if texture_dir is None and mesh is None:
            self._notice(title, "Build a model first (Build Model; Build Texture gives the drawing its photo and "
                                "lets the AI recognise the parts). Then turn the view toward what to draw.")
            return
        view = studio.view if studio is not None else self._drawing_view()
        settings = settings or ds.StudioSettings()
        self._studio_target = studio
        self._run_stage(
            title, ds.open_studio, (texture_dir, mesh, view, settings), self._on_studio_ready,
            kwargs={"model": studio.model if studio is not None else None},
            estimate=("drawing_studio", 12.0 + 25.0 * (settings.long_side / 2400) ** 2),
        )

    @staticmethod
    def _studio_sources(chunk) -> tuple[Path | None, Path | None]:
        """(textured model folder, mesh) a studio draws from."""
        texture_dir = Path(chunk.texture_dir) if chunk.texture_dir else None
        if texture_dir is not None and not (texture_dir / "viewport.npz").is_file():
            texture_dir = None
        mesh = Path(chunk.mesh_path) if chunk.mesh_path and Path(chunk.mesh_path).is_file() else None
        return texture_dir, mesh

    def _studio_page_of(self, studio):
        """The open studio tab showing `studio`."""
        from hylomorph.ui.drawing_studio import DrawingStudio

        for i in range(self.documents.count()):
            page = self.documents.widget(i)
            if isinstance(page, DrawingStudio) and page.studio is studio:
                return page
        return None

    def _on_studio_ready(self, studio) -> None:
        def show() -> None:
            target = self._studio_target
            page = self._studio_page_of(target) if target is not None else None
            if page is not None:  # drawn again from another view: the same studio, its tab
                page.set_studio(studio)
                self.documents.setCurrentWidget(page)
                return
            chunk = self.project.active_chunk
            out = Path(chunk.alignment_dir or self.project.processing_dir) / "drawings" / self._version_name("studio")
            entry = self._keep_drawing("studio", "Drawing Studio", out)
            self._show_studio(studio, out, entry["name"])

        self._after_stage = show

    def _show_studio(self, studio, folder: Path, name: str, look=None) -> None:
        from hylomorph.ui.drawing_studio import DrawingStudio

        chunk = self.project.active_chunk
        page = DrawingStudio(self, studio, chunk.name, lambda s, st: self._drawing_studio(s, st), folder,
                             self._open_file, self._find_studio_shapes, open_tab=self.documents.open, look=look)
        page.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        self.documents.open(f"studio:{folder}", page, name, str(folder))

    def _find_studio_shapes(self, studio) -> None:
        """Closed shapes of the studio's view (SAM 2), shown when found."""
        from hylomorph.reconstruction import drawing_studio as ds

        def done(shapes) -> None:
            def show() -> None:
                page = self._studio_page_of(studio)
                if page is not None:
                    page.set_shapes(shapes)
                    self.documents.setCurrentWidget(page)

            self._after_stage = show

        cam = studio.layers.render.camera
        self._run_stage("Finding the shapes", ds.find_studio_shapes, (studio,), done,
                        estimate=("studio_shapes", 90.0 + 220.0 * cam.width * cam.height / 2400 ** 2))

    def _on_drawing_made(self, result) -> None:
        entry = getattr(self, "_drawing_entry", None) or {}
        logger.info("Technical drawing: %s × %s px, depth from the %s, in %s", result.width, result.height,
                    result.counts.get("depth_from"), result.out_dir)
        name = f"Drawing of {entry.get('name', 'the orthomosaic')}"
        self._keep_drawing("drawing", name, Path(result.out_dir), entry.get("id"))
        self._after_stage = lambda: self._show_drawing(result.out_dir, name)

    def _show_drawing(self, folder: Path, title: str) -> None:
        if self.documents.focus(f"drawing:{folder}") is not None:
            return
        viewer = maps.DrawingViewer(self, folder, title, self._open_file)
        viewer.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        self.documents.open(f"drawing:{folder}", viewer, title, str(folder))

    # ------------------------------------------------------------ drawings kept

    def _keep_drawing(self, kind: str, name: str, folder: Path, source: str | None = None) -> dict:
        """Record a drawing in the active chunk (shown in the workspace)."""
        import uuid

        chunk = self.project.active_chunk
        for e in chunk.drawings:
            if e["path"] == str(folder):
                return e
        taken = {e["name"] for e in chunk.drawings}
        base, k = name, 2
        while name in taken:
            name, k = f"{base} ({k})", k + 1
        entry = {"id": uuid.uuid4().hex[:8], "kind": kind, "name": name, "path": str(folder),
                 "created": time.strftime("%Y-%m-%dT%H:%M:%S"), "source": source}
        chunk.drawings = [*chunk.drawings, entry]
        self._commit(f"Keep {name}")
        self.workspace_panel.refresh(self.project)
        return entry

    def _drawing_entry_of(self, chunk, drawing_id: str) -> dict | None:
        return next((e for e in chunk.drawings if e["id"] == drawing_id), None)

    def _open_kept_drawing(self, chunk_id: str, drawing_id: str) -> None:
        chunk = self.project.manifest.chunks.get(chunk_id) if self.project else None
        entry = self._drawing_entry_of(chunk, drawing_id) if chunk is not None else None
        if entry is None:
            return
        folder = Path(entry["path"])
        if entry["kind"] == "drawing":
            if not folder.is_dir():
                QMessageBox.warning(self, entry["name"], f"Its files are gone: {folder}")
                return
            self._show_drawing(folder, entry["name"])
            return
        if self.documents.focus(f"studio:{folder}") is not None:
            return
        from hylomorph.reconstruction import studio_session

        if not studio_session.exists(folder):
            QMessageBox.warning(self, entry["name"], f"Its saved session is gone: {folder}")
            return
        if chunk.id != self.project.manifest.active_chunk_id:
            self._activate_chunk(chunk.id)
        texture_dir, mesh = self._studio_sources(chunk)
        self._studio_target = None
        self._studio_reopen = entry
        self._run_stage(f"Opening {entry['name']}", studio_session.open_saved, (folder, texture_dir, mesh),
                        self._on_saved_studio_ready, estimate=("studio_open", 8.0))

    def _on_saved_studio_ready(self, result) -> None:
        studio, look = result
        entry = self._studio_reopen
        self._after_stage = lambda: self._show_studio(studio, Path(entry["path"]), entry["name"], look)

    def _rename_kept_drawing(self, chunk_id: str, drawing_id: str) -> None:
        chunk = self.project.manifest.chunks.get(chunk_id) if self.project else None
        entry = self._drawing_entry_of(chunk, drawing_id) if chunk is not None else None
        if entry is None:
            return
        name, ok = QInputDialog.getText(self, "Rename", "Name:", text=entry["name"])
        name = name.strip()
        if not ok or not name or name == entry["name"]:
            return
        chunk.drawings = [dict(e, name=name) if e["id"] == drawing_id else e for e in chunk.drawings]
        self._commit(f"Rename {entry['name']} to {name}")
        self.workspace_panel.refresh(self.project)
        key = ("studio:" if entry["kind"] == "studio" else "drawing:") + entry["path"]
        page = self.documents.find(key)
        if page is not None:
            self.documents.retitle(page, name)

    def _remove_kept_drawing(self, chunk_id: str, drawing_id: str) -> None:
        chunk = self.project.manifest.chunks.get(chunk_id) if self.project else None
        entry = self._drawing_entry_of(chunk, drawing_id) if chunk is not None else None
        if entry is None:
            return
        answer = QMessageBox.question(self, "Remove drawing",
                                      f"Remove “{entry['name']}” from the chunk? (Undo brings it back.)")
        if answer != QMessageBox.StandardButton.Yes:
            return
        key = ("studio:" if entry["kind"] == "studio" else "drawing:") + entry["path"]
        page = self.documents.find(key)
        if page is not None:
            self.documents.close_tab(self.documents.indexOf(page))
        chunk.drawings = [e for e in chunk.drawings if e["id"] != drawing_id]
        self._commit(f"Remove {entry['name']}")
        self.workspace_panel.refresh(self.project)

    def _open_document(self, chunk_id: str, kind: str, ident: str) -> None:
        """A document of a chunk, from the workspace, in a tab."""
        if self.project is None or chunk_id not in self.project.manifest.chunks:
            return
        if kind in ("studio", "drawing"):
            self._open_kept_drawing(chunk_id, ident)
            return
        if chunk_id != self.project.manifest.active_chunk_id:
            self._activate_chunk(chunk_id)
        if kind == "ortho":
            self._open_kept_ortho(chunk_id, ident)
        elif kind == "orthos":
            self._show_orthomosaics()
        elif kind == "map":
            self._show_map()

    def _open_kept_ortho(self, chunk_id: str, ortho_id: str) -> None:
        chunk = self.project.manifest.chunks.get(chunk_id) if self.project else None
        if chunk is None:
            return
        if chunk.id != self.project.manifest.active_chunk_id:
            self._activate_chunk(chunk.id)
        entry = next((e for e in self._ortho_entries(chunk) if e["id"] == ortho_id), None)
        if entry is not None:
            self._open_orthomosaic(entry)

    def _open_orthomosaic(self, entry: dict) -> None:
        path = Path(entry["path"])
        if not (path / "ortho.json").is_file():
            QMessageBox.warning(self, "Orthomosaic", "Its files are gone (freed from disk?).")
            return
        chunk = self.project.active_chunk if self.project else None
        dem_dir = self._map_dir(chunk, "dem") if entry.get("view", "Top") == "Top" else None
        if self.documents.focus(f"ortho:{path}") is not None:
            return
        viewer = maps.MapViewer(self, dem_dir, path, pick_folder, chunk.name if chunk else "map")
        viewer.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        viewer.open_tab = self.documents.open
        self.documents.open(f"ortho:{path}", viewer, entry.get("name", "Orthomosaic"), str(path))

    def _export_orthomosaic(self, entry: dict) -> None:
        chunk = self.project.active_chunk if self.project else None
        path = Path(entry["path"])
        if chunk is None or not (path / "ortho.json").is_file():
            return
        folder = pick_folder(self, "Export to folder")
        if folder is None:
            return
        name = "".join(c if c.isalnum() or c in "-_" else "_" for c in f"{chunk.name}_{entry['name']}")
        try:
            written = mapping.export_orthomosaic(path, folder, name)
        except (OSError, ValueError) as exc:
            QMessageBox.warning(self, "Export", f"Could not export: {exc}")
            return
        self.statusBar().showMessage(f"Exported {', '.join(p.name for p in written)} to {folder}", 15000)

    def _rename_orthomosaic(self, entry: dict, name: str) -> None:
        chunk = self.project.active_chunk if self.project else None
        if chunk is None:
            return
        chunk.orthomosaics = [dict(e, name=name) if e["id"] == entry["id"] else e for e in self._ortho_entries(chunk)]
        self._commit(f"Rename orthomosaic to {name}")
        self.workspace_panel.refresh(self.project)
        if self._orthos_dialog is not None:
            self._orthos_dialog.set_entries(self._ortho_entries(chunk))

    def _delete_orthomosaic(self, entry: dict) -> None:
        chunk = self.project.active_chunk if self.project else None
        if chunk is None:
            return
        answer = QMessageBox.question(self, "Delete orthomosaic",
                                      f"Delete “{entry['name']}” from the chunk? (Undo brings it back.)")
        if answer != QMessageBox.StandardButton.Yes:
            return
        rest = [e for e in self._ortho_entries(chunk) if e["id"] != entry["id"]]
        chunk.orthomosaics = rest
        if chunk.ortho_path == entry["path"]:
            chunk.ortho_path = rest[-1]["path"] if rest else None
        self._commit(f"Delete orthomosaic {entry['name']}")
        self.workspace_panel.refresh(self.project)
        page = self.documents.find(f"ortho:{entry['path']}")
        if page is not None:
            self.documents.close_tab(self.documents.indexOf(page))
        self._update_action_states()
        if self._orthos_dialog is not None:
            self._orthos_dialog.set_entries(self._ortho_entries(chunk))

    def _show_map(self) -> None:
        chunk = self.project.active_chunk if self.project else None
        dem_dir, ortho_dir = self._map_dir(chunk, "dem"), self._map_dir(chunk, "ortho")
        if dem_dir is None and ortho_dir is None:
            QMessageBox.information(self, "Map", "Build a DEM (Workflow > Build DEM) first.")
            return
        if self.documents.focus(f"map:{chunk.id}") is not None:
            return
        viewer = maps.MapViewer(self, dem_dir, ortho_dir, pick_folder, chunk.name)
        viewer.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        viewer.open_tab = self.documents.open
        self.documents.open(f"map:{chunk.id}", viewer, "Map (DEM)")

    def _export_map(self, kind: str) -> None:
        chunk = self.project.active_chunk if self.project else None
        source = self._map_dir(chunk, kind)
        if source is None:
            return
        folder = pick_folder(self, "Export to folder")
        if folder is None:
            return
        name = f"{chunk.name}_{'dem' if kind == 'dem' else 'orthomosaic'}"
        try:
            written = (mapping.export_raster(source / "dem.tif", folder, name) if kind == "dem"
                       else mapping.export_orthomosaic(source, folder, name))
        except (OSError, ValueError) as exc:
            QMessageBox.warning(self, "Export", f"Could not export: {exc}")
            return
        self.statusBar().showMessage(f"Exported {', '.join(p.name for p in written)} to {folder}", 15000)

    def _open_repository(self) -> None:
        from PySide6.QtCore import QUrl
        from PySide6.QtGui import QDesktopServices

        QDesktopServices.openUrl(QUrl(REPOSITORY_URL))

    def _show_about(self) -> None:
        from PySide6.QtWidgets import QDialog, QDialogButtonBox

        from hylomorph.ui import theme
        from hylomorph.ui.branding import logo_pixmap

        dialog = QDialog(self)
        dialog.setWindowTitle("About Hylomorph")
        logo = QLabel()
        logo.setPixmap(logo_pixmap(360, dark=theme.current == "Dark", ratio=self.devicePixelRatioF()))
        logo.setAlignment(Qt.AlignmentFlag.AlignCenter)
        accent = theme.COLORS["accent"]
        text = QLabel(
            f"<p><b>Hylomorph Studio</b> {__version__}{' (beta)' if 'b' in __version__ else ''}"
            f" &nbsp;·&nbsp; <i>Beyond Geometry</i></p>"
            "<p>Open-source photogrammetry, semantic reconstruction and material intelligence.</p>"
            f"<p>By {AUTHOR}<br>"
            f'<a style="color: {accent};" href="{REPOSITORY_URL}">{REPOSITORY_URL}</a></p>'
        )
        text.setTextFormat(Qt.TextFormat.RichText)
        text.setOpenExternalLinks(True)
        text.setWordWrap(True)
        text.setAlignment(Qt.AlignmentFlag.AlignCenter)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok)
        buttons.accepted.connect(dialog.accept)
        layout = QVBoxLayout(dialog)
        layout.setContentsMargins(28, 24, 28, 16)
        layout.setSpacing(16)
        layout.addWidget(logo)
        layout.addWidget(text)
        layout.addWidget(buttons)
        dialog.setFixedWidth(440)
        dialog.exec()

    def _on_region_changed(self, region: tuple[list[float], list[float]] | None) -> None:
        """Persist a region (center, size) edited inside the viewport (drag
        or first-time fit). Deliberately no _refresh_all: the viewport has
        already redrawn, and this can fire from within its own refresh."""
        if self.project is None or self.project.active_chunk is None:
            return
        chunk = self.project.active_chunk
        chunk.region_center, chunk.region_size = region if region is not None else (None, None)
        if region is not None:
            chunk.region_removed = False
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

    # -- clean floating points ------------------------------------------------

    def _clean_floating_points(self) -> None:
        if self.project is None or self.project.active_chunk is None:
            return
        chunk = self.project.active_chunk
        if self.viewport.displayed_cloud_kind is None:  # a mesh is shown: clean the cloud under it
            for mode in ("dense_cloud", "tie_points"):
                if mode in self._available_display_modes():
                    self._set_display_mode(mode)
                    break
        kind = self.viewport.displayed_cloud_kind
        cloud = (self._dense_clouds if kind == "dense" else self._sparse_clouds).get(chunk.id) if kind else None
        if cloud is None or len(cloud) == 0:
            QMessageBox.information(self, "Clean Floating Points", "Build a point cloud first (Align Photos).")
            return
        preset = self._ask_clean_preset(kind, len(cloud))
        if preset is None:
            return
        self._clean_target = (kind, len(cloud))
        self._run_stage(
            "Clean Floating Points",
            cleaning.find_floating_points,
            (cloud.xyz, preset),
            self._on_floating_found,
            estimate=("clean", cleaning.estimate_seconds(len(cloud))),
        )

    def _ask_clean_preset(self, kind: str, points: int) -> str | None:
        dialog = QDialog(self)
        dialog.setWindowTitle("Clean Floating Points")
        form = QFormLayout(dialog)
        name = "dense cloud" if kind == "dense" else "tie points"
        form.addRow(QLabel(f"Cleans the <b>{name}</b> ({points:,} points). The points found are shown "
                           "in red before anything is deleted, and deleting can be undone."))
        level = QComboBox(dialog)
        for preset in cleaning.CLEAN_PRESETS.values():
            level.addItem(preset.name, preset.name)
        level.setCurrentText(cleaning.DEFAULT_CLEAN)
        form.addRow("Strength:", level)
        info = QLabel(dialog)
        info.setWordWrap(True)
        level.currentIndexChanged.connect(
            lambda: info.setText(cleaning.CLEAN_PRESETS[level.currentData()].description)
        )
        info.setText(cleaning.CLEAN_PRESETS[cleaning.DEFAULT_CLEAN].description)
        form.addRow("", info)
        seconds = cleaning.estimate_seconds(points) * stage_factor("clean")
        form.addRow("Estimated time:", QLabel(f"<b>{format_duration(seconds)}</b>"))
        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel, dialog
        )
        buttons.button(QDialogButtonBox.StandardButton.Ok).setText("Find Points")
        buttons.accepted.connect(dialog.accept)
        buttons.rejected.connect(dialog.reject)
        form.addRow(buttons)
        if dialog.exec() != QDialog.DialogCode.Accepted:
            return None
        return str(level.currentData())

    def _on_floating_found(self, result: cleaning.CleanResult) -> None:
        # Ask only once the progress dialog has closed.
        self._after_stage = lambda: self._confirm_clean(result)

    def _confirm_clean(self, result: cleaning.CleanResult) -> None:
        chunk = self.project.active_chunk if self.project else None
        kind = self.viewport.displayed_cloud_kind
        cloud = (self._dense_clouds if kind == "dense" else self._sparse_clouds).get(chunk.id) if chunk and kind else None
        if cloud is None or self._clean_target != (kind, len(cloud)) or len(result.mask) != len(cloud):
            return  # the cloud changed meanwhile
        if result.count == 0:
            QMessageBox.information(self, "Clean Floating Points", "No floating points found.")
            return
        shown = self.viewport.highlight_points(result.mask)
        hidden = result.count - shown
        box = QMessageBox(self)
        box.setWindowTitle("Clean Floating Points")
        box.setIcon(QMessageBox.Icon.Question)
        box.setText(f"<b>{result.count:,} floating points</b> ({result.count / len(cloud):.1%}) found, shown in red.")
        box.setInformativeText(
            f"{result.stray:,} stray points and {result.in_blobs:,} points in {result.blobs:,} small detached "
            "blobs." + (f" {hidden:,} of them are outside the region and not drawn." if hidden > 0 else "")
            + "\n\nDelete them? (Edit → Undo brings them back.)"
        )
        delete = box.addButton("Delete", QMessageBox.ButtonRole.DestructiveRole)
        box.addButton("Keep", QMessageBox.ButtonRole.RejectRole)
        box.setModal(False)  # the view stays usable to look at the red points
        box.setWindowModality(Qt.WindowModality.NonModal)

        box.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)

        def done(button) -> None:
            current = (self._dense_clouds if kind == "dense" else self._sparse_clouds).get(chunk.id)
            if box.clickedButton() is delete and current is cloud:
                self._delete_points(np.flatnonzero(result.mask).tolist())
            else:
                self.viewport.highlight_points(None)

        box.buttonClicked.connect(done)
        box.show()

    # -- surfaces -------------------------------------------------------------

    def _displayed_cloud(self):
        chunk = self.project.active_chunk if self.project else None
        kind = self.viewport.displayed_cloud_kind
        if chunk is None or kind is None:
            return None
        return (self._dense_clouds if kind == "dense" else self._sparse_clouds).get(chunk.id)

    def _drop_stale_segmentation(self, chunk) -> None:
        """Surfaces belong to one exact cloud: after deleting points, undo
        or a new dense cloud they no longer match, so forget them."""
        if self._segmentation is None:
            return
        cloud = self._segmentation[0]
        current = (
            {id(self._dense_clouds.get(chunk.id)), id(self._sparse_clouds.get(chunk.id))} if chunk else set()
        )
        if id(cloud) not in current:
            self._segmentation = None
            self.picked_surface = None
            self.act_show_surfaces.setChecked(False)
            self.viewport._point_overlay = None

    def _ensure_cloud_view(self) -> object | None:
        if self.viewport.displayed_cloud_kind is None:  # a mesh is shown: use the cloud under it
            for mode in ("dense_cloud", "tie_points"):
                if mode in self._available_display_modes():
                    self._set_display_mode(mode)
                    break
        cloud = self._displayed_cloud()
        if cloud is None or len(cloud) == 0:
            QMessageBox.information(self, "Surfaces", "Build a point cloud first (Align Photos).")
            return None
        return cloud

    def _current_segmentation(self) -> segmentation.Segmentation | None:
        cloud = self._displayed_cloud()
        if self._segmentation is not None and cloud is not None and self._segmentation[0] is cloud:
            return self._segmentation[1]
        return None

    def _detect_surfaces(self) -> None:
        cloud = self._ensure_cloud_view()
        if cloud is None:
            return
        self._segment_target = cloud
        self._run_stage(
            "Detect Surfaces & Vegetation",
            segmentation.detect_surfaces,
            (cloud.xyz, cloud.rgb, self.viewport.up_in_cloud()),
            self._on_surfaces_detected,
            estimate=("surfaces", segmentation.estimate_seconds(len(cloud))),
        )

    def _on_surfaces_detected(self, result: segmentation.Segmentation) -> None:
        cloud, self._segment_target = self._segment_target, None
        if cloud is None or len(result.labels) != len(cloud):
            return
        self._segmentation = (cloud, result)
        if self._pending_pick is None:
            self.act_show_surfaces.setChecked(True)
            self.viewport.set_point_overlay(result.colors())
        walls = sum(s.kind == "wall" for s in result.surfaces)
        self.statusBar().showMessage(
            f"{len(result.surfaces)} surfaces ({walls} walls), {result.vegetation_points:,} vegetation points. "
            "Pick Surface (S) and click one to highlight it.",
            15000,
        )
        pick, self._pending_pick = self._pending_pick, None
        if pick is not None:
            self._after_stage = lambda: self._on_point_picked(pick)

    def _toggle_surface_colours(self, checked: bool) -> None:
        if checked:
            self.act_show_materials.setChecked(False)
            self.precision_panel.colour.setChecked(False)
        result = self._current_segmentation()
        if checked and result is None:
            self.act_show_surfaces.setChecked(False)
            self._detect_surfaces()
            return
        self.viewport.set_point_overlay(result.colors() if checked and result is not None else None)

    def _activate_pick_surface(self) -> None:
        self.viewport.set_tool_mode("pick_surface")
        self.statusBar().showMessage("Pick Surface: click a wall, the ground or a tree.", 8000)

    _PICK_COLOR = (1.0, 0.85, 0.1, 1.0)
    _REFINED_COLOR = (0.2, 0.9, 1.0, 1.0)

    def _on_point_picked(self, index: int) -> None:
        result = self._current_segmentation()
        if result is None:
            if self._stage_thread is None and self._ensure_cloud_view() is not None:
                self._pending_pick = index
                self._detect_surfaces()
            return
        if not 0 <= index < len(result.labels):
            return
        label = int(result.labels[index])
        if label == segmentation.UNLABELLED:
            self.viewport.highlight_points(None)
            self.picked_surface = None
            self.statusBar().showMessage("No flat surface here — try another spot.", 6000)
            return
        mask = result.labels == label
        self.viewport.highlight_points(mask, self._PICK_COLOR)
        self.picked_surface = (result, label)
        if label == segmentation.VEGETATION:
            text = f"Vegetation: {int(mask.sum()):,} points (Delete removes them)"
        else:
            surface = result.surfaces[label]
            up = self.viewport.up_in_cloud()
            tilt = np.degrees(np.arccos(min(abs(float(surface.normal @ up)) / np.linalg.norm(up), 1.0)))
            text = (
                f"{surface.label}: {surface.points:,} points, ~{self.project.active_chunk.area_text(surface.area)} "
                f"(tilt {tilt:.0f}° from horizontal)"
            )
        self.properties_panel.clear()
        self.statusBar().showMessage(text)

    # -- refine a surface ------------------------------------------------------

    def _refine_surface(self) -> None:
        chunk = self.project.active_chunk if self.project else None
        if chunk is None:
            return
        title = "Refine Picked Surface"
        dense = self._dense_clouds.get(chunk.id)
        if dense is None or chunk.dense_cloud_status != ReconstructionStatus.BUILT:
            QMessageBox.information(self, title, "Build the dense cloud first: the refined area replaces part of it.")
            return
        picked = self.picked_surface
        result = self._current_segmentation()
        if picked is None or result is None or picked[0] is not result or self._segmentation[0] is not dense:
            if self.viewport.displayed_cloud_kind != "dense":
                self._set_display_mode("dense_cloud")
            self.act_pick_surface.trigger()
            QMessageBox.information(
                self, title, "Pick the surface to refine first: Pick Surface (S), then click a wall or roof."
            )
            return
        seg, label = picked
        if label < 0:
            QMessageBox.information(self, title, "Pick a wall, roof or the ground — vegetation can't be refined.")
            return
        if not chunk.sparse_model_dir or not chunk.alignment_image_dir or not mvs.is_available():
            QMessageBox.information(self, title, "Needs the alignment and a CUDA-enabled pycolmap.")
            return
        surface = seg.surfaces[label]
        box = refine.box_for_surface(dense.xyz[seg.labels == label], surface.normal, seg.spacing)
        try:
            plan = refine.plan_refinement(Path(chunk.sparse_model_dir), box)
        except Exception as exc:  # noqa: BLE001 — a damaged model: say so
            QMessageBox.warning(self, title, f"Could not read the alignment: {exc}")
            return
        if len(plan.views) < 2:
            QMessageBox.information(self, title, "Too few photos see this surface well enough to refine it.")
            return
        options = self._ask_refine_options(chunk, surface, box, dense, plan)
        if options is None:
            return
        views, flatten, use_originals, detail = options
        names = [v.name for v in plan.views[:views]]
        originals = self._original_photos(chunk) if use_originals else None
        longest = self._refine_longest_side(chunk, bool(originals))
        max_image_size = -1 if detail >= 1.0 or not longest else int(longest * detail)
        pixel_scale = (self._original_pixel_scale(chunk) if originals else 1.0) * detail**2
        work = Path(chunk.dense_dir or self.project.processing_dir) / self._version_name("refine")
        self._refine_label = surface.label
        self._run_stage(
            f"Refine {surface.label}",
            refine.refine_area,
            (dense, box, Path(chunk.sparse_model_dir), Path(chunk.alignment_image_dir), work, names,
             refine.RefinePlan.neighbours_for(views), seg.spacing),
            self._on_surface_refined,
            kwargs={"flatten": flatten, "originals": originals, "max_image_size": max_image_size},
            estimate=("refine", plan.estimate_seconds(views, pixel_scale)),
        )

    @staticmethod
    def _original_photos(chunk) -> dict[str, Path] | None:
        """Model image name -> original photo, when the alignment used a
        reduced copy (None when it already used the originals)."""
        photo_set = chunk.photo_sets.get(chunk.alignment_photo_set)
        if photo_set is None or photo_set.max_size <= 0:
            return None
        return {name: chunk.images[image_id].path for image_id, name in photo_set.files.items() if image_id in chunk.images}

    @staticmethod
    def _original_pixel_scale(chunk) -> float:
        photo_set = chunk.photo_sets.get(chunk.alignment_photo_set)
        width, height = estimates.typical_size(chunk)
        if photo_set is None or photo_set.max_size <= 0 or max(width, height) <= photo_set.max_size:
            return 1.0
        return (max(width, height) / photo_set.max_size) ** 2

    @staticmethod
    def _refine_longest_side(chunk, originals: bool) -> int:
        width, height = estimates.typical_size(chunk)
        photo_set = chunk.photo_sets.get(chunk.alignment_photo_set)
        if not originals and photo_set is not None and photo_set.max_size > 0:
            return min(photo_set.max_size, max(width, height))
        return max(width, height)

    def _ask_refine_options(self, chunk, surface, box, dense, plan) -> tuple[int, float, bool, float] | None:
        dialog = QDialog(self)
        dialog.setWindowTitle(f"Refine {surface.label}")
        form = QFormLayout(dialog)
        inside = int(box.contains(dense.xyz).sum())
        size = 2 * box.half
        intro = QLabel(
            f"Rebuilds <b>{surface.label}</b> ({chunk.length_text(size[0])} × {chunk.length_text(size[1])}, "
            f"{inside:,} points now) in "
            "high detail from the photos that see it best, each cropped to the area. The points in the "
            "area are replaced; Undo brings the old ones back."
        )
        intro.setWordWrap(True)
        form.addRow(intro)
        photo_set = chunk.photo_sets.get(chunk.alignment_photo_set)
        source = QComboBox(dialog)
        scale = self._original_pixel_scale(chunk)
        if photo_set is not None and photo_set.max_size > 0:
            width, height = estimates.typical_size(chunk)
            source.addItem(f"Original photos ({max(width, height)} px) — most detail", True)
            source.addItem(f"Aligned copy ({photo_set.label}) — faster", False)
        else:
            source.addItem("Original photos", False)
            source.setEnabled(False)
        form.addRow("Photo source:", source)
        detail_box = QComboBox(dialog)
        detail_box.addItem("Half resolution — fewer holes on plain walls (recommended)", 0.5)
        detail_box.addItem("Full resolution — finest detail, ~2.5x slower, more gaps", 1.0)
        form.addRow("Detail:", detail_box)
        views = QSpinBox(dialog)
        views.setRange(2, len(plan.views))
        views.setValue(min(refine.DEFAULT_VIEWS, len(plan.views)))
        form.addRow("Photos:", views)
        detail = QLabel(dialog)
        form.addRow("", detail)
        flatten = QComboBox(dialog)
        flatten.addItem("Off — keep every bump", 0.0)
        flatten.addItem("Light — less noise on flat parts", 0.5)
        flatten.addItem("Strong — flat wall", 0.85)
        flatten.setToolTip(
            "Pulls points lying close to the surface's plane part of the way onto it. "
            "Real relief (windows, cornices) farther from the plane is left alone."
        )
        form.addRow("Flatten onto plane:", flatten)
        estimate_label = QLabel(dialog)
        form.addRow("Estimated time:", estimate_label)

        def update() -> None:
            n = views.value()
            chosen = plan.views[:n]
            factor = (scale if source.currentData() else 1.0) * float(detail_box.currentData()) ** 2
            mp = sum(v.crop_megapixels for v in chosen) / max(n, 1) * factor
            detail.setText(
                f"best {n} of {plan.candidates} photos that see it; ~{mp:.1f} MP crop each; "
                f"{refine.RefinePlan.neighbours_for(n)} neighbour photos"
            )
            seconds = plan.estimate_seconds(n, factor) * stage_factor("refine")
            estimate_label.setText(f"<b>{format_duration(seconds)}</b>")

        views.valueChanged.connect(update)
        source.currentIndexChanged.connect(update)
        detail_box.currentIndexChanged.connect(update)
        update()
        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel, dialog
        )
        buttons.button(QDialogButtonBox.StandardButton.Ok).setText("Refine")
        buttons.accepted.connect(dialog.accept)
        buttons.rejected.connect(dialog.reject)
        form.addRow(buttons)
        if dialog.exec() != QDialog.DialogCode.Accepted:
            return None
        return views.value(), float(flatten.currentData()), bool(source.currentData()), float(detail_box.currentData())

    def _on_surface_refined(self, result: refine.RefineResult) -> None:
        chunk = self.project.active_chunk if self.project else None
        if chunk is None:
            return
        path = result.work_dir.parent / f"{result.work_dir.name}.ply"
        try:
            mvs.write_ply_points(result.cloud, path)
        except OSError as exc:
            QMessageBox.warning(self, "Refine", f"Could not save the refined cloud: {exc}")
            return
        chunk.dense_cloud_path = str(path)
        chunk.dense_point_count = len(result.cloud)
        self._result_cache[("dense", str(path))] = result.cloud
        self.project.mark_dirty()
        self._commit(f"Refine {self._refine_label}")
        self._refresh_all()
        # Show what changed: the new points (the tail of the merged cloud) in cyan.
        new_points = np.zeros(len(result.cloud), dtype=bool)
        new_points[len(result.cloud) - result.added :] = True
        self.viewport.highlight_points(new_points, self._REFINED_COLOR)
        self.statusBar().showMessage(
            f"{self._refine_label} refined: {result.removed:,} points replaced by {result.added:,} "
            f"({result.added / max(result.removed, 1):.1f}x) from {result.views} photos — new points in cyan "
            "(Esc clears it; Ctrl+Z / Ctrl+Y compare before and after). "
            "Save the project to keep it.",
            30000,
        )

    def _select_vegetation(self) -> None:
        result = self._current_segmentation()
        if result is None:
            QMessageBox.information(self, "Select Vegetation", "Run Detect Surfaces & Vegetation first.")
            return
        mask = result.labels == segmentation.VEGETATION
        shown = self.viewport.highlight_points(mask)
        self.statusBar().showMessage(
            f"{int(mask.sum()):,} vegetation points selected ({shown:,} drawn) — Delete removes them.", 10000
        )

    # -- materials -------------------------------------------------------------

    def _sync_materials(self, chunk) -> None:
        """Load the chunk's material files when they changed (open, undo)."""
        paths = (chunk.materials_features_path, chunk.materials_labels_path) if chunk else (None, None)
        if paths == self._mat_paths:
            if (chunk.materials_pbr_dir if chunk else None) != self._detail[0]:
                self._update_material_source()
            return
        self._mat_paths = paths
        features, labels = paths
        try:
            if features is None or labels is None:
                raise FileNotFoundError
            if self._mat_sites is None or features != getattr(self._mat_sites, "_path", None):
                self._mat_sites = materials.SiteFeatures.load(Path(features))
                self._mat_sites._path = features  # type: ignore[attr-defined]
                self._mat_point_site = None
                self._mat_tree = None
            self._mat_map = materials.MaterialMap.load(Path(labels))
        except (OSError, KeyError, ValueError):
            self._mat_sites = self._mat_map = None
            self._mat_point_site = None
            self._mat_tree = None
            self.act_show_materials.setChecked(False)
            if self.viewport.tool_mode == "paint":
                self.act_navigate.trigger()
        self.materials_panel.set_map(self._mat_map)
        self._update_material_source()

    def _update_material_source(self) -> None:
        """Hand Material Shading the current materials and, when PBR
        textures were built, their normal maps."""
        project = getattr(self, "project", None)
        chunk = project.active_chunk if project else None
        folder = chunk.materials_pbr_dir if chunk else None
        if folder != self._detail[0]:
            self._detail = (folder, *self._load_detail(folder))
        self.viewport.set_material_source(self._vertex_materials, self._detail[1])

    @staticmethod
    def _load_detail(folder: str | None) -> tuple[np.ndarray | None, dict]:
        """Normal-map atlas of the PBR textures in `folder` and, per
        material name, its layer and repeats per model unit."""
        import json

        from PIL import Image

        from hylomorph.ui.textured_mesh_item import detail_atlas

        if not folder:
            return None, {}
        try:
            data = json.loads((Path(folder) / "materials.json").read_text())
            maps, layers = [], {}
            for item in data["materials"]:
                path = Path(folder) / item["folder"] / item["maps"]["normal"]
                if not path.is_file() or not item.get("tile_size"):
                    continue
                with Image.open(path) as im:
                    maps.append(np.asarray(im.convert("RGB")))
                layers[item["name"]] = (len(maps) - 1, 1.0 / float(item["tile_size"]))
        except (OSError, KeyError, ValueError, TypeError) as exc:
            logger.warning("PBR normal maps not loaded from %s: %s", folder, exc)
            return None, {}
        return (detail_atlas(maps) if maps else None), layers

    def _vertex_materials(self, xyz: np.ndarray) -> np.ndarray | None:
        """Roughness and metallic of the model's vertices, from the
        detected materials (Material Shading), and the PBR normal map
        (layer, repeats per unit) of confidently labelled ones."""
        if self._mat_sites is None or self._mat_map is None:
            return None
        values, label, conf = materials.vertex_materials(self._mat_sites, self._mat_map, xyz, with_labels=True)
        layers = self._detail[2]
        if self._detail[1] is None or not layers:
            return values
        table = np.array([layers.get(m.name, (-1.0, 0.0)) for m in self._mat_map.materials] + [(-1.0, 0.0)],
                         dtype=np.float32)
        ok = (label >= 0) & (conf >= DETAIL_MIN_CONFIDENCE)
        detail = table[np.where(ok, label, len(table) - 1)]
        return np.concatenate([values, detail], axis=1)

    def _material_point_site(self, cloud) -> np.ndarray | None:
        if cloud is None or self._mat_sites is None:
            return None
        if self._mat_point_site is not None and self._mat_point_site[0] == id(cloud) and len(
            self._mat_point_site[1]
        ) == len(cloud):
            return self._mat_point_site[1]
        site = materials.site_of_points(self._mat_sites, cloud.xyz)
        self._mat_point_site = (id(cloud), site)
        return site

    def _material_colors(self, cloud) -> np.ndarray | None:
        site = self._material_point_site(cloud)
        if site is None or self._mat_map is None:
            return None
        return materials.point_colors(self._mat_map, site)

    def _reapply_material_overlay(self) -> None:
        """After a refresh (new cloud, undo): keep showing materials."""
        if not self.act_show_materials.isChecked() or self._mat_map is None:
            return
        cloud = self._displayed_cloud()
        current = self.viewport._point_overlay
        if cloud is not None and (current is None or len(current) != len(cloud)):
            colors = self._material_colors(cloud)
            if colors is not None:
                self.viewport.set_point_overlay(colors)

    def _toggle_material_colours(self, checked: bool) -> None:
        if not checked:
            self.viewport.set_point_overlay(None)
            return
        if self._mat_map is None or self._ensure_cloud_view() is None:
            self.act_show_materials.setChecked(False)
            return
        self.act_show_surfaces.setChecked(False)
        self.precision_panel.colour.setChecked(False)
        colors = self._material_colors(self._displayed_cloud())
        self.viewport.set_point_overlay(colors)

    def _show_materials(self) -> None:
        self.act_show_materials.setChecked(True)
        self._toggle_material_colours(True)
        self._docks["materials"].show()
        self._docks["materials"].raise_()

    def _detect_materials(self) -> None:
        chunk = self.project.active_chunk if self.project else None
        title = "Detect Materials"
        if chunk is None:
            return
        if not ai.is_available():
            QMessageBox.information(self, title, ai.missing_reason())
            return
        dense = self._dense_clouds.get(chunk.id)
        if dense is None or chunk.dense_cloud_status != ReconstructionStatus.BUILT:
            QMessageBox.information(self, title, "Build the dense cloud first: materials are found on its points.")
            return
        if not chunk.sparse_model_dir or not chunk.alignment_image_dir:
            QMessageBox.information(self, title, "Needs the alignment (Align Photos).")
            return
        reuse = (
            chunk.materials_features_path
            and chunk.materials_cloud_path == chunk.dense_cloud_path
            and Path(chunk.materials_features_path).is_file()
        )
        work = (
            Path(chunk.materials_features_path).parent
            if reuse
            else self.project.processing_dir / "materials" / chunk.id / self._version_name("mat")
        )
        images = chunk.camera_count_aligned or len(chunk.images)
        self._mat_target = (chunk.id, chunk.dense_cloud_path, dense)
        if not self._ai_models_cached():
            self.console_panel.append_stage(
                "First use: downloading the DINOv2 and SigLIP 2 models (~5 GB, once) — this adds a few minutes."
            )
        self._run_stage(
            title,
            materials.detect_materials,
            (dense.xyz, Path(chunk.sparse_model_dir), Path(chunk.alignment_image_dir), work),
            self._on_materials_detected,
            kwargs={
                "features_path": Path(chunk.materials_features_path) if reuse else None,
                "up": self.viewport.up_in_cloud(),
            },
            estimate=("materials", materials.estimate_seconds(images, cached=bool(reuse))),
        )

    @staticmethod
    def _ai_models_cached() -> bool:
        from huggingface_hub.constants import HF_HUB_CACHE

        from hylomorph.ai import backbones

        hub = Path(HF_HUB_CACHE)
        return all(
            (hub / ("models--" + name.replace("/", "--"))).is_dir()
            for name in (backbones.DINO_MODEL, backbones.SIGLIP_MODEL)
        )

    def _on_materials_detected(self, result: materials.MaterialResult) -> None:
        chunk = self.project.active_chunk if self.project else None
        target, self._mat_target = self._mat_target, None
        if chunk is None or target is None or target[0] != chunk.id:
            return
        chunk.materials_features_path = str(result.features_path)
        chunk.materials_labels_path = str(result.labels_path)
        chunk.materials_cloud_path = target[1]
        self._mat_sites = result.sites
        self._mat_sites._path = str(result.features_path)  # type: ignore[attr-defined]
        self._mat_map = result.map
        self._mat_paths = (chunk.materials_features_path, chunk.materials_labels_path)
        self._mat_tree = None
        dense = target[2]
        if result.point_site is not None and len(result.point_site) == len(dense):
            self._mat_point_site = (id(dense), result.point_site.astype(np.int64))
        else:
            self._mat_point_site = None
        self.project.mark_dirty()
        self._commit("Detect Materials")
        self.materials_panel.set_map(self._mat_map)
        self._update_material_source()
        self._update_action_states()
        self._after_stage = self._show_materials
        names = ", ".join(m.name for m in result.map.materials)
        self.statusBar().showMessage(
            f"Materials: {names}. Wrong somewhere? Paint Material (P) on a few spots, then Reclassify.", 30000
        )

    def _save_material_map(self, label: str) -> None:
        """Write the labels to a new file (undo points back at the old one)."""
        chunk = self.project.active_chunk if self.project else None
        if chunk is None or self._mat_map is None or not chunk.materials_features_path:
            return
        from uuid import uuid4

        path = Path(chunk.materials_features_path).parent / f"labels_{time.strftime('%Y%m%d_%H%M%S')}_{uuid4().hex[:6]}.npz"
        self._mat_map.save(path)
        chunk.materials_labels_path = str(path)
        self._mat_paths = (chunk.materials_features_path, chunk.materials_labels_path)
        self.project.mark_dirty()
        self._commit(label)

    def _material_edited(self, label: str) -> None:
        self._save_material_map(label)
        self.materials_panel.set_map(self._mat_map)
        self._update_material_source()
        self._recolor_materials()

    def _recolor_materials(self) -> None:
        if not self.act_show_materials.isChecked():
            return
        colors = self._material_colors(self._displayed_cloud())
        if colors is not None:
            self.viewport.recolor_overlay(colors)

    def _reclassify_materials(self) -> None:
        if self._mat_map is None or self._mat_sites is None:
            QMessageBox.information(self, "Reclassify Materials", "Run Detect Materials first.")
            return
        if not (self._mat_map.user_label >= 0).any():
            QMessageBox.information(
                self, "Reclassify Materials",
                "Paint a few examples first: select a material in the Materials panel, Paint Material (P), "
                "and drag over some points that are that material.",
            )
            return
        self._run_stage(
            "Reclassify Materials",
            materials.classify,
            (self._mat_sites, self._mat_map),
            self._on_materials_classified,
            estimate=("materials_classify", 4.0),
        )

    def _on_materials_classified(self, new_map: materials.MaterialMap) -> None:
        if self._mat_map is None or len(new_map.label) != len(self._mat_map.label):
            return
        self._mat_map = new_map
        self._material_edited("Reclassify Materials")
        self._after_stage = self._show_materials

    def _activate_paint_material(self) -> None:
        if self._mat_map is None:
            self.act_navigate.trigger()
            return
        if not self.act_show_materials.isChecked():
            self._show_materials()
        self.viewport.set_tool_mode("paint")
        self.materials_panel.paint_button.blockSignals(True)
        self.materials_panel.paint_button.setChecked(True)
        self.materials_panel.paint_button.blockSignals(False)
        row = self.materials_panel.current_row()
        name = self._mat_map.materials[row].name if 0 <= row < len(self._mat_map.materials) else "?"
        self.statusBar().showMessage(f"Paint Material: drag over points that are {name} (Materials panel row).", 8000)

    def _on_paint_toggled(self, on: bool) -> None:
        (self.act_paint_material if on else self.act_navigate).trigger()

    def _on_point_painted(self, index: int) -> None:
        if self._mat_map is None or self._mat_sites is None:
            return
        row = self.materials_panel.current_row()
        site = self._material_point_site(self._displayed_cloud())
        if row < 0 or site is None or not 0 <= index < len(site) or site[index] < 0:
            return
        if self._mat_tree is None:
            from scipy.spatial import cKDTree

            self._mat_tree = cKDTree(self._mat_sites.centres)
        radius = self.materials_panel.brush.value() * self._mat_sites.voxel
        near = np.asarray(self._mat_tree.query_ball_point(self._mat_sites.centres[site[index]], radius), dtype=np.int64)
        if len(near) == 0:
            return
        m = self._mat_map
        m.user_label[near] = row
        m.label[near] = row
        m.confidence[near] = 1.0
        self._mat_stroke = True
        self._recolor_materials()

    def _on_paint_finished(self) -> None:
        if self._mat_stroke:
            self._mat_stroke = False
            self.materials_panel.update_examples(self._mat_map)
            self._save_material_map("Paint material examples")

    def _assign_selection_to_material(self) -> None:
        row = self.materials_panel.current_row()
        cloud = self._displayed_cloud()
        site = self._material_point_site(cloud)
        if self._mat_map is None or row < 0 or site is None:
            return
        picked = self.viewport.selected_points()
        sites = np.unique(site[picked[picked < len(site)]])
        sites = sites[sites >= 0]
        if len(sites) == 0:
            QMessageBox.information(
                self, "Assign Selection",
                "Select points first: Rectangle Selection (M) or Pick Surface (S), then Assign Selection.",
            )
            return
        self._mat_map.user_label[sites] = row
        self._mat_map.label[sites] = row
        self._mat_map.confidence[sites] = 1.0
        self.viewport.highlight_points(None)
        self._material_edited(f"Assign to {self._mat_map.materials[row].name}")

    def _clear_material_examples(self) -> None:
        if self._mat_map is not None and (self._mat_map.user_label >= 0).any():
            self._mat_map.user_label[:] = materials.UNKNOWN
            self._material_edited("Clear material examples")

    def _add_material(self, key: str) -> None:
        if self._mat_map is None:
            return
        material = materials.Material.of_kind(key)
        names = {m.name for m in self._mat_map.materials}
        base, n = material.name, 2
        while material.name in names:
            material.name, n = f"{base} {n}", n + 1
        self._mat_map.materials.append(material)
        self._material_edited(f"Add material {material.name}")
        self.materials_panel.table.selectRow(len(self._mat_map.materials) - 1)

    def _remove_material(self, row: int) -> None:
        m = self._mat_map
        if m is None or not 0 <= row < len(m.materials):
            return
        name = m.materials.pop(row).name
        for array in (m.label, m.user_label):
            array[array == row] = materials.UNKNOWN
            array[array > row] -= 1
        self._material_edited(f"Remove material {name}")

    def _rename_material(self, row: int, name: str) -> None:
        if self._mat_map is not None and 0 <= row < len(self._mat_map.materials):
            self._mat_map.materials[row].name = name
            self._material_edited(f"Rename material to {name}")

    def _set_material_kind(self, row: int, key: str) -> None:
        if self._mat_map is None or not 0 <= row < len(self._mat_map.materials):
            return
        material = self._mat_map.materials[row]
        kind = materials.KIND_BY_KEY.get(key)
        if kind is None or material.kind == key:
            return
        if material.name == materials.KIND_BY_KEY.get(material.kind, kind).name:
            material.name = kind.name  # still the default name: follow the kind
        material.kind, material.color = key, kind.color
        self._material_edited(f"{material.name}: kind {kind.name}")

    def _select_material(self, row: int) -> None:
        site = self._material_point_site(self._displayed_cloud())
        if self._mat_map is None or site is None or not 0 <= row < len(self._mat_map.materials):
            return
        label = np.where(site >= 0, self._mat_map.label[np.maximum(site, 0)], materials.UNKNOWN)
        shown = self.viewport.highlight_points(label == row)
        self.statusBar().showMessage(
            f"{self._mat_map.materials[row].name}: {int((label == row).sum()):,} points ({shown:,} drawn) — "
            "Esc clears, Delete removes them.", 10000
        )

    def _build_pbr(self) -> None:
        chunk = self.project.active_chunk if self.project else None
        title = "Build PBR Textures"
        if chunk is None or self._mat_map is None or self._mat_sites is None:
            QMessageBox.information(self, title, "Run Detect Materials first.")
            return
        if not chunk.sparse_model_dir or not chunk.alignment_image_dir or not chunk.materials_features_path:
            QMessageBox.information(self, title, "Needs the alignment and the detected materials.")
            return
        originals = self._original_photos(chunk)
        scale = chunk.metres_per_unit
        text = (
            f"Build a tileable texture set for each of the {len(self._mat_map.materials)} materials "
            "(base colour, normal, roughness, height; metallic for metals), sampled from flat, clearly seen "
            "areas of each one.\n\n"
            + (f"Real scale: 1 unit = {scale:.4g} m — texture sizes are in metres."
               if scale else "No real scale yet (Tools > Scale…): sizes will be in model units.")
            + ("\nUsing the original photos (full resolution)." if originals else "")
            + "\n\nColour comes from the photos (haze and the day's light stay in it); roughness and metallic "
            "come from each material's kind."
        )
        if QMessageBox.question(self, title, text) != QMessageBox.StandardButton.Yes:
            return
        out = Path(chunk.materials_features_path).parent / self._version_name("pbr")
        self._pbr_chunk = chunk.id
        self._run_stage(
            title,
            pbr.build_pbr,
            (self._mat_sites, self._mat_map, Path(chunk.sparse_model_dir), Path(chunk.alignment_image_dir), out,
             self.viewport.up_in_cloud()),
            self._on_pbr_built,
            kwargs={"metres_per_unit": scale, "originals": originals},
            estimate=("pbr", pbr.estimate_seconds(len(self._mat_map.materials), len(chunk.images))),
        )

    def _on_pbr_built(self, result: pbr.PbrResult) -> None:
        chunk = self.project.active_chunk if self.project else None
        if chunk is None or chunk.id != self._pbr_chunk:
            return
        chunk.materials_pbr_dir = str(result.out_dir)
        self._update_material_source()
        self.project.mark_dirty()
        self._commit("Build PBR Textures")
        self._update_action_states()
        for note in result.skipped:
            self.console_panel.append_stage(f"Skipped {note}")
        self._after_stage = self._show_pbr_results

    def _show_pbr_results(self) -> None:
        chunk = self.project.active_chunk if self.project else None
        folder = Path(chunk.materials_pbr_dir) if chunk and chunk.materials_pbr_dir else None
        manifest = folder / "materials.json" if folder else None
        if manifest is None or not manifest.is_file():
            QMessageBox.information(self, "PBR Textures", "Build PBR Textures first.")
            return
        import json

        from PySide6.QtCore import QUrl
        from PySide6.QtGui import QDesktopServices, QPixmap
        from PySide6.QtWidgets import (
            QDialog,
            QDialogButtonBox,
            QGridLayout,
            QLabel,
            QScrollArea,
            QVBoxLayout,
            QWidget,
        )

        data = json.loads(manifest.read_text())
        dialog = QDialog(self)
        dialog.setWindowTitle("PBR Textures")
        dialog.resize(900, 700)
        grid_host = QWidget()
        grid = QGridLayout(grid_host)
        for row, item in enumerate(data["materials"]):
            size = (f"{item['tile_size_m']:.2f} m repeat, {item['texel_mm']:.1f} mm/texel"
                    if item.get("tile_size_m") else f"{item['tile_size']:.3g} units repeat")
            info = QLabel(
                f"<b>{item['name']}</b> ({item['kind']})<br>{size}<br>roughness {item['roughness']:.2f}, "
                f"metallic {item['metallic']:.0f}<br>{item['patches']} samples"
            )
            preview = QLabel()
            preview.setPixmap(QPixmap(str(folder / item["folder"] / "preview.png")))
            grid.addWidget(info, row, 0)
            grid.addWidget(preview, row, 1)
        for k, note in enumerate(data.get("skipped", [])):
            grid.addWidget(QLabel(f"Skipped — {note}"), len(data["materials"]) + k, 0, 1, 2)
        scroll = QScrollArea()
        scroll.setWidget(grid_host)
        scroll.setWidgetResizable(True)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Close)
        open_button = buttons.addButton("Open Folder", QDialogButtonBox.ButtonRole.ActionRole)
        open_button.clicked.connect(lambda: QDesktopServices.openUrl(QUrl.fromLocalFile(str(folder))))
        buttons.rejected.connect(dialog.reject)
        layout = QVBoxLayout(dialog)
        layout.addWidget(QLabel(f"Base colour | normal | roughness — in {folder}"))
        layout.addWidget(scroll)
        layout.addWidget(buttons)
        dialog.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        dialog.show()

    def _export_for_blender(self) -> None:
        chunk = self.project.active_chunk if self.project else None
        title = "Export Model for Blender"
        if chunk is None or chunk.mesh_status != ReconstructionStatus.BUILT or not chunk.mesh_path:
            QMessageBox.information(self, title, "Build Model first: the export is the mesh with its materials.")
            return
        notes = []
        if self._mat_map is None:
            notes.append("No materials detected: the model gets one material with its vertex colours "
                         "(AI > Detect Materials, then Build PBR Textures, for real materials).")
        elif not chunk.materials_pbr_dir:
            notes.append("No PBR textures yet: materials get flat colours (Build PBR Textures for textures).")
        if not chunk.metres_per_unit:
            notes.append("No real scale: exported in model units (Tools > Scale & Orient from GPS, or Set Scale).")
        if notes and QMessageBox.question(
            self, title, "\n\n".join(notes) + "\n\nExport anyway?"
        ) != QMessageBox.StandardButton.Yes:
            return
        folder = pick_folder(self, "Export to folder")
        if folder is None:
            return
        name = re.sub(r"[^A-Za-z0-9]+", "_", self.project.name).strip("_")
        out = Path(folder) / f"{name or 'model'}_blender_{time.strftime('%Y%m%d_%H%M%S')}"
        pbr_dir = Path(chunk.materials_pbr_dir) if chunk.materials_pbr_dir else None
        self._run_stage(
            title,
            export.export_model,
            (Path(chunk.mesh_path), self._mat_sites, self._mat_map, pbr_dir, out, self.viewport.display_transform()),
            self._on_exported,
            kwargs={"metres_per_unit": chunk.metres_per_unit},
            estimate=("export", export.estimate_seconds(chunk.mesh_face_count)),
        )

    def _on_exported(self, result: export.ExportResult) -> None:
        from PySide6.QtCore import QUrl
        from PySide6.QtGui import QDesktopServices

        lines = "\n".join(f"  {name}: {faces:,} faces" for name, faces in result.materials)
        box = QMessageBox(self)
        box.setWindowTitle("Exported")
        box.setText(
            f"Exported {result.faces:,} faces to\n{result.out_dir}\n\n{lines}\n\n"
            "In Blender: Scripting tab > Open blender_setup.py > Run Script (or File > Import > glTF for "
            "the plain model)."
            + ("" if result.metres else "\n\nUnits: model units (no real scale set).")
        )
        open_button = box.addButton("Open Folder", QMessageBox.ButtonRole.ActionRole)
        box.addButton(QMessageBox.StandardButton.Close)
        open_button.clicked.connect(lambda: QDesktopServices.openUrl(QUrl.fromLocalFile(str(result.out_dir))))
        box.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        box.show()

    # -- scale ---------------------------------------------------------------

    def _activate_measure(self) -> None:
        self.viewport.set_tool_mode("measure")
        self.statusBar().showMessage("Measure Distance: click two points (Esc clears).", 8000)

    def _on_measured(self, units: float) -> None:
        chunk = self.project.active_chunk if self.project else None
        if chunk is None:
            return
        self._last_measurement = units
        self.act_scale_measure.setEnabled(units > 0)
        hint = "" if chunk.metres_per_unit else " — Tools > Set Scale from Measurement… to give its real length"
        self.statusBar().showMessage(f"Distance: {chunk.length_text(units)}{hint}")

    def _scale_from_measurement(self) -> None:
        chunk = self.project.active_chunk if self.project else None
        if chunk is None or not self._last_measurement:
            return
        current = self._last_measurement * chunk.metres_per_unit if chunk.metres_per_unit else 1.0
        metres, ok = QInputDialog.getDouble(
            self, "Set Scale", "Real length of the measured distance (metres):", current, 0.001, 1e6, 3
        )
        if not ok or metres <= 0:
            return
        chunk.metres_per_unit = metres / self._last_measurement
        chunk.scale_source = f"measured distance ({metres:g} m)"
        self.project.mark_dirty()
        self._commit("Set Scale")
        self._refresh_all()
        self.statusBar().showMessage(f"Scale set: 1 unit = {chunk.metres_per_unit:.4g} m", 10000)

    def _scale_from_gps(self) -> None:
        chunk = self.project.active_chunk if self.project else None
        if chunk is None:
            return
        poses = self._camera_poses.get(chunk.id)
        if not poses:
            QMessageBox.information(self, "Scale from GPS", "Align the photos first.")
            return
        fit = georef.gps_fit_for_chunk(chunk, poses)
        if fit is None:
            QMessageBox.information(
                self, "Scale from GPS",
                "Not enough aligned photos with GPS positions (needs at least three, taken from different "
                "places). Measure a known distance instead: Measure Distance (D), then Set Scale from "
                "Measurement.",
            )
            return
        box = QMessageBox(self)
        box.setWindowTitle("Scale & Orient from GPS")
        box.setIcon(QMessageBox.Icon.Information)
        box.setText(f"<b>1 model unit = {fit.scale:.4g} m</b>")
        box.setInformativeText(
            f"From {fit.used} of {fit.total} aligned photos with GPS (the rest disagreed and were left out). "
            f"GPS error after fitting: {fit.rms:.2f} m over a {fit.extent:.0f} m flight, so the scale is good "
            f"to about {fit.relative_error:.2%}.\n\nOrient also turns the model so up is vertical and north "
            "is +Y, and puts the ground grid under it."
        )
        orient = box.addButton("Scale && Orient", QMessageBox.ButtonRole.AcceptRole)
        scale_only = box.addButton("Scale Only", QMessageBox.ButtonRole.AcceptRole)
        box.addButton(QMessageBox.StandardButton.Cancel)
        box.exec()
        if box.clickedButton() not in (orient, scale_only):
            return
        chunk.metres_per_unit = fit.scale
        chunk.scale_source = f"GPS ({fit.used} photos, {fit.rms:.2f} m RMS)"
        if box.clickedButton() is orient:
            # display = M (U x - origin) + T, and we want display axes = east/north/up:
            # M U = R  ->  M = R U^T.
            up_rotation = rotation_for_up_axis(chunk.up_axis)
            chunk.model_rotation = (fit.rotation @ up_rotation.T).tolist()
            chunk.model_translation = [0.0, 0.0, 0.0]
            chunk.region_center = chunk.region_size = None  # refit the box to the turned model
        self.project.mark_dirty()
        self._refresh_all()
        if box.clickedButton() is orient:
            level = self.viewport.lowest_points_level()
            if level is not None:
                chunk.ground_level = level
                self.viewport.set_ground_level(level)
        self._commit("Scale from GPS")
        self.statusBar().showMessage(f"Scale set from GPS: 1 unit = {fit.scale:.4g} m", 10000)

    def _refresh_all(self) -> None:
        self._refreshing = True
        try:
            self._refresh_all_inner()
        finally:
            self._refreshing = False
        self._sync_graph()  # another chunk, undo, a finished stage: graph and states follow
        self._sync_markers()
        if self._orthos_dialog is not None:
            self._orthos_dialog.set_entries(self._ortho_entries(self.project.active_chunk if self.project else None))

    def _refresh_all_inner(self) -> None:
        self._load_saved_results()
        chunk = self.project.active_chunk if self.project else None
        self.workspace_panel.refresh(self.project)
        self.photos_panel.refresh(chunk)
        self.photos_panel.set_masked(masks.masked_ids(chunk.masks_dir) if chunk is not None else set())
        if self.photos_panel.mode == "details":
            self._fill_photo_stats()
        self._on_photos_selected(self.photos_panel.selected_ids())
        self.quality_panel.refresh(chunk)
        self._drop_stale_segmentation(chunk)
        self._sync_materials(chunk)
        self._sync_precision(chunk)
        classes = self._detail_classes(chunk) if self.act_show_detail.isChecked() else None
        self.viewport.set_mesh_colors(retopology.class_colors(classes) if classes is not None else None, redraw=False)
        self.viewport.refresh(
            chunk,
            self._sparse_clouds.get(chunk.id) if chunk else None,
            self._dense_clouds.get(chunk.id) if chunk else None,
            self._camera_poses.get(chunk.id) if chunk else None,
        )
        self._reapply_material_overlay()
        if self.precision_panel.colour.isChecked():
            self._apply_precision_colours()
        self.properties_panel.clear()
        self._update_action_states()
        self._refresh_sections()
