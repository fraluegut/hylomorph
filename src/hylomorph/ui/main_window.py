"""The main application window: menus, toolbar, docks and viewport."""

from __future__ import annotations

import json
import re
import sys
import time
from pathlib import Path
from typing import ClassVar

import numpy as np
from PySide6.QtCore import QProcess, QSettings, QSize, Qt, QThread, QTimer, Signal
from PySide6.QtGui import (
    QAction,
    QActionGroup,
    QDragEnterEvent,
    QDropEvent,
    QKeySequence,
)
from PySide6.QtWidgets import (
    QApplication,
    QDialog,
    QDialogButtonBox,
    QDockWidget,
    QFileDialog,
    QFormLayout,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QMainWindow,
    QMenu,
    QMessageBox,
    QScrollArea,
    QTabWidget,
    QToolButton,
    QVBoxLayout,
)

from hylomorph import __version__, ai
from hylomorph.core import batch, gcp, provenance
from hylomorph.core import graph as processing_graph
from hylomorph.core.chunk import ReconstructionStatus
from hylomorph.core.exceptions import ImageImportError, ProjectError
from hylomorph.core.image import AlignmentStatus
from hylomorph.core.project import Project
from hylomorph.engines.colmap import mvs, sfm
from hylomorph.engines.colmap.sfm import CameraPose, SparsePointCloud
from hylomorph.reconstruction import (
    masks,
    materials,
    meshing,
    precision,
    retopology,
    segmentation,
    texturing,
)
from hylomorph.resources import sample_photo_paths
from hylomorph.ui import first_run, i18n, lighting, maps, open_project, recent_projects, theme
from hylomorph.ui import markers as markers_ui
from hylomorph.ui.file_dialogs import pick_folder, pick_photos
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
    TaskList,
    TaskManagerPanel,
)
from hylomorph.ui.viewport import Viewport
from hylomorph.ui.window.alignment import AlignmentMixin
from hylomorph.ui.window.batch_flow import BatchFlowMixin
from hylomorph.ui.window.chunks import ChunksMixin
from hylomorph.ui.window.cloud_edit import CloudEditMixin
from hylomorph.ui.window.documents_maps import DocumentsMixin
from hylomorph.ui.window.exports import ExportsMixin
from hylomorph.ui.window.markers_gcp import MarkersMixin
from hylomorph.ui.window.masking import MaskingMixin
from hylomorph.ui.window.materials_view import MaterialsMixin
from hylomorph.ui.window.measure import MeasureMixin
from hylomorph.ui.window.modelling import ModellingMixin
from hylomorph.ui.window.precision_view import PrecisionMixin
from hylomorph.ui.window.sections_view import SectionsMixin
from hylomorph.ui.window.shared import (  # noqa: F401  (re-exported)
    AUTHOR,
    DETAIL_MIN_CONFIDENCE,
    REPOSITORY_URL,
    load_plugins,
    logger,
)
from hylomorph.ui.window.stages import StagesMixin
from hylomorph.ui.window.texture import TextureMixin
from hylomorph.ui.window.tools import ToolsMixin
from hylomorph.ui.workers import StageWorker


class MainWindow(
    StagesMixin,
    AlignmentMixin,
    ModellingMixin,
    MaskingMixin,
    PrecisionMixin,
    TextureMixin,
    BatchFlowMixin,
    ExportsMixin,
    ToolsMixin,
    ChunksMixin,
    MarkersMixin,
    SectionsMixin,
    DocumentsMixin,
    CloudEditMixin,
    MaterialsMixin,
    MeasureMixin,
    QMainWindow,
):
    #: A batch ended: [(chunk name, job kind, status, note)], status done / failed / skipped / cancelled.
    batch_finished = Signal(list)
    #: An Open Project ended (True: opened).
    project_opened = Signal(bool)

    def __init__(self, sample_project: bool = True) -> None:
        super().__init__()
        self.project: Project | None = None
        self._stage_thread: QThread | None = None
        #: While a stage runs: the actions it disabled and whether each was on.
        self._busy_held: dict[QAction, bool] | None = None
        self._stage_worker: StageWorker | None = None
        self._stage_started = 0.0
        self._progress: StageProgressDialog | None = None
        self._step_started = 0.0
        self._stage_estimate: tuple[str, float | dict[str, float]] | None = None  # (key, model)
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
        self._mat_point_site: tuple[int, np.ndarray] | None = (
            None  # (id(cloud), site of each point)
        )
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
        # Scrolled: its controls are wide, and the docks tabbed with it
        # must not keep the viewer narrow for it.
        materials_scroll = QScrollArea()
        materials_scroll.setWidgetResizable(True)
        materials_scroll.setFrameShape(QScrollArea.Shape.NoFrame)
        materials_scroll.setWidget(self.materials_panel)
        materials_dock.setWidget(materials_scroll)
        self.addDockWidget(Qt.DockWidgetArea.RightDockWidgetArea, materials_dock)
        self.tabifyDockWidget(properties_dock, materials_dock)
        from hylomorph.ui.panels.resources_panel import ResourcesPanel, referenced_paths

        self.resources_panel = ResourcesPanel()
        self.resources_panel.project_source = lambda: (
            self.project.processing_dir if self.project else None,
            [
                img.path
                for chunk in self.project.manifest.chunks.values()
                for img in chunk.images.values()
            ]
            if self.project
            else [],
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
        self.graph_editor = GraphEditor(
            None,
            processing_graph.Graph(),
            self._graph_state,
            self._run_graph_jobs,
            get_log=self._node_log,
        )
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
        # Low by default (the tallest tab, the Script Editor, would set it):
        # the viewer comes first; the panels can be dragged taller.
        self.bottom_tabs.setMinimumHeight(120)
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
        self.workspace_panel.chunk_activated.connect(self._unless_busy(self._activate_chunk))
        self.workspace_panel.chunk_add_requested.connect(self._unless_busy(self._add_chunk))
        self.workspace_panel.chunk_rename_requested.connect(self._unless_busy(self._rename_chunk))
        self.workspace_panel.chunk_duplicate_requested.connect(
            self._unless_busy(self._duplicate_chunk)
        )
        self.workspace_panel.chunk_remove_requested.connect(self._unless_busy(self._remove_chunk))
        self.workspace_panel.image_activated.connect(self._show_photo_mask)
        self.workspace_panel.document_requested.connect(self._open_document)
        self.workspace_panel.drawing_rename_requested.connect(
            self._unless_busy(self._rename_kept_drawing)
        )
        self.workspace_panel.drawing_remove_requested.connect(
            self._unless_busy(self._remove_kept_drawing)
        )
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
            selected = (
                [i for i in selected if i != image_id]
                if image_id in selected
                else [*selected, image_id]
            )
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
                stats = photo_stats.photo_stats(
                    chunk.sparse_model_dir, widths, chunk.metres_per_unit
                )
            except Exception as exc:  # noqa: BLE001 — a broken model must not break the panel
                logger.warning("Photo stats: %s", exc)
                stats = {}
            try:
                cache.write_text(
                    json.dumps(
                        {
                            "metres_per_unit": chunk.metres_per_unit,
                            "photos": {k: asdict(v) for k, v in stats.items()},
                        }
                    )
                )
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
        box.setText(
            i18n.catalog(code).get(
                "The new language is used from the next start of Hylomorph.",
                "The new language is used from the next start of Hylomorph.",
            )
        )
        restart = box.addButton(i18n.tr("Restart Now"), QMessageBox.ButtonRole.AcceptRole)
        box.addButton(i18n.tr("Later"), QMessageBox.ButtonRole.RejectRole)
        box.exec()
        if box.clickedButton() is restart and self.close():
            from hylomorph import updates

            launcher = updates.launcher_path()
            program, args = (
                (str(launcher), []) if launcher else (sys.executable, ["-m", "hylomorph.cli.main"])
            )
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
                    label.setStyleSheet(
                        re.sub(
                            r"color: #[0-9A-Fa-f]{6}",
                            f"color: {theme.COLORS['text_secondary']}",
                            label.styleSheet(),
                        )
                    )

    def _show_image_properties(self, image_id: str) -> None:
        chunk = self.project.active_chunk if self.project else None
        if chunk is None:
            return
        image = chunk.images.get(image_id)
        if image is not None:
            self.properties_panel.show_image(image)

    # -- actions ----------------------------------------------------------

    def _build_actions(self) -> None:
        def make(
            text, slot=None, icon_name=None, shortcut=None, tip=None, checkable=False, enabled=True
        ):
            action = QAction(text, self)
            if icon_name:
                action.setIcon(icon(icon_name))
            if shortcut:
                action.setShortcut(QKeySequence(shortcut))
            if slot:
                # triggered(checked) would land in a slot's first optional
                # argument (a path, a settings object…): only a checkable
                # action passes it on.
                action.triggered.connect(
                    slot if checkable else (lambda _checked=False, s=slot: s())
                )
            action.setCheckable(checkable)
            action.setEnabled(enabled)
            if tip or shortcut:
                label = tip or text.rstrip("…")
                keys = action.shortcut().toString(QKeySequence.SequenceFormat.NativeText)
                action.setToolTip(f"{label} ({keys})" if keys else label)
            return action

        # File
        self.act_new = make(
            "New Project", self._new_project, "new_project", QKeySequence.StandardKey.New
        )
        self.act_open = make(
            "Open Project…", self._open_project, "open_project", QKeySequence.StandardKey.Open
        )
        self.act_save = make(
            "Save Project", self._save_project, "save_project", QKeySequence.StandardKey.Save
        )
        self.act_save_as = make(
            "Save Project As…", self._save_project_as, shortcut=QKeySequence.StandardKey.SaveAs
        )
        self.act_exit = make("Exit", self.close, shortcut=QKeySequence.StandardKey.Quit)

        # Workflow (Metashape order and naming; unbuilt stages visible but disabled — never faked)
        self.act_import_photos = make("Add Photos…", self._import_photos, "add_photos")
        self.act_add_folder = make("Add Folder…", self._import_folder, "add_folder")
        self.act_align = make("Align Photos…", self._align_photos, "align_photos")
        self.act_extend_alignment = make(
            "Add Photos to Alignment…",
            self._extend_alignment,
            tip="Align only the photos added since the last alignment, into it: the cameras already aligned "
            "stay where they are, so the region, scale and markers stay valid",
        )
        self.act_quick_look = make(
            "Quick Look After Import",
            checkable=True,
            tip="After photos are imported into an unaligned chunk, align them the quick way in the "
            "background (the window stays usable), so there is something to look at in minutes",
        )
        self.act_quick_look.setChecked(self._quick_look_enabled())
        self.act_quick_look.toggled.connect(self._set_quick_look)
        self.act_enhance = make(
            "Enhance Photos (AI)…",
            self._enhance_photos,
            tip="A new set of the photos with exposure evened out, noise removed, or (for the texture only) "
            "deblurred and upscaled; checked against the alignment",
        )
        self.act_compare_enhancements = make(
            "Compare Enhancements…",
            self._compare_enhancements,
            tip="Reconstruct the photos once per enhancement with the same settings and compare cameras aligned, "
            "reprojection error, points and distances to the control or a reference",
        )
        self.act_build_dense = make("Build Dense Cloud…", self._build_dense_cloud, "point_cloud")
        self.act_build_mesh = make("Build Model…", self._build_mesh, "build_model")
        self.act_build_texture = make("Build Texture…", self._build_texture, "build_texture")
        self.act_build_splats = make(
            "Build Gaussian Splats…",
            self._build_splats,
            tip="3D Gaussian Splatting on the GPU: a photographic view of the scene to look at and fly through "
            "(not a surface: measure on the dense cloud or the model)",
        )
        self.act_splat_surface = make(
            "Use Splat Surface as Model",
            self._use_splat_surface,
            tip="The mesh fused from flat (2DGS) splats becomes the model: smooth walls and floors "
            "where the dense cloud has holes or noise (the previous model stays in the history)",
        )
        self.act_export_splats = make(
            "Export Gaussian Splats…",
            self._export_splats,
            tip="The splats as .ply (SuperSplat, Postshot, Blender…), .spz (compressed, about ten "
            "times smaller) or .splat (web viewers)",
        )
        self.act_clean_splats = make(
            "Clean Gaussian Splats…",
            self._clean_splats,
            tip="Remove floaters, what lies outside the region and what adds least to the photos: "
            "a lighter, cleaner result",
        )
        self.act_clean_model = make(
            "Clean Model…",
            self._clean_model,
            "clean_model",
            tip="A light model: flat walls, ground and roofs become a few flat "
            "triangles with sharp edges; relief keeps its detail",
        )
        self.act_build_dem = make(
            "Build DEM…",
            self._build_dem,
            tip="Digital elevation model: the height of "
            "ground, roofs and trees on a grid seen from above (GeoTIFF)",
        )
        self.act_build_ortho = make(
            "Build Orthomosaic…",
            self._build_orthomosaic,
            tip="An image of the site from the photos with no perspective, true to "
            "scale: from above (a map) or from any side or the current view",
        )
        self.act_floor_plan = make(
            "Sections…",
            self._show_sections,
            tip="Plans and sections: a cutting plane moved through the model, the cut "
            "drawn live (walls, doors, windows when recognised); export SVG / DXF",
        )
        self.act_technical_drawing = make(
            "Technical Drawing…",
            lambda: self._technical_drawing(),
            tip="An elevation drawn as by hand from an orthomosaic seen from a side: outline, steps and creases "
            "of the model, and the shadows of the 45° light that explain its relief",
        )
        self.act_drawing_studio = make(
            "Drawing Studio…",
            self._drawing_studio,
            tip="The model drawn as an elevation or in perspective: outline, structure, ornament and surface "
            "lines, shadows of a light you move, the parts recognised (columns, mouldings, signs…), each "
            "shown, faded or hidden; PNG, SVG and DXF",
        )
        self.act_orthomosaics = make(
            "Orthomosaics…",
            self._show_orthomosaics,
            tip="The chunk's orthomosaics: open, export, rename, delete",
        )
        self.act_graph = make(
            "Processing Graph…",
            self._show_graph,
            shortcut="Ctrl+G",
            tip="The processing as linked nodes (as in Meshroom): engines and settings per "
            "stage, what is done or outdated, compute what is needed",
        )
        self.act_export_flow = make(
            "Export Processing Report…",
            self._export_flow,
            tip="The photos (with fingerprints) and every step with its settings, "
            "engine and results: a flow file anyone can replay, and an HTML report",
        )
        self.act_replay_flow = make(
            "Replay Processing Flow…",
            self._replay_flow,
            tip="Run a recorded flow again on the same original photos",
        )
        self.act_compare_flows = make(
            "Compare Flows…",
            self._compare_flows,
            tip="Two flows side by side: settings that differ and results",
        )
        self.act_show_map = make(
            "Show Map…", self._show_map, tip="The orthomosaic and DEM in a 2D map view"
        )
        self.act_export_dem = make(
            "Export DEM…",
            lambda: self._export_map("dem"),
            tip="GeoTIFF with world file (.tfw) and projection (.prj)",
        )
        self.act_export_ortho = make(
            "Export Orthomosaic…",
            lambda: self._export_map("ortho"),
            tip="GeoTIFF with world file (.tfw) and projection (.prj)",
        )
        self.act_report = make(
            "Accuracy Report…",
            self._export_report,
            tip="PDF as Metashape's processing report: survey data, image overlap, camera "
            "calibration, camera and ground control errors, products, processing steps",
        )
        self.act_export_points = make(
            "Export Points…",
            self._export_points,
            tip="The dense cloud or tie points in map coordinates: LAS / LAZ (with the "
            "coordinate system), PLY, XYZ",
        )
        self.act_export_tiles = make(
            "Export Tiled Model…",
            self._export_tiles,
            tip="The textured model as Cesium 3D Tiles (levels of detail, georeferenced): "
            "for CesiumJS, Cesium ion, QGIS, Unreal / Unity",
        )
        self.act_build_panorama = make(
            "Build Panorama…",
            self._build_panorama,
            tip="Stitch photos taken turning on the spot into one image (spherical, cylindrical or flat); "
            "needs no alignment",
        )
        self.act_photometric = make(
            "Photometric Stereo…",
            self._photometric_stereo,
            tip="Normal map, albedo and height map from photos taken from one spot under lights from known "
            "directions (a light file, or a chrome sphere in the photos)",
        )
        self.unimplemented_workflow = [self.act_export_tiles, self.act_build_panorama]
        self.act_calibrate_lens = make(
            "Calibrate Lens (Chessboard)…",
            self._calibrate_lens,
            tip="Focal length and distortion from photos of a printed chessboard; used when aligning photos "
            "from the same camera (held fixed, or as a start)",
        )
        self.act_detect_targets = make(
            "Detect Coded Targets…",
            self._detect_targets,
            tip="Find printed AprilTag / ArUco targets in the photos: markers placed automatically; with their "
            "printed size, the model's real size",
        )
        self.act_print_targets = make(
            "Save Printable Targets…",
            self._print_targets,
            tip="PNG targets to print (AprilTag 36h11 by default)",
        )
        self.act_farm = make(
            "Submit Batch to Render Farm…",
            self._submit_to_farm,
            tip="Run the batch on a render farm (Deadline, SLURM) or another machine: the "
            "command line with the saved project and batch",
        )
        self.act_import_video = make(
            "Import Video…",
            self._import_video,
            tip="Photos from a video: the sharpest frame of each stretch, skipping where the camera stands still "
            "(as Meshroom's keyframe selection)",
        )
        self.act_export_cameras = make(
            "Export Cameras…",
            self._export_cameras,
            tip="The aligned cameras for 3D and compositing programs (matchmoving): USD, a Blender script, a "
            "Nuke .chan; optionally the photos undistorted",
        )
        self.act_merge_brackets = make(
            "Merge Exposure Brackets…",
            self._merge_brackets,
            tip="Fuse each bracket of exposures (found from the EXIF) into one photo with detail in shadows "
            "and highlights: a new chunk with the fused photos",
        )
        self.act_add_chunk = make(
            "Add Chunk", self._add_chunk, tip="A new, empty chunk (made active)"
        )
        self.act_align_chunks = make(
            "Align Chunks…",
            self._align_chunks,
            tip="Put chunks in one frame: by shared photos, markers or georeference",
        )
        self.act_merge_chunks = make(
            "Merge Chunks…",
            self._merge_chunks,
            tip="A new chunk from aligned chunks: photos, one alignment, dense clouds, markers",
        )
        self.unimplemented_chunks = [
            self.act_add_chunk,
            self.act_align_chunks,
            self.act_merge_chunks,
        ]
        self.act_batch = make(
            "Batch Process…",
            self._batch_process,
            icon_name="batch",
            tip="Run a list of jobs (align, dense cloud, model, texture, DEM, "
            "orthomosaic, export…) unattended",
        )
        self.act_optimize = make(
            "Optimize Cameras…",
            lambda: self._optimize_cameras(),
            tip="Adjust cameras and calibration with the control markers (Control tab)",
        )
        self.act_refine = make(
            "Refine Mesh…",
            self._refine_mesh,
            tip="Move the model's surface to where the photos agree best (photo-consistency): "
            "sharper edges and detail; the model is subdivided where it is coarse",
        )

        # Edit
        self.act_undo = make(
            "Undo", self._undo, shortcut=QKeySequence.StandardKey.Undo, enabled=False
        )
        self.act_redo = make("Redo", self._redo, shortcut="Ctrl+Y", enabled=False)
        self.act_redo.setShortcuts([QKeySequence("Ctrl+Y"), QKeySequence("Ctrl+Shift+Z")])
        self.act_history = make(
            "History…", self._show_history, tip="Every step, to go back or forward"
        )
        self.act_photo_copies = make(
            "Photo Copies (lighter files)…",
            self._photo_copies,
            tip="Reduced copies of the photos; the originals are never changed",
        )
        self.act_free_space = make(
            "Free Disk Space…", self._free_disk_space, tip="Delete results no history step uses"
        )
        self.act_clean = make(
            "Clean Floating Points…",
            self._clean_floating_points,
            tip="Find noise and small blobs floating in the air, show them in red, "
            "and delete them (undoable)",
        )
        self.act_delete = make(
            "Delete Selection",
            self.viewport.delete_selection,
            "delete",
            "Del",
            "Delete selected points",
        )

        # Model: navigation/selection tools (exclusive) and viewport overlays
        self.act_navigate = make(
            "Navigation",
            lambda: self.viewport.set_tool_mode("navigate"),
            "navigate",
            "V",
            checkable=True,
        )
        self.act_select_rect = make(
            "Rectangle Selection",
            lambda: self.viewport.set_tool_mode("select"),
            "select_rect",
            "M",
            checkable=True,
        )
        self.act_move_region = make(
            "Move Region",
            lambda: self.viewport.set_tool_mode("move_region"),
            "move_region",
            "G",
            "Move Region — drag anywhere to move the box",
            checkable=True,
        )
        self.act_pick_surface = make(
            "Pick Surface",
            self._activate_pick_surface,
            "pick_surface",
            "S",
            "Pick Surface — click a wall, the ground or a tree to highlight it "
            "(detects surfaces the first time)",
            checkable=True,
        )
        self.act_measure = make(
            "Measure Distance",
            self._activate_measure,
            "measure",
            "D",
            "Measure Distance — click two points",
            checkable=True,
        )
        self.act_paint_material = make(
            "Paint Material",
            self._activate_paint_material,
            "paint",
            "P",
            "Paint Material — drag on the cloud to mark examples of the material "
            "selected in the Materials panel",
            checkable=True,
        )
        self.act_scale_gps = make(
            "Scale && Orient from GPS…",
            self._scale_from_gps,
            tip="Real size (metres) and up/north from the photos' GPS positions",
        )
        self.act_scale_measure = make(
            "Set Scale from Measurement…",
            self._scale_from_measurement,
            tip="Give the real length of the last measured distance",
            enabled=False,
        )
        self.act_navigate.setChecked(True)
        tool_group = QActionGroup(self)
        tool_group.setExclusive(True)
        tool_group.addAction(self.act_navigate)
        tool_group.addAction(self.act_select_rect)
        tool_group.addAction(self.act_move_region)
        tool_group.addAction(self.act_pick_surface)
        tool_group.addAction(self.act_measure)
        tool_group.addAction(self.act_paint_material)
        self.act_detect_surfaces = make(
            "Detect Surfaces && Vegetation",
            self._detect_surfaces,
            "surfaces",
            tip="Find walls, ground, roofs and trees in the point cloud "
            "and colour the cloud by them",
        )
        self.act_show_surfaces = make(
            "Colour by Surface",
            self._toggle_surface_colours,
            checkable=True,
            tip="Show the detected surfaces instead of the photo colours",
        )
        self.act_refine_surface = make(
            "Refine Picked Surface…",
            self._refine_surface,
            "refine_surface",
            tip="Rebuild the dense cloud of the picked wall/roof at full detail, "
            "from the photos that see it best",
        )
        self.act_select_vegetation = make(
            "Select Vegetation",
            self._select_vegetation,
            tip="Highlight the points detected as trees and bushes (Delete removes them)",
        )

        def overlay(text, icon_name, key, kwarg, tip):
            action = make(text, icon_name=icon_name, shortcut=key, tip=tip, checkable=True)
            action.setChecked(True)
            action.toggled.connect(
                lambda checked: self.viewport.set_overlay_visibility(**{kwarg: checked})
            )
            return action

        self.act_show_gimbal = overlay(
            "Rotate Object", "rotate_object", "T", "trackball", "Rotate Object — drag a gimbal ring"
        )
        self.act_show_region = overlay(
            "Resize Region",
            "region",
            "R",
            "region",
            "Show/resize region — drag a corner, or the orange center to move",
        )
        self.act_show_cameras = overlay(
            "Show Cameras", "show_cameras", "C", "cameras", "Show Cameras"
        )
        self.act_show_colors = make(
            "Colour",
            icon_name="colors",
            shortcut="K",
            checkable=True,
            tip="Colour (K) — off shows points, model and texture in grey, "
            "to judge the shape alone",
        )
        self.act_show_colors.setChecked(True)
        self.act_show_colors.toggled.connect(self.viewport.set_show_colors)
        self.act_material_shading = make(
            "Material Shading",
            checkable=True,
            tip="Light the textured model as materials, like Blender's Eevee: gloss and metal respond to "
            "the angle of view under a sky and a sun. Off: the photos' own lighting, unlit",
        )
        self.act_material_shading.toggled.connect(self.viewport.set_material_shading)
        self._update_material_source()
        self.act_adaptive_points = make(
            "Adaptive Point Size",
            checkable=True,
            tip="Points as wide as the gaps between them, so thin parts of a cloud read as surface at any "
            "zoom; off: a fixed size on screen",
        )
        adaptive = QSettings("Hylomorph", "Hylomorph Studio").value(
            "view/adaptive_point_size", True, type=bool
        )
        self.act_adaptive_points.setChecked(adaptive)
        self.viewport.set_adaptive_point_size(adaptive)
        self.act_adaptive_points.toggled.connect(self.viewport.set_adaptive_point_size)
        self.act_adaptive_points.toggled.connect(
            lambda on: QSettings("Hylomorph", "Hylomorph Studio").setValue(
                "view/adaptive_point_size", bool(on)
            )
        )
        self.act_fly = make(
            "Fly Mode",
            shortcut="F",
            checkable=True,
            tip="Fly through the scene: W/S forward and back, A/D sideways, Q/E down and up, "
            "Shift faster, wheel sets the speed, left-drag looks around; Esc leaves",
        )
        self.act_fly.toggled.connect(self.viewport.set_fly_mode)
        self.viewport.fly_mode_changed.connect(self.act_fly.setChecked)
        self.act_wireframe = make(
            "Wireframe",
            shortcut="W",
            checkable=True,
            tip="Wireframe (W) — draw the model's triangles",
        )
        self.act_wireframe.toggled.connect(self.viewport.set_wireframe)
        self.act_show_detail = make(
            "Colour by Detail",
            checkable=True,
            enabled=False,
            tip="Show what Clean Model kept: flat (blue), edges (yellow), corners "
            "(orange), relief (red), free shapes (grey), vegetation (green)",
        )
        self.act_show_detail.toggled.connect(self._toggle_detail_colours)
        self.act_import_masks = make(
            "Import Masks…",
            self._import_masks,
            tip="Mask parts of the photos (background, sky, people): from the model, "
            "the region, mask files or the photos' alpha",
        )
        self.act_show_masks = make(
            "Show Masks…", self._show_masks, tip="The photos with their masked parts shaded"
        )
        self.act_use_masks = make(
            "Apply Masks in Processing",
            checkable=True,
            tip="Masked areas give no tie points (Align), no dense points and no texture",
        )
        self.act_use_masks.setChecked(True)
        self.act_use_masks.toggled.connect(self._set_masks_enabled)
        self.act_clear_masks = make(
            "Clear Masks", self._clear_masks, tip="Remove all masks (Undo brings them back)"
        )
        self.act_analyse_precision = make(
            "Analyse Precision",
            self._analyse_precision,
            tip="Which zones are measured well and which poorly: photos per point, "
            "pixel size, view angles, noise and estimated precision",
        )
        self.precision_panel.analyse_requested.connect(self._analyse_precision)
        self.precision_panel.measure_changed.connect(lambda _m: self._update_precision_view())
        self.precision_panel.colour_toggled.connect(self._toggle_precision_colours)
        self.precision_panel.select_requested.connect(self._select_imprecise)
        self.precision_panel.threshold.editingFinished.connect(
            lambda: self._zone_target_changed(self.precision_panel.threshold.value())
        )
        # What the viewport shows (Metashape's view buttons); exclusive.
        self.display_actions = {
            mode: make(
                label,
                lambda checked=False, m=mode: self._set_display_mode(m),
                icon_name,
                shortcut,
                tip,
                checkable=True,
            )
            for mode, label, icon_name, shortcut, tip in (
                (
                    "tie_points",
                    "Tie Points",
                    "view_tie_points",
                    None,
                    "Show tie points (sparse cloud)",
                ),
                (
                    "dense_cloud",
                    "Dense Cloud",
                    "view_dense_cloud",
                    None,
                    "Show the dense point cloud",
                ),
                ("solid", "Model Solid", "view_solid", None, "Show the 3D model, shaded"),
                (
                    "textured",
                    "Model Textured",
                    "textured",
                    "X",
                    "Show the 3D model with its texture",
                ),
                (
                    "splats",
                    "Gaussian Splats",
                    None,
                    None,
                    "Show the Gaussian splats (fly through with F)",
                ),
            )
        }
        display_group = QActionGroup(self)
        display_group.setExclusive(True)
        for action in self.display_actions.values():
            display_group.addAction(action)
        self.display_actions["tie_points"].setChecked(True)
        self.act_reset_region = make(
            "Fit Region to Main Body",
            self.viewport.reset_region,
            tip="Fit the region to the bulk of the reconstruction, "
            "leaving far-off stray points out",
        )
        self.act_fit_region_all = make(
            "Fit Region to Everything",
            lambda: self.viewport.reset_region(everything=True),
            tip="Fit the region around every point and the model: nothing left out",
        )
        self.act_remove_region = make(
            "Remove Region",
            self._remove_region,
            tip="No region: everything is shown and nothing is clipped "
            "(Resize Region or a Fit brings one back)",
        )

        self.act_zoom_in = make("Zoom In", lambda: self.viewport.zoom(0.8), "zoom_in", "+")
        self.act_zoom_out = make("Zoom Out", lambda: self.viewport.zoom(1.25), "zoom_out", "-")
        self.act_reset_view = make("Reset View", self.viewport.reset_view, "reset_view", "0")
        self.act_center_view = make(
            "Center View",
            lambda: self.viewport.center_view(None),
            tip="Orbit around the middle of the region (right-click a point: around it)",
        )
        self.act_orthographic = make(
            "Orthographic",
            lambda: self.viewport.set_orthographic(not self.viewport.orthographic),
            shortcut="5",
            tip="Perspective / orthographic projection (no perspective: parallel lines stay parallel)",
        )
        self.act_orthographic.setCheckable(True)
        self.viewport.projection_changed.connect(self.act_orthographic.setChecked)
        self.view_actions = {
            name: make(
                i18n.tr(label, "view"),
                lambda checked=False, n=name: self.viewport.set_view(n),
                icon_name,
                tip=i18n.tr(label, "view"),
            )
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
        self.act_ground_lowest = make(
            "Ground to Lowest Points",
            self._ground_to_lowest,
            tip="Move the ground grid down (or up) to just under the model. "
            "You can also drag the orange handles on the grid's edges.",
        )
        self.act_ground_reset = make("Reset Ground Height", lambda: self._set_ground_level(0.0))
        self.act_roi = make("Set Region of Interest…", self._set_region_of_interest)

        self.act_detect_materials = make(
            "Detect Materials",
            self._detect_materials,
            "materials",
            tip="Recognise metal, wood, sand, plaster, tiles… on the dense cloud "
            "from the photos (DINOv2 + SigLIP, on the GPU)",
        )
        self.act_show_materials = make(
            "Colour by Material",
            self._toggle_material_colours,
            checkable=True,
            tip="Show the materials instead of the photo colours (darker = less sure)",
        )
        self.act_reclassify_materials = make(
            "Reclassify Materials",
            self._reclassify_materials,
            tip="Learn from the painted examples and label the model again",
        )
        self.act_build_pbr = make(
            "Build PBR Textures…",
            self._build_pbr,
            tip="A tileable texture set per material (colour, normal, roughness, height) "
            "at real scale, from the photos — for Blender",
        )
        self.act_show_pbr = make(
            "Show PBR Textures", self._show_pbr_results, tip="Preview the last PBR texture sets"
        )
        self.act_export_blender = make(
            "Export Model for Blender…",
            self._export_for_blender,
            tip="glTF model in metres with one PBR material per material found, "
            "plus a Blender script that sets the materials up",
        )
        self.experimental_menus = [
            make(label, tip="Experimental — not implemented yet", enabled=False)
            for label in ("Image Segmentation", "Semantic Segmentation", "Depth Estimation")
        ]

    def _build_menus(self) -> None:
        menubar = self.menuBar()

        file_menu = menubar.addMenu("&File")
        file_menu.addActions([self.act_new, self.act_open, self.act_save, self.act_save_as])
        self.act_references = QAction("Reference Saves…", self)
        self.act_references.setToolTip(
            "Go back to the project as it was before a main stage (kept automatically)"
        )
        self.act_references.triggered.connect(self._show_reference_saves)
        file_menu.addAction(self.act_references)
        file_menu.addSeparator()
        file_menu.addActions([self.act_import_photos, self.act_add_folder, self.act_import_video])
        file_menu.addSeparator()
        file_menu.addActions(
            [self.act_export_blender, self.act_export_cameras, self.act_export_splats]
        )
        file_menu.addActions(
            [
                self.act_export_points,
                self.act_export_tiles,
                self.act_export_dem,
                self.act_export_ortho,
                self.act_report,
            ]
        )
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
        view_menu.addActions(
            [
                self.act_zoom_in,
                self.act_zoom_out,
                self.act_reset_view,
                self.act_center_view,
                self.act_orthographic,
                self.act_fly,
            ]
        )
        predefined = view_menu.addMenu("Predefined Views")
        predefined.addActions(list(self.view_actions.values()))
        view_menu.addSeparator()
        view_menu.addActions(list(self.display_actions.values()))
        view_menu.addActions(
            [
                self.act_show_colors,
                self.act_adaptive_points,
                self.act_material_shading,
                self.act_wireframe,
                self.act_show_detail,
            ]
        )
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
        saved = QSettings("Hylomorph", "Hylomorph Studio").value(
            "view/lighting", lighting.DEFAULT_LEVEL
        )
        if saved not in lighting.LEVELS:
            saved = lighting.DEFAULT_LEVEL
        for name, value in lighting.LEVELS.items():
            action = QAction(name, self, checkable=True)
            action.setChecked(name == saved)
            action.triggered.connect(
                lambda _checked=False, n=name, v=value: self._set_lighting(n, v)
            )
            light_group.addAction(action)
            light_menu.addAction(action)
        self.viewport.set_light_strength(lighting.LEVELS[saved])
        view_menu.addSeparator()
        panes = view_menu.addMenu("Panes")
        for dock in self._docks.values():
            panes.addAction(dock.toggleViewAction())

        workflow_menu = menubar.addMenu("&Workflow")
        self._workflow_menu = workflow_menu
        workflow_menu.addActions(
            [self.act_import_photos, self.act_add_folder, self.act_import_video]
        )
        workflow_menu.addAction(self.act_quick_look)
        workflow_menu.addSeparator()
        workflow_menu.addAction(self.act_enhance)
        # Processing order: tie points -> dense cloud -> model -> texture.
        workflow_menu.addActions(
            [
                self.act_align,
                self.act_extend_alignment,
                self.act_build_dense,
                self.act_build_mesh,
                self.act_clean_model,
                self.act_build_texture,
                self.act_build_splats,
                self.act_clean_splats,
                self.act_splat_surface,
            ]
        )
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
            [
                self.act_navigate,
                self.act_select_rect,
                self.act_move_region,
                self.act_pick_surface,
                self.act_measure,
            ]
        )
        model_menu.addSeparator()
        model_menu.addActions([self.act_show_gimbal, self.act_show_region])
        region_menu = model_menu.addMenu("Region")
        region_menu.addActions(
            [self.act_reset_region, self.act_fit_region_all, self.act_remove_region]
        )
        model_menu.addSeparator()
        model_menu.addActions([self.act_clean, self.act_delete])
        model_menu.addSeparator()
        model_menu.addActions(
            [
                self.act_detect_surfaces,
                self.act_show_surfaces,
                self.act_select_vegetation,
                self.act_refine_surface,
            ]
        )
        model_menu.addSeparator()
        model_menu.addActions([self.act_clean_model, self.act_show_detail, self.act_wireframe])
        model_menu.addSeparator()
        model_menu.addAction(self.act_analyse_precision)

        tools_menu = menubar.addMenu("&Tools")
        tools_menu.addActions(
            [self.act_ground_plane, self.act_ground_lowest, self.act_ground_reset, self.act_roi]
        )
        tools_menu.addSeparator()
        tools_menu.addActions([self.act_measure, self.act_scale_gps, self.act_scale_measure])
        tools_menu.addSeparator()
        tools_menu.addActions(
            [
                self.act_clean,
                self.act_detect_surfaces,
                self.act_analyse_precision,
                self.act_floor_plan,
                self.act_technical_drawing,
                self.act_drawing_studio,
            ]
        )
        tools_menu.addSeparator()
        masks_menu = tools_menu.addMenu("Masks")
        masks_menu.addActions(
            [self.act_import_masks, self.act_show_masks, self.act_use_masks, self.act_clear_masks]
        )
        tools_menu.addSeparator()
        tools_menu.addActions(
            [
                self.act_photo_copies,
                self.act_enhance,
                self.act_compare_enhancements,
                self.act_merge_brackets,
                self.act_free_space,
            ]
        )
        tools_menu.addSeparator()
        tools_menu.addActions(
            [self.act_calibrate_lens, self.act_detect_targets, self.act_print_targets]
        )
        tools_menu.addSeparator()
        tools_menu.addAction(self.act_compare_flows)
        tools_menu.addSeparator()
        tools_menu.addActions([self.act_optimize, self.act_refine])

        ai_menu = menubar.addMenu("&AI")
        ai_menu.addActions(
            [
                self.act_detect_materials,
                self.act_show_materials,
                self.act_paint_material,
                self.act_reclassify_materials,
                self.act_build_pbr,
                self.act_show_pbr,
            ]
        )
        ai_menu.addSeparator()
        ai_menu.addActions(self.experimental_menus)
        ai_menu.addSeparator()
        self.act_ai_control = QAction("Allow AI Control", self, checkable=True)
        self.act_ai_control.setToolTip(
            "Let an AI model connected through MCP (hylomorph mcp) drive this window: "
            "open projects, add photos, run steps. Off until you turn it on."
        )
        self.act_ai_control.toggled.connect(self._set_ai_control)
        ai_menu.addAction(self.act_ai_control)
        self.act_ai_connect = QAction("Connect an AI Model…", self)
        self.act_ai_connect.triggered.connect(self._show_ai_connect)
        ai_menu.addAction(self.act_ai_connect)

        help_menu = menubar.addMenu("&Help")
        self._help_menu = help_menu
        self.act_guide = QAction("Guide…", self)
        self.act_guide.setShortcut(QKeySequence("F1"))
        self.act_guide.triggered.connect(self._show_guide)
        help_menu.addAction(self.act_guide)
        self.act_tour = QAction("Guided Tour", self)
        self.act_tour.setToolTip("Lights each button of a first project, one at a time")
        self.act_tour.triggered.connect(self.start_tour)
        help_menu.addAction(self.act_tour)
        help_menu.addSeparator()
        self.act_check_updates = QAction("Check for Updates…", self)
        self.act_check_updates.triggered.connect(lambda: self.check_for_updates(quiet=False))
        help_menu.addAction(self.act_check_updates)
        self.act_updates_at_start = QAction("Check for Updates at Start", self, checkable=True)
        self.act_updates_at_start.setToolTip(
            "Look for a newer version each time Hylomorph opens (a small request to GitHub)"
        )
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

    # -- AI control (MCP) -------------------------------------------------------

    def _set_ai_control(self, on: bool) -> None:
        """Start or stop the host an MCP server talks to (hylomorph.automation)."""
        from hylomorph.automation.host import Host

        host = getattr(self, "_ai_host", None)
        if on and host is None:
            host = Host(self, mode="window")
            try:
                host.start()
            except RuntimeError as exc:
                host.deleteLater()
                self.act_ai_control.blockSignals(True)
                self.act_ai_control.setChecked(False)
                self.act_ai_control.blockSignals(False)
                QMessageBox.warning(self, "Allow AI Control", str(exc))
                return
            host.connected.connect(self._show_ai_state)
            self._ai_host = host
            self._show_ai_state(False)
        elif not on and host is not None:
            host.stop()
            host.deleteLater()
            self._ai_host = None
            label = getattr(self, "_ai_label", None)
            if label is not None:
                label.hide()

    def _show_ai_state(self, connected: bool) -> None:
        from PySide6.QtWidgets import QLabel

        label = getattr(self, "_ai_label", None)
        if label is None:
            label = QLabel(self)
            self.statusBar().addPermanentWidget(label)
            self._ai_label = label
        label.setText(i18n.tr("AI connected") if connected else i18n.tr("AI control on"))
        label.setStyleSheet("color: #FF7A1A; padding: 0 6px;" if connected else "padding: 0 6px;")
        label.show()

    def _show_ai_connect(self) -> None:
        """How to add Hylomorph to an MCP client, with this installation's command."""
        import shlex

        from PySide6.QtWidgets import QPlainTextEdit

        command = [sys.executable, "-m", "hylomorph.cli.main", "mcp"]
        desktop = (
            '{\n  "mcpServers": {\n    "hylomorph": {\n'
            f'      "command": {json.dumps(command[0])},\n'
            f'      "args": {json.dumps(command[1:])}\n'
            "    }\n  }\n}"
        )
        text = (
            "Claude Code:\n"
            f"  claude mcp add hylomorph -- {shlex.join(command)}\n\n"
            "Claude Desktop (claude_desktop_config.json) and other MCP clients:\n"
            f"{desktop}\n\n"
            "With this window open, turn on AI > Allow AI Control: the model then works "
            "here, in front of you. With no window open, it starts a Hylomorph without one."
        )
        dialog = QDialog(self)
        dialog.setWindowTitle("Connect an AI Model")
        dialog.resize(640, 380)
        box = QPlainTextEdit(text, dialog)
        box.setReadOnly(True)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Close, dialog)
        buttons.rejected.connect(dialog.reject)
        copy = buttons.addButton("Copy", QDialogButtonBox.ButtonRole.ActionRole)
        copy.clicked.connect(lambda: QApplication.clipboard().setText(text))
        layout = QVBoxLayout(dialog)
        layout.addWidget(box)
        layout.addWidget(buttons)
        dialog.exec()

    # -- first show: layout, memory watch, tour ---------------------------------

    def showEvent(self, event) -> None:
        super().showEvent(event)
        if getattr(self, "_shown_once", False):
            return
        self._shown_once = True
        from hylomorph.ui import memory_guard

        self._recovery_timer = QTimer(self)
        self._recovery_timer.setInterval(self.RECOVERY_EVERY * 1000)
        self._recovery_timer.timeout.connect(self._save_recovery)
        self._recovery_timer.start()
        self._ram_watcher = memory_guard.RamWatcher(self, self._save_project)
        self._ram_watcher.eased.connect(
            lambda: self.statusBar().showMessage("Memory has eased: you can go on", 10000)
        )
        QTimer.singleShot(0, self._initial_layout)
        QTimer.singleShot(600, self._offer_tour)

    def _initial_layout(self) -> None:
        """The viewer gets most of the window: side panels narrow, the
        bottom panels low (each can still be dragged wider)."""
        w, h = max(self.width(), 800), max(self.height(), 600)
        side = [d for d in (self._docks["workspace"],) if d.isVisible()]
        right = [
            d
            for d in (self._docks["properties"], self._docks["materials"], self._docks["resources"])
            if d.isVisible() and not d.visibleRegion().isEmpty()
        ]
        docks, sizes = [], []
        if side:
            docks.append(side[0])
            sizes.append(max(220, int(w * 0.15)))
        if right:
            docks.append(right[0])
            sizes.append(max(240, int(w * 0.17)))
        if docks:
            self.resizeDocks(docks, sizes, Qt.Orientation.Horizontal)
        if self._docks["bottom"].isVisible():
            self.resizeDocks(
                [self._docks["bottom"]], [max(170, int(h * 0.2))], Qt.Orientation.Vertical
            )

    def _offer_tour(self) -> None:
        from hylomorph.ui import guide

        if guide.tour_offered() or self.headless:
            return
        guide.set_tour_offered()
        answer = QMessageBox.question(
            self,
            "Guided Tour",
            "Would you like a short guided tour? It lights each button of a first "
            "project, one at a time. (Help > Guided Tour starts it at any time.)",
        )
        if answer == QMessageBox.StandardButton.Yes:
            self.start_tour()

    def start_tour(self) -> None:
        from hylomorph.ui import guide

        old = getattr(self, "_tour", None)
        if old is not None:
            try:
                old.close()
            except RuntimeError:
                pass
        self._tour = guide.TourOverlay(self, guide.standard_steps(self))
        self._tour.start()

    def _show_guide(self) -> None:
        from hylomorph.ui import guide

        guide.GuideDialog(self, self.start_tour).exec()

    def _show_reference_saves(self) -> None:
        """The reference saves, newest first; one brings the project back
        to that state (an undo step, so it can be undone)."""
        from PySide6.QtWidgets import QDialog, QDialogButtonBox, QListWidget, QVBoxLayout

        from hylomorph.core import references

        if self.project is None:
            return
        if self._stage_thread is not None:
            self._notice("Reference Saves", "Wait for the running stage to end.")
            return
        refs = references.listed(self.project)
        if not refs:
            self._notice(
                "Reference Saves",
                "No reference saves yet. One is kept before each main stage once the "
                "project has been saved.",
            )
            return
        dialog = QDialog(self)
        dialog.setWindowTitle("Reference Saves")
        dialog.resize(460, 360)
        items = QListWidget(dialog)
        for ref in refs:
            items.addItem(f"{ref.when}   {ref.label}")
        items.setCurrentRow(0)
        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel, dialog
        )
        buttons.button(QDialogButtonBox.StandardButton.Ok).setText("Restore")
        buttons.accepted.connect(dialog.accept)
        buttons.rejected.connect(dialog.reject)
        items.itemDoubleClicked.connect(lambda _item: dialog.accept())
        layout = QVBoxLayout(dialog)
        layout.addWidget(items)
        layout.addWidget(buttons)
        if dialog.exec() != QDialog.DialogCode.Accepted.value or items.currentRow() < 0:
            return
        ref = refs[items.currentRow()]
        try:
            state = references.state(ref, self.project)
        except (OSError, ValueError, KeyError) as exc:
            QMessageBox.critical(self, "Reference Saves", f"Could not read {ref.path}: {exc}")
            return
        self.project.restore(state)
        self.project.commit(f"Restore reference save ({ref.label})")  # undoable
        self._load_saved_results()
        self._refresh_all()
        self._update_history_actions()
        self.statusBar().showMessage(f"Restored: {ref.when} {ref.label}", 8000)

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
            model_dir = (
                chunk.sparse_model_dir
                if chunk.sparse_cloud_status == ReconstructionStatus.BUILT
                else None
            )
            loaded = (
                self._cached(("sparse", model_dir), lambda d=model_dir: sfm.load_alignment(Path(d)))
                if model_dir
                else None
            )
            if loaded is None:
                if model_dir:
                    logger.warning("%s: the alignment %s is missing on disk", chunk.name, model_dir)
                    chunk.sparse_cloud_status = ReconstructionStatus.NOT_BUILT
                self._sparse_clouds.pop(chunk.id, None)
                self._camera_poses.pop(chunk.id, None)
            else:
                self._sparse_clouds[chunk.id], self._camera_poses[chunk.id] = loaded

            dense_path = (
                chunk.dense_cloud_path
                if chunk.dense_cloud_status == ReconstructionStatus.BUILT
                else None
            )
            dense = (
                self._cached(
                    ("dense", dense_path), lambda d=dense_path: mvs.load_dense_cloud(Path(d))
                )
                if dense_path
                else None
            )
            if dense is None:
                if dense_path:
                    logger.warning(
                        "%s: the dense cloud %s is missing on disk", chunk.name, dense_path
                    )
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
            self._save_recovery()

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
            step = provenance.make_step(
                "Set Scale",
                {"metres_per_unit": chunk.metres_per_unit},
                None,
                time.time(),
                0.0,
                None,
                {"from": label},
            )
        elif label == "Choose photos for alignment":
            photo_set = chunk.photo_sets.get(chunk.active_photo_set)
            step = provenance.make_step(
                "Photo Copy",
                {"max_size": photo_set.max_size if photo_set else -1},
                None,
                time.time(),
                0.0,
                None,
                {"photos": photo_set.label if photo_set else "originals"},
            )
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
            QMessageBox.information(
                self, "Undo", "Wait for the running stage to finish (or cancel it)."
            )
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
            item = QListWidgetItem(
                f"{time.strftime('%d/%m %H:%M:%S', time.localtime(timestamp))}   {label}"
            )
            if current:
                font = item.font()
                font.setBold(True)
                item.setFont(font)
                item.setText(item.text() + "   ← current")
            listing.addItem(item)
        listing.scrollToBottom()
        layout.addRow(
            QLabel(
                "Double-click a step to return to it. Nothing is lost: you can move forward again."
            )
        )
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
        if (
            chunk.sparse_cloud_status == ReconstructionStatus.BUILT
            and chunk.id in self._sparse_clouds
        ):
            modes.add("tie_points")
        if (
            chunk.dense_cloud_status == ReconstructionStatus.BUILT
            and chunk.id in self._dense_clouds
        ):
            modes.add("dense_cloud")
        if chunk.mesh_status == ReconstructionStatus.BUILT and chunk.mesh_path:
            modes.add("solid")
            if chunk.texture_status == ReconstructionStatus.BUILT:
                modes.add("textured")
        if (
            chunk.splats_status == ReconstructionStatus.BUILT
            and chunk.splats_path
            and Path(chunk.splats_path).exists()
            and modes & {"tie_points", "dense_cloud"}
        ):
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

    #: Ask before closing or replacing a project with unsaved changes
    #: (tests turn it off: nobody would answer).
    ASK_UNSAVED = "project/ask_unsaved"
    #: Seconds between saves of the state for recovery after a crash.
    RECOVERY_EVERY = 120

    def _keep_or_drop_changes(self, doing: str) -> bool:
        """Before closing or replacing the project: if it has unsaved
        changes, offer to save them. False: the user cancelled."""
        project = getattr(self, "project", None)
        if project is None or not project.has_unsaved_changes or self.headless:
            return True
        if not QSettings("Hylomorph", "Hylomorph Studio").value(self.ASK_UNSAVED, True, type=bool):
            return True
        answer = QMessageBox.question(
            self,
            i18n.tr("Unsaved changes"),
            i18n.tr("Save the changes to {name} before you {doing}?").format(
                name=project.name, doing=i18n.tr(doing)
            ),
            QMessageBox.StandardButton.Save
            | QMessageBox.StandardButton.Discard
            | QMessageBox.StandardButton.Cancel,
            QMessageBox.StandardButton.Save,
        )
        if answer == QMessageBox.StandardButton.Save:
            self._save_project()
            return not project.has_unsaved_changes
        if answer == QMessageBox.StandardButton.Discard:
            project.discard_recovery()
            return True
        return False

    def _save_recovery(self) -> None:
        """The state, unsaved changes included, to the project's recovery
        file: offered back if the program ends without saving."""
        project = getattr(self, "project", None)
        if project is not None and project.has_unsaved_changes:
            project.save_recovery()

    def _offer_recovery(self) -> None:
        """Changes a crash left in the recovery file, offered back."""
        project = self.project
        found = project.recovery() if project is not None else None
        if found is None or self.headless:
            return
        when, state = found
        stamp = time.strftime("%Y-%m-%d %H:%M", time.localtime(when))
        answer = QMessageBox.question(
            self,
            i18n.tr("Recover unsaved changes"),
            i18n.tr(
                "Hylomorph closed without saving changes made to {name} (last kept at "
                "{when}). Recover them?"
            ).format(name=project.name, when=stamp),
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.Yes,
        )
        if answer == QMessageBox.StandardButton.Yes:
            project.restore(state)
            project.commit("Recovered unsaved changes")
            self._refresh_all()
            self._update_history_actions()
            self.statusBar().showMessage(
                i18n.tr("Unsaved changes recovered: save to keep them"), 15000
            )
        else:
            project.discard_recovery()

    def closeEvent(self, event) -> None:
        if not self._keep_or_drop_changes("close"):
            event.ignore()
            return
        super().closeEvent(event)

    def _new_project(self) -> None:
        if not self._keep_or_drop_changes("start a new project"):
            return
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
        if not self._keep_or_drop_changes("open another project"):
            return
        path_str, _ = QFileDialog.getOpenFileName(
            self, "Open Project", "", "Hylomorph Project (*.hyl)"
        )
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
        self._offer_recovery()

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
        path_str, _ = QFileDialog.getSaveFileName(
            self, "Save Project As", "", "Hylomorph Project (*.hyl)"
        )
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
            if (
                nested
                and QMessageBox.question(
                    self,
                    "Add Folder",
                    f"No photos directly in {folder.name}, but {len(nested)} in its subfolders. Add those?",
                )
                == QMessageBox.StandardButton.Yes
            ):
                paths = nested
        if not paths:
            self.statusBar().showMessage(f"No images found in {folder}", 5000)
            return
        self._import_photo_paths(paths)

    def _images_in(self, folder: Path, recursive: bool) -> list[Path]:
        candidates = folder.rglob("*") if recursive else folder.iterdir()
        try:
            return sorted(
                p for p in candidates if p.suffix.lower() in self.IMAGE_SUFFIXES and p.is_file()
            )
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
        self._quick_look()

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
                + (f" and {len(other) - 3} more" if len(other) > 3 else ""),
                8000,
            )
        if photos:
            self._import_photo_paths(photos)
        if videos:
            if len(videos) > 1:
                QMessageBox.information(
                    self,
                    "Import Video",
                    f"One video at a time: importing {videos[0].name}; add the others afterwards.",
                )
            self._import_video(videos[0])

    _PROGRESS_RE = re.compile(r"(\d+)/(\d+) (?:photos|blocks|iterations)")

    # -- photo copies & disk ------------------------------------------------------

    # ------------------------------------------------------------------ masks

    # -------------------------------------------------------------- precision

    # ------------------------------------------------------------ clean model

    #: What stays usable while a stage runs: looking, not changing. The
    #: stage works on the project in another thread, so whatever edits it
    #: (or switches the chunk under it) waits until it ends.
    SAFE_WHILE_BUSY: ClassVar[frozenset[str]] = frozenset(
        {
            "act_navigate",
            "act_select_rect",
            "act_show_cameras",
            "act_show_colors",
            "act_material_shading",
            "act_adaptive_points",
            "act_fly",
            "act_wireframe",
            "act_show_detail",
            "act_show_masks",
            "act_show_surfaces",
            "act_show_materials",
            "act_show_map",
            "act_show_pbr",
            "act_zoom_in",
            "act_zoom_out",
            "act_reset_view",
            "act_center_view",
            "act_orthographic",
            "act_exit",
            "act_quick_look",
            "act_check_updates",
            "act_github",
        }
    )

    def _held_actions(self) -> list[QAction]:
        safe = set(self.display_actions.values())
        return [
            value
            for name, value in vars(self).items()
            if name.startswith("act_")
            and isinstance(value, QAction)
            and name not in self.SAFE_WHILE_BUSY
            and value not in safe
        ]

    def _set_workflow_actions_enabled(self, enabled: bool) -> None:
        """Off while a stage runs: every action that edits the project, and
        the panels that do; the 3D view, the photos and the view switches
        stay live, so the window never freezes behind a long stage. On:
        each action as it was, then as the project now allows."""
        panels = (self.markers_panel, self.sections_panel, self.materials_panel)
        if not enabled:
            if self._busy_held is None:
                self._busy_held = {a: a.isEnabled() for a in self._held_actions()}
            for action in self._busy_held:
                action.setEnabled(False)
            for panel in panels:
                panel.setEnabled(False)
            return
        held, self._busy_held = self._busy_held, None
        for action, was in (held or {}).items():
            action.setEnabled(was)
        for panel in panels:
            panel.setEnabled(True)
        self._update_action_states()

    def _hold_while_busy(self) -> None:
        """A refresh during a stage switched some actions back on: note
        what they should be once it ends, and keep them off."""
        if self._busy_held is None:
            return
        for action in self._held_actions():
            if action.isEnabled():
                self._busy_held[action] = True
                action.setEnabled(False)

    def _unless_busy(self, handler):
        """`handler`, or a word to wait while a stage runs."""

        def guarded(*args):
            if self._stage_thread is not None:
                self.statusBar().showMessage(
                    "A stage is running: chunks and drawings can be changed when it ends", 6000
                )
                return None
            return handler(*args)

        return guarded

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
            sfm.is_available()
            and sparse_built
            and bool(chunk.alignment_dir)
            and any(
                img.alignment_status == AlignmentStatus.PENDING for img in chunk.images.values()
            )
        )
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
            self.act_build_mesh.setToolTip(
                "Requires Open3D — install with: pip install hylomorph[mesh]"
            )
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
        for action in (
            self.act_calibrate_lens,
            self.act_detect_targets,
            self.act_print_targets,
            self.act_merge_brackets,
            self.act_build_panorama,
            self.act_import_video,
        ):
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
        self.act_export_splats.setEnabled(
            chunk is not None
            and chunk.splats_status == ReconstructionStatus.BUILT
            and bool(chunk.splats_path)
        )
        self.act_splat_surface.setEnabled(chunk is not None and bool(chunk.splat_surface_path))
        self.act_clean_splats.setEnabled(
            splats_ok
            and chunk is not None
            and chunk.splats_status == ReconstructionStatus.BUILT
            and bool(chunk.splats_path)
            and bool(chunk.sparse_model_dir)
        )
        self.act_refine.setEnabled(
            meshing.is_available()
            and chunk is not None
            and bool(chunk.mesh_path)
            and chunk.sparse_cloud_status == ReconstructionStatus.BUILT
        )
        if not meshing.is_available():
            self.act_clean_model.setToolTip(
                "Requires Open3D — install with: pip install hylomorph[mesh]"
            )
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
            "and estimated precision"
            if can_analyse
            else "Build the dense cloud first"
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

        mesh_built = (
            chunk is not None and chunk.mesh_status == ReconstructionStatus.BUILT and sparse_built
        )
        self.act_build_texture.setEnabled(texturing.is_available() and mesh_built)
        if not texturing.is_available():
            self.act_build_texture.setToolTip(
                "Requires Open3D and pycolmap — pip install hylomorph[mesh,colmap]"
            )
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
        for action in (
            self.act_show_materials,
            self.act_paint_material,
            self.act_reclassify_materials,
            self.act_build_pbr,
        ):
            action.setEnabled(has_materials)
        self.act_export_blender.setEnabled(
            meshing.is_available()
            and chunk is not None
            and chunk.mesh_status == ReconstructionStatus.BUILT
            and bool(chunk.mesh_path)
        )
        self.act_show_pbr.setEnabled(
            chunk is not None
            and bool(chunk.materials_pbr_dir)
            and Path(chunk.materials_pbr_dir or "").is_dir()
        )
        has_dense = chunk is not None and chunk.id in self._dense_clouds
        has_mesh = (
            chunk is not None
            and chunk.mesh_status == ReconstructionStatus.BUILT
            and bool(chunk.mesh_path)
        )
        self.act_build_dem.setEnabled(has_dense or has_mesh)
        self.act_build_dem.setToolTip(
            self.act_build_dem.toolTip()
            if has_dense or has_mesh
            else "Build the dense cloud (or a model) first"
        )
        has_dem = self._map_dir(chunk, "dem") is not None
        has_ortho = self._map_dir(chunk, "ortho") is not None
        self.act_build_ortho.setEnabled(
            chunk is not None
            and bool(chunk.sparse_model_dir)
            and chunk.sparse_cloud_status == ReconstructionStatus.BUILT
        )
        self.act_show_map.setEnabled(has_dem or has_ortho)
        self.act_export_dem.setEnabled(has_dem)
        self.act_export_ortho.setEnabled(has_ortho)
        self.act_report.setEnabled(self._gcp_model(chunk) is not None)
        self.act_export_points.setEnabled(
            chunk is not None
            and (chunk.id in self._dense_clouds or chunk.id in self._sparse_clouds)
        )
        self.act_export_tiles.setEnabled(
            chunk is not None
            and chunk.texture_status == ReconstructionStatus.BUILT
            and bool(chunk.texture_dir)
            and (Path(chunk.texture_dir or "") / "viewport.npz").is_file()
        )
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
        self._hold_while_busy()

    # -- batch process ----------------------------------------------------

    def _notice(self, title: str, text: str) -> None:
        """A 'cannot do this yet' message: a dialog, or in a batch a note
        for the report (a batch never waits on a dialog)."""
        if self._batch is not None:
            self._batch["error"] = text
            self.console_panel.append_stage(f"Batch: {title}: {text}")
        else:
            QMessageBox.information(self, title, text)

    # -- processing graph ---------------------------------------------------

    # -- processing flow: record, report, replay, compare -------------------

    # -- maps: DEM and orthomosaic ----------------------------------------

    # -- chunks ------------------------------------------------------------------

    # -- video, cameras, brackets, panoramas ---------------------------------

    # -- custom nodes and render farm -------------------------------------------

    # -- ground control --------------------------------------------------------

    # -- sections -------------------------------------------------------------------

    # ------------------------------------------------------------ drawings kept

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
        logo.setPixmap(
            logo_pixmap(360, dark=theme.current == "Dark", ratio=self.devicePixelRatioF())
        )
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

    # -- clean floating points ------------------------------------------------

    # -- surfaces -------------------------------------------------------------

    _PICK_COLOR = (1.0, 0.85, 0.1, 1.0)
    _REFINED_COLOR = (0.2, 0.9, 1.0, 1.0)

    # -- refine a surface ------------------------------------------------------

    # -- materials -------------------------------------------------------------

    # -- scale ---------------------------------------------------------------

    def _refresh_all(self) -> None:
        self._refreshing = True
        try:
            self._refresh_all_inner()
        finally:
            self._refreshing = False
        self._sync_graph()  # another chunk, undo, a finished stage: graph and states follow
        self._sync_markers()
        if self._orthos_dialog is not None:
            self._orthos_dialog.set_entries(
                self._ortho_entries(self.project.active_chunk if self.project else None)
            )

    def _refresh_all_inner(self) -> None:
        self._load_saved_results()
        chunk = self.project.active_chunk if self.project else None
        self.workspace_panel.refresh(self.project)
        self.photos_panel.refresh(chunk)
        self.photos_panel.set_masked(
            masks.masked_ids(chunk.masks_dir) if chunk is not None else set()
        )
        if self.photos_panel.mode == "details":
            self._fill_photo_stats()
        self._on_photos_selected(self.photos_panel.selected_ids())
        self.quality_panel.refresh(chunk)
        self._drop_stale_segmentation(chunk)
        self._sync_materials(chunk)
        self._sync_precision(chunk)
        classes = self._detail_classes(chunk) if self.act_show_detail.isChecked() else None
        self.viewport.set_mesh_colors(
            retopology.class_colors(classes) if classes is not None else None, redraw=False
        )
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
