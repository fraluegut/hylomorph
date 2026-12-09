"""Central 3D viewport.

Renders the real reconstruction (sparse/dense cloud or mesh) with orbit /
pan / zoom via pyqtgraph's OpenGL view, plus Metashape-style tools:
aligned camera frustums with photo thumbnails, a gimbal that rotates the
object itself (to orient it on the ground grid), and a rectangular
region box aligned with the grid that you resize by its corners and move
by its center handle. Before anything is reconstructed it honestly
reports an empty scene instead of drawing a fabricated model.

Spaces:
- model space: reconstruction rotated by the chunk's `up_axis` preset and
  centered on the aligned cameras' centroid (fixed once aligned, so it is
  the same for sparse cloud, dense cloud and mesh). Geometry and cameras
  live here.
- display space: model space through the object transform the gimbal
  edits (`chunk.model_rotation` / `model_translation`). The ground grid,
  the gimbal, the region box and the numpad views live here, so the
  gimbal turns the object inside a box that stays upright. The transform is applied as
  a GL item transform, so rotating never recomputes the point arrays.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pyqtgraph.opengl as gl
from pyqtgraph import Transform3D, Vector
from PySide6.QtCore import QPoint, QPointF, QRect, Qt, QTimer, Signal
from PySide6.QtGui import QDragEnterEvent, QDropEvent, QFont, QImage
from PySide6.QtWidgets import QLabel, QMenu, QRubberBand, QStackedLayout, QWidget

from hylomorph.core.chunk import Chunk, ReconstructionStatus
from hylomorph.engines.colmap.sfm import CameraPose, SparsePointCloud, staged_names
from hylomorph.reconstruction.video import VIDEO_SUFFIXES
from hylomorph.ui import lighting, thumbnails
from hylomorph.ui.textured_mesh_item import GLTexturedMeshItem

#: Most points drawn at once; bigger clouds are evenly subsampled for display.
MAX_DISPLAYED_POINTS = 3_000_000
#: Adaptive point size: each point as wide as the distance to its
#: POINT_SIZE_K-th neighbour (times POINT_SIZE_FILL), capped at
#: POINT_SIZE_CAP times the typical size (a stray point is not a blot).
POINT_SIZE_K = 6
POINT_SIZE_FILL = 1.3
POINT_SIZE_CAP = 3.0


def smooth_normals(vertices: np.ndarray, faces: np.ndarray) -> np.ndarray:
    """Per vertex, the area-weighted mean of its triangles' normals."""
    v = np.asarray(vertices, dtype=np.float64)
    tri = v[faces]
    face_n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])  # length = 2 x area
    out = np.zeros_like(v)
    for k in range(3):
        np.add.at(out, faces[:, k], face_n)
    out /= np.maximum(np.linalg.norm(out, axis=1, keepdims=True), 1e-20)
    return out.astype(np.float32)


def face_detail(corner_detail: np.ndarray) -> np.ndarray:
    """(m, 3, 2) detail (layer, repeats) of each triangle's corners to one
    per triangle, repeated on its corners: the second corner's when it
    agrees with the third, else the first's (a layer must not blend)."""
    pick = np.where(corner_detail[:, 1, 0] == corner_detail[:, 2, 0], 1, 0)
    one = corner_detail[np.arange(len(corner_detail)), pick]
    return np.repeat(one, 3, axis=0).astype(np.float32)


def adaptive_point_sizes(xyz: np.ndarray) -> np.ndarray:
    """World-space size per point: about the gap to its neighbours, so a
    thin part of the cloud reads as surface, not as scattered dots."""
    from scipy.spatial import cKDTree

    if len(xyz) <= POINT_SIZE_K:
        return np.full(len(xyz), 1e-3, dtype=np.float32)
    dist = cKDTree(xyz).query(xyz, k=POINT_SIZE_K + 1, workers=-1)[0][:, -1]
    typical = float(np.median(dist))
    return (
        np.clip(dist, typical / POINT_SIZE_CAP, typical * POINT_SIZE_CAP) * POINT_SIZE_FILL
    ).astype(np.float32)


#: What the viewport shows, like Metashape's toolbar view buttons:
#: tie points (sparse cloud), dense cloud, model (solid) or model (textured),
#: and the Gaussian splats.
DISPLAY_MODES = ("tie_points", "dense_cloud", "solid", "textured", "splats")
#: Fly mode keys: key -> (forward, right, up) direction.
FLY_KEYS: dict[int, tuple[int, int, int]] = {
    Qt.Key.Key_W: (1, 0, 0),
    Qt.Key.Key_S: (-1, 0, 0),
    Qt.Key.Key_D: (0, 1, 0),
    Qt.Key.Key_A: (0, -1, 0),
    Qt.Key.Key_E: (0, 0, 1),
    Qt.Key.Key_Q: (0, 0, -1),
}

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp", ".webp"}

#: Blender-style numpad view shortcuts: key -> (elevation, azimuth). Z is up
#: here (matches the ground-plane grid), so "front" looks along -Y and "top"
#: looks straight down the Z axis.
NUMPAD_VIEWS: dict[int, tuple[float, float]] = {
    Qt.Key.Key_1: (0, -90),  # Front
    Qt.Key.Key_3: (0, 0),  # Right
    Qt.Key.Key_7: (90, -90),  # Top
}
NUMPAD_VIEWS_CTRL: dict[int, tuple[float, float]] = {
    Qt.Key.Key_1: (0, 90),  # Back
    Qt.Key.Key_3: (0, 180),  # Left
    Qt.Key.Key_7: (-90, -90),  # Bottom
}
NUMPAD_HOME_KEY = Qt.Key.Key_0  # restore the default perspective/iso view
NUMPAD_PROJECTION_KEY = Qt.Key.Key_5  # perspective <-> orthographic, as Metashape / Blender
#: Orthographic: a camera this narrow (degrees) and as far as keeps the size.
ORTHO_FOV = 0.05
PLAN_WALL_COLOR = (0.95, 0.33, 0.12, 1.0)  # floor plan walls, both faces seen
PLAN_WALL_DEFAULT_COLOR = (1.0, 0.72, 0.2, 1.0)  # one face seen: default thickness
PLAN_OPENING_COLOR = (0.2, 0.9, 1.0, 1.0)
PLAN_PLANE_COLOR = (0.35, 0.75, 1.0, 0.8)

#: Which reconstructed axis is "up" -> rotation that maps it onto +Z, since
#: COLMAP's reconstructions have no notion of a ground plane and the grid/
#: numpad views here assume +Z is up. Values chosen so each is a proper
#: rotation (det=+1), not a mirrored reflection.
UP_AXIS_OPTIONS = ["+X", "-X", "+Y", "-Y", "+Z", "-Z"]
_UP_AXIS_ROTATIONS: dict[str, np.ndarray] = {
    "+Z": np.eye(3, dtype=np.float32),
    "-Z": np.array([[1, 0, 0], [0, -1, 0], [0, 0, -1]], dtype=np.float32),
    "+X": np.array([[0, 0, -1], [0, 1, 0], [1, 0, 0]], dtype=np.float32),
    "-X": np.array([[0, 0, 1], [0, 1, 0], [-1, 0, 0]], dtype=np.float32),
    "+Y": np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]], dtype=np.float32),
    "-Y": np.array([[1, 0, 0], [0, 0, 1], [0, -1, 0]], dtype=np.float32),
}

THUMB_SIZE = 96
#: Up to this many aligned cameras every frustum carries its photo; above
#: it only the selected ones do. Each photo is its own texture and draw
#: call: a thousand of them took 90 ms a frame, the frustums alone 3 ms.
THUMBNAILS_FOR_ALL_UP_TO = 150
HANDLE_PICK_RADIUS_PX = 14
RING_PICK_RADIUS_PX = 8
GIMBAL_RADIUS_FRACTION = 0.22  # of camera distance, so it keeps a constant on-screen size
REGION_COLOR = (0.3, 0.75, 0.68, 1.0)
HANDLE_COLOR = (0.95, 0.95, 0.95, 1.0)
MOVE_HANDLE_COLOR = (0.91, 0.71, 0.3, 1.0)
GROUND_HANDLE_COLOR = (0.98, 0.55, 0.2, 1.0)
MEASURE_COLOR = (1.0, 0.3, 0.75, 1.0)
NO_COLOR_POINTS = (0.78, 0.79, 0.81)
NO_COLOR_MESH = (0.74, 0.74, 0.76)
FRUSTUM_COLOR = (0.35, 0.6, 0.95, 1.0)
SELECTED_FRUSTUM_COLOR = (1.0, 0.55, 0.1, 1.0)
SELECTION_COLOR = (1.0, 0.15, 0.15, 1.0)
RING_COLORS = [(0.9, 0.3, 0.3, 0.9), (0.3, 0.85, 0.35, 0.9), (0.35, 0.5, 0.95, 0.9)]  # X, Y, Z
RING_ACTIVE_COLOR = (1.0, 0.85, 0.2, 1.0)

# Corner i of the region has bits (x, y, z) = (i>>2 & 1, i>>1 & 1, i & 1).
CORNER_SIGNS = np.array(
    [[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)], dtype=np.float32
)
_BOX_EDGES = [
    (0, 1),
    (2, 3),
    (4, 5),
    (6, 7),
    (0, 2),
    (1, 3),
    (4, 6),
    (5, 7),
    (0, 4),
    (1, 5),
    (2, 6),
    (3, 7),
]


def rotation_for_up_axis(up_axis: str) -> np.ndarray:
    return _UP_AXIS_ROTATIONS.get(up_axis, _UP_AXIS_ROTATIONS["+Z"])


def axis_rotation(axis: int, angle: float) -> np.ndarray:
    c, s = np.cos(angle), np.sin(angle)
    i, j = [(1, 2), (2, 0), (0, 1)][axis]
    r = np.eye(3)
    r[i, i], r[i, j], r[j, i], r[j, j] = c, -s, s, c
    return r


def points_in_box(points: np.ndarray, center: np.ndarray, half: np.ndarray) -> np.ndarray:
    """Inside test for an axis-aligned box."""
    return np.all(np.abs(points - center) <= half, axis=1)


class Viewport(QWidget):
    #: Emitted with local file paths when image files are dropped on the
    #: viewport. The GL sub-widget (gl.GLViewWidget) is backed by a native
    #: window on some platforms and does not bubble drag/drop events up to
    #: QMainWindow, so this widget must accept drops itself instead of
    #: relying on the main window's dragEnterEvent/dropEvent.
    files_dropped = Signal(list)
    #: True when the view switched to orthographic.
    projection_changed = Signal(bool)

    #: Emitted with the indices (into the currently displayed point cloud's
    #: xyz/rgb lists) the user box-selected then pressed Delete on.
    points_delete_requested = Signal(list)

    #: Emitted with the region as (center, size) lists (display space) or
    #: None whenever it changes from inside the viewport (resize, move or
    #: first-time fit), so the owner can persist it.
    region_changed = Signal(object)
    #: Remove Region chosen in the context menu (the chunk's state is the window's).
    region_remove_requested = Signal()
    #: The ground grid was dragged to a new height (display-space z).
    ground_changed = Signal(float)
    #: Pick Surface tool: index (in the displayed cloud) of the clicked point.
    point_picked = Signal(int)
    #: Paint tool: index of the full-cloud point under the brush (press
    #: and drag), then the end of the stroke.
    point_painted = Signal(int)
    paint_finished = Signal()
    #: Measure tool: distance (model units) between the two clicked points.
    measured = Signal(float)

    #: Emitted with (rotation 3x3, translation 3) as lists after a gimbal
    #: drag, so the owner can persist the object's orientation.
    model_transform_changed = Signal(object, object)
    #: A camera was clicked (navigate mode): its image name, and whether
    #: Shift was held (add to / remove from the selection).
    camera_clicked = Signal(str, bool)
    #: Fly mode turned on or off from inside the view (Esc leaves it).
    fly_mode_changed = Signal(bool)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setStyleSheet("background-color: #14171B;")
        self.setAcceptDrops(True)

        self.caption = QLabel("No chunk loaded")
        self.caption.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.caption.setStyleSheet("color: #9CA3AF; font-size: 13px; background: #14171B;")

        self.gl_view = gl.GLViewWidget()
        self.gl_view.setAcceptDrops(True)
        self.gl_view.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.gl_view.installEventFilter(self)
        self.gl_view.setBackgroundColor("#14171B")
        self.gl_view.setCameraPosition(distance=10, elevation=30, azimuth=45)
        self._home_view = (30.0, 45.0)
        self._default_projection = self.gl_view.projectionMatrix
        self.gl_view.projectionMatrix = self._projection_matrix

        self.show_cameras = True
        self.show_trackball = True
        self.show_region = True
        self.show_colors = True
        #: Draw the model's triangle edges (to judge its topology).
        self.wireframe = False
        #: Per-vertex colours shown on the model instead of its own (e.g.
        #: Clean Model's detail classes); used only while they match it.
        self._mesh_color_override: np.ndarray | None = None
        #: "navigate": left-drag orbits; "select": left-drag box-selects
        #: points (Ctrl+drag box-selects in either mode); "move_region":
        #: left-drag anywhere moves the region box.
        self.tool_mode = "navigate"

        # Scene state, recomputed on every refresh.
        self._up_rotation = np.eye(3, dtype=np.float32)
        self._origin = np.zeros(3, dtype=np.float32)
        self._model_rotation = np.eye(3)
        self._model_translation = np.zeros(3)
        self._spread = 1.0
        self._fitted_key: tuple | None = None
        self._source_cloud: SparsePointCloud | None = None
        self._source_mesh_path: str | None = None
        self._source_texture_dir: str | None = None
        self._texture_cache: tuple[str, np.ndarray, np.ndarray, np.ndarray] | None = None
        self._uploaded_texture_dir: tuple | None = None  # (folder, in colour)
        #: One of DISPLAY_MODES. If what it names isn't built, the most
        #: processed thing that is gets shown instead.
        self.display_mode = "tie_points"
        self.displayed_cloud_kind: str | None = None
        self._last_refresh: tuple = (None, None, None, None)
        #: What a stage in progress is drawing ("alignment"; live splats
        #: are told by _splat_path), None when nothing is.
        self._live: str | None = None
        self._live_fits, self._live_spread = 0, 0.0
        self._camera_poses: list[CameraPose] = []
        self._image_paths: dict[str, Path] = {}
        self._thumb_cache: dict[str, np.ndarray] = {}
        self._region_center: np.ndarray | None = None  # display space
        self._region_half: np.ndarray | None = None
        #: Removed by the user: not fitted again on its own.
        self._region_removed = False

        # GL items. "Model items" get the object transform; the grid,
        # gimbal and region stay in display space.
        self._scatter: gl.GLScatterPlotItem | None = None
        #: Points sized to the gaps between them (View > Adaptive Point Size).
        self.adaptive_point_size = True
        self._point_size_cache: tuple | None = None
        self._mesh_item: gl.GLMeshItem | None = None
        #: One textured mesh item per texture page.
        self._tex_items: list[GLTexturedMeshItem] = []
        #: View > Material Shading: the textured model lit as materials.
        self.material_shading = False
        #: Roughness and metallic per model vertex (cloud coordinates in,
        #: (n, 2) or None out), e.g. from the detected materials.
        self._material_source = None
        self._vertex_material: tuple | None = None
        #: The materials' normal maps (textured_mesh_item.detail_atlas).
        self._detail_atlas: np.ndarray | None = None
        self._light_strength = 1.0
        self._grid: gl.GLGridItem | None = None
        self._frustum_lines: gl.GLLinePlotItem | None = None
        self._frustum_selected: gl.GLLinePlotItem | None = None
        self._selected_cameras: set[str] = set()
        self._camera_apex: tuple[list[str], np.ndarray] = ([], np.zeros((0, 3)))
        self._click_pos = None
        #: image name -> (item, local->model, the thumbnail it shows)
        self._thumb_items: dict[str, tuple[gl.GLImageItem, np.ndarray, np.ndarray]] = {}
        self._rings: list[gl.GLLinePlotItem] = []
        self._region_lines: gl.GLLinePlotItem | None = None
        self._region_handles: gl.GLScatterPlotItem | None = None

        # Box-select state (Ctrl+drag) for whatever point cloud is drawn.
        self._displayed_xyz: np.ndarray | None = None  # model space
        self._displayed_base_rgba: np.ndarray | None = None
        self._displayed_original_indices: np.ndarray | None = None
        self._selected_mask: np.ndarray | None = None
        self._rubber_band = QRubberBand(QRubberBand.Shape.Rectangle, self.gl_view)
        self._rubber_band_origin = QPoint()
        self._box_selecting = False

        # Region drag: a corner index 0-7 resizes, "move" translates.
        self._drag_handle: int | str | None = None
        self._ground_level = 0.0
        self._measure_points: list[np.ndarray] = []  # model space
        self._measure_line: gl.GLLinePlotItem | None = None
        self._measure_marks: gl.GLScatterPlotItem | None = None
        self._marker_dots: gl.GLScatterPlotItem | None = None
        self._marker_labels: list = []
        #: Floor plan drawn over the model, and the section hiding what is
        #: above its cut: (point, normal) in model space.
        self._plan_items: list = []
        self._section: tuple[np.ndarray, np.ndarray] | None = None
        #: Per-point colours replacing the photo colours (surfaces view).
        self._point_overlay: np.ndarray | None = None
        self._painting = False
        self._paint_last = None
        self._selection_color = SELECTION_COLOR
        self._ground_handles: gl.GLScatterPlotItem | None = None
        self._ground_frame: gl.GLLinePlotItem | None = None
        self._ground_drag: tuple[float, QPoint] | None = None  # (start level, start mouse)
        self._ground_hover = False
        self._drag_start_mouse = QPoint()
        # Right/middle-drag pan (Metashape-style), last cursor position.
        self._pan_last: QPointF | None = None
        self._right_press: QPointF | None = None
        self.orthographic = False
        self._perspective_fov = 60.0
        self._drag_start_center = np.zeros(3)
        self._drag_start_half = np.zeros(3)

        # Gimbal drag.
        self._ring_axis: int | None = None
        self._ring_center = np.zeros(3)
        self._ring_last_mouse = QPointF()

        # Gaussian splats (drawn by gsplat; centres as points without it).
        self._splat_item = None
        self._splat_renderer = None
        self._splat_path: str | None = None
        self._splats_active = False
        #: Why the splats are shown as points only (no GPU renderer), or "".
        self.splat_note = ""
        self._background = "#14171B"
        # Fly mode: WASD/QE move, left-drag looks around.
        self.fly_mode = False
        self._fly_keys: set[int] = set()
        self._fly_fast = False
        self._fly_speed_factor = 1.0
        self._fly_look: QPointF | None = None
        self._fly_last = 0.0
        self._fly_timer = QTimer(self)
        self._fly_timer.setInterval(16)
        self._fly_timer.timeout.connect(self._fly_step)

        thumbnails.loader.ready.connect(self._on_thumbnails_ready)

        self._stack = QStackedLayout(self)
        self._stack.addWidget(self.caption)
        self._stack.addWidget(self.gl_view)
        self._stack.setCurrentWidget(self.caption)

    # ------------------------------------------------------------------ API

    def refresh(
        self,
        chunk: Chunk | None,
        sparse_cloud: SparsePointCloud | None = None,
        dense_cloud: SparsePointCloud | None = None,
        camera_poses: list[CameraPose] | None = None,
    ) -> None:
        self._last_refresh = (chunk, sparse_cloud, dense_cloud, camera_poses)
        if self._live == "alignment":
            self._live = None  # the chunk's own state replaces the alignment in progress
        if chunk is None:
            self._stack.setCurrentWidget(self.caption)
            self.caption.setText("No chunk loaded")
            return

        self._up_rotation = rotation_for_up_axis(chunk.up_axis)
        self._model_rotation = np.asarray(chunk.model_rotation, dtype=np.float64)
        self._model_translation = np.asarray(chunk.model_translation, dtype=np.float64)
        self._camera_poses = camera_poses or []
        photo_set = chunk.photo_sets.get(chunk.alignment_photo_set)
        names = dict(photo_set.files) if photo_set is not None else staged_names(chunk)
        self._image_paths = {names[img.id]: img.path for img in chunk.images.values()}
        self._ground_level = float(chunk.ground_level)
        self._region_removed = bool(chunk.region_removed)
        if chunk.region_center is not None and chunk.region_size is not None:
            self._region_center = np.asarray(chunk.region_center, dtype=np.float64)
            self._region_half = np.asarray(chunk.region_size, dtype=np.float64) / 2.0
        else:
            self._region_center = self._region_half = None

        if chunk.photo_count == 0:
            self._stack.setCurrentWidget(self.caption)
            self.caption.setText(f"{chunk.name}: no photos imported yet")
            return

        mesh_path = chunk.mesh_path if chunk.mesh_status == ReconstructionStatus.BUILT else None
        splats_path = (
            chunk.splats_path
            if chunk.splats_status == ReconstructionStatus.BUILT
            and chunk.splats_path
            and Path(chunk.splats_path).exists()
            else None
        )
        sparse = sparse_cloud if chunk.sparse_cloud_status == ReconstructionStatus.BUILT else None
        dense = dense_cloud if chunk.dense_cloud_status == ReconstructionStatus.BUILT else None
        sparse = sparse if sparse is not None and len(sparse) > 0 else None
        dense = dense if dense is not None and len(dense) > 0 else None

        mode = self.display_mode
        show_splats = (
            mode == "splats"
            and splats_path is not None
            and (sparse is not None or dense is not None)
        )
        show_mesh = mode in ("solid", "textured") and mesh_path is not None
        cloud = (
            dense
            if mode == "dense_cloud"
            else sparse
            if mode == "tie_points"
            else (sparse or dense)
            if show_splats
            else None
        )
        if not show_mesh and cloud is None:  # requested view not built: best available
            show_mesh = mesh_path is not None
            cloud = None if show_mesh else (dense or sparse)
        self._source_mesh_path = mesh_path if show_mesh else None
        self._source_texture_dir = (
            chunk.texture_dir
            if show_mesh and chunk.texture_status == ReconstructionStatus.BUILT
            else None
        )
        self._source_cloud = cloud
        #: Which cloud is drawn ("dense" / "sparse" / None), so deleting
        #: selected points edits that one.
        self.displayed_cloud_kind = (
            "dense"
            if cloud is not None and cloud is dense
            else ("sparse" if cloud is not None else None)
        )
        # Switching views must not re-frame the camera; a new alignment must.
        if self._render_geometry(key=(chunk.id, chunk.up_axis, id(sparse_cloud))):
            if show_splats:
                self._show_splats(splats_path)
            else:
                self._hide_splats()
            return
        self._hide_splats()

        self._stack.setCurrentWidget(self.caption)
        if chunk.sparse_cloud_status == ReconstructionStatus.FAILED:
            self.caption.setText(f"{chunk.name}: alignment failed — see Console for details")
        else:
            self.caption.setText(
                f"{chunk.name}: {chunk.photo_count} photos imported — run Workflow > Align Photos"
            )

    def set_overlay_visibility(
        self,
        *,
        cameras: bool | None = None,
        trackball: bool | None = None,
        region: bool | None = None,
    ) -> None:
        if cameras is not None:
            self.show_cameras = cameras
        if trackball is not None:
            self.show_trackball = trackball
        if region is not None:
            self.show_region = region
            if region and self._region_center is None:
                self._region_removed = False  # asked for again
                self._fit_region()
                self._draw_geometry()
        self._update_cameras()
        self._update_gimbal()
        self._update_region()

    def set_tool_mode(self, mode: str) -> None:
        self.tool_mode = mode
        cursors = {
            "select": Qt.CursorShape.CrossCursor,
            "move_region": Qt.CursorShape.SizeAllCursor,
            "pick_surface": Qt.CursorShape.PointingHandCursor,
            "paint": Qt.CursorShape.CrossCursor,
            "measure": Qt.CursorShape.CrossCursor,
        }
        self.gl_view.setCursor(cursors.get(mode, Qt.CursorShape.ArrowCursor))

    def zoom(self, factor: float) -> None:
        self.gl_view.setCameraPosition(distance=self.gl_view.opts["distance"] * factor)
        self._update_gimbal()

    def reset_view(self) -> None:
        elevation, azimuth = self._home_view
        self.gl_view.setCameraPosition(
            pos=Vector(0, 0, 0),
            distance=self._fitting_distance(),
            elevation=elevation,
            azimuth=azimuth,
        )
        self._update_gimbal()

    def set_view(self, name: str) -> None:
        views = {
            "front": NUMPAD_VIEWS[Qt.Key.Key_1],
            "right": NUMPAD_VIEWS[Qt.Key.Key_3],
            "top": NUMPAD_VIEWS[Qt.Key.Key_7],
            "back": NUMPAD_VIEWS_CTRL[Qt.Key.Key_1],
            "left": NUMPAD_VIEWS_CTRL[Qt.Key.Key_3],
            "bottom": NUMPAD_VIEWS_CTRL[Qt.Key.Key_7],
            "perspective": self._home_view,
        }
        elevation, azimuth = views[name]
        self.gl_view.setCameraPosition(elevation=elevation, azimuth=azimuth)
        self._update_gimbal()

    def delete_selection(self) -> None:
        self._delete_selected_points()

    def reset_region(self, everything: bool = False) -> None:
        """Fit the region again: to the bulk of the model (far-off stray
        points left out), or with `everything` to all of it."""
        self._region_removed = False
        self._region_center = self._region_half = None
        self._fit_region(everything=everything)
        self._draw_geometry()
        self._update_region()

    def current_bounds(self) -> tuple[tuple[float, ...], tuple[float, ...]] | None:
        """(center, size) of the region if set, else of the geometry —
        display space, axis-aligned."""
        if self._region_center is not None and self._region_half is not None:
            return tuple(float(v) for v in self._region_center), tuple(
                float(v) for v in self._region_half * 2
            )
        pts = self._model_points()
        if pts is None:
            return None
        pts = self._model_to_display(pts.astype(np.float64))
        mins, maxs = pts.min(axis=0), pts.max(axis=0)
        return tuple(float(v) for v in (mins + maxs) / 2.0), tuple(float(v) for v in (maxs - mins))

    # ----------------------------------------------------------- transforms

    def _to_model(self, xyz: np.ndarray) -> np.ndarray:
        return xyz @ self._up_rotation.T - self._origin

    def _model_matrix(self) -> np.ndarray:
        m = np.eye(4)
        m[:3, :3] = self._model_rotation
        m[:3, 3] = self._model_translation
        return m

    def display_transform(self) -> tuple[np.ndarray, np.ndarray]:
        """(R, t) with display = R @ cloud + t: the upright view as shown,
        +Z up, the ground grid at z = 0 — for exporting."""
        rotation = self._model_rotation @ self._up_rotation.astype(np.float64)
        translation = (
            -self._model_rotation @ self._origin.astype(np.float64)
            + self._model_translation
            - np.array([0.0, 0.0, self._ground_level])
        )
        return rotation, translation

    def _model_to_display(self, pts: np.ndarray) -> np.ndarray:
        return pts @ self._model_rotation.T + self._model_translation

    def _apply_model_transform(self) -> None:
        matrix = self._model_matrix()
        transform = Transform3D(*matrix.flatten().tolist())
        for item in (
            self._scatter,
            self._mesh_item,
            self._frustum_lines,
            self._frustum_selected,
            self._measure_line,
            self._splat_item,
            self._measure_marks,
            self._marker_dots,
            *self._marker_labels,
            *self._tex_items,
            *self._plan_items,
        ):
            if item is not None:
                item.setTransform(transform)
        for item, local, _data in self._thumb_items.values():
            item.setTransform(Transform3D(*(matrix @ local).flatten().tolist()))

    # ------------------------------------------------------------- geometry

    def _render_geometry(self, key: tuple) -> bool:
        mesh = self._load_mesh(self._source_mesh_path) if self._source_mesh_path else None
        if mesh is None and self._source_cloud is None:
            return False

        if self._camera_poses:
            centers = np.array([p.center for p in self._camera_poses], dtype=np.float32)
            self._origin = (centers @ self._up_rotation.T).mean(axis=0)
        elif mesh is not None:
            self._origin = (mesh[0] @ self._up_rotation.T).mean(axis=0)
        else:
            self._origin = (
                np.asarray(self._source_cloud.xyz, dtype=np.float32) @ self._up_rotation.T
            ).mean(axis=0)

        pts = self._model_points(mesh)
        self._spread = max(float(np.percentile(np.abs(pts), 98)) if pts is not None else 1.0, 1e-3)

        if self.show_region and self._region_center is None and not self._region_removed:
            self._fit_region(mesh)

        self._draw_geometry(mesh)

        if self._grid is None:
            self._grid = gl.GLGridItem()
            self.gl_view.addItem(self._grid)
        self._grid.setSize(self._spread * 4, self._spread * 4)
        self._grid.setSpacing(self._spread / 5, self._spread / 5)
        self._update_ground()

        if key != self._fitted_key:
            self._fitted_key = key
            self.gl_view.setCameraPosition(pos=Vector(0, 0, 0), distance=self._fitting_distance())

        self._stack.setCurrentWidget(self.gl_view)
        self._update_cameras()
        self._update_region()
        self._apply_model_transform()
        self._update_gimbal()
        return True

    def _model_points(self, mesh: tuple | None = None) -> np.ndarray | None:
        if mesh is None and self._source_mesh_path:
            mesh = self._load_mesh(self._source_mesh_path)
        if mesh is not None:
            return self._to_model(mesh[0])
        if self._source_cloud is not None and len(self._source_cloud) > 0:
            return self._to_model(np.asarray(self._source_cloud.xyz, dtype=np.float32))
        return None

    def _draw_geometry(self, mesh: tuple | None = None) -> None:
        if mesh is None and self._source_mesh_path:
            mesh = self._load_mesh(self._source_mesh_path)
        if mesh is not None:
            textured = self.display_mode == "textured" and self._source_texture_dir
            if not (textured and self._show_textured(mesh)):
                self._show_mesh(*mesh)
        elif self._source_cloud is not None:
            self._show_point_cloud(self._source_cloud)
        if self._splats_active:
            self._hide_geometry_for_splats()
        self._apply_model_transform()

    # --------------------------------------------------------------- splats

    def _cloud_to_model(self) -> np.ndarray:
        matrix = np.eye(4)
        matrix[:3, :3] = self._up_rotation
        matrix[:3, 3] = -self._origin
        return matrix

    def _hide_geometry_for_splats(self) -> None:
        for item in (self._scatter, self._mesh_item, *self._tex_items, self._grid):
            if item is not None:
                item.hide()

    def _show_splats(self, path: str) -> None:
        """Draw the splats (gsplat on the GPU); without it, their centres
        as points."""
        from hylomorph.reconstruction import splats

        if self._splat_path != path:
            self._splat_path = path
            self._splat_renderer, self.splat_note = None, ""
            if self._splat_item is not None:
                self.gl_view.removeItem(self._splat_item)
                self._splat_item = None
            try:
                self._splat_renderer = splats.SplatRenderer(Path(path))
            except (RuntimeError, ImportError, OSError, ValueError) as exc:
                self.splat_note = str(exc)
        if self._splat_renderer is None:
            # No GPU renderer: the centres, in their base colour.
            try:
                data = splats.read_ply(Path(path))
            except (OSError, ValueError):
                return
            self._splats_active = False
            self._show_point_cloud(SparsePointCloud(xyz=data.means, rgb=data.colours()))
            self._apply_model_transform()
            return
        from hylomorph.ui.splat_item import SplatItem

        background = np.array([int(self._background[k : k + 2], 16) for k in (1, 3, 5)]) / 255.0
        if self._splat_item is None:
            self._splat_item = SplatItem(
                self._splat_renderer, self._cloud_to_model(), tuple(background)
            )
            self.gl_view.addItem(self._splat_item)
        else:
            self._splat_item.cloud_to_item = self._cloud_to_model()
            self._splat_item.set_background(tuple(background))
        self._splats_active = True
        self._splat_item.show()
        self._hide_geometry_for_splats()
        self._apply_model_transform()
        self.gl_view.update()

    #: _splat_path while a training is drawn live: never a file's.
    LIVE = "<live>"

    def show_live_splats(self, live) -> None:
        """Draw splats still training (splats.LiveSplats), replacing the
        previous picture of them; the cameras and region stay on top."""
        if self._last_refresh is None or self._last_refresh[0] is None:
            return
        from hylomorph.ui.splat_item import SplatItem

        background = np.array([int(self._background[k : k + 2], 16) for k in (1, 3, 5)]) / 255.0
        if self._splat_path != self.LIVE or self._splat_item is None:
            if self._splat_item is not None:
                self.gl_view.removeItem(self._splat_item)
            self._splat_path, self._splat_renderer = self.LIVE, live
            self._splat_item = SplatItem(live, self._cloud_to_model(), tuple(background))
            self.gl_view.addItem(self._splat_item)
        else:
            self._splat_renderer = live
            self._splat_item.set_renderer(live)
        self._stack.setCurrentWidget(self.gl_view)
        self._splats_active = True
        self._splat_item.show()
        self._hide_geometry_for_splats()
        self._apply_model_transform()
        self.gl_view.update()

    def show_live_alignment(self, live) -> None:
        """Draw an alignment in progress (sfm.LiveAlignment): its points
        and cameras so far, without the region (it belongs to the chunk's
        last alignment). The view is framed on the cameras and the bulk of
        the points, again only when the model has outgrown it."""
        if self._last_refresh is None or self._last_refresh[0] is None or len(live.cloud) == 0:
            return
        if self._live != "alignment":
            self._live, self._live_fits, self._live_spread = "alignment", 0, 0.0
        self._hide_splats()
        self._camera_poses = list(live.poses)
        self._source_mesh_path = self._source_texture_dir = None
        self._source_cloud = live.cloud
        self._region_center = self._region_half = None
        # the mapper's own frame: the last alignment's placement does not apply
        self._model_rotation, self._model_translation = np.eye(3), np.zeros(3)
        self.displayed_cloud_kind = None
        shown, self.show_region = self.show_region, False
        blocked = self.blockSignals(
            True
        )  # nothing drawn here is the chunk's: no region or ground edits
        try:
            self._render_geometry(key=self._fitted_key)
        finally:
            self.show_region = shown
            self.blockSignals(blocked)
        # Sparse clouds carry far-off points, and the mapper rescales its
        # model as it grows: frame the cameras and most of the points.
        centres = (
            self._to_model(np.array([p.center for p in live.poses], np.float32))
            if live.poses
            else None
        )
        bulk = np.linalg.norm(self._to_model(np.asarray(live.cloud.xyz, np.float32)), axis=1)
        spread = max(
            float(np.percentile(bulk, 75)),
            float(np.linalg.norm(centres, axis=1).max()) if centres is not None else 0.0,
            1e-3,
        )
        self._spread = spread
        if self._grid is not None:
            self._grid.setSize(spread * 4, spread * 4)
            self._grid.setSpacing(spread / 5, spread / 5)
        if spread > 1.5 * self._live_spread or spread < self._live_spread / 3:
            self._live_fits += 1
            self._live_spread = spread
            self._fitted_key = ("live alignment", self._live_fits)
            self.gl_view.setCameraPosition(pos=Vector(0, 0, 0), distance=self._fitting_distance())

    def end_live(self) -> None:
        """A live stage is over: let go of what it drew (and of a
        training's tensors) and show the chunk as it is again."""
        if self._live == "alignment":
            self._live = None
            if self._last_refresh is not None:
                self.refresh(*self._last_refresh)
            return
        if self._splat_path != self.LIVE:
            return
        if self._splat_item is not None:
            self.gl_view.removeItem(self._splat_item)
            self._splat_item = None
        self._splat_path, self._splat_renderer, self._splats_active = None, None, False
        if self._grid is not None:
            self._grid.show()
        if self._last_refresh is not None:
            self.refresh(*self._last_refresh)

    def _hide_splats(self) -> None:
        if not self._splats_active and self._splat_item is None:
            return
        self._splats_active = False
        if self._splat_item is not None:
            self._splat_item.hide()
        if self._grid is not None:
            self._grid.show()

    @property
    def splat_render_ms(self) -> float:
        return self._splat_item.last_ms if self._splat_item is not None else 0.0

    # ----------------------------------------------------------- fly mode

    def set_fly_mode(self, on: bool) -> None:
        """First-person navigation: W/S forward and back, A/D sideways,
        Q/E down and up, Shift faster, wheel sets the speed, left-drag
        looks around; Esc leaves it."""
        self.fly_mode = bool(on)
        self._fly_keys.clear()
        self._fly_look = None
        if on:
            self.gl_view.setFocus()
            self._fly_last = 0.0
            self._fly_timer.start()
        else:
            self._fly_timer.stop()

    def _camera_vectors(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """(eye, forward, right) of the view camera, display space."""
        opts = self.gl_view.opts
        el, az = np.radians(opts["elevation"]), np.radians(opts["azimuth"])
        direction = np.array([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)])
        centre = np.array([opts["center"].x(), opts["center"].y(), opts["center"].z()])
        eye = centre + opts["distance"] * direction
        forward = -direction
        right = np.cross(forward, [0.0, 0.0, 1.0])
        norm = np.linalg.norm(right)
        right = right / norm if norm > 1e-9 else np.array([1.0, 0.0, 0.0])
        return eye, forward, right

    def _fly_step(self) -> None:
        import time

        now = time.monotonic()
        dt = min(0.05, now - self._fly_last) if self._fly_last else 0.016
        self._fly_last = now
        if not self._fly_keys:
            return
        move = np.zeros(3)
        _eye, forward, right = self._camera_vectors()
        for key in self._fly_keys:
            f, r, u = FLY_KEYS[key]
            move += f * forward + r * right + u * np.array([0.0, 0.0, 1.0])
        norm = np.linalg.norm(move)
        if norm < 1e-9:
            return
        speed = self._spread * 0.6 * self._fly_speed_factor * (4.0 if self._fly_fast else 1.0)
        step = move / norm * speed * dt
        c = self.gl_view.opts["center"]
        self.gl_view.setCameraPosition(
            pos=Vector(c.x() + step[0], c.y() + step[1], c.z() + step[2])
        )
        self._schedule_gimbal_update()

    def _fly_turn(self, dx: float, dy: float) -> None:
        """Look around from where the camera is (it does not orbit)."""
        eye, _f, _r = self._camera_vectors()
        opts = self.gl_view.opts
        az = opts["azimuth"] - dx * 0.2
        el = float(np.clip(opts["elevation"] + dy * 0.2, -89.0, 89.0))
        e, a = np.radians(el), np.radians(az)
        direction = np.array([np.cos(e) * np.cos(a), np.cos(e) * np.sin(a), np.sin(e)])
        centre = eye - opts["distance"] * direction
        self.gl_view.setCameraPosition(pos=Vector(*centre), elevation=el, azimuth=az)
        self._schedule_gimbal_update()

    def _fly_event(self, etype, event) -> bool:
        if etype == event.Type.ShortcutOverride:
            if event.key() in FLY_KEYS or event.key() in (Qt.Key.Key_Shift, Qt.Key.Key_Escape):
                event.accept()
                return True
            return False
        if etype == event.Type.KeyPress:
            if event.key() == Qt.Key.Key_Escape:
                self.set_fly_mode(False)
                self.fly_mode_changed.emit(False)
                return True
            self._fly_fast = bool(event.modifiers() & Qt.KeyboardModifier.ShiftModifier)
            if event.key() in FLY_KEYS:
                if not event.isAutoRepeat():
                    self._fly_keys.add(event.key())
                return True
            return False
        if etype == event.Type.KeyRelease:
            self._fly_fast = bool(event.modifiers() & Qt.KeyboardModifier.ShiftModifier)
            if event.key() in FLY_KEYS:
                if not event.isAutoRepeat():
                    self._fly_keys.discard(event.key())
                return True
            return False
        if etype == event.Type.MouseButtonPress and event.button() == Qt.MouseButton.LeftButton:
            self._fly_look = event.position()
            return True
        if etype == event.Type.MouseMove and self._fly_look is not None:
            pos = event.position()
            self._fly_turn(pos.x() - self._fly_look.x(), pos.y() - self._fly_look.y())
            self._fly_look = pos
            return True
        if etype == event.Type.MouseButtonRelease and event.button() == Qt.MouseButton.LeftButton:
            self._fly_look = None
            return True
        if etype == event.Type.Wheel:
            factor = 1.25 if event.angleDelta().y() > 0 else 0.8
            self._fly_speed_factor = float(np.clip(self._fly_speed_factor * factor, 0.02, 50.0))
            return True
        if etype == event.Type.FocusOut:
            self._fly_keys.clear()
        return False

    def _region_mask(self, points: np.ndarray) -> np.ndarray | None:
        if self._region_center is None or self._region_half is None or points.size == 0:
            return None
        return points_in_box(
            self._model_to_display(points.astype(np.float64)),
            self._region_center,
            self._region_half,
        )

    def _display_mask(self, points: np.ndarray) -> np.ndarray | None:
        """What is drawn (model space): inside the region and, with a
        section, under its plane."""
        mask = self._region_mask(points)
        if self._section is None or points.size == 0:
            return mask
        point, normal = self._section
        under = (points.astype(np.float64) - point) @ normal <= 0
        return under if mask is None else mask & under

    def _show_point_cloud(self, point_cloud: SparsePointCloud) -> None:
        xyz = self._to_model(np.asarray(point_cloud.xyz, dtype=np.float32))
        if self.show_colors:
            rgb = np.asarray(point_cloud.rgb, dtype=np.float32) / 255.0
        else:
            rgb = np.broadcast_to(np.array(NO_COLOR_POINTS, dtype=np.float32), (len(xyz), 3))
            if point_cloud.normals is not None:
                # Shade by the point normals (dense clouds have them) with a
                # light from above, two-sided: grey points then show relief.
                normals = point_cloud.normals.astype(np.float32) @ (
                    self._model_rotation @ self._up_rotation
                ).T.astype(np.float32)
                light = np.array([-0.3, 0.35, 0.89], dtype=np.float32)
                light /= np.linalg.norm(light)
                shade = 0.45 + 0.6 * np.abs(normals @ light)
                rgb = np.clip(rgb * shade[:, None], 0, 1)
        rgba = np.concatenate([rgb, np.ones((rgb.shape[0], 1), dtype=np.float32)], axis=1)

        if self._point_overlay is not None and len(self._point_overlay) == len(rgba):
            rgba = self._point_overlay.copy()
        original_indices = np.arange(xyz.shape[0])
        mask = self._display_mask(xyz)
        if mask is not None:
            xyz, rgba, original_indices = xyz[mask], rgba[mask], original_indices[mask]
        if xyz.shape[0] > MAX_DISPLAYED_POINTS:
            # Drawing every point of a multi-million dense cloud makes the
            # viewport crawl; an even subsample looks the same on screen.
            # Selection still maps back to the full cloud by index.
            step = int(np.ceil(xyz.shape[0] / MAX_DISPLAYED_POINTS))
            xyz, rgba, original_indices = xyz[::step], rgba[::step], original_indices[::step]

        self._displayed_xyz = xyz
        self._displayed_base_rgba = rgba
        self._displayed_original_indices = original_indices
        self._selected_mask = np.zeros(xyz.shape[0], dtype=bool)

        if self.adaptive_point_size and xyz.shape[0] > POINT_SIZE_K:
            # World-sized points as wide as the gaps between them: thin parts
            # of the cloud read as surface at any zoom. Measured once on the
            # whole cloud (a few seconds for millions of points), then picked
            # for what is shown; a thinned display gets wider points.
            key = (id(point_cloud), len(point_cloud))
            if self._point_size_cache is None or self._point_size_cache[0] != key:
                self._point_size_cache = (
                    key,
                    adaptive_point_sizes(
                        self._to_model(np.asarray(point_cloud.xyz, dtype=np.float32))
                    ),
                )
            thinning = (
                len(point_cloud) / max(len(original_indices), 1)
                if mask is None
                else (int(mask.sum()) / max(len(original_indices), 1))
            )
            size = self._point_size_cache[1][original_indices] * np.float32(
                max(thinning, 1.0) ** 0.5
            )
            px_mode = False
        else:
            # Dense clouds need small points or they merge into a blob.
            size, px_mode = (4.0 if xyz.shape[0] < 200_000 else 2.0), True
        if self._scatter is None:
            self._scatter = gl.GLScatterPlotItem(pos=xyz, color=rgba, size=size, pxMode=px_mode)
            # pyqtgraph's default is additive blending: overlapping points
            # add up to pure white, hiding the real colours.
            self._scatter.setGLOptions("opaque")
            self.gl_view.addItem(self._scatter)
        else:
            self._scatter.setData(pos=xyz, color=rgba, size=size, pxMode=px_mode)
        self._scatter.show()
        for item in (self._mesh_item, *self._tex_items):
            if item is not None:
                item.hide()

    @staticmethod
    def _load_mesh(mesh_path: str) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
        try:
            import open3d as o3d
        except ImportError:
            return None
        mesh = o3d.io.read_triangle_mesh(mesh_path)
        if not mesh.has_vertices():
            return None
        if not mesh.has_vertex_colors():
            mesh.paint_uniform_color([0.62, 0.58, 0.52])
        return (
            np.asarray(mesh.vertices, dtype=np.float32),
            np.asarray(mesh.triangles, dtype=np.int32),
            np.asarray(mesh.vertex_colors, dtype=np.float32),
        )

    def _show_mesh(self, vertices: np.ndarray, faces: np.ndarray, colors: np.ndarray) -> None:
        # Box-select/delete only targets point clouds for now — mesh vertex
        # editing is a separate, harder tool (re-triangulation on removal).
        self._displayed_xyz = None
        self._selected_mask = None

        vertices = self._to_model(vertices)
        override = self._mesh_color_override
        if override is not None and len(override) == len(vertices):
            colors = override
        face_colors = (
            colors[faces].mean(axis=1)
            if self.show_colors or (override is not None and colors is override)
            else np.broadcast_to(np.array(NO_COLOR_MESH, dtype=np.float32), (len(faces), 3))
        )
        face_colors = np.concatenate(
            [face_colors, np.ones((face_colors.shape[0], 1), dtype=np.float32)], axis=1
        )
        vertex_mask = self._display_mask(vertices)
        if vertex_mask is not None:
            face_mask = vertex_mask[faces].all(axis=1)
            faces, face_colors = faces[face_mask], face_colors[face_mask]

        mesh_data = gl.MeshData(vertexes=vertices, faces=faces, faceColors=face_colors)
        if self._mesh_item is None:
            self._mesh_item = gl.GLMeshItem(
                meshdata=mesh_data,
                smooth=False,
                shader=lighting.SHADER_NAME,
                drawEdges=self.wireframe,
                edgeColor=(0.05, 0.05, 0.07, 0.6),
            )
            self.gl_view.addItem(self._mesh_item)
        else:
            self._mesh_item.setMeshData(meshdata=mesh_data)
            self._mesh_item.opts["drawEdges"] = self.wireframe
        self._mesh_item.show()
        for item in (self._scatter, *self._tex_items):
            if item is not None:
                item.hide()

    def set_adaptive_point_size(self, on: bool) -> None:
        """Points as wide as the gaps between them (world size), or a fixed
        size on screen."""
        if on == self.adaptive_point_size:
            return
        self.adaptive_point_size = on
        if self._last_refresh is not None:
            self.refresh(*self._last_refresh)

    def set_show_colors(self, on: bool) -> None:
        """Photo colours on points, model and texture, or plain grey
        (to judge the shape alone)."""
        if on == self.show_colors:
            return
        self.show_colors = on
        if self._last_refresh is not None:
            self.refresh(*self._last_refresh)

    def set_wireframe(self, on: bool) -> None:
        """Draw the model's triangle edges over its faces."""
        if on == self.wireframe:
            return
        self.wireframe = on
        # Edges are parsed with the mesh data: hand it over again.
        if self._mesh_item is not None and self._mesh_item.visible() and self._source_mesh_path:
            self._draw_geometry()

    def set_mesh_colors(self, colors: np.ndarray | None, redraw: bool = True) -> None:
        """Show these per-vertex colours on the model (None: its own)."""
        self._mesh_color_override = None if colors is None else np.asarray(colors, dtype=np.float32)
        if redraw and self._last_refresh is not None and self._source_mesh_path:
            self._draw_geometry()

    def set_light_strength(self, value: float) -> None:
        lighting.set_strength(value)
        self._light_strength = float(value)
        for item in self._tex_items:
            item.set_shading(self.material_shading, self._light_strength)
        self.gl_view.update()

    def set_material_source(self, source, detail_atlas: np.ndarray | None = None) -> None:
        """`source(vertices) -> None | (n, 2) roughness, metallic | (n, 4)
        with also the detail atlas layer (-1: none) and its repeats per
        unit`; call again (same or new) whenever the materials change."""
        self._material_source = source
        self._vertex_material = None
        self._detail_atlas = detail_atlas
        for item in self._tex_items:
            item.set_detail(detail_atlas)
        if self.material_shading and self._last_refresh is not None and self._tex_items:
            self.refresh(*self._last_refresh)

    def _materials_of(self, directory, vertices: np.ndarray) -> np.ndarray | None:
        if self._material_source is None:
            return None
        if self._vertex_material is None or self._vertex_material[0] != directory:
            values = self._material_source(vertices)
            ok = values is not None and len(values) == len(vertices)
            self._vertex_material = (directory, np.asarray(values, np.float32) if ok else None)
        return self._vertex_material[1]

    def set_material_shading(self, on: bool) -> None:
        """Textured model lit as materials (metallic/roughness, sky and
        sun, like Eevee), or unlit with the photos' own lighting."""
        if on == self.material_shading:
            return
        self.material_shading = on
        for item in self._tex_items:
            item.set_shading(on, self._light_strength)
        if self._last_refresh is not None and self._tex_items:
            self.refresh(*self._last_refresh)  # normals are only sent when shading
        self.gl_view.update()

    def set_display_mode(self, mode: str) -> None:
        if mode not in DISPLAY_MODES or mode == self.display_mode:
            return
        self.display_mode = mode
        self.refresh(*self._last_refresh)

    def _show_textured(self, mesh: tuple) -> bool:
        """Draw the textured model; False (caller falls back to solid) if
        its files are missing or no longer match the mesh."""
        directory = self._source_texture_dir
        if directory is None:
            return False
        if self._texture_cache is None or self._texture_cache[0] != directory:
            try:
                data = np.load(Path(directory) / "viewport.npz")
                page = (
                    data["face_page"]
                    if "face_page" in data
                    else np.zeros(len(data["faces"]), np.int16)
                )
                self._texture_cache = (
                    directory,
                    data["vertices"],
                    data["faces"],
                    data["uvs"],
                    page,
                )
            except (OSError, KeyError, ValueError):
                return False
        _, vertices, faces, uvs, face_page = self._texture_cache
        if vertices.shape[0] != mesh[0].shape[0]:
            return False  # the mesh was rebuilt after texturing

        self._displayed_xyz = None
        self._selected_mask = None
        vertices = self._to_model(vertices)
        vertex_mask = self._display_mask(vertices)
        if vertex_mask is not None:
            keep = vertex_mask[faces].all(axis=1)
            faces, uvs, face_page = faces[keep], uvs[keep], face_page[keep]
        pages = int(self._texture_cache[4].max()) + 1 if len(self._texture_cache[4]) else 1

        if self._uploaded_texture_dir != (directory, self.show_colors):
            for item in self._tex_items:
                self.gl_view.removeItem(item)
            self._tex_items = []
            for page in range(pages):
                name = "texture.png" if page == 0 else f"texture_{page}.png"
                image = QImage(str(Path(directory) / name)).convertToFormat(
                    QImage.Format.Format_RGBA8888
                )
                if image.isNull():
                    return False
                w, h = image.width(), image.height()
                pixels = np.frombuffer(image.constBits(), dtype=np.uint8, count=w * h * 4).reshape(
                    h, w, 4
                )
                if not self.show_colors:  # greyscale texture (Rec. 709 luminance)
                    grey = pixels[..., :3].astype(np.float32) @ np.array(
                        [0.2126, 0.7152, 0.0722], np.float32
                    )
                    pixels = np.dstack(
                        [np.repeat(grey[..., None], 3, axis=2).astype(np.uint8), pixels[..., 3]]
                    )
                item = GLTexturedMeshItem()
                item.setTexture(pixels.copy())
                item.set_detail(self._detail_atlas)
                self.gl_view.addItem(item)
                self._tex_items.append(item)
            self._uploaded_texture_dir = (directory, self.show_colors)
            self._apply_model_transform()
        vertex_normals = smooth_normals(vertices, faces) if self.material_shading else None
        vertex_material = (
            self._materials_of(directory, self._texture_cache[1]) if self.material_shading else None
        )
        for page, item in enumerate(self._tex_items):
            sel = face_page == page
            corner_uvs = uvs[sel].reshape(-1, 2).copy()
            corner_uvs[:, 1] = 1.0 - corner_uvs[:, 1]  # OBJ v-up -> image rows
            corner_normals = (
                vertex_normals[faces[sel]].reshape(-1, 3) if vertex_normals is not None else None
            )
            corner_material = corner_detail = None
            if vertex_material is not None:
                corners = vertex_material[faces[sel]]  # (m, 3, 2 or 4)
                corner_material = corners[..., :2].reshape(-1, 2)
                if corners.shape[2] >= 4:
                    corner_detail = face_detail(corners[..., 2:4])
            item.setMesh(
                vertices[faces[sel]].reshape(-1, 3),
                corner_uvs,
                corner_normals,
                corner_material,
                corner_detail,
            )
            item.set_shading(self.material_shading, self._light_strength)
            item.show()
        for item in (self._scatter, self._mesh_item):
            if item is not None:
                item.hide()
        return True

    # -------------------------------------------------------------- cameras

    def _update_cameras(self) -> None:
        if not (self.show_cameras and self._camera_poses):
            self._keep_thumbnails(set())
            for item in (self._frustum_lines, self._frustum_selected):
                if item is not None:
                    item.hide()
            self._camera_apex = ([], np.zeros((0, 3)))
            return

        depth = self._spread * 0.08
        segments: list[np.ndarray] = []
        chosen: list[np.ndarray] = []
        apexes = []
        if len(self._camera_poses) <= THUMBNAILS_FOR_ALL_UP_TO:
            with_photo = {p.image_name for p in self._camera_poses}
        else:
            with_photo = {
                p.image_name for p in self._camera_poses if p.image_name in self._selected_cameras
            }
            with_photo = set(sorted(with_photo)[:THUMBNAILS_FOR_ALL_UP_TO])
        kept: set[str] = set()
        for pose in self._camera_poses:
            rot = self._up_rotation @ np.asarray(pose.world_from_cam, dtype=np.float32)
            apex = self._to_model(np.asarray([pose.center], dtype=np.float32))[0]
            half_w = depth * pose.width / (2 * pose.focal)
            half_h = depth * pose.height / (2 * pose.focal)
            cam_corners = np.array(
                [
                    [-half_w, -half_h, depth],
                    [half_w, -half_h, depth],
                    [half_w, half_h, depth],
                    [-half_w, half_h, depth],
                ],
                dtype=np.float32,
            )
            base = cam_corners @ rot.T + apex
            target = chosen if pose.image_name in self._selected_cameras else segments
            for i in range(4):
                target += [apex, base[i], base[i], base[(i + 1) % 4]]
            apexes.append(apex)
            if pose.image_name in with_photo and self._add_thumbnail(
                pose, rot, apex, depth, half_w, half_h
            ):
                kept.add(pose.image_name)
        self._keep_thumbnails(kept)
        self._camera_apex = (
            [p.image_name for p in self._camera_poses],
            np.asarray(apexes, dtype=np.float64),
        )
        if chosen:
            spos = np.asarray(chosen, dtype=np.float32)
            if self._frustum_selected is None:
                self._frustum_selected = gl.GLLinePlotItem(
                    pos=spos, color=SELECTED_FRUSTUM_COLOR, width=3.5, mode="lines"
                )
                self.gl_view.addItem(self._frustum_selected)
            else:
                self._frustum_selected.setData(pos=spos)
            self._frustum_selected.show()
        elif self._frustum_selected is not None:
            self._frustum_selected.hide()
        if not segments:
            segments = [np.zeros(3, np.float32), np.zeros(3, np.float32)]

        pos = np.asarray(segments, dtype=np.float32)
        if self._frustum_lines is None:
            self._frustum_lines = gl.GLLinePlotItem(
                pos=pos, color=FRUSTUM_COLOR, width=1.5, mode="lines"
            )
            self.gl_view.addItem(self._frustum_lines)
        else:
            self._frustum_lines.setData(pos=pos)
        self._frustum_lines.show()
        self._apply_model_transform()

    def _add_thumbnail(
        self,
        pose: CameraPose,
        rot: np.ndarray,
        apex: np.ndarray,
        depth: float,
        half_w: float,
        half_h: float,
    ) -> bool:
        """Put this camera's photo on its frustum; False if not ready yet.
        An item already showing the same photo in the same place is kept:
        a new selection must not re-upload a thousand textures."""
        data = self._thumbnail(pose.image_name)
        if data is None:
            return False
        tw, th = data.shape[0], data.shape[1]
        # Local image-item coords (u, v) in [0,tw]x[0,th] -> camera coords on
        # the frustum base (x right, y down, z = depth) -> model space.
        local_to_cam = np.array(
            [
                [2 * half_w / tw, 0, 0, -half_w],
                [0, 2 * half_h / th, 0, -half_h],
                [0, 0, 0, depth],
                [0, 0, 0, 1],
            ],
            dtype=np.float64,
        )
        cam_to_model = np.eye(4)
        cam_to_model[:3, :3] = rot
        cam_to_model[:3, 3] = apex
        local = cam_to_model @ local_to_cam
        old = self._thumb_items.get(pose.image_name)
        if old is not None:
            if old[2] is data and np.array_equal(old[1], local):
                return True
            self.gl_view.removeItem(old[0])
        item = gl.GLImageItem(data, smooth=True)
        self.gl_view.addItem(item)
        self._thumb_items[pose.image_name] = (item, local, data)
        return True

    def _keep_thumbnails(self, names: set[str]) -> None:
        """Take every camera photo off the view but these."""
        for name in [n for n in self._thumb_items if n not in names]:
            self.gl_view.removeItem(self._thumb_items.pop(name)[0])

    def _on_thumbnails_ready(self) -> None:
        if self._camera_poses and self.show_cameras and self._stack.currentWidget() is self.gl_view:
            self._update_cameras()

    def set_selected_cameras(self, image_names) -> None:
        """Draw these cameras (COLMAP image names) highlighted."""
        names = set(image_names)
        if names == self._selected_cameras:
            return
        self._selected_cameras = names
        if self._camera_poses and self.show_cameras:
            self._update_cameras()

    def _camera_click(self, etype, event) -> None:
        """A plain left click (no drag) in navigate mode near a camera."""
        if etype == event.Type.MouseButtonPress and event.button() == Qt.MouseButton.LeftButton:
            self._click_pos = event.position()
            return
        if etype != event.Type.MouseButtonRelease or self._click_pos is None:
            return
        start, self._click_pos = self._click_pos, None
        if event.button() != Qt.MouseButton.LeftButton or self.tool_mode != "navigate":
            return
        pos = event.position()
        if abs(pos.x() - start.x()) + abs(pos.y() - start.y()) > 4:
            return  # a drag (orbit), not a click
        names, apex = self._camera_apex
        if not names or not self.show_cameras:
            return
        screen = self._project_model_to_screen(apex)
        if screen is None:
            return
        sx, sy, visible = screen
        dist = np.hypot(sx - pos.x(), sy - pos.y())
        dist[~visible] = np.inf
        k = int(np.argmin(dist))
        if dist[k] <= 14.0:
            shift = bool(event.modifiers() & Qt.KeyboardModifier.ShiftModifier)
            self.camera_clicked.emit(names[k], shift)

    def apply_theme(self, background: str) -> None:
        self.setStyleSheet(f"background-color: {background};")
        self.caption.setStyleSheet(f"color: #9CA3AF; font-size: 13px; background: {background};")
        self.gl_view.setBackgroundColor(background)
        self._background = background
        if self._splat_item is not None:
            self._splat_item.set_background(
                tuple(np.array([int(background[k : k + 2], 16) for k in (1, 3, 5)]) / 255.0)
            )

    def _thumbnail(self, image_name: str) -> np.ndarray | None:
        if image_name in self._thumb_cache:
            return self._thumb_cache[image_name]
        path = self._image_paths.get(image_name)
        if path is None:
            return None
        if not thumbnails.is_cached(path):
            thumbnails.loader.request([path])  # drawn when ready, never blocking
            return None
        rgb = thumbnails.thumbnail(path)
        if rgb is None:
            return None
        h, w = rgb.shape[:2]
        scale = THUMB_SIZE / max(h, w)
        if scale < 1:
            step = max(round(1 / scale), 1)
            rgb = rgb[::step, ::step]
        rgba = np.concatenate([rgb, np.full(rgb.shape[:2] + (1,), 255, dtype=np.uint8)], axis=2)
        data = np.ascontiguousarray(rgba.transpose(1, 0, 2))  # GLImageItem indexes data[x, y]
        self._thumb_cache[image_name] = data
        return data

    # --------------------------------------------------------------- gimbal

    def _gimbal_geometry(self) -> tuple[np.ndarray, float, list[np.ndarray]]:
        c = self.gl_view.opts["center"]
        center = np.array([c.x(), c.y(), c.z()], dtype=np.float64)
        radius = self._apparent_distance() * GIMBAL_RADIUS_FRACTION
        t = np.linspace(0, 2 * np.pi, 97)
        cos, sin, zero = np.cos(t), np.sin(t), np.zeros_like(t)
        unit_rings = [
            np.stack([zero, cos, sin], axis=1),  # around X
            np.stack([cos, zero, sin], axis=1),  # around Y
            np.stack([cos, sin, zero], axis=1),  # around Z
        ]
        return center, radius, [ring * radius + center for ring in unit_rings]

    def _update_gimbal(self) -> None:
        if not self.show_trackball or self._stack.currentWidget() is not self.gl_view:
            for ring in self._rings:
                ring.hide()
            return
        _center, _radius, rings = self._gimbal_geometry()
        if not self._rings:
            for pts, color in zip(rings, RING_COLORS, strict=True):
                ring = gl.GLLinePlotItem(
                    pos=pts.astype(np.float32), color=color, width=2, mode="line_strip"
                )
                ring.setGLOptions("translucent")
                self.gl_view.addItem(ring)
                self._rings.append(ring)
        for axis, (ring, pts) in enumerate(zip(self._rings, rings, strict=True)):
            color = RING_ACTIVE_COLOR if axis == self._ring_axis else RING_COLORS[axis]
            ring.setData(
                pos=pts.astype(np.float32), color=color, width=3 if axis == self._ring_axis else 2
            )
            ring.show()

    def _schedule_gimbal_update(self) -> None:
        QTimer.singleShot(0, self._update_gimbal)

    def _ring_drag_press(self, event) -> bool:
        if not (
            self.show_trackball
            and self._stack.currentWidget() is self.gl_view
            and event.button() == Qt.MouseButton.LeftButton
            and event.modifiers() == Qt.KeyboardModifier.NoModifier
        ):
            return False
        center, _radius, rings = self._gimbal_geometry()
        pos = event.position()
        best_axis, best_dist = None, np.inf
        for axis, pts in enumerate(rings):
            screen = self._project_display_to_screen(pts)
            if screen is None:
                continue
            sx, sy, visible = screen
            dist = np.hypot(sx - pos.x(), sy - pos.y())
            dist[~visible] = np.inf
            if dist.min() < best_dist:
                best_axis, best_dist = axis, float(dist.min())
        if best_axis is None or best_dist > RING_PICK_RADIUS_PX:
            return False
        self._ring_axis = best_axis
        self._ring_center = center
        self._ring_last_mouse = QPointF(pos)
        self._update_gimbal()
        return True

    def _ring_drag_move(self, event) -> bool:
        if self._ring_axis is None:
            return False
        screen = self._project_display_to_screen(self._ring_center[None, :])
        if screen is None:
            return True
        cx, cy = float(screen[0][0]), float(screen[1][0])
        pos = event.position()
        # Screen y grows downward; flip to y-up so atan2 gives a CCW angle.
        v0 = np.array([self._ring_last_mouse.x() - cx, cy - self._ring_last_mouse.y()])
        v1 = np.array([pos.x() - cx, cy - pos.y()])
        if np.linalg.norm(v0) < 2 or np.linalg.norm(v1) < 2:
            self._ring_last_mouse = QPointF(pos)
            return True
        angle = float(np.arctan2(v0[0] * v1[1] - v0[1] * v1[0], v0 @ v1))
        # A CCW screen drag is a right-handed rotation only if the axis points
        # toward the viewer.
        axis_vec = np.eye(3)[self._ring_axis]
        toward_viewer = (self._view_matrix()[:3, :3] @ axis_vec)[2] > 0
        if not toward_viewer:
            angle = -angle
        delta = axis_rotation(self._ring_axis, angle)
        self._model_rotation = delta @ self._model_rotation
        self._model_translation = (
            delta @ (self._model_translation - self._ring_center) + self._ring_center
        )
        self._ring_last_mouse = QPointF(pos)
        self._apply_model_transform()
        return True

    def _ring_drag_release(self, event) -> bool:
        if self._ring_axis is None:
            return False
        self._ring_axis = None
        self._update_gimbal()
        self.model_transform_changed.emit(
            self._model_rotation.tolist(), self._model_translation.tolist()
        )
        if self._region_center is not None:
            self._draw_geometry()  # the object turned inside the region box
        return True

    # --------------------------------------------------------------- region

    def _fit_region(self, mesh: tuple | None = None, everything: bool = False) -> None:
        # Percentile bounds, not min/max: sparse clouds always carry a few
        # far-off outlier points that would make the initial box useless.
        # `everything`: min/max, every point inside.
        pts = self._model_points(mesh)
        if pts is None:
            return
        pts = self._model_to_display(pts.astype(np.float64))
        if everything:
            lo, hi = pts.min(axis=0), pts.max(axis=0)
            margin = 0.51
        else:
            lo, hi = np.percentile(pts, 2, axis=0), np.percentile(pts, 98, axis=0)
            margin = 0.55
        self._region_center, self._region_half = (
            (lo + hi) / 2.0,
            np.maximum((hi - lo) * margin, 1e-6),
        )
        self._emit_region()

    def _emit_region(self) -> None:
        if self._region_center is None or self._region_half is None:
            self.region_changed.emit(None)
            return
        self.region_changed.emit((self._region_center.tolist(), (self._region_half * 2).tolist()))

    def _region_handle_points(self) -> np.ndarray | None:
        """8 corners then the center (display space)."""
        if self._region_center is None or self._region_half is None:
            return None
        corners = CORNER_SIGNS * self._region_half + self._region_center
        return np.vstack([corners, self._region_center[None, :]])

    def _update_region(self) -> None:
        handles = self._region_handle_points()
        if handles is None or not self.show_region:
            for item in (self._region_lines, self._region_handles):
                if item is not None:
                    item.hide()
            return
        corners = handles[:8]
        lines = np.array([corners[i] for edge in _BOX_EDGES for i in edge], dtype=np.float32)
        colors = np.array([HANDLE_COLOR] * 8 + [MOVE_HANDLE_COLOR], dtype=np.float32)
        sizes = np.array([11.0] * 8 + [14.0], dtype=np.float32)
        if self._region_lines is None:
            self._region_lines = gl.GLLinePlotItem(
                pos=lines, color=REGION_COLOR, width=2, mode="lines"
            )
            self.gl_view.addItem(self._region_lines)
            self._region_handles = gl.GLScatterPlotItem(
                pos=handles, color=colors, size=sizes, pxMode=True
            )
            self.gl_view.addItem(self._region_handles)
        else:
            self._region_lines.setData(pos=lines)
            self._region_handles.setData(pos=handles, color=colors, size=sizes)
        self._region_lines.show()
        self._region_handles.show()

    def _region_drag_press(self, event) -> bool:
        if not (
            self.show_region
            and self._region_center is not None
            and self._region_half is not None
            and event.button() == Qt.MouseButton.LeftButton
            and event.modifiers() == Qt.KeyboardModifier.NoModifier
        ):
            return False
        handle: int | str | None = None
        if self.tool_mode == "move_region":
            handle = "move"
        else:
            screen = self._project_display_to_screen(self._region_handle_points())
            if screen is None:
                return False
            sx, sy, visible = screen
            pos = event.position()
            dist = np.hypot(sx - pos.x(), sy - pos.y())
            dist[~visible] = np.inf
            idx = int(np.argmin(dist))
            if dist[idx] > HANDLE_PICK_RADIUS_PX:
                return False
            handle = "move" if idx == 8 else idx
        self._drag_handle = handle
        self._drag_start_mouse = event.position().toPoint()
        self._drag_start_center = self._region_center.copy()
        self._drag_start_half = self._region_half.copy()
        return True

    def _region_drag_move(self, event) -> bool:
        if self._drag_handle is None:
            return False
        delta = event.position().toPoint() - self._drag_start_mouse
        if self._drag_handle == "move":
            shift = self._screen_delta_to_display(self._drag_start_center, delta.x(), delta.y())
            self._region_center = self._drag_start_center + shift
        else:
            # Resize: the opposite corner stays put and the box stays a box.
            signs = CORNER_SIGNS[self._drag_handle]
            start_corner = self._drag_start_center + signs * self._drag_start_half
            fixed = self._drag_start_center - signs * self._drag_start_half
            moved = start_corner + self._screen_delta_to_display(start_corner, delta.x(), delta.y())
            self._region_center = (fixed + moved) / 2.0
            self._region_half = np.maximum(np.abs(moved - fixed) / 2.0, 1e-6)
        self._update_region()
        return True

    def _region_drag_release(self, event) -> bool:
        if self._drag_handle is None:
            return False
        self._drag_handle = None
        self._emit_region()
        self._draw_geometry()
        return True

    # -------------------------------------------------------- ground grid

    def _ground_radius(self) -> float:
        # Just outside the model, not at the grid's far edge: that is off
        # screen at the default zoom.
        return self._spread * 1.15

    def _ground_handle_points(self) -> np.ndarray:
        """Midpoints of the ground frame's four edges (display space)."""
        r = self._ground_radius()
        z = self._ground_level
        return np.array([[r, 0, z], [-r, 0, z], [0, r, z], [0, -r, z]], dtype=np.float64)

    def _update_ground(self) -> None:
        if self._grid is None:
            return
        self._grid.resetTransform()
        self._grid.translate(0, 0, self._ground_level)
        handles = self._ground_handle_points().astype(np.float32)
        size = 20.0 if self._ground_hover or self._ground_drag is not None else 15.0
        r, z = self._ground_radius(), self._ground_level
        square = np.array(
            [[r, r, z], [-r, r, z], [-r, -r, z], [r, -r, z], [r, r, z]], dtype=np.float32
        )
        if self._ground_frame is None:
            self._ground_frame = gl.GLLinePlotItem(
                pos=square, color=GROUND_HANDLE_COLOR, width=2, mode="line_strip"
            )
            self.gl_view.addItem(self._ground_frame)
        else:
            self._ground_frame.setData(pos=square)
        if self._ground_handles is None:
            self._ground_handles = gl.GLScatterPlotItem(
                pos=handles, color=GROUND_HANDLE_COLOR, size=size, pxMode=True
            )
            self._ground_handles.setGLOptions("opaque")
            self.gl_view.addItem(self._ground_handles)
        else:
            self._ground_handles.setData(pos=handles, size=size)

    def _ground_handle_hit(self, pos) -> bool:
        if self._grid is None or self._stack.currentWidget() is not self.gl_view:
            return False
        screen = self._project_display_to_screen(self._ground_handle_points())
        if screen is None:
            return False
        sx, sy, visible = screen
        dist = np.hypot(sx - pos.x(), sy - pos.y())
        dist[~visible] = np.inf
        return bool(dist.min() <= HANDLE_PICK_RADIUS_PX)

    def _ground_drag_press(self, event) -> bool:
        if not (
            event.button() == Qt.MouseButton.LeftButton
            and event.modifiers() == Qt.KeyboardModifier.NoModifier
            and self._ground_handle_hit(event.position())
        ):
            return False
        self._ground_drag = (self._ground_level, event.position().toPoint())
        return True

    def _ground_drag_move(self, event) -> bool:
        if self._ground_drag is None:
            hover = self._ground_handle_hit(event.position())
            if hover != self._ground_hover:
                self._ground_hover = hover
                if hover:
                    self.gl_view.setCursor(Qt.CursorShape.SizeVerCursor)
                else:
                    self.set_tool_mode(self.tool_mode)  # back to the tool's cursor
                self._update_ground()
            return False
        start_level, start_mouse = self._ground_drag
        delta = event.position().toPoint() - start_mouse
        # Move along the screen image of the vertical axis, so dragging the
        # handle up/down moves the grid up/down whatever the view angle.
        anchor = self._ground_handle_points()[0].copy()
        anchor[2] = start_level
        screen = self._project_display_to_screen(np.vstack([anchor, anchor + [0, 0, self._spread]]))
        if screen is None:
            return True
        sx, sy, visible = screen
        axis = np.array([sx[1] - sx[0], sy[1] - sy[0]])
        length2 = float(axis @ axis)
        if not visible.all() or length2 < 4.0:  # looking straight down: z has no screen direction
            return True
        self._ground_level = (
            start_level + float(np.array([delta.x(), delta.y()]) @ axis) / length2 * self._spread
        )
        self._update_ground()
        return True

    def _ground_drag_release(self, event) -> bool:
        if self._ground_drag is None:
            return False
        self._ground_drag = None
        self._update_ground()
        self.ground_changed.emit(self._ground_level)
        return True

    def lowest_points_level(self) -> float | None:
        """Display-space z under the model: the 2nd percentile of the drawn
        points (not the minimum — clouds have stray points far below)."""
        pts = self._displayed_xyz  # the cloud inside the region, as drawn
        if pts is None or pts.shape[0] == 0:
            pts = self._model_points()  # a mesh
        if pts is None or pts.shape[0] == 0:
            return None
        return float(np.percentile(self._model_to_display(pts.astype(np.float64))[:, 2], 2))

    def set_ground_level(self, level: float) -> None:
        self._ground_level = float(level)
        self._update_ground()

    def _view_matrix(self) -> np.ndarray:
        v = self.gl_view.viewMatrix()
        return np.array([[v[i, j] for j in range(4)] for i in range(4)], dtype=np.float64)

    def _screen_delta_to_display(self, anchor: np.ndarray, dx: int, dy: int) -> np.ndarray:
        """Pixel drag -> display-space displacement in the plane through
        `anchor` parallel to the screen, so a dragged handle stays under the
        cursor."""
        view = self._view_matrix()
        right, up = view[0, :3], view[1, :3]
        depth = -(view @ np.append(anchor, 1.0))[2]
        # pyqtgraph's fov is horizontal (see GLViewWidget.projectionMatrix).
        w = max(self.gl_view.width(), 1)
        units_per_px = (
            2.0 * max(depth, 1e-6) * np.tan(np.radians(self.gl_view.opts["fov"]) / 2.0) / w
        )
        return (right * dx - up * dy) * units_per_px

    # -------------------------------------------------------- box selection

    def _nearest_model_point(self, pos) -> np.ndarray | None:
        """Model-space position of the drawn point (cloud point or mesh
        vertex) under the cursor, the front one if several."""
        pts = self._displayed_xyz
        if pts is None or len(pts) == 0:
            pts = self._model_points()
        if pts is None or len(pts) == 0:
            return None
        screen = self._project_model_to_screen(np.asarray(pts))
        if screen is None:
            return None
        sx, sy, visible = screen
        dist = np.hypot(sx - pos.x(), sy - pos.y())
        dist[~visible] = np.inf
        near = np.flatnonzero(dist < 8.0)
        if len(near) == 0:
            return None
        camera = self.gl_view.cameraPosition()
        eye = np.array([camera.x(), camera.y(), camera.z()])
        depth = np.linalg.norm(
            self._model_to_display(np.asarray(pts)[near].astype(np.float64)) - eye, axis=1
        )
        return np.asarray(pts)[near[int(np.argmin(depth))]].astype(np.float64)

    def _measure_press(self, event) -> bool:
        if not (self.tool_mode == "measure" and event.button() == Qt.MouseButton.LeftButton):
            return False
        point = self._nearest_model_point(event.position())
        if point is None:
            return True
        if len(self._measure_points) >= 2:
            self._measure_points = []
        self._measure_points.append(point)
        self._draw_measurement()
        if len(self._measure_points) == 2:
            self.measured.emit(
                float(np.linalg.norm(self._measure_points[1] - self._measure_points[0]))
            )
        return True

    def clear_measurement(self) -> None:
        self._measure_points = []
        self._draw_measurement()

    def _draw_measurement(self) -> None:
        if not self._measure_points:
            for item in (self._measure_line, self._measure_marks):
                if item is not None:
                    item.hide()
            return
        pts = np.asarray(self._measure_points, dtype=np.float32)
        if self._measure_marks is None:
            self._measure_marks = gl.GLScatterPlotItem(
                pos=pts, color=MEASURE_COLOR, size=12, pxMode=True
            )
            self._measure_marks.setGLOptions("opaque")
            self._measure_line = gl.GLLinePlotItem(
                pos=pts, color=MEASURE_COLOR, width=3, mode="line_strip"
            )
            self._measure_line.setGLOptions("opaque")
            self.gl_view.addItem(self._measure_line)
            self.gl_view.addItem(self._measure_marks)
            self._apply_model_transform()
        self._measure_marks.setData(pos=pts)
        self._measure_line.setData(pos=pts)
        self._measure_marks.show()
        self._measure_line.setVisible(len(pts) == 2)

    def set_markers(self, markers: list[tuple[np.ndarray, str, tuple]]) -> None:
        """Ground control markers: (cloud position, label, rgba) each,
        drawn as dots with their labels over everything."""
        for item in self._marker_labels:
            self.gl_view.removeItem(item)
        self._marker_labels = []
        if not markers:
            if self._marker_dots is not None:
                self._marker_dots.hide()
            return
        pts = np.asarray([m[0] for m in markers], dtype=np.float32)
        colors = np.asarray([m[2] for m in markers], dtype=np.float32)
        if self._marker_dots is None:
            self._marker_dots = gl.GLScatterPlotItem(pos=pts, color=colors, size=11, pxMode=True)
            self._marker_dots.setGLOptions("translucent")
            self._marker_dots.setDepthValue(10)
            self.gl_view.addItem(self._marker_dots)
        self._marker_dots.setData(pos=pts, color=colors)
        self._marker_dots.show()
        for xyz, label, rgba in markers:
            font = QFont()
            font.setBold(True)
            text = gl.GLTextItem(
                pos=np.asarray(xyz, dtype=np.float32),
                text=f"  {label}",
                color=tuple(int(255 * c) for c in rgba),
                font=font,
            )
            self.gl_view.addItem(text)
            self._marker_labels.append(text)
        self._apply_model_transform()

    # ------------------------------------------------------------ floor plan

    def set_plan_overlay(
        self,
        walls: list[tuple[np.ndarray, bool]],
        openings: np.ndarray,
        plane: np.ndarray | None,
        opacity: float,
    ) -> None:
        """A floor plan over the model, in cloud coordinates: walls as
        prisms ((8, 3): the footprint at the bottom, then at the top;
        measured or not), openings as (k, 2, 3) segments and the cutting
        plane as a (4, 3) quad. Nothing when all are empty."""
        for item in self._plan_items:
            self.gl_view.removeItem(item)
        self._plan_items = []
        a = float(np.clip(opacity, 0.0, 1.0))
        if walls:
            corners = self._to_model(np.concatenate([w for w, _m in walls]).astype(np.float32))
            box = np.array(
                [
                    [0, 2, 1],
                    [0, 3, 2],
                    [4, 5, 6],
                    [4, 6, 7],
                    *[[i, (i + 1) % 4, (i + 1) % 4 + 4] for i in range(4)],
                    *[[i, (i + 1) % 4 + 4, i + 4] for i in range(4)],
                ]
            )
            faces = np.concatenate([box + 8 * k for k in range(len(walls))])
            colours = np.concatenate(
                [
                    np.tile(PLAN_WALL_COLOR if m else PLAN_WALL_DEFAULT_COLOR, (len(box), 1))
                    for _w, m in walls
                ]
            ).astype(np.float32)
            colours[:, 3] = a
            item = gl.GLMeshItem(
                meshdata=gl.MeshData(vertexes=corners, faces=faces, faceColors=colours),
                smooth=False,
                drawEdges=a > 0,
                edgeColor=(0.1, 0.05, 0.02, min(1.0, a + 0.2)),
            )
            item.setGLOptions("translucent" if a < 1 else "opaque")
            self._plan_items.append(item)
        if len(openings):
            segs = self._to_model(np.asarray(openings, dtype=np.float32).reshape(-1, 3))
            item = gl.GLLinePlotItem(
                pos=segs, color=(*PLAN_OPENING_COLOR[:3], max(a, 0.4)), width=3, mode="lines"
            )
            item.setGLOptions("translucent")
            self._plan_items.append(item)
        if plane is not None:
            quad = self._to_model(np.asarray(plane, dtype=np.float32))
            fill = gl.GLMeshItem(
                meshdata=gl.MeshData(
                    vertexes=quad,
                    faces=np.array([[0, 1, 2], [0, 2, 3]]),
                    faceColors=np.tile((*PLAN_PLANE_COLOR[:3], 0.12 * a + 0.04), (2, 1)).astype(
                        np.float32
                    ),
                ),
                smooth=False,
            )
            fill.setGLOptions("translucent")
            outline = gl.GLLinePlotItem(
                pos=np.r_[quad, quad[:1]], color=PLAN_PLANE_COLOR, width=1.5, mode="line_strip"
            )
            outline.setGLOptions("translucent")
            self._plan_items += [fill, outline]
        for item in self._plan_items:
            item.setDepthValue(5)
            self.gl_view.addItem(item)
        self._apply_model_transform()

    def set_section(self, point: np.ndarray | None, normal: np.ndarray | None = None) -> None:
        """Hide the model above a plane (cloud coordinates; `normal`
        points to the hidden side); None shows it whole again."""
        section = None
        if point is not None and normal is not None:
            n = np.asarray(normal, dtype=np.float64) @ self._up_rotation.T.astype(np.float64)
            n /= max(np.linalg.norm(n), 1e-12)
            section = (
                self._to_model(np.asarray(point, dtype=np.float32)[None])[0].astype(np.float64),
                n,
            )
        if section is None and self._section is None:
            return
        self._section = section
        self._draw_geometry()

    def _point_under(self, pos, radius: float = 7.0) -> int | None:
        """Full-cloud index of the drawn point nearest `pos` (the front
        one when several overlap), None if none is within `radius` px."""
        if self._displayed_xyz is None or len(self._displayed_xyz) == 0:
            return None
        screen = self._project_model_to_screen(self._displayed_xyz)
        if screen is None:
            return None
        sx, sy, visible = screen
        dist = np.hypot(sx - pos.x(), sy - pos.y())
        dist[~visible] = np.inf
        near = np.flatnonzero(dist < radius)
        if len(near) == 0:
            return None
        camera = self.gl_view.cameraPosition()
        eye = np.array([camera.x(), camera.y(), camera.z()])
        depth = np.linalg.norm(
            self._model_to_display(self._displayed_xyz[near].astype(np.float64)) - eye, axis=1
        )
        return int(self._displayed_original_indices[near[int(np.argmin(depth))]])

    def _pick_press(self, event) -> bool:
        """Pick Surface tool: the drawn point nearest the cursor."""
        if not (
            self.tool_mode == "pick_surface"
            and event.button() == Qt.MouseButton.LeftButton
            and self._displayed_xyz is not None
            and len(self._displayed_xyz) > 0
        ):
            return False
        index = self._point_under(event.position())
        if index is not None:
            self.point_picked.emit(index)
        return True

    def _paint_press(self, event) -> bool:
        if not (self.tool_mode == "paint" and event.button() == Qt.MouseButton.LeftButton):
            return False
        self._painting = True
        self._paint_last = None
        self._paint_move(event)
        return True

    def _paint_move(self, event) -> bool:
        if not self._painting:
            return False
        pos = event.position()
        if (
            self._paint_last is not None
            and np.hypot(pos.x() - self._paint_last.x(), pos.y() - self._paint_last.y()) < 6
        ):
            return True
        self._paint_last = pos
        index = self._point_under(pos, 10.0)
        if index is not None:
            self.point_painted.emit(index)
        return True

    def _paint_release(self, event) -> bool:
        if not (self._painting and event.button() == Qt.MouseButton.LeftButton):
            return False
        self._painting = False
        self.paint_finished.emit()
        return True

    def _box_select_press(self, event) -> bool:
        if not (
            event.button() == Qt.MouseButton.LeftButton
            and (
                self.tool_mode == "select"
                or event.modifiers() & Qt.KeyboardModifier.ControlModifier
            )
            and self._displayed_xyz is not None
        ):
            return False
        self._box_selecting = True
        self._rubber_band_origin = event.position().toPoint()
        self._rubber_band.setGeometry(QRect(self._rubber_band_origin, QPoint()))
        self._rubber_band.show()
        return True

    def _box_select_move(self, event) -> bool:
        if not self._box_selecting:
            return False
        self._rubber_band.setGeometry(
            QRect(self._rubber_band_origin, event.position().toPoint()).normalized()
        )
        return True

    def _box_select_release(self, event) -> bool:
        if not self._box_selecting:
            return False
        self._box_selecting = False
        rect = self._rubber_band.geometry()
        self._rubber_band.hide()
        self._apply_box_selection(rect)
        return True

    def _apply_box_selection(self, rect: QRect) -> None:
        if self._displayed_xyz is None or self._displayed_xyz.shape[0] == 0:
            return
        screen = self._project_model_to_screen(self._displayed_xyz)
        if screen is None:
            return
        sx, sy, visible = screen
        inside = visible & (sx >= rect.left()) & (sx <= rect.right())
        inside &= (sy >= rect.top()) & (sy <= rect.bottom())
        self._selected_mask = inside
        self._refresh_selection_colors()

    def _project_model_to_screen(self, xyz: np.ndarray):
        return self._project_display_to_screen(self._model_to_display(xyz.astype(np.float64)))

    def _project_display_to_screen(
        self, xyz: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
        """Display space -> widget-pixel coordinates, using the GL view's
        actual projection and view matrices so hit-testing matches what is
        drawn."""
        w, h = self.gl_view.width(), self.gl_view.height()
        if w <= 0 or h <= 0:
            return None
        viewport = (0, 0, w, h)
        mvp = self.gl_view.projectionMatrix(viewport, viewport) * self.gl_view.viewMatrix()
        m = np.array([[mvp[i, j] for j in range(4)] for i in range(4)], dtype=np.float64)
        homogeneous = np.concatenate([xyz, np.ones((xyz.shape[0], 1))], axis=1)
        clip = homogeneous @ m.T
        visible = clip[:, 3] > 1e-6
        safe_w = np.where(visible, clip[:, 3], 1.0)
        screen_x = (clip[:, 0] / safe_w * 0.5 + 0.5) * w
        screen_y = (1.0 - (clip[:, 1] / safe_w * 0.5 + 0.5)) * h
        return screen_x, screen_y, visible

    def set_point_overlay(self, rgba: np.ndarray | None) -> None:
        """Colour the displayed cloud by `rgba` (one row per point of the
        full cloud), or back to photo colours with None."""
        self._point_overlay = rgba
        if self._last_refresh is not None:
            self.refresh(*self._last_refresh)

    def recolor_overlay(self, rgba: np.ndarray) -> None:
        """Change the overlay colours of the cloud on screen in place (fast:
        no rebuild), keeping the selection — for live painting."""
        self._point_overlay = rgba
        idx = self._displayed_original_indices
        if self._scatter is None or idx is None or len(rgba) <= (idx.max() if len(idx) else 0):
            return
        self._displayed_base_rgba = rgba[idx]
        if self._selected_mask is None or len(self._selected_mask) != len(idx):
            self._selected_mask = np.zeros(len(idx), dtype=bool)
        self._refresh_selection_colors()

    def selected_points(self) -> np.ndarray:
        """Full-cloud indices of the selected / highlighted points."""
        if self._selected_mask is None or self._displayed_original_indices is None:
            return np.zeros(0, dtype=np.int64)
        if len(self._selected_mask) != len(self._displayed_original_indices):
            return np.zeros(0, dtype=np.int64)
        return self._displayed_original_indices[self._selected_mask]

    def up_in_cloud(self) -> np.ndarray:
        """The viewport's up direction (display z) in cloud coordinates."""
        return self._up_rotation.T @ self._model_rotation.T @ np.array([0.0, 0.0, 1.0])

    def highlight_points(self, mask: np.ndarray | None, color: tuple | None = None) -> int:
        """Select (red) the points of the displayed cloud where `mask` (one
        entry per point of the full cloud) is True; None clears. Returns
        how many of them are on screen (the region may hide some)."""
        if self._displayed_original_indices is None or self._displayed_base_rgba is None:
            return 0
        self._selection_color = color or SELECTION_COLOR
        if mask is None:
            self._selected_mask = np.zeros(len(self._displayed_original_indices), dtype=bool)
        else:
            self._selected_mask = np.asarray(mask, dtype=bool)[self._displayed_original_indices]
        self._refresh_selection_colors()
        return int(self._selected_mask.sum())

    def _refresh_selection_colors(self) -> None:
        if (
            self._scatter is None
            or self._displayed_base_rgba is None
            or self._selected_mask is None
        ):
            return
        rgba = self._displayed_base_rgba.copy()
        rgba[self._selected_mask] = np.array(self._selection_color, dtype=np.float32)
        self._scatter.setData(color=rgba)

    def _delete_selected_points(self) -> None:
        if self._selected_mask is None or self._displayed_original_indices is None:
            return
        if not self._selected_mask.any():
            return
        self.points_delete_requested.emit(
            self._displayed_original_indices[self._selected_mask].tolist()
        )

    # --------------------------------------------------------------- events

    def eventFilter(self, watched, event) -> bool:
        if watched is not self.gl_view:
            return super().eventFilter(watched, event)
        etype = event.type()
        if etype == event.Type.DragEnter:
            self.dragEnterEvent(event)
            return event.isAccepted()
        if etype == event.Type.Drop:
            self.dropEvent(event)
            return event.isAccepted()
        if getattr(self, "fly_mode", False) and self._fly_event(etype, event):
            return True
        if etype == event.Type.KeyPress:
            if self._handle_numpad_view(event):
                self._schedule_gimbal_update()
                return True
            if event.key() == Qt.Key.Key_Delete:
                self._delete_selected_points()
                return True
            if event.key() == Qt.Key.Key_Escape:
                self.highlight_points(None)  # clear the selection / highlight
                self.clear_measurement()
                return True
        if self._pan_event(etype, event):
            return True
        self._camera_click(etype, event)
        if etype == event.Type.MouseButtonPress and (
            self._ground_drag_press(event)
            or self._region_drag_press(event)
            or self._pick_press(event)
            or self._paint_press(event)
            or self._measure_press(event)
            or self._ring_drag_press(event)
            or self._box_select_press(event)
        ):
            return True
        if etype == event.Type.MouseMove:
            if (
                self._region_drag_move(event)
                or self._paint_move(event)
                or self._ground_drag_move(event)
                or self._ring_drag_move(event)
                or self._box_select_move(event)
            ):
                return True
            self._schedule_gimbal_update()
        if etype == event.Type.MouseButtonRelease and (
            self._region_drag_release(event)
            or self._paint_release(event)
            or self._ground_drag_release(event)
            or self._ring_drag_release(event)
            or self._box_select_release(event)
        ):
            return True
        if etype == event.Type.Wheel:
            self._schedule_gimbal_update()
        return super().eventFilter(watched, event)

    def _pan_event(self, etype, event) -> bool:
        """Right- or middle-drag moves the view in the screen plane, so
        dragging up lifts the model (Metashape/Blender style; pyqtgraph's
        own middle-drag pans along the ground instead)."""
        pan_buttons = Qt.MouseButton.RightButton | Qt.MouseButton.MiddleButton
        if etype == event.Type.MouseButtonPress and event.button() & pan_buttons:
            self._pan_last = event.position()
            self._right_press = (
                event.position() if event.button() == Qt.MouseButton.RightButton else None
            )
            return True
        if (
            etype == event.Type.MouseMove
            and self._pan_last is not None
            and event.buttons() & pan_buttons
        ):
            pos = event.position()
            diff = pos - self._pan_last
            self._pan_last = pos
            self.gl_view.pan(diff.x(), diff.y(), 0, relative="view")
            self._schedule_gimbal_update()
            return True
        if (
            etype == event.Type.MouseButtonRelease
            and event.button() & pan_buttons
            and self._pan_last is not None
        ):
            if not event.buttons() & pan_buttons:
                self._pan_last = None
            start, self._right_press = self._right_press, None
            if event.button() == Qt.MouseButton.RightButton and start is not None:
                pos = event.position()
                if abs(pos.x() - start.x()) + abs(pos.y() - start.y()) <= 4:  # a click, not a pan
                    self._context_menu(pos)
            return True
        return False

    # ------------------------------------------------------- context menu

    def _context_menu(self, pos: QPointF) -> None:
        # Parented to the window: the viewport's own background style would
        # leak into the menu.
        menu = QMenu(self.window())
        point = self._nearest_model_point(pos)
        here = menu.addAction(
            "Center View Here", lambda: self.center_view(self._model_to_display(point))
        )
        here.setEnabled(point is not None)
        if point is None:
            here.setToolTip("No point or model under the cursor")
        menu.addAction("Center View", lambda: self.center_view(None))
        menu.addAction("Reset View", self.reset_view)
        menu.addSeparator()
        ortho = menu.addAction(
            "Orthographic\t5", lambda: self.set_orthographic(not self.orthographic)
        )
        ortho.setCheckable(True)
        ortho.setChecked(self.orthographic)
        views = menu.addMenu("Predefined Views")
        for name in ("top", "bottom", "front", "back", "right", "left"):
            views.addAction(name.capitalize(), lambda n=name: self.set_view(n))
        if self._model_points() is not None:
            region = menu.addMenu("Region")
            region.addAction("Fit to Main Body", self.reset_region)
            region.addAction("Fit to Everything", lambda: self.reset_region(everything=True))
            remove = region.addAction("Remove Region", self.region_remove_requested.emit)
            remove.setEnabled(self._region_center is not None)
        menu.exec(self.gl_view.mapToGlobal(pos.toPoint()))

    def center_view(self, display_point: np.ndarray | None) -> None:
        """Orbit around this point (display space), keeping the angle and
        distance; None: the middle of the region (or of the model)."""
        if display_point is None:
            bounds = self.current_bounds()
            display_point = (
                np.asarray(bounds[0], dtype=np.float64) if bounds is not None else np.zeros(3)
            )
        x, y, z = (float(v) for v in display_point)
        self.gl_view.setCameraPosition(pos=Vector(x, y, z))
        self._schedule_gimbal_update()

    def set_orthographic(self, on: bool) -> None:
        """Orthographic (no perspective: parallel lines stay parallel, as a
        plan or elevation) or perspective, the model keeping its size on
        screen. Orthographic is a very narrow camera very far away."""
        if on == self.orthographic:
            return
        opts = self.gl_view.opts
        old_fov = opts["fov"]
        new_fov = ORTHO_FOV if on else self._perspective_fov
        if on:
            self._perspective_fov = old_fov
        ratio = np.tan(np.radians(old_fov) / 2) / np.tan(np.radians(new_fov) / 2)
        opts["fov"] = new_fov
        self.orthographic = on
        self.gl_view.setCameraPosition(distance=opts["distance"] * ratio)
        self._schedule_gimbal_update()
        self.projection_changed.emit(on)

    def _projection_matrix(self, region, viewport):
        """pyqtgraph's projection, but in orthographic mode (a narrow
        camera far away) with clip planes around the scene instead of
        0.001-1000x the distance, which would leave too little depth
        precision (the grid would show through the model)."""
        if not self.orthographic:
            return self._default_projection(region, viewport)
        from PySide6.QtGui import QMatrix4x4

        x0, y0, w, h = viewport
        opts = self.gl_view.opts
        dist = opts["distance"]
        near, far = dist * 0.5, dist * 1.5
        r = near * np.tan(0.5 * np.radians(opts["fov"]))
        t = r * h / w
        matrix = QMatrix4x4()
        matrix.frustum(
            r * ((region[0] - x0) * (2.0 / w) - 1),
            r * ((region[0] + region[2] - x0) * (2.0 / w) - 1),
            t * ((region[1] - y0) * (2.0 / h) - 1),
            t * ((region[1] + region[3] - y0) * (2.0 / h) - 1),
            near,
            far,
        )
        return matrix

    def _apparent_distance(self) -> float:
        """The camera distance at which the perspective view would show
        what is shown now (= the distance, in perspective)."""
        opts = self.gl_view.opts
        if not self.orthographic:
            return float(opts["distance"])
        return (
            float(opts["distance"])
            * np.tan(np.radians(opts["fov"]) / 2)
            / np.tan(np.radians(self._perspective_fov) / 2)
        )

    def _fitting_distance(self) -> float:
        """Camera distance that frames the model, in either projection."""
        distance = self._spread * 3.0
        if self.orthographic:
            fov = self.gl_view.opts["fov"]
            distance *= np.tan(np.radians(self._perspective_fov) / 2) / np.tan(np.radians(fov) / 2)
        return distance

    def region_corners_in_cloud(self) -> np.ndarray | None:
        """The region box's 8 corners in reconstruction (cloud) coordinates,
        corner k at +half on axis i when bit i of k is set; None without a
        region."""
        if self._region_center is None or self._region_half is None:
            return None
        signs = np.array(
            [[1 if k & (1 << i) else -1 for i in range(3)] for k in range(8)], dtype=np.float64
        )
        display = np.asarray(self._region_center, dtype=np.float64) + signs * np.asarray(
            self._region_half, dtype=np.float64
        )
        model = (display - self._model_translation) @ self._model_rotation  # inverse rotation
        return (model + self._origin) @ self._up_rotation.astype(np.float64)

    def points_in_region(self, xyz: np.ndarray) -> np.ndarray | None:
        """Mask of reconstruction-space points inside the region box, or
        None when there is no region (so callers can limit processing to
        it, like Metashape builds only inside its region)."""
        if self._region_center is None or self._region_half is None:
            return None
        return self._region_mask(self._to_model(np.asarray(xyz, dtype=np.float32)))

    def _handle_numpad_view(self, event) -> bool:
        key = event.key()
        if key == NUMPAD_PROJECTION_KEY:
            self.set_orthographic(not self.orthographic)
            return True
        if key == NUMPAD_HOME_KEY:
            elevation, azimuth = self._home_view
        elif event.modifiers() & Qt.KeyboardModifier.ControlModifier and key in NUMPAD_VIEWS_CTRL:
            elevation, azimuth = NUMPAD_VIEWS_CTRL[key]
        elif key in NUMPAD_VIEWS:
            elevation, azimuth = NUMPAD_VIEWS[key]
        else:
            return False
        self.gl_view.setCameraPosition(elevation=elevation, azimuth=azimuth)
        return True

    def dragEnterEvent(self, event: QDragEnterEvent) -> None:
        if event.mimeData().hasUrls():
            event.acceptProposedAction()

    def dropEvent(self, event: QDropEvent) -> None:
        paths = [
            Path(url.toLocalFile())
            for url in event.mimeData().urls()
            if url.isLocalFile()
            and Path(url.toLocalFile()).suffix.lower() in IMAGE_SUFFIXES | VIDEO_SUFFIXES
        ]
        if not paths:
            return
        event.acceptProposedAction()
        self.files_dropped.emit(paths)
