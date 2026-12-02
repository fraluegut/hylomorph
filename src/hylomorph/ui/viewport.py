"""Central 3D viewport.

Renders the real sparse point cloud once a chunk has been aligned (orbit /
zoom via pyqtgraph's OpenGL view); before that it honestly reports an empty
scene instead of drawing a fabricated model. Dense cloud, mesh and texture
display will replace/extend this once those stages exist.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pyqtgraph.opengl as gl
from PySide6.QtCore import QPoint, QRect, Qt, Signal
from PySide6.QtGui import QDragEnterEvent, QDropEvent
from PySide6.QtWidgets import QLabel, QRubberBand, QStackedLayout, QWidget

from hylomorph.core.chunk import Chunk, ReconstructionStatus
from hylomorph.engines.colmap.sfm import SparsePointCloud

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

#: Which reconstructed axis is "up" -> rotation that maps it onto +Z, since
#: COLMAP's reconstructions have no notion of a ground plane and the grid/
#: numpad views here assume +Z is up. Values chosen so each is a proper
#: rotation (det=+1), not a mirrored reflection.
UP_AXIS_OPTIONS = ["+X", "-X", "+Y", "-Y", "+Z", "-Z"]
_UP_AXIS_ROTATIONS: dict[str, np.ndarray] = {
    "+Z": np.eye(3),
    "-Z": np.array([[1, 0, 0], [0, -1, 0], [0, 0, -1]], dtype=np.float32),
    "+X": np.array([[0, 0, -1], [0, 1, 0], [1, 0, 0]], dtype=np.float32),
    "-X": np.array([[0, 0, 1], [0, 1, 0], [-1, 0, 0]], dtype=np.float32),
    "+Y": np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]], dtype=np.float32),
    "-Y": np.array([[1, 0, 0], [0, 0, 1], [0, -1, 0]], dtype=np.float32),
}


def rotation_for_up_axis(up_axis: str) -> np.ndarray:
    return _UP_AXIS_ROTATIONS.get(up_axis, _UP_AXIS_ROTATIONS["+Z"])


class Viewport(QWidget):
    #: Emitted with local file paths when image files are dropped on the
    #: viewport. The GL sub-widget (gl.GLViewWidget) is backed by a native
    #: window on some platforms and does not bubble drag/drop events up to
    #: QMainWindow, so this widget must accept drops itself instead of
    #: relying on the main window's dragEnterEvent/dropEvent.
    files_dropped = Signal(list)

    #: Emitted with the indices (into the currently displayed point cloud's
    #: xyz/rgb lists) the user box-selected then pressed Delete on.
    points_delete_requested = Signal(list)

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
        self._scatter: gl.GLScatterPlotItem | None = None
        self._mesh_item: gl.GLMeshItem | None = None
        self._grid_added = False
        self._up_axis = "+Z"
        self._roi: tuple[np.ndarray, np.ndarray] | None = None  # (center, size)
        self._roi_box: gl.GLLinePlotItem | None = None

        # Box-select state (Ctrl+drag): screen-space xyz/colors/original-index
        # for whatever point cloud is currently drawn, plus the current
        # selection into it — see _displayed_world_xyz's docstring below.
        self._displayed_world_xyz: np.ndarray | None = None
        self._displayed_base_rgba: np.ndarray | None = None
        self._displayed_original_indices: np.ndarray | None = None
        self._selected_mask: np.ndarray | None = None
        self._rubber_band = QRubberBand(QRubberBand.Shape.Rectangle, self.gl_view)
        self._rubber_band_origin = QPoint()
        self._box_selecting = False

        self._stack = QStackedLayout(self)
        self._stack.addWidget(self.caption)
        self._stack.addWidget(self.gl_view)
        self._stack.setCurrentWidget(self.caption)

    def refresh(self, chunk: Chunk | None, point_cloud: SparsePointCloud | None = None) -> None:
        if chunk is None:
            self._stack.setCurrentWidget(self.caption)
            self.caption.setText("No chunk loaded")
            return

        self._up_axis = chunk.up_axis
        self._roi = (
            (np.array(chunk.roi_center, dtype=np.float32), np.array(chunk.roi_size, dtype=np.float32))
            if chunk.roi_center is not None and chunk.roi_size is not None
            else None
        )

        if chunk.photo_count == 0:
            self._stack.setCurrentWidget(self.caption)
            self.caption.setText(f"{chunk.name}: no photos imported yet")
            return

        if chunk.mesh_status == ReconstructionStatus.BUILT and chunk.mesh_path and self._show_mesh(chunk.mesh_path):
            return

        if chunk.sparse_cloud_status == ReconstructionStatus.BUILT and point_cloud and point_cloud.xyz:
            self._show_point_cloud(point_cloud)
            return

        self._stack.setCurrentWidget(self.caption)
        if chunk.sparse_cloud_status == ReconstructionStatus.FAILED:
            self.caption.setText(f"{chunk.name}: alignment failed — see Console for details")
        else:
            self.caption.setText(
                f"{chunk.name}: {chunk.photo_count} photos imported — run Workflow > Align Photos"
            )

    def _show_point_cloud(self, point_cloud: SparsePointCloud) -> None:
        xyz = np.asarray(point_cloud.xyz, dtype=np.float32)
        xyz = xyz @ rotation_for_up_axis(self._up_axis).T
        center = xyz.mean(axis=0)
        xyz = xyz - center

        rgb = np.asarray(point_cloud.rgb, dtype=np.float32) / 255.0
        rgba = np.concatenate([rgb, np.ones((rgb.shape[0], 1), dtype=np.float32)], axis=1)

        original_indices = np.arange(xyz.shape[0])
        mask = self._roi_mask(xyz)
        if mask is not None:
            xyz, rgba, original_indices = xyz[mask], rgba[mask], original_indices[mask]

        self._displayed_world_xyz = xyz
        self._displayed_base_rgba = rgba
        self._displayed_original_indices = original_indices
        self._selected_mask = np.zeros(xyz.shape[0], dtype=bool)

        if self._scatter is None:
            self._scatter = gl.GLScatterPlotItem(pos=xyz, color=rgba, size=4.0, pxMode=True)
            self.gl_view.addItem(self._scatter)
        else:
            self._scatter.setData(pos=xyz, color=rgba, size=4.0)
        self._scatter.show()
        if self._mesh_item is not None:
            self._mesh_item.hide()

        self._update_roi_box()

        if not self._grid_added:
            grid = gl.GLGridItem()
            spread = float(np.abs(xyz).max()) if xyz.size else 1.0
            grid.setSize(spread * 2, spread * 2)
            grid.setSpacing(max(spread / 10, 0.01), max(spread / 10, 0.01))
            self.gl_view.addItem(grid)
            self._grid_added = True

        spread = float(np.abs(xyz).max()) if xyz.size else 5.0
        self.gl_view.setCameraPosition(distance=max(spread * 2.5, 1.0))
        self._stack.setCurrentWidget(self.gl_view)

    def _show_mesh(self, mesh_path: str) -> bool:
        try:
            import open3d as o3d
        except ImportError:
            return False

        mesh = o3d.io.read_triangle_mesh(mesh_path)
        if not mesh.has_vertices():
            return False

        # Box-select/delete only targets point clouds for now — mesh vertex
        # editing is a separate, harder tool (re-triangulation on removal).
        self._displayed_world_xyz = None
        self._selected_mask = None

        vertices = np.asarray(mesh.vertices, dtype=np.float32)
        vertices = vertices @ rotation_for_up_axis(self._up_axis).T
        vertices = vertices - vertices.mean(axis=0)
        faces = np.asarray(mesh.triangles, dtype=np.int32)
        if not mesh.has_vertex_colors():
            mesh.paint_uniform_color([0.62, 0.58, 0.52])
        colors = np.asarray(mesh.vertex_colors, dtype=np.float32)
        face_colors = colors[faces].mean(axis=1)
        face_colors = np.concatenate(
            [face_colors, np.ones((face_colors.shape[0], 1), dtype=np.float32)], axis=1
        )

        vertex_mask = self._roi_mask(vertices)
        if vertex_mask is not None:
            face_mask = vertex_mask[faces].all(axis=1)
            faces, face_colors = faces[face_mask], face_colors[face_mask]

        mesh_data = gl.MeshData(vertexes=vertices, faces=faces, faceColors=face_colors)
        if self._mesh_item is None:
            self._mesh_item = gl.GLMeshItem(
                meshdata=mesh_data, smooth=False, shader="shaded", drawEdges=False
            )
            self.gl_view.addItem(self._mesh_item)
        else:
            self._mesh_item.setMeshData(meshdata=mesh_data)
        if self._scatter is not None:
            self._scatter.hide()

        self._update_roi_box()

        spread = float(np.abs(vertices).max()) if vertices.size else 5.0
        self.gl_view.setCameraPosition(distance=max(spread * 2.5, 1.0))
        self._stack.setCurrentWidget(self.gl_view)
        return True

    def _roi_mask(self, points: np.ndarray) -> np.ndarray | None:
        if self._roi is None or points.size == 0:
            return None
        center, size = self._roi
        half = size / 2.0
        return np.all(np.abs(points - center) <= half, axis=1)

    def _update_roi_box(self) -> None:
        if self._roi is None:
            if self._roi_box is not None:
                self._roi_box.hide()
            return
        center, size = self._roi
        half = size / 2.0
        corners = np.array(
            [[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)], dtype=np.float32
        ) * half + center
        # 12 edges of the box, as a single connected line strip with jumps
        # (pyqtgraph draws consecutive-only lines, so repeat shared corners).
        idx = [0, 1, 3, 2, 0, 4, 5, 7, 6, 4, 5, 1, 3, 7, 6, 2]
        path = corners[idx]
        if self._roi_box is None:
            self._roi_box = gl.GLLinePlotItem(pos=path, color=(0.3, 0.75, 0.68, 1.0), width=2, mode="line_strip")
            self.gl_view.addItem(self._roi_box)
        else:
            self._roi_box.setData(pos=path)
        self._roi_box.show()

    def eventFilter(self, watched, event) -> bool:
        if watched is self.gl_view:
            if event.type() == event.Type.DragEnter:
                self.dragEnterEvent(event)
                return event.isAccepted()
            if event.type() == event.Type.Drop:
                self.dropEvent(event)
                return event.isAccepted()
            if event.type() == event.Type.KeyPress:
                if self._handle_numpad_view(event):
                    return True
                if event.key() == Qt.Key.Key_Delete:
                    self._delete_selected_points()
                    return True
            if event.type() == event.Type.MouseButtonPress and self._box_select_press(event):
                return True
            if event.type() == event.Type.MouseMove and self._box_select_move(event):
                return True
            if event.type() == event.Type.MouseButtonRelease and self._box_select_release(event):
                return True
        return super().eventFilter(watched, event)

    def _box_select_press(self, event) -> bool:
        if not (
            event.button() == Qt.MouseButton.LeftButton
            and event.modifiers() & Qt.KeyboardModifier.ControlModifier
            and self._displayed_world_xyz is not None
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
        rect = QRect(self._rubber_band_origin, event.position().toPoint()).normalized()
        self._rubber_band.setGeometry(rect)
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
        if self._displayed_world_xyz is None or self._displayed_world_xyz.shape[0] == 0:
            return
        screen = self._project_to_screen(self._displayed_world_xyz)
        if screen is None:
            return
        sx, sy, visible = screen
        inside = visible & (sx >= rect.left()) & (sx <= rect.right())
        inside &= (sy >= rect.top()) & (sy <= rect.bottom())
        self._selected_mask = inside
        self._refresh_selection_colors()

    def _project_to_screen(self, xyz: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
        """World -> widget-pixel coordinates, for hit-testing the rubber
        band rectangle against the points actually drawn (after ground-plane
        rotation and ROI clipping, matching what the user sees)."""
        w, h = self.gl_view.width(), self.gl_view.height()
        if w <= 0 or h <= 0:
            return None
        viewport = (0, 0, w, h)
        proj = self.gl_view.projectionMatrix(viewport, viewport)
        view = self.gl_view.viewMatrix()
        mvp = proj * view
        m = np.array([[mvp[i, j] for j in range(4)] for i in range(4)], dtype=np.float64)

        homogeneous = np.concatenate([xyz, np.ones((xyz.shape[0], 1), dtype=np.float32)], axis=1)
        clip = homogeneous @ m.T
        visible = clip[:, 3] > 1e-6
        safe_w = np.where(visible, clip[:, 3], 1.0)
        ndc_x, ndc_y = clip[:, 0] / safe_w, clip[:, 1] / safe_w
        screen_x = (ndc_x * 0.5 + 0.5) * w
        screen_y = (1.0 - (ndc_y * 0.5 + 0.5)) * h
        return screen_x, screen_y, visible

    def _refresh_selection_colors(self) -> None:
        if self._scatter is None or self._displayed_base_rgba is None or self._selected_mask is None:
            return
        rgba = self._displayed_base_rgba.copy()
        rgba[self._selected_mask] = np.array([1.0, 0.15, 0.15, 1.0], dtype=np.float32)
        self._scatter.setData(color=rgba)

    def _delete_selected_points(self) -> None:
        if self._selected_mask is None or self._displayed_original_indices is None:
            return
        if not self._selected_mask.any():
            return
        indices = self._displayed_original_indices[self._selected_mask].tolist()
        self.points_delete_requested.emit(indices)

    def _handle_numpad_view(self, event) -> bool:
        key = event.key()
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
            if url.isLocalFile() and Path(url.toLocalFile()).suffix.lower() in IMAGE_SUFFIXES
        ]
        if not paths:
            return
        event.acceptProposedAction()
        self.files_dropped.emit(paths)
