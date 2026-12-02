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
from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QDragEnterEvent, QDropEvent
from PySide6.QtWidgets import QLabel, QStackedLayout, QWidget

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

        mask = self._roi_mask(xyz)
        if mask is not None:
            xyz, rgba = xyz[mask], rgba[mask]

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
            if event.type() == event.Type.KeyPress and self._handle_numpad_view(event):
                return True
        return super().eventFilter(watched, event)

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
