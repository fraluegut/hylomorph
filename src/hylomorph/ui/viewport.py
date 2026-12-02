"""Central 3D viewport.

Renders the real sparse point cloud once a chunk has been aligned (orbit /
zoom via pyqtgraph's OpenGL view); before that it honestly reports an empty
scene instead of drawing a fabricated model. Dense cloud, mesh and texture
display will replace/extend this once those stages exist.
"""

from __future__ import annotations

import numpy as np
import pyqtgraph.opengl as gl
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QLabel, QStackedLayout, QWidget

from hylomorph.core.chunk import Chunk, SparseCloudStatus
from hylomorph.engines.colmap.sfm import SparsePointCloud


class Viewport(QWidget):
    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setStyleSheet("background-color: #14171B;")

        self.caption = QLabel("No chunk loaded")
        self.caption.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.caption.setStyleSheet("color: #9CA3AF; font-size: 13px; background: #14171B;")

        self.gl_view = gl.GLViewWidget()
        self.gl_view.setBackgroundColor("#14171B")
        self.gl_view.setCameraPosition(distance=10)
        self._scatter: gl.GLScatterPlotItem | None = None
        self._grid_added = False

        self._stack = QStackedLayout(self)
        self._stack.addWidget(self.caption)
        self._stack.addWidget(self.gl_view)
        self._stack.setCurrentWidget(self.caption)

    def refresh(self, chunk: Chunk | None, point_cloud: SparsePointCloud | None = None) -> None:
        if chunk is None:
            self._stack.setCurrentWidget(self.caption)
            self.caption.setText("No chunk loaded")
            return

        if chunk.photo_count == 0:
            self._stack.setCurrentWidget(self.caption)
            self.caption.setText(f"{chunk.name}: no photos imported yet")
            return

        if chunk.sparse_cloud_status == SparseCloudStatus.BUILT and point_cloud and point_cloud.xyz:
            self._show_point_cloud(point_cloud)
            return

        self._stack.setCurrentWidget(self.caption)
        if chunk.sparse_cloud_status == SparseCloudStatus.FAILED:
            self.caption.setText(f"{chunk.name}: alignment failed — see Console for details")
        else:
            self.caption.setText(
                f"{chunk.name}: {chunk.photo_count} photos imported — run Workflow > Align Photos"
            )

    def _show_point_cloud(self, point_cloud: SparsePointCloud) -> None:
        xyz = np.asarray(point_cloud.xyz, dtype=np.float32)
        center = xyz.mean(axis=0)
        xyz = xyz - center

        rgb = np.asarray(point_cloud.rgb, dtype=np.float32) / 255.0
        rgba = np.concatenate([rgb, np.ones((rgb.shape[0], 1), dtype=np.float32)], axis=1)

        if self._scatter is None:
            self._scatter = gl.GLScatterPlotItem(pos=xyz, color=rgba, size=4.0, pxMode=True)
            self.gl_view.addItem(self._scatter)
        else:
            self._scatter.setData(pos=xyz, color=rgba, size=4.0)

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
