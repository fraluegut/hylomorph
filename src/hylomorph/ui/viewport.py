"""Central 3D viewport.

MVP placeholder: no reconstruction engine is wired in yet, so this widget
honestly reports an empty scene instead of drawing a fabricated model.
Replace with a PyVista/VTK (or alternative) render surface once dense
reconstruction and meshing land.
"""

from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QLabel, QVBoxLayout, QWidget

from hylomorph.core.chunk import Chunk, SparseCloudStatus


class Viewport(QWidget):
    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setStyleSheet("background-color: #14171B;")

        self.caption = QLabel("No chunk loaded")
        self.caption.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.caption.setStyleSheet("color: #9CA3AF; font-size: 13px;")

        layout = QVBoxLayout(self)
        layout.addWidget(self.caption)

    def refresh(self, chunk: Chunk | None) -> None:
        if chunk is None:
            self.caption.setText("No chunk loaded")
            return
        if chunk.photo_count == 0:
            self.caption.setText(f"{chunk.name}: no photos imported yet")
        elif chunk.sparse_cloud_status == SparseCloudStatus.BUILT:
            self.caption.setText(
                f"{chunk.name}: sparse cloud · {chunk.sparse_point_count:,} points · "
                f"{chunk.camera_count_aligned}/{chunk.photo_count} cameras aligned"
            )
        else:
            self.caption.setText(
                f"{chunk.name}: {chunk.photo_count} photos imported — run Workflow > Align Photos"
            )
