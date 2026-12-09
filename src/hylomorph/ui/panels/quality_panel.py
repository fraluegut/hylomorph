"""Bottom dock: reconstruction quality — per-photo point counts and
chunk-level accuracy metrics, so the user sees something concrete once
alignment finishes instead of a quiet success message."""

from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtGui import QColor
from PySide6.QtWidgets import (
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from hylomorph.core.chunk import Chunk, ReconstructionStatus
from hylomorph.core.image import AlignmentStatus
from hylomorph.ui.theme import COLORS

STATUS_TEXT_COLOR = {
    AlignmentStatus.ALIGNED: COLORS["ok"],
    AlignmentStatus.PENDING: COLORS["text_secondary"],
    AlignmentStatus.FAILED: COLORS["error"],
}


class QualityPanel(QWidget):
    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)

        self.summary_label = QLabel("No reconstruction yet")
        self.summary_label.setStyleSheet(f"color: {COLORS['text_secondary']}; padding: 6px 2px;")

        self.table = QTableWidget(0, 3)
        self.table.setHorizontalHeaderLabels(["Photo", "Points", "Alignment"])
        self.table.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        self.table.verticalHeader().setVisible(False)
        self.table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)

        header_row = QHBoxLayout()
        header_row.addWidget(self.summary_label)
        header_row.addStretch(1)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(8, 4, 8, 4)
        layout.addLayout(header_row)
        layout.addWidget(self.table)

    def refresh(self, chunk: Chunk | None) -> None:
        self.table.setRowCount(0)
        if chunk is None or chunk.photo_count == 0:
            self.summary_label.setText("No photos imported yet")
            return

        if chunk.sparse_cloud_status != ReconstructionStatus.BUILT:
            state = {
                ReconstructionStatus.NOT_BUILT: "not aligned yet — run Workflow > Align Photos",
                ReconstructionStatus.BUILDING: "aligning…",
                ReconstructionStatus.FAILED: "alignment failed",
            }.get(chunk.sparse_cloud_status, "")
            self.summary_label.setText(f"{chunk.photo_count} photos, {state}")
        else:
            lines = [
                (
                    f"{chunk.camera_count_aligned}/{chunk.photo_count} cameras aligned · "
                    f"{chunk.sparse_point_count:,} sparse points · "
                    f"mean reprojection error {chunk.mean_reprojection_error:.2f}px · "
                    f"mean track length {chunk.mean_track_length:.1f} photos/point"
                ),
            ]
            if chunk.metres_per_unit:
                lines.append(
                    f"Scale: 1 unit = {chunk.metres_per_unit:.4g} m — from {chunk.scale_source}"
                )
            else:
                lines.append(
                    "Scale: unknown — Tools > Scale & Orient from GPS, or measure a known distance"
                )
            if chunk.dense_cloud_status == ReconstructionStatus.BUILT:
                lines.append(f"Dense cloud: {chunk.dense_point_count:,} points")
            elif chunk.dense_cloud_status == ReconstructionStatus.BUILDING:
                lines.append("Dense cloud: building…")
            elif chunk.dense_cloud_status == ReconstructionStatus.FAILED:
                lines.append("Dense cloud: failed")
            if chunk.mesh_status == ReconstructionStatus.BUILT:
                lines.append(
                    f"Mesh: {chunk.mesh_vertex_count:,} vertices, {chunk.mesh_face_count:,} faces"
                )
            elif chunk.mesh_status == ReconstructionStatus.BUILDING:
                lines.append("Mesh: building…")
            elif chunk.mesh_status == ReconstructionStatus.FAILED:
                lines.append("Mesh: failed")
            if chunk.texture_status == ReconstructionStatus.BUILT:
                lines.append(
                    f"Texture: {chunk.texture_size}x{chunk.texture_size} — {chunk.texture_dir}/model.obj"
                )
            elif chunk.texture_status == ReconstructionStatus.BUILDING:
                lines.append("Texture: building…")
            elif chunk.texture_status == ReconstructionStatus.FAILED:
                lines.append("Texture: failed")
            self.summary_label.setText("\n".join(lines))

        images = sorted(chunk.images.values(), key=lambda img: img.name)
        self.table.setRowCount(len(images))
        for row, image in enumerate(images):
            self.table.setItem(row, 0, QTableWidgetItem(image.name))

            points_item = QTableWidgetItem(str(image.feature_count) if image.feature_count else "—")
            points_item.setTextAlignment(
                Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter
            )
            self.table.setItem(row, 1, points_item)

            status_item = QTableWidgetItem(image.alignment_status.value.capitalize())
            status_item.setForeground(QColor(STATUS_TEXT_COLOR[image.alignment_status]))
            self.table.setItem(row, 2, status_item)
