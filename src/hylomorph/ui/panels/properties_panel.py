"""Right dock: contextual properties of the current selection."""

from __future__ import annotations

from PySide6.QtWidgets import QFormLayout, QLabel, QVBoxLayout, QWidget

from hylomorph.core.image import Image


class PropertiesPanel(QWidget):
    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.title_label = QLabel("No selection")
        self.title_label.setStyleSheet("font-weight: 600; font-size: 13px;")
        self.form = QFormLayout()

        layout = QVBoxLayout(self)
        layout.addWidget(self.title_label)
        layout.addLayout(self.form)
        layout.addStretch(1)

    def clear(self) -> None:
        self.title_label.setText("No selection")
        self._clear_form()

    def show_image(self, image: Image) -> None:
        self.title_label.setText(image.name)
        self._clear_form()
        rows: list[tuple[str, str]] = [
            ("Resolution", f"{image.width} × {image.height}" if image.width else "Unknown"),
            ("Alignment", image.alignment_status.value.capitalize()),
            ("Feature points", str(image.feature_count) or "—"),
            ("Camera", image.exif.camera_model or "Unknown"),
            (
                "Focal length",
                f"{image.exif.focal_length_mm:.1f} mm" if image.exif.focal_length_mm else "—",
            ),
            ("ISO", str(image.exif.iso) if image.exif.iso else "—"),
            ("Captured", image.exif.datetime_original or "—"),
        ]
        for label, value in rows:
            self.form.addRow(label, QLabel(value))

    def _clear_form(self) -> None:
        while self.form.rowCount():
            self.form.removeRow(0)
