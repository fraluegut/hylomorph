"""Enhance Photos (AI): choose the branch and the steps, preview them on a
crop of one photo, and get EnhanceSettings back."""

from __future__ import annotations

import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtGui import QGuiApplication, QImage, QPixmap
from PySide6.QtWidgets import (
    QButtonGroup,
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QRadioButton,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from hylomorph.reconstruction import enhance

PREVIEW_CROP = 320
PREVIEW_SIDE = 300

BRANCH_TEXT = {
    "geometric": "Geometric: for Align Photos and the dense cloud (safe steps only)",
    "visual": "Visual: for the texture only (anything, super-resolution included)",
}


def _pixmap(image: np.ndarray) -> QPixmap:
    rgb = np.ascontiguousarray((np.clip(image, 0, 1) * 255 + 0.5).astype(np.uint8))
    h, w = rgb.shape[:2]
    qimage = QImage(rgb.data, w, h, 3 * w, QImage.Format.Format_RGB888).copy()
    return QPixmap.fromImage(qimage).scaled(
        PREVIEW_SIDE,
        PREVIEW_SIDE,
        Qt.AspectRatioMode.KeepAspectRatio,
        Qt.TransformationMode.SmoothTransformation,
    )


class EnhanceDialog(QDialog):
    def __init__(self, chunk, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.chunk = chunk
        self.setWindowTitle("Enhance Photos (AI)")
        layout = QVBoxLayout(self)
        intro = QLabel(
            "Makes a new set of the photos (the originals are never changed). A network that invents detail "
            "invents it differently in each photo, so the geometric branch keeps to steps that do not, and "
            "the visual branch is used only for the texture."
        )
        intro.setWordWrap(True)
        layout.addWidget(intro)
        form = QFormLayout()
        layout.addLayout(form)

        self.branch_group = QButtonGroup(self)
        branch_box = QVBoxLayout()
        for k, (branch, text) in enumerate(BRANCH_TEXT.items()):
            radio = QRadioButton(text, self)
            radio.setProperty("branch", branch)
            radio.setChecked(k == 0)
            self.branch_group.addButton(radio)
            branch_box.addWidget(radio)
        form.addRow("Branch:", branch_box)

        self.illumination = QCheckBox("Even out exposure and colour across the photos", self)
        self.illumination.setChecked(True)
        form.addRow("Illumination:", self.illumination)
        self.low_light = QCheckBox("Lift dark photos (local contrast on lightness)", self)
        form.addRow("Low light:", self.low_light)
        self.combos: dict[str, QComboBox] = {}
        for task, label in (
            ("denoise", "Denoise:"),
            ("deblur", "Deblur:"),
            ("super_resolution", "Super-resolution:"),
        ):
            combo = QComboBox(self)
            combo.addItem("None", "")
            for name in enhance.models_for(task):
                model = enhance.MODELS[name]
                combo.addItem(name, name)
                combo.setItemData(
                    combo.count() - 1,
                    f"{model.source} ({model.licence})",
                    Qt.ItemDataRole.ToolTipRole,
                )
            self.combos[task] = combo
            form.addRow(label, combo)
        self.allow_risky = QCheckBox(
            "Allow deblurring / super-resolution in the geometric branch", self
        )
        self.allow_risky.setToolTip("Only to test: they can add false matches and false geometry")
        form.addRow("", self.allow_risky)
        self.work_size = QSpinBox(self)
        self.work_size.setRange(0, 12000)
        self.work_size.setSingleStep(400)
        self.work_size.setValue(3200)
        self.work_size.setSuffix(" px")
        self.work_size.setSpecialValueText("As they are")
        self.work_size.setToolTip(
            "Photos are brought to this longest side before the networks "
            "(super-resolution multiplies it)"
        )
        form.addRow("Work size:", self.work_size)
        self.check = QCheckBox(
            "Check the result against the alignment (SIFT matches vs. the cameras)", self
        )
        aligned = bool(chunk.sparse_model_dir and chunk.alignment_image_dir)
        self.check.setChecked(aligned)
        self.check.setEnabled(aligned)
        form.addRow("Consistency:", self.check)
        from hylomorph.engines.estimates import typical_size
        from hylomorph.ui.estimate_ui import LiveEstimate

        width, height = typical_size(chunk)
        self.live = LiveEstimate(
            "enhance",
            lambda: enhance.estimate_seconds(
                self.settings(), chunk.photo_count, width, height, self.check.isChecked()
            ),
            form,
            note=lambda: f"for {chunk.photo_count} photos",
        )
        self.live.per_item(*self.combos.values()).watch(
            self.illumination, self.low_light, self.work_size, self.check
        )
        self.branch_group.buttonToggled.connect(self.live.update)
        self.live.update()

        preview_row = QHBoxLayout()
        self.photo_box = QComboBox(self)
        for image in list(chunk.images.values())[:500]:
            self.photo_box.addItem(image.path.name, image.id)
        preview_row.addWidget(self.photo_box, 1)
        preview_button = QPushButton("Preview", self)
        preview_button.clicked.connect(self._preview)
        preview_row.addWidget(preview_button)
        form.addRow("Preview:", preview_row)
        images = QHBoxLayout()
        self.before, self.after = QLabel(self), QLabel(self)
        for label in (self.before, self.after):
            label.setFixedSize(PREVIEW_SIDE, PREVIEW_SIDE)
            label.setAlignment(Qt.AlignmentFlag.AlignCenter)
            label.setStyleSheet("background: #222; color: #aaa")
            images.addWidget(label)
        self.before.setText("Before")
        self.after.setText("After")
        layout.addLayout(images)

        self.problems = QLabel(self)
        self.problems.setWordWrap(True)
        self.problems.setStyleSheet("color: #e0a040")
        layout.addWidget(self.problems)
        self.buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel
        )
        self.buttons.accepted.connect(self.accept)
        self.buttons.rejected.connect(self.reject)
        layout.addWidget(self.buttons)

        self.branch_group.buttonToggled.connect(self._update)
        for widget in (self.illumination, self.low_light, self.allow_risky):
            widget.toggled.connect(self._update)
        for combo in self.combos.values():
            combo.currentIndexChanged.connect(self._update)
        self._update()

    @property
    def branch(self) -> str:
        button = self.branch_group.checkedButton()
        return str(button.property("branch")) if button else "geometric"

    def settings(self) -> enhance.EnhanceSettings:
        return enhance.EnhanceSettings(
            branch=self.branch,
            illumination=self.illumination.isChecked(),
            low_light=self.low_light.isChecked(),
            denoise=str(self.combos["denoise"].currentData()),
            deblur=str(self.combos["deblur"].currentData()),
            super_resolution=str(self.combos["super_resolution"].currentData()),
            work_size=self.work_size.value() or -1,
            allow_risky=self.allow_risky.isChecked(),
        )

    def _update(self, *_args) -> None:
        geometric = self.branch == "geometric"
        self.allow_risky.setVisible(geometric)
        problems = self.settings().problems()
        self.problems.setText("\n".join(f"• {p[0].upper()}{p[1:]}." for p in problems))
        self.buttons.button(QDialogButtonBox.StandardButton.Ok).setEnabled(not problems)

    def _preview(self) -> None:
        """The steps on a crop of the chosen photo (illumination against
        this photo alone is a no-op, so only the networks show)."""
        settings = self.settings()
        image = self.chunk.images.get(self.photo_box.currentData())
        if image is None:
            return
        QGuiApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        try:
            pixels, _exif, _icc = enhance._read(image.path, settings.work_size)
            h, w = pixels.shape[:2]
            y, x = max(0, (h - PREVIEW_CROP) // 2), max(0, (w - PREVIEW_CROP) // 2)
            crop = pixels[y : y + PREVIEW_CROP, x : x + PREVIEW_CROP]
            models = {
                task: enhance.load_model(getattr(settings, task))
                for task in ("denoise", "deblur", "super_resolution")
                if getattr(settings, task)
            }
            out = enhance.enhance_image(crop, settings, models)
        except Exception as error:  # noqa: BLE001 — shown: a preview must not close the dialog
            self.after.setText(f"Preview failed:\n{error}")
            return
        finally:
            QGuiApplication.restoreOverrideCursor()
        self.before.setPixmap(_pixmap(crop))
        self.after.setPixmap(_pixmap(out))
        self.after.setToolTip(
            f"{out.shape[1]}×{out.shape[0]} px from {crop.shape[1]}×{crop.shape[0]}"
        )


class BenchmarkDialog(QDialog):
    """Compare Enhancements: which variants, and the fixed settings."""

    def __init__(self, chunk, parent: QWidget | None = None) -> None:
        from hylomorph.engines.colmap import mvs
        from hylomorph.reconstruction import enhance_benchmark as bench

        super().__init__(parent)
        self.setWindowTitle("Compare Enhancements")
        form = QFormLayout(self)
        intro = QLabel(
            f"Reconstructs the {chunk.photo_count} photos once per variant, with the same settings, and measures "
            "each against the control (or an independent reference). Takes one alignment (and dense cloud) "
            "per variant. More points is not more accuracy: only the distances to a reference say that."
        )
        intro.setWordWrap(True)
        form.addRow(intro)
        self.boxes: dict[str, QCheckBox] = {}
        column = QVBoxLayout()
        for key, (label, _settings) in bench.VARIANTS.items():
            box = QCheckBox(f"{key}  {label}", self)
            box.setChecked(key in bench.BenchmarkSettings().variants)
            if key == "A":
                box.setEnabled(False)  # the control always runs
            self.boxes[key] = box
            column.addWidget(box)
        form.addRow("Variants:", column)
        self.work_size = QSpinBox(self)
        self.work_size.setRange(0, 12000)
        self.work_size.setSingleStep(400)
        self.work_size.setValue(2400)
        self.work_size.setSuffix(" px")
        self.work_size.setSpecialValueText("Original size")
        self.work_size.setToolTip(
            "Every variant (the control too) starts from photos of this longest side"
        )
        form.addRow("Work size:", self.work_size)
        self.accuracy = QComboBox(self)
        for name in ("Highest", "High", "Medium", "Low"):
            self.accuracy.addItem(name, name)
        self.accuracy.setCurrentIndex(self.accuracy.findData("High"))
        form.addRow("Alignment accuracy:", self.accuracy)
        self.repeats = QSpinBox(self)
        self.repeats.setRange(1, 10)
        self.repeats.setValue(3)
        self.repeats.setToolTip(
            "COLMAP can align very different numbers of photos from one run to the next on "
            "the same photos: the median run is shown, with the range"
        )
        form.addRow("Alignments per variant:", self.repeats)
        self.dense = QComboBox(self)
        self.dense.addItem("None (tie points only)", "")
        for quality in mvs.QUALITY_PRESETS:
            self.dense.addItem(quality, quality)
        form.addRow("Dense cloud:", self.dense)
        reference_row = QHBoxLayout()
        self.reference = QLabel("The control (A)", self)
        self.reference.setProperty("path", "")
        pick = QPushButton("Choose…", self)
        pick.clicked.connect(self._pick_reference)
        reference_row.addWidget(self.reference, 1)
        reference_row.addWidget(pick)
        form.addRow("Reference:", reference_row)
        from hylomorph.ui.dialogs import seconds_per_unit
        from hylomorph.ui.estimate_ui import LiveEstimate

        per_unit = seconds_per_unit()[0]
        self.live = LiveEstimate(
            "benchmark",
            lambda: bench.estimate_parts(chunk, self.settings(), per_unit),
            form,
            note=lambda: f"for {len(self.settings().variants)} variants",
        )
        self.live.per_item(self.accuracy, self.dense).watch(
            self.work_size, self.repeats, *self.boxes.values()
        )
        self.live.update()
        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel
        )
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        form.addRow(buttons)

    def _pick_reference(self) -> None:
        from hylomorph.ui.file_dialogs import pick_file

        path = pick_file(
            self,
            "Independent reference (same coordinates as the control)",
            "Point cloud",
            ("*.ply",),
        )
        if path:
            self.reference.setText(str(path))
            self.reference.setProperty("path", str(path))

    def settings(self):
        from hylomorph.reconstruction import enhance_benchmark as bench

        return bench.BenchmarkSettings(
            variants=tuple(k for k, box in self.boxes.items() if box.isChecked()),
            work_size=self.work_size.value(),
            accuracy=self.accuracy.currentData(),
            dense_quality=str(self.dense.currentData()),
            reference=str(self.reference.property("path") or ""),
            repeats=self.repeats.value(),
        )


BENCHMARK_COLUMNS = (
    ("key", "", "{}"),
    ("label", "Variant", "{}"),
    ("aligned_share", "Aligned", "{:.0%}"),
    ("aligned_runs", "Cameras per run", "{}"),
    ("reprojection_error", "Reproj. px", "{:.3f}"),
    ("features", "Features", "{:,}"),
    ("verified_matches", "Matches", "{:,}"),
    ("tie_points", "Tie points", "{:,}"),
    ("track_length", "Track", "{:.2f}"),
    ("dense_points", "Dense pts", "{:,}"),
    ("chamfer", "Chamfer", "{:.4g}"),
    ("rmse", "RMSE", "{:.4g}"),
    ("completeness", "Complete", "{:.0%}"),
    ("accuracy", "Accurate", "{:.0%}"),
    ("camera_fit", "Cam. fit", "{:.2%}"),
    ("enhance_seconds", "Enhance s", "{:.0f}"),
    ("enhance_vram_mb", "VRAM MB", "{:,.0f}"),
    ("align_seconds", "Align s", "{:.0f}"),
    ("dense_seconds", "Dense s", "{:.0f}"),
    ("error", "Error", "{}"),
)


class BenchmarkResultDialog(QDialog):
    def __init__(self, result, parent: QWidget | None = None) -> None:
        import math

        from PySide6.QtWidgets import QTableWidget, QTableWidgetItem

        super().__init__(parent)
        self.setWindowTitle("Compare Enhancements: results")
        self.resize(1200, 360)
        layout = QVBoxLayout(self)
        table = QTableWidget(len(result.variants), len(BENCHMARK_COLUMNS), self)
        table.setHorizontalHeaderLabels([title for _k, title, _f in BENCHMARK_COLUMNS])
        table.verticalHeader().setVisible(False)
        for row, variant in enumerate(result.variants):
            for col, (key, _title, fmt) in enumerate(BENCHMARK_COLUMNS):
                value = getattr(variant, key)
                text = "—" if isinstance(value, float) and math.isnan(value) else fmt.format(value)
                item = QTableWidgetItem(text)
                if col > 1 and key != "error":
                    item.setTextAlignment(
                        Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter
                    )
                table.setItem(row, col, item)
        table.resizeColumnsToContents()
        layout.addWidget(table)
        note = QLabel(
            f"Distances against {result.reference}, in its units; Complete / Accurate within 0.5% of its "
            f"size. Cam. fit: camera centres vs. the control after a similarity.\n{result.csv_path}"
        )
        note.setWordWrap(True)
        note.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        layout.addWidget(note)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Close)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)
