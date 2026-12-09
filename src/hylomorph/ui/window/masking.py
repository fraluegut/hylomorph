"""Masks: importing, showing, enabling and clearing them."""

from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import Qt
from PySide6.QtGui import QImage, QPixmap
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QFormLayout,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from hylomorph.core.chunk import ReconstructionStatus
from hylomorph.engines import estimates
from hylomorph.reconstruction import masks
from hylomorph.ui.estimate_ui import LiveEstimate
from hylomorph.ui.file_dialogs import pick_folder
from hylomorph.ui.window.base import WindowPart


class MaskingMixin(WindowPart):
    """Part of MainWindow. Masks: importing, showing, enabling and clearing them."""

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

        has_alignment = (
            bool(chunk.sparse_model_dir) and chunk.sparse_cloud_status == ReconstructionStatus.BUILT
        )
        has_mesh = (
            has_alignment
            and chunk.mesh_status == ReconstructionStatus.BUILT
            and bool(chunk.mesh_path)
        )
        has_region = has_alignment and self.viewport.region_corners_in_cloud() is not None
        method_box = QComboBox(dialog)
        notes = {
            "From Model": "Keep what the current model covers in each photo"
            + ("" if has_mesh else " (needs Align Photos and Build Model)"),
            "From Region": "Keep what lies inside the region box"
            + ("" if has_region else " (needs the region and an alignment)"),
            "From File": "Mask images made elsewhere, named after the photos",
            "From Alpha": "The photos' own transparency (PNG/TIFF with alpha)",
        }
        available = {
            "From Model": has_mesh,
            "From Region": has_region,
            "From File": True,
            "From Alpha": True,
        }
        for method in masks.METHODS:
            method_box.addItem(method, method)
            index = method_box.count() - 1
            method_box.setItemData(index, notes[method], Qt.ItemDataRole.ToolTipRole)
            if not available[method]:
                method_box.model().item(index).setEnabled(False)  # type: ignore[attr-defined]
        method_box.setCurrentIndex(next(i for i, m in enumerate(masks.METHODS) if available[m]))
        form.addRow("Method:", method_box)
        note = QLabel(dialog)
        note.setWordWrap(True)
        note.setStyleSheet("color: gray;")
        form.addRow(note)

        operation_box = QComboBox(dialog)
        operation_box.addItems(list(masks.OPERATIONS))
        operation_box.setToolTip(
            "Replacement: new masks only. Union: mask both. Intersection: mask only where "
            "both mask. Difference: unmask what the new ones mask."
        )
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
        template_edit.setToolTip(
            "{filename} = photo name without extension, {name} = with it. "
            "E.g. {filename}_mask.png or {name}.png"
        )
        form.addRow("File name:", template_edit)
        invert_box = QCheckBox("Invert (white = masked)", dialog)
        form.addRow(invert_box)
        dilate_spin = QSpinBox(dialog)
        dilate_spin.setRange(0, 50)
        dilate_spin.setValue(6)
        dilate_spin.setSuffix(" px")
        dilate_spin.setToolTip(
            "Grow the kept area a little, so the subject's edges are not cut off"
        )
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

        LiveEstimate(
            "masks",
            lambda: estimates.mask_seconds(method_box.currentData(), mask_photos()),
            form,
            note=lambda: f"for {mask_photos()} photos",
        ).per_item(method_box, scope_box).update()

        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel, dialog
        )
        buttons.accepted.connect(dialog.accept)
        buttons.rejected.connect(dialog.reject)
        form.addRow(buttons)
        while True:
            if dialog.exec() != QDialog.DialogCode.Accepted:
                return None
            method = method_box.currentData()
            if method == "From File" and not Path(folder_edit.text()).is_dir():
                QMessageBox.information(
                    self, "Import Masks", "Choose the folder with the mask files."
                )
                continue
            break
        model_dir = Path(chunk.sparse_model_dir) if chunk.sparse_model_dir else None
        return {
            "method": method,
            "operation": operation_box.currentText() if chunk.masks_dir else "Replacement",
            "image_ids": selected if scope_box.currentData() == "selected" else None,
            "model_dir": model_dir,
            "mesh_path": Path(chunk.mesh_path) if has_mesh else None,
            "region_corners": self.viewport.region_corners_in_cloud()
            if method == "From Region"
            else None,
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
        missing = (
            f" {result.missing} photo(s) got none (no file / not aligned)."
            if result.missing
            else ""
        )
        self.statusBar().showMessage(
            f"{result.changed} masks made; {result.photos} photos have a mask; on average "
            f"{100 * result.kept_share:.0f}% of each is kept.{missing} They apply to Align Photos, "
            "Build Point Cloud and Build Texture.",
            15000,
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
        ids = sorted(
            masks.masked_ids(chunk.masks_dir) & set(chunk.images),
            key=lambda i: chunk.images[i].name,
        )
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
                label.setPixmap(
                    QPixmap.fromImage(
                        QImage(
                            rgb.data,
                            rgb.shape[1],
                            rgb.shape[0],
                            3 * rgb.shape[1],
                            QImage.Format.Format_RGB888,
                        ).copy()
                    )
                )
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
            f" — mask: {100 * keep.mean():.0f}% kept (shaded = left out)"
            if keep is not None
            else ""
        )
        self.documents.open(
            f"photo:{chunk.id}:{image_id}", ImagePage(rgb, caption), image.name, str(image.path)
        )
