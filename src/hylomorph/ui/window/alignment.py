"""Align Photos, Build Dense Cloud, photo copies and enhancement, the ground plane and the region."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

from PySide6.QtCore import QSettings
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QDoubleSpinBox,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QPushButton,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from hylomorph.core import georef, photo_sets
from hylomorph.core.chunk import ORIGINAL_PHOTO_SET, ReconstructionStatus, staged_names
from hylomorph.core.image import AlignmentStatus
from hylomorph.engines import advisor, estimates
from hylomorph.engines.colmap import mvs, sfm
from hylomorph.engines.colmap.mvs import DenseResult
from hylomorph.engines.colmap.sfm import AlignmentResult
from hylomorph.reconstruction import enhance
from hylomorph.ui.dialogs import (
    DenseCloudDialog,
    PhotoCopiesDialog,
    calibrated_seconds,
    format_bytes,
    format_duration,
    record_patch_match_timing,
    seconds_per_unit,
)
from hylomorph.ui.estimate_ui import LiveEstimate
from hylomorph.ui.viewport import UP_AXIS_OPTIONS
from hylomorph.ui.window.base import WindowPart
from hylomorph.ui.window.shared import logger


class AlignmentMixin(WindowPart):
    """Part of MainWindow. Align Photos, Build Dense Cloud, photo copies and enhancement, the ground plane and the region."""

    QUICK_LOOK_KEY = "workflow/quick_look_after_import"

    @classmethod
    def _quick_look_enabled(cls) -> bool:
        return bool(
            QSettings("Hylomorph", "Hylomorph Studio").value(cls.QUICK_LOOK_KEY, True, type=bool)
        )

    def _set_quick_look(self, on: bool) -> None:
        QSettings("Hylomorph", "Hylomorph Studio").setValue(self.QUICK_LOOK_KEY, bool(on))

    def _quick_look(self) -> None:
        """Layer 0: photos just imported into a chunk not aligned yet are
        aligned the recommended way in the background, the window free,
        so there are cameras and points to look at while deciding the
        rest. Not during a batch, another stage or without the engine."""
        if self.project is None or self.project.active_chunk is None:
            return
        chunk = self.project.active_chunk
        if (
            self.headless
            or self._batch is not None
            or self._stage_thread is not None
            or not self._quick_look_enabled()
            or chunk.sparse_cloud_status == ReconstructionStatus.BUILT
            or chunk.photo_count < 3
            or not sfm.is_available()
        ):
            return
        recommended, choices = advisor.alignment_choices(chunk)
        choice = next(c for c in choices if c.key == recommended)
        settings = replace(sfm.AlignmentSettings(), **choice.settings)  # type: ignore[arg-type]
        self.console_panel.append_stage(
            f"Quick look: aligning the photos the {choice.title.lower()} way in the background "
            "(Workflow > Quick Look After Import turns this off)."
        )
        self._align_photos(settings, background=True)

    def _align_photos(
        self, settings: sfm.AlignmentSettings | None = None, background: bool = False
    ) -> None:
        """Align the chunk's photos: with these settings, or those of a
        preset or the dialog. `background`: no progress window at first,
        only the status-bar button."""
        if self.project is None or self.project.active_chunk is None:
            return
        chunk = self.project.active_chunk
        if chunk.photo_count == 0:
            self._notice("Align Photos", "Import photos before aligning.")
            return
        settings = settings or self._preset("Align Photos") or self._ask_alignment_settings(chunk)
        if settings is None:
            return
        root = self.project.processing_dir
        workspace = root / "sparse" / chunk.id / self._version_name("align")
        staging = root / "images" / chunk.id / "original"
        photo_set = chunk.photo_sets.get(chunk.active_photo_set)
        self._run_stage(
            f"Aligning {chunk.photo_count} photo(s) in {chunk.name}",
            sfm.align_photos,
            (chunk, workspace, staging),
            self._on_align_succeeded,
            step=(
                "Align Photos",
                settings,
                {"photos": photo_set.label if photo_set is not None else "originals"},
            ),
            kwargs={"settings": settings, "photo_set": photo_set},
            estimate=(
                "align",
                self._align_estimate_parts(chunk, settings, chunk.active_photo_set),
            ),
            live=self.viewport.show_live_alignment if self._show_while_building() else None,
            background=background,
        )

    def _extend_alignment(self) -> None:
        """Add the photos imported since the last alignment to it."""
        if self.project is None or self.project.active_chunk is None:
            return
        chunk = self.project.active_chunk
        new = [
            img for img in chunk.images.values() if img.alignment_status == AlignmentStatus.PENDING
        ]
        if not chunk.alignment_dir or not new:
            self._notice(
                "Add Photos to Alignment", "Align photos first, then add photos to the chunk."
            )
            return
        if chunk.active_photo_set != chunk.alignment_photo_set:
            chunk.active_photo_set = chunk.alignment_photo_set or ORIGINAL_PHOTO_SET
        settings = self._preset("Align Photos") or self._ask_alignment_settings(chunk)
        if settings is None:
            return
        root = self.project.processing_dir
        workspace = root / "sparse" / chunk.id / self._version_name("align_add")
        staging = root / "images" / chunk.id / "original"
        photo_set = chunk.photo_sets.get(chunk.active_photo_set)
        self._run_stage(
            f"Adding {len(new)} photo(s) to the alignment of {chunk.name}",
            sfm.align_photos,
            (chunk, workspace, staging),
            lambda result: self._on_align_succeeded(result, extended=True),
            step=("Add Photos to Alignment", settings, {"photos": len(new)}),
            kwargs={
                "settings": settings,
                "photo_set": photo_set,
                "extend": Path(chunk.alignment_dir),
            },
            live=self.viewport.show_live_alignment if self._show_while_building() else None,
        )

    def _align_estimate_parts(
        self, chunk, settings: sfm.AlignmentSettings, photo_set_id: str
    ) -> dict[str, float]:
        photo_set = chunk.photo_sets.get(photo_set_id)
        staging = self.project.processing_dir / "images" / chunk.id / "original"
        names = staged_names(chunk)
        copy_needed = photo_set is None and not all(
            (staging / names[i]).exists() for i in chunk.images
        )
        return estimates.align_parts(
            chunk,
            sfm.ACCURACY_PRESETS.get(settings.accuracy, -1),
            settings.max_num_features,
            settings.pair_preselection,
            settings.mapper,
            photo_max_size=photo_set.max_size if photo_set else -1,
            copy_needed=copy_needed,
        )

    def _alignment_guide(
        self, chunk, parent, accuracy_box, features_box, mapper_box, parts_of, current_settings
    ) -> QWidget:
        """The guided row: a button per recommended way to align (the
        recommended one first and applied), its time, and why."""

        recommended, choices = advisor.alignment_choices(chunk)
        box = QWidget(parent)
        layout = QVBoxLayout(box)
        layout.setContentsMargins(0, 0, 0, 0)
        row = QHBoxLayout()
        why = QLabel(box)
        why.setWordWrap(True)
        why.setMinimumWidth(420)
        buttons: dict[str, QPushButton] = {}

        def apply(choice: advisor.Choice) -> None:
            values = choice.settings
            accuracy_box.setCurrentIndex(max(accuracy_box.findData(values["accuracy"]), 0))
            features_box.setValue(int(values["max_num_features"]))  # type: ignore[call-overload]
            mapper_box.setCurrentIndex(max(mapper_box.findData(values["mapper"]), 0))
            for key, button in buttons.items():
                button.setChecked(key == choice.key)
            why.setText(f"<small>{choice.why}</small>")

        for choice in choices:
            settings = replace(current_settings(), **choice.settings)
            seconds = calibrated_seconds("align", parts_of(settings))
            title = choice.title + (" (recommended)" if choice.key == recommended else "")
            button = QPushButton(f"{title} · ~{format_duration(seconds)}", box)
            button.setCheckable(True)
            button.clicked.connect(lambda _c=False, c=choice: apply(c))
            buttons[choice.key] = button
            row.addWidget(button)
        row.addStretch(1)
        layout.addLayout(row)
        layout.addWidget(why)
        apply(next(c for c in choices if c.key == recommended))
        return box

    def _ask_alignment_settings(self, chunk) -> sfm.AlignmentSettings | None:
        """Metashape-style accuracy / key-point-limit prompt before aligning.

        COLMAP's defaults (max_num_features=8192, full resolution) still miss
        most points on a sparse, low-overlap or low-texture photo set, and
        there was previously no way to raise the per-photo feature budget
        without editing code.
        """
        dialog = QDialog(self)
        dialog.setWindowTitle("Align Photos")
        form = QFormLayout(dialog)

        accuracy_box = QComboBox(dialog)
        for name in sfm.ACCURACY_PRESETS:
            accuracy_box.addItem(name, name)
        accuracy_box.setCurrentIndex(accuracy_box.findData("High"))
        accuracy_box.setToolTip(
            "Higher accuracy keeps more image resolution before feature "
            "extraction — slower, but finds more tie points."
        )
        form.addRow("Accuracy:", accuracy_box)

        features_box = QSpinBox(dialog)
        features_box.setRange(1024, 65536)
        features_box.setSingleStep(1024)
        features_box.setValue(8192)
        features_box.setToolTip("Maximum key points extracted per photo (COLMAP default: 8192).")
        form.addRow("Key point limit:", features_box)

        pairing_box = QComboBox(dialog)
        for name in sfm.PAIR_PRESELECTION:
            pairing_box.addItem(name, name)
        pairing_box.setToolTip(
            "Which photo pairs are matched. Auto: GPS neighbours when the photos have GPS "
            f"(drones), every pair up to {sfm.AUTO_EXHAUSTIVE_LIMIT} photos, otherwise the vocabulary tree "
            "(each photo with those that look most like it, downloaded once). Sequential: neighbours in "
            "file-name order (video, walks). Exhaustive is the most thorough and the slowest."
        )
        form.addRow("Pair preselection:", pairing_box)

        lens_box = QComboBox(dialog)
        lens_box.addItems(list(sfm.CAMERA_MODELS))
        lens_box.setToolTip(
            "Lens model per camera. Auto: fisheye when the 35 mm focal length is under "
            f"{sfm.FISHEYE_35MM:.0f} mm, spherical for 2:1 360° photos, otherwise standard "
            "(pinhole with distortion). Spherical photos align, but dense clouds need standard or fisheye."
        )
        form.addRow("Lens:", lens_box)

        mapper_box = QComboBox(dialog)
        for name in sfm.MAPPERS:
            mapper_box.addItem(name, name)
        mapper_box.setToolTip(
            "Incremental: adds photos one by one; the most robust. "
            "Global (GLOMAP): solves all cameras at once; much faster on big sets."
        )
        form.addRow("Method:", mapper_box)

        photos_box = QComboBox(dialog)
        photos_box.addItem(
            f"Original files ({format_bytes(photo_sets.original_bytes(chunk))})", ORIGINAL_PHOTO_SET
        )
        for photo_set in chunk.photo_sets.values():
            photos_box.addItem(
                f"Copy: {photo_set.label} ({format_bytes(photo_set.total_bytes)})", photo_set.id
            )
        photos_box.setCurrentIndex(max(photos_box.findData(chunk.active_photo_set), 0))
        photos_box.setToolTip(
            "Which files to align: the originals, or a lighter copy made with "
            "Tools > Photo Copies (the originals are never changed)."
        )
        form.addRow("Photos:", photos_box)

        def current_settings() -> sfm.AlignmentSettings:
            return sfm.AlignmentSettings(
                accuracy=accuracy_box.currentData(),
                max_num_features=features_box.value(),
                pair_preselection=pairing_box.currentData(),
                mapper=mapper_box.currentData(),
                camera_model=lens_box.currentText(),
            )

        live = LiveEstimate(
            "align",
            lambda: self._align_estimate_parts(chunk, current_settings(), photos_box.currentData()),
            form,
        )
        live.label.setMinimumWidth(420)
        live.per_item(accuracy_box, pairing_box, mapper_box, photos_box).watch(
            features_box
        ).update()
        form.insertRow(
            0,
            "Guided:",
            self._alignment_guide(
                chunk,
                dialog,
                accuracy_box,
                features_box,
                mapper_box,
                lambda s: self._align_estimate_parts(chunk, s, photos_box.currentData()),
                current_settings,
            ),
        )
        watch = self._show_while_building_box(
            dialog,
            "cameras and points appear in the 3D view as each photo is added (incremental method)",
        )
        mapper_box.currentIndexChanged.connect(
            lambda: watch.setEnabled(mapper_box.currentData() != "Global")
        )
        watch.setEnabled(mapper_box.currentData() != "Global")
        form.addRow("", watch)

        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel, dialog
        )
        buttons.accepted.connect(dialog.accept)
        buttons.rejected.connect(dialog.reject)
        form.addRow(buttons)

        if dialog.exec() != QDialog.DialogCode.Accepted:
            return None
        chunk.active_photo_set = photos_box.currentData()
        return current_settings()

    def _on_align_succeeded(self, result: AlignmentResult, extended: bool = False) -> None:
        if self.project is None or self.project.active_chunk is None:
            return
        chunk = self.project.active_chunk
        chunk.alignment_dir = str(result.sparse_path.parent)
        chunk.sparse_model_dir = str(result.model_dir) if result.model_dir else None
        chunk.alignment_image_dir = str(result.image_dir) if result.image_dir else None
        chunk.alignment_photo_set = chunk.active_photo_set
        if result.model_dir is not None:
            self._result_cache[("sparse", str(result.model_dir))] = (
                result.point_cloud,
                result.camera_poses,
            )
        if extended:
            # Same frame: the region, orientation, scale, markers and what was
            # built from the old cameras all stay valid (rebuild them to use
            # the new photos too).
            logger.info(
                "Alignment extended: %d/%d cameras, %d sparse points",
                result.cameras_aligned,
                result.cameras_total,
                result.sparse_point_count,
            )
            self._commit("Add Photos to Alignment")
            self._refresh_all()
            self._set_display_mode("tie_points")
            return
        # Dense cloud, model and texture were in the old alignment's frame
        # (they stay on disk: undo brings them back).
        chunk.dense_cloud_status = ReconstructionStatus.NOT_BUILT
        chunk.dense_point_count = 0
        chunk.dense_dir = chunk.dense_cloud_path = chunk.dense_quality = None
        chunk.mesh_status = ReconstructionStatus.NOT_BUILT
        chunk.mesh_path = chunk.mesh_detail_path = None
        chunk.texture_dir = None
        # A new alignment has a new arbitrary coordinate frame — the old
        # region and object orientation no longer mean anything in it.
        chunk.region_center = None
        chunk.region_size = None
        chunk.region_removed = False
        chunk.model_rotation = [[1.0, 0, 0], [0, 1.0, 0], [0, 0, 1.0]]
        chunk.model_translation = [0.0, 0.0, 0.0]
        chunk.texture_status = ReconstructionStatus.NOT_BUILT
        chunk.ground_level = 0.0
        logger.info(
            "Aligned %d/%d cameras, %d sparse points",
            result.cameras_aligned,
            result.cameras_total,
            result.sparse_point_count,
        )
        # A new alignment has a new size too: take it from the photos' GPS
        # when they have it (drones), else it is unknown until measured.
        chunk.metres_per_unit = chunk.scale_source = None
        fit = georef.gps_fit_for_chunk(chunk, result.camera_poses) if result.camera_poses else None
        if fit is not None:
            chunk.metres_per_unit = fit.scale
            chunk.scale_source = f"GPS ({fit.used} photos, {fit.rms:.2f} m RMS)"
            logger.info(
                "Scale from the photos' GPS: 1 unit = %.4g m (%d photos, %.2f m RMS, ~%.2f%%). "
                "Tools > Scale & Orient from GPS also levels the model.",
                fit.scale,
                fit.used,
                fit.rms,
                fit.relative_error * 100,
            )
        self._commit("Align Photos")
        self._refresh_all()
        self._set_display_mode("tie_points")
        self.bottom_tabs.setCurrentWidget(self.quality_panel)

    def _build_dense_cloud(self) -> None:
        if self.project is None or self.project.active_chunk is None:
            return
        chunk = self.project.active_chunk
        if chunk.sparse_cloud_status != ReconstructionStatus.BUILT or not chunk.sparse_model_dir:
            self._notice("Build Dense Cloud", "Align photos first.")
            return
        preset = self._preset("Build Dense Cloud")
        if preset is not None:
            quality, estimate = preset.quality, None
            fill_holes = bool(getattr(preset, "fill_holes", False))
            remove_highlights = bool(getattr(preset, "remove_highlights", False))
        else:
            dialog = DenseCloudDialog(chunk, self)
            if dialog.exec() != QDialog.DialogCode.Accepted:
                return
            if dialog.open_photo_copies:
                self._photo_copies()
                return
            quality = dialog.chosen_quality
            fill_holes = dialog.fill_holes
            remove_highlights = dialog.remove_highlights
            estimate = ("dense", dialog.model_seconds.get(quality, 0.0))
        dense_dir = Path(chunk.alignment_dir or self.project.processing_dir) / self._version_name(
            f"dense_{quality.lower()}"
        )
        settings = mvs.DenseSettings(
            quality=quality, fill_holes=fill_holes, remove_highlights=remove_highlights
        )
        self._run_stage(
            f"Building dense cloud ({quality}) for {chunk.name}",
            mvs.dense_reconstruct,
            (chunk, Path(chunk.sparse_model_dir), Path(chunk.alignment_image_dir or ""), dense_dir),
            self._on_dense_succeeded,
            step=("Build Dense Cloud", settings, None),
            kwargs={"settings": settings},
            estimate=estimate,
        )

    def _photo_copies(self) -> None:
        if self.project is None or self.project.active_chunk is None:
            return
        chunk = self.project.active_chunk
        if chunk.photo_count == 0:
            QMessageBox.information(self, "Photo Copies", "Import photos first.")
            return
        dialog = PhotoCopiesDialog(chunk, self)
        if dialog.exec() != QDialog.DialogCode.Accepted or dialog.action is None:
            return
        kind, value = dialog.action
        if kind == "use":
            chunk.active_photo_set = str(value)
            self._commit("Choose photos for alignment")
            self.statusBar().showMessage("The next Align Photos will use these photos.", 8000)
        elif kind == "delete":
            photo_set = chunk.photo_sets.get(str(value))
            if photo_set is None:
                return
            if (
                chunk.alignment_photo_set == photo_set.id
                and chunk.sparse_cloud_status == ReconstructionStatus.BUILT
            ):
                QMessageBox.information(
                    self,
                    "Photo Copies",
                    "The current alignment uses this copy; align with other photos first.",
                )
                return
            del chunk.photo_sets[photo_set.id]
            if chunk.active_photo_set == photo_set.id:
                chunk.active_photo_set = ORIGINAL_PHOTO_SET
            # The files stay until Free Disk Space, so undo can bring the copy back.
            self._commit(f"Remove photo copy ({photo_set.label})")
            self._refresh_all()
        elif kind == "create":
            self._create_photo_copy(int(value))

    def _enhance_photos(self) -> None:
        if self.project is None or self.project.active_chunk is None:
            return
        from hylomorph.ui.enhance_dialog import EnhanceDialog

        chunk = self.project.active_chunk
        if chunk.photo_count == 0:
            self._notice("Enhance Photos", "Import photos first.")
            return
        settings, check = self._preset("Enhance Photos"), True
        if settings is None:
            dialog = EnhanceDialog(chunk, self)
            if dialog.exec() != QDialog.DialogCode.Accepted:
                return
            settings, check = dialog.settings(), dialog.check.isChecked()
        self._run_stage(
            f"Enhancing {chunk.photo_count} photos ({settings.branch})",
            enhance.enhance_and_check,
            (chunk, self.project.processing_dir / "photo_sets" / chunk.id),
            self._on_photos_enhanced,
            step=("Enhance Photos", settings, {"photos": "originals"}),
            kwargs={"settings": settings, "check_consistency": check},
            estimate=(
                "enhance",
                enhance.estimate_seconds(
                    settings, chunk.photo_count, *estimates.typical_size(chunk), check
                ),
            ),
        )

    def _on_photos_enhanced(self, result) -> None:
        if self.project is None or self.project.active_chunk is None:
            return
        chunk = self.project.active_chunk
        photo_set = result.photo_set
        chunk.photo_sets[photo_set.id] = photo_set
        if photo_set.branch == "visual":
            chunk.texture_photo_set = photo_set.id
            use = (
                "Build Texture will use them; the alignment and the dense cloud keep their photos."
            )
        else:
            chunk.active_photo_set = photo_set.id
            use = "The next Align Photos will use them (Tools > Photo Copies switches back)."
        self._commit(f"Enhance Photos ({photo_set.label})")
        self._refresh_all()
        checked = (
            f"\n\nConsistency: {enhance.describe(result.consistency)}" if result.consistency else ""
        )
        self.console_panel.append_stage(
            f"Enhanced photos: {photo_set.label}. {use}{checked.strip()}"
        )
        if self._batch is not None:
            return
        QMessageBox.information(
            self,
            "Enhance Photos",
            f"{result.photos} photos enhanced in {format_duration(result.seconds)} "
            f"({format_bytes(photo_set.total_bytes)}"
            + (
                f", up to {result.peak_vram_mb:,.0f} MB of GPU memory"
                if result.peak_vram_mb
                else ""
            )
            + f").\n{use}{checked}\n\nReport: {result.report_path}",
        )

    def _compare_enhancements(self) -> None:
        if self.project is None or self.project.active_chunk is None:
            return
        from hylomorph.reconstruction import enhance_benchmark
        from hylomorph.ui.enhance_dialog import BenchmarkDialog

        chunk = self.project.active_chunk
        if chunk.photo_count < 3:
            self._notice("Compare Enhancements", "Import the photos first.")
            return
        dialog = BenchmarkDialog(chunk, self)
        if dialog.exec() != QDialog.DialogCode.Accepted:
            return
        settings = dialog.settings()
        self._run_stage(
            f"Comparing {len(settings.variants)} enhancement(s) on {chunk.name}",
            enhance_benchmark.run,
            (chunk, self.project.processing_dir / "benchmarks" / chunk.id),
            self._on_enhancements_compared,
            kwargs={"settings": settings},
            estimate=(
                "benchmark",
                sum(
                    enhance_benchmark.estimate_parts(
                        chunk, settings, seconds_per_unit()[0]
                    ).values()
                ),
            ),
        )

    def _on_enhancements_compared(self, result) -> None:
        from hylomorph.ui.enhance_dialog import BenchmarkResultDialog

        self.console_panel.append_stage(f"Enhancement comparison written to {result.csv_path}")
        if self._batch is None:
            BenchmarkResultDialog(result, self).exec()

    def _create_photo_copy(self, max_size: int) -> None:
        chunk = self.project.active_chunk
        self._run_stage(
            f"Creating a lighter copy of {chunk.photo_count} photos",
            photo_sets.create_photo_set,
            (chunk, self.project.processing_dir / "photo_sets" / chunk.id, int(max_size)),
            self._on_photo_set_created,
            step=("Photo Copy", {"max_size": int(max_size)}, None),
            estimate=("photo_copy", estimates.photo_copy_seconds(chunk)),
        )

    def _on_photo_set_created(self, photo_set) -> None:
        if self.project is None or self.project.active_chunk is None:
            return
        chunk = self.project.active_chunk
        chunk.photo_sets[photo_set.id] = photo_set
        chunk.active_photo_set = photo_set.id
        self._commit(f"Create photo copy ({photo_set.label})")
        self._refresh_all()
        if self._batch is not None:
            return
        QMessageBox.information(
            self,
            "Photo Copies",
            f"Copy created ({photo_set.label}, {format_bytes(photo_set.total_bytes)}) in\n{photo_set.directory}\n\n"
            "The next Align Photos will use it. The original files are unchanged; "
            "switch back to them in Tools > Photo Copies or in the Align Photos dialog.",
        )

    def _free_disk_space(self) -> None:
        """Delete result folders that no history step points at — and,
        if asked, the undo history itself so older results can go too."""
        if self.project is None or self._stage_thread is not None:
            return
        from hylomorph.core import references, storage

        root = self.project.processing_dir
        kept = references.all_states(self.project)  # reference saves keep their results
        unused = storage.unreferenced(
            root, self.project.history.all_states() + [self.project.snapshot(), *kept]
        )
        old = storage.unreferenced(root, [self.project.snapshot(), *kept])
        unused_bytes = sum(storage.size_of(p) for p in unused)
        old_bytes = sum(storage.size_of(p) for p in old)
        box = QMessageBox(self)
        box.setWindowTitle("Free Disk Space")
        box.setText(
            f"Results no undo step uses: <b>{format_bytes(unused_bytes)}</b> in {len(unused)} folder(s) "
            "(e.g. cancelled runs).<br><br>"
            f"Keeping only the current state (this clears Undo/Redo) would free "
            f"<b>{format_bytes(old_bytes)}</b> in {len(old)} folder(s).<br><br>"
            "Original photos are never deleted."
        )
        unused_button = box.addButton("Delete unused only", QMessageBox.ButtonRole.AcceptRole)
        all_button = box.addButton(
            "Keep only current state", QMessageBox.ButtonRole.DestructiveRole
        )
        box.addButton(QMessageBox.StandardButton.Cancel)
        box.exec()
        if box.clickedButton() is unused_button:
            storage.delete(unused)
            freed = unused_bytes
        elif box.clickedButton() is all_button:
            self.project.history.keep_only_current()
            storage.delete(old)
            freed = old_bytes
            self._result_cache.clear()
            self._update_history_actions()
        else:
            return
        self.statusBar().showMessage(f"Freed {format_bytes(freed)}", 8000)

    def _define_ground_plane(self) -> None:
        """Set which reconstructed axis is "up", like Metashape's Define
        Ground Plane — COLMAP's reconstructions have no notion of a ground
        plane, so without this the grid and numpad views are arbitrary."""
        if self.project is None or self.project.active_chunk is None:
            return
        chunk = self.project.active_chunk

        dialog = QDialog(self)
        dialog.setWindowTitle("Define Ground Plane")
        form = QFormLayout(dialog)

        axis_box = QComboBox(dialog)
        axis_box.addItems(UP_AXIS_OPTIONS)
        axis_box.setCurrentText(chunk.up_axis)
        axis_box.setToolTip(
            "Which reconstructed axis points up in the real world. The "
            "viewport's ground grid and numpad views (Front/Right/Top) are "
            "rotated to match."
        )
        form.addRow("Up axis:", axis_box)

        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel, dialog
        )
        buttons.accepted.connect(dialog.accept)
        buttons.rejected.connect(dialog.reject)
        form.addRow(buttons)

        if dialog.exec() != QDialog.DialogCode.Accepted:
            return
        chunk.up_axis = axis_box.currentText()
        self._commit("Define Ground Plane")
        self._refresh_all()

    def _remove_region(self) -> None:
        """No region box: nothing clipped, nothing fitted again on its own."""
        if self.project is None or self.project.active_chunk is None:
            return
        chunk = self.project.active_chunk
        chunk.region_center = chunk.region_size = None
        chunk.region_removed = True
        self._commit("Remove Region")
        self._refresh_all()

    def _set_region_of_interest(self) -> None:
        """Numeric version of the region box (display space, aligned with
        the ground grid)."""
        if self.project is None or self.project.active_chunk is None:
            return
        chunk = self.project.active_chunk

        center, size = self.viewport.current_bounds() or ((0.0, 0.0, 0.0), (1.0, 1.0, 1.0))

        dialog = QDialog(self)
        dialog.setWindowTitle("Set Region of Interest")
        form = QFormLayout(dialog)

        enabled_box = QCheckBox("Clip viewport to this box", dialog)
        enabled_box.setChecked(chunk.region_center is not None)
        form.addRow(enabled_box)

        center_spins = [QDoubleSpinBox(dialog) for _ in range(3)]
        size_spins = [QDoubleSpinBox(dialog) for _ in range(3)]
        center_row, size_row = QHBoxLayout(), QHBoxLayout()
        for spin, value, row in (
            *zip(center_spins, center, [center_row] * 3, strict=True),
            *zip(size_spins, size, [size_row] * 3, strict=True),
        ):
            spin.setRange(-1e6, 1e6)
            spin.setDecimals(3)
            spin.setValue(value)
            row.addWidget(spin)
        center_widget, size_widget = QWidget(dialog), QWidget(dialog)
        center_widget.setLayout(center_row)
        size_widget.setLayout(size_row)
        form.addRow("Center (X, Y, Z):", center_widget)
        form.addRow("Size (X, Y, Z):", size_widget)

        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel, dialog
        )
        buttons.accepted.connect(dialog.accept)
        buttons.rejected.connect(dialog.reject)
        form.addRow(buttons)

        if dialog.exec() != QDialog.DialogCode.Accepted:
            return
        if enabled_box.isChecked():
            chunk.region_center = [s.value() for s in center_spins]
            chunk.region_size = [max(s.value(), 1e-6) for s in size_spins]
        else:
            chunk.region_center = None
            chunk.region_size = None
        chunk.region_removed = not enabled_box.isChecked()
        self._commit("Set Region of Interest")
        self._refresh_all()

    def _on_dense_succeeded(self, result: DenseResult) -> None:
        if self.project is None or self.project.active_chunk is None:
            return
        chunk = self.project.active_chunk
        chunk.dense_dir = str(result.dense_dir)
        chunk.dense_cloud_path = str(result.fused_ply_path)
        chunk.dense_quality = result.quality
        self._result_cache[("dense", chunk.dense_cloud_path)] = result.point_cloud
        record_patch_match_timing(result.patch_match_seconds, result.work_units)
        logger.info("Dense cloud: %d points fused", result.point_count)
        self._commit(f"Build Dense Cloud ({result.quality})")
        self._refresh_all()
        self._set_display_mode("dense_cloud")
        self.bottom_tabs.setCurrentWidget(self.quality_panel)
