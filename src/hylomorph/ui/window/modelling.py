"""Build Model, Refine Model and Gaussian splats."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PySide6.QtCore import QSettings
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QInputDialog,
    QLabel,
    QMessageBox,
    QSpinBox,
)

from hylomorph.core.chunk import ReconstructionStatus
from hylomorph.engines import estimates
from hylomorph.engines.colmap.sfm import SparsePointCloud
from hylomorph.reconstruction import meshing, refine_mesh
from hylomorph.reconstruction.meshing import MeshResult
from hylomorph.ui.estimate_ui import LiveEstimate
from hylomorph.ui.window.base import WindowPart
from hylomorph.ui.window.shared import logger


class ModellingMixin(WindowPart):
    """Part of MainWindow. Build Model, Refine Model and Gaussian splats."""

    def _build_mesh(self) -> None:
        if self.project is None or self.project.active_chunk is None:
            return
        chunk = self.project.active_chunk
        dense = self._dense_clouds.get(chunk.id)
        sparse = self._sparse_clouds.get(chunk.id)
        if dense is None and sparse is None:
            self._notice("Build Model", "Align photos (and ideally build a point cloud) first.")
            return
        preset = self._preset("Build Model")
        if dense is None and self.act_build_dense.isEnabled() and preset is None:
            answer = QMessageBox.question(
                self,
                "Build Model",
                "There is no dense cloud yet. A model built from the tie points alone "
                f"({len(sparse):,} points) will be coarse.\n\n"
                "Build the dense cloud first? (Recommended — then run Build Model again.)",
                QMessageBox.StandardButton.Yes
                | QMessageBox.StandardButton.No
                | QMessageBox.StandardButton.Cancel,
            )
            if answer == QMessageBox.StandardButton.Yes:
                self._build_dense_cloud()
                return
            if answer != QMessageBox.StandardButton.No:
                return
        asked = (preset, False) if preset is not None else self._ask_mesh_settings(dense, sparse)
        if asked is None:
            return
        settings, limit_to_region = asked
        point_cloud = dense if settings.source == "Dense cloud" and dense is not None else sparse
        if point_cloud is None:
            return
        if limit_to_region:
            mask = self.viewport.points_in_region(point_cloud.xyz)
            if mask is not None:
                point_cloud = point_cloud.subset(mask)
                settings.limited_to_region = True
        centers = [pose.center for pose in self._camera_poses.get(chunk.id, [])]
        output_path = (
            self.project.processing_dir / "meshes" / chunk.id / f"{self._version_name('model')}.ply"
        )
        self._run_stage(
            f"Building model for {chunk.name}",
            meshing.build_mesh,
            (chunk, point_cloud, output_path),
            self._on_mesh_succeeded,
            step=("Build Model", settings, None),
            kwargs={"settings": settings, "camera_centers": centers or None},
            estimate=(
                "mesh",
                estimates.mesh_seconds(len(point_cloud), settings.method, settings.face_count),
            ),
        )

    def _ask_mesh_settings(
        self, dense: SparsePointCloud | None, sparse: SparsePointCloud | None
    ) -> tuple[meshing.MeshSettings, bool] | None:
        """Metashape-style Build Mesh dialog."""
        dialog = QDialog(self)
        dialog.setWindowTitle("Build Model")
        form = QFormLayout(dialog)

        source_box = QComboBox(dialog)
        if dense is not None:
            source_box.addItem(f"Dense cloud ({len(dense):,} points)", "Dense cloud")
        if sparse is not None:
            source_box.addItem(
                f"Sparse cloud / tie points ({len(sparse):,} points)", "Sparse cloud"
            )
        form.addRow("Source data:", source_box)

        method_box = QComboBox(dialog)
        for name in meshing.METHODS:
            method_box.addItem(name, name)
        method_box.setToolTip(
            "Poisson: a smooth closed surface fitted to the points (objects shot all round).\n"
            "Delaunay (visibility): the space each photo saw through is empty, the surface is where the "
            "lines of sight stop: sharp edges and flat faces, open where nothing was seen (buildings, "
            "facades, terrain, rooms). Dense cloud only; as in Meshroom."
        )
        form.addRow("Method:", method_box)

        def method_needs_dense() -> None:
            delaunay_chosen = method_box.currentData().startswith("Delaunay")
            if delaunay_chosen and source_box.findData("Dense cloud") >= 0:
                source_box.setCurrentIndex(source_box.findData("Dense cloud"))
            source_box.setEnabled(not delaunay_chosen)

        method_box.currentIndexChanged.connect(method_needs_dense)
        method_box.setEnabled(dense is not None)

        surface_box = QComboBox(dialog)
        surface_box.addItem("Arbitrary (3D)")
        surface_box.setEnabled(False)
        surface_box.setToolTip("Height field (2.5D) is not implemented yet")
        form.addRow("Surface type:", surface_box)

        face_box = QComboBox(dialog)
        custom_spin = QSpinBox(dialog)
        custom_spin.setRange(1_000, 50_000_000)
        custom_spin.setSingleStep(50_000)
        custom_spin.setValue(200_000)
        custom_spin.setGroupSeparatorShown(True)

        def refresh_face_labels() -> None:
            cloud = dense if source_box.currentData() == "Dense cloud" else sparse
            n = len(cloud) if cloud is not None else 0
            current = face_box.currentData() or "Medium"
            face_box.clear()
            for name in meshing.FACE_COUNT_PRESETS:
                faces = meshing.target_face_count(n, meshing.MeshSettings(face_count=name))
                face_box.addItem(f"{name} ({faces:,})", name)
            face_box.addItem("Custom", "Custom")
            face_box.setCurrentIndex(max(face_box.findData(current), 0))

        refresh_face_labels()
        source_box.currentIndexChanged.connect(refresh_face_labels)
        face_box.currentIndexChanged.connect(
            lambda: custom_spin.setEnabled(face_box.currentData() == "Custom")
        )
        custom_spin.setEnabled(False)
        face_box.setToolTip("Maximum number of faces; the surface is decimated down to it")
        form.addRow("Face count:", face_box)
        form.addRow("Custom face count:", custom_spin)

        interpolation_box = QComboBox(dialog)
        interpolation_box.addItems(list(meshing.INTERPOLATION_MODES))
        interpolation_box.setCurrentText("Enabled")
        interpolation_box.setToolTip(
            "Disabled: only surface close to points (holes stay open). "
            "Enabled: small gaps filled. Extrapolated: closed, watertight surface."
        )
        form.addRow("Interpolation:", interpolation_box)

        colors_box = QCheckBox("Calculate vertex colors", dialog)
        colors_box.setChecked(True)
        form.addRow(colors_box)

        region_box = QCheckBox("Build only inside the region box", dialog)
        has_region = self.viewport.points_in_region(np.zeros((1, 3))) is not None
        region_box.setChecked(has_region)
        region_box.setEnabled(has_region)
        form.addRow(region_box)

        region_counts: dict[str, int] = {}

        def points_used() -> int:
            cloud = dense if source_box.currentData() == "Dense cloud" else sparse
            n = len(cloud) if cloud is not None else 0
            if region_box.isChecked() and cloud is not None and n:
                key = source_box.currentData()
                if key not in region_counts:
                    mask = self.viewport.points_in_region(cloud.xyz)
                    region_counts[key] = int(mask.sum()) if mask is not None else n
                n = region_counts[key]
            return n

        live = LiveEstimate(
            "mesh",
            lambda: estimates.mesh_seconds(
                points_used(), method_box.currentData(), face_box.currentData() or "Medium"
            ),
            form,
            note=lambda: f"for {points_used():,} points",
        )
        live.per_item(source_box, method_box, face_box).watch(region_box).update()

        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel, dialog
        )
        buttons.accepted.connect(dialog.accept)
        buttons.rejected.connect(dialog.reject)
        form.addRow(buttons)
        if dialog.exec() != QDialog.DialogCode.Accepted:
            return None
        settings = meshing.MeshSettings(
            method=method_box.currentData(),
            source=source_box.currentData(),
            face_count=face_box.currentData(),
            custom_face_count=custom_spin.value(),
            interpolation=interpolation_box.currentText(),
            vertex_colors=colors_box.isChecked(),
        )
        return settings, region_box.isChecked()

    def _refine_mesh(self) -> None:
        if self.project is None or self.project.active_chunk is None:
            return
        chunk = self.project.active_chunk
        if not chunk.mesh_path or chunk.sparse_cloud_status != ReconstructionStatus.BUILT:
            self._notice("Refine Mesh", "Build a model first.")
            return
        settings = self._preset("Refine Mesh")
        if settings is None:
            dialog = QDialog(self)
            dialog.setWindowTitle("Refine Mesh")
            form = QFormLayout(dialog)
            intro = QLabel(
                "Each vertex moves along its normal to where the photos agree best (normalised cross "
                "correlation between the best photo and its neighbours). Edges covering many pixels "
                "are subdivided first. Slow on big models: minutes."
            )
            intro.setWordWrap(True)
            form.addRow(intro)
            rounds = QSpinBox(dialog)
            rounds.setRange(1, 5)
            rounds.setValue(2)
            rounds.setToolTip("Each round searches half as far as the one before")
            form.addRow("Rounds:", rounds)
            search = QDoubleSpinBox(dialog)
            search.setRange(0.2, 10)
            search.setValue(1.5)
            search.setToolTip("How far the first round searches, in mean edge lengths")
            form.addRow("Search:", search)
            LiveEstimate(
                "refine_mesh",
                lambda: estimates.refine_mesh_seconds(
                    chunk.mesh_face_count, chunk.camera_count_aligned, rounds.value()
                ),
                form,
                note=lambda: f"for {chunk.mesh_face_count:,} faces",
            ).watch(rounds).update()
            buttons = QDialogButtonBox(
                QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel
            )
            buttons.accepted.connect(dialog.accept)
            buttons.rejected.connect(dialog.reject)
            form.addRow(buttons)
            if dialog.exec() != QDialog.DialogCode.Accepted:
                return
            settings = refine_mesh.RefineSettings(rounds=rounds.value(), search=search.value())
        output_path = (
            self.project.processing_dir
            / "meshes"
            / chunk.id
            / f"{self._version_name('refined')}.ply"
        )
        self._run_stage(
            f"Refining the model of {chunk.name}",
            refine_mesh.refine_chunk,
            (chunk, output_path),
            self._on_mesh_succeeded,
            step=("Refine Mesh", settings, None),
            kwargs={"settings": settings},
            estimate=(
                "refine_mesh",
                estimates.refine_mesh_seconds(
                    chunk.mesh_face_count, chunk.camera_count_aligned, settings.rounds
                ),
            ),
        )

    def _build_splats(self) -> None:
        if self.project is None or self.project.active_chunk is None:
            return
        from hylomorph.reconstruction import splats as splats_module

        chunk = self.project.active_chunk
        if chunk.sparse_cloud_status != ReconstructionStatus.BUILT or not chunk.sparse_model_dir:
            self._notice("Build Gaussian Splats", "Align the photos first.")
            return
        ok, why = splats_module.is_available()
        if not ok:
            self._notice("Build Gaussian Splats", f"Gaussian splatting {why}.")
            return
        settings = self._preset("Build Gaussian Splats")
        if settings is None:
            dialog = QDialog(self)
            dialog.setWindowTitle("Build Gaussian Splats")
            form = QFormLayout(dialog)
            seed = (
                "the dense cloud"
                if chunk.dense_cloud_path
                else "the tie points (a dense cloud first gives more detail)"
            )
            intro = QLabel(
                f"Fit millions of small coloured, see-through ellipsoids to the {chunk.camera_count_aligned} "
                f"aligned photos, starting from {seed}. A photographic view to look at and fly through; "
                "not a surface for measuring."
            )
            intro.setWordWrap(True)
            form.addRow(intro)
            kind = QComboBox(dialog)
            kind.addItem("Ellipsoids (3DGS): the best pictures", "3DGS")
            kind.addItem("Flat discs (2DGS): pictures and a surface", "2DGS")
            kind.setToolTip(
                "Flat discs lie on the surfaces, so their depth can be fused into a mesh "
                "(Use Splat Surface as Model): smooth walls and floors where the dense cloud "
                "has holes or noise. The pictures are a little less sharp."
            )
            form.addRow("Kind:", kind)
            quality = QComboBox(dialog)
            for name, steps in splats_module.QUALITY_ITERATIONS.items():
                quality.addItem(f"{name} ({steps:,} steps)", name)
            quality.setCurrentIndex(1)
            form.addRow("Quality:", quality)
            cap = QSpinBox(dialog)
            cap.setRange(50_000, 10_000_000)
            cap.setSingleStep(250_000)
            cap.setValue(1_500_000)
            cap.setGroupSeparatorShown(True)
            cap.setToolTip("Growth stops here (about 250 bytes each, on the GPU while training)")
            form.addRow("Most Gaussians:", cap)
            size = QSpinBox(dialog)
            size.setRange(400, 8000)
            size.setValue(1600)
            size.setSuffix(" px")
            size.setToolTip(
                "Photos are scaled to this longest side for training (bigger: sharper, slower, more memory)"
            )
            form.addRow("Photo size:", size)
            live = LiveEstimate(
                "splats",
                lambda: self._splat_model_seconds(
                    chunk,
                    splats_module.QUALITY_ITERATIONS[quality.currentData()],
                    size.value(),
                    cap.value(),
                ),
                form,
            )
            live.label.setMinimumWidth(380)
            live.per_item(quality).watch(cap, size).update()
            watch = self._show_while_building_box(
                dialog, "the splats sharpen in the 3D view as they train"
            )
            form.addRow("", watch)
            buttons = QDialogButtonBox(
                QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel
            )
            buttons.accepted.connect(dialog.accept)
            buttons.rejected.connect(dialog.reject)
            form.addRow(buttons)
            if dialog.exec() != QDialog.DialogCode.Accepted:
                return
            settings = splats_module.SplatSettings(
                quality=quality.currentData(),
                max_gaussians=cap.value(),
                max_image_size=size.value(),
                kind=kind.currentData(),
            )
        output_dir = (
            self.project.processing_dir / "splats" / chunk.id / self._version_name("splats")
        )
        self._run_stage(
            f"Building Gaussian splats of {chunk.name}",
            splats_module.train_chunk,
            (chunk, output_dir),
            self._on_splats_built,
            step=("Build Gaussian Splats", settings, None),
            kwargs={"settings": settings},
            estimate=(
                "splats",
                self._splat_model_seconds(
                    chunk, settings.steps(), settings.max_image_size, settings.max_gaussians
                ),
            ),
            live=self.viewport.show_live_splats if self._show_while_building() else None,
        )

    @staticmethod
    def _show_while_building() -> bool:
        """Draw the model as it forms (splats, alignment…)? One setting
        for every stage that can."""
        return bool(
            QSettings("Hylomorph", "Hylomorph Studio").value(
                "live/show_while_building", True, type=bool
            )
        )

    def _show_while_building_box(self, parent, what: str) -> QCheckBox:
        box = QCheckBox("Show while building", parent)
        box.setToolTip(f"Watch the result form: {what}. Costs a little time.")
        box.setChecked(self._show_while_building())
        box.toggled.connect(
            lambda on: QSettings("Hylomorph", "Hylomorph Studio").setValue(
                "live/show_while_building", bool(on)
            )
        )
        return box

    @staticmethod
    def _splat_model_seconds(chunk, steps: int, image_size: int, max_gaussians: int) -> float:
        width, height = estimates.typical_size(chunk)
        aspect = min(width, height) / max(width, height) if width and height else 0.75
        return estimates.splat_seconds(
            steps, image_size, max_gaussians, chunk.camera_count_aligned, aspect
        )

    def _on_splats_built(self, result) -> None:
        if self.project is None or self.project.active_chunk is None:
            return
        chunk = self.project.active_chunk
        chunk.splats_path = str(result.ply_path)
        chunk.splats_count = result.gaussian_count
        chunk.splats_status = ReconstructionStatus.BUILT
        chunk.splat_surface_path = str(result.surface_path) if result.surface_path else None
        self._commit(f"Build Gaussian Splats ({result.gaussian_count:,})")
        self._refresh_all()
        self._set_display_mode("splats")
        if self.viewport.splat_note:
            self.console_panel.append_stage(f"Splats shown as points: {self.viewport.splat_note}")
        if result.surface_path:
            self.console_panel.append_stage(
                f"Surface from the splats: {result.surface_faces:,} faces. "
                "Workflow > Use Splat Surface as Model shows it and makes it the model."
            )

    def _use_splat_surface(self) -> None:
        """The mesh fused from the 2DGS splats becomes the model (the
        previous one stays in the history and the reference saves)."""
        chunk = self.project.active_chunk if self.project else None
        if chunk is None or not chunk.splat_surface_path:
            return
        path = Path(chunk.splat_surface_path)
        if not path.exists():
            self._notice("Use Splat Surface as Model", f"The surface file is missing: {path}")
            return
        import open3d as o3d

        mesh = o3d.io.read_triangle_mesh(path)
        self._reference_save("Before Use Splat Surface as Model")
        chunk.mesh_status = ReconstructionStatus.BUILT
        chunk.mesh_path = str(path)
        chunk.mesh_detail_path = None
        chunk.mesh_vertex_count = len(mesh.vertices)
        chunk.mesh_face_count = len(mesh.triangles)
        # The old texture's UVs belong to the previous mesh.
        chunk.texture_status = ReconstructionStatus.NOT_BUILT
        chunk.texture_dir = None
        self._commit(f"Use Splat Surface as Model ({chunk.mesh_face_count:,} faces)")
        self._refresh_all()
        self._set_display_mode("solid")

    def _clean_splats(self) -> None:
        """Crop, remove floaters and prune the splats in use; the result
        becomes the splats in use (the previous ones stay in the history)."""
        chunk = self.project.active_chunk if self.project else None
        if chunk is None or not chunk.splats_path or not chunk.sparse_model_dir:
            return
        from hylomorph.reconstruction import splat_clean
        from hylomorph.reconstruction import splats as splats_module

        settings = self._preset("Clean Gaussian Splats")
        if settings is None:
            dialog = QDialog(self)
            dialog.setWindowTitle("Clean Gaussian Splats")
            form = QFormLayout(dialog)
            intro = QLabel(
                f"Remove what does not help the {chunk.splats_count:,} Gaussians: nearly "
                "transparent and very large ones (floaters, sky), those outside the region, and "
                "those that add least to the photos. The PSNR before and after says what it cost."
            )
            intro.setWordWrap(True)
            form.addRow(intro)
            defaults = splat_clean.CleanSettings()
            opacity = QDoubleSpinBox(dialog)
            opacity.setRange(0.0, 0.5)
            opacity.setDecimals(3)
            opacity.setSingleStep(0.01)
            opacity.setValue(defaults.min_opacity)
            form.addRow("Least opacity:", opacity)
            size = QDoubleSpinBox(dialog)
            size.setRange(0.0, 2.0)
            size.setDecimals(2)
            size.setSingleStep(0.05)
            size.setValue(defaults.max_size)
            size.setToolTip(
                "Largest axis as a share of the scene; 0 keeps every size. Removes the sky and "
                "the far background too, which the photos see"
            )
            form.addRow("Largest size:", size)
            prune = QDoubleSpinBox(dialog)
            prune.setRange(0.0, 20.0)
            prune.setDecimals(1)
            prune.setSingleStep(0.5)
            prune.setSuffix(" %")
            prune.setValue(defaults.prune * 100)
            prune.setToolTip(
                "Share of the photos' colour the least contributing Gaussians may take with them; "
                "0 prunes nothing"
            )
            form.addRow("Prune up to:", prune)
            region = QCheckBox("Only inside the region", dialog)
            has_region = self.viewport.points_in_region(np.zeros((1, 3), np.float32)) is not None
            region.setChecked(has_region)
            region.setEnabled(has_region)
            form.addRow("", region)
            buttons = QDialogButtonBox(
                QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel
            )
            buttons.accepted.connect(dialog.accept)
            buttons.rejected.connect(dialog.reject)
            form.addRow(buttons)
            if dialog.exec() != QDialog.DialogCode.Accepted:
                return
            settings = splat_clean.CleanSettings(
                min_opacity=opacity.value(),
                max_size=size.value(),
                prune=prune.value() / 100,
                crop_to_region=region.isChecked(),
            )
        mask = None
        if settings.crop_to_region:
            mask = self.viewport.points_in_region(
                splats_module.read_ply(Path(chunk.splats_path)).means
            )
        output_dir = (
            self.project.processing_dir / "splats" / chunk.id / self._version_name("splats_clean")
        )
        self._run_stage(
            f"Cleaning the Gaussian splats of {chunk.name}",
            splat_clean.clean,
            (
                Path(chunk.splats_path),
                output_dir,
                Path(chunk.sparse_model_dir),
                Path(chunk.alignment_image_dir),
            ),
            self._on_splats_cleaned,
            step=("Clean Gaussian Splats", settings, None),
            kwargs={"settings": settings, "region_mask": mask},
        )

    def _on_splats_cleaned(self, result) -> None:
        if self.project is None or self.project.active_chunk is None:
            return
        chunk = self.project.active_chunk
        chunk.splats_path = str(result.ply_path)
        chunk.splats_count = result.after
        self._commit(f"Clean Gaussian Splats ({result.before:,} -> {result.after:,})")
        self._refresh_all()
        self._set_display_mode("splats")
        why = ", ".join(f"{count:,} {reason}" for reason, count in result.removed.items() if count)
        self.console_panel.append_stage(
            f"Splats cleaned: {result.before:,} -> {result.after:,} Gaussians ({why}); "
            f"{result.bytes_before / 1e6:.0f} -> {result.bytes_after / 1e6:.0f} MB; "
            f"PSNR on the photos {result.psnr_before:.2f} -> {result.psnr_after:.2f} dB"
        )

    def _export_splats(self) -> None:
        chunk = self.project.active_chunk if self.project else None
        if chunk is None or not chunk.splats_path:
            return
        from hylomorph.reconstruction import splats as splats_module

        path, _ = QFileDialog.getSaveFileName(
            self,
            "Export Gaussian Splats",
            f"{chunk.name}_splats.ply",
            "Gaussian splats (*.ply);;Compressed splats (*.spz);;Web viewers (*.splat)",
        )
        if not path:
            return
        degree = None
        if Path(path).suffix.lower() in (".ply", ".spz", ""):
            choices = [
                "3: full view-dependent colour",
                "2: lighter",
                "1: lighter still",
                "0: one colour from every side (lightest)",
            ]
            choice, ok = QInputDialog.getItem(
                self,
                "Export Gaussian Splats",
                "Colour detail (spherical harmonics):",
                choices,
                0,
                False,
            )
            if not ok:
                return
            degree = int(choice[0])
        try:
            written = splats_module.export(
                Path(chunk.splats_path), Path(path), None if degree == 3 else degree
            )
        except (OSError, ValueError, RuntimeError) as exc:
            QMessageBox.warning(self, "Export Gaussian Splats", str(exc))
            return
        self.statusBar().showMessage(f"Exported {written}", 10000)

    def _on_mesh_succeeded(self, result: MeshResult) -> None:
        if self.project is None:
            return
        if self.project.active_chunk is not None:
            # The old texture's UVs belong to the previous mesh.
            self.project.active_chunk.texture_status = ReconstructionStatus.NOT_BUILT
            self.project.active_chunk.texture_dir = None
            self.project.active_chunk.mesh_detail_path = None
        logger.info("Mesh: %d vertices, %d faces", result.vertex_count, result.face_count)
        self._commit(f"Build Model ({result.face_count:,} faces)")
        self._refresh_all()
        self._set_display_mode("solid")
        self.bottom_tabs.setCurrentWidget(self.quality_panel)
