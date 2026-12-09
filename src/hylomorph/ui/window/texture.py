"""Clean Model (retopology), its detail classes, and Build Texture."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QFormLayout,
    QLabel,
    QMessageBox,
)

from hylomorph.core.chunk import ReconstructionStatus
from hylomorph.engines import estimates
from hylomorph.engines.colmap.sfm import SparsePointCloud
from hylomorph.reconstruction import enhance, meshing, retopology, texturing
from hylomorph.ui.dialogs import format_duration
from hylomorph.ui.estimate_ui import LiveEstimate
from hylomorph.ui.window.base import WindowPart
from hylomorph.ui.window.shared import logger


class TextureMixin(WindowPart):
    """Part of MainWindow. Clean Model (retopology), its detail classes, and Build Texture."""

    def _clean_model(self) -> None:
        if self.project is None or self.project.active_chunk is None:
            return
        chunk = self.project.active_chunk
        dense = self._dense_clouds.get(chunk.id)
        if dense is None:
            self._notice("Clean Model", "Build the dense cloud first.")
            return
        asked = self._preset("Clean Model") or self._ask_clean_settings(chunk, dense)
        if asked is None:
            return
        settings = asked
        cloud = dense
        if settings.limited_to_region:
            mask = self.viewport.points_in_region(cloud.xyz)
            if mask is not None:
                cloud = cloud.subset(mask)
            else:
                settings.limited_to_region = False
        # The surfaces already detected on this very cloud save a step.
        found = (
            self._segmentation[1]
            if self._segmentation is not None and self._segmentation[0] is dense
            else None
        )
        if found is not None and len(found.labels) != len(cloud):
            found = None
        source = (
            Path(chunk.mesh_path)
            if chunk.mesh_path and chunk.mesh_status == ReconstructionStatus.BUILT
            else None
        )
        centers = [pose.center for pose in self._camera_poses.get(chunk.id, [])]
        output_path = (
            self.project.processing_dir
            / "meshes"
            / chunk.id
            / f"{self._version_name('model_clean')}.ply"
        )
        self._run_stage(
            f"Cleaning model for {chunk.name}",
            retopology.clean_model,
            (cloud, output_path, settings, self.viewport.up_in_cloud()),
            self._on_model_cleaned,
            step=(
                "Clean Model",
                settings,
                {
                    "start_from": "dense cloud"
                    if settings.rebuild or source is None
                    else "current model"
                },
            ),
            kwargs={
                "source_mesh": source,
                "segmentation": found,
                "camera_centers": centers or None,
            },
            estimate=(
                "clean_model",
                retopology.estimate_seconds(len(cloud), settings.rebuild or source is None),
            ),
        )

    def _ask_clean_settings(
        self, chunk, dense: SparsePointCloud
    ) -> retopology.CleanSettings | None:
        dialog = QDialog(self)
        dialog.setWindowTitle("Clean Model")
        form = QFormLayout(dialog)
        intro = QLabel(
            "Makes a light model the way a modeller would: walls, ground and roofs found in the dense cloud "
            "become flat, with a few large triangles and straight, sharp edges. Relief the cloud confirms "
            "(chips, cracks, steps) keeps its triangles. Vegetation is simplified more."
        )
        intro.setWordWrap(True)
        intro.setMinimumWidth(460)
        form.addRow(intro)

        source_box = QComboBox(dialog)
        source_box.addItem("Rebuild at full detail from the dense cloud (recommended)", True)
        has_mesh = chunk.mesh_status == ReconstructionStatus.BUILT and bool(chunk.mesh_path)
        if has_mesh:
            source_box.addItem(
                f"Simplify the current model ({chunk.mesh_face_count:,} faces)", False
            )
        source_box.setToolTip(
            "A full-detail surface keeps small relief that an already-decimated model has lost"
        )
        form.addRow("Start from:", source_box)

        detail_box = QComboBox(dialog)
        unit = chunk.metres_per_unit
        for name, factor in retopology.DETAIL_FACTORS.items():
            detail_box.addItem(f"{name} ({factor:g}× the cloud's noise)", name)
        detail_box.setCurrentIndex(1)
        detail_box.setToolTip(
            "How far the model may move from the measured surface where it is not flat. The cloud's noise "
            "is measured on its flat surfaces"
            + (", in metres once the scale is known" if unit is None else "")
        )
        form.addRow("Detail:", detail_box)

        flatten_box = QCheckBox("Flatten walls, ground and roofs", dialog)
        flatten_box.setChecked(True)
        edges_box = QCheckBox("Sharp edges and corners where surfaces meet", dialog)
        edges_box.setChecked(True)
        flatten_box.toggled.connect(edges_box.setEnabled)
        vegetation_box = QCheckBox("Simplify vegetation more", dialog)
        vegetation_box.setChecked(True)
        for box in (flatten_box, edges_box, vegetation_box):
            form.addRow(box)

        interpolation_box = QComboBox(dialog)
        interpolation_box.addItems(list(meshing.INTERPOLATION_MODES))
        interpolation_box.setCurrentText("Enabled")
        interpolation_box.setToolTip("For the rebuilt surface: as in Build Model")
        source_box.currentIndexChanged.connect(
            lambda: interpolation_box.setEnabled(bool(source_box.currentData()))
        )
        form.addRow("Interpolation:", interpolation_box)

        region_box = QCheckBox("Only inside the region box", dialog)
        has_region = self.viewport.points_in_region(np.zeros((1, 3))) is not None
        region_box.setChecked(has_region)
        region_box.setEnabled(has_region)
        form.addRow(region_box)

        in_region: list[int] = []

        def points_used() -> int:
            if not region_box.isChecked():
                return len(dense)
            if not in_region:
                mask = self.viewport.points_in_region(dense.xyz)
                in_region.append(int(mask.sum()) if mask is not None else len(dense))
            return in_region[0]

        live = LiveEstimate(
            "clean_model",
            lambda: retopology.estimate_seconds(points_used(), bool(source_box.currentData())),
            form,
            note=lambda: f"for {points_used():,} points",
        )
        live.per_item(source_box).watch(region_box).update()

        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel, dialog
        )
        buttons.accepted.connect(dialog.accept)
        buttons.rejected.connect(dialog.reject)
        form.addRow(buttons)
        if dialog.exec() != QDialog.DialogCode.Accepted:
            return None
        return retopology.CleanSettings(
            detail=detail_box.currentData(),
            flatten=flatten_box.isChecked(),
            sharp_edges=edges_box.isChecked() and flatten_box.isChecked(),
            coarse_vegetation=vegetation_box.isChecked(),
            rebuild=bool(source_box.currentData()),
            interpolation=interpolation_box.currentText(),
            limited_to_region=region_box.isChecked(),
        )

    def _on_model_cleaned(self, result: retopology.CleanResult) -> None:
        if self.project is None or self.project.active_chunk is None:
            return
        chunk = self.project.active_chunk
        chunk.mesh_status = ReconstructionStatus.BUILT
        chunk.mesh_path = str(result.mesh_path)
        chunk.mesh_detail_path = str(result.classes_path)
        chunk.mesh_vertex_count = result.vertices_after
        chunk.mesh_face_count = result.faces_after
        # The old texture's UVs belong to the previous mesh.
        chunk.texture_status = ReconstructionStatus.NOT_BUILT
        chunk.texture_dir = None
        self._commit(f"Clean Model ({result.faces_after:,} faces)")
        self._refresh_all()
        self._set_display_mode("solid")
        self.act_wireframe.setChecked(True)
        self.act_show_detail.setChecked(True)

        def length(value: float) -> str:
            if chunk.metres_per_unit:
                return f"{value * chunk.metres_per_unit * 1000:.1f} mm"
            return f"{value:.3g} units"

        share = result.class_share
        parts = [
            f"{100 * share[name]:.0f}% {name}"
            for name in retopology.CLASS_NAMES
            if share.get(name, 0) >= 0.005
        ]
        box = QMessageBox(
            QMessageBox.Icon.Information,
            "Clean Model",
            f"{result.faces_before:,} → {result.faces_after:,} faces "
            f"({100 * result.faces_after / max(result.faces_before, 1):.1f}%), in {format_duration(result.seconds)}.\n\n"
            f"{result.planes} flat surfaces; {result.relief_patches} relief patches kept.\n"
            f"Measured noise {length(result.noise)}; tolerance {length(result.tolerance)}.\n"
            f"Surface before cleaning: {', '.join(parts)}.\n\n"
            "Colour by Detail and Wireframe (W) show what was kept. Undo brings the previous model back.",
            QMessageBox.StandardButton.Ok,
            self,
        )
        box.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        box.setModal(False)
        box.show()

    def _detail_classes(self, chunk) -> np.ndarray | None:
        """The current mesh's Clean Model classes, if it has them."""
        path = getattr(chunk, "mesh_detail_path", None) if chunk is not None else None
        if not path or chunk.mesh_status != ReconstructionStatus.BUILT:
            return None
        cached = getattr(self, "_detail_cache", None)
        if cached is not None and cached[0] == path:
            return cached[1]
        try:
            classes = np.load(path)["classes"]
        except (OSError, KeyError, ValueError):
            return None
        self._detail_cache = (path, classes)
        return classes

    def _toggle_detail_colours(self, checked: bool) -> None:
        if checked:
            self.precision_panel.colour.setChecked(False)
        chunk = self.project.active_chunk if self.project else None
        classes = self._detail_classes(chunk) if checked else None
        self.viewport.set_mesh_colors(
            retopology.class_colors(classes) if classes is not None else None
        )
        if classes is not None and self.viewport.display_mode not in ("solid",):
            self._set_display_mode("solid")

    def _build_texture(self) -> None:
        if self.project is None or self.project.active_chunk is None:
            return
        chunk = self.project.active_chunk
        if chunk.mesh_status != ReconstructionStatus.BUILT or not chunk.mesh_path:
            self._notice("Build Texture", "Build the model first.")
            return
        settings = self._preset("Build Texture") or self._ask_texture_settings(chunk)
        if settings is None:
            return
        model_dir, image_dir = (
            Path(chunk.sparse_model_dir or ""),
            Path(chunk.alignment_image_dir or ""),
        )
        # The dense cloud's undistorted photos when there are some;
        # otherwise one shared set per alignment.
        views_dir = (
            Path(chunk.dense_dir)
            if chunk.dense_dir
            else Path(chunk.alignment_dir or "") / "texture_views"
        )
        texture_set = chunk.photo_sets.get(chunk.texture_photo_set or "")
        if texture_set is not None:
            try:
                model_dir, image_dir, views_dir = enhance.texture_sources(
                    model_dir,
                    Path(texture_set.directory),
                    Path(chunk.alignment_dir or texture_set.directory)
                    / f"texture_{texture_set.id}",
                )
            except (FileNotFoundError, ValueError) as error:
                self._notice(
                    "Build Texture", f"The photos '{texture_set.label}' cannot be used: {error}"
                )
                return
        self._run_stage(
            f"Building texture for {chunk.name}",
            texturing.build_texture,
            (
                chunk,
                Path(chunk.mesh_path),
                model_dir,
                image_dir,
                views_dir,
                self.project.processing_dir / "textures" / chunk.id / self._version_name("texture"),
            ),
            self._on_texture_succeeded,
            step=("Build Texture", settings, None),
            kwargs={"settings": settings},
            estimate=(
                "texture",
                self._texture_model_seconds(
                    chunk, settings.texture_size, settings.texture_count, settings.color_correction
                ),
            ),
        )

    def _texture_pages(self, chunk, texture_size: int, requested: int = 0) -> int:
        photo_set = chunk.photo_sets.get(chunk.alignment_photo_set)
        width, height = estimates.typical_size(chunk)
        if (
            photo_set is not None
            and photo_set.max_size > 0
            and max(width, height) > photo_set.max_size
        ):
            ratio = photo_set.max_size / max(width, height)
            width, height = width * ratio, height * ratio
        return estimates.texture_pages(
            chunk.camera_count_aligned, width * height / 1e6, texture_size, requested
        )

    def _texture_model_seconds(
        self, chunk, texture_size: int, requested_pages: int = 0, color_correction: bool = True
    ) -> float:
        return estimates.texture_seconds(
            chunk.camera_count_aligned,
            chunk.mesh_face_count,
            texture_size,
            self._texture_pages(chunk, texture_size, requested_pages),
            color_correction,
        )

    def _ask_texture_settings(self, chunk) -> texturing.TextureSettings | None:
        dialog = QDialog(self)
        dialog.setWindowTitle("Build Texture")
        form = QFormLayout(dialog)
        mapping = QComboBox(dialog)
        mapping.addItem("Generic")
        mapping.setEnabled(False)
        form.addRow("Mapping mode:", mapping)
        blending = QComboBox(dialog)
        blending.addItem("Mosaic (best photo per face, seams levelled)")
        blending.setEnabled(False)
        form.addRow("Blending mode:", blending)
        size_box = QComboBox(dialog)
        for size in texturing.TEXTURE_SIZES:
            size_box.addItem(f"{size} x {size}", size)
        size_box.setCurrentIndex(texturing.TEXTURE_SIZES.index(4096))
        size_box.setToolTip("Bigger keeps more photo detail; 8192 needs ~256 MB of video memory")
        form.addRow("Texture size:", size_box)
        count_box = QComboBox(dialog)
        count_box.addItem("Automatic (keep the photos' full resolution)", 0)
        for count in (1, 2, 4, 8):
            count_box.addItem(str(count), count)
        count_box.setToolTip(
            "How many texture images. More pages keep more photo detail; one page is easiest to "
            "use elsewhere but shrinks the photos to fit."
        )
        form.addRow("Texture count:", count_box)
        color_box = QCheckBox("Even out colours between photos and level seams", dialog)
        color_box.setChecked(True)
        color_box.setToolTip(
            "Fits a brightness/white-balance gain per photo and smooths what is left at each seam, "
            "so the texture looks like one photo instead of a patchwork."
        )
        form.addRow("Colour correction:", color_box)
        photos_box = QComboBox(dialog)
        photos_box.addItem("The alignment's photos", "")
        for photo_set in chunk.photo_sets.values():
            if photo_set.kind == "enhanced":
                photos_box.addItem(photo_set.label, photo_set.id)
        photos_box.setCurrentIndex(max(photos_box.findData(chunk.texture_photo_set or ""), 0))
        photos_box.setToolTip(
            "An enhanced set (Enhance Photos, visual branch) gives the texture its detail; "
            "the cameras are scaled to match upscaled photos"
        )
        if photos_box.count() > 1:
            form.addRow("Photos:", photos_box)

        def pages_note() -> str:
            pages = self._texture_pages(
                chunk, int(size_box.currentData()), int(count_box.currentData())
            )
            return (
                f"for {chunk.camera_count_aligned} photos, {chunk.mesh_face_count:,} faces, "
                f"~{pages} page{'s' if pages > 1 else ''}"
            )

        live = LiveEstimate(
            "texture",
            lambda: self._texture_model_seconds(
                chunk,
                int(size_box.currentData()),
                int(count_box.currentData()),
                color_box.isChecked(),
            ),
            form,
            note=pages_note,
        )
        live.per_item(size_box, count_box).watch(color_box).update()
        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel, dialog
        )
        buttons.accepted.connect(dialog.accept)
        buttons.rejected.connect(dialog.reject)
        form.addRow(buttons)
        if dialog.exec() != QDialog.DialogCode.Accepted:
            return None
        chunk.texture_photo_set = photos_box.currentData() or None
        return texturing.TextureSettings(
            texture_size=int(size_box.currentData()),
            color_correction=color_box.isChecked(),
            texture_count=int(count_box.currentData()),
        )

    def _on_texture_succeeded(self, result: texturing.TextureResult) -> None:
        if self.project is None:
            return
        self._commit(f"Build Texture ({result.texture_size}px)")
        logger.info(
            "Texture: %dx%d, %d patches, %.1f%% of faces seen — exported to %s",
            result.texture_size,
            result.texture_size,
            result.chart_count,
            result.textured_face_fraction * 100,
            result.output_dir / texturing.OBJ_NAME,
        )
        self._refresh_all()
        self._set_display_mode("textured")
