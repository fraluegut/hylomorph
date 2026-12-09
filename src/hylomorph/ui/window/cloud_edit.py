"""Editing the cloud: region, ground, deleting and cleaning points, surfaces and their refinement."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QFormLayout,
    QLabel,
    QMessageBox,
    QSpinBox,
)

from hylomorph.core.chunk import ReconstructionStatus
from hylomorph.engines import estimates
from hylomorph.engines.colmap import mvs, refine, sfm
from hylomorph.reconstruction import cleaning, segmentation
from hylomorph.ui.dialogs import format_duration, stage_factor
from hylomorph.ui.window.base import WindowPart
from hylomorph.ui.window.shared import logger


class CloudEditMixin(WindowPart):
    """Part of MainWindow. Editing the cloud: region, ground, deleting and cleaning points, surfaces and their refinement."""

    def _on_region_changed(self, region: tuple[list[float], list[float]] | None) -> None:
        """Persist a region (center, size) edited inside the viewport (drag
        or first-time fit). Deliberately no _refresh_all: the viewport has
        already redrawn, and this can fire from within its own refresh."""
        if self.project is None or self.project.active_chunk is None:
            return
        chunk = self.project.active_chunk
        chunk.region_center, chunk.region_size = region if region is not None else (None, None)
        if region is not None:
            chunk.region_removed = False
        self.project.mark_dirty()
        if not self._refreshing:  # an automatic fit while redrawing is not a user step
            self._commit("Edit Region")

    def _on_ground_changed(self, level: float) -> None:
        """The ground grid was dragged by one of its edge handles."""
        if self.project is None or self.project.active_chunk is None:
            return
        self.project.active_chunk.ground_level = level
        self.project.mark_dirty()
        self._commit("Move Ground")
        self.statusBar().showMessage(f"Ground height: {level:+.3f}", 5000)

    def _set_ground_level(self, level: float) -> None:
        if self.project is None or self.project.active_chunk is None:
            return
        self.viewport.set_ground_level(level)
        self._on_ground_changed(level)

    def _ground_to_lowest(self) -> None:
        level = self.viewport.lowest_points_level()
        if level is None:
            self.statusBar().showMessage("Nothing drawn yet to put the ground under.", 5000)
            return
        self._set_ground_level(level)

    def _on_model_transform_changed(
        self, rotation: list[list[float]], translation: list[float]
    ) -> None:
        if self.project is None or self.project.active_chunk is None:
            return
        chunk = self.project.active_chunk
        chunk.model_rotation = rotation
        chunk.model_translation = translation
        self._commit("Rotate Object")

    def _delete_points(self, indices: list[int]) -> None:
        """Permanently remove box-selected points (Ctrl+drag then Delete in
        the viewport) from whichever cloud is currently displayed — dense
        if built, else sparse, matching _refresh_all's own priority."""
        if self.project is None or self.project.active_chunk is None or not indices:
            return
        chunk = self.project.active_chunk
        kind = self.viewport.displayed_cloud_kind
        cloud = (self._dense_clouds if kind == "dense" else self._sparse_clouds).get(chunk.id)
        if cloud is None or kind is None:
            return
        keep = np.ones(len(cloud), dtype=bool)
        keep[indices] = False
        edited = cloud.subset(keep)

        # Written as a new file next to the old one, never over it: undo
        # simply points back at the previous file.
        stamp = self._version_name("edit")
        try:
            if kind == "dense":
                path = Path(chunk.dense_dir or self.project.processing_dir) / f"{stamp}.ply"
                mvs.write_ply_points(edited, path)
                chunk.dense_cloud_path = str(path)
                chunk.dense_point_count = len(edited)
                self._result_cache[("dense", str(path))] = edited
            else:
                if cloud.ids is None or not chunk.sparse_model_dir:
                    return
                removed_ids = cloud.ids[~keep]
                path = Path(chunk.alignment_dir or self.project.processing_dir) / f"sparse_{stamp}"
                sfm.write_without_points(Path(chunk.sparse_model_dir), removed_ids, path)
                chunk.sparse_model_dir = str(path)
                chunk.sparse_point_count = len(edited)
                self._result_cache[("sparse", str(path))] = (
                    edited,
                    self._camera_poses.get(chunk.id, []),
                )
        except Exception as exc:  # noqa: BLE001 — report, keep the old cloud
            QMessageBox.warning(self, "Delete Points", f"Could not save the edited cloud: {exc}")
            return
        logger.info("Deleted %d point(s)", len(indices))
        self._commit(f"Delete {len(indices):,} points")
        self._refresh_all()

    def _clean_floating_points(self) -> None:
        if self.project is None or self.project.active_chunk is None:
            return
        chunk = self.project.active_chunk
        if self.viewport.displayed_cloud_kind is None:  # a mesh is shown: clean the cloud under it
            for mode in ("dense_cloud", "tie_points"):
                if mode in self._available_display_modes():
                    self._set_display_mode(mode)
                    break
        kind = self.viewport.displayed_cloud_kind
        cloud = (
            (self._dense_clouds if kind == "dense" else self._sparse_clouds).get(chunk.id)
            if kind
            else None
        )
        if cloud is None or len(cloud) == 0:
            QMessageBox.information(
                self, "Clean Floating Points", "Build a point cloud first (Align Photos)."
            )
            return
        preset = self._ask_clean_preset(kind, len(cloud))
        if preset is None:
            return
        self._clean_target = (kind, len(cloud))
        self._run_stage(
            "Clean Floating Points",
            cleaning.find_floating_points,
            (cloud.xyz, preset),
            self._on_floating_found,
            estimate=("clean", cleaning.estimate_seconds(len(cloud))),
        )

    def _ask_clean_preset(self, kind: str, points: int) -> str | None:
        dialog = QDialog(self)
        dialog.setWindowTitle("Clean Floating Points")
        form = QFormLayout(dialog)
        name = "dense cloud" if kind == "dense" else "tie points"
        form.addRow(
            QLabel(
                f"Cleans the <b>{name}</b> ({points:,} points). The points found are shown "
                "in red before anything is deleted, and deleting can be undone."
            )
        )
        level = QComboBox(dialog)
        for preset in cleaning.CLEAN_PRESETS.values():
            level.addItem(preset.name, preset.name)
        level.setCurrentText(cleaning.DEFAULT_CLEAN)
        form.addRow("Strength:", level)
        info = QLabel(dialog)
        info.setWordWrap(True)
        level.currentIndexChanged.connect(
            lambda: info.setText(cleaning.CLEAN_PRESETS[level.currentData()].description)
        )
        info.setText(cleaning.CLEAN_PRESETS[cleaning.DEFAULT_CLEAN].description)
        form.addRow("", info)
        seconds = cleaning.estimate_seconds(points) * stage_factor("clean")
        form.addRow("Estimated time:", QLabel(f"<b>{format_duration(seconds)}</b>"))
        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel, dialog
        )
        buttons.button(QDialogButtonBox.StandardButton.Ok).setText("Find Points")
        buttons.accepted.connect(dialog.accept)
        buttons.rejected.connect(dialog.reject)
        form.addRow(buttons)
        if dialog.exec() != QDialog.DialogCode.Accepted:
            return None
        return str(level.currentData())

    def _on_floating_found(self, result: cleaning.CleanResult) -> None:
        # Ask only once the progress dialog has closed.
        self._after_stage = lambda: self._confirm_clean(result)

    def _confirm_clean(self, result: cleaning.CleanResult) -> None:
        chunk = self.project.active_chunk if self.project else None
        kind = self.viewport.displayed_cloud_kind
        cloud = (
            (self._dense_clouds if kind == "dense" else self._sparse_clouds).get(chunk.id)
            if chunk and kind
            else None
        )
        if (
            cloud is None
            or self._clean_target != (kind, len(cloud))
            or len(result.mask) != len(cloud)
        ):
            return  # the cloud changed meanwhile
        if result.count == 0:
            QMessageBox.information(self, "Clean Floating Points", "No floating points found.")
            return
        shown = self.viewport.highlight_points(result.mask)
        hidden = result.count - shown
        box = QMessageBox(self)
        box.setWindowTitle("Clean Floating Points")
        box.setIcon(QMessageBox.Icon.Question)
        box.setText(
            f"<b>{result.count:,} floating points</b> ({result.count / len(cloud):.1%}) found, shown in red."
        )
        box.setInformativeText(
            f"{result.stray:,} stray points and {result.in_blobs:,} points in {result.blobs:,} small detached "
            "blobs."
            + (f" {hidden:,} of them are outside the region and not drawn." if hidden > 0 else "")
            + "\n\nDelete them? (Edit → Undo brings them back.)"
        )
        delete = box.addButton("Delete", QMessageBox.ButtonRole.DestructiveRole)
        box.addButton("Keep", QMessageBox.ButtonRole.RejectRole)
        box.setModal(False)  # the view stays usable to look at the red points
        box.setWindowModality(Qt.WindowModality.NonModal)

        box.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)

        def done(button) -> None:
            current = (self._dense_clouds if kind == "dense" else self._sparse_clouds).get(chunk.id)
            if box.clickedButton() is delete and current is cloud:
                self._delete_points(np.flatnonzero(result.mask).tolist())
            else:
                self.viewport.highlight_points(None)

        box.buttonClicked.connect(done)
        box.show()

    def _displayed_cloud(self):
        chunk = self.project.active_chunk if self.project else None
        kind = self.viewport.displayed_cloud_kind
        if chunk is None or kind is None:
            return None
        return (self._dense_clouds if kind == "dense" else self._sparse_clouds).get(chunk.id)

    def _drop_stale_segmentation(self, chunk) -> None:
        """Surfaces belong to one exact cloud: after deleting points, undo
        or a new dense cloud they no longer match, so forget them."""
        if self._segmentation is None:
            return
        cloud = self._segmentation[0]
        current = (
            {id(self._dense_clouds.get(chunk.id)), id(self._sparse_clouds.get(chunk.id))}
            if chunk
            else set()
        )
        if id(cloud) not in current:
            self._segmentation = None
            self.picked_surface = None
            self.act_show_surfaces.setChecked(False)
            self.viewport._point_overlay = None

    def _ensure_cloud_view(self) -> object | None:
        if self.viewport.displayed_cloud_kind is None:  # a mesh is shown: use the cloud under it
            for mode in ("dense_cloud", "tie_points"):
                if mode in self._available_display_modes():
                    self._set_display_mode(mode)
                    break
        cloud = self._displayed_cloud()
        if cloud is None or len(cloud) == 0:
            QMessageBox.information(self, "Surfaces", "Build a point cloud first (Align Photos).")
            return None
        return cloud

    def _current_segmentation(self) -> segmentation.Segmentation | None:
        cloud = self._displayed_cloud()
        if self._segmentation is not None and cloud is not None and self._segmentation[0] is cloud:
            return self._segmentation[1]
        return None

    def _detect_surfaces(self) -> None:
        cloud = self._ensure_cloud_view()
        if cloud is None:
            return
        self._segment_target = cloud
        self._run_stage(
            "Detect Surfaces & Vegetation",
            segmentation.detect_surfaces,
            (cloud.xyz, cloud.rgb, self.viewport.up_in_cloud()),
            self._on_surfaces_detected,
            estimate=("surfaces", segmentation.estimate_seconds(len(cloud))),
        )

    def _on_surfaces_detected(self, result: segmentation.Segmentation) -> None:
        cloud, self._segment_target = self._segment_target, None
        if cloud is None or len(result.labels) != len(cloud):
            return
        self._segmentation = (cloud, result)
        if self._pending_pick is None:
            self.act_show_surfaces.setChecked(True)
            self.viewport.set_point_overlay(result.colors())
        walls = sum(s.kind == "wall" for s in result.surfaces)
        self.statusBar().showMessage(
            f"{len(result.surfaces)} surfaces ({walls} walls), {result.vegetation_points:,} vegetation points. "
            "Pick Surface (S) and click one to highlight it.",
            15000,
        )
        pick, self._pending_pick = self._pending_pick, None
        if pick is not None:
            self._after_stage = lambda: self._on_point_picked(pick)

    def _toggle_surface_colours(self, checked: bool) -> None:
        if checked:
            self.act_show_materials.setChecked(False)
            self.precision_panel.colour.setChecked(False)
        result = self._current_segmentation()
        if checked and result is None:
            self.act_show_surfaces.setChecked(False)
            self._detect_surfaces()
            return
        self.viewport.set_point_overlay(result.colors() if checked and result is not None else None)

    def _activate_pick_surface(self) -> None:
        self.viewport.set_tool_mode("pick_surface")
        self.statusBar().showMessage("Pick Surface: click a wall, the ground or a tree.", 8000)

    def _on_point_picked(self, index: int) -> None:
        result = self._current_segmentation()
        if result is None:
            if self._stage_thread is None and self._ensure_cloud_view() is not None:
                self._pending_pick = index
                self._detect_surfaces()
            return
        if not 0 <= index < len(result.labels):
            return
        label = int(result.labels[index])
        if label == segmentation.UNLABELLED:
            self.viewport.highlight_points(None)
            self.picked_surface = None
            self.statusBar().showMessage("No flat surface here — try another spot.", 6000)
            return
        mask = result.labels == label
        self.viewport.highlight_points(mask, self._PICK_COLOR)
        self.picked_surface = (result, label)
        if label == segmentation.VEGETATION:
            text = f"Vegetation: {int(mask.sum()):,} points (Delete removes them)"
        else:
            surface = result.surfaces[label]
            up = self.viewport.up_in_cloud()
            tilt = np.degrees(
                np.arccos(min(abs(float(surface.normal @ up)) / np.linalg.norm(up), 1.0))
            )
            text = (
                f"{surface.label}: {surface.points:,} points, ~{self.project.active_chunk.area_text(surface.area)} "
                f"(tilt {tilt:.0f}° from horizontal)"
            )
        self.properties_panel.clear()
        self.statusBar().showMessage(text)

    def _refine_surface(self) -> None:
        chunk = self.project.active_chunk if self.project else None
        if chunk is None:
            return
        title = "Refine Picked Surface"
        dense = self._dense_clouds.get(chunk.id)
        if dense is None or chunk.dense_cloud_status != ReconstructionStatus.BUILT:
            QMessageBox.information(
                self, title, "Build the dense cloud first: the refined area replaces part of it."
            )
            return
        picked = self.picked_surface
        result = self._current_segmentation()
        if (
            picked is None
            or result is None
            or picked[0] is not result
            or self._segmentation[0] is not dense
        ):
            if self.viewport.displayed_cloud_kind != "dense":
                self._set_display_mode("dense_cloud")
            self.act_pick_surface.trigger()
            QMessageBox.information(
                self,
                title,
                "Pick the surface to refine first: Pick Surface (S), then click a wall or roof.",
            )
            return
        seg, label = picked
        if label < 0:
            QMessageBox.information(
                self, title, "Pick a wall, roof or the ground — vegetation can't be refined."
            )
            return
        if not chunk.sparse_model_dir or not chunk.alignment_image_dir or not mvs.is_available():
            QMessageBox.information(self, title, "Needs the alignment and a CUDA-enabled pycolmap.")
            return
        surface = seg.surfaces[label]
        box = refine.box_for_surface(dense.xyz[seg.labels == label], surface.normal, seg.spacing)
        try:
            plan = refine.plan_refinement(Path(chunk.sparse_model_dir), box)
        except Exception as exc:  # noqa: BLE001 — a damaged model: say so
            QMessageBox.warning(self, title, f"Could not read the alignment: {exc}")
            return
        if len(plan.views) < 2:
            QMessageBox.information(
                self, title, "Too few photos see this surface well enough to refine it."
            )
            return
        options = self._ask_refine_options(chunk, surface, box, dense, plan)
        if options is None:
            return
        views, flatten, use_originals, detail = options
        names = [v.name for v in plan.views[:views]]
        originals = self._original_photos(chunk) if use_originals else None
        longest = self._refine_longest_side(chunk, bool(originals))
        max_image_size = -1 if detail >= 1.0 or not longest else int(longest * detail)
        pixel_scale = (self._original_pixel_scale(chunk) if originals else 1.0) * detail**2
        work = Path(chunk.dense_dir or self.project.processing_dir) / self._version_name("refine")
        self._refine_label = surface.label
        self._run_stage(
            f"Refine {surface.label}",
            refine.refine_area,
            (
                dense,
                box,
                Path(chunk.sparse_model_dir),
                Path(chunk.alignment_image_dir),
                work,
                names,
                refine.RefinePlan.neighbours_for(views),
                seg.spacing,
            ),
            self._on_surface_refined,
            kwargs={"flatten": flatten, "originals": originals, "max_image_size": max_image_size},
            estimate=("refine", plan.estimate_seconds(views, pixel_scale)),
        )

    @staticmethod
    def _original_photos(chunk) -> dict[str, Path] | None:
        """Model image name -> original photo, when the alignment used a
        reduced copy (None when it already used the originals)."""
        photo_set = chunk.photo_sets.get(chunk.alignment_photo_set)
        if photo_set is None or photo_set.max_size <= 0:
            return None
        return {
            name: chunk.images[image_id].path
            for image_id, name in photo_set.files.items()
            if image_id in chunk.images
        }

    @staticmethod
    def _original_pixel_scale(chunk) -> float:
        photo_set = chunk.photo_sets.get(chunk.alignment_photo_set)
        width, height = estimates.typical_size(chunk)
        if photo_set is None or photo_set.max_size <= 0 or max(width, height) <= photo_set.max_size:
            return 1.0
        return (max(width, height) / photo_set.max_size) ** 2

    @staticmethod
    def _refine_longest_side(chunk, originals: bool) -> int:
        width, height = estimates.typical_size(chunk)
        photo_set = chunk.photo_sets.get(chunk.alignment_photo_set)
        if not originals and photo_set is not None and photo_set.max_size > 0:
            return min(photo_set.max_size, max(width, height))
        return max(width, height)

    def _ask_refine_options(
        self, chunk, surface, box, dense, plan
    ) -> tuple[int, float, bool, float] | None:
        dialog = QDialog(self)
        dialog.setWindowTitle(f"Refine {surface.label}")
        form = QFormLayout(dialog)
        inside = int(box.contains(dense.xyz).sum())
        size = 2 * box.half
        intro = QLabel(
            f"Rebuilds <b>{surface.label}</b> ({chunk.length_text(size[0])} × {chunk.length_text(size[1])}, "
            f"{inside:,} points now) in "
            "high detail from the photos that see it best, each cropped to the area. The points in the "
            "area are replaced; Undo brings the old ones back."
        )
        intro.setWordWrap(True)
        form.addRow(intro)
        photo_set = chunk.photo_sets.get(chunk.alignment_photo_set)
        source = QComboBox(dialog)
        scale = self._original_pixel_scale(chunk)
        if photo_set is not None and photo_set.max_size > 0:
            width, height = estimates.typical_size(chunk)
            source.addItem(f"Original photos ({max(width, height)} px) — most detail", True)
            source.addItem(f"Aligned copy ({photo_set.label}) — faster", False)
        else:
            source.addItem("Original photos", False)
            source.setEnabled(False)
        form.addRow("Photo source:", source)
        detail_box = QComboBox(dialog)
        detail_box.addItem("Half resolution — fewer holes on plain walls (recommended)", 0.5)
        detail_box.addItem("Full resolution — finest detail, ~2.5x slower, more gaps", 1.0)
        form.addRow("Detail:", detail_box)
        views = QSpinBox(dialog)
        views.setRange(2, len(plan.views))
        views.setValue(min(refine.DEFAULT_VIEWS, len(plan.views)))
        form.addRow("Photos:", views)
        detail = QLabel(dialog)
        form.addRow("", detail)
        flatten = QComboBox(dialog)
        flatten.addItem("Off — keep every bump", 0.0)
        flatten.addItem("Light — less noise on flat parts", 0.5)
        flatten.addItem("Strong — flat wall", 0.85)
        flatten.setToolTip(
            "Pulls points lying close to the surface's plane part of the way onto it. "
            "Real relief (windows, cornices) farther from the plane is left alone."
        )
        form.addRow("Flatten onto plane:", flatten)
        estimate_label = QLabel(dialog)
        form.addRow("Estimated time:", estimate_label)

        def update() -> None:
            n = views.value()
            chosen = plan.views[:n]
            factor = (scale if source.currentData() else 1.0) * float(detail_box.currentData()) ** 2
            mp = sum(v.crop_megapixels for v in chosen) / max(n, 1) * factor
            detail.setText(
                f"best {n} of {plan.candidates} photos that see it; ~{mp:.1f} MP crop each; "
                f"{refine.RefinePlan.neighbours_for(n)} neighbour photos"
            )
            seconds = plan.estimate_seconds(n, factor) * stage_factor("refine")
            estimate_label.setText(f"<b>{format_duration(seconds)}</b>")

        views.valueChanged.connect(update)
        source.currentIndexChanged.connect(update)
        detail_box.currentIndexChanged.connect(update)
        update()
        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel, dialog
        )
        buttons.button(QDialogButtonBox.StandardButton.Ok).setText("Refine")
        buttons.accepted.connect(dialog.accept)
        buttons.rejected.connect(dialog.reject)
        form.addRow(buttons)
        if dialog.exec() != QDialog.DialogCode.Accepted:
            return None
        return (
            views.value(),
            float(flatten.currentData()),
            bool(source.currentData()),
            float(detail_box.currentData()),
        )

    def _on_surface_refined(self, result: refine.RefineResult) -> None:
        chunk = self.project.active_chunk if self.project else None
        if chunk is None:
            return
        path = result.work_dir.parent / f"{result.work_dir.name}.ply"
        try:
            mvs.write_ply_points(result.cloud, path)
        except OSError as exc:
            QMessageBox.warning(self, "Refine", f"Could not save the refined cloud: {exc}")
            return
        chunk.dense_cloud_path = str(path)
        chunk.dense_point_count = len(result.cloud)
        self._result_cache[("dense", str(path))] = result.cloud
        self.project.mark_dirty()
        self._commit(f"Refine {self._refine_label}")
        self._refresh_all()
        # Show what changed: the new points (the tail of the merged cloud) in cyan.
        new_points = np.zeros(len(result.cloud), dtype=bool)
        new_points[len(result.cloud) - result.added :] = True
        self.viewport.highlight_points(new_points, self._REFINED_COLOR)
        self.statusBar().showMessage(
            f"{self._refine_label} refined: {result.removed:,} points replaced by {result.added:,} "
            f"({result.added / max(result.removed, 1):.1f}x) from {result.views} photos — new points in cyan "
            "(Esc clears it; Ctrl+Z / Ctrl+Y compare before and after). "
            "Save the project to keep it.",
            30000,
        )

    def _select_vegetation(self) -> None:
        result = self._current_segmentation()
        if result is None:
            QMessageBox.information(
                self, "Select Vegetation", "Run Detect Surfaces & Vegetation first."
            )
            return
        mask = result.labels == segmentation.VEGETATION
        shown = self.viewport.highlight_points(mask)
        self.statusBar().showMessage(
            f"{int(mask.sum()):,} vegetation points selected ({shown:,} drawn) — Delete removes them.",
            10000,
        )
