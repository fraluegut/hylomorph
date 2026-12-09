"""The precision map: analysis, zones, colours and selecting the imprecise."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QApplication, QMessageBox

from hylomorph.core.chunk import ReconstructionStatus
from hylomorph.engines.colmap import mvs
from hylomorph.reconstruction import precision
from hylomorph.ui.window.base import WindowPart


class PrecisionMixin(WindowPart):
    """Part of MainWindow. The precision map: analysis, zones, colours and selecting the imprecise."""

    def _analyse_precision(self) -> None:
        chunk = self.project.active_chunk if self.project else None
        if chunk is None:
            return
        dense = self._dense_clouds.get(chunk.id)
        if dense is None or not chunk.sparse_model_dir:
            self._notice("Analyse Precision", "Build the dense cloud first.")
            return
        preset = mvs.QUALITY_PRESETS.get(chunk.dense_quality or "")
        matching = preset.max_image_size if preset is not None else None
        self._run_stage(
            "Analyse Precision",
            precision.analyse,
            (dense.xyz, Path(chunk.sparse_model_dir), chunk.dense_cloud_path or "", matching),
            self._on_precision_analysed,
            step=("Analyse Precision", None, {"matching_size": matching}),
            estimate=(
                "precision",
                precision.estimate_seconds(len(dense), chunk.camera_count_aligned),
            ),
        )

    def _on_precision_analysed(self, result: precision.PrecisionMap) -> None:
        chunk = self.project.active_chunk if self.project else None
        if chunk is None or not chunk.dense_cloud_path:
            return
        path = Path(chunk.dense_cloud_path).parent / f"{self._version_name('precision')}.npz"
        result.save(path)
        chunk.precision_path = str(path)
        self._precision = (str(path), result)
        self._precision_vertex_cache = None
        self._commit("Analyse Precision")
        self.precision_panel.colour.setChecked(True)
        self._refresh_all()
        self.bottom_tabs.setCurrentWidget(self.precision_panel)

    def _sync_precision(self, chunk) -> None:
        """Load the chunk's precision map; drop it when it belongs to
        another cloud (points deleted, refined, a new dense cloud)."""
        path = chunk.precision_path if chunk is not None else None
        if not path:
            self._precision = None
        elif self._precision is None or self._precision[0] != path:
            try:
                self._precision = (path, precision.PrecisionMap.load(Path(path)))
            except (OSError, KeyError, ValueError):
                self._precision = None
            self._precision_vertex_cache = None
        self._update_precision_view()

    def _current_precision(self) -> precision.PrecisionMap | None:
        chunk = self.project.active_chunk if self.project else None
        dense = self._dense_clouds.get(chunk.id) if chunk is not None else None
        if self._precision is None or dense is None:
            return None
        map_ = self._precision[1]
        if len(map_) != len(dense) or (
            map_.cloud_path and map_.cloud_path != chunk.dense_cloud_path
        ):
            return None
        return map_

    def _precision_unit(self, measure: str) -> tuple[str, float]:
        """(unit label, factor from cloud units) for showing a measure."""
        kind = precision.MEASURES[measure][1]
        chunk = self.project.active_chunk if self.project else None
        if kind == "length":
            if chunk is not None and chunk.metres_per_unit:
                return "mm", chunk.metres_per_unit * 1000
            return "units", 1.0
        return ("photos", 1.0) if kind == "count" else ("°", 1.0)

    def _precision_values(self, measure: str) -> tuple[np.ndarray, str] | None:
        """Values of a measure for what is on screen: per cloud point, or
        per model vertex when a model is shown."""
        map_ = self._current_precision()
        if map_ is None:
            return None
        chunk = self.project.active_chunk
        on_model = (
            self.viewport.displayed_cloud_kind is None
            and chunk.mesh_path
            and chunk.mesh_status == ReconstructionStatus.BUILT
        )
        if not on_model:
            if measure == "model_distance":
                return None
            return map_.values(measure), "cloud"
        key = (chunk.mesh_path, measure, id(map_))
        if self._precision_vertex_cache is None or self._precision_vertex_cache[0] != key:
            mesh = self.viewport._load_mesh(chunk.mesh_path)
            if mesh is None:
                return None
            dense = self._dense_clouds[chunk.id]
            values = precision.vertex_values(map_, dense.xyz, mesh[0], measure)
            self._precision_vertex_cache = (key, values)
        return self._precision_vertex_cache[1], "model"

    def _zones(self):
        """The active chunk's zone map (architecture zones and what each
        needs), or None without a precision analysis."""
        from hylomorph.reconstruction import elements, zones

        map_ = self._current_precision()
        chunk = self.project.active_chunk if self.project else None
        if map_ is None or chunk is None:
            return None
        has_elements = (
            bool(chunk.elements_path)
            and chunk.elements_cloud_path == chunk.dense_cloud_path
            and Path(chunk.elements_path).is_file()
        )
        key = (id(map_), self._zone_target, chunk.elements_path if has_elements else None)
        if self._zones_cache is not None and self._zones_cache[0] == key:
            return self._zones_cache[1]
        QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        try:
            dense = self._dense_clouds[chunk.id]
            frame = self._map_frame(chunk)
            linear = np.asarray(frame.linear, np.float64)
            scale = abs(np.linalg.det(linear)) ** (1 / 3)
            xyz = frame.to_plane(np.asarray(dense.xyz, np.float64))
            normals = None
            if dense.normals is not None:
                normals = np.asarray(dense.normals, np.float64) @ linear.T
                normals /= np.maximum(np.linalg.norm(normals, axis=1), 1e-12)[:, None]
            scaled = precision.PrecisionMap(
                map_.views,
                map_.gsd * scale,
                map_.gsd_best * scale,
                map_.angle,
                map_.noise * scale,
                map_.precision * scale,
                map_.sigma_px,
            )
            labels = None
            if has_elements:
                labels = elements.SectionStyler(
                    elements.ElementMap.load(Path(chunk.elements_path))
                ).labels_at(xyz)
            metres = frame.units == "m"
            target = None if self._zone_target is None else self._zone_target
            zmap = zones.for_cloud(
                xyz,
                normals,
                dense.rgb,
                scaled,
                metres,
                target,
                self._full_resolution_gain(chunk),
                labels,
            )
            self._zone_target = zmap.target
            key = (id(map_), self._zone_target, chunk.elements_path if has_elements else None)
            self._zones_cache = (key, zmap, "m" if metres else "units")
        finally:
            QApplication.restoreOverrideCursor()
        return zmap

    def _full_resolution_gain(self, chunk) -> float:
        """How much finer full-resolution matching is than the dense
        cloud's: aligned photo size over the matching size."""
        preset = mvs.QUALITY_PRESETS.get(chunk.dense_quality or "")
        if preset is None or preset.max_image_size <= 0 or not chunk.sparse_model_dir:
            return 1.0
        try:
            import pycolmap

            cameras = pycolmap.Reconstruction(chunk.sparse_model_dir).cameras.values()
            longest = max(max(c.width, c.height) for c in cameras)
        except Exception:  # noqa: BLE001 - no model on disk
            return 1.0
        return max(longest / preset.max_image_size, 1.0)

    def _update_zones_view(self) -> None:
        from hylomorph.reconstruction import zones

        zmap = self._zones()
        panel = self.precision_panel
        if zmap is None:
            panel.set_data(None)
            return
        units = self._zones_cache[2]
        factor, unit = (1000.0, "mm") if units == "m" else (1.0, "units")
        areas = zmap.areas()
        arch = sum(v for k, v in areas.items() if k != "ignored") or 1.0
        rows = []
        for k in zones.STATES:
            if areas[k] <= 0:
                continue
            share = areas[k] / (arch if k != "ignored" else sum(areas.values()))
            area = f"{areas[k]:,.0f} m²" if units == "m" else f"{areas[k]:.3g} units²"
            rows.append((f"{zones.STATE_LABELS[k]} ({area})", share, zones.STATE_COLOURS[k]))
        refine = areas["refine"] / arch
        photos = (areas["photos"] + areas["unseen"]) / arch
        gain = self._full_resolution_gain(self.project.active_chunk)
        panel.set_data(
            f"<b>Architecture zones</b> ({zmap.size * factor / 1000 if units == 'm' else zmap.size:.3g} "
            f"{'m' if units == 'm' else 'units'} cubes): target ±{zmap.target * factor:.3g} {unit}. "
            f"{100 * (1 - refine - photos):.0f}% within it; {100 * refine:.0f}% would reach it matched at full "
            f"resolution ({gain:.1f}× finer pixel; <i>Select To Refine</i> shows them); "
            f"{100 * photos:.0f}% need more photos (closer, or from other sides). Vegetation and open ground "
            "are left out (shares of the architecture; 'not architecture' of all).",
            rows,
        )
        panel.threshold.setDecimals(0 if unit == "mm" else 4)
        panel.set_threshold_unit(
            f"{unit} target", round(zmap.target * factor, 0 if unit == "mm" else 4)
        )
        if panel.colour.isChecked():
            self._apply_precision_colours()

    def _zone_target_changed(self, value: float) -> None:
        if self.precision_panel.current_measure() != "zones" or self._zones_cache is None:
            return
        factor = 1000.0 if self._zones_cache[2] == "m" else 1.0
        if value > 0:
            self._zone_target = value / factor
            self._update_zones_view()

    def _update_precision_view(self) -> None:
        measure = self.precision_panel.current_measure()
        self.precision_panel.select_button.setText(
            "Select To Refine" if measure == "zones" else "Select Worse"
        )
        chunk = self.project.active_chunk if self.project else None
        if measure == "zones" and self._current_precision() is not None:
            self._update_zones_view()
            return
        if chunk is not None and chunk.precision_path and self._current_precision() is None:
            self.precision_panel.set_data(None)
            self.precision_panel.summary.setText(
                "The cloud changed since the last analysis (points deleted, refined or rebuilt): "
                "Analyse Precision again."
            )
            return
        got = self._precision_values(measure)
        map_ = self._current_precision()
        if got is None or map_ is None:
            self.precision_panel.set_data(None)
            if map_ is not None and measure == "model_distance":
                self.precision_panel.set_data(
                    "Distance to the cloud is measured on a model: show the model "
                    "(Solid) to see it.",
                    [],
                )
            return
        values, where = got
        unit, factor = self._precision_unit(measure)
        metres = chunk.metres_per_unit if precision.MEASURES[measure][1] == "length" else None
        rows = precision.bands(measure, values, metres)
        finite = values[np.isfinite(values)]
        median = float(np.median(finite)) * factor if len(finite) else float("nan")
        label = precision.MEASURES[measure][0]
        note = {
            "precision": f"From pixel size, view angles and photos per point; σ = {map_.sigma_px:.2f} px "
            "(alignment reprojection error, at least 0.5 px).",
            "views": "Like Metashape's confidence: photos that see the point unhidden.",
            "gsd": "Size of one pixel of the dense matching on the surface (smaller is better).",
            "angle": "Spread of the viewing rays: small spread means poor depth.",
            "noise": "Scatter about the local plane: real noise on smooth surfaces; includes roughness "
            "on gravel or foliage.",
            "model_distance": "Model surface far from any measured point was invented (filled holes, "
            "extrapolation).",
        }[measure]
        self.precision_panel.set_data(
            f"<b>{label}</b> on the {where}: median {median:.3g} {unit}. {note}", rows
        )
        if precision.MEASURES[measure][1] == "length":
            p90 = float(np.percentile(finite, 90)) * factor if len(finite) else 1.0
            self.precision_panel.threshold.setDecimals(1 if unit == "mm" else 4)
            self.precision_panel.set_threshold_unit(unit, round(p90, 1 if unit == "mm" else 4))
        elif measure == "views":
            self.precision_panel.threshold.setDecimals(0)
            self.precision_panel.set_threshold_unit("photos or fewer", 3)
        else:
            self.precision_panel.threshold.setDecimals(0)
            self.precision_panel.set_threshold_unit("° or less", 10)
        if self.precision_panel.colour.isChecked():
            self._apply_precision_colours()

    def _apply_precision_colours(self) -> None:
        measure = self.precision_panel.current_measure()
        if measure == "zones":
            zmap = self._zones()
            if zmap is None:
                return
            rgba = zmap.colours()
            chunk = self.project.active_chunk
            on_model = (
                self.viewport.displayed_cloud_kind is None
                and chunk.mesh_path
                and chunk.mesh_status == ReconstructionStatus.BUILT
            )
            if not on_model:
                self.viewport.set_point_overlay(rgba)
                return
            mesh = self.viewport._load_mesh(chunk.mesh_path)
            if mesh is not None:
                from scipy.spatial import cKDTree

                _, nearest = cKDTree(np.asarray(self._dense_clouds[chunk.id].xyz)).query(
                    mesh[0], k=1, workers=-1
                )
                self.viewport.set_mesh_colors(rgba[nearest, :3])
            return
        got = self._precision_values(measure)
        if got is None:
            return
        values, where = got
        map_ = self._current_precision()
        if where == "cloud":
            unseen = map_.views == 0
            self.viewport.set_point_overlay(precision.colors(measure, values, unseen=unseen))
        else:
            self.viewport.set_mesh_colors(precision.colors(measure, values)[:, :3])

    def _toggle_precision_colours(self, checked: bool) -> None:
        if not checked:
            self.viewport.set_point_overlay(None)
            self.viewport.set_mesh_colors(None)
            if self.act_show_detail.isChecked():
                self._toggle_detail_colours(True)
            return
        self.act_show_materials.setChecked(False)
        self.act_show_surfaces.setChecked(False)
        self.act_show_detail.setChecked(False)
        self._apply_precision_colours()

    def _select_imprecise(self, threshold: float) -> None:
        map_ = self._current_precision()
        if map_ is None:
            return
        measure = self.precision_panel.current_measure()
        if measure == "model_distance":
            QMessageBox.information(
                self, "Select Worse", "Selection works on the cloud: pick another measure."
            )
            return
        if measure == "zones":
            zmap = self._zones()
            if zmap is None or self._ensure_cloud_view() is None:
                return
            chosen = np.zeros(len(zmap.count), bool)
            chosen[zmap.worst(0.8)] = True
            mask = chosen[zmap.point_zone]
            shown = self.viewport.highlight_points(mask, (1.0, 0.1, 0.9, 1.0))
            area = float(zmap.area[chosen].sum())
            self.statusBar().showMessage(
                f"{int(chosen.sum()):,} zones to refine ({area:,.0f} of "
                f"{zmap.areas()['refine']:,.0f} to refine, the 80% that gains most; {shown:,} points on "
                "screen). Refine Picked Surface (S on one of them) rebuilds a surface at full detail.",
                15000,
            )
            return
        if self._ensure_cloud_view() is None:
            return
        unit, factor = self._precision_unit(measure)
        values = map_.values(measure) * factor
        better_high = precision.MEASURES[measure][2]
        mask = values <= threshold if better_high else ~(values <= threshold)
        shown = self.viewport.highlight_points(mask, (1.0, 0.1, 0.9, 1.0))
        self.statusBar().showMessage(
            f"{int(mask.sum()):,} points worse than {threshold:g} {unit} ({shown:,} on screen). "
            "Delete removes them; Refine Picked Surface rebuilds a zone at full detail.",
            10000,
        )
