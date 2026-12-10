"""DEM and orthomosaic builds, point and tile exports, the accuracy report."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QApplication,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QFormLayout,
    QLabel,
    QMessageBox,
)

from hylomorph.core.chunk import ReconstructionStatus
from hylomorph.reconstruction import mapping
from hylomorph.ui import maps
from hylomorph.ui.file_dialogs import pick_folder
from hylomorph.ui.window.base import WindowPart
from hylomorph.ui.window.shared import logger


class ExportsMixin(WindowPart):
    """Part of MainWindow. DEM and orthomosaic builds, point and tile exports, the accuracy report."""

    @staticmethod
    def _map_dir(chunk, kind: str) -> Path | None:
        path = (
            (chunk.dem_path if kind == "dem" else chunk.ortho_path) if chunk is not None else None
        )
        name = "dem.json" if kind == "dem" else "ortho.json"
        return Path(path) if path and (Path(path) / name).is_file() else None

    def _map_frame(self, chunk) -> mapping.MapFrame:
        return mapping.map_frame(
            chunk, self._camera_poses.get(chunk.id), self.viewport.display_transform()
        )

    def _build_dem(self) -> None:
        chunk = self.project.active_chunk if self.project else None
        if chunk is None:
            return
        dense = self._dense_clouds.get(chunk.id)
        has_mesh = chunk.mesh_status == ReconstructionStatus.BUILT and bool(chunk.mesh_path)
        if dense is None and not has_mesh:
            self._notice("Build DEM", "Build the dense cloud (or a model) first.")
            return
        frame = self._map_frame(chunk)
        corners = self.viewport.region_corners_in_cloud()
        preset = self._preset("Build DEM")
        if preset is not None and preset.source == "Mesh" and not has_mesh:
            preset.source = "Dense cloud"
        if preset is not None and preset.source == "Dense cloud" and dense is None:
            preset.source = "Mesh"
        answer = (
            (preset, False)
            if preset is not None
            else maps.ask_dem_settings(
                self,
                frame,
                dense is not None,
                has_mesh,
                corners is not None,
                len(dense) if dense is not None else 0,
            )
        )
        if answer is None:
            return
        settings, in_region = answer
        if in_region and corners is not None:
            xy = frame.to_plane(corners)[:, :2]
            settings.bounds = (*xy.min(axis=0), *xy.max(axis=0))
        out_dir = self.project.processing_dir / "maps" / chunk.id / self._version_name("dem")
        xyz = dense.xyz if dense is not None and settings.source == "Dense cloud" else None
        self._run_stage(
            "Build DEM",
            mapping.build_dem,
            (xyz, Path(chunk.mesh_path) if has_mesh else None, frame, out_dir, settings),
            self._on_dem_built,
            step=("Build DEM", settings, {"units": frame.units, "coordinates": frame.crs_name}),
            estimate=(
                "dem",
                mapping.dem_estimate_seconds(len(dense) if dense is not None else 1_000_000),
            ),
            isolated=True,
        )

    def _on_dem_built(self, result: mapping.DemResult) -> None:
        chunk = self.project.active_chunk if self.project else None
        if chunk is None:
            return
        chunk.dem_path = str(result.out_dir)
        self._commit("Build DEM")
        self._update_action_states()
        info = result.info
        units = mapping.MapFrame.from_json(info.frame).units
        self.statusBar().showMessage(
            f"DEM: {info.width:,} × {info.height:,} at {info.resolution:g} {units}/pixel, heights "
            f"{info.zmin:.2f}–{info.zmax:.2f} {units}",
            15000,
        )
        if self._batch is None:
            self._show_map()

    def _build_orthomosaic(self) -> None:
        chunk = self.project.active_chunk if self.project else None
        if (
            chunk is None
            or not chunk.sparse_model_dir
            or chunk.sparse_cloud_status != ReconstructionStatus.BUILT
        ):
            self._notice("Build Orthomosaic", "Align the photos first.")
            return
        dem_dir = self._map_dir(chunk, "dem")
        info = mapping.load_dem(dem_dir)[1] if dem_dir is not None else None
        has_mesh = chunk.mesh_status == ReconstructionStatus.BUILT and bool(chunk.mesh_path)
        has_masks = bool(chunk.masks_dir) and chunk.masks_enabled
        dense = self._dense_clouds.get(chunk.id)
        sparse = self._sparse_clouds.get(chunk.id)
        corners = self.viewport.region_corners_in_cloud()
        has_materials = self._mat_sites is not None and self._mat_map is not None
        frame = self._map_frame(chunk)
        settings = self._preset("Build Orthomosaic")
        if settings is not None:
            # A batch asks for a surface that may not exist: the next best.
            top = settings.view == "Top" and settings.view_axes is None
            available = [
                s
                for s, ok in (
                    ("DEM", info is not None and top),
                    ("Mesh", has_mesh),
                    ("Dense cloud", dense is not None),
                    ("Plane", top),
                )
                if ok
            ]
            if not available:
                self._notice("Build Orthomosaic", "A side view needs the model or the dense cloud.")
                return
            if settings.surface not in available:
                settings.surface = available[0]
            settings.materials = settings.materials and has_materials
            settings.region = settings.region and corners is not None
        else:
            current = self._current_view_axes(frame)
            settings = maps.ask_ortho_settings(
                self,
                frame,
                info,
                has_mesh,
                has_masks,
                has_dense=dense is not None,
                has_region=corners is not None,
                has_materials=has_materials,
                current_axes=current,
                estimate=self._ortho_estimator(chunk, frame, info, dense, sparse, corners),
            )
        if settings is None:
            return
        name = settings.name or f"Orthomosaic {mapping.view_title(settings.view)}"
        settings.name = name
        out_dir = self._ortho_folder(chunk, name)
        try:
            estimate = self._ortho_estimator(chunk, frame, info, dense, sparse, corners)(
                settings
            ).seconds
        except (ValueError, np.linalg.LinAlgError):
            estimate = mapping.ortho_estimate_seconds(100.0, chunk.camera_count_aligned)
        self._run_stage(
            "Build Orthomosaic",
            mapping.orthomosaic,
            (chunk, Path(chunk.sparse_model_dir), out_dir, settings),
            self._on_ortho_built,
            step=(
                "Build Orthomosaic",
                settings,
                {"units": frame.units, "coordinates": frame.crs_name},
            ),
            kwargs={
                "dem_dir": dem_dir,
                "frame": frame,
                "mesh_path": Path(chunk.mesh_path) if has_mesh else None,
                # Only what the chosen surface uses: the stage runs in its
                # own process and every array given is copied there.
                "tie_points": sparse.xyz
                if sparse is not None and settings.surface == "Plane"
                else None,
                "dense_points": dense.xyz
                if dense is not None and settings.surface == "Dense cloud"
                else None,
                "region": corners,
                "materials": (self._mat_sites, self._mat_map)
                if settings.materials and has_materials
                else None,
            },
            estimate=("ortho", estimate),
            isolated=True,
        )

    def _export_points(self) -> None:
        chunk = self.project.active_chunk if self.project else None
        if chunk is None:
            return
        from hylomorph.reconstruction import standard_export

        sources = [
            name
            for name, store in (
                ("Dense cloud", self._dense_clouds),
                ("Tie points", self._sparse_clouds),
            )
            if chunk.id in store
        ]
        if not sources:
            return
        frame = self._map_frame(chunk)
        dialog = QDialog(self)
        dialog.setWindowTitle("Export Points")
        form = QFormLayout(dialog)
        source = QComboBox()
        source.addItems(sources)
        form.addRow("Points", source)
        fmt = QComboBox()
        fmt.addItems(standard_export.POINT_FORMATS)
        form.addRow("Format", fmt)
        crs = frame.crs_name + (f" (EPSG:{frame.epsg})" if frame.epsg else "")
        form.addRow("Coordinates", QLabel(crs if frame.units == "m" else f"{crs}, no real size"))
        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel
        )
        buttons.accepted.connect(dialog.accept)
        buttons.rejected.connect(dialog.reject)
        form.addRow(buttons)
        if not dialog.exec():
            return
        folder = pick_folder(self, "Export points to folder")
        if folder is None:
            return
        cloud = (
            self._dense_clouds if source.currentText() == "Dense cloud" else self._sparse_clouds
        )[chunk.id]
        kind = "dense" if source.currentText() == "Dense cloud" else "tie_points"
        path = folder / f"{chunk.name}_{kind}{standard_export.SUFFIX[fmt.currentText()]}"
        self._run_stage(
            "Export Points",
            standard_export.export_points,
            (cloud.xyz, cloud.rgb, cloud.normals, frame, path, fmt.currentText()),
            lambda written: self.statusBar().showMessage(f"Exported {written}", 20000),
        )

    def _export_tiles(self) -> None:
        chunk = self.project.active_chunk if self.project else None
        if chunk is None or not chunk.texture_dir:
            return
        from hylomorph.reconstruction import standard_export

        folder = pick_folder(self, "Export 3D Tiles to folder")
        if folder is None:
            return
        out = folder / f"{chunk.name}_3dtiles"
        if out.exists() and any(out.iterdir()):
            answer = QMessageBox.question(
                self, "Export Tiled Model", f"{out} is not empty. Write into it anyway?"
            )
            if answer != QMessageBox.StandardButton.Yes:
                return
        self._run_stage(
            "Export Tiled Model",
            standard_export.export_tiles,
            (Path(chunk.texture_dir), self._map_frame(chunk), None, out),
            self._on_tiles_exported,
        )

    def _on_tiles_exported(self, result) -> None:
        where = "georeferenced" if result.georeferenced else "local coordinates (no map system)"
        logger.info(
            "3D Tiles: %d tiles, %d levels, %d faces, %s, in %s",
            result.tiles,
            result.depth + 1,
            result.faces,
            where,
            result.folder,
        )
        self.statusBar().showMessage(
            f"3D Tiles written to {result.folder} ({result.tiles} tiles, {where})", 20000
        )

    def _export_report(self) -> None:
        chunk = self.project.active_chunk if self.project else None
        model = self._gcp_model(chunk)
        if chunk is None or model is None:
            return
        folder = pick_folder(self, "Save the accuracy report in folder")
        if folder is None:
            return
        from hylomorph.core import accuracy
        from hylomorph.ui import accuracy_report

        path = folder / f"{chunk.name}_report.pdf"
        QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        try:
            data = accuracy.gather(self.project.name, chunk, model, self._map_frame(chunk))
            accuracy_report.write_pdf(data, path, f"{chunk.name} — Accuracy Report")
        except (OSError, ValueError, RuntimeError) as exc:
            QMessageBox.warning(self, "Accuracy Report", f"Could not write the report: {exc}")
            return
        finally:
            QApplication.restoreOverrideCursor()
        logger.info("Accuracy report written to %s", path)
        self.statusBar().showMessage(f"Report saved: {path}", 20000)
