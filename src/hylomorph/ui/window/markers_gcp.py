"""Ground control points and checkpoints: markers, camera optimisation, errors."""

from __future__ import annotations

from pathlib import Path
from uuid import uuid4

import numpy as np
from PySide6.QtCore import QSettings
from PySide6.QtWidgets import QFileDialog, QMessageBox

from hylomorph.core import gcp
from hylomorph.core.chunk import ReconstructionStatus
from hylomorph.reconstruction import mapping
from hylomorph.ui import markers as markers_ui
from hylomorph.ui.file_dialogs import pick_file, pick_folder
from hylomorph.ui.window.base import WindowPart
from hylomorph.ui.window.shared import logger


class MarkersMixin(WindowPart):
    """Part of MainWindow. Ground control points and checkpoints: markers, camera optimisation, errors."""

    def _gcp_chunk(self):
        return self.project.active_chunk if self.project else None

    @staticmethod
    def _gcp_model(chunk) -> str | None:
        if (
            chunk is None
            or not chunk.sparse_model_dir
            or chunk.sparse_cloud_status != ReconstructionStatus.BUILT
        ):
            return None
        return chunk.sparse_model_dir

    def _gcp_cameras(self, chunk) -> gcp.Cameras | None:
        model = self._gcp_model(chunk)
        if model is None:
            return None
        if self._gcp_cameras_cache is None or self._gcp_cameras_cache[0] != model:
            self._gcp_cameras_cache = (model, gcp.Cameras(chunk, model))
        return self._gcp_cameras_cache[1]

    def _markers(self, chunk) -> list[gcp.Marker]:
        return [gcp.Marker.from_json(m) for m in chunk.markers] if chunk is not None else []

    def _sync_markers(self) -> None:
        """Table from the chunk; errors from its fit (recomputed when the
        fit belongs to another alignment or the markers changed)."""
        chunk = self._gcp_chunk()
        markers = self._markers(chunk)
        fit = None
        if (
            chunk is not None
            and chunk.gcp_fit
            and chunk.gcp_fit.get("model_dir") == chunk.sparse_model_dir
        ):
            fit = gcp.GcpFit.from_json(chunk.gcp_fit)
            self._gcp_results = {r["id"]: gcp.MarkerResult(**r) for r in fit.results}
        else:
            self._gcp_results = {}
        crs = (
            gcp.crs_label((chunk.marker_crs or {}).get("epsg"))
            if chunk is not None and chunk.markers
            else ""
        )
        note = ""
        if chunk is not None and chunk.gcp_fit and fit is None and self._gcp_model(chunk):
            note = "The alignment changed since the last fit: press Update."
        self.markers_panel.set_data(
            markers, self._gcp_results, fit, crs, self._gcp_model(chunk) is not None, note
        )
        drawn = []
        for m in markers:
            r = self._gcp_results.get(m.id)
            if r is not None and r.triangulated is not None:
                colour = (0.2, 0.85, 0.45, 1.0) if m.kind == gcp.CONTROL else (0.3, 0.6, 1.0, 1.0)
                drawn.append(
                    (
                        np.asarray(r.triangulated),
                        m.label,
                        colour if m.enabled else (0.6, 0.6, 0.6, 1.0),
                    )
                )
        self.viewport.set_markers(drawn)

    def _store_markers(self, chunk, markers: list[gcp.Marker]) -> None:
        chunk.markers = [m.to_json() for m in markers]

    def _update_gcp(self, commit: bool = True, label: str = "Update ground control") -> None:
        chunk = self._gcp_chunk()
        cams = self._gcp_cameras(chunk)
        if chunk is None or cams is None:
            return
        markers = self._markers(chunk)
        located = {m.id: cams.locate(m) for m in markers}
        crs = chunk.marker_crs or {}
        fit, _results = gcp.fit(
            markers,
            located,
            crs.get("epsg"),
            crs.get("name") or gcp.crs_label(None),
            chunk.sparse_model_dir,
        )
        chunk.gcp_fit = fit.to_json() if fit is not None else None
        if fit is not None:
            chunk.metres_per_unit = fit.scale
            chunk.scale_source = (
                f"GCP ({fit.control_count} control markers, {fit.control_rmse[3]:.3f} m RMSE)"
            )
            logger.info(
                "Ground control: %d control markers, RMSE %.3f m%s",
                fit.control_count,
                fit.control_rmse[3],
                f"; checkpoints RMSE {fit.check_rmse[3]:.3f} m" if fit.check_rmse else "",
            )
        if commit:
            self._commit(label)
        self._sync_markers()
        self._update_action_states()

    def _import_markers(self) -> None:
        chunk = self._gcp_chunk()
        if chunk is None:
            return
        path = pick_file(self, "Import Markers", "Coordinates", ("*.csv", "*.txt"))
        if path is None:
            return
        try:
            text = path.read_text(encoding="utf-8-sig", errors="replace")
        except OSError as exc:
            QMessageBox.warning(self, "Import Markers", f"Could not read {path}: {exc}")
            return
        rows = gcp.parse_csv(text)
        if not rows:
            QMessageBox.warning(
                self, "Import Markers", "No rows of label, X, Y, Z found in the file."
            )
            return
        first = rows[0]
        choice = markers_ui.ask_import(
            self, len(rows), f"{first[0]}: {first[1]:g}, {first[2]:g}, {first[3]:g}"
        )
        if choice is None:
            return
        epsg = choice["epsg"]
        converted = []
        for label, a, b, c, accuracy in rows:
            if choice["crs"] == "geographic":
                x, y, z, epsg = gcp.geographic_to_utm(a, b, c)
            else:
                x, y, z = a, b, c
            converted.append((label, [x, y, z], accuracy))
        old = chunk.marker_crs or {}
        if chunk.markers and old.get("epsg") != epsg:
            answer = QMessageBox.question(
                self,
                "Import Markers",
                f"The chunk's markers are in {gcp.crs_label(old.get('epsg'))}; these are in {gcp.crs_label(epsg)}. "
                "Replace all markers' coordinates system (existing coordinates are kept as they are)?",
            )
            if answer != QMessageBox.StandardButton.Yes:
                return
        markers = self._markers(chunk)
        by_label = {m.label: m for m in markers}
        added = updated = 0
        for label, xyz, accuracy in converted:
            if label in by_label:
                by_label[label].position = xyz
                by_label[label].accuracy = accuracy
                updated += 1
            else:
                markers.append(
                    gcp.Marker(uuid4().hex[:10], label, choice["kind"], xyz, accuracy, True, {})
                )
                added += 1
        self._store_markers(chunk, markers)
        chunk.marker_crs = {"epsg": epsg, "name": gcp.crs_label(epsg)}
        self._commit(f"Import {added + updated} markers")
        self.bottom_tabs.setCurrentWidget(self.markers_panel)
        self._sync_markers()
        guided = (
            " Place them on the photos (guided: where the GPS puts them)."
            if self._marker_frame(chunk)
            else ""
        )
        self.statusBar().showMessage(f"Markers: {added} added, {updated} updated.{guided}", 15000)

    def _add_marker(self) -> None:
        chunk = self._gcp_chunk()
        if chunk is None:
            return
        markers = self._markers(chunk)
        taken = {m.label for m in markers}
        n = len(markers) + 1
        while f"point {n}" in taken:
            n += 1
        markers.append(
            gcp.Marker(uuid4().hex[:10], f"point {n}", gcp.CONTROL, None, None, True, {})
        )
        self._store_markers(chunk, markers)
        self._commit("Add marker")
        self._sync_markers()
        self.markers_panel.select(markers[-1].id)

    def _remove_markers(self, ids: list[str]) -> None:
        chunk = self._gcp_chunk()
        if chunk is None or not ids:
            return
        self._store_markers(chunk, [m for m in self._markers(chunk) if m.id not in ids])
        if self._gcp_model(chunk):
            self._update_gcp(commit=False)
        self._commit(f"Remove {len(ids)} marker(s)")
        self._sync_markers()

    def _edit_marker(self, marker_id: str, name: str, value) -> None:
        chunk = self._gcp_chunk()
        if chunk is None:
            return
        markers = self._markers(chunk)
        marker = next((m for m in markers if m.id == marker_id), None)
        if marker is None:
            return
        if value == "invalid":
            self._sync_markers()
            return
        if name in ("x", "y", "z"):
            axis = "xyz".index(name)
            if value is None:  # a cleared coordinate: no surveyed position
                marker.position = None
            else:
                position = list(marker.position or [0.0, 0.0, 0.0])
                position[axis] = value
                marker.position = position
        else:
            setattr(marker, name, value)
        self._store_markers(chunk, markers)
        if self._gcp_model(chunk) and name != "label":
            self._update_gcp(commit=False)
        self._commit(f"Edit marker {marker.label}")
        self._sync_markers()

    def _marker_frame(self, chunk) -> mapping.MapFrame | None:
        """A georeferenced frame in the markers' system, to put surveyed
        coordinates in the cloud before any placement (guided placement)."""
        if chunk is None or not self._gcp_model(chunk):
            return None
        frame = self._map_frame(chunk)
        epsg = (chunk.marker_crs or {}).get("epsg")
        if frame.epsg is None or epsg is None or frame.epsg != epsg:
            gcp_frame = mapping.gcp_frame(chunk)
            return gcp_frame
        return frame

    def _predict_marker(self, chunk, marker: gcp.Marker) -> dict[str, tuple[float, float]]:
        cams = self._gcp_cameras(chunk)
        if cams is None:
            return {}
        point, _err = cams.locate(marker)
        if point is None and marker.position is not None:
            frame = self._marker_frame(chunk)
            if frame is not None:
                point = frame.to_cloud(np.asarray([marker.position], dtype=np.float64))[0]
        return cams.suggest(point) if point is not None else {}

    def _place_marker(self, marker_id: str) -> None:
        chunk = self._gcp_chunk()
        if chunk is None or self._gcp_cameras(chunk) is None:
            return
        marker = next((m for m in self._markers(chunk) if m.id == marker_id), None)
        if marker is None:
            return
        changed = []

        def on_change(image_id: str, xy: list[float] | None) -> gcp.Marker:
            markers = self._markers(chunk)
            current = next(m for m in markers if m.id == marker_id)
            if xy is None:
                current.projections.pop(image_id, None)
            else:
                current.projections[image_id] = [float(xy[0]), float(xy[1])]
            self._store_markers(chunk, markers)
            changed.append(image_id)
            self._update_gcp(commit=False)
            return current

        dialog = markers_ui.PlacementDialog(
            self,
            marker,
            markers_ui.photo_list(chunk),
            lambda m: self._predict_marker(chunk, m),
            on_change,
        )
        dialog.exec()
        if changed:
            self._commit(f"Place marker {marker.label}")
            self._sync_markers()

    def _optimize_cameras(self) -> None:
        chunk = self._gcp_chunk()
        if chunk is None or self._gcp_model(chunk) is None:
            return
        self._update_gcp(commit=False)
        if not chunk.gcp_fit:
            QMessageBox.information(
                self,
                "Optimize Cameras",
                f"Place at least {gcp.MIN_CONTROL} control markers with coordinates on two "
                "photos or more each, then try again.",
            )
            return
        fit = gcp.GcpFit.from_json(chunk.gcp_fit)
        out = (
            Path(chunk.alignment_dir or self.project.processing_dir)
            / f"sparse_{self._version_name('edit_gcp')}"
        )
        self._gcp_before = (fit.control_rmse, fit.check_rmse)
        self._run_stage(
            "Optimize Cameras",
            gcp.optimize_cameras,
            (chunk, chunk.sparse_model_dir, out, fit),
            self._on_cameras_optimized,
        )

    def _on_cameras_optimized(self, result) -> None:
        out, info = result
        chunk = self._gcp_chunk()
        if chunk is None:
            return
        chunk.sparse_model_dir = str(out)
        self._load_saved_results()
        self._update_gcp(commit=False)
        fit = gcp.GcpFit.from_json(chunk.gcp_fit) if chunk.gcp_fit else None
        before = getattr(self, "_gcp_before", (None, None))
        if fit is not None:
            text = f"Control RMSE {before[0][3]:.3f} → {fit.control_rmse[3]:.3f} m"
            if fit.check_rmse and before[1]:
                text += f", checkpoints {before[1][3]:.3f} → {fit.check_rmse[3]:.3f} m"
            logger.info(
                "Optimize Cameras: %s; markers seen %.2f → %.2f px",
                text,
                info["marker_error_before_px"],
                info["marker_error_after_px"],
            )
            self.statusBar().showMessage(f"Cameras optimized. {text}", 20000)
        self._commit("Optimize Cameras")
        self._refresh_all()
        self.bottom_tabs.setCurrentWidget(self.markers_panel)

    def _export_marker_errors(self) -> None:
        chunk = self._gcp_chunk()
        if chunk is None or not chunk.markers:
            return
        folder = pick_folder(self, "Export marker errors to folder")
        if folder is None:
            return
        markers = self._markers(chunk)
        results = [
            self._gcp_results.get(m.id)
            or gcp.MarkerResult(m.id, m.label, m.kind, None, None, None, None, len(m.projections))
            for m in markers
        ]
        path = gcp.export_errors_csv(results, folder / f"{chunk.name}_markers.csv")
        self.statusBar().showMessage(f"Exported {path}", 15000)

    def _pick_save_path(self, title: str, name: str, suffix: str) -> Path | None:
        start = str(Path(QSettings().value("sections/last_dir", str(Path.home()))) / name)
        path, _ = QFileDialog.getSaveFileName(self, title, start, f"{suffix.upper()} (*.{suffix})")
        if not path:
            return None
        path = Path(path)
        if path.suffix.lower() != f".{suffix}":
            path = path.with_suffix(f".{suffix}")
        QSettings().setValue("sections/last_dir", str(path.parent))
        return path
