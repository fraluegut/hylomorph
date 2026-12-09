"""Measuring and setting the real scale (from a measurement or from GPS)."""

from __future__ import annotations

from PySide6.QtWidgets import QInputDialog, QMessageBox

from hylomorph.core import georef
from hylomorph.ui.viewport import rotation_for_up_axis
from hylomorph.ui.window.base import WindowPart


class MeasureMixin(WindowPart):
    """Part of MainWindow. Measuring and setting the real scale (from a measurement or from GPS)."""

    def _activate_measure(self) -> None:
        self.viewport.set_tool_mode("measure")
        self.statusBar().showMessage("Measure Distance: click two points (Esc clears).", 8000)

    def _on_measured(self, units: float) -> None:
        chunk = self.project.active_chunk if self.project else None
        if chunk is None:
            return
        self._last_measurement = units
        self.act_scale_measure.setEnabled(units > 0)
        hint = (
            ""
            if chunk.metres_per_unit
            else " — Tools > Set Scale from Measurement… to give its real length"
        )
        self.statusBar().showMessage(f"Distance: {chunk.length_text(units)}{hint}")

    def _scale_from_measurement(self) -> None:
        chunk = self.project.active_chunk if self.project else None
        if chunk is None or not self._last_measurement:
            return
        current = self._last_measurement * chunk.metres_per_unit if chunk.metres_per_unit else 1.0
        metres, ok = QInputDialog.getDouble(
            self,
            "Set Scale",
            "Real length of the measured distance (metres):",
            current,
            0.001,
            1e6,
            3,
        )
        if not ok or metres <= 0:
            return
        chunk.metres_per_unit = metres / self._last_measurement
        chunk.scale_source = f"measured distance ({metres:g} m)"
        self.project.mark_dirty()
        self._commit("Set Scale")
        self._refresh_all()
        self.statusBar().showMessage(f"Scale set: 1 unit = {chunk.metres_per_unit:.4g} m", 10000)

    def _scale_from_gps(self) -> None:
        chunk = self.project.active_chunk if self.project else None
        if chunk is None:
            return
        poses = self._camera_poses.get(chunk.id)
        if not poses:
            QMessageBox.information(self, "Scale from GPS", "Align the photos first.")
            return
        fit = georef.gps_fit_for_chunk(chunk, poses)
        if fit is None:
            QMessageBox.information(
                self,
                "Scale from GPS",
                "Not enough aligned photos with GPS positions (needs at least three, taken from different "
                "places). Measure a known distance instead: Measure Distance (D), then Set Scale from "
                "Measurement.",
            )
            return
        box = QMessageBox(self)
        box.setWindowTitle("Scale & Orient from GPS")
        box.setIcon(QMessageBox.Icon.Information)
        box.setText(f"<b>1 model unit = {fit.scale:.4g} m</b>")
        box.setInformativeText(
            f"From {fit.used} of {fit.total} aligned photos with GPS (the rest disagreed and were left out). "
            f"GPS error after fitting: {fit.rms:.2f} m over a {fit.extent:.0f} m flight, so the scale is good "
            f"to about {fit.relative_error:.2%}.\n\nOrient also turns the model so up is vertical and north "
            "is +Y, and puts the ground grid under it."
        )
        orient = box.addButton("Scale && Orient", QMessageBox.ButtonRole.AcceptRole)
        scale_only = box.addButton("Scale Only", QMessageBox.ButtonRole.AcceptRole)
        box.addButton(QMessageBox.StandardButton.Cancel)
        box.exec()
        if box.clickedButton() not in (orient, scale_only):
            return
        chunk.metres_per_unit = fit.scale
        chunk.scale_source = f"GPS ({fit.used} photos, {fit.rms:.2f} m RMS)"
        if box.clickedButton() is orient:
            # display = M (U x - origin) + T, and we want display axes = east/north/up:
            # M U = R  ->  M = R U^T.
            up_rotation = rotation_for_up_axis(chunk.up_axis)
            chunk.model_rotation = (fit.rotation @ up_rotation.T).tolist()
            chunk.model_translation = [0.0, 0.0, 0.0]
            chunk.region_center = chunk.region_size = None  # refit the box to the turned model
        self.project.mark_dirty()
        self._refresh_all()
        if box.clickedButton() is orient:
            level = self.viewport.lowest_points_level()
            if level is not None:
                chunk.ground_level = level
                self.viewport.set_ground_level(level)
        self._commit("Scale from GPS")
        self.statusBar().showMessage(f"Scale set from GPS: 1 unit = {fit.scale:.4g} m", 10000)
