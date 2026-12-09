"""Video import, camera export, brackets, panoramas, photometric stereo, lens calibration, targets, plugins and the render farm."""

from __future__ import annotations

import subprocess
from pathlib import Path

import numpy as np
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPushButton,
    QSpinBox,
)

from hylomorph.core import batch
from hylomorph.core.chunk import ReconstructionStatus
from hylomorph.engines import estimates
from hylomorph.ui.estimate_ui import LiveEstimate
from hylomorph.ui.file_dialogs import pick_file, pick_folder, pick_photos
from hylomorph.ui.window.base import WindowPart
from hylomorph.ui.window.shared import logger


class ToolsMixin(WindowPart):
    """Part of MainWindow. Video import, camera export, brackets, panoramas, photometric stereo, lens calibration, targets, plugins and the render farm."""

    def _chunk_busy(self, title: str) -> bool:
        if self._stage_thread is not None:
            QMessageBox.information(self, title, "Wait for the running stage to finish.")
            return True
        return False

    def _import_video(self, path: Path | None = None) -> None:
        """Keyframes of a video as photos; asks for the video unless given
        (dropped on the window)."""
        chunk = self.project.active_chunk if self.project else None
        if chunk is None:
            return
        from hylomorph.reconstruction import video

        if path is None:
            path = pick_file(
                self, "Import Video", "Video", tuple(f"*{x}" for x in sorted(video.VIDEO_SUFFIXES))
            )
        if path is None:
            return
        try:
            info = video.probe(path)
        except Exception as exc:  # noqa: BLE001 — any decoder problem is reported
            QMessageBox.warning(self, "Import Video", f"Could not read {path.name}: {exc}")
            return
        dialog = QDialog(self)
        dialog.setWindowTitle("Import Video")
        form = QFormLayout(dialog)
        form.addRow(
            QLabel(
                f"{path.name}: {info.width}×{info.height}, {info.fps:.1f} fps, "
                f"{info.frames / max(info.fps, 1):.0f} s ({info.frames:,} frames)"
            )
        )
        frames = QSpinBox(dialog)
        frames.setRange(10, 5000)
        frames.setValue(min(150, max(10, info.frames // 10)))
        frames.setToolTip("At most this many frames: the sharpest of each stretch of the video")
        form.addRow("Frames:", frames)
        focal = QDoubleSpinBox(dialog)
        focal.setRange(0, 400)
        focal.setDecimals(1)
        focal.setSpecialValueText("unknown")
        focal.setSuffix(" mm")
        focal.setToolTip(
            "The lens in 35 mm terms, if known (phones: ~26 mm main camera); written to the frames' "
            "EXIF so the alignment starts from it"
        )
        form.addRow("Focal (35 mm):", focal)
        size = QSpinBox(dialog)
        size.setRange(-1, 8192)
        size.setValue(-1)
        size.setSpecialValueText("video size")
        form.addRow("Longest side:", size)

        def video_model() -> float:
            return estimates.video_seconds(
                info.frames,
                frames.value(),
                estimates.scaled_megapixels(info.width, info.height, size.value()),
            )

        LiveEstimate("video", video_model, form).watch(frames, size).update()
        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel
        )
        buttons.accepted.connect(dialog.accept)
        buttons.rejected.connect(dialog.reject)
        form.addRow(buttons)
        if dialog.exec() != QDialog.DialogCode.Accepted:
            return
        settings = video.VideoSettings(
            max_frames=frames.value(), focal_35mm=focal.value(), max_size=size.value()
        )
        out = (
            self.project.processing_dir
            / "video"
            / chunk.id
            / self._version_name(path.stem.replace(" ", "_"))
        )
        self._run_stage(
            f"Importing video {path.name}",
            video.extract_keyframes,
            (path, out),
            self._on_video_imported,
            kwargs={"settings": settings},
            estimate=("video", video_model()),
        )

    def _on_video_imported(self, frames: list) -> None:
        self._import_photo_paths([Path(p) for p in frames])
        logger.info(
            "Video frames imported: align them with pair preselection Sequential (frames in order) "
            "or Vocabulary tree."
        )

    def _export_cameras(self) -> None:
        chunk = self.project.active_chunk if self.project else None
        if chunk is None or not chunk.sparse_model_dir or not chunk.alignment_image_dir:
            self._notice("Export Cameras", "Align photos first.")
            return
        from hylomorph.reconstruction import camera_export

        dialog = QDialog(self)
        dialog.setWindowTitle("Export Cameras")
        form = QFormLayout(dialog)
        boxes = {}
        notes = {
            "USD": "cameras.usda — Blender, Houdini, Maya, Nuke, Unreal (cameras, animated camera, tie points)",
            "Blender": "cameras_blender.py — run in Blender's Scripting tab (photos as backgrounds)",
            "Nuke": "camera.chan — import on a Camera node (rotation order ZXY)",
        }
        for name in camera_export.FORMATS:
            box = QCheckBox(f"{name}: {notes[name]}", dialog)
            box.setChecked(True)
            boxes[name] = box
            form.addRow(box)
        undistort = QCheckBox("Also undistort the photos (and write the cameras for them)", dialog)
        undistort.setToolTip(
            "3D programs use pinhole cameras: with the lens distortion removed from the photos, "
            "a render lines up with them exactly"
        )
        form.addRow(undistort)
        frame = self._map_frame(chunk)
        form.addRow(
            QLabel(
                "Frame: "
                + (
                    f"{frame.crs_name}, metres"
                    if frame.units == "m"
                    else "the alignment's (no real size)"
                )
            )
        )
        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel
        )
        buttons.accepted.connect(dialog.accept)
        buttons.rejected.connect(dialog.reject)
        form.addRow(buttons)
        if dialog.exec() != QDialog.DialogCode.Accepted:
            return
        folder = pick_folder(self, "Export cameras to folder")
        if folder is None:
            return
        transform = np.eye(4)
        transform[:3, :3] = frame.linear
        transform[:3, 3] = frame.offset
        poses = self._camera_poses.get(chunk.id) or []
        if poses:  # far from the origin (map coordinates): shift next to it, 3D programs lose precision out there
            centre = frame.to_plane(np.array([p.center for p in poses])).mean(axis=0)
            if np.abs(centre).max() > 1e4:
                origin = np.round(centre / 100) * 100
                transform[:3, 3] -= origin
                logger.info(
                    "Cameras exported relative to %s (map coordinates minus this origin)",
                    origin.tolist(),
                )
        settings = camera_export.ExportCamerasSettings(
            formats=[n for n, b in boxes.items() if b.isChecked()],
            undistort=undistort.isChecked(),
            transform=transform.tolist(),
            metres_per_unit=1.0 if frame.units == "m" else None,
        )
        out = folder / f"{chunk.name.replace(' ', '_')}_cameras"
        self._run_stage(
            "Export Cameras",
            camera_export.export_cameras,
            (Path(chunk.sparse_model_dir), Path(chunk.alignment_image_dir), out),
            lambda files: self.statusBar().showMessage(f"Cameras exported to {out}", 20000),
            kwargs={"settings": settings},
        )

    def _merge_brackets(self) -> None:
        chunk = self.project.active_chunk if self.project else None
        if chunk is None or chunk.photo_count < 2:
            return
        from hylomorph.reconstruction import hdr

        shots = [
            hdr.Shot(
                img.path,
                hdr.exposure_seconds(img.exif.exposure_time),
                hdr._taken(img.exif.datetime_original),
            )
            for img in chunk.images.values()
        ]
        groups = hdr.group_brackets(shots)
        brackets = [g for g in groups if len(g) > 1]
        if not brackets:
            self._notice(
                "Merge Exposure Brackets",
                "No brackets found: no consecutive photos with different exposure times.",
            )
            return
        answer = QMessageBox.question(
            self,
            "Merge Exposure Brackets",
            f"{len(brackets)} bracket(s) found ({sum(len(g) for g in brackets)} photos), "
            f"{len(groups) - len(brackets)} single photo(s).\n\nFuse each bracket into one photo, in a new chunk?",
        )
        if answer != QMessageBox.StandardButton.Yes:
            return
        out = self.project.processing_dir / "hdr" / chunk.id / self._version_name("brackets")
        name = f"{chunk.name} (merged exposures)"
        self._run_stage(
            "Merging exposure brackets",
            hdr.merge_brackets,
            (shots, out),
            lambda paths: self._new_chunk_with_photos(name, paths),
        )

    def _new_chunk_with_photos(self, name: str, paths: list) -> None:
        from hylomorph.core.chunk import Chunk

        chunk = Chunk(name=name)
        chunk.add_photos([Path(p) for p in paths])
        self.project.manifest.chunks[chunk.id] = chunk
        self.project.manifest.active_chunk_id = chunk.id
        self._commit(f"Add {chunk.name}")
        self._refresh_all()

    def _build_panorama(self) -> None:
        chunk = self.project.active_chunk if self.project else None
        if chunk is None or chunk.photo_count < 2:
            self._notice("Build Panorama", "Add the photos of the panorama first (at least two).")
            return
        from hylomorph.reconstruction import panorama

        dialog = QDialog(self)
        dialog.setWindowTitle("Build Panorama")
        form = QFormLayout(dialog)
        intro = QLabel(
            f"Stitch the chunk's {chunk.photo_count} photos, taken turning on the spot, into one image."
        )
        intro.setWordWrap(True)
        form.addRow(intro)
        projection = QComboBox(dialog)
        for name in panorama.PROJECTIONS:
            projection.addItem(name, name)
        projection.setToolTip(
            "Spherical: wide and full-turn panoramas. Cylindrical: a horizontal sweep. "
            "Plane: a few photos of a flat scene"
        )
        form.addRow("Projection:", projection)
        size = QSpinBox(dialog)
        size.setRange(500, 10000)
        size.setValue(2000)
        size.setToolTip("Photos are scaled to this longest side first (bigger: sharper, slower)")
        form.addRow("Photo size:", size)
        width, height = estimates.typical_size(chunk)

        def panorama_model() -> float:
            return estimates.panorama_seconds(
                chunk.photo_count, estimates.scaled_megapixels(width, height, size.value())
            )

        LiveEstimate("panorama", panorama_model, form).watch(size).update()
        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel
        )
        buttons.accepted.connect(dialog.accept)
        buttons.rejected.connect(dialog.reject)
        form.addRow(buttons)
        if dialog.exec() != QDialog.DialogCode.Accepted:
            return
        photos = sorted((img.path for img in chunk.images.values()), key=lambda p: p.name)
        out = (
            self.project.processing_dir
            / "panoramas"
            / chunk.id
            / f"{self._version_name('panorama')}.jpg"
        )
        settings = panorama.PanoramaSettings(
            projection=projection.currentData(), work_size=size.value()
        )
        self._run_stage(
            "Building panorama",
            panorama.build_panorama,
            (photos, out),
            self._on_panorama_built,
            kwargs={"settings": settings},
            estimate=("panorama", panorama_model()),
        )

    def _on_panorama_built(self, path) -> None:
        from PySide6.QtCore import QUrl
        from PySide6.QtGui import QDesktopServices

        logger.info("Panorama written to %s", path)
        self.statusBar().showMessage(f"Panorama: {path}", 30000)
        if not self.headless:
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(path)))

    def _photometric_stereo(self) -> None:
        chunk = self.project.active_chunk if self.project else None
        if chunk is None or chunk.photo_count < 3:
            self._notice(
                "Photometric Stereo",
                "Add the photos first: at least three, taken from one spot, each "
                "lit from another direction.",
            )
            return
        from hylomorph.reconstruction import photometric_stereo as ps

        dialog = QDialog(self)
        dialog.setWindowTitle("Photometric Stereo")
        form = QFormLayout(dialog)
        intro = QLabel(
            f"The shape of a surface from the chunk's {chunk.photo_count} photos: the camera still, "
            "the light moved. Works on matte surfaces; shadows and highlights are left out."
        )
        intro.setWordWrap(True)
        form.addRow(intro)
        source = QComboBox(dialog)
        source.addItems(["Light file (.lp / .json)", "Chrome sphere in the photos"])
        form.addRow("Light directions:", source)
        light_file = QLineEdit(dialog)
        light_file.setPlaceholderText("photo x y z per line (x right, y up, z towards the camera)")
        browse = QPushButton("Browse…", dialog)
        browse.clicked.connect(
            lambda: light_file.setText(
                QFileDialog.getOpenFileName(
                    dialog, "Light Directions", "", "Light file (*.lp *.json);;All files (*)"
                )[0]
                or light_file.text()
            )
        )
        row = QHBoxLayout()
        row.addWidget(light_file)
        row.addWidget(browse)
        form.addRow("Light file:", row)
        sphere = []
        for label in ("Sphere centre x:", "Sphere centre y:", "Sphere radius:"):
            spin = QDoubleSpinBox(dialog)
            spin.setRange(0, 100000)
            spin.setDecimals(1)
            spin.setSuffix(" px")
            spin.setToolTip("In the photos' own pixels")
            form.addRow(label, spin)
            sphere.append(spin)
        size = QSpinBox(dialog)
        size.setRange(-1, 20000)
        size.setValue(2000)
        size.setSpecialValueText("Original")
        form.addRow("Photo size:", size)
        height = QCheckBox("Height map from the normals", dialog)
        height.setChecked(True)
        form.addRow(height)
        ps_width, ps_height = estimates.typical_size(chunk)

        def photometric_model() -> float:
            return estimates.photometric_seconds(
                chunk.photo_count,
                estimates.scaled_megapixels(ps_width, ps_height, size.value()),
                height.isChecked(),
            )

        LiveEstimate("photometric", photometric_model, form).watch(size, height).update()

        def switch() -> None:
            by_file = source.currentIndex() == 0
            light_file.setEnabled(by_file)
            browse.setEnabled(by_file)
            for spin in sphere:
                spin.setEnabled(not by_file)

        source.currentIndexChanged.connect(switch)
        switch()
        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel
        )
        buttons.accepted.connect(dialog.accept)
        buttons.rejected.connect(dialog.reject)
        form.addRow(buttons)
        if dialog.exec() != QDialog.DialogCode.Accepted:
            return
        kwargs: dict = {
            "settings": ps.PhotometricSettings(max_size=size.value(), height_map=height.isChecked())
        }
        if source.currentIndex() == 0:
            try:
                kwargs["lights"] = ps.read_lights(Path(light_file.text()))
            except (OSError, ValueError) as exc:
                QMessageBox.warning(
                    self, "Photometric Stereo", f"Could not read the light file: {exc}"
                )
                return
        else:
            if sphere[2].value() <= 0:
                QMessageBox.warning(
                    self, "Photometric Stereo", "Give the chrome sphere's centre and radius."
                )
                return
            kwargs["sphere"] = tuple(spin.value() for spin in sphere)
        photos = [img.path for img in chunk.images.values()]
        out = (
            self.project.processing_dir
            / "photometric"
            / chunk.id
            / self._version_name("photometric")
        )
        self._run_stage(
            "Photometric stereo",
            ps.photometric_stereo,
            (photos, out),
            self._on_photometric_done,
            kwargs=kwargs,
            estimate=("photometric", photometric_model()),
        )

    def _on_photometric_done(self, result) -> None:
        from PySide6.QtCore import QUrl
        from PySide6.QtGui import QDesktopServices

        logger.info(
            "Photometric stereo: %d pixels from %d lights, in %s",
            result.pixels,
            result.lights,
            result.normal_map.parent,
        )
        self.statusBar().showMessage(f"Normal map: {result.normal_map}", 30000)
        if not self.headless:
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(result.normal_map.parent)))

    def _calibrate_lens(self) -> None:
        chunk = self.project.active_chunk if self.project else None
        if chunk is None:
            return
        from hylomorph.core.image import Image
        from hylomorph.reconstruction import lens_calibration

        paths = pick_photos(self, "Chessboard photos")
        if not paths:
            return
        dialog = QDialog(self)
        dialog.setWindowTitle("Calibrate Lens")
        form = QFormLayout(dialog)
        intro = QLabel(
            f"{len(paths)} photo(s) of a printed chessboard, from varied angles, the board covering "
            "different parts of the frame. Count the inner corners (where four squares meet)."
        )
        intro.setWordWrap(True)
        form.addRow(intro)
        cols, rows = QSpinBox(dialog), QSpinBox(dialog)
        for box, value in ((cols, 9), (rows, 6)):
            box.setRange(3, 40)
            box.setValue(value)
        form.addRow("Inner corners across:", cols)
        form.addRow("Inner corners down:", rows)
        fixed = QCheckBox("Hold the calibration fixed when aligning", dialog)
        fixed.setChecked(True)
        fixed.setToolTip("Unticked: the alignment starts from it and refines it")
        form.addRow(fixed)
        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel
        )
        buttons.accepted.connect(dialog.accept)
        buttons.rejected.connect(dialog.reject)
        LiveEstimate(
            "lens_calibration", lambda: estimates.lens_calibration_seconds(len(paths)), form
        ).update()
        form.addRow(buttons)
        if dialog.exec() != QDialog.DialogCode.Accepted:
            return
        try:
            exif = Image.from_file(paths[0], "x").exif
            camera = (exif.camera_make, exif.camera_model)
        except Exception:  # noqa: BLE001 — no EXIF: the calibration applies by image size only
            camera = (None, None)
        hold = fixed.isChecked()

        def done(cal) -> None:
            cal.fixed = hold
            kept = [
                c
                for c in chunk.lens_calibrations
                if not (
                    c.get("camera_model") == cal.camera_model
                    and c.get("width") == cal.width
                    and c.get("height") == cal.height
                )
            ]
            chunk.lens_calibrations = [*kept, cal.to_json()]
            self._commit("Calibrate Lens")
            logger.info(
                "Lens calibration for %s: focal %.1f px, k1 %.4f, k2 %.4f, %.2f px RMS on %d photos — "
                "used by the next Align Photos",
                cal.camera_model or "this camera",
                cal.params[0],
                cal.params[4],
                cal.params[5],
                cal.rms,
                cal.photos,
            )
            self.statusBar().showMessage("Lens calibrated: Align Photos will use it", 15000)

        self._run_stage(
            "Calibrating the lens",
            lens_calibration.calibrate,
            (paths, (cols.value(), rows.value())),
            done,
            kwargs={"camera": camera},
            estimate=("lens_calibration", estimates.lens_calibration_seconds(len(paths))),
        )

    def _detect_targets(self) -> None:
        chunk = self.project.active_chunk if self.project else None
        if chunk is None or chunk.photo_count == 0:
            return
        from hylomorph.reconstruction import coded_targets

        dialog = QDialog(self)
        dialog.setWindowTitle("Detect Coded Targets")
        form = QFormLayout(dialog)
        family = QComboBox(dialog)
        family.addItems(list(coded_targets.DICTIONARIES))
        form.addRow("Targets:", family)
        size = QDoubleSpinBox(dialog)
        size.setRange(0, 10000)
        size.setDecimals(1)
        size.setSuffix(" mm")
        size.setSpecialValueText("unknown")
        size.setToolTip(
            "Printed size of the black square (edge to edge). With it, and the photos aligned, the "
            "targets give the model's real size"
        )
        form.addRow("Printed size:", size)
        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel
        )
        buttons.accepted.connect(dialog.accept)
        buttons.rejected.connect(dialog.reject)
        LiveEstimate(
            "targets",
            lambda: estimates.targets_seconds(chunk.photo_count),
            form,
            note=lambda: f"for {chunk.photo_count} photos",
        ).update()
        form.addRow(buttons)
        if dialog.exec() != QDialog.DialogCode.Accepted:
            return
        photos = {image_id: img.path for image_id, img in chunk.images.items()}
        model_dir = Path(chunk.sparse_model_dir) if chunk.sparse_model_dir else None

        def done(result) -> None:
            found, scale = result
            chunk.markers, added, updated = coded_targets.to_markers(found, chunk.markers)
            text = f"{len(found)} target(s): {added} new marker(s), {updated} updated."
            if scale is not None:
                chunk.metres_per_unit = scale.metres_per_unit
                chunk.scale_source = (
                    f"Coded targets ({scale.targets} targets, {scale.edges} edges, "
                    f"±{scale.spread * 100:.1f}%)"
                )
                text += (
                    f" Scale: 1 unit = {scale.metres_per_unit:.5g} m (±{scale.spread * 100:.1f}%)."
                )
            self._commit("Detect Coded Targets")
            self._refresh_all()
            logger.info(text)
            self.statusBar().showMessage(text, 20000)

        self._run_stage(
            "Detecting coded targets",
            coded_targets.detect_and_scale,
            (chunk, photos, family.currentText(), size.value() / 1000, model_dir),
            done,
            estimate=("targets", estimates.targets_seconds(len(photos))),
        )

    def _print_targets(self) -> None:
        from hylomorph.reconstruction import coded_targets

        folder = pick_folder(self, "Save targets to folder")
        if folder is None:
            return
        import cv2

        for tag in range(12):
            cv2.imwrite(
                str(folder / f"apriltag36h11_{tag:02d}.png"),
                coded_targets.render_tag(tag, size_px=800),
            )
        self.statusBar().showMessage(
            f"12 AprilTag 36h11 targets (ids 0-11) saved to {folder}", 15000
        )

    @staticmethod
    def _plugin_names() -> set[str]:
        from hylomorph.core import plugins

        return set(plugins.PLUGINS)

    def _rebuild_plugins_menu(self) -> None:
        from hylomorph.core import plugins

        menu = self.plugins_menu
        menu.clear()
        for name in sorted(plugins.PLUGINS):
            menu.addAction(name, lambda n=name: self._run_plugin(n, dict(batch.default_values(n))))
        if plugins.PLUGINS:
            menu.addSeparator()
        menu.addAction("Open Plugins Folder", self._open_plugins_folder)
        menu.addAction("Write Example Plugin", self._write_example_plugin)

    def _open_plugins_folder(self) -> None:
        from PySide6.QtCore import QUrl
        from PySide6.QtGui import QDesktopServices

        from hylomorph.core import plugins

        folder = plugins.plugin_dirs()[0]
        folder.mkdir(parents=True, exist_ok=True)
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(folder)))

    def _write_example_plugin(self) -> None:
        from hylomorph.core import plugins

        folder = plugins.plugin_dirs()[0]
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / "thin_dense_cloud.py"
        if not path.exists():
            path.write_text(plugins.EXAMPLE)
        QMessageBox.information(
            self,
            "Custom Nodes",
            f"Example written to {path}.\n\nPlugins are Python files you "
            "write or trust: they run with your rights. Restart Hylomorph to load it (it then "
            "appears in Add Node, Batch Process and the command line).",
        )

    def _run_plugin(self, name: str, values: dict) -> None:
        chunk = self.project.active_chunk if self.project else None
        if chunk is None:
            return
        from hylomorph.core import plugins

        context = plugins.PluginContext(
            chunk_name=chunk.name,
            output_dir=self.project.processing_dir
            / "plugins"
            / chunk.id
            / self._version_name("".join(c if c.isalnum() else "_" for c in name).lower()),
            photos={i: img.path for i, img in chunk.images.items()},
            sparse_model_dir=Path(chunk.sparse_model_dir) if chunk.sparse_model_dir else None,
            image_dir=Path(chunk.alignment_image_dir) if chunk.alignment_image_dir else None,
            dense_cloud_path=Path(chunk.dense_cloud_path) if chunk.dense_cloud_path else None,
            mesh_path=Path(chunk.mesh_path) if chunk.mesh_path else None,
            texture_dir=Path(chunk.texture_dir) if chunk.texture_dir else None,
            metres_per_unit=chunk.metres_per_unit,
        )

        def done(result: dict) -> None:
            if "dense_cloud_path" in result:
                chunk.dense_cloud_path = result["dense_cloud_path"]
                chunk.dense_cloud_status = ReconstructionStatus.BUILT
            if "mesh_path" in result:
                chunk.mesh_path = result["mesh_path"]
                chunk.mesh_status = ReconstructionStatus.BUILT
                chunk.texture_status = ReconstructionStatus.NOT_BUILT
                chunk.texture_dir = chunk.mesh_detail_path = None
            self._load_saved_results()
            if chunk.id in self._dense_clouds:
                chunk.dense_point_count = len(self._dense_clouds[chunk.id])
            self._commit(name)
            self._refresh_all()

        self._run_stage(
            name, plugins.run, (name, context, values), done, step=(name, dict(values), None)
        )

    def _submit_to_farm(self) -> None:
        if self.project is None:
            return
        from hylomorph.core import farm

        if self.project.manifest_path is None:
            self._notice(
                "Render Farm", "Save the project first, on a drive the farm machines can reach."
            )
            return
        jobs = self._batch_jobs or [
            batch.BatchJob(kind)
            for kind in (
                "Align Photos",
                "Build Dense Cloud",
                "Build Model",
                "Build Texture",
                "Save Project",
            )
        ]
        dialog = QDialog(self)
        dialog.setWindowTitle("Submit Batch to Render Farm")
        form = QFormLayout(dialog)
        intro = QLabel(
            f"Runs the batch ({', '.join(j.kind for j in jobs if j.enabled)}) on the project "
            f"{self.project.manifest_path} with the command line on a farm machine: Hylomorph must "
            "be installed there and the project's folder reachable at the same path. Edit the jobs "
            "in Batch Process first."
        )
        intro.setWordWrap(True)
        form.addRow(intro)
        kind = QComboBox(dialog)
        kind.addItems(list(farm.FARMS))
        form.addRow("Farm:", kind)
        name = QLineEdit(f"Hylomorph {self.project.name}", dialog)
        form.addRow("Job name:", name)
        pool = QLineEdit(dialog)
        pool.setPlaceholderText("pool (Deadline) / partition (SLURM), optional")
        form.addRow("Pool:", pool)
        gpus = QSpinBox(dialog)
        gpus.setRange(0, 8)
        gpus.setValue(1)
        form.addRow("GPUs:", gpus)
        exe = QLineEdit(dialog)
        exe.setPlaceholderText(" ".join(farm.executable()))
        exe.setToolTip(
            "The command that starts Hylomorph on the farm machines, if not the same as here"
        )
        form.addRow("Command:", exe)
        submit = QCheckBox(
            "Submit now (deadlinecommand / sbatch on this machine); otherwise only write the files"
        )
        submit.setChecked(True)
        form.addRow(submit)
        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel
        )
        buttons.accepted.connect(dialog.accept)
        buttons.rejected.connect(dialog.reject)
        form.addRow(buttons)
        if dialog.exec() != QDialog.DialogCode.Accepted:
            return
        self.project.save()
        settings = farm.FarmSettings(
            farm=kind.currentText(),
            name=name.text() or "Hylomorph",
            pool=pool.text(),
            gpus=gpus.value(),
            executable=exe.text(),
            submit=submit.isChecked(),
        )
        try:
            job = farm.prepare(self.project.manifest_path, jobs, settings)
        except (OSError, subprocess.SubprocessError) as exc:
            QMessageBox.warning(self, "Render Farm", str(exc))
            return
        state = "Submitted." if job.submitted else "Files written (not submitted)."
        for item in jobs:
            self.tasks.add(
                item.kind,
                "all chunks" if item.all_chunks else self.project.active_chunk.name,
                mode="FARM",
                batch=settings.name,
                note=(
                    f"submitted to {settings.farm}" if job.submitted else f"written to {job.folder}"
                ),
            )
        QMessageBox.information(
            self,
            "Render Farm",
            f"{state}\n\n{job.output}\n\nFolder: {job.folder}\nCommand: {' '.join(job.command)}",
        )
