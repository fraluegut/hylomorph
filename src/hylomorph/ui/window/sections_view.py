"""Sections (plans and vertical sections) and the elements detected on them."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QApplication, QMessageBox

from hylomorph import ai
from hylomorph.core.chunk import ReconstructionStatus
from hylomorph.reconstruction import mapping, materials
from hylomorph.ui.window.base import WindowPart


class SectionsMixin(WindowPart):
    """Part of MainWindow. Sections (plans and vertical sections) and the elements detected on them."""

    def _show_sections(self) -> None:
        dock = self._docks["sections"]
        first = not dock.isVisible() and not getattr(self, "_sections_shown", False)
        dock.show()
        dock.raise_()
        if first and not dock.isFloating():
            # Room to draw: the whole right column, wide.
            self._sections_shown = True
            self.resizeDocks([dock], [max(720, self.width() // 3)], Qt.Orientation.Horizontal)
            self.resizeDocks([dock], [int(self.height() * 0.7)], Qt.Orientation.Vertical)
        self._refresh_sections(force=True)

    def _sections_visibility(self, visible: bool) -> None:
        if visible:
            self._refresh_sections()
        else:
            self._section_overlay(None)

    def _section_scene(self, chunk):
        """The model and the dense cloud in the map frame, for cutting."""
        from scipy.spatial import cKDTree

        from hylomorph.ui.sections_panel import SectionScene

        frame = self._map_frame(chunk)
        dense = self._dense_clouds.get(chunk.id)
        vertices = faces = points = colours = mesh = keep_points = None
        if (
            chunk.mesh_status == ReconstructionStatus.BUILT
            and chunk.mesh_path
            and Path(chunk.mesh_path).is_file()
        ):
            mesh = self.viewport._load_mesh(str(chunk.mesh_path))
            if mesh is not None:
                vertices, faces = frame.to_plane(mesh[0]), mesh[1]
        if dense is not None and len(dense.xyz):
            xyz, rgb = np.asarray(dense.xyz), np.asarray(dense.rgb)
            keep_points = np.arange(len(xyz))
            region = self.viewport.points_in_region(xyz)
            if region is not None and region.any():
                keep_points = keep_points[region]
            if len(keep_points) > 4_000_000:
                keep_points = np.sort(
                    np.random.default_rng(0).choice(keep_points, 4_000_000, replace=False)
                )
            xyz, rgb = xyz[keep_points], rgb[keep_points]
            points, colours = frame.to_plane(xyz), rgb
        if vertices is None and points is None:
            return None
        shown = points if points is not None else vertices
        sample = shown[
            np.random.default_rng(1).choice(len(shown), min(len(shown), 20000), replace=False)
        ]
        spacing = (
            float(np.median(cKDTree(sample).query(sample, k=2)[0][:, 1]))
            * math.sqrt(len(sample) / max(len(shown), 1))
            if len(sample) > 2
            else 0.01
        )
        lo, hi = np.percentile(shown, 0.5, axis=0), np.percentile(shown, 99.5, axis=0)
        scene = SectionScene(
            vertices,
            faces,
            points,
            colours,
            max(spacing, 1e-6),
            frame.units,
            float(np.percentile(shown[:, 2], 1)),
            lo,
            hi,
            chunk.name,
            self._main_direction(vertices, faces) if vertices is not None else None,
        )
        self._shape_classes(
            scene,
            mesh[2] if vertices is not None else None,
            dense.normals if dense is not None else None,
            frame,
            keep_points,
        )
        return scene

    @staticmethod
    def _shape_classes(scene, vertex_colours, cloud_normals, frame, keep_points) -> None:
        """What each face and point is from its shape alone: upright wall,
        flat low floor, high roof, green vegetation."""
        from hylomorph.reconstruction import elements
        from hylomorph.reconstruction import sections as sc

        unit = 1.0 if scene.units == "m" else scene.spacing / 0.02
        shown = scene.points if scene.points is not None else scene.vertices
        ground = elements.ground_heights(shown, 0.5 * unit, 30.0 * unit)
        if scene.vertices is not None:
            tri = scene.vertices[scene.faces]
            centre = tri.mean(axis=1)
            normal = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
            normal /= np.maximum(np.linalg.norm(normal, axis=1), 1e-12)[:, None]
            colour = (
                np.asarray(vertex_colours)[scene.faces].mean(axis=1)
                if vertex_colours is not None
                else None
            )
            scene.face_class = sc.geometric_classes(
                normal, colour, centre[:, 2] - ground(centre), unit
            )
            vertex_class = np.full(len(scene.vertices), sc.CLASS_INDEX["other"], np.int8)
            vertex_class[scene.faces.ravel()] = np.repeat(scene.face_class, 3)
            scene.vertex_class = vertex_class
        if scene.points is not None:
            normals = None
            if cloud_normals is not None and keep_points is not None:
                normals = (
                    np.asarray(cloud_normals)[keep_points] @ np.asarray(frame.linear, np.float64).T
                )
                normals /= np.maximum(np.linalg.norm(normals, axis=1), 1e-12)[:, None]
            scene.point_class = sc.geometric_classes(
                normals, scene.colours, scene.points[:, 2] - ground(scene.points), unit
            )

    @staticmethod
    def _main_direction(vertices: np.ndarray, faces: np.ndarray) -> float | None:
        """The walls' main direction (degrees from east): the peak of the
        horizontal face normals, folded to 90°, weighted by area."""
        tri = vertices[faces]
        normal = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
        area = np.linalg.norm(normal, axis=1)
        unit = normal / np.maximum(area, 1e-12)[:, None]
        wall = np.abs(unit[:, 2]) < 0.3
        if wall.sum() < 10:
            return None
        angle = np.degrees(np.arctan2(unit[wall, 1], unit[wall, 0])) % 90
        hist, edges = np.histogram(angle, bins=90, range=(0, 90), weights=area[wall])
        smooth = hist + np.roll(hist, 1) + np.roll(hist, -1)
        peak = float(edges[int(np.argmax(smooth))] + 0.5)
        return (peak + 90) % 180 - 90  # the walls run across their normals

    def _refresh_sections(self, force: bool = False) -> None:
        dock = self._docks.get("sections") if hasattr(self, "_docks") else None
        if dock is None or not dock.isVisible():
            return
        chunk = self.project.active_chunk if self.project else None
        if chunk is None:
            self.sections_panel.set_scene(None)
            self._sections_key = None
            return
        dense = self._dense_clouds.get(chunk.id)
        frame = self._map_frame(chunk)
        key = (chunk.id, id(dense), chunk.mesh_path, frame.linear.tobytes(), frame.offset.tobytes())
        if not force and key == self._sections_key:
            return
        QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        try:
            scene = self._section_scene(chunk)
        finally:
            QApplication.restoreOverrideCursor()
        self._sections_key = key
        self._section_frame = frame
        self.sections_panel.classify = None
        self.sections_panel.set_scene(scene, chunk.sections)
        self._apply_elements(chunk)

    def _apply_elements(self, chunk) -> None:
        """Colour the sections by the chunk's building elements, when found
        on the dense cloud in use."""
        from hylomorph.reconstruction import elements

        path = chunk.elements_path
        if (
            not path
            or not Path(path).is_file()
            or chunk.elements_cloud_path != chunk.dense_cloud_path
        ):
            self.sections_panel.set_elements(None, "")
            return
        cached = getattr(self, "_elements_cache", None)
        if cached is None or cached[0] != path:
            emap = elements.ElementMap.load(Path(path))
            cached = (path, elements.SectionStyler(emap))
            self._elements_cache = cached
        styler = cached[1]
        panel = self.sections_panel
        scene = panel.scene_data
        if scene is not None and scene.classes_from != "photos":
            # The photos' elements replace the shape's, where a site is near.
            from hylomorph.reconstruction import sections as sc

            QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
            try:
                if scene.vertices is not None:
                    tri = scene.vertices[scene.faces]
                    found = styler.labels_at(tri.mean(axis=1))
                    scene.face_class = np.where(found >= 0, found, scene.face_class).astype(np.int8)
                    vertex_class = scene.vertex_class.copy()
                    vertex_class[scene.faces.ravel()] = np.repeat(scene.face_class, 3)
                    scene.vertex_class = vertex_class
                if scene.points is not None:
                    found = styler.labels_at(scene.points)
                    scene.point_class = np.where(found >= 0, found, scene.point_class).astype(
                        np.int8
                    )
                scene.classes_from = "photos"
                assert sc.CLASS_KEYS == tuple(elements.KEYS)
            finally:
                QApplication.restoreOverrideCursor()

        def classify(cut, section, _source, classes):
            return styler.mark(cut, section, classes)

        panel.set_elements(classify, styler.emap.summary())

    def _detect_elements(self) -> None:
        from hylomorph.reconstruction import elements

        chunk = self.project.active_chunk if self.project else None
        title = "Recognise Elements"
        if chunk is None:
            return
        if not ai.is_available():
            QMessageBox.information(self, title, ai.missing_reason())
            return
        dense = self._dense_clouds.get(chunk.id)
        if dense is None or chunk.dense_cloud_status != ReconstructionStatus.BUILT:
            QMessageBox.information(
                self, title, "Build the dense cloud first: elements are found on its points."
            )
            return
        if not chunk.sparse_model_dir or not chunk.alignment_image_dir:
            QMessageBox.information(self, title, "Needs the alignment (Align Photos).")
            return
        reuse = (
            chunk.materials_features_path
            and chunk.materials_cloud_path == chunk.dense_cloud_path
            and Path(chunk.materials_features_path).is_file()
        )
        work = self.project.processing_dir / "elements" / chunk.id / self._version_name("elements")
        self._elements_target = (chunk.id, chunk.dense_cloud_path)
        if not self._ai_models_cached():
            self.console_panel.append_stage(
                "First use: downloading the DINOv2 and SigLIP 2 models (~5 GB, once) — this adds a few minutes."
            )
        images = chunk.camera_count_aligned or len(chunk.images)
        self._run_stage(
            title,
            elements.detect_elements,
            (
                dense.xyz,
                dense.rgb,
                self._map_frame(chunk),
                Path(chunk.sparse_model_dir),
                Path(chunk.alignment_image_dir),
                work,
            ),
            self._on_elements_detected,
            kwargs={"features_path": Path(chunk.materials_features_path) if reuse else None},
            estimate=("elements", materials.estimate_seconds(images, cached=bool(reuse)) + 30),
        )

    def _on_elements_detected(self, result) -> None:
        emap, path, features = result
        chunk = self.project.active_chunk if self.project else None
        if chunk is None or (chunk.id, chunk.dense_cloud_path) != getattr(
            self, "_elements_target", None
        ):
            return
        chunk.elements_path = str(path)
        chunk.elements_cloud_path = chunk.dense_cloud_path
        if (
            not chunk.materials_features_path
            or chunk.materials_cloud_path != chunk.dense_cloud_path
        ):
            # The same photo features serve Detect Materials later.
            chunk.materials_features_path = str(features)
            chunk.materials_cloud_path = chunk.dense_cloud_path
        self._commit("Recognise Elements")
        self.console_panel.append_stage(f"Elements: {emap.summary()}")
        self._apply_elements(chunk)

    def _sections_edited(self, sections: list) -> None:
        chunk = self.project.active_chunk if self.project else None
        if chunk is None or chunk.sections == sections:
            return
        chunk.sections = sections
        self.project.mark_dirty()

    def _section_overlay(self, shapes) -> None:
        if shapes is None:
            self.viewport.set_plan_overlay([], np.zeros((0, 2, 3)), None, 0.0)
            self.viewport.set_section(None)
            return
        frame = getattr(self, "_section_frame", None)
        if frame is None:
            return
        segments = shapes["segments"]
        self.viewport.set_plan_overlay(
            [],
            frame.to_cloud(segments.reshape(-1, 3)).reshape(-1, 2, 3),
            frame.to_cloud(shapes["quad"]),
            1.0,
        )
        if shapes["settled"]:
            if shapes["clip"] is None:
                self.viewport.set_section(None)
            else:
                point, normal = shapes["clip"]
                self.viewport.set_section(
                    frame.to_cloud(point[None])[0],
                    np.asarray(frame.linear, dtype=np.float64).T @ normal,
                )

    def _current_view_axes(self, frame: mapping.MapFrame) -> np.ndarray | None:
        """The viewport camera's rows (right, up, toward) in the map frame."""
        try:
            opts = self.viewport.gl_view.opts
            rows = mapping.view_axes(float(opts["elevation"]), float(opts["azimuth"]))
            rotation, _t = self.viewport.display_transform()
            return mapping.rows_in_frame(frame, rows @ np.asarray(rotation, dtype=np.float64))
        except (AttributeError, KeyError, ValueError, np.linalg.LinAlgError):
            return None
