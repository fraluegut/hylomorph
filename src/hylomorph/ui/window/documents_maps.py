"""Orthomosaics, technical drawings, Drawing Studio and the documents kept under a chunk."""

from __future__ import annotations

import time
from pathlib import Path
from uuid import uuid4

import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QInputDialog, QMessageBox

from hylomorph.core.chunk import ReconstructionStatus
from hylomorph.reconstruction import mapping
from hylomorph.ui import maps
from hylomorph.ui.file_dialogs import pick_folder
from hylomorph.ui.window.base import WindowPart
from hylomorph.ui.window.shared import logger


class DocumentsMixin(WindowPart):
    """Part of MainWindow. Orthomosaics, technical drawings, Drawing Studio and the documents kept under a chunk."""

    def _ortho_estimator(self, chunk, frame, dem_info, dense, sparse, corners):
        """settings -> mapping.OrthoEstimate, from samples of the surfaces
        and the aligned cameras (read once)."""
        rng = np.random.default_rng(0)

        def sample(xyz):
            if xyz is None or len(xyz) == 0:
                return None
            xyz = np.asarray(xyz)
            # the bounds follow the density as the build sees it: keep most points
            return (
                xyz[rng.choice(len(xyz), 3_000_000, replace=False)] if len(xyz) > 3_000_000 else xyz
            )

        samples = {
            "Dense cloud": sample(dense.xyz) if dense is not None else None,
            "Plane": sample(sparse.xyz) if sparse is not None else None,
        }
        counts = {"Dense cloud": len(dense.xyz) if dense is not None else 0}
        mesh_cache: dict[str, np.ndarray | None] = {}

        def mesh_vertices():
            if "v" not in mesh_cache:
                mesh_cache["v"] = None
                if chunk.mesh_path and Path(chunk.mesh_path).is_file():
                    import open3d as o3d

                    vertices = np.asarray(o3d.io.read_triangle_mesh(str(chunk.mesh_path)).vertices)
                    counts["Mesh"] = len(vertices)
                    mesh_cache["v"] = sample(vertices)
            return mesh_cache["v"]

        from hylomorph.reconstruction.masks import alignment_names, photo_size

        cameras = []
        names = alignment_names(chunk)
        for pose in self._camera_poses.get(chunk.id) or []:
            image_id = names.get(pose.image_name)
            try:
                width = photo_size(chunk, image_id)[0] if image_id in chunk.images else pose.width
            except OSError:
                width = pose.width
            cameras.append(
                mapping.EstimateCamera(
                    np.asarray(pose.center, dtype=np.float64),
                    np.asarray(pose.world_from_cam, dtype=np.float64),
                    pose.width,
                    pose.height,
                    pose.focal,
                    width / max(pose.width, 1),
                )
            )
        voxel = self._mat_sites.voxel if self._mat_sites is not None else None

        def estimate(settings: mapping.OrthoSettings) -> mapping.OrthoEstimate:
            if settings.surface == "Mesh":
                points = mesh_vertices()
            elif settings.surface == "DEM" and dem_info is not None:
                points = (
                    samples["Dense cloud"]
                    if samples["Dense cloud"] is not None
                    else samples["Plane"]
                )
                if points is None:
                    points = sample(
                        frame.to_cloud(
                            np.array(
                                [
                                    [*dem_info.bounds[:2], dem_info.zmin],
                                    [*dem_info.bounds[2:], dem_info.zmax],
                                ]
                            )
                        )
                    )
            else:
                points = samples.get(settings.surface)
            if points is None:
                points = samples["Plane"]
            if points is None:
                raise ValueError("No surface to estimate from")
            return mapping.estimate_orthomosaic(
                points,
                frame,
                cameras,
                settings,
                corners,
                counts.get(settings.surface, len(points)),
                voxel,
            )

        return estimate

    def _ortho_folder(self, chunk, name: str) -> Path:
        """maps/<chunk>/orthomosaics/<name>, never an existing one."""
        root = self.project.processing_dir / "maps" / chunk.id / "orthomosaics"
        clean = (
            "".join(c if c.isalnum() or c in " -_()" else "_" for c in name).strip()
            or "Orthomosaic"
        )
        folder, n = root / clean, 2
        while folder.exists():
            folder, n = root / f"{clean} ({n})", n + 1
        return folder

    def _on_ortho_built(self, result: mapping.OrthoResult) -> None:
        chunk = self.project.active_chunk if self.project else None
        if chunk is None:
            return
        info = result.info
        units = mapping.MapFrame.from_json(info.frame).units
        chunk.orthomosaics = [
            *self._ortho_entries(chunk),
            self._ortho_entry(result.out_dir, info, units),
        ]
        chunk.ortho_path = str(result.out_dir)
        self._commit(f"Build Orthomosaic ({info.name})")
        self._update_action_states()
        self.statusBar().showMessage(
            f"{info.name}: {info.width:,} × {info.height:,} at {info.resolution:g} {units}/pixel from "
            f"{info.photos_used} photos, {maps.human_bytes(info.bytes)}",
            15000,
        )
        if self._orthos_dialog is not None:
            self._orthos_dialog.set_entries(self._ortho_entries(chunk))
        if self._batch is None:
            self._open_orthomosaic(chunk.orthomosaics[-1])

    @staticmethod
    def _ortho_entry(out_dir: Path, info: mapping.OrthoInfo, units: str) -> dict:
        return {
            "id": uuid4().hex[:8],
            "name": info.name or "Orthomosaic",
            "view": info.view,
            "path": str(out_dir),
            "surface": info.surface,
            "created": time.strftime("%Y-%m-%d %H:%M"),
            "format": info.format,
            "resolution": info.resolution,
            "units": units,
            "width": info.width,
            "height": info.height,
            "bytes": info.bytes,
        }

    def _ortho_entries(self, chunk) -> list[dict]:
        """The chunk's orthomosaics; one built before the list existed
        (ortho_path only) shows as a Top view."""
        entries = list(chunk.orthomosaics) if chunk is not None else []
        if (
            chunk is not None
            and chunk.ortho_path
            and not any(e["path"] == chunk.ortho_path for e in entries)
        ):
            directory = self._map_dir(chunk, "ortho")
            if directory is not None:
                try:
                    info = mapping.load_ortho_info(directory)
                    units = mapping.MapFrame.from_json(info.frame).units
                    entry = self._ortho_entry(directory, info, units)
                    entry["name"] = info.name or "Orthomosaic Top view"
                    entries.insert(0, entry)
                except (OSError, ValueError, TypeError, KeyError):
                    pass
        return entries

    def _show_orthomosaics(self) -> None:
        chunk = self.project.active_chunk if self.project else None
        if chunk is None:
            return
        if self._orthos_dialog is not None:
            self._orthos_dialog.set_entries(self._ortho_entries(chunk))
            self.documents.setCurrentWidget(self._orthos_dialog)
            return
        dialog = maps.OrthomosaicsDialog(
            self,
            self._ortho_entries(chunk),
            self._open_orthomosaic,
            self._export_orthomosaic,
            self._rename_orthomosaic,
            self._delete_orthomosaic,
            self._build_orthomosaic,
            lambda entry: self._open_file(Path(entry["path"])),
            self._technical_drawing,
        )
        dialog.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        dialog.destroyed.connect(lambda *_a: setattr(self, "_orthos_dialog", None))
        self._orthos_dialog = dialog
        self.documents.open(f"orthos:{chunk.id}", dialog, "Orthomosaics")

    def _technical_drawing(self, entry: dict | None = None) -> None:
        """Lines and 45° shadows of an orthomosaic (the one given, the one
        selected in Orthomosaics, else the newest seen from a side)."""
        chunk = self.project.active_chunk if self.project else None
        title = "Technical Drawing"
        if chunk is None:
            return
        if entry is None:
            entries = [e for e in self._ortho_entries(chunk) if Path(e.get("path", "")).is_dir()]
            selected = self._orthos_dialog.selected() if self._orthos_dialog is not None else None
            sides = [e for e in entries if e.get("view", "Top") != "Top"]
            entry = selected or (sides or entries or [None])[-1]
        if entry is None:
            self._notice(
                title,
                "Build an orthomosaic first: stand in front of what to draw, then Build "
                "Orthomosaic… seen from the Current view, on the model.",
            )
            return
        settings = maps.ask_drawing_settings(self, entry.get("name", "the orthomosaic"))
        if settings is None:
            return
        from hylomorph.reconstruction import drawing

        has_mesh = (
            chunk.mesh_status == ReconstructionStatus.BUILT
            and bool(chunk.mesh_path)
            and Path(chunk.mesh_path).is_file()
        )
        dense = self._dense_clouds.get(chunk.id)
        out = Path(entry["path"]) / self._version_name("drawing")
        self._drawing_entry = entry
        self._run_stage(
            title,
            drawing.make_drawing,
            (Path(entry["path"]), out, settings),
            self._on_drawing_made,
            kwargs={
                "mesh_path": Path(chunk.mesh_path) if has_mesh else None,
                "points": dense.xyz if dense is not None and not has_mesh else None,
            },
            estimate=(
                "drawing",
                3.0 + entry.get("width", 2000) * entry.get("height", 2000) * 1.5e-6,
            ),
        )

    def _drawing_view(self):
        """The viewport's camera in model coordinates (drawing_studio.ViewSpec)."""
        from hylomorph.reconstruction import drawing_studio as ds

        opts = self.viewport.gl_view.opts
        rotation, translation = (
            np.asarray(a, dtype=np.float64) for a in self.viewport.display_transform()
        )
        rows = mapping.view_axes(float(opts["elevation"]), float(opts["azimuth"])) @ rotation
        camera = self.viewport.gl_view.cameraPosition()
        eye = rotation.T @ (np.array([camera.x(), camera.y(), camera.z()]) - translation)
        chunk = self.project.active_chunk if self.project else None
        centres = (
            [p.center for p in self._camera_poses.get(chunk.id, [])] if chunk is not None else []
        )
        return ds.ViewSpec(
            rows,
            eye,
            rotation.T @ np.array([0.0, 0.0, 1.0]),
            np.asarray(centres, dtype=np.float64) if centres else None,
        )

    def _drawing_studio(self, settings=None, studio=None) -> None:
        """Drawing Studio: from the textured model (else the mesh), seen
        square to the façade before the viewport's camera."""
        from hylomorph.reconstruction import drawing_studio as ds

        chunk = self.project.active_chunk if self.project else None
        title = "Drawing Studio"
        if chunk is None:
            return
        texture_dir, mesh = self._studio_sources(chunk)
        if texture_dir is None and mesh is None:
            self._notice(
                title,
                "Build a model first (Build Model; Build Texture gives the drawing its photo and "
                "lets the AI recognise the parts). Then turn the view toward what to draw.",
            )
            return
        view = studio.view if studio is not None else self._drawing_view()
        settings = settings or ds.StudioSettings()
        self._studio_target = studio
        self._run_stage(
            title,
            ds.open_studio,
            (texture_dir, mesh, view, settings),
            self._on_studio_ready,
            kwargs={"model": studio.model if studio is not None else None},
            estimate=("drawing_studio", 12.0 + 25.0 * (settings.long_side / 2400) ** 2),
        )

    @staticmethod
    def _studio_sources(chunk) -> tuple[Path | None, Path | None]:
        """(textured model folder, mesh) a studio draws from."""
        texture_dir = Path(chunk.texture_dir) if chunk.texture_dir else None
        if texture_dir is not None and not (texture_dir / "viewport.npz").is_file():
            texture_dir = None
        mesh = (
            Path(chunk.mesh_path) if chunk.mesh_path and Path(chunk.mesh_path).is_file() else None
        )
        return texture_dir, mesh

    def _studio_page_of(self, studio):
        """The open studio tab showing `studio`."""
        from hylomorph.ui.drawing_studio import DrawingStudio

        for i in range(self.documents.count()):
            page = self.documents.widget(i)
            if isinstance(page, DrawingStudio) and page.studio is studio:
                return page
        return None

    def _on_studio_ready(self, studio) -> None:
        def show() -> None:
            target = self._studio_target
            page = self._studio_page_of(target) if target is not None else None
            if page is not None:  # drawn again from another view: the same studio, its tab
                page.set_studio(studio)
                self.documents.setCurrentWidget(page)
                return
            chunk = self.project.active_chunk
            out = (
                Path(chunk.alignment_dir or self.project.processing_dir)
                / "drawings"
                / self._version_name("studio")
            )
            entry = self._keep_drawing("studio", "Drawing Studio", out)
            self._show_studio(studio, out, entry["name"])

        self._after_stage = show

    def _show_studio(self, studio, folder: Path, name: str, look=None) -> None:
        from hylomorph.ui.drawing_studio import DrawingStudio

        chunk = self.project.active_chunk
        page = DrawingStudio(
            self,
            studio,
            chunk.name,
            lambda s, st: self._drawing_studio(s, st),
            folder,
            self._open_file,
            self._find_studio_shapes,
            open_tab=self.documents.open,
            look=look,
        )
        page.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        self.documents.open(f"studio:{folder}", page, name, str(folder))

    def _find_studio_shapes(self, studio) -> None:
        """Closed shapes of the studio's view (SAM 2), shown when found."""
        from hylomorph.reconstruction import drawing_studio as ds

        def done(shapes) -> None:
            def show() -> None:
                page = self._studio_page_of(studio)
                if page is not None:
                    page.set_shapes(shapes)
                    self.documents.setCurrentWidget(page)

            self._after_stage = show

        cam = studio.layers.render.camera
        self._run_stage(
            "Finding the shapes",
            ds.find_studio_shapes,
            (studio,),
            done,
            estimate=("studio_shapes", 90.0 + 220.0 * cam.width * cam.height / 2400**2),
        )

    def _on_drawing_made(self, result) -> None:
        entry = getattr(self, "_drawing_entry", None) or {}
        logger.info(
            "Technical drawing: %s × %s px, depth from the %s, in %s",
            result.width,
            result.height,
            result.counts.get("depth_from"),
            result.out_dir,
        )
        name = f"Drawing of {entry.get('name', 'the orthomosaic')}"
        self._keep_drawing("drawing", name, Path(result.out_dir), entry.get("id"))
        self._after_stage = lambda: self._show_drawing(result.out_dir, name)

    def _show_drawing(self, folder: Path, title: str) -> None:
        if self.documents.focus(f"drawing:{folder}") is not None:
            return
        viewer = maps.DrawingViewer(self, folder, title, self._open_file)
        viewer.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        self.documents.open(f"drawing:{folder}", viewer, title, str(folder))

    def _keep_drawing(self, kind: str, name: str, folder: Path, source: str | None = None) -> dict:
        """Record a drawing in the active chunk (shown in the workspace)."""
        import uuid

        chunk = self.project.active_chunk
        for e in chunk.drawings:
            if e["path"] == str(folder):
                return e
        taken = {e["name"] for e in chunk.drawings}
        base, k = name, 2
        while name in taken:
            name, k = f"{base} ({k})", k + 1
        entry = {
            "id": uuid.uuid4().hex[:8],
            "kind": kind,
            "name": name,
            "path": str(folder),
            "created": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "source": source,
        }
        chunk.drawings = [*chunk.drawings, entry]
        self._commit(f"Keep {name}")
        self.workspace_panel.refresh(self.project)
        return entry

    def _drawing_entry_of(self, chunk, drawing_id: str) -> dict | None:
        return next((e for e in chunk.drawings if e["id"] == drawing_id), None)

    def _open_kept_drawing(self, chunk_id: str, drawing_id: str) -> None:
        chunk = self.project.manifest.chunks.get(chunk_id) if self.project else None
        entry = self._drawing_entry_of(chunk, drawing_id) if chunk is not None else None
        if entry is None:
            return
        folder = Path(entry["path"])
        if entry["kind"] == "drawing":
            if not folder.is_dir():
                QMessageBox.warning(self, entry["name"], f"Its files are gone: {folder}")
                return
            self._show_drawing(folder, entry["name"])
            return
        if self.documents.focus(f"studio:{folder}") is not None:
            return
        from hylomorph.reconstruction import studio_session

        if not studio_session.exists(folder):
            QMessageBox.warning(self, entry["name"], f"Its saved session is gone: {folder}")
            return
        if chunk.id != self.project.manifest.active_chunk_id:
            self._activate_chunk(chunk.id)
        texture_dir, mesh = self._studio_sources(chunk)
        self._studio_target = None
        self._studio_reopen = entry
        self._run_stage(
            f"Opening {entry['name']}",
            studio_session.open_saved,
            (folder, texture_dir, mesh),
            self._on_saved_studio_ready,
            estimate=("studio_open", 8.0),
        )

    def _on_saved_studio_ready(self, result) -> None:
        studio, look = result
        entry = self._studio_reopen
        self._after_stage = lambda: self._show_studio(
            studio, Path(entry["path"]), entry["name"], look
        )

    def _rename_kept_drawing(self, chunk_id: str, drawing_id: str) -> None:
        chunk = self.project.manifest.chunks.get(chunk_id) if self.project else None
        entry = self._drawing_entry_of(chunk, drawing_id) if chunk is not None else None
        if entry is None:
            return
        name, ok = QInputDialog.getText(self, "Rename", "Name:", text=entry["name"])
        name = name.strip()
        if not ok or not name or name == entry["name"]:
            return
        chunk.drawings = [
            dict(e, name=name) if e["id"] == drawing_id else e for e in chunk.drawings
        ]
        self._commit(f"Rename {entry['name']} to {name}")
        self.workspace_panel.refresh(self.project)
        key = ("studio:" if entry["kind"] == "studio" else "drawing:") + entry["path"]
        page = self.documents.find(key)
        if page is not None:
            self.documents.retitle(page, name)

    def _remove_kept_drawing(self, chunk_id: str, drawing_id: str) -> None:
        chunk = self.project.manifest.chunks.get(chunk_id) if self.project else None
        entry = self._drawing_entry_of(chunk, drawing_id) if chunk is not None else None
        if entry is None:
            return
        answer = QMessageBox.question(
            self,
            "Remove drawing",
            f"Remove “{entry['name']}” from the chunk? (Undo brings it back.)",
        )
        if answer != QMessageBox.StandardButton.Yes:
            return
        key = ("studio:" if entry["kind"] == "studio" else "drawing:") + entry["path"]
        page = self.documents.find(key)
        if page is not None:
            self.documents.close_tab(self.documents.indexOf(page))
        chunk.drawings = [e for e in chunk.drawings if e["id"] != drawing_id]
        self._commit(f"Remove {entry['name']}")
        self.workspace_panel.refresh(self.project)

    def _open_document(self, chunk_id: str, kind: str, ident: str) -> None:
        """A document of a chunk, from the workspace, in a tab."""
        if self.project is None or chunk_id not in self.project.manifest.chunks:
            return
        if kind in ("studio", "drawing"):
            self._open_kept_drawing(chunk_id, ident)
            return
        if chunk_id != self.project.manifest.active_chunk_id:
            self._activate_chunk(chunk_id)
        if kind == "ortho":
            self._open_kept_ortho(chunk_id, ident)
        elif kind == "orthos":
            self._show_orthomosaics()
        elif kind == "map":
            self._show_map()

    def _open_kept_ortho(self, chunk_id: str, ortho_id: str) -> None:
        chunk = self.project.manifest.chunks.get(chunk_id) if self.project else None
        if chunk is None:
            return
        if chunk.id != self.project.manifest.active_chunk_id:
            self._activate_chunk(chunk.id)
        entry = next((e for e in self._ortho_entries(chunk) if e["id"] == ortho_id), None)
        if entry is not None:
            self._open_orthomosaic(entry)

    def _open_orthomosaic(self, entry: dict) -> None:
        path = Path(entry["path"])
        if not (path / "ortho.json").is_file():
            QMessageBox.warning(self, "Orthomosaic", "Its files are gone (freed from disk?).")
            return
        chunk = self.project.active_chunk if self.project else None
        dem_dir = self._map_dir(chunk, "dem") if entry.get("view", "Top") == "Top" else None
        if self.documents.focus(f"ortho:{path}") is not None:
            return
        viewer = maps.MapViewer(self, dem_dir, path, pick_folder, chunk.name if chunk else "map")
        viewer.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        viewer.open_tab = self.documents.open
        self.documents.open(f"ortho:{path}", viewer, entry.get("name", "Orthomosaic"), str(path))

    def _export_orthomosaic(self, entry: dict) -> None:
        chunk = self.project.active_chunk if self.project else None
        path = Path(entry["path"])
        if chunk is None or not (path / "ortho.json").is_file():
            return
        folder = pick_folder(self, "Export to folder")
        if folder is None:
            return
        name = "".join(
            c if c.isalnum() or c in "-_" else "_" for c in f"{chunk.name}_{entry['name']}"
        )
        try:
            written = mapping.export_orthomosaic(path, folder, name)
        except (OSError, ValueError) as exc:
            QMessageBox.warning(self, "Export", f"Could not export: {exc}")
            return
        self.statusBar().showMessage(
            f"Exported {', '.join(p.name for p in written)} to {folder}", 15000
        )

    def _rename_orthomosaic(self, entry: dict, name: str) -> None:
        chunk = self.project.active_chunk if self.project else None
        if chunk is None:
            return
        chunk.orthomosaics = [
            dict(e, name=name) if e["id"] == entry["id"] else e for e in self._ortho_entries(chunk)
        ]
        self._commit(f"Rename orthomosaic to {name}")
        self.workspace_panel.refresh(self.project)
        if self._orthos_dialog is not None:
            self._orthos_dialog.set_entries(self._ortho_entries(chunk))

    def _delete_orthomosaic(self, entry: dict) -> None:
        chunk = self.project.active_chunk if self.project else None
        if chunk is None:
            return
        answer = QMessageBox.question(
            self,
            "Delete orthomosaic",
            f"Delete “{entry['name']}” from the chunk? (Undo brings it back.)",
        )
        if answer != QMessageBox.StandardButton.Yes:
            return
        rest = [e for e in self._ortho_entries(chunk) if e["id"] != entry["id"]]
        chunk.orthomosaics = rest
        if chunk.ortho_path == entry["path"]:
            chunk.ortho_path = rest[-1]["path"] if rest else None
        self._commit(f"Delete orthomosaic {entry['name']}")
        self.workspace_panel.refresh(self.project)
        page = self.documents.find(f"ortho:{entry['path']}")
        if page is not None:
            self.documents.close_tab(self.documents.indexOf(page))
        self._update_action_states()
        if self._orthos_dialog is not None:
            self._orthos_dialog.set_entries(self._ortho_entries(chunk))

    def _show_map(self) -> None:
        chunk = self.project.active_chunk if self.project else None
        dem_dir, ortho_dir = self._map_dir(chunk, "dem"), self._map_dir(chunk, "ortho")
        if dem_dir is None and ortho_dir is None:
            QMessageBox.information(self, "Map", "Build a DEM (Workflow > Build DEM) first.")
            return
        if self.documents.focus(f"map:{chunk.id}") is not None:
            return
        viewer = maps.MapViewer(self, dem_dir, ortho_dir, pick_folder, chunk.name)
        viewer.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        viewer.open_tab = self.documents.open
        self.documents.open(f"map:{chunk.id}", viewer, "Map (DEM)")

    def _export_map(self, kind: str) -> None:
        chunk = self.project.active_chunk if self.project else None
        source = self._map_dir(chunk, kind)
        if source is None:
            return
        folder = pick_folder(self, "Export to folder")
        if folder is None:
            return
        name = f"{chunk.name}_{'dem' if kind == 'dem' else 'orthomosaic'}"
        try:
            written = (
                mapping.export_raster(source / "dem.tif", folder, name)
                if kind == "dem"
                else mapping.export_orthomosaic(source, folder, name)
            )
        except (OSError, ValueError) as exc:
            QMessageBox.warning(self, "Export", f"Could not export: {exc}")
            return
        self.statusBar().showMessage(
            f"Exported {', '.join(p.name for p in written)} to {folder}", 15000
        )
