"""Materials: detection, painting, classes, PBR textures and export to Blender."""

from __future__ import annotations

import re
import time
from pathlib import Path
from uuid import uuid4

import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtGui import QPixmap
from PySide6.QtWidgets import (
    QDialog,
    QDialogButtonBox,
    QGridLayout,
    QLabel,
    QMessageBox,
    QScrollArea,
    QVBoxLayout,
    QWidget,
)

from hylomorph import ai
from hylomorph.core.chunk import ReconstructionStatus
from hylomorph.reconstruction import export, materials, pbr
from hylomorph.ui.file_dialogs import pick_folder
from hylomorph.ui.window.base import WindowPart
from hylomorph.ui.window.shared import DETAIL_MIN_CONFIDENCE, logger


class MaterialsMixin(WindowPart):
    """Part of MainWindow. Materials: detection, painting, classes, PBR textures and export to Blender."""

    def _sync_materials(self, chunk) -> None:
        """Load the chunk's material files when they changed (open, undo)."""
        paths = (
            (chunk.materials_features_path, chunk.materials_labels_path) if chunk else (None, None)
        )
        if paths == self._mat_paths:
            if (chunk.materials_pbr_dir if chunk else None) != self._detail[0]:
                self._update_material_source()
            return
        self._mat_paths = paths
        features, labels = paths
        try:
            if features is None or labels is None:
                raise FileNotFoundError
            if self._mat_sites is None or features != getattr(self._mat_sites, "_path", None):
                self._mat_sites = materials.SiteFeatures.load(Path(features))
                self._mat_sites._path = features  # type: ignore[attr-defined]
                self._mat_point_site = None
                self._mat_tree = None
            self._mat_map = materials.MaterialMap.load(Path(labels))
        except (OSError, KeyError, ValueError):
            self._mat_sites = self._mat_map = None
            self._mat_point_site = None
            self._mat_tree = None
            self.act_show_materials.setChecked(False)
            if self.viewport.tool_mode == "paint":
                self.act_navigate.trigger()
        self.materials_panel.set_map(self._mat_map)
        self._update_material_source()

    def _update_material_source(self) -> None:
        """Hand Material Shading the current materials and, when PBR
        textures were built, their normal maps."""
        project = getattr(self, "project", None)
        chunk = project.active_chunk if project else None
        folder = chunk.materials_pbr_dir if chunk else None
        if folder != self._detail[0]:
            self._detail = (folder, *self._load_detail(folder))
        self.viewport.set_material_source(self._vertex_materials, self._detail[1])

    @staticmethod
    def _load_detail(folder: str | None) -> tuple[np.ndarray | None, dict]:
        """Normal-map atlas of the PBR textures in `folder` and, per
        material name, its layer and repeats per model unit."""
        import json

        from PIL import Image

        from hylomorph.ui.textured_mesh_item import detail_atlas

        if not folder:
            return None, {}
        try:
            data = json.loads((Path(folder) / "materials.json").read_text())
            maps, layers = [], {}
            for item in data["materials"]:
                path = Path(folder) / item["folder"] / item["maps"]["normal"]
                if not path.is_file() or not item.get("tile_size"):
                    continue
                with Image.open(path) as im:
                    maps.append(np.asarray(im.convert("RGB")))
                layers[item["name"]] = (len(maps) - 1, 1.0 / float(item["tile_size"]))
        except (OSError, KeyError, ValueError, TypeError) as exc:
            logger.warning("PBR normal maps not loaded from %s: %s", folder, exc)
            return None, {}
        return (detail_atlas(maps) if maps else None), layers

    def _vertex_materials(self, xyz: np.ndarray) -> np.ndarray | None:
        """Roughness and metallic of the model's vertices, from the
        detected materials (Material Shading), and the PBR normal map
        (layer, repeats per unit) of confidently labelled ones."""
        if self._mat_sites is None or self._mat_map is None:
            return None
        values, label, conf = materials.vertex_materials(
            self._mat_sites, self._mat_map, xyz, with_labels=True
        )
        layers = self._detail[2]
        if self._detail[1] is None or not layers:
            return values
        table = np.array(
            [layers.get(m.name, (-1.0, 0.0)) for m in self._mat_map.materials] + [(-1.0, 0.0)],
            dtype=np.float32,
        )
        ok = (label >= 0) & (conf >= DETAIL_MIN_CONFIDENCE)
        detail = table[np.where(ok, label, len(table) - 1)]
        return np.concatenate([values, detail], axis=1)

    def _material_point_site(self, cloud) -> np.ndarray | None:
        if cloud is None or self._mat_sites is None:
            return None
        if (
            self._mat_point_site is not None
            and self._mat_point_site[0] == id(cloud)
            and len(self._mat_point_site[1]) == len(cloud)
        ):
            return self._mat_point_site[1]
        site = materials.site_of_points(self._mat_sites, cloud.xyz)
        self._mat_point_site = (id(cloud), site)
        return site

    def _material_colors(self, cloud) -> np.ndarray | None:
        site = self._material_point_site(cloud)
        if site is None or self._mat_map is None:
            return None
        return materials.point_colors(self._mat_map, site)

    def _reapply_material_overlay(self) -> None:
        """After a refresh (new cloud, undo): keep showing materials."""
        if not self.act_show_materials.isChecked() or self._mat_map is None:
            return
        cloud = self._displayed_cloud()
        current = self.viewport._point_overlay
        if cloud is not None and (current is None or len(current) != len(cloud)):
            colors = self._material_colors(cloud)
            if colors is not None:
                self.viewport.set_point_overlay(colors)

    def _toggle_material_colours(self, checked: bool) -> None:
        if not checked:
            self.viewport.set_point_overlay(None)
            return
        if self._mat_map is None or self._ensure_cloud_view() is None:
            self.act_show_materials.setChecked(False)
            return
        self.act_show_surfaces.setChecked(False)
        self.precision_panel.colour.setChecked(False)
        colors = self._material_colors(self._displayed_cloud())
        self.viewport.set_point_overlay(colors)

    def _show_materials(self) -> None:
        self.act_show_materials.setChecked(True)
        self._toggle_material_colours(True)
        self._docks["materials"].show()
        self._docks["materials"].raise_()

    def _detect_materials(self) -> None:
        chunk = self.project.active_chunk if self.project else None
        title = "Detect Materials"
        if chunk is None:
            return
        if not ai.is_available():
            QMessageBox.information(self, title, ai.missing_reason())
            return
        dense = self._dense_clouds.get(chunk.id)
        if dense is None or chunk.dense_cloud_status != ReconstructionStatus.BUILT:
            QMessageBox.information(
                self, title, "Build the dense cloud first: materials are found on its points."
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
        work = (
            Path(chunk.materials_features_path).parent
            if reuse
            else self.project.processing_dir / "materials" / chunk.id / self._version_name("mat")
        )
        images = chunk.camera_count_aligned or len(chunk.images)
        self._mat_target = (chunk.id, chunk.dense_cloud_path, dense)
        if not self._ai_models_cached():
            self.console_panel.append_stage(
                "First use: downloading the DINOv2 and SigLIP 2 models (~5 GB, once) — this adds a few minutes."
            )
        self._run_stage(
            title,
            materials.detect_materials,
            (dense.xyz, Path(chunk.sparse_model_dir), Path(chunk.alignment_image_dir), work),
            self._on_materials_detected,
            kwargs={
                "features_path": Path(chunk.materials_features_path) if reuse else None,
                "up": self.viewport.up_in_cloud(),
            },
            estimate=("materials", materials.estimate_seconds(images, cached=bool(reuse))),
        )

    @staticmethod
    def _ai_models_cached() -> bool:
        from huggingface_hub.constants import HF_HUB_CACHE

        from hylomorph.ai import backbones

        hub = Path(HF_HUB_CACHE)
        return all(
            (hub / ("models--" + name.replace("/", "--"))).is_dir()
            for name in (backbones.DINO_MODEL, backbones.SIGLIP_MODEL)
        )

    def _on_materials_detected(self, result: materials.MaterialResult) -> None:
        chunk = self.project.active_chunk if self.project else None
        target, self._mat_target = self._mat_target, None
        if chunk is None or target is None or target[0] != chunk.id:
            return
        chunk.materials_features_path = str(result.features_path)
        chunk.materials_labels_path = str(result.labels_path)
        chunk.materials_cloud_path = target[1]
        self._mat_sites = result.sites
        self._mat_sites._path = str(result.features_path)  # type: ignore[attr-defined]
        self._mat_map = result.map
        self._mat_paths = (chunk.materials_features_path, chunk.materials_labels_path)
        self._mat_tree = None
        dense = target[2]
        if result.point_site is not None and len(result.point_site) == len(dense):
            self._mat_point_site = (id(dense), result.point_site.astype(np.int64))
        else:
            self._mat_point_site = None
        self.project.mark_dirty()
        self._commit("Detect Materials")
        self.materials_panel.set_map(self._mat_map)
        self._update_material_source()
        self._update_action_states()
        self._after_stage = self._show_materials
        names = ", ".join(m.name for m in result.map.materials)
        self.statusBar().showMessage(
            f"Materials: {names}. Wrong somewhere? Paint Material (P) on a few spots, then Reclassify.",
            30000,
        )

    def _save_material_map(self, label: str) -> None:
        """Write the labels to a new file (undo points back at the old one)."""
        chunk = self.project.active_chunk if self.project else None
        if chunk is None or self._mat_map is None or not chunk.materials_features_path:
            return

        path = (
            Path(chunk.materials_features_path).parent
            / f"labels_{time.strftime('%Y%m%d_%H%M%S')}_{uuid4().hex[:6]}.npz"
        )
        self._mat_map.save(path)
        chunk.materials_labels_path = str(path)
        self._mat_paths = (chunk.materials_features_path, chunk.materials_labels_path)
        self.project.mark_dirty()
        self._commit(label)

    def _material_edited(self, label: str) -> None:
        self._save_material_map(label)
        self.materials_panel.set_map(self._mat_map)
        self._update_material_source()
        self._recolor_materials()

    def _recolor_materials(self) -> None:
        if not self.act_show_materials.isChecked():
            return
        colors = self._material_colors(self._displayed_cloud())
        if colors is not None:
            self.viewport.recolor_overlay(colors)

    def _reclassify_materials(self) -> None:
        if self._mat_map is None or self._mat_sites is None:
            QMessageBox.information(self, "Reclassify Materials", "Run Detect Materials first.")
            return
        if not (self._mat_map.user_label >= 0).any():
            QMessageBox.information(
                self,
                "Reclassify Materials",
                "Paint a few examples first: select a material in the Materials panel, Paint Material (P), "
                "and drag over some points that are that material.",
            )
            return
        self._run_stage(
            "Reclassify Materials",
            materials.classify,
            (self._mat_sites, self._mat_map),
            self._on_materials_classified,
            estimate=("materials_classify", 4.0),
        )

    def _on_materials_classified(self, new_map: materials.MaterialMap) -> None:
        if self._mat_map is None or len(new_map.label) != len(self._mat_map.label):
            return
        self._mat_map = new_map
        self._material_edited("Reclassify Materials")
        self._after_stage = self._show_materials

    def _activate_paint_material(self) -> None:
        if self._mat_map is None:
            self.act_navigate.trigger()
            return
        if not self.act_show_materials.isChecked():
            self._show_materials()
        self.viewport.set_tool_mode("paint")
        self.materials_panel.paint_button.blockSignals(True)
        self.materials_panel.paint_button.setChecked(True)
        self.materials_panel.paint_button.blockSignals(False)
        row = self.materials_panel.current_row()
        name = self._mat_map.materials[row].name if 0 <= row < len(self._mat_map.materials) else "?"
        self.statusBar().showMessage(
            f"Paint Material: drag over points that are {name} (Materials panel row).", 8000
        )

    def _on_paint_toggled(self, on: bool) -> None:
        (self.act_paint_material if on else self.act_navigate).trigger()

    def _on_point_painted(self, index: int) -> None:
        if self._mat_map is None or self._mat_sites is None:
            return
        row = self.materials_panel.current_row()
        site = self._material_point_site(self._displayed_cloud())
        if row < 0 or site is None or not 0 <= index < len(site) or site[index] < 0:
            return
        if self._mat_tree is None:
            from scipy.spatial import cKDTree

            self._mat_tree = cKDTree(self._mat_sites.centres)
        radius = self.materials_panel.brush.value() * self._mat_sites.voxel
        near = np.asarray(
            self._mat_tree.query_ball_point(self._mat_sites.centres[site[index]], radius),
            dtype=np.int64,
        )
        if len(near) == 0:
            return
        m = self._mat_map
        m.user_label[near] = row
        m.label[near] = row
        m.confidence[near] = 1.0
        self._mat_stroke = True
        self._recolor_materials()

    def _on_paint_finished(self) -> None:
        if self._mat_stroke:
            self._mat_stroke = False
            self.materials_panel.update_examples(self._mat_map)
            self._save_material_map("Paint material examples")

    def _assign_selection_to_material(self) -> None:
        row = self.materials_panel.current_row()
        cloud = self._displayed_cloud()
        site = self._material_point_site(cloud)
        if self._mat_map is None or row < 0 or site is None:
            return
        picked = self.viewport.selected_points()
        sites = np.unique(site[picked[picked < len(site)]])
        sites = sites[sites >= 0]
        if len(sites) == 0:
            QMessageBox.information(
                self,
                "Assign Selection",
                "Select points first: Rectangle Selection (M) or Pick Surface (S), then Assign Selection.",
            )
            return
        self._mat_map.user_label[sites] = row
        self._mat_map.label[sites] = row
        self._mat_map.confidence[sites] = 1.0
        self.viewport.highlight_points(None)
        self._material_edited(f"Assign to {self._mat_map.materials[row].name}")

    def _clear_material_examples(self) -> None:
        if self._mat_map is not None and (self._mat_map.user_label >= 0).any():
            self._mat_map.user_label[:] = materials.UNKNOWN
            self._material_edited("Clear material examples")

    def _add_material(self, key: str) -> None:
        if self._mat_map is None:
            return
        material = materials.Material.of_kind(key)
        names = {m.name for m in self._mat_map.materials}
        base, n = material.name, 2
        while material.name in names:
            material.name, n = f"{base} {n}", n + 1
        self._mat_map.materials.append(material)
        self._material_edited(f"Add material {material.name}")
        self.materials_panel.table.selectRow(len(self._mat_map.materials) - 1)

    def _remove_material(self, row: int) -> None:
        m = self._mat_map
        if m is None or not 0 <= row < len(m.materials):
            return
        name = m.materials.pop(row).name
        for array in (m.label, m.user_label):
            array[array == row] = materials.UNKNOWN
            array[array > row] -= 1
        self._material_edited(f"Remove material {name}")

    def _rename_material(self, row: int, name: str) -> None:
        if self._mat_map is not None and 0 <= row < len(self._mat_map.materials):
            self._mat_map.materials[row].name = name
            self._material_edited(f"Rename material to {name}")

    def _set_material_kind(self, row: int, key: str) -> None:
        if self._mat_map is None or not 0 <= row < len(self._mat_map.materials):
            return
        material = self._mat_map.materials[row]
        kind = materials.KIND_BY_KEY.get(key)
        if kind is None or material.kind == key:
            return
        if material.name == materials.KIND_BY_KEY.get(material.kind, kind).name:
            material.name = kind.name  # still the default name: follow the kind
        material.kind, material.color = key, kind.color
        self._material_edited(f"{material.name}: kind {kind.name}")

    def _select_material(self, row: int) -> None:
        site = self._material_point_site(self._displayed_cloud())
        if self._mat_map is None or site is None or not 0 <= row < len(self._mat_map.materials):
            return
        label = np.where(site >= 0, self._mat_map.label[np.maximum(site, 0)], materials.UNKNOWN)
        shown = self.viewport.highlight_points(label == row)
        self.statusBar().showMessage(
            f"{self._mat_map.materials[row].name}: {int((label == row).sum()):,} points ({shown:,} drawn) — "
            "Esc clears, Delete removes them.",
            10000,
        )

    def _build_pbr(self) -> None:
        chunk = self.project.active_chunk if self.project else None
        title = "Build PBR Textures"
        if chunk is None or self._mat_map is None or self._mat_sites is None:
            QMessageBox.information(self, title, "Run Detect Materials first.")
            return
        if (
            not chunk.sparse_model_dir
            or not chunk.alignment_image_dir
            or not chunk.materials_features_path
        ):
            QMessageBox.information(self, title, "Needs the alignment and the detected materials.")
            return
        originals = self._original_photos(chunk)
        scale = chunk.metres_per_unit
        text = (
            f"Build a tileable texture set for each of the {len(self._mat_map.materials)} materials "
            "(base colour, normal, roughness, height; metallic for metals), sampled from flat, clearly seen "
            "areas of each one.\n\n"
            + (
                f"Real scale: 1 unit = {scale:.4g} m — texture sizes are in metres."
                if scale
                else "No real scale yet (Tools > Scale…): sizes will be in model units."
            )
            + ("\nUsing the original photos (full resolution)." if originals else "")
            + "\n\nColour comes from the photos (haze and the day's light stay in it); roughness and metallic "
            "come from each material's kind."
        )
        if QMessageBox.question(self, title, text) != QMessageBox.StandardButton.Yes:
            return
        out = Path(chunk.materials_features_path).parent / self._version_name("pbr")
        self._pbr_chunk = chunk.id
        self._run_stage(
            title,
            pbr.build_pbr,
            (
                self._mat_sites,
                self._mat_map,
                Path(chunk.sparse_model_dir),
                Path(chunk.alignment_image_dir),
                out,
                self.viewport.up_in_cloud(),
            ),
            self._on_pbr_built,
            kwargs={"metres_per_unit": scale, "originals": originals},
            estimate=("pbr", pbr.estimate_seconds(len(self._mat_map.materials), len(chunk.images))),
        )

    def _on_pbr_built(self, result: pbr.PbrResult) -> None:
        chunk = self.project.active_chunk if self.project else None
        if chunk is None or chunk.id != self._pbr_chunk:
            return
        chunk.materials_pbr_dir = str(result.out_dir)
        self._update_material_source()
        self.project.mark_dirty()
        self._commit("Build PBR Textures")
        self._update_action_states()
        for note in result.skipped:
            self.console_panel.append_stage(f"Skipped {note}")
        self._after_stage = self._show_pbr_results

    def _show_pbr_results(self) -> None:
        chunk = self.project.active_chunk if self.project else None
        folder = Path(chunk.materials_pbr_dir) if chunk and chunk.materials_pbr_dir else None
        manifest = folder / "materials.json" if folder else None
        if manifest is None or not manifest.is_file():
            QMessageBox.information(self, "PBR Textures", "Build PBR Textures first.")
            return
        import json

        from PySide6.QtCore import QUrl
        from PySide6.QtGui import QDesktopServices

        data = json.loads(manifest.read_text())
        dialog = QDialog(self)
        dialog.setWindowTitle("PBR Textures")
        dialog.resize(900, 700)
        grid_host = QWidget()
        grid = QGridLayout(grid_host)
        for row, item in enumerate(data["materials"]):
            size = (
                f"{item['tile_size_m']:.2f} m repeat, {item['texel_mm']:.1f} mm/texel"
                if item.get("tile_size_m")
                else f"{item['tile_size']:.3g} units repeat"
            )
            info = QLabel(
                f"<b>{item['name']}</b> ({item['kind']})<br>{size}<br>roughness {item['roughness']:.2f}, "
                f"metallic {item['metallic']:.0f}<br>{item['patches']} samples"
            )
            preview = QLabel()
            preview.setPixmap(QPixmap(str(folder / item["folder"] / "preview.png")))
            grid.addWidget(info, row, 0)
            grid.addWidget(preview, row, 1)
        for k, note in enumerate(data.get("skipped", [])):
            grid.addWidget(QLabel(f"Skipped — {note}"), len(data["materials"]) + k, 0, 1, 2)
        scroll = QScrollArea()
        scroll.setWidget(grid_host)
        scroll.setWidgetResizable(True)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Close)
        open_button = buttons.addButton("Open Folder", QDialogButtonBox.ButtonRole.ActionRole)
        open_button.clicked.connect(
            lambda: QDesktopServices.openUrl(QUrl.fromLocalFile(str(folder)))
        )
        buttons.rejected.connect(dialog.reject)
        layout = QVBoxLayout(dialog)
        layout.addWidget(QLabel(f"Base colour | normal | roughness — in {folder}"))
        layout.addWidget(scroll)
        layout.addWidget(buttons)
        dialog.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        dialog.show()

    def _export_for_blender(self) -> None:
        chunk = self.project.active_chunk if self.project else None
        title = "Export Model for Blender"
        if chunk is None or chunk.mesh_status != ReconstructionStatus.BUILT or not chunk.mesh_path:
            QMessageBox.information(
                self, title, "Build Model first: the export is the mesh with its materials."
            )
            return
        notes = []
        if self._mat_map is None:
            notes.append(
                "No materials detected: the model gets one material with its vertex colours "
                "(AI > Detect Materials, then Build PBR Textures, for real materials)."
            )
        elif not chunk.materials_pbr_dir:
            notes.append(
                "No PBR textures yet: materials get flat colours (Build PBR Textures for textures)."
            )
        if not chunk.metres_per_unit:
            notes.append(
                "No real scale: exported in model units (Tools > Scale & Orient from GPS, or Set Scale)."
            )
        if (
            notes
            and QMessageBox.question(self, title, "\n\n".join(notes) + "\n\nExport anyway?")
            != QMessageBox.StandardButton.Yes
        ):
            return
        folder = pick_folder(self, "Export to folder")
        if folder is None:
            return
        name = re.sub(r"[^A-Za-z0-9]+", "_", self.project.name).strip("_")
        out = Path(folder) / f"{name or 'model'}_blender_{time.strftime('%Y%m%d_%H%M%S')}"
        pbr_dir = Path(chunk.materials_pbr_dir) if chunk.materials_pbr_dir else None
        self._run_stage(
            title,
            export.export_model,
            (
                Path(chunk.mesh_path),
                self._mat_sites,
                self._mat_map,
                pbr_dir,
                out,
                self.viewport.display_transform(),
            ),
            self._on_exported,
            kwargs={"metres_per_unit": chunk.metres_per_unit},
            estimate=("export", export.estimate_seconds(chunk.mesh_face_count)),
        )

    def _on_exported(self, result: export.ExportResult) -> None:
        from PySide6.QtCore import QUrl
        from PySide6.QtGui import QDesktopServices

        lines = "\n".join(f"  {name}: {faces:,} faces" for name, faces in result.materials)
        box = QMessageBox(self)
        box.setWindowTitle("Exported")
        box.setText(
            f"Exported {result.faces:,} faces to\n{result.out_dir}\n\n{lines}\n\n"
            "In Blender: Scripting tab > Open blender_setup.py > Run Script (or File > Import > glTF for "
            "the plain model)."
            + ("" if result.metres else "\n\nUnits: model units (no real scale set).")
        )
        open_button = box.addButton("Open Folder", QMessageBox.ButtonRole.ActionRole)
        box.addButton(QMessageBox.StandardButton.Close)
        open_button.clicked.connect(
            lambda: QDesktopServices.openUrl(QUrl.fromLocalFile(str(result.out_dir)))
        )
        box.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        box.show()
