"""Chunks: add, activate, rename, duplicate, remove, align and merge."""

from __future__ import annotations

from pathlib import Path
from uuid import uuid4

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QApplication, QInputDialog, QMessageBox

from hylomorph.engines.colmap import sfm
from hylomorph.reconstruction import mapping
from hylomorph.ui.window.base import WindowPart
from hylomorph.ui.window.shared import logger


class ChunksMixin(WindowPart):
    """Part of MainWindow. Chunks: add, activate, rename, duplicate, remove, align and merge."""

    def _add_chunk(self) -> None:
        if self.project is None or self._chunk_busy("Add Chunk"):
            return
        from hylomorph.core.chunk import Chunk

        taken = {c.name for c in self.project.manifest.chunks.values()}
        n = len(taken) + 1
        while f"Chunk {n}" in taken:
            n += 1
        chunk = Chunk(name=f"Chunk {n}")
        self.project.manifest.chunks[chunk.id] = chunk
        self.project.manifest.active_chunk_id = chunk.id
        self._commit(f"Add {chunk.name}")
        self._refresh_all()

    def _activate_chunk(self, chunk_id: str) -> None:
        if self.project is None or chunk_id == self.project.manifest.active_chunk_id:
            return
        if self._chunk_busy("Chunks") or chunk_id not in self.project.manifest.chunks:
            return
        self.project.manifest.active_chunk_id = chunk_id
        self.project.dirty = True
        self._refresh_all()
        self.statusBar().showMessage(f"Active chunk: {self.project.active_chunk.name}", 5000)

    def _rename_chunk(self, chunk_id: str) -> None:
        chunk = self.project.manifest.chunks.get(chunk_id) if self.project else None
        if chunk is None:
            return
        name, ok = QInputDialog.getText(self, "Rename Chunk", "Name:", text=chunk.name)
        if ok and name.strip() and name.strip() != chunk.name:
            chunk.name = name.strip()
            self._commit(f"Rename chunk to {chunk.name}")
            self._refresh_all()

    def _duplicate_chunk(self, chunk_id: str) -> None:
        chunk = self.project.manifest.chunks.get(chunk_id) if self.project else None
        if chunk is None or self._chunk_busy("Duplicate Chunk"):
            return
        copy = chunk.model_copy(
            deep=True, update={"id": uuid4().hex[:8], "name": f"{chunk.name} copy"}
        )
        copy.chunk_alignment = None
        self.project.manifest.chunks[copy.id] = copy
        self.project.manifest.active_chunk_id = copy.id
        self._commit(f"Duplicate {chunk.name}")
        self._refresh_all()

    def _remove_chunk(self, chunk_id: str) -> None:
        manifest = self.project.manifest if self.project else None
        chunk = manifest.chunks.get(chunk_id) if manifest else None
        if chunk is None or self._chunk_busy("Remove Chunk"):
            return
        if len(manifest.chunks) == 1:
            QMessageBox.information(self, "Remove Chunk", "A project keeps at least one chunk.")
            return
        answer = QMessageBox.question(
            self,
            "Remove Chunk",
            f"Remove “{chunk.name}” from the project? "
            "(Undo brings it back; its files stay until Free Disk Space.)",
        )
        if answer != QMessageBox.StandardButton.Yes:
            return
        manifest.chunks.pop(chunk_id)
        if manifest.active_chunk_id == chunk_id:
            manifest.active_chunk_id = next(iter(manifest.chunks))
        self._commit(f"Remove {chunk.name}")
        self._refresh_all()

    def _chunk_rows(self, note) -> list[tuple[str, str, str, bool]]:
        rows = []
        for chunk in self.project.manifest.chunks.values():
            text, ok = note(chunk)
            rows.append((chunk.id, chunk.name, text, ok))
        return rows

    def _align_chunks(self) -> None:
        if self.project is None or self._chunk_busy("Align Chunks"):
            return
        from hylomorph.core import merge
        from hylomorph.ui import chunks_dialogs

        def note(chunk) -> tuple[str, bool]:
            aligned = self._gcp_model(chunk) is not None
            return (f"{chunk.camera_count_aligned} cameras" if aligned else "not aligned"), aligned

        choice = chunks_dialogs.ask_align_chunks(
            self, self._chunk_rows(note), self.project.manifest.active_chunk_id
        )
        if choice is None or not choice["chunks"]:
            return
        chunks = self.project.manifest.chunks
        reference = chunks[choice["reference"]]
        lines, done = [], 0
        QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        try:
            ref_frame = self._map_frame(reference) if choice["method"] == "Georeference" else None
            for chunk_id in choice["chunks"]:
                other = chunks[chunk_id]
                try:
                    if choice["method"] == "Cameras":
                        result = merge.align_by_cameras(reference, other)
                    elif choice["method"] == "Markers":
                        result = merge.align_by_markers(reference, other)
                    else:
                        poses = sfm.load_alignment(Path(other.sparse_model_dir))[1]
                        frame = mapping.map_frame(other, poses, self.viewport.display_transform())
                        result = merge.align_by_georeference(reference, other, ref_frame, frame)
                except (ValueError, OSError, RuntimeError) as exc:
                    lines.append(f"✗ {other.name}: {exc}")
                    continue
                other.chunk_alignment = result.to_json()
                done += 1
                unit = "m" if reference.metres_per_unit else "units"
                rms = result.rms * (reference.metres_per_unit or 1.0)
                lines.append(
                    f"✓ {other.name}: scale {result.scale:.4g}, {result.pairs} pairs, RMS {rms:.3g} {unit}"
                )
        finally:
            QApplication.restoreOverrideCursor()
        reference.chunk_alignment = merge.identity(
            reference.id, reference.sparse_model_dir
        ).to_json()
        if done:
            self._commit(f"Align Chunks to {reference.name}")
        logger.info(
            "Align Chunks (%s) to %s:\n%s", choice["method"], reference.name, "\n".join(lines)
        )
        QMessageBox.information(
            self, "Align Chunks", f"Reference: {reference.name}\n\n" + "\n".join(lines)
        )
        self._update_action_states()

    def _merge_chunks(self) -> None:
        if self.project is None or self._chunk_busy("Merge Chunks"):
            return
        from hylomorph.core import merge
        from hylomorph.ui import chunks_dialogs

        chunks = self.project.manifest.chunks

        def current(chunk) -> merge.ChunkAlignment | None:
            data = chunk.chunk_alignment
            if (
                not data
                or data.get("model_dir") != str(chunk.sparse_model_dir)
                or not self._gcp_model(chunk)
            ):
                return None
            return merge.ChunkAlignment.from_json(data)

        def note(chunk) -> tuple[str, bool]:
            align = current(chunk)
            if align is None:
                return "not aligned (Align Chunks)", False
            if align.reference == chunk.id:
                return "reference", True
            ref = chunks.get(align.reference)
            return (
                f"aligned to {ref.name if ref else '?'} by {align.method.lower()}",
                ref is not None,
            )

        choice = chunks_dialogs.ask_merge_chunks(self, self._chunk_rows(note), "Merged Chunk")
        if choice is None:
            return
        picked = [chunks[i] for i in choice["chunks"]]
        aligns = {c.id: current(c) for c in picked}
        references = {a.reference for a in aligns.values() if a is not None}
        if len(picked) < 2 or len(references) != 1:
            QMessageBox.information(
                self, "Merge Chunks", "Choose two chunks or more aligned to one reference."
            )
            return
        ref_id = references.pop()
        if ref_id not in aligns:
            aligns[ref_id] = merge.identity(ref_id, chunks[ref_id].sparse_model_dir)
            picked.insert(0, chunks[ref_id])
        picked.sort(key=lambda c: c.id != ref_id)  # the reference first
        self._run_stage(
            "Merge Chunks",
            merge.merge,
            (picked, aligns, self.project.processing_dir, choice["name"], choice["dense"]),
            self._on_chunks_merged,
        )

    def _on_chunks_merged(self, result) -> None:
        chunk = result.chunk
        self.project.manifest.chunks[chunk.id] = chunk
        self.project.manifest.active_chunk_id = chunk.id
        logger.info(
            "Merged chunk %s: %d photos, %d cameras, %d tie points, %d dense points, %d markers",
            chunk.name,
            result.images,
            result.cameras,
            result.tie_points,
            result.dense_points,
            result.markers,
        )
        self._commit("Merge Chunks")
        self._refresh_all()
