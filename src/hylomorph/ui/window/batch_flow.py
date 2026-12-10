"""Batch Process, the processing graph, and processing flows: export, replay, compare."""

from __future__ import annotations

import re
import subprocess
import time
from pathlib import Path

import numpy as np
from PySide6.QtCore import QTimer
from PySide6.QtWidgets import QDialog, QFileDialog, QMessageBox

from hylomorph.core import batch, flow_report, provenance
from hylomorph.core import graph as processing_graph
from hylomorph.core.chunk import ORIGINAL_PHOTO_SET
from hylomorph.reconstruction import mapping
from hylomorph.ui.batch_dialog import BatchDialog
from hylomorph.ui.dialogs import format_duration
from hylomorph.ui.file_dialogs import pick_folder
from hylomorph.ui.task_manager import ERROR, SKIPPED, STOPPED, SUCCESS
from hylomorph.ui.window.base import WindowPart
from hylomorph.ui.window.shared import logger


class BatchFlowMixin(WindowPart):
    """Part of MainWindow. Batch Process, the processing graph, and processing flows: export, replay, compare."""

    def _preset(self, kind: str):
        """The running batch job's settings for this stage, or None."""
        if self._batch is None or self._batch.get("job") is None or self._batch["job"].kind != kind:
            return None
        return self._batch["job"].settings()

    def _batch_process(self) -> None:
        if self.project is None:
            return
        if not self._batch_jobs:
            self._batch_jobs = [
                batch.BatchJob(kind)
                for kind in (
                    "Align Photos",
                    "Build Dense Cloud",
                    "Build Model",
                    "Build Texture",
                    "Save Project",
                )
            ]
        dialog = BatchDialog(self._batch_jobs, len(self.project.manifest.chunks), self)
        if dialog.exec() != QDialog.DialogCode.Accepted:
            return
        self._batch_jobs = dialog.jobs
        self._start_batch(self._batch_jobs)

    def _start_batch(self, jobs: list[batch.BatchJob], title: str = "Batch Process") -> None:
        chunk_ids = list(self.project.manifest.chunks)
        steps = batch.plan(jobs, chunk_ids, self.project.manifest.active_chunk_id)
        if not steps:
            return
        chunks = self.project.manifest.chunks
        task_list = [
            self.tasks.add(job.kind, chunks[cid].name if cid in chunks else "", batch=title)
            for cid, job in steps
        ]
        self._batch = {
            "title": title,
            "steps": steps,
            "index": -1,
            "results": [],
            "failed": set(),
            "running": False,
            "job": None,
            "started": time.monotonic(),
            "home": self.project.manifest.active_chunk_id,
            "tasks": task_list,
        }
        self.bottom_tabs.setCurrentWidget(self.console_panel)
        self.console_panel.append_stage(f"— {title}: {len(steps)} step(s) —")
        QTimer.singleShot(0, self._batch_next)

    def _batch_next(self) -> None:
        run = self._batch
        if run is None:
            return
        run["index"] += 1
        if run.get("cancelled") or run["index"] >= len(run["steps"]):
            self._batch_finish()
            return
        chunk_id, job = run["steps"][run["index"]]
        manifest = self.project.manifest
        if chunk_id is not None:
            if chunk_id not in manifest.chunks:
                self._batch_record(chunk_id, job, "skipped", "chunk removed")
                QTimer.singleShot(0, self._batch_next)
                return
            if chunk_id in run["failed"]:
                self._batch_record(chunk_id, job, "skipped", "an earlier job failed on this chunk")
                QTimer.singleShot(0, self._batch_next)
                return
            if manifest.active_chunk_id != chunk_id:
                manifest.active_chunk_id = chunk_id
                self._refresh_all()
        run.update(job=job, error=None, chunk=chunk_id, running=True)
        self.tasks.start(run["tasks"][run["index"]])
        if self._graph_editor is not None:
            self._graph_editor.set_running(job.kind)
        self.console_panel.append_stage(
            f"Batch step {run['index'] + 1}/{len(run['steps'])}: {job.kind}"
            + (f" on {manifest.chunks[chunk_id].name}" if chunk_id else "")
        )
        handlers = {
            "Align Photos": self._align_photos,
            "Build Dense Cloud": self._build_dense_cloud,
            "Build Model": self._build_mesh,
            "Clean Model": self._clean_model,
            "Refine Mesh": self._refine_mesh,
            "Build Texture": self._build_texture,
            "Build Gaussian Splats": self._build_splats,
            "Clean Gaussian Splats": self._clean_splats,
            "Enhance Photos": self._enhance_photos,
            "Build DEM": self._build_dem,
            "Build Orthomosaic": self._build_orthomosaic,
            "Analyse Precision": self._analyse_precision,
        }
        # Whatever goes wrong in a step is reported, never left hanging.
        try:
            if job.kind in handlers:
                handlers[job.kind]()
                if self._stage_thread is None:  # did not start: a missing prerequisite
                    self._batch_step_done(False)
                return
            ok = True
            if job.kind == "Photo Copy":
                chunk = self.project.active_chunk
                size = int(job.values["max_size"])
                same = [
                    ps
                    for ps in chunk.photo_sets.values()
                    if ps.max_size == size and Path(ps.directory).is_dir()
                ]
                if size > 0 and not same:
                    self._create_photo_copy(size)  # a stage: the batch goes on when it ends
                    if self._stage_thread is not None:
                        return
                    ok = False
                else:
                    chunk.active_photo_set = same[0].id if size > 0 else ORIGINAL_PHOTO_SET
                    self._commit("Choose photos for alignment")
            elif job.kind == "Set Scale":
                self.project.active_chunk.metres_per_unit = float(job.values["metres_per_unit"])
                self.project.active_chunk.scale_source = "Replayed flow"
                self._commit("Set Scale")
                self._refresh_all()
            elif job.kind in ("Export DEM", "Export Orthomosaic"):
                ok = self._batch_export(job)
            elif job.kind == "Export Cameras":
                ok = self._batch_export_cameras(job)
            elif job.kind in self._plugin_names():
                self._run_plugin(job.kind, job.values)
                if self._stage_thread is not None:
                    return
                ok = False
            elif job.kind == "Save Project":
                if self.project.manifest_path is None:
                    run["error"] = "the project has never been saved: use Save Project As first"
                    ok = False
                else:
                    self.project.save()
        except Exception as exc:  # one failed step must not stop the report
            logger.exception("Batch step %s failed", job.kind)
            run["error"] = str(exc) or type(exc).__name__
            ok = False
        if self._stage_thread is None:
            self._batch_step_done(ok)

    def _batch_export(self, job: batch.BatchJob) -> bool:
        chunk = self.project.active_chunk
        kind = "dem" if job.kind == "Export DEM" else "ortho"
        source = self._map_dir(chunk, kind)
        if source is None:
            self._batch["error"] = f"no {'DEM' if kind == 'dem' else 'orthomosaic'} to export"
            return False
        name = f"{chunk.name}_{'dem' if kind == 'dem' else 'orthomosaic'}"
        try:
            folder = Path(job.values["folder"])
            written = (
                mapping.export_raster(source / "dem.tif", folder, name)
                if kind == "dem"
                else mapping.export_orthomosaic(source, folder, name)
            )
        except (OSError, ValueError) as exc:
            self._batch["error"] = str(exc)
            return False
        self.console_panel.append_stage(f"Exported {', '.join(p.name for p in written)}")
        return True

    def _batch_export_cameras(self, job: batch.BatchJob) -> bool:
        from hylomorph.reconstruction import camera_export

        chunk = self.project.active_chunk
        if not chunk.sparse_model_dir or not chunk.alignment_image_dir:
            self._batch["error"] = "not aligned"
            return False
        frame = self._map_frame(chunk)
        transform = np.eye(4)
        transform[:3, :3], transform[:3, 3] = frame.linear, frame.offset
        folder = Path(job.values["folder"] or self.project.processing_dir / "exports") / (
            f"{chunk.name.replace(' ', '_')}_cameras"
        )
        files = camera_export.export_cameras(
            Path(chunk.sparse_model_dir),
            Path(chunk.alignment_image_dir),
            folder,
            camera_export.ExportCamerasSettings(
                undistort=bool(job.values.get("undistort")),
                transform=transform.tolist(),
                metres_per_unit=1.0 if frame.units == "m" else None,
            ),
        )
        self.console_panel.append_stage(f"Exported {', '.join(p.name for p in files)} to {folder}")
        return True

    def _batch_step_done(self, ok: bool) -> None:
        run = self._batch
        if run is None or not run.get("running"):
            return
        run["running"] = False
        chunk_id, job = run["chunk"], run["job"]
        if run.get("cancelled"):
            self._batch_record(chunk_id, job, "cancelled", "")
        elif ok:
            self._batch_record(chunk_id, job, "done", "")
        else:
            self._batch_record(chunk_id, job, "failed", run.get("error") or "")
            if chunk_id is not None:
                run["failed"].add(chunk_id)
        run["job"] = None
        QTimer.singleShot(0, self._batch_next)

    def _batch_record(self, chunk_id, job: batch.BatchJob, status: str, note: str) -> None:
        chunk = self.project.manifest.chunks.get(chunk_id) if chunk_id else None
        tasks = self._batch.get("tasks") or []
        if 0 <= self._batch["index"] < len(tasks):
            state = {
                "done": SUCCESS,
                "failed": ERROR,
                "cancelled": STOPPED,
                "skipped": SKIPPED,
            }.get(status, ERROR)
            self.tasks.finish(tasks[self._batch["index"]], state, note)
        self._batch["results"].append((chunk.name if chunk else "", job.kind, status, note))

    def _batch_finish(self) -> None:
        run, self._batch = self._batch, None
        if run is None:
            return
        if self._graph_editor is not None:
            self._graph_editor.set_running(None)
        for task in run.get("tasks") or []:
            if task.state not in (SUCCESS, ERROR, SKIPPED, STOPPED):
                self.tasks.finish(task, STOPPED, "the batch was stopped")
        home = run.get("home")
        if home in self.project.manifest.chunks and self.project.manifest.active_chunk_id != home:
            self.project.manifest.active_chunk_id = home
            self._refresh_all()
        elapsed = time.monotonic() - run["started"]
        done = sum(1 for r in run["results"] if r[2] == "done")
        lines = []
        for chunk_name, kind, status, note in run["results"]:
            where = (
                f" ({chunk_name})" if chunk_name and len(self.project.manifest.chunks) > 1 else ""
            )
            lines.append(
                f"{'✓' if status == 'done' else '✗'} {kind}{where}: {status}"
                + (f" — {note}" if note else "")
            )
        self.console_panel.append_stage(
            f"— {run['title']}: {done}/{len(run['results'])} done in {format_duration(elapsed)} —"
        )
        for line in lines:
            self.console_panel.append_stage(line)
        box = QMessageBox(
            QMessageBox.Icon.Information
            if done == len(run["results"])
            else QMessageBox.Icon.Warning,
            run["title"],
            f"{done} of {len(run['results'])} step(s) done in {format_duration(elapsed)}.",
            QMessageBox.StandardButton.Ok,
            self,
        )
        box.setDetailedText("\n".join(lines))
        box.setInformativeText("\n".join(lines[:12]) + ("\n…" if len(lines) > 12 else ""))
        box.setModal(False)
        if not self.headless:
            box.show()
        self._update_action_states()
        self.batch_finished.emit(list(run["results"]))

    def _running_progress(self) -> float | None:
        task = self.tasks.running()
        return task.progress() if task is not None else None

    def _node_log(self, node, state: dict) -> Path | None:
        """The log of a graph node: its run now, or its last run."""
        running = self.tasks.running()
        if running is not None and running.node == node.kind and running.log is not None:
            return running.log
        step = state.get("step") or {}
        if step.get("log"):
            return Path(step["log"])
        for task in reversed(self.tasks.tasks):
            if task.node == node.kind and task.log is not None:
                return task.log
        return None

    def _show_task_node(self, kind: str) -> None:
        self._show_graph()
        self.graph_editor.select_kind(kind)

    def _script_names(self) -> dict:
        import hylomorph

        return {
            "window": self,
            "project": self.project,
            "chunk": self.project.active_chunk if self.project else None,
            "graph": self.graph_editor.graph,
            "editor": self.graph_editor,
            "compute": self.graph_editor.compute_kinds,
            "np": np,
            "hylomorph": hylomorph,
        }

    def _show_graph(self) -> None:
        """Workflow > Processing Graph: the Graph Editor tab of the bottom dock."""
        self._sync_graph()
        self._docks["bottom"].show()
        self._docks["bottom"].raise_()
        self.bottom_tabs.setCurrentWidget(self.graph_editor)

    def _chunk_graph(self, chunk) -> processing_graph.Graph:
        if chunk.graph:
            try:
                return processing_graph.Graph.from_json(chunk.graph)
            except (ValueError, TypeError, KeyError):
                pass
        done = [s for s in chunk.processing_steps if s.get("replayable")]
        return (
            processing_graph.from_steps(chunk.processing_steps)
            if done
            else processing_graph.from_template("3D model (textured)")
        )

    def _sync_graph(self) -> None:
        """The Graph Editor tab shows the active chunk's graph (another chunk, or
        undo changed it)."""
        chunk = self.project.active_chunk if self.project else None
        if chunk is None:
            self.graph_editor.load_graph(processing_graph.Graph())
            self._graph_chunk = None
            return
        if (
            getattr(self, "_graph_chunk", None) == chunk.id
            and chunk.graph == self.graph_editor.graph.to_json()
        ):
            self.graph_editor.refresh()
            return
        graph = self._chunk_graph(chunk)
        if chunk.graph is None:
            chunk.graph = graph.to_json()  # kept from now on (not an edit: no undo step)
        self._graph_chunk = chunk.id
        self.graph_editor.load_graph(graph)

    def _graph_state(self) -> tuple[list, int]:
        project = getattr(self, "project", None)
        chunk = project.active_chunk if project else None
        return (list(chunk.processing_steps), chunk.photo_count) if chunk is not None else ([], 0)

    def _graph_changed(self, data: dict) -> None:
        chunk = self.project.active_chunk if self.project else None
        if chunk is not None:
            chunk.graph = data
            self.project.mark_dirty()

    def _run_graph_jobs(self, jobs: list[batch.BatchJob], title: str) -> None:
        if self._stage_thread is not None or self._batch is not None:
            QMessageBox.information(self, title, "Another stage is already running.")
            return
        self.console_panel.append_stage(f"{title}: " + ", ".join(j.kind for j in jobs))
        self._start_batch(jobs, title)

    def _export_flow(self) -> None:
        chunk = self.project.active_chunk if self.project else None
        if chunk is None or chunk.photo_count == 0:
            QMessageBox.information(self, "Export Processing Report", "Import photos first.")
            return
        folder = pick_folder(self, "Folder for the flow file and the report")
        if folder is None:
            return
        self._flow_export_target = Path(folder)
        self._flow_view = self._viewport_jpeg()
        self._run_stage(
            "Fingerprinting the photos", provenance.photo_manifest, (chunk,), self._on_flow_photos
        )

    def _viewport_jpeg(self) -> bytes | None:
        """The 3D view as it is now, as JPEG bytes, for the report."""
        from PySide6.QtCore import QBuffer, QIODevice

        image = self.viewport.grab().toImage()
        if image.isNull():
            return None
        buffer = QBuffer()
        buffer.open(QIODevice.OpenModeFlag.WriteOnly)
        image.save(buffer, "JPG", 85)
        return bytes(buffer.data())

    def _on_flow_photos(self, photos: list) -> None:
        chunk = self.project.active_chunk
        folder = self._flow_export_target
        stem = (
            re.sub(r"[^A-Za-z0-9_-]+", "_", f"{self.project.name}_{chunk.name}").strip("_")
            or "flow"
        )
        flow = provenance.build_flow(self.project.name, chunk, photos)
        images: dict[str, bytes] = {}
        if self._flow_view:
            images["3D view"] = self._flow_view
        for kind, name, preview in (
            ("ortho", "Orthomosaic", "ortho_preview.png"),
            ("dem", "DEM", "dem_preview.png"),
        ):
            directory = self._map_dir(chunk, kind)
            data = flow_report.preview_jpeg(directory / preview) if directory else None
            if data:
                images[name] = data
        try:
            folder.mkdir(parents=True, exist_ok=True)
            flow_path = folder / f"{stem}.hylflow"
            provenance.save_flow(flow_path, flow)
            report_path = folder / f"{stem}_report.html"
            report_path.write_text(
                flow_report.render_report(flow, images, flow_path.name), encoding="utf-8"
            )
        except OSError as exc:
            QMessageBox.warning(self, "Export Processing Report", f"Could not write: {exc}")
            return
        self.console_panel.append_stage(f"Flow: {flow_path}\nReport: {report_path}")
        self._open_file(report_path)
        manual = sum(1 for s in flow["steps"] if not s.get("replayable") and not s.get("input"))
        self.statusBar().showMessage(
            f"Exported {flow_path.name} and {report_path.name} ({len(flow['steps'])} steps"
            + (f", {manual} manual" if manual else "")
            + ")",
            15000,
        )

    def _open_file(self, path: Path) -> None:
        """Open in the system's viewer (Windows' under WSL)."""
        import shutil

        try:
            if shutil.which("wslview"):
                subprocess.Popen(["wslview", str(path)])
                return
            if shutil.which("explorer.exe") and shutil.which("wslpath"):
                win = subprocess.run(
                    ["wslpath", "-w", str(path)], capture_output=True, text=True, check=False
                )
                subprocess.Popen(["explorer.exe", win.stdout.strip()])
                return
        except OSError:
            pass
        from PySide6.QtCore import QUrl
        from PySide6.QtGui import QDesktopServices

        QDesktopServices.openUrl(QUrl.fromLocalFile(str(path)))

    def _pick_flow_file(self, title: str) -> Path | None:

        path, _ = QFileDialog.getOpenFileName(
            self, title, "", "Processing flow (*.hylflow);;All files (*)"
        )
        return Path(path) if path else None

    def _replay_flow(self) -> None:
        chunk = self.project.active_chunk if self.project else None
        if chunk is None:
            return
        path = self._pick_flow_file("Replay Processing Flow")
        if path is None:
            return
        try:
            flow = provenance.load_flow(path)
        except (OSError, ValueError) as exc:
            QMessageBox.warning(self, "Replay Processing Flow", f"Could not read the flow: {exc}")
            return
        jobs, manual = provenance.replay_plan(flow)
        if not jobs:
            QMessageBox.information(
                self, "Replay Processing Flow", "The flow has no steps that can be replayed."
            )
            return
        listing = "\n".join(f"{n}. {stage}" for n, (stage, _s) in enumerate(jobs, 1))
        text = (
            f"{len(flow.get('photos', []))} photos, {len(jobs)} step(s) to run with the recorded settings "
            f"and seed:\n\n{listing}"
        )
        if manual:
            text += (
                "\n\nNot replayable (manual edits, repeat them by hand if needed): "
                + ", ".join(s.get("stage", "") for s in manual[:10])
                + ("…" if len(manual) > 10 else "")
            )
        if chunk.photo_count == 0:
            text += "\n\nNext, choose the folder with the original photos: they are matched by fingerprint."
        else:
            text += "\n\nThe chunk's photos are checked against the flow's fingerprints first."
        answer = QMessageBox.question(
            self,
            "Replay Processing Flow",
            text,
            QMessageBox.StandardButton.Ok | QMessageBox.StandardButton.Cancel,
        )
        if answer != QMessageBox.StandardButton.Ok:
            return
        self._replay = {"flow": flow, "jobs": jobs, "name": path.name}
        if chunk.photo_count == 0:
            folder = pick_folder(self, "Folder with the original photos")
            if folder is None:
                return
            self._run_stage(
                "Fingerprinting the photos",
                provenance.hash_folder,
                (Path(folder),),
                self._on_replay_folder_hashed,
            )
        else:
            self._run_stage(
                "Fingerprinting the photos",
                provenance.photo_manifest,
                (chunk,),
                self._on_replay_chunk_hashed,
            )

    def _on_replay_folder_hashed(self, available: dict) -> None:
        flow = self._replay["flow"]
        found, missing = provenance.match_photos(flow, available)
        if not found:
            QMessageBox.warning(
                self, "Replay Processing Flow", "None of the flow's photos are in that folder."
            )
            return
        if missing and not self._replay_accepts_missing(missing, len(flow["photos"])):
            return
        self._import_photo_paths(found)
        self._after_stage = self._replay_run

    def _on_replay_chunk_hashed(self, photos: list) -> None:
        flow = self._replay["flow"]
        have = {p["sha256"]: Path(p["name"]) for p in photos if p.get("sha256")}
        _found, missing = provenance.match_photos(flow, have)
        expected = {p.get("sha256") for p in flow.get("photos", [])}
        extra = sum(1 for p in photos if p.get("sha256") not in expected)
        if extra:
            QMessageBox.warning(
                self,
                "Replay Processing Flow",
                f"The chunk has {extra} photo(s) that are not in the flow: the result would "
                "differ. Replay into a new project or chunk with only the flow's photos.",
            )
            return
        if missing and not self._replay_accepts_missing(missing, len(flow["photos"])):
            return
        self._after_stage = self._replay_run

    def _replay_accepts_missing(self, missing: list[str], total: int) -> bool:
        names = ", ".join(missing[:8]) + ("…" if len(missing) > 8 else "")
        answer = QMessageBox.question(
            self,
            "Replay Processing Flow",
            f"{len(missing)} of {total} photos were not found ({names}). Replaying without them will give a "
            "different result. Replay anyway?",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
        )
        return answer == QMessageBox.StandardButton.Yes

    def _replay_run(self) -> None:
        replay, self._replay = self._replay, None
        if replay is None:
            return
        jobs = [
            batch.BatchJob(stage, settings, all_chunks=False) for stage, settings in replay["jobs"]
        ]
        self._start_batch(jobs, f"Replay of {replay['name']}")

    def _compare_flows(self) -> None:
        first = self._pick_flow_file("Compare Flows — first flow (A)")
        if first is None:
            return
        second = self._pick_flow_file("Compare Flows — second flow (B)")
        if second is None:
            return
        try:
            a, b = provenance.load_flow(first), provenance.load_flow(second)
        except (OSError, ValueError) as exc:
            QMessageBox.warning(self, "Compare Flows", f"Could not read the flows: {exc}")
            return
        out = second.with_name(f"compare_{first.stem}_vs_{second.stem}.html")
        try:
            out.write_text(
                flow_report.render_comparison(a, b, first.name, second.name), encoding="utf-8"
            )
        except OSError as exc:
            QMessageBox.warning(self, "Compare Flows", f"Could not write the comparison: {exc}")
            return
        self._open_file(out)
        self.statusBar().showMessage(f"Comparison written to {out}", 15000)
