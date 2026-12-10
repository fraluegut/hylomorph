"""Running a stage in the background: progress, cancel, failure, timing."""

from __future__ import annotations

import re
import time
from pathlib import Path

import numpy as np
from PySide6.QtCore import QThread
from PySide6.QtWidgets import QMessageBox

from hylomorph.core import provenance
from hylomorph.core.chunk import ReconstructionStatus
from hylomorph.engines.colmap import sfm
from hylomorph.ui.dialogs import (
    calibrated_seconds,
    format_duration,
    part_factors,
    record_part_time,
    record_stage_time,
)
from hylomorph.ui.progress import StageProgressDialog
from hylomorph.ui.task_manager import ERROR, RUNNING, STOPPED, SUCCESS
from hylomorph.ui.window.base import WindowPart
from hylomorph.ui.window.shared import logger
from hylomorph.ui.workers import StageWorker


class StagesMixin(WindowPart):
    """Part of MainWindow. Running a stage in the background: progress, cancel, failure, timing."""

    def _run_stage(
        self,
        label: str,
        fn,
        args: tuple,
        on_succeeded,
        kwargs: dict | None = None,
        estimate: tuple[str, float | dict[str, float]] | None = None,
        log_dir: Path | None = None,
        step: tuple[str, object, dict | None] | None = None,
        live=None,
        background: bool = False,
        isolated: bool = False,
    ) -> None:
        """Run an engine stage off the GUI thread, with a progress dialog
        (overall bar from the time estimate, step bar from real counts),
        live Console output, a log file and a Cancel button.

        `estimate` is (calibration key, model seconds or {part: seconds}):
        the dialog shows the model times this PC's learned factor, and a
        successful run updates that factor. Given in parts, the dialog
        revises the time left as the parts go by, and each part learns
        its own factor. `live`: a GUI-side handler for what the stage sends
        to its `preview` callback (the model as it forms); the viewport's
        live picture is let go when the stage ends. `background`: no progress
        window at first, only the status-bar button that opens it.
        `isolated`: the stage runs in its own process (engines.isolated), so
        its memory is not added to the window's and goes back when it ends.

        A main stage (one with a `step`, or isolated) first checks the
        machine's memory: saturated, the user chooses to wait or to start
        anyway. It also keeps a reference save of the project as it was.
        """
        if self._stage_thread is not None:
            QMessageBox.information(self, label, "Another stage is already running.")
            return
        main = step is not None or isolated
        if main and not self.headless and self._batch is None:
            from hylomorph.ui import memory_guard

            if not memory_guard.ready_for_stage(self, label, self._save_project):
                self.statusBar().showMessage(f"{label}: not started (memory saturated)", 8000)
                return
        if main and self.project is not None:
            self._reference_save(f"Before {step[0] if step else label}")

        self.bottom_tabs.setCurrentWidget(self.console_panel)
        stamp = time.strftime("%Y%m%d_%H%M%S")
        slug = re.sub(r"[^A-Za-z0-9]+", "_", label).strip("_").lower()[:48]
        logs = log_dir or (self.project.processing_dir / "logs" if self.project else None)
        self._stage_log = logs / f"{stamp}_{slug}.log" if logs is not None else None
        if self._stage_log is not None:
            self.console_panel.start_file(self._stage_log)
        self.console_panel.append_stage(f"— {label} —")
        self.statusBar().showMessage(f"Processing: {label} — see Console for progress…")
        self._set_workflow_actions_enabled(False)

        self._stage_estimate = estimate
        model_parts = estimate[1] if estimate and isinstance(estimate[1], dict) else None
        # Processing record: (stage, settings, context) of a main stage, so a
        # success adds a step to the chunk's flow (core.provenance).
        self._stage_step = None
        if step is not None and self.project is not None and self.project.active_chunk is not None:
            self._stage_step = {
                "stage": step[0],
                "settings": step[1],
                "context": step[2],
                "chunk": self.project.active_chunk.id,
                "started": time.time(),
            }
            if sfm.is_available():
                import pycolmap

                pycolmap.set_random_seed(provenance.SEED)
        shown = calibrated_seconds(*estimate) if estimate else None
        if shown:
            self.console_panel.append_stage(f"Estimated time: {format_duration(shown)}")
        self._stage_cancelled, self._stage_error = False, ""
        chunk_name = (
            self.project.active_chunk.name if self.project and self.project.active_chunk else ""
        )
        running = self.tasks.running() if self._batch is not None else None
        if running is not None:
            self._stage_task = None  # the batch's task: the batch closes it
            self.tasks.update(running, log=self._stage_log, estimate=shown, fraction=None)
        else:
            self._stage_task = self.tasks.add(step[0] if step else label, chunk_name, state=RUNNING)
            self.tasks.update(self._stage_task, log=self._stage_log, estimate=shown)

        self._stage_started = time.monotonic()
        self._stage_ok = False
        self._stage_thread = QThread(self)
        self._stage_worker = StageWorker(fn, *args, isolated=isolated, **(kwargs or {}))
        self._stage_worker.moveToThread(self._stage_thread)
        self._stage_label = label
        if live is not None:
            self._stage_worker.show_live(live)

        calibrated_parts = None
        if estimate is not None and model_parts is not None:
            factors = part_factors(estimate[0], model_parts)
            calibrated_parts = {p: s * factors[p] for p, s in model_parts.items()}
        self._progress = StageProgressDialog(
            label, shown, self._stage_worker.cancellable, self, parts=calibrated_parts
        )
        self._progress.cancel_requested.connect(self._cancel_stage)
        self._progress.summary.connect(self._show_stage_summary)
        if background:
            self._show_stage_summary(label)
        else:
            self._progress.show()
        self._step_started = time.monotonic()

        self._stage_thread.started.connect(self._stage_worker.run)
        self._stage_worker.log.connect(self.console_panel.append_stage)
        self._stage_worker.log.connect(self._update_progress_dialog)
        self._stage_worker.native_log.connect(self.console_panel.append_native)
        self._stage_worker.progress_hint.connect(self._update_progress_dialog)
        self._stage_worker.succeeded.connect(self._mark_stage_ok)
        self._stage_worker.succeeded.connect(on_succeeded)
        self._stage_worker.failed.connect(
            self._on_stage_failed
        )  # bound method: runs on the GUI thread
        self._stage_worker.cancelled.connect(self._on_stage_cancelled)
        self._stage_worker.finished.connect(self._on_stage_finished)

        self._stage_thread.start()
        self._update_history_actions()  # no undo while a stage runs

    def _reference_save(self, label: str) -> None:
        """A copy of the project's state to come back to (File > Reference
        Saves); never written over the project file."""
        from hylomorph.core import references

        try:
            ref = references.save(self.project, label)
        except OSError as exc:
            logger.warning("Reference save failed: %s", exc)
            return
        if ref is not None:
            self.console_panel.append_stage(f"Reference save: {ref.label}")

    def _mark_stage_ok(self, result) -> None:
        self._stage_ok = True
        record, self._stage_step = self._stage_step, None
        chunk = (
            self.project.manifest.chunks.get(record["chunk"]) if record and self.project else None
        )
        if chunk is not None:
            chunk.processing_steps.append(
                provenance.make_step(
                    record["stage"],
                    record["settings"],
                    result,
                    record["started"],
                    time.time() - record["started"],
                    provenance.SEED,
                    record["context"],
                )
            )
            if self._stage_log is not None:
                chunk.processing_steps[-1]["log"] = str(self._stage_log)
            self._step_awaits_commit = True

    def _show_stage_summary(self, text: str) -> None:
        """The running stage in the status bar; a click shows its window."""
        button = getattr(self, "_stage_button", None)
        if button is None:
            from PySide6.QtWidgets import QPushButton

            button = QPushButton(self)
            button.setFlat(True)
            button.setToolTip("Show the running stage")
            button.clicked.connect(self._show_stage_window)
            self.statusBar().addPermanentWidget(button)
            self._stage_button = button
        button.setText(f"⏵ {text}")
        button.show()

    def _show_stage_window(self) -> None:
        if self._progress is not None:
            self._progress.show()
            self._progress.raise_()
            self._progress.activateWindow()

    def _update_progress_dialog(self, message: str) -> None:
        """Step bar: a real fraction when the message carries counts
        ("12/148 photos"), the sliding-bricks animation otherwise."""
        if self._progress is None:
            return
        match = self._PROGRESS_RE.search(message)
        task = self.tasks.running()
        if task is not None and match and int(match.group(2)):
            task.fraction = min(1.0, int(match.group(1)) / int(match.group(2)))
        if match:
            self._progress.set_step(message, int(match.group(1)), int(match.group(2)))
        else:
            self._progress.set_step(message)

    def _cancel_stage(self) -> None:
        if self._stage_worker is None:
            return
        self._stage_worker.cancel()
        if self._progress is not None:
            self._progress.set_cancelling()
        self.console_panel.append_stage("Cancel requested…")

    def _on_stage_cancelled(self) -> None:
        """Nothing a cancelled stage wrote becomes current: go back to the
        last recorded state (its partial folder is left for Free Disk Space)."""
        self.console_panel.append_stage(f"— {self._stage_label}: cancelled —")
        if self.project is not None:
            state = self.project.history.current()
            if state is not None:
                self.project.restore(state)
        self._refresh_all()
        self.statusBar().showMessage(f"{self._stage_label}: cancelled", 8000)
        self._stage_cancelled = True
        if self._batch is not None:
            self._batch["cancelled"] = True

    def _on_stage_failed(self, message: str) -> None:
        label = self._stage_label
        self._stage_error = message
        logger.error("%s failed: %s", label, message)
        chunk = self.project.active_chunk if self.project else None
        if chunk is not None:
            for field in (
                "sparse_cloud_status",
                "dense_cloud_status",
                "mesh_status",
                "texture_status",
            ):
                if getattr(chunk, field) == ReconstructionStatus.BUILDING:
                    setattr(chunk, field, ReconstructionStatus.FAILED)
            self._refresh_all()
        if label.startswith("Open Project"):
            self.project_opened.emit(False)
        if self._batch is not None:
            self._batch["error"] = message
            self.console_panel.append_stage(f"Batch: {label} failed: {message}")
        elif not self.headless:
            QMessageBox.critical(self, f"{label} failed", message)

    def _memory_items(self) -> list[tuple[str, int]]:
        """What this session holds in memory: loaded clouds and results."""

        def size(value, depth: int = 0) -> int:
            if isinstance(value, np.ndarray):
                return int(value.nbytes)
            if depth > 2:
                return 0
            if isinstance(value, (tuple, list)):
                return sum(size(v, depth + 1) for v in value)
            if isinstance(value, dict):
                return sum(size(v, depth + 1) for v in value.values())
            if hasattr(value, "__dict__"):
                return sum(size(v, depth + 1) for v in vars(value).values())
            return 0

        names = {"dense": "Dense clouds", "sparse": "Tie points and cameras", "mesh": "Models"}
        out: dict[str, int] = {}
        for key, value in self._result_cache.items():
            kind = (
                names.get(key[0], "Other results")
                if isinstance(key, tuple) and key
                else "Other results"
            )
            out[kind] = out.get(kind, 0) + size(value)
        if self._precision is not None:
            out["Precision map"] = size(self._precision[1])
        return sorted(out.items(), key=lambda kv: -kv[1])

    def _on_stage_finished(self) -> None:
        elapsed = time.monotonic() - self._stage_started
        self.console_panel.append_stage(
            f"— finished in {elapsed // 60:.0f} min {elapsed % 60:.0f} s —"
        )
        self.console_panel.stop_file()
        if self._stage_ok and self._stage_estimate is not None:
            key, model = self._stage_estimate
            parts = model if isinstance(model, dict) else None
            record_stage_time(key, elapsed, sum(parts.values()) if parts else float(model))
            clock = self._progress.clock if self._progress is not None else None
            if parts and clock is not None:
                for part, seconds in clock.durations(elapsed).items():
                    record_part_time(key, part, seconds, parts[part])
        self.resources_panel.project_changed()
        button = getattr(self, "_stage_button", None)
        if button is not None:
            button.hide()
        if self._progress is not None:
            self._progress.finish()
            self._progress.close()
            self._progress.deleteLater()
            self._progress = None
        self.statusBar().showMessage("Ready")
        task, self._stage_task = self._stage_task, None
        if task is not None:
            state = SUCCESS if self._stage_ok else STOPPED if self._stage_cancelled else ERROR
            self.tasks.finish(task, state, self._stage_error)

        if self._stage_thread is not None:
            self._stage_thread.quit()
            self._stage_thread.wait()
            self._stage_thread.deleteLater()
        self._stage_thread = None
        self._stage_worker = None
        self.viewport.end_live()
        self._set_workflow_actions_enabled(True)
        self._update_history_actions()
        after, self._after_stage = self._after_stage, None
        if after is not None:
            after()
        if self._batch is not None and self._batch.get("running"):
            self._batch_step_done(self._stage_ok)

    @staticmethod
    def _version_name(prefix: str) -> str:
        return f"{prefix}_{time.strftime('%Y%m%d_%H%M%S')}"
