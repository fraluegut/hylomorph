"""The host: Hylomorph's side of the link, inside the window's process.

A QTcpServer on 127.0.0.1 answers the MCP server's requests on the GUI
thread, so a command touches the window exactly as a click would. A long
command (open a project, run steps) starts the work and answers at once;
`status` follows it.

In the window, the host runs only while the user allows it (AI > Allow
AI Control); the status bar shows when a model is connected. Replacing
an unsaved project needs the user's yes in the window.
"""

from __future__ import annotations

import base64
import json
import os
import secrets
import time
from collections import deque
from pathlib import Path
from typing import Any

from PySide6.QtCore import QBuffer, QByteArray, QIODevice, QObject, Signal
from PySide6.QtNetwork import QHostAddress, QTcpServer, QTcpSocket

from hylomorph import __version__
from hylomorph.automation import protocol

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp", ".webp"}
VIEWS = ("front", "right", "top", "back", "left", "bottom", "perspective")
#: Lines of Console kept for `log`.
LOG_LINES = 4000


def _chunk_summary(chunk) -> dict:
    status = lambda s: getattr(s, "value", str(s))
    return {
        "id": chunk.id,
        "name": chunk.name,
        "photos": chunk.photo_count,
        "alignment": {
            "status": status(chunk.sparse_cloud_status),
            "cameras_aligned": chunk.camera_count_aligned,
            "tie_points": chunk.sparse_point_count,
            "mean_reprojection_error_px": round(chunk.mean_reprojection_error, 3),
            "mean_track_length": round(chunk.mean_track_length, 2),
        },
        "dense_cloud": {
            "status": status(chunk.dense_cloud_status),
            "points": chunk.dense_point_count,
            "quality": chunk.dense_quality,
            "path": chunk.dense_cloud_path,
        },
        "model": {
            "status": status(chunk.mesh_status),
            "faces": chunk.mesh_face_count,
            "vertices": chunk.mesh_vertex_count,
            "path": chunk.mesh_path,
        },
        "texture": {
            "status": status(chunk.texture_status),
            "size": chunk.texture_size,
            "folder": chunk.texture_dir,
        },
        "dem": chunk.dem_path,
        "orthomosaics": [o.get("name") or o.get("path") for o in chunk.orthomosaics],
        "scale_metres_per_unit": chunk.metres_per_unit,
    }


def jobs_for(steps: list[str], settings: dict[str, dict[str, Any]] | None, save: bool) -> list:
    """Batch jobs from step names (short, as the command line's, or full)
    and their settings ({step: {setting: value}}); ValueError when one is
    unknown or a value is not allowed."""
    from hylomorph.cli.main import STEPS
    from hylomorph.core import batch, plugins

    known = STEPS | {kind.lower(): kind for kind in batch.JOB_TYPES}
    known |= {name.lower().replace(" ", "-"): name for name in plugins.PLUGINS}

    def kind_of(name: str) -> str:
        kind = known.get(name.strip().lower())
        if kind is None:
            raise ValueError(f"Unknown step '{name}'. Known: {', '.join(sorted(STEPS))}")
        return kind

    jobs = [batch.BatchJob(kind_of(s)) for s in steps]
    for step, values in (settings or {}).items():
        kind = kind_of(step)
        targets = [j for j in jobs if j.kind == kind]
        if not targets:
            raise ValueError(f"Settings for '{step}', which is not among the steps")
        for name, value in values.items():
            for job in targets:
                if name not in job.values:
                    raise ValueError(
                        f"{kind} has no setting '{name}' (it has: {', '.join(job.values)})"
                    )
                current = job.values[name]
                if isinstance(current, float) and isinstance(value, int):
                    value = float(value)
                allowed = batch.JOB_TYPES[kind].choices.get(name)
                if allowed and value not in allowed:
                    raise ValueError(
                        f"{kind}.{name} must be one of: {', '.join(map(str, allowed))}"
                    )
                job.values[name] = value
    if save and not any(j.kind == "Save Project" for j in jobs):
        jobs.append(batch.BatchJob("Save Project"))
    return jobs


def step_catalog() -> dict:
    """Every step: its short name, what it does, its settings and choices."""
    from hylomorph.cli.main import STEPS
    from hylomorph.core import batch

    short = {v: k for k, v in STEPS.items()}
    out = {}
    for kind, job_type in batch.JOB_TYPES.items():
        out[kind] = {
            "short": short.get(kind),
            "help": job_type.help,
            "settings": {
                name: {"default": value, "choices": list(job_type.choices.get(name, ())) or None}
                for name, value in batch.default_values(kind).items()
            },
        }
    return out


def _jsonable(value):
    return json.loads(json.dumps(value, default=str))


class Commands:
    """What a model may ask of the window."""

    def __init__(self, window, mode: str) -> None:
        self.window = window
        self.mode = mode  # "window" or "headless"
        self.lines: deque[str] = deque(maxlen=LOG_LINES)
        self.last_message = ""
        self.batch_results: list | None = None
        window.console_panel._queued.connect(self._on_line)
        window.batch_finished.connect(self._on_batch_finished)

    # -- following the window ----------------------------------------------

    def _on_line(self, line: str, kind: str) -> None:
        self.lines.append(line)
        if kind == "stage":
            self.last_message = line.split("STAGE", 1)[-1].strip()

    def _on_batch_finished(self, results: list) -> None:
        self.batch_results = [
            {"chunk": c, "step": k, "status": s, "note": n} for c, k, s, n in results
        ]

    @property
    def busy(self) -> bool:
        w = self.window
        return w._stage_thread is not None or w._batch is not None

    def _ask(self, title: str, text: str) -> bool:
        """The user's yes, in the window; a hidden host has no one to ask."""
        if self.mode != "window":
            return True
        from PySide6.QtWidgets import QMessageBox

        answer = QMessageBox.question(self.window, title, text)
        return answer == QMessageBox.StandardButton.Yes

    def _idle(self) -> None:
        if self.busy:
            raise ValueError("A stage is running: wait for it (status) or cancel it first")

    def _replace_allowed(self, what: str) -> None:
        project = self.window.project
        if (
            project is not None
            and project.dirty
            and not self._ask(
                "AI Control",
                f"The AI asks to {what}. The current project has unsaved changes: go on?",
            )
        ):
            raise ValueError("The user kept the current project (unsaved changes)")

    # -- commands ---------------------------------------------------------

    def hello(self) -> dict:
        return {"version": __version__, "mode": self.mode, "pid": os.getpid()}

    def status(self) -> dict:
        w = self.window
        project = w.project
        task = w.tasks.running()
        running = None
        if self.busy:
            elapsed = task.seconds() if task is not None else None
            running = {
                "stage": getattr(w, "_stage_label", "") if w._stage_thread is not None else "",
                "batch_step": (
                    f"{w._batch['index'] + 1}/{len(w._batch['steps'])}"
                    if w._batch is not None
                    else None
                ),
                "message": self.last_message,
                "progress": round(task.progress(), 3)
                if task is not None and task.progress() is not None
                else None,
                "elapsed_s": round(elapsed) if elapsed is not None else None,
                "estimate_s": round(task.estimate) if task and task.estimate else None,
            }
        from hylomorph.engines import memory

        mem = memory.read()
        return _jsonable(
            {
                "mode": self.mode,
                "busy": self.busy,
                "running": running,
                "last_batch": self.batch_results,
                "project": None
                if project is None
                else {
                    "name": project.name,
                    "path": str(project.manifest_path) if project.manifest_path else None,
                    "unsaved_changes": project.dirty,
                    "active_chunk": project.manifest.active_chunk_id,
                    "chunks": [_chunk_summary(c) for c in project.manifest.chunks.values()],
                },
                "memory": None
                if mem is None
                else {
                    "free_gb": round(mem.available / memory.GB, 1),
                    "total_gb": round(mem.total / memory.GB, 1),
                    "saturated": mem.saturated,
                },
            }
        )

    def new_project(self, name: str = "Untitled Project", path: str | None = None) -> dict:
        self._idle()
        self._replace_allowed("start a new project")
        from hylomorph.core.project import Project

        w = self.window
        w.documents.close_all()
        w.project = Project.new(name)
        if path:
            target = Path(path).expanduser()
            target = target if target.suffix == ".hyl" else target.with_suffix(".hyl")
            w.project.save_as(target.resolve())
        w.project.history.reset("New project", w.project.snapshot())
        w._refresh_all()
        w._update_history_actions()
        return self.status()["project"]

    def open_project(self, path: str) -> dict:
        self._idle()
        target = Path(path).expanduser().resolve()
        if not target.is_file():
            raise ValueError(f"No project file at {target}")
        self._replace_allowed(f"open {target.name}")
        self.window.project.dirty = False  # the user agreed: no second question
        self.window._open_project_path(target)
        return {"opening": str(target), "note": "Loads in the background: follow it with status"}

    def save_project(self, path: str | None = None) -> dict:
        self._idle()
        project = self.window.project
        if path:
            target = Path(path).expanduser()
            target = target if target.suffix == ".hyl" else target.with_suffix(".hyl")
            project.save_as(target.resolve())
        elif project.manifest_path is None:
            raise ValueError("The project has never been saved: give a path ending in .hyl")
        else:
            project.save()
        return {"saved": str(project.manifest_path)}

    def add_photos(self, paths: list[str]) -> dict:
        self._idle()
        files: list[Path] = []
        for item in paths:
            p = Path(item).expanduser()
            if p.is_dir():
                files += sorted(f for f in p.rglob("*") if f.suffix.lower() in IMAGE_SUFFIXES)
            elif p.is_file():
                files.append(p)
            else:
                raise ValueError(f"Not found: {p}")
        chunk = self.window.project.active_chunk
        before = chunk.photo_count if chunk else 0
        self.window._import_files([f.resolve() for f in files])
        chunk = self.window.project.active_chunk
        return {
            "given": len(files),
            "photos_in_chunk": chunk.photo_count,
            "added": chunk.photo_count - before,
        }

    def list_steps(self) -> dict:
        return _jsonable(step_catalog())

    def run_steps(self, steps: list[str], settings: dict | None = None, save: bool = True) -> dict:
        self._idle()
        jobs = jobs_for(steps, settings, save and self.window.project.manifest_path is not None)
        if not jobs:
            raise ValueError("No steps given")
        self.batch_results = None
        self.window._start_batch(jobs, "AI")
        return {
            "started": [{"step": j.kind, "settings": j.values} for j in jobs],
            "note": "Runs in the background: follow it with status",
        }

    def cancel(self) -> dict:
        w = self.window
        if not self.busy:
            return {"cancelled": False, "note": "Nothing is running"}
        if w._batch is not None:
            w._batch["cancelled"] = True
        w._cancel_stage()
        return {"cancelled": True}

    def log(self, lines: int = 80) -> list[str]:
        return list(self.lines)[-max(1, min(int(lines), LOG_LINES)) :]

    def screenshot(self, view: str | None = None, width: int = 1024) -> dict:
        if self.mode != "window":
            raise ValueError("Screenshots need the Hylomorph window (no window in this mode)")
        w = self.window
        if view:
            if view not in VIEWS:
                raise ValueError(f"view must be one of: {', '.join(VIEWS)}")
            w.viewport.set_view(view)
        image = w.viewport.gl_view.grabFramebuffer()
        if width and image.width() > width:
            from PySide6.QtCore import Qt

            image = image.scaledToWidth(int(width), Qt.TransformationMode.SmoothTransformation)
        data = QByteArray()
        buffer = QBuffer(data)
        buffer.open(QIODevice.OpenModeFlag.WriteOnly)
        image.save(buffer, "PNG")
        return {"png_base64": base64.b64encode(data.data()).decode("ascii")}


class Host(QObject):
    """The server: listens, checks the token, runs the command, answers."""

    connected = Signal(bool)  # a client connected / the last one left

    def __init__(self, window, mode: str = "window", host_file: Path | None = None) -> None:
        super().__init__(window)
        self.commands = Commands(window, mode)
        self.token = secrets.token_urlsafe(24)
        self.host_file = host_file or protocol.HOST_FILE
        self._server = QTcpServer(self)
        self._server.newConnection.connect(self._accept)
        self._clients: dict[QTcpSocket, bytes] = {}
        self.started_at = time.time()

    @property
    def port(self) -> int:
        return int(self._server.serverPort())

    def start(self) -> None:
        other = protocol.read_host(self.host_file)
        if other is not None and int(other.get("pid", 0)) != os.getpid():
            raise RuntimeError(
                f"Another Hylomorph (process {other['pid']}) is already under AI control"
            )
        if not self._server.listen(QHostAddress(QHostAddress.SpecialAddress.LocalHost), 0):
            raise RuntimeError(f"Could not listen: {self._server.errorString()}")
        protocol.write_private(
            self.host_file,
            json.dumps(
                {
                    "port": self.port,
                    "token": self.token,
                    "pid": os.getpid(),
                    "mode": self.commands.mode,
                    "version": __version__,
                }
            ),
        )

    def stop(self) -> None:
        for sock in list(self._clients):
            sock.disconnectFromHost()
        self._clients.clear()
        self._server.close()
        info = protocol.read_host(self.host_file)
        if info is None or int(info.get("pid", 0)) == os.getpid():
            self.host_file.unlink(missing_ok=True)

    def _accept(self) -> None:
        while self._server.hasPendingConnections():
            sock = self._server.nextPendingConnection()
            self._clients[sock] = b""
            sock.readyRead.connect(lambda s=sock: self._read(s))
            sock.disconnected.connect(lambda s=sock: self._gone(s))
            self.connected.emit(True)

    def _gone(self, sock: QTcpSocket) -> None:
        self._clients.pop(sock, None)
        sock.deleteLater()
        if not self._clients:
            self.connected.emit(False)

    def _read(self, sock: QTcpSocket) -> None:
        if sock not in self._clients:
            return
        buffer = self._clients[sock] + sock.readAll().data()
        while b"\n" in buffer:
            line, _, buffer = buffer.partition(b"\n")
            answer = self.handle(line)
            sock.write(QByteArray(json.dumps(answer).encode("utf-8") + b"\n"))
        if sock in self._clients:
            self._clients[sock] = buffer

    def handle(self, line: bytes) -> dict:
        try:
            request = json.loads(line)
        except ValueError:
            return {"id": None, "error": "Not JSON"}
        rid = request.get("id")
        if not secrets.compare_digest(str(request.get("token", "")), self.token):
            return {"id": rid, "error": "Wrong token"}
        method = request.get("method")
        if method not in protocol.METHODS:
            return {"id": rid, "error": f"Unknown method {method!r}"}
        try:
            result = getattr(self.commands, method)(**(request.get("params") or {}))
        except (ValueError, TypeError, RuntimeError, OSError) as exc:
            return {"id": rid, "error": str(exc)}
        return {"id": rid, "result": result}
