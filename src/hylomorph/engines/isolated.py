"""Run a stage in its own process.

A stage run in a thread of the application adds its memory to all the
application already holds (clouds, models, textures on screen): a large
orthomosaic then fails for want of memory the stage alone never needed.
In its own process the stage starts from nothing, gives all its memory
back to the system when it ends, and if the system has to stop it, the
application stays open and says so.

The stage function must be importable (a module-level function) and its
arguments and result picklable. Its messages come back through a queue
as they are said; Cancel reaches it through an event the child watches.

Large arrays (clouds) do not go through the pipe: pickling them would
make one more copy in the window's process just when memory is short.
Each goes to a temporary .npy file the child maps copy-on-write, so its
pages are read from disk (or the system's cache) as they are used.

Stages that record their outcome on a project object they are given (a
chunk's status and paths) do it on the child's copy: the fields of the
pydantic models among the arguments that the stage changed are sent back
with the result and set on the originals, so the stage needs no change.
"""

from __future__ import annotations

import inspect
import io
import multiprocessing as mp
import os
import pickle
import queue
import shutil
import signal
import sys
import tempfile
import threading
import time
import traceback
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np

from hylomorph.engines.cancel import CancelToken, StageCancelled

#: Arrays from this size go through a mapped file, not the pipe.
MAP_BYTES = 64 * 1024 * 1024


def _load_mapped(path: str) -> np.ndarray:
    return np.load(path, mmap_mode="c")  # copy-on-write: a stage may write into it


class _Pickler(pickle.Pickler):
    """Pickles large arrays as a mapped file in `folder`."""

    def __init__(self, file, folder: Path) -> None:
        super().__init__(file, protocol=pickle.HIGHEST_PROTOCOL)
        self.folder = folder
        self.count = 0

    def reducer_override(self, obj):
        if (
            type(obj) is np.ndarray
            and obj.nbytes >= MAP_BYTES
            and obj.dtype.kind in "biufc"
            and not obj.dtype.hasobject
        ):
            path = self.folder / f"array_{self.count}.npy"
            self.count += 1
            np.save(path, np.ascontiguousarray(obj))
            return _load_mapped, (str(path),)
        return NotImplemented


def _scratch() -> Path:
    """A folder on disk for the mapped arrays: /tmp is often in memory
    (tmpfs), which would defeat the purpose."""
    if sys.platform == "win32":
        base = Path(tempfile.gettempdir())
    else:
        base = Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache")
    folder = base / "hylomorph" / "stages"
    try:
        folder.mkdir(parents=True, exist_ok=True)
    except OSError:
        return Path(tempfile.gettempdir())
    _forget_stale(folder)
    return folder


#: A stage's files older than this were left by a run that was killed.
STALE_SECONDS = 24 * 3600


def _forget_stale(folder: Path) -> None:
    """Remove the folders of stages killed before they could clean up
    (the program closed by force, the machine switched off)."""
    now = time.time()
    for old in folder.glob("stage_*"):
        try:
            if now - old.stat().st_mtime > STALE_SECONDS:
                shutil.rmtree(old, ignore_errors=True)
        except OSError:
            pass


def _dump(value, folder: Path) -> bytes:
    buffer = io.BytesIO()
    _Pickler(buffer, folder).dump(value)
    return buffer.getvalue()


class StageProcessError(RuntimeError):
    """The stage failed in its process; `details` is its traceback."""

    def __init__(self, message: str, details: str = "", out_of_memory: bool = False) -> None:
        super().__init__(message)
        self.details = details
        self.out_of_memory = out_of_memory


def _models(args: tuple, kwargs: dict) -> dict:
    """The pydantic models among the arguments, by position or name."""
    from pydantic import BaseModel

    found = {i: a for i, a in enumerate(args) if isinstance(a, BaseModel)}
    found.update({k: v for k, v in kwargs.items() if isinstance(v, BaseModel)})
    return found


def _changes(before: dict, models: dict) -> dict:
    out = {}
    for key, model in models.items():
        now = model.model_dump(mode="python")
        changed = {f: getattr(model, f) for f, v in now.items() if before[key].get(f) != v}
        if changed:
            out[key] = changed
    return out


def _apply(changes: dict, args: tuple, kwargs: dict) -> None:
    for key, fields in changes.items():
        model = args[key] if isinstance(key, int) else kwargs[key]
        for name, value in fields.items():
            setattr(model, name, value)


def _child(payload, out, cancel_event) -> None:
    from hylomorph.engines import memory

    fn, args, kwargs = pickle.loads(payload)

    token = CancelToken()

    def watch() -> None:
        cancel_event.wait()
        token.cancel()

    threading.Thread(target=watch, daemon=True).start()
    models = _models(args, kwargs)
    before = {k: m.model_dump(mode="python") for k, m in models.items()}
    if "cancel_token" in inspect.signature(fn).parameters:
        kwargs = {**kwargs, "cancel_token": token}
    try:
        result = fn(*args, progress=lambda m: out.put(("log", str(m))), **kwargs)
    except StageCancelled:
        out.put(("cancelled",))
    except BaseException as exc:  # noqa: BLE001 — everything goes back to the parent
        if token.cancelled:
            out.put(("cancelled",))
        else:
            out.put(("error", str(exc), traceback.format_exc(), memory.is_out_of_memory(exc)))
    else:
        out.put(("ok", result, _changes(before, models)))
    out.close()
    out.join_thread()


def run(
    fn: Callable[..., Any],
    args: tuple,
    kwargs: dict,
    progress: Callable[[str], None],
    cancel_token: CancelToken | None = None,
) -> Any:
    """`fn(*args, progress=…, cancel_token=…, **kwargs)` in a new process;
    its result, or its error raised here."""
    ctx = mp.get_context("spawn")  # never fork a Qt application
    out = ctx.Queue()
    cancel_event = ctx.Event()
    folder = Path(tempfile.mkdtemp(prefix="stage_", dir=_scratch()))
    try:
        payload = _dump((fn, args, kwargs), folder)
        proc = ctx.Process(target=_child, args=(payload, out, cancel_event), daemon=True)
        del payload
        proc.start()
        return _follow(proc, out, cancel_event, args, kwargs, progress, cancel_token)
    finally:
        shutil.rmtree(folder, ignore_errors=True)


def _follow(proc, out, cancel_event, args, kwargs, progress, cancel_token) -> Any:
    try:
        while True:
            if cancel_token is not None and cancel_token.cancelled:
                cancel_event.set()
            try:
                msg = out.get(timeout=0.3)
            except queue.Empty:
                if not proc.is_alive():
                    try:  # the last message may still be in the pipe
                        msg = out.get(timeout=1.0)
                    except queue.Empty:
                        break
                else:
                    continue
            kind = msg[0]
            if kind == "log":
                progress(msg[1])
            elif kind == "ok":
                _apply(msg[2], args, kwargs)
                return msg[1]
            elif kind == "cancelled":
                raise StageCancelled("Cancelled")
            else:
                _, text, details, oom = msg
                if oom:
                    text = f"Out of memory: {text}"
                raise StageProcessError(text, details, oom)
    finally:
        proc.join(timeout=5)
        if proc.is_alive():
            proc.kill()
            proc.join()
    if cancel_token is not None and cancel_token.cancelled:
        raise StageCancelled("Cancelled")
    code = proc.exitcode
    if code is not None and code < 0 and -code == getattr(signal, "SIGKILL", 9):
        raise StageProcessError(
            "The system stopped the stage: it ran out of memory. Close other programs "
            "or choose a coarser setting, and try again.",
            out_of_memory=True,
        )
    raise StageProcessError(f"The stage's process ended unexpectedly (exit code {code})")
