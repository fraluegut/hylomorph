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
"""

from __future__ import annotations

import inspect
import multiprocessing as mp
import queue
import signal
import threading
import traceback
from collections.abc import Callable
from typing import Any

from hylomorph.engines.cancel import CancelToken, StageCancelled


class StageProcessError(RuntimeError):
    """The stage failed in its process; `details` is its traceback."""

    def __init__(self, message: str, details: str = "", out_of_memory: bool = False) -> None:
        super().__init__(message)
        self.details = details
        self.out_of_memory = out_of_memory


def _child(fn, args, kwargs, out, cancel_event) -> None:
    from hylomorph.engines import memory

    token = CancelToken()

    def watch() -> None:
        cancel_event.wait()
        token.cancel()

    threading.Thread(target=watch, daemon=True).start()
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
        out.put(("ok", result))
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
    proc = ctx.Process(target=_child, args=(fn, args, kwargs, out, cancel_event), daemon=True)
    proc.start()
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
