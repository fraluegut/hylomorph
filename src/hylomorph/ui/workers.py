"""Generic background worker that keeps long-running engine calls off the
GUI thread. Running COLMAP/Open3D synchronously on the main thread would
freeze the whole window (no repaint, no animated progress bar, no way to
tell "processing" apart from "hung"). This QObject runs inside a QThread
instead and reports back via signals, which Qt auto-marshals onto the GUI
thread.

Every engine function this wraps must accept a `progress: Callable[[str],
None]` keyword argument.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from PySide6.QtCore import QObject, Signal


class StageWorker(QObject):
    log = Signal(str)
    succeeded = Signal(object)
    failed = Signal(str)
    finished = Signal()

    def __init__(self, fn: Callable[..., Any], *args: Any, **kwargs: Any) -> None:
        super().__init__()
        self._fn = fn
        self._args = args
        self._kwargs = kwargs

    def run(self) -> None:
        try:
            result = self._fn(*self._args, progress=self.log.emit, **self._kwargs)
        except Exception as exc:  # noqa: BLE001 — must not crash the worker thread
            self.failed.emit(str(exc))
        else:
            self.succeeded.emit(result)
        finally:
            self.finished.emit()
