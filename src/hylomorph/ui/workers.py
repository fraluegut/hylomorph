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

import inspect
from collections.abc import Callable
from typing import Any

from PySide6.QtCore import QObject, Signal

from hylomorph.engines.cancel import CancelToken, StageCancelled
from hylomorph.engines.native_log import NativeOutputCapture


class StageWorker(QObject):
    #: Stage messages from our own code: Console and progress dialog.
    log = Signal(str)
    #: Raw COLMAP / Open3D output: Console only.
    native_log = Signal(str)
    #: Progress parsed from native output ("…: i/n photos"): dialog only.
    progress_hint = Signal(str)
    succeeded = Signal(object)
    failed = Signal(str)
    cancelled = Signal()
    finished = Signal()
    #: The result as it forms (a stage given `preview=`): see show_live().
    preview = Signal(object)

    def __init__(self, fn: Callable[..., Any], *args: Any, **kwargs: Any) -> None:
        super().__init__()
        self._fn = fn
        self._args = args
        self._kwargs = kwargs

        self.token = CancelToken()
        self.cancellable = "cancel_token" in inspect.signature(fn).parameters
        if self.cancellable:
            self._kwargs["cancel_token"] = self.token

    def show_live(self, handler: Callable[[Any], None]) -> None:
        """Pass the stage a `preview` callback; what it sends reaches
        `handler` on the GUI thread."""
        self._kwargs["preview"] = self.preview.emit
        self.preview.connect(handler)

    def cancel(self) -> None:
        """Ask the stage to stop (called from the GUI thread)."""
        self.token.cancel()

    def run(self) -> None:
        try:
            with NativeOutputCapture(self.native_log.emit, self.progress_hint.emit):
                result = self._fn(*self._args, progress=self.log.emit, **self._kwargs)
            if self.token.cancelled:
                raise StageCancelled("Cancelled")
        except StageCancelled:
            self.cancelled.emit()
        except Exception as exc:  # noqa: BLE001 — must not crash the worker thread
            if self.token.cancelled:  # COLMAP may fail oddly once interrupted
                self.cancelled.emit()
            else:
                self.failed.emit(str(exc))
        else:
            self.succeeded.emit(result)
        finally:
            self.finished.emit()
