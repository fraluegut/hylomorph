"""Background workers that keep long-running engine calls off the GUI thread.

Running COLMAP synchronously on the main thread would freeze the whole
window (no repaint, no animated progress bar, no way to tell "processing"
apart from "hung"). These QObjects run inside a QThread instead and report
back via signals, which Qt auto-marshals onto the GUI thread.
"""

from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import QObject, Signal

from hylomorph.core.chunk import Chunk
from hylomorph.engines.colmap import sfm
from hylomorph.engines.colmap.sfm import AlignmentResult


class AlignWorker(QObject):
    log = Signal(str)
    succeeded = Signal(object)  # AlignmentResult
    failed = Signal(str)
    finished = Signal()

    def __init__(self, chunk: Chunk, workspace_dir: Path) -> None:
        super().__init__()
        self._chunk = chunk
        self._workspace_dir = workspace_dir

    def run(self) -> None:
        try:
            result: AlignmentResult = sfm.align_photos(
                self._chunk, self._workspace_dir, progress=self.log.emit
            )
        except Exception as exc:  # noqa: BLE001 — must not crash the worker thread
            self.failed.emit(str(exc))
        else:
            self.succeeded.emit(result)
        finally:
            self.finished.emit()
