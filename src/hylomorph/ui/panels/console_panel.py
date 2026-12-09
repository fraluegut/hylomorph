"""Bottom dock: structured log output.

Shows three kinds of lines: Python log records, stage messages from the
engines ("Matching all 11,781 photo pairs…") and the raw output of the
native libraries (COLMAP, Open3D) captured while a stage runs. Safe to
call from any thread: lines are queued onto the GUI thread. While a
stage runs, every line is also written to a log file in the project.
"""

from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import TextIO

from PySide6.QtCore import Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QFileDialog,
    QHBoxLayout,
    QPlainTextEdit,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

MAX_LINES = 20_000


class QtLogHandler(logging.Handler):
    def __init__(self, panel: ConsolePanel) -> None:
        super().__init__()
        self.panel = panel

    def emit(self, record: logging.LogRecord) -> None:
        self.panel.append_line(self.format(record))


class ConsolePanel(QWidget):
    _queued = Signal(str, str)  # (line, kind)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.text = QPlainTextEdit()
        self.text.setReadOnly(True)
        self.text.setMaximumBlockCount(MAX_LINES)

        self.native_box = QCheckBox("Show COLMAP / Open3D output")
        self.native_box.setChecked(True)
        self.native_box.setToolTip(
            "Every line the reconstruction libraries print, as in the terminal"
        )
        clear_button = QPushButton("Clear")
        clear_button.clicked.connect(self.text.clear)
        save_button = QPushButton("Save log…")
        save_button.clicked.connect(self._save_log)

        bar = QHBoxLayout()
        bar.setContentsMargins(4, 2, 4, 2)
        bar.addWidget(self.native_box)
        bar.addStretch(1)
        bar.addWidget(clear_button)
        bar.addWidget(save_button)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        layout.addLayout(bar)
        layout.addWidget(self.text)

        self.handler = QtLogHandler(self)
        self.handler.setFormatter(
            logging.Formatter("%(asctime)s  %(levelname)-7s  %(message)s", "%H:%M:%S")
        )
        self._file: TextIO | None = None
        self._queued.connect(self._append)

    # -- API (any thread) -------------------------------------------------

    def append_line(self, line: str) -> None:
        self._queued.emit(line, "log")

    def append_stage(self, message: str) -> None:
        """A progress message from an engine stage."""
        self._queued.emit(f"{time.strftime('%H:%M:%S')}  STAGE    {message}", "stage")

    def append_native(self, line: str) -> None:
        """A line printed by COLMAP / Open3D (already formatted)."""
        self._queued.emit(line, "native")

    # -- log file (GUI thread) --------------------------------------------

    def start_file(self, path: Path) -> None:
        self.stop_file()
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            self._file = path.open("a", encoding="utf-8")
        except OSError as exc:
            self._file = None
            self.append_line(
                f"{time.strftime('%H:%M:%S')}  WARNING  Could not write log file {path}: {exc}"
            )

    def stop_file(self) -> None:
        if self._file is not None:
            self._file.close()
            self._file = None

    # -- internals ----------------------------------------------------------

    def _append(self, line: str, kind: str) -> None:
        if self._file is not None:
            try:
                self._file.write(line + "\n")
                self._file.flush()
            except OSError:
                self._file = None
        if kind == "native" and not self.native_box.isChecked():
            return
        color = {"stage": "#FF7A1A", "native": "#9CA3AF"}.get(kind, "#E5E7EB")
        if " ERROR" in line or "Traceback" in line or (kind == "log" and line.startswith("  ")):
            color = "#E06464"
        elif " WARNING" in line:
            color = "#E9B44C"
        escaped = line.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
        bar = self.text.verticalScrollBar()
        at_bottom = bar.value() >= bar.maximum() - 4
        self.text.appendHtml(f'<span style="color:{color}; white-space:pre">{escaped}</span>')
        if at_bottom:  # don't yank the view while the user scrolls back
            bar.setValue(bar.maximum())

    def _save_log(self) -> None:
        path, _ = QFileDialog.getSaveFileName(
            self, "Save Log", "hylomorph.log", "Log files (*.log *.txt)"
        )
        if path:
            Path(path).write_text(self.text.toPlainText() + "\n", encoding="utf-8")

    def install_as_root_handler(self, level: int = logging.INFO) -> None:
        root = logging.getLogger()
        root.setLevel(level)
        root.addHandler(self.handler)
        # a panel gone (its window closed) must not keep receiving messages
        handler = self.handler
        self.destroyed.connect(lambda: root.removeHandler(handler))
