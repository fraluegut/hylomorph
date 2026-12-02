"""Bottom dock: structured log output."""

from __future__ import annotations

import logging

from PySide6.QtWidgets import QPlainTextEdit, QVBoxLayout, QWidget


class QtLogHandler(logging.Handler):
    def __init__(self, panel: ConsolePanel) -> None:
        super().__init__()
        self.panel = panel

    def emit(self, record: logging.LogRecord) -> None:
        self.panel.append_line(self.format(record))


class ConsolePanel(QWidget):
    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.text = QPlainTextEdit()
        self.text.setReadOnly(True)
        self.text.setMaximumBlockCount(5000)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self.text)

        self.handler = QtLogHandler(self)
        self.handler.setFormatter(logging.Formatter("%(asctime)s  %(levelname)-7s  %(message)s", "%H:%M:%S"))

    def append_line(self, line: str) -> None:
        color = "#E5E7EB"
        if " ERROR" in line or "Traceback" in line or line.startswith("  "):
            color = "#E06464"
        elif " WARNING" in line:
            color = "#E9B44C"
        escaped = line.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
        self.text.appendHtml(f'<span style="color:{color}">{escaped}</span>')

    def install_as_root_handler(self, level: int = logging.INFO) -> None:
        root = logging.getLogger()
        root.setLevel(level)
        root.addHandler(self.handler)
