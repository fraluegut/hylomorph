"""Script Editor (bottom dock), as in Meshroom: Python run inside the
application, with the project, the active chunk and the graph at hand.

Ctrl+Enter runs the script (or the selected lines); what it prints and
any error appear below. The script is kept between sessions. Names
ready to use are listed by `help_names()` (printed at the start):

    window   the main window          project  the open project
    chunk    the active chunk         graph    the active chunk's graph
    editor   the Graph Editor         compute("Build Model", ...)  run nodes
    np       numpy                    hylomorph  the package

It is ordinary Python running with your rights, on the window's thread:
a long loop holds the window until it ends.
"""

from __future__ import annotations

import contextlib
import io
import re
import traceback
from collections.abc import Callable
from pathlib import Path
from typing import Any

from PySide6.QtCore import QSettings, Qt, QTimer
from PySide6.QtGui import (
    QColor,
    QFont,
    QFontDatabase,
    QKeySequence,
    QShortcut,
    QSyntaxHighlighter,
    QTextCharFormat,
)
from PySide6.QtWidgets import (
    QFileDialog,
    QHBoxLayout,
    QLabel,
    QMenu,
    QPlainTextEdit,
    QPushButton,
    QSplitter,
    QVBoxLayout,
    QWidget,
)

SETTINGS_KEY = "script_editor/text"
EXAMPLES: dict[str, str] = {
    "List the chunks": (
        "for c in project.manifest.chunks.values():\n"
        "    print(c.name, c.photo_count, 'photos', c.sparse_cloud_status.value)\n"
    ),
    "Nodes of the graph and their states": (
        "states = editor.states\n"
        "for node in graph.order():\n"
        "    print(f\"{node.kind:22} {states.get(node.id, {}).get('state', '')}\")\n"
    ),
    "Change a setting and compute": (
        "node = next(n for n in graph.nodes.values() if n.kind == 'Build Dense Cloud')\n"
        "node.values['quality'] = 'Low'\n"
        "editor.load_graph(graph)\n"
        "compute('Build Dense Cloud')\n"
    ),
    "Dense cloud statistics": (
        "from hylomorph.engines.colmap.mvs import read_ply_points\n"
        "from pathlib import Path\n"
        "cloud = read_ply_points(Path(chunk.dense_cloud_path))\n"
        "print(len(cloud), 'points')\n"
        "print('extent', np.ptp(cloud.xyz, axis=0))\n"
    ),
    "Processing record": (
        "for step in chunk.processing_steps:\n"
        "    print(step.get('started'), step.get('stage'), step.get('seconds', ''))\n"
    ),
}


class PythonHighlighter(QSyntaxHighlighter):
    KEYWORDS = (
        "and",
        "as",
        "assert",
        "async",
        "await",
        "break",
        "class",
        "continue",
        "def",
        "del",
        "elif",
        "else",
        "except",
        "False",
        "finally",
        "for",
        "from",
        "global",
        "if",
        "import",
        "in",
        "is",
        "lambda",
        "None",
        "nonlocal",
        "not",
        "or",
        "pass",
        "raise",
        "return",
        "True",
        "try",
        "while",
        "with",
        "yield",
    )

    def __init__(self, document) -> None:
        super().__init__(document)

        def fmt(colour: str, bold: bool = False, italic: bool = False) -> QTextCharFormat:
            f = QTextCharFormat()
            f.setForeground(QColor(colour))
            if bold:
                f.setFontWeight(QFont.Weight.Bold)
            f.setFontItalic(italic)
            return f

        self.rules = [
            (re.compile(r"\b(" + "|".join(self.KEYWORDS) + r")\b"), fmt("#c792ea", bold=True)),
            (
                re.compile(
                    r"\b(print|len|range|enumerate|zip|dict|list|set|str|int|float|sorted|next|any|all)\b"
                ),
                fmt("#82aaff"),
            ),
            (re.compile(r"\b(window|project|chunk|graph|editor|compute|np)\b"), fmt("#4db6ac")),
            (re.compile(r"\b\d+(\.\d*)?\b"), fmt("#f78c6c")),
            (re.compile(r"(\"[^\"\n]*\"|'[^'\n]*')"), fmt("#c3e88d")),
            (re.compile(r"#[^\n]*"), fmt("#7f8a99", italic=True)),
        ]

    def highlightBlock(self, text: str) -> None:
        for pattern, form in self.rules:
            for match in pattern.finditer(text):
                self.setFormat(match.start(), match.end() - match.start(), form)


class ScriptEditor(QWidget):
    """`namespace()` gives the names a script sees (fresh each run)."""

    def __init__(
        self, namespace: Callable[[], dict[str, Any]], parent: QWidget | None = None
    ) -> None:
        super().__init__(parent)
        self.namespace = namespace
        self.globals: dict[str, Any] = {}
        mono = QFontDatabase.systemFont(QFontDatabase.SystemFont.FixedFont)
        self.code = QPlainTextEdit()
        self.code.setFont(mono)
        self.code.setTabStopDistance(4 * self.code.fontMetrics().horizontalAdvance(" "))
        self.code.setPlaceholderText(
            "# Python: window, project, chunk, graph, editor, compute(...), np\nprint(chunk.name)"
        )
        self.highlighter = PythonHighlighter(self.code.document())
        self.output = QPlainTextEdit()
        self.output.setReadOnly(True)
        self.output.setFont(mono)

        run = QPushButton("Run  (Ctrl+Enter)")
        run.setToolTip("Run the script, or the selected lines")
        run.clicked.connect(self.run)
        clear = QPushButton("Clear Output")
        clear.clicked.connect(self.output.clear)
        reset = QPushButton("Reset Names")
        reset.setToolTip("Forget the variables earlier runs made")
        reset.clicked.connect(self.reset)
        examples = QPushButton("Examples")
        menu = QMenu(self)
        for title, text in EXAMPLES.items():
            menu.addAction(title, lambda t=text: self.code.setPlainText(t))  # type: ignore[misc]
        examples.setMenu(menu)
        load = QPushButton("Load…")
        load.clicked.connect(self.load)
        save = QPushButton("Save…")
        save.clicked.connect(self.save)
        bar = QHBoxLayout()
        bar.addWidget(run)
        bar.addWidget(examples)
        bar.addStretch(1)
        bar.addWidget(QLabel("Runs inside the application, with your rights"))
        bar.addWidget(reset)
        bar.addWidget(clear)
        bar.addWidget(load)
        bar.addWidget(save)

        splitter = QSplitter(Qt.Orientation.Vertical)
        splitter.addWidget(self.code)
        splitter.addWidget(self.output)
        splitter.setSizes([260, 140])
        layout = QVBoxLayout(self)
        layout.setContentsMargins(4, 4, 4, 4)
        layout.addLayout(bar)
        layout.addWidget(splitter, 1)

        for keys in ("Ctrl+Return", "Ctrl+Enter"):
            shortcut = QShortcut(QKeySequence(keys), self.code)
            shortcut.activated.connect(self.run)
        settings = QSettings()
        self.code.setPlainText(str(settings.value(SETTINGS_KEY, "") or ""))
        self._save_timer = QTimer(self)
        self._save_timer.setSingleShot(True)
        self._save_timer.setInterval(800)
        self._save_timer.timeout.connect(
            lambda: QSettings().setValue(SETTINGS_KEY, self.code.toPlainText())
        )
        self.code.textChanged.connect(self._save_timer.start)
        self.output.appendPlainText(help_names())

    def reset(self) -> None:
        self.globals = {}
        self.output.appendPlainText("(names reset)")

    def source(self) -> str:
        cursor = self.code.textCursor()
        if cursor.hasSelection():
            return cursor.selection().toPlainText()
        return self.code.toPlainText()

    def run(self, source: str | None = None) -> bool:
        """Run a script; True when it ran without an error."""
        text = self.source() if source is None or not isinstance(source, str) else source
        if not text.strip():
            return True
        names = self.globals
        names.update(self.namespace())
        names.setdefault("__name__", "__hylomorph_script__")
        buffer = io.StringIO()
        ok = True
        with contextlib.redirect_stdout(buffer), contextlib.redirect_stderr(buffer):
            try:
                code = compile(text, "<script>", "exec")
                exec(code, names)  # noqa: S102 — the user's own script, run on request
            except Exception:  # noqa: BLE001 — shown to the user
                ok = False
                lines = traceback.format_exc().splitlines()
                # Drop this module's frame: start at the script's.
                start = next((k for k, line in enumerate(lines) if "<script>" in line), 1)
                print("Traceback (most recent call last):\n" + "\n".join(lines[start:]))
        out = buffer.getvalue().rstrip("\n")
        self.output.appendPlainText(f">>> run ({len(text.splitlines())} line(s))")
        if out:
            self.output.appendPlainText(out)
        self.output.verticalScrollBar().setValue(self.output.verticalScrollBar().maximum())
        return ok

    def load(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self, "Load Script", "", "Python (*.py);;All files (*)"
        )
        if path:
            self.code.setPlainText(Path(path).read_text(encoding="utf-8"))

    def save(self) -> None:
        path, _ = QFileDialog.getSaveFileName(self, "Save Script", "script.py", "Python (*.py)")
        if path:
            Path(path).write_text(self.code.toPlainText(), encoding="utf-8")


def help_names() -> str:
    return (
        "Names: window, project, chunk, graph, editor, compute('Build Model', ...), np, hylomorph. "
        "Ctrl+Enter runs the script or the selected lines."
    )
