"""Task Manager (bottom dock), as in Meshroom: every stage run, queued or
done, with its node, chunk, state, time, where it ran and its progress.

A batch (Batch Process, Compute in the Graph Editor, a replayed flow)
adds its jobs as SUBMITTED; each turns RUNNING, then SUCCESS, ERROR,
STOPPED or SKIPPED. A stage started on its own (a menu) is one task. Jobs
sent to a render farm are listed with exec mode FARM.

`TaskList` holds the tasks (the main window feeds it); `TaskManagerPanel`
shows them.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path

from PySide6.QtCore import QObject, QRectF, Qt, QTimer, QUrl, Signal
from PySide6.QtGui import QColor, QDesktopServices, QPainter
from PySide6.QtWidgets import (
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QPushButton,
    QStyledItemDelegate,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from hylomorph.ui.theme import COLORS

SUBMITTED, RUNNING, SUCCESS, ERROR, STOPPED, SKIPPED = (
    "SUBMITTED",
    "RUNNING",
    "SUCCESS",
    "ERROR",
    "STOPPED",
    "SKIPPED",
)
FINISHED = frozenset({SUCCESS, ERROR, STOPPED, SKIPPED})
STATE_COLOURS = {
    SUBMITTED: QColor("#7d8591"),
    RUNNING: QColor("#2f80ed"),
    SUCCESS: QColor("#3fae5e"),
    ERROR: QColor("#d64545"),
    STOPPED: QColor("#d89a1d"),
    SKIPPED: QColor("#5b6370"),
}
COLUMNS = ("Nb", "Node", "Chunk", "State", "Time", "Exec Mode", "Progress")


@dataclass
class Task:
    number: int
    node: str
    chunk: str = ""
    state: str = SUBMITTED
    mode: str = "LOCAL"
    batch: str = ""
    note: str = ""
    log: Path | None = None
    started: float | None = None
    ended: float | None = None
    estimate: float | None = None  # seconds
    fraction: float | None = None  # from the engine's counts
    extra: dict = field(default_factory=dict)

    def seconds(self) -> float | None:
        if self.started is None:
            return None
        return (self.ended or time.monotonic()) - self.started

    def progress(self) -> float | None:
        """0–1; None when running with nothing to go by."""
        if self.state == SUCCESS:
            return 1.0
        if self.state in (SUBMITTED, SKIPPED):
            return 0.0
        if self.fraction is not None:
            return self.fraction
        elapsed = self.seconds()
        if self.estimate and elapsed is not None:
            return min(0.97, elapsed / self.estimate)
        return None if self.state == RUNNING else 0.0


class TaskList(QObject):
    changed = Signal()

    def __init__(self, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self.tasks: list[Task] = []

    def add(
        self,
        node: str,
        chunk: str = "",
        state: str = SUBMITTED,
        mode: str = "LOCAL",
        batch: str = "",
        note: str = "",
    ) -> Task:
        task = Task(len(self.tasks) + 1, node, chunk, state, mode, batch, note)
        if state == RUNNING:
            task.started = time.monotonic()
        self.tasks.append(task)
        self.changed.emit()
        return task

    def start(self, task: Task, estimate: float | None = None) -> None:
        task.state = RUNNING
        task.started = time.monotonic()
        task.ended = None
        task.fraction = None
        task.estimate = estimate
        self.changed.emit()

    def finish(self, task: Task, state: str, note: str = "") -> None:
        task.state = state
        if task.started is not None and task.ended is None:
            task.ended = time.monotonic()
        if note:
            task.note = note
        self.changed.emit()

    def update(self, task: Task, **values) -> None:
        for key, value in values.items():
            setattr(task, key, value)
        self.changed.emit()

    def running(self) -> Task | None:
        return next((t for t in reversed(self.tasks) if t.state == RUNNING), None)

    def clear_finished(self) -> None:
        self.tasks = [t for t in self.tasks if t.state not in FINISHED]
        for k, task in enumerate(self.tasks, 1):
            task.number = k
        self.changed.emit()


def _clock(seconds: float | None) -> str:
    if seconds is None:
        return ""
    seconds = int(seconds)
    if seconds < 3600:
        return f"{seconds // 60}m{seconds % 60:02d}s"
    return f"{seconds // 3600}h{seconds % 3600 // 60:02d}m"


class ProgressDelegate(QStyledItemDelegate):
    """Meshroom's progress column: a bar in the state's colour."""

    def __init__(self, panel: TaskManagerPanel) -> None:
        super().__init__(panel)
        self.panel = panel

    def paint(self, painter: QPainter, option, index) -> None:
        task = self.panel.task_at(index.row())
        if task is None:
            return
        painter.save()
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        rect = QRectF(option.rect).adjusted(4, 4, -4, -4)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor(COLORS["placeholder"]))
        painter.drawRoundedRect(rect, 3, 3)
        colour = STATE_COLOURS.get(task.state, QColor("#888"))
        fraction = task.progress()
        painter.setBrush(colour)
        if fraction is None:  # unknown: a sliding block
            width = rect.width() * 0.2
            x = (time.monotonic() * 0.35 % 1.0) * (rect.width() - width)
            painter.drawRoundedRect(QRectF(rect.left() + x, rect.top(), width, rect.height()), 3, 3)
        elif fraction > 0 or task.state in (ERROR, STOPPED):
            width = rect.width() * (fraction if fraction > 0 else 1.0)
            painter.drawRoundedRect(QRectF(rect.left(), rect.top(), width, rect.height()), 3, 3)
        if task.state == RUNNING and fraction is not None:
            painter.setPen(QColor("white"))
            painter.drawText(rect, Qt.AlignmentFlag.AlignCenter, f"{fraction:.0%}")
        painter.restore()


class TaskManagerPanel(QWidget):
    """The table of tasks; `stop_requested` asks to cancel the running
    stage (and its batch); `task_activated(node)` selects it in the graph."""

    stop_requested = Signal()
    task_activated = Signal(str)

    def __init__(self, tasks: TaskList, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.tasks = tasks
        self.table = QTableWidget(0, len(COLUMNS))
        self.table.setHorizontalHeaderLabels(COLUMNS)
        self.table.verticalHeader().setVisible(False)
        self.table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        self.table.setSelectionMode(QTableWidget.SelectionMode.SingleSelection)
        header = self.table.horizontalHeader()
        for column in range(len(COLUMNS) - 1):
            header.setSectionResizeMode(column, QHeaderView.ResizeMode.ResizeToContents)
        header.setSectionResizeMode(len(COLUMNS) - 1, QHeaderView.ResizeMode.Stretch)
        self.table.setItemDelegateForColumn(len(COLUMNS) - 1, ProgressDelegate(self))
        self.table.cellDoubleClicked.connect(self._activated)
        self.table.itemSelectionChanged.connect(self._selection)

        self.summary = QLabel("")
        self.summary.setStyleSheet("color:#8a93a3;")
        self.stop = QPushButton("Stop")
        self.stop.setToolTip("Cancel the running stage and what is left of its batch")
        self.stop.clicked.connect(self.stop_requested)
        self.open_log = QPushButton("Open Log")
        self.open_log.clicked.connect(self._open_log)
        clear = QPushButton("Clear Finished")
        clear.clicked.connect(self.tasks.clear_finished)
        bar = QHBoxLayout()
        bar.addWidget(self.summary, 1)
        bar.addWidget(self.open_log)
        bar.addWidget(self.stop)
        bar.addWidget(clear)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(4, 4, 4, 4)
        layout.addLayout(bar)
        layout.addWidget(self.table, 1)

        self._timer = QTimer(self)
        self._timer.setInterval(250)
        self._timer.timeout.connect(self._tick)
        self.tasks.changed.connect(self.refresh)
        self.refresh()

    def task_at(self, row: int) -> Task | None:
        return self.tasks.tasks[row] if 0 <= row < len(self.tasks.tasks) else None

    def selected_task(self) -> Task | None:
        rows = self.table.selectionModel().selectedRows()
        return self.task_at(rows[0].row()) if rows else None

    def refresh(self) -> None:
        tasks = self.tasks.tasks
        self.table.setRowCount(len(tasks))
        for row, task in enumerate(tasks):
            values = (
                str(task.number),
                task.node,
                task.chunk,
                task.state,
                _clock(task.seconds()),
                task.mode,
                "",
            )
            for column, text in enumerate(values):
                item = self.table.item(row, column)
                if item is None:
                    item = QTableWidgetItem()
                    self.table.setItem(row, column, item)
                item.setText(text)
                if column == 3:
                    item.setForeground(STATE_COLOURS.get(task.state, QColor("#888")))
                tip = task.note or (f"{task.batch}" if task.batch else "")
                item.setToolTip(tip)
        counts: dict[str, int] = {}
        for task in tasks:
            counts[task.state] = counts.get(task.state, 0) + 1
        self.summary.setText(
            "  ·  ".join(f"{n} {state.lower()}" for state, n in counts.items()) or "No tasks yet."
        )
        running = self.tasks.running() is not None
        self.stop.setEnabled(running)
        if running:
            self._timer.start()
        else:
            self._timer.stop()
        self._selection()

    def _tick(self) -> None:
        for row, task in enumerate(self.tasks.tasks):
            if task.state == RUNNING:
                item = self.table.item(row, 4)
                if item is not None:
                    item.setText(_clock(task.seconds()))
        self.table.viewport().update()

    def _selection(self) -> None:
        task = self.selected_task()
        self.open_log.setEnabled(
            task is not None and task.log is not None and Path(task.log).is_file()
        )

    def _open_log(self) -> None:
        task = self.selected_task()
        if task is not None and task.log is not None:
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(task.log)))

    def _activated(self, row: int, _column: int) -> None:
        task = self.task_at(row)
        if task is not None:
            self.task_activated.emit(task.node)
