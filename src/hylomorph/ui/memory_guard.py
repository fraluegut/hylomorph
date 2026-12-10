"""Warning when the machine's memory (RAM) is saturated.

A watcher looks at the system's free memory every few seconds; when it
stays very low, a window says so and recommends saving and going on when
it eases, with a button that checks and waits until it has. Before a main
stage the same window asks first: start now, or wait until memory is back
(then the stage starts on its own).

The programs holding the most memory are listed, so the user sees what to
close (often another heavy program, not Hylomorph).
"""

from __future__ import annotations

import os
import time
from collections.abc import Callable
from pathlib import Path

from PySide6.QtCore import QObject, QSettings, Qt, QTimer, Signal
from PySide6.QtWidgets import (
    QDialog,
    QHBoxLayout,
    QLabel,
    QProgressBar,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from hylomorph.engines import memory
from hylomorph.ui.i18n import tr

POLL_MS = 5000
#: Saturated on this many polls in a row before warning (a short peak is fine).
SUSTAINED = 2
#: After the window is closed, not again for this long.
COOLDOWN_S = 600.0

#: QSettings switch (on by default); the tests turn it off.
SETTING = "memory/warn"

MESSAGE = "The RAM is very saturated: we recommend saving and continuing when it eases."


def enabled() -> bool:
    return bool(QSettings("Hylomorph", "Hylomorph Studio").value(SETTING, True, type=bool))


def top_programs(count: int = 5) -> list[tuple[str, int]]:
    """(name, bytes in memory) of the programs holding the most memory."""
    found: dict[str, int] = {}
    proc = Path("/proc")
    if proc.is_dir():
        for entry in proc.iterdir():
            if not entry.name.isdigit():
                continue
            try:
                fields = dict(
                    line.split(":", 1)
                    for line in (entry / "status").read_text().splitlines()
                    if ":" in line
                )
                rss = int(fields.get("VmRSS", "0 kB").split()[0]) * 1024
                # The program's file, not its thread name (Blender's is "MainThread").
                exe = (entry / "cmdline").read_bytes().split(b"\0")[0].decode(errors="replace")
                name = Path(exe).name if exe else fields.get("Name", "?").strip()
            except (OSError, ValueError, IndexError):
                continue
            if entry.name == str(os.getpid()):
                name = "Hylomorph"
            found[name] = found.get(name, 0) + rss
    else:
        try:
            import psutil

            for p in psutil.process_iter(["name", "memory_info"]):
                info = p.info
                if info.get("memory_info") is None:
                    continue
                name = "Hylomorph" if p.pid == os.getpid() else str(info.get("name") or "?")
                found[name] = found.get(name, 0) + int(info["memory_info"].rss)
        except Exception:  # noqa: BLE001 — a list to help, never a failure
            return []
    return sorted(found.items(), key=lambda kv: -kv[1])[:count]


class RamDialog(QDialog):
    """The warning. `before`: the label of a stage about to start: then
    the choice is to start anyway or to wait (accept() = start)."""

    def __init__(
        self,
        parent: QWidget | None,
        save: Callable[[], None] | None = None,
        before: str | None = None,
    ) -> None:
        super().__init__(parent)
        self._save = save
        self._before = before
        self.setWindowTitle(tr("Memory saturated"))
        self.setMinimumWidth(460)

        title = QLabel(f"<b>{tr(MESSAGE)}</b>")
        title.setWordWrap(True)
        self.state = QLabel()
        self.state.setWordWrap(True)
        self.programs = QLabel()
        self.programs.setTextFormat(Qt.TextFormat.RichText)
        self.waiting = QProgressBar()
        self.waiting.setRange(0, 0)
        self.waiting.setTextVisible(False)
        self.waiting.hide()
        hint = QLabel(
            tr(
                "The stage would go slower and might fail. Closing other programs "
                "frees memory at once."
            )
            if before
            else tr("Closing other programs frees memory at once.")
        )
        hint.setWordWrap(True)

        self.save_button = QPushButton(tr("Save Project"))
        self.save_button.setVisible(save is not None)
        self.save_button.clicked.connect(self._on_save)
        self.wait_button = QPushButton(tr("Check and Wait"))
        self.wait_button.setToolTip(
            tr("Checks the memory every few seconds and goes on by itself once it has eased")
        )
        self.wait_button.clicked.connect(self._start_waiting)
        self.go_button = QPushButton(tr("Start Anyway"))
        self.go_button.setVisible(before is not None)
        self.go_button.clicked.connect(self.accept)
        close = QPushButton(tr("Cancel") if before else tr("Close"))
        close.clicked.connect(self.reject)

        buttons = QHBoxLayout()
        buttons.addWidget(self.save_button)
        buttons.addStretch(1)
        buttons.addWidget(self.wait_button)
        buttons.addWidget(self.go_button)
        buttons.addWidget(close)

        layout = QVBoxLayout(self)
        layout.addWidget(title)
        if before:
            layout.addWidget(QLabel(tr("About to start: {stage}").format(stage=tr(before))))
        layout.addWidget(self.state)
        layout.addWidget(self.programs)
        layout.addWidget(hint)
        layout.addWidget(self.waiting)
        layout.addLayout(buttons)

        self._timer = QTimer(self)
        self._timer.setInterval(2000)
        self._timer.timeout.connect(self._refresh)
        self._timer.start()
        self._waiting = False
        self._refresh()

    def _refresh(self) -> None:
        mem = memory.read()
        if mem is None:
            self.state.setText(tr("The free memory cannot be read on this system."))
            return
        free = tr("{free:.1f} GB free of {total:.1f} GB ({used:.0%} in use)").format(
            free=mem.available / memory.GB, total=mem.total / memory.GB, used=mem.used_fraction
        )
        self.state.setText(
            tr("Waiting for memory to ease… {state}").format(state=free) if self._waiting else free
        )
        rows = "".join(
            f"<tr><td>{name}</td><td align='right'>&nbsp;&nbsp;{size / memory.GB:.1f} GB</td></tr>"
            for name, size in top_programs()
        )
        self.programs.setText(
            f"{tr('Using the most memory:')}<table>{rows}</table>" if rows else ""
        )
        if self._waiting and mem.recovered:
            self._timer.stop()
            self.done(QDialog.DialogCode.Accepted)

    def _start_waiting(self) -> None:
        self._waiting = True
        self.wait_button.setEnabled(False)
        self.waiting.show()
        self._refresh()

    def _on_save(self) -> None:
        if self._save is not None:
            self._save()
            self.save_button.setText(tr("Saved"))
            self.save_button.setEnabled(False)

    @property
    def waited(self) -> bool:
        return self._waiting


def ready_for_stage(parent: QWidget, label: str, save: Callable[[], None] | None) -> bool:
    """Before a main stage: True to start it (memory is fine, the user
    starts anyway, or memory came back while waiting)."""
    mem = memory.read()
    if mem is None or not mem.saturated or not enabled():
        return True
    return RamDialog(parent, save, before=label).exec() == QDialog.DialogCode.Accepted.value


class RamWatcher(QObject):
    """Shows the warning when memory stays saturated; `eased` when the
    user waited and it came back."""

    eased = Signal()

    def __init__(self, parent: QWidget, save: Callable[[], None] | None) -> None:
        super().__init__(parent)
        self._parent = parent
        self._save = save
        self._count = 0
        self._quiet_until = 0.0
        self._dialog: RamDialog | None = None
        self._timer = QTimer(self)
        self._timer.setInterval(POLL_MS)
        self._timer.timeout.connect(self._check)
        self._timer.start()

    def _check(self) -> None:
        if not enabled():
            return
        mem = memory.read()
        if mem is None or not mem.saturated:
            self._count = 0
            return
        self._count += 1
        if (
            self._count < SUSTAINED
            or self._dialog is not None
            or time.monotonic() < self._quiet_until
            or not self._parent.isVisible()
        ):
            return
        self._dialog = RamDialog(self._parent, self._save)
        self._dialog.setModal(False)
        self._dialog.finished.connect(self._closed)
        self._dialog.show()

    def _closed(self, result: int) -> None:
        dialog, self._dialog = self._dialog, None
        self._quiet_until = time.monotonic() + COOLDOWN_S
        if dialog is not None and dialog.waited and result == QDialog.DialogCode.Accepted.value:
            self.eased.emit()
        if dialog is not None:
            dialog.deleteLater()
