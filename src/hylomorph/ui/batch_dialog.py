"""Batch Process dialog: build a list of jobs, each with its settings
(shown as a property list, as in Metashape), then run them unattended."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMenu,
    QMessageBox,
    QPushButton,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from hylomorph.core import batch
from hylomorph.ui.file_dialogs import pick_folder


class JobEditor(QDialog):
    """Edit one job's settings: a form built from its fields."""

    def __init__(self, job: batch.BatchJob, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.job = job
        job_type = batch.JOB_TYPES[job.kind]
        self.setWindowTitle(job.kind)
        form = QFormLayout(self)
        if job_type.help:
            note = QLabel(job_type.help)
            note.setStyleSheet("color: gray;")
            form.addRow(note)
        self.getters: dict[str, Callable[[], object]] = {}
        for name, value in job.values.items():
            if name in job_type.hidden:
                continue
            widget, getter = self._editor(name, value, job_type.choices.get(name))
            form.addRow(f"{batch.label(name)}:", widget)
            self.getters[name] = getter
        self.apply_to = QComboBox(self)
        self.apply_to.addItems(["All chunks", "Active chunk"])
        self.apply_to.setCurrentIndex(0 if job.all_chunks else 1)
        if job.kind in batch.PER_CHUNK:
            form.addRow("Apply to:", self.apply_to)
        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel
        )
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        form.addRow(buttons)
        self.setMinimumWidth(420)

    def _editor(self, name: str, value, choices: tuple | None):
        if choices:
            box = QComboBox(self)
            for choice in choices:
                box.addItem(str(choice), choice)
            index = box.findData(value)
            box.setCurrentIndex(max(index, 0))
            return box, box.currentData
        if isinstance(value, bool):
            check = QCheckBox(self)
            check.setChecked(value)
            return check, check.isChecked
        if isinstance(value, int):
            spin = QSpinBox(self)
            spin.setRange(0, 1_000_000_000)
            spin.setSingleStep(max(1, value // 10) if value else 1)
            spin.setValue(value)
            return spin, spin.value
        if isinstance(value, float):
            dspin = QDoubleSpinBox(self)
            dspin.setDecimals(4)
            dspin.setRange(0.0, 1e6)
            dspin.setValue(value)
            dspin.setSpecialValueText("Automatic")
            return dspin, dspin.value
        line = QLineEdit(str(value), self)
        if name == "folder":
            row = QWidget(self)
            lay = QHBoxLayout(row)
            lay.setContentsMargins(0, 0, 0, 0)
            lay.addWidget(line, 1)
            browse = QPushButton("Browse…", row)

            def choose() -> None:
                folder = pick_folder(self, "Export to folder")
                if folder is not None:
                    line.setText(str(folder))

            browse.clicked.connect(choose)
            lay.addWidget(browse)
            return row, line.text
        return line, line.text

    def accept(self) -> None:
        values = {name: getter() for name, getter in self.getters.items()}
        if "folder" in values and not values["folder"]:
            QMessageBox.information(self, self.job.kind, "Choose the folder to export to.")
            return
        self.job.values = {**self.job.values, **values}
        self.job.all_chunks = self.apply_to.currentIndex() == 0
        super().accept()


class BatchDialog(QDialog):
    """The job list. `jobs` is the result when accepted (Run)."""

    def __init__(
        self, jobs: list[batch.BatchJob], chunk_count: int, parent: QWidget | None = None
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("Batch Process")
        self.resize(640, 420)
        self.jobs = [batch.BatchJob(j.kind, dict(j.values), j.all_chunks, j.enabled) for j in jobs]
        self.chunk_count = chunk_count

        self.list = QListWidget(self)
        self.list.itemDoubleClicked.connect(lambda _item: self._edit())
        self.list.itemChanged.connect(self._on_checked)

        add = QPushButton("Add…", self)
        menu = QMenu(add)
        for name in batch.JOB_TYPES:
            menu.addAction(name, lambda n=name: self._add(n))  # type: ignore[misc]
        add.setMenu(menu)
        edit = QPushButton("Edit…", self)
        edit.clicked.connect(self._edit)
        remove = QPushButton("Remove", self)
        remove.clicked.connect(self._remove)
        up = QPushButton("Up", self)
        up.clicked.connect(lambda: self._move(-1))
        down = QPushButton("Down", self)
        down.clicked.connect(lambda: self._move(1))
        save = QPushButton("Save…", self)
        save.clicked.connect(self._save)
        load = QPushButton("Load…", self)
        load.clicked.connect(self._load)
        side = QVBoxLayout()
        for button in (add, edit, remove, up, down):
            side.addWidget(button)
        side.addStretch(1)
        side.addWidget(save)
        side.addWidget(load)

        body = QHBoxLayout()
        body.addWidget(self.list, 1)
        body.addLayout(side)

        intro = QLabel(
            "Jobs run one after another, each over its chunks, with no questions asked. "
            "Double-click a job to change its settings; untick it to skip it."
        )
        intro.setWordWrap(True)
        buttons = QDialogButtonBox(self)
        self.run_button = buttons.addButton("Run", QDialogButtonBox.ButtonRole.AcceptRole)
        buttons.addButton(QDialogButtonBox.StandardButton.Cancel)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)

        layout = QVBoxLayout(self)
        layout.addWidget(intro)
        layout.addLayout(body, 1)
        layout.addWidget(buttons)
        self._fill()

    def _fill(self, select: int | None = None) -> None:
        self.list.blockSignals(True)
        self.list.clear()
        for job in self.jobs:
            where = (
                ""
                if job.kind not in batch.PER_CHUNK or self.chunk_count <= 1
                else (" — all chunks" if job.all_chunks else " — active chunk")
            )
            text = f"{job.kind}{where}"
            summary = job.summary()
            item = QListWidgetItem(f"{text}\n    {summary}" if summary else text)
            item.setFlags(item.flags() | Qt.ItemFlag.ItemIsUserCheckable)
            item.setCheckState(Qt.CheckState.Checked if job.enabled else Qt.CheckState.Unchecked)
            self.list.addItem(item)
        self.list.blockSignals(False)
        if select is not None and 0 <= select < len(self.jobs):
            self.list.setCurrentRow(select)
        self.run_button.setEnabled(any(j.enabled for j in self.jobs))

    def _on_checked(self, item: QListWidgetItem) -> None:
        row = self.list.row(item)
        self.jobs[row].enabled = item.checkState() == Qt.CheckState.Checked
        self.run_button.setEnabled(any(j.enabled for j in self.jobs))

    def _add(self, kind: str) -> None:
        job = batch.BatchJob(kind)
        if job.values and JobEditor(job, self).exec() != QDialog.DialogCode.Accepted:
            return
        self.jobs.append(job)
        self._fill(len(self.jobs) - 1)

    def _edit(self) -> None:
        row = self.list.currentRow()
        if (
            0 <= row < len(self.jobs)
            and JobEditor(self.jobs[row], self).exec() == QDialog.DialogCode.Accepted
        ):
            self._fill(row)

    def _remove(self) -> None:
        row = self.list.currentRow()
        if 0 <= row < len(self.jobs):
            del self.jobs[row]
            self._fill(min(row, len(self.jobs) - 1))

    def _move(self, step: int) -> None:
        row = self.list.currentRow()
        new = row + step
        if 0 <= row < len(self.jobs) and 0 <= new < len(self.jobs):
            self.jobs[row], self.jobs[new] = self.jobs[new], self.jobs[row]
            self._fill(new)

    def _save(self) -> None:
        path, _ = QFileDialog.getSaveFileName(self, "Save Batch", "batch.json", "Batch (*.json)")
        if path:
            batch.save_jobs(Path(path), self.jobs)

    def _load(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "Load Batch", "", "Batch (*.json)")
        if not path:
            return
        try:
            self.jobs = batch.load_jobs(Path(path))
        except (OSError, ValueError, TypeError) as exc:
            QMessageBox.warning(self, "Load Batch", f"Could not read the batch: {exc}")
            return
        self._fill(0)
