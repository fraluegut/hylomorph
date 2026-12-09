"""Workflow > Align Chunks… and Merge Chunks… settings."""

from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QFormLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QVBoxLayout,
    QWidget,
)

from hylomorph.core import merge

METHOD_HELP = {
    "Cameras": "Photos aligned in both chunks (the same files) give the fit: chunks that overlap by some photos.",
    "Markers": "Markers with the same label placed in both chunks (at least three).",
    "Georeference": "Both chunks are in the same map system (the photos' GPS or ground control in one EPSG): "
    "as good as that georeference.",
}


def _chunk_list(chunks: list[tuple[str, str, str, bool]], checked: set[str]) -> QListWidget:
    box = QListWidget()
    for chunk_id, name, note, eligible in chunks:
        item = QListWidgetItem(f"{name}  —  {note}" if note else name)
        item.setData(Qt.ItemDataRole.UserRole, chunk_id)
        flags = (
            Qt.ItemFlag.ItemIsUserCheckable | Qt.ItemFlag.ItemIsEnabled
            if eligible
            else Qt.ItemFlag.NoItemFlags
        )
        item.setFlags(flags)
        item.setCheckState(
            Qt.CheckState.Checked if eligible and chunk_id in checked else Qt.CheckState.Unchecked
        )
        box.addItem(item)
    return box


def _checked(box: QListWidget) -> list[str]:
    return [
        box.item(i).data(Qt.ItemDataRole.UserRole)
        for i in range(box.count())
        if box.item(i).checkState() == Qt.CheckState.Checked
    ]


def ask_align_chunks(
    parent: QWidget, chunks: list[tuple[str, str, str, bool]], active: str | None
) -> dict | None:
    """chunks: (id, name, note, aligned). {"reference", "chunks", "method"}."""
    dialog = QDialog(parent)
    dialog.setWindowTitle("Align Chunks")
    layout = QVBoxLayout(dialog)
    form = QFormLayout()
    reference = QComboBox()
    for chunk_id, name, _note, aligned in chunks:
        if aligned:
            reference.addItem(name, chunk_id)
    if active is not None and reference.findData(active) >= 0:
        reference.setCurrentIndex(reference.findData(active))
    form.addRow("Reference chunk", reference)
    method = QComboBox()
    method.addItems(merge.METHODS)
    form.addRow("Method", method)
    hint = QLabel()
    hint.setWordWrap(True)
    hint.setStyleSheet("color: gray")
    form.addRow(hint)
    method.currentTextChanged.connect(lambda m: hint.setText(METHOD_HELP[m]))
    hint.setText(METHOD_HELP[method.currentText()])
    layout.addLayout(form)
    layout.addWidget(QLabel("Chunks to align to it:"))
    box = _chunk_list(chunks, {c[0] for c in chunks})
    layout.addWidget(box)
    buttons = QDialogButtonBox(
        QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel
    )
    buttons.accepted.connect(dialog.accept)
    buttons.rejected.connect(dialog.reject)
    layout.addWidget(buttons)
    if not dialog.exec():
        return None
    ref = reference.currentData()
    return {
        "reference": ref,
        "chunks": [c for c in _checked(box) if c != ref],
        "method": method.currentText(),
    }


def ask_merge_chunks(
    parent: QWidget, chunks: list[tuple[str, str, str, bool]], name: str
) -> dict | None:
    """chunks: (id, name, note, mergeable). {"chunks", "name", "dense"}."""
    dialog = QDialog(parent)
    dialog.setWindowTitle("Merge Chunks")
    layout = QVBoxLayout(dialog)
    layout.addWidget(
        QLabel(
            "Chunks aligned to one reference (Align Chunks) go into a new chunk: every photo, "
            "one alignment, the dense clouds together and the markers joined by label."
        )
    )
    box = _chunk_list(chunks, {c[0] for c in chunks if c[3]})
    layout.addWidget(box)
    form = QFormLayout()
    title = QLineEdit(name)
    form.addRow("New chunk", title)
    dense = QCheckBox("Merge dense clouds")
    dense.setChecked(True)
    form.addRow(dense)
    layout.addLayout(form)
    buttons = QDialogButtonBox(
        QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel
    )
    buttons.accepted.connect(dialog.accept)
    buttons.rejected.connect(dialog.reject)
    layout.addWidget(buttons)
    if not dialog.exec():
        return None
    return {
        "chunks": _checked(box),
        "name": title.text().strip() or name,
        "dense": dense.isChecked(),
    }
