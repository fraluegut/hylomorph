from hylomorph.ui.main_window import MainWindow


def test_main_window_starts_with_empty_project(qtbot) -> None:  # type: ignore[no-untyped-def]
    window = MainWindow()
    qtbot.addWidget(window)

    assert window.project is not None
    assert window.project.active_chunk is not None
    assert window.windowTitle() == "Hylomorph Studio — Beyond Geometry"


def test_chunks_add_rename_duplicate_remove_undo(qtbot, monkeypatch) -> None:  # type: ignore[no-untyped-def]
    from PySide6.QtWidgets import QInputDialog, QMessageBox

    window = MainWindow()
    qtbot.addWidget(window)
    manifest = window.project.manifest
    first = window.project.active_chunk.id
    window._add_chunk()
    assert len(manifest.chunks) == 2 and window.project.active_chunk.name == "Chunk 2"
    assert window.act_align_chunks.isEnabled() and window.act_merge_chunks.isEnabled()
    second = window.project.active_chunk.id
    monkeypatch.setattr(QInputDialog, "getText", lambda *a, **k: ("Flight B", True))
    window._rename_chunk(second)
    assert manifest.chunks[second].name == "Flight B"
    window._duplicate_chunk(second)
    manifest = window.project.manifest
    assert window.project.active_chunk.name == "Flight B copy" and len(manifest.chunks) == 3
    window._activate_chunk(first)
    assert window.project.active_chunk.id == first
    monkeypatch.setattr(QMessageBox, "question", lambda *a, **k: QMessageBox.StandardButton.Yes)
    window._remove_chunk(first)
    assert first not in window.project.manifest.chunks
    window._undo()
    assert first in window.project.manifest.chunks
