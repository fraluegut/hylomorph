import math

import pytest

import hylomorph
from hylomorph.ui.main_window import MainWindow


def test_main_window_starts_with_empty_project(qtbot) -> None:  # type: ignore[no-untyped-def]
    window = MainWindow()
    qtbot.addWidget(window)

    assert window.project is not None
    assert window.project.active_chunk is not None
    assert window.windowTitle() == f"Hylomorph Studio {hylomorph.__version__} — Beyond Geometry"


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


def test_orthographic_toggle_and_center_view(qtbot) -> None:  # type: ignore[no-untyped-def]
    window = MainWindow()
    qtbot.addWidget(window)
    viewport = window.viewport
    gl = viewport.gl_view
    fov, distance = gl.opts["fov"], gl.opts["distance"]
    apparent = distance * math.tan(math.radians(fov / 2))

    window.act_orthographic.trigger()  # key 5
    assert viewport.orthographic and window.act_orthographic.isChecked()
    assert gl.opts["fov"] < 1
    # the model keeps its size on screen
    assert gl.opts["distance"] * math.tan(math.radians(gl.opts["fov"] / 2)) == pytest.approx(apparent)
    assert all(math.isfinite(v) for v in gl.projectionMatrix((0, 0, 800, 600), (0, 0, 800, 600)).data())

    viewport.center_view((1.0, 2.0, 3.0))
    centre = gl.opts["center"]
    assert (centre.x(), centre.y(), centre.z()) == pytest.approx((1.0, 2.0, 3.0))

    window.act_orthographic.trigger()
    assert not viewport.orthographic and not window.act_orthographic.isChecked()
    assert gl.opts["fov"] == pytest.approx(fov)
    assert gl.opts["distance"] == pytest.approx(distance)


def test_help_menu_links_the_repository(qtbot, monkeypatch):
    from hylomorph.ui import main_window as MW

    opened = []
    monkeypatch.setattr("PySide6.QtGui.QDesktopServices.openUrl", lambda url: opened.append(url.toString()))
    window = MW.MainWindow()
    qtbot.addWidget(window)
    window.act_github.trigger()
    assert opened == [MW.REPOSITORY_URL]


def test_workflow_menu_has_the_new_tools(qtbot):
    from PySide6.QtWidgets import QMenu

    window = MainWindow()
    qtbot.addWidget(window)
    titles = {a.text() for menu in window.menuBar().findChildren(QMenu) for a in menu.actions()}
    for title in ("Photometric Stereo…", "Submit Batch to Render Farm…", "Custom Nodes"):
        assert title in titles
    assert window.act_photometric.isEnabled()  # the sample project has a chunk
