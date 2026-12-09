"""While a stage runs the window stays usable: looking is allowed, editing
waits; when the stage ends every action is back as the project allows
(Add Photos and Add Folder used to stay off for good after one stage)."""

from __future__ import annotations

import threading

from PySide6.QtCore import Qt

from hylomorph.ui.main_window import MainWindow


def _slow(release: threading.Event, progress=None, cancel_token=None):
    release.wait(10)
    return None


def test_a_running_stage_leaves_the_view_free_and_holds_edits(qtbot):
    window = MainWindow()
    qtbot.addWidget(window)
    window.headless = True
    assert window.act_import_photos.isEnabled()
    release = threading.Event()
    window._run_stage("Waiting", _slow, (release,), lambda _r: None)
    try:
        dialog = window._progress
        assert dialog is not None
        assert dialog.windowModality() == Qt.WindowModality.NonModal
        assert not window.act_import_photos.isEnabled()
        assert not window.act_undo.isEnabled()
        assert not window.markers_panel.isEnabled()
        assert window.act_zoom_in.isEnabled() and window.act_show_cameras.isEnabled()
        # a refresh during the stage must not switch the edits back on
        window._refresh_all()
        assert not window.act_import_photos.isEnabled()
        # chunks wait
        before = window.project.active_chunk.id
        window._unless_busy(window._add_chunk)()
        assert window.project.active_chunk.id == before
        assert len(window.project.manifest.chunks) == 1
        # keep working: the dialog hides, the status bar brings it back
        dialog.hide_button.click()
        assert not dialog.isVisible()
        qtbot.waitUntil(lambda: getattr(window, "_stage_button", None) is not None, timeout=3000)
        window._stage_button.click()
        assert dialog.isVisible()
    finally:
        release.set()
    qtbot.waitUntil(lambda: window._stage_thread is None, timeout=10000)
    assert window.act_import_photos.isEnabled()
    assert window.act_add_folder.isEnabled()
    assert window.markers_panel.isEnabled()
    assert not window._stage_button.isVisible()
