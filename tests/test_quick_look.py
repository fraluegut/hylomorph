"""Layer 0: photos imported into an unaligned chunk are aligned the
recommended way in the background, without a dialog, the window free."""

from __future__ import annotations

from PySide6.QtCore import QSettings

from hylomorph.engines.colmap import sfm
from hylomorph.resources import sample_photo_paths
from hylomorph.ui.main_window import MainWindow
from hylomorph.ui.window import alignment

KEY = "workflow/quick_look_after_import"


def _window(qtbot, monkeypatch, on: bool):
    QSettings("Hylomorph", "Hylomorph Studio").setValue(KEY, on)
    monkeypatch.setattr(sfm, "is_available", lambda: True)
    calls = []
    monkeypatch.setattr(
        alignment.AlignmentMixin,
        "_align_photos",
        lambda self, settings=None, background=False: calls.append((settings, background)),
    )
    window = MainWindow(sample_project=False)
    qtbot.addWidget(window)
    window._new_project()
    return window, calls


def test_imported_photos_are_aligned_in_the_background(qtbot, monkeypatch):
    try:
        window, calls = _window(qtbot, monkeypatch, True)
        assert window.act_quick_look.isChecked()
        window._import_photo_paths(sample_photo_paths()[:10])
        assert len(calls) == 1
        settings, background = calls[0]
        assert background and settings.mapper == "Incremental"  # 10 photos: the precise way
    finally:
        QSettings("Hylomorph", "Hylomorph Studio").setValue(KEY, False)


def test_turned_off_nothing_starts(qtbot, monkeypatch):
    window, calls = _window(qtbot, monkeypatch, False)
    window._import_photo_paths(sample_photo_paths()[:10])
    assert calls == []
    window.act_quick_look.setChecked(True)
    assert QSettings("Hylomorph", "Hylomorph Studio").value(KEY, type=bool)
    QSettings("Hylomorph", "Hylomorph Studio").setValue(KEY, False)


def test_a_background_stage_shows_only_the_status_bar_button(qtbot):
    import threading

    window = MainWindow(sample_project=False)
    qtbot.addWidget(window)
    release = threading.Event()

    def slow(progress=None, cancel_token=None):
        release.wait(10)

    window._run_stage("Quietly", slow, (), lambda _r: None, background=True)
    try:
        assert window._progress is not None and not window._progress.isVisible()
        assert window._stage_button.isVisible() or not window.isVisible()
        assert "Quietly" in window._stage_button.text()
    finally:
        release.set()
    qtbot.waitUntil(lambda: window._stage_thread is None, timeout=10000)
