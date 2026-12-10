"""Every action of the main window, triggered on an empty project and on
one with photos: none may raise. Dialogs answer "cancel" at once, so
this walks into each handler's first steps (the code that moved into
hylomorph/ui/window/ included)."""

from __future__ import annotations

import sys

import pytest
import shiboken6
from PySide6.QtGui import QAction
from PySide6.QtWidgets import QDialog, QFileDialog, QInputDialog, QMenu, QMessageBox

from hylomorph.resources import sample_photo_paths
from hylomorph.ui import (
    file_dialogs,  # noqa: F401  (loaded, to be patched)
    updates_ui,
)
from hylomorph.ui.main_window import MainWindow

#: Actions left out: they end the program or leave it.
SKIP = {"Exit", "Quit"}


@pytest.fixture
def cancelling(monkeypatch):
    """Every dialog says no, at once."""
    monkeypatch.setattr(QDialog, "exec", lambda self, *a: QDialog.DialogCode.Rejected)
    monkeypatch.setattr(QMenu, "exec", lambda self, *a, **k: None)
    for name in ("question", "warning", "information", "critical"):
        monkeypatch.setattr(QMessageBox, name, lambda *a, **k: QMessageBox.StandardButton.No)
    monkeypatch.setattr(QMessageBox, "exec", lambda self: QMessageBox.StandardButton.No)
    for name in ("getOpenFileName", "getSaveFileName"):
        monkeypatch.setattr(QFileDialog, name, lambda *a, **k: ("", ""))
    monkeypatch.setattr(QFileDialog, "getOpenFileNames", lambda *a, **k: ([], ""))
    monkeypatch.setattr(QFileDialog, "getExistingDirectory", lambda *a, **k: "")
    for name in ("getText", "getItem", "getInt", "getDouble"):
        monkeypatch.setattr(QInputDialog, name, lambda *a, **k: (None, False))
    monkeypatch.setattr("PySide6.QtGui.QDesktopServices.openUrl", lambda url: True)
    # no network: the answer would land after the test, its window gone and
    # the real QMessageBox back
    monkeypatch.setattr(updates_ui.UpdateChecker, "check", lambda self, quiet: None)
    # the app's own file pickers, wherever a module imported them
    answers = {"pick_photos": [], "pick_file": None, "pick_folder": None}
    for module in list(sys.modules.values()):
        if getattr(module, "__name__", "").startswith("hylomorph.ui"):
            for name, answer in answers.items():
                if hasattr(module, name):
                    monkeypatch.setattr(module, name, lambda *a, _r=answer, **k: _r)


def _trigger_all(qtbot, window: MainWindow) -> list[str]:
    triggered = []
    actions = {id(a): a for a in window.findChildren(QAction)}.values()
    for action in actions:
        if not shiboken6.isValid(action):
            continue  # a menu rebuilt by an earlier action (Recent Projects)
        text = action.text().replace("&", "").rstrip("…").strip()
        if not text or text in SKIP or not action.isEnabled():
            continue
        with qtbot.capture_exceptions() as errors:
            action.trigger()
            qtbot.wait(5)
        assert not errors, f"{text!r} raised: {errors[0][1]!r}"
        triggered.append(text)
    # nothing started here may outlive the window
    qtbot.waitUntil(lambda: window._stage_thread is None, timeout=60_000)
    return triggered


def test_every_action_on_an_empty_project(qtbot, cancelling):
    window = MainWindow()
    window.headless = True
    qtbot.addWidget(window)
    triggered = _trigger_all(qtbot, window)
    assert len(triggered) > 40


def test_every_action_on_a_project_with_photos(qtbot, cancelling):
    window = MainWindow()
    window.headless = True
    qtbot.addWidget(window)
    window._import_photo_paths(sample_photo_paths()[:6])
    qtbot.waitUntil(lambda: window._stage_thread is None, timeout=30_000)
    triggered = _trigger_all(qtbot, window)
    assert len(triggered) > 40
