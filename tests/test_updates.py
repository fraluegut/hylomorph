"""Looking for a newer version, the first start's choices and the
interface's language."""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import pytest

from hylomorph import updates


def test_versions_order_as_pep_440():
    order = [
        "0.1.0a1",
        "0.1.0b1",
        "0.1.0b2",
        "0.1.0rc1",
        "0.1.0",
        "0.1.0.post1",
        "0.1.1",
        "0.2",
        "1.0.0",
    ]
    keys = [updates.parse_version(v) for v in order]
    assert keys == sorted(keys)
    assert updates.parse_version("v0.2.0") == updates.parse_version("0.2")
    assert updates.parse_version("nightly") is None
    assert updates.is_newer("0.1.0", "0.1.0b1")
    assert not updates.is_newer("0.1.0b1", "0.1.0b1")
    assert not updates.is_newer("garbage", "0.1.0")


def _release(tag, draft=False, assets=()):
    return {
        "tag_name": tag,
        "draft": draft,
        "html_url": f"https://example/{tag}",
        "body": f"notes {tag}",
        "assets": [
            {"name": n, "browser_download_url": f"https://example/{tag}/{n}"} for n in assets
        ],
    }


def test_pick_offers_betas_only_to_a_beta():
    data = [
        _release("v0.3.0", draft=True),
        _release("v0.2.0b1"),
        _release("v0.1.0"),
        _release("v0.1.5"),
    ]
    assert updates.pick(data, "0.1.0b1").version == "0.2.0b1"
    assert updates.pick(data, "0.1.0").version == "0.1.5"
    assert updates.pick([], "0.1.0") is None


def test_installer_for_each_platform():
    r = updates.pick(
        [
            _release(
                "v0.2.0",
                assets=[
                    "Hylomorph-Setup-0.2.0.exe",
                    "hylomorph-launcher-linux",
                    "hylomorph-launcher-windows.exe",
                    "hylomorph-0.2.0-linux.tar.gz",
                ],
            )
        ],
        "0.1.0",
    )
    assert r.installer("win32")[0] == "Hylomorph-Setup-0.2.0.exe"
    assert r.installer("linux")[0] == "hylomorph-launcher-linux"
    assert r.installer("darwin") is None
    assert updates.Release("0.2.0", "p").installer("linux") is None


def test_newest_release_and_download_from_files(tmp_path: Path):
    api = tmp_path / "releases.json"
    api.write_text(json.dumps([_release("v9.0.0")]))
    assert updates.newest_release("0.1.0", url=api.as_uri()).version == "9.0.0"
    api.write_text("{}")
    with pytest.raises(ValueError):
        updates.newest_release("0.1.0", url=api.as_uri())

    source = tmp_path / "launcher"
    source.write_bytes(b"x" * 200_000)
    seen = []
    got = updates.download(source.as_uri(), tmp_path / "new", lambda d, t: seen.append(d))
    assert got.read_bytes() == source.read_bytes() and seen[-1] == 200_000
    with pytest.raises(InterruptedError):
        updates.download(source.as_uri(), tmp_path / "stopped", lambda d, t: False)
    assert not (tmp_path / "stopped").exists() and not (tmp_path / "stopped.part").exists()

    running = tmp_path / "hylomorph"
    running.write_bytes(b"old")
    updates.replace_launcher(got, running)
    assert running.read_bytes() == source.read_bytes()
    if sys.platform != "win32":  # Windows has no executable bit
        assert running.stat().st_mode & 0o111


def test_launcher_path(monkeypatch, tmp_path: Path):
    monkeypatch.delenv(updates.LAUNCHER_ENV, raising=False)
    assert updates.launcher_path() is None
    exe = tmp_path / "hylomorph"
    exe.write_text("")
    monkeypatch.setenv(updates.LAUNCHER_ENV, str(exe))
    assert updates.launcher_path() == exe


# -- language ---------------------------------------------------------------


def test_spanish_catalog_is_valid():
    from hylomorph.ui import i18n

    raw = json.loads((i18n.LOCALES / "es.json").read_text(encoding="utf-8"))
    catalog = i18n.catalog("es")
    assert len(catalog) > 300 and all(not k.startswith("//") for k in catalog)
    for english, spanish in raw.items():
        if english.startswith("//"):
            continue
        # a placeholder in one is in the other; a menu's & mnemonic kept
        assert sorted(re.findall(r"\{\w+\}", english)) == sorted(re.findall(r"\{\w+\}", spanish)), (
            english
        )
        assert english.startswith("&") == spanish.startswith("&") or "&" in spanish, english


def test_tr_tail_context_and_widgets(qtbot, monkeypatch):
    from PySide6.QtGui import QAction
    from PySide6.QtWidgets import QGroupBox, QLabel, QMenu, QPushButton, QVBoxLayout, QWidget

    from hylomorph.ui import i18n

    monkeypatch.setattr(i18n, "_catalog", i18n.catalog("es"))
    assert i18n.tr("New Project") == "Nuevo proyecto"
    assert i18n.tr("New Project (Ctrl+N)") == "Nuevo proyecto (Ctrl+N)"
    assert i18n.tr("Light", "theme") == "Claro" and i18n.tr("Light") == "Luz"
    assert i18n.tr("Not in the catalog") == "Not in the catalog"

    root = QWidget()
    qtbot.addWidget(root)
    root.setWindowTitle("Updates")
    layout = QVBoxLayout(root)
    label, button, box = QLabel("Show:"), QPushButton("Compute"), QGroupBox("In memory")
    for w in (label, button, box):
        layout.addWidget(w)
    menu = QMenu("&File", root)
    action = QAction("Undo", root)
    action.setToolTip("Undo (Ctrl+Z)")
    menu.addAction(action)
    i18n.translate_tree(root)
    assert (root.windowTitle(), label.text(), button.text(), box.title(), menu.title()) == (
        "Actualizaciones",
        "Mostrar:",
        "Calcular",
        "En memoria",
        "&Archivo",
    )
    assert (action.text(), action.toolTip()) == ("Deshacer", "Deshacer (Ctrl+Z)")
    action.setToolTip("Build Model first")  # set later by the code: translated as it changes
    assert action.toolTip() == "Primero crea el modelo"


def test_first_run_saves_the_choices(qtbot):
    from hylomorph.ui import first_run, i18n

    s = first_run._settings()
    for key in (
        first_run.SETTING_DONE,
        first_run.SETTING_UPDATES,
        i18n.SETTING,
        first_run.SETTING_THEME,
    ):
        s.remove(key)
    assert first_run.needed()
    dialog = first_run.FirstRunDialog()
    qtbot.addWidget(dialog)
    dialog.language.setCurrentIndex(dialog.language.findData("es"))
    assert dialog.buttons.button(dialog.buttons.StandardButton.Ok).text() == "Empezar"
    assert dialog.theme_buttons["Light"].text() == "Claro"
    dialog.theme_buttons["Light"].setChecked(True)
    dialog.updates.setChecked(False)
    dialog.save()
    assert not first_run.needed()
    assert i18n.saved_language() == "es"
    assert s.value(first_run.SETTING_THEME) == "Light"
    assert first_run.check_at_start() is False
    first_run.set_check_at_start(True)
    assert first_run.check_at_start() is True
    from PySide6.QtWidgets import QApplication

    from hylomorph.ui import theme

    theme.apply(QApplication.instance(), "Dark")  # the preview changed the app's theme
