"""The interface in the user's language.

The code writes its texts in English; a catalog per language
(resources/locales/<code>.json: English text -> translation) is laid over
the widgets once they are built, and again each time a window, dialog or
menu is shown. A text the catalog does not have stays in English, so a
language is translated a little at a time: add lines to its catalog.

Translated: menus, actions (text and tooltip), dock titles, tabs, group
boxes, labels, buttons, check boxes, window titles. Not translated: the
items of combo boxes (the code reads them back) and texts built on the fly.
A text ending in " (Ctrl+N)" or another bracketed tail is translated
without it and the tail kept.

Qt's own texts (Cancel, Yes, the file dialogs) come from Qt's
translations, loaded with the language.

The language is chosen at the first start (ui/first_run.py) and in
View > Language; it takes effect at the next start.
"""

from __future__ import annotations

import json
import re
from functools import cache
from pathlib import Path

import shiboken6
from PySide6.QtCore import QEvent, QLibraryInfo, QLocale, QObject, QSettings, QTranslator
from PySide6.QtGui import QAction
from PySide6.QtWidgets import (
    QAbstractButton,
    QApplication,
    QDockWidget,
    QGroupBox,
    QLabel,
    QMenu,
    QTabWidget,
    QToolBox,
    QWidget,
)

LOCALES = Path(__file__).resolve().parents[1] / "resources" / "locales"
#: code -> name in its own language
LANGUAGES = {"en": "English", "es": "Español"}
DEFAULT = "en"
SETTING = "ui/language"

_TAIL = re.compile(r"^(.*?\S)(\s+\([^()]*\))$")
_DONE = "_hylomorph_i18n"

current = DEFAULT
_catalog: dict[str, str] = {}
_installed: list[QObject] = []  # kept alive: Qt holds translators and filters by pointer only


def _settings() -> QSettings:
    return QSettings("Hylomorph", "Hylomorph Studio")


def system_language() -> str:
    """The system's language if offered, else English."""
    code = QLocale.system().name().split("_")[0]
    return code if code in LANGUAGES else DEFAULT


def saved_language() -> str:
    code = str(_settings().value(SETTING, "") or "")
    return code if code in LANGUAGES else system_language()


def save_language(code: str) -> None:
    _settings().setValue(SETTING, code if code in LANGUAGES else DEFAULT)


@cache
def catalog(code: str) -> dict[str, str]:
    path = LOCALES / f"{code}.json"
    if code == DEFAULT or not path.is_file():
        return {}
    data = json.loads(path.read_text(encoding="utf-8"))
    return {k: v for k, v in data.items() if isinstance(v, str) and v and not k.startswith("//")}


def tr(text: str, context: str | None = None) -> str:
    """`text` in the current language (as it is if not in the catalog).
    A `context` tells apart one English word with two meanings: the
    catalog's "context|text" is tried first ("theme|Light": Claro, while
    "Light" alone is the lighting's Luz)."""
    if not text or not _catalog:
        return text
    if context:
        found = _catalog.get(f"{context}|{text}")
        if found is not None:
            return found
    found = _catalog.get(text)
    if found is not None:
        return found
    m = _TAIL.match(text)
    if m:
        head = _catalog.get(m.group(1))
        if head is not None:
            return head + m.group(2)
    return text


def install(app: QApplication, code: str | None = None) -> str:
    """Set the application's language (the saved one by default): Qt's own
    texts, and the catalog laid over every window as it is shown."""
    global current, _catalog
    code = code if code in LANGUAGES else saved_language()
    current = code
    _catalog = catalog(code)
    QLocale.setDefault(QLocale(code))
    if code != DEFAULT:
        folder = QLibraryInfo.path(QLibraryInfo.LibraryPath.TranslationsPath)
        for name in ("qtbase", "qt"):
            translator = QTranslator(app)
            if translator.load(f"{name}_{code}", folder):
                app.installTranslator(translator)
                _installed.append(translator)
                break
        watcher = _Watcher(app)
        app.installEventFilter(watcher)
        _installed.append(watcher)
    return code


def translate_tree(root: QWidget) -> None:
    """Translate `root` and every widget and action under it."""
    if not _catalog:
        return
    _widget(root)
    for w in root.findChildren(QWidget):
        _widget(w)
    for a in root.findChildren(QAction):
        _action(a)


def _set(getter, setter) -> None:
    text = getter()
    new = tr(text)
    if new != text:
        setter(new)


def _action(a: QAction) -> None:
    _set(a.text, a.setText)
    _set(a.toolTip, a.setToolTip)
    _set(a.statusTip, a.setStatusTip)
    if not a.property(_DONE):
        a.setProperty(_DONE, True)
        # the code changes some texts later (a tooltip saying what is
        # missing): translated as they change; a translation is not in
        # the catalog, so this stops there
        a.changed.connect(lambda a=a: _action_changed(a))


def _action_changed(a: QAction) -> None:
    if not shiboken6.isValid(a):  # emitted while it is being destroyed
        return
    try:
        _action(a)
    except RuntimeError:
        pass


def _widget(w: QWidget) -> None:
    if w.isWindow() or isinstance(w, QDockWidget):
        _set(w.windowTitle, w.setWindowTitle)
    if w.toolTip():
        _set(w.toolTip, w.setToolTip)
    if isinstance(w, QMenu):
        _set(w.title, w.setTitle)
        for a in w.actions():
            _action(a)
    elif isinstance(w, (QLabel, QAbstractButton)):
        _set(w.text, w.setText)
    elif isinstance(w, QGroupBox):
        _set(w.title, w.setTitle)
    elif isinstance(w, QTabWidget):
        for i in range(w.count()):
            _set(lambda i=i: w.tabText(i), lambda t, i=i: w.setTabText(i, t))
            _set(lambda i=i: w.tabToolTip(i), lambda t, i=i: w.setTabToolTip(i, t))
    elif isinstance(w, QToolBox):
        for i in range(w.count()):
            _set(lambda i=i: w.itemText(i), lambda t, i=i: w.setItemText(i, t))
    for a in w.actions():
        _action(a)


class _Watcher(QObject):
    """Translates each window, dialog and menu as it is shown."""

    def eventFilter(self, obj, event):
        if (
            event.type() == QEvent.Type.Show
            and isinstance(obj, QWidget)
            and (obj.isWindow() or isinstance(obj, QDockWidget))
        ):
            try:
                translate_tree(obj)
            except RuntimeError:  # deleted meanwhile
                pass
        return False
