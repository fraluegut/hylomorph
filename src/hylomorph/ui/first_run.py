"""The first start: a short dialog to choose the language, the theme and
whether to look for updates each time the application opens. Shown once
(until SETTING_DONE is saved); each choice can be changed later in the
menus (View > Language, View > Theme, Help > Check for Updates at Start).

Its own texts are written here in both languages, so they follow the
language chosen in the dialog at once.
"""

from __future__ import annotations

from PySide6.QtCore import QSettings, Qt
from PySide6.QtWidgets import (
    QApplication,
    QButtonGroup,
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QRadioButton,
    QVBoxLayout,
    QWidget,
)

from hylomorph.ui import i18n, theme

SETTING_DONE = "setup/done"
SETTING_THEME = "view/theme"
SETTING_UPDATES = "updates/check_at_start"

TEXTS = {
    "en": {
        "title": "Welcome to Hylomorph Studio",
        "intro": "A few choices before starting. You can change them later from the menus.",
        "language": "Language:",
        "theme": "Theme:",
        "Dark": "Dark",
        "Light": "Light",
        "updates": "Look for updates each time Hylomorph opens",
        "updates_note": "A small request to GitHub when it starts; nothing is installed without asking you.",
        "start": "Start",
    },
    "es": {
        "title": "Bienvenido a Hylomorph Studio",
        "intro": "Unas preguntas antes de empezar. Podrás cambiarlo después desde los menús.",
        "language": "Idioma:",
        "theme": "Tema:",
        "Dark": "Oscuro",
        "Light": "Claro",
        "updates": "Buscar actualizaciones cada vez que se abra Hylomorph",
        "updates_note": "Una pequeña consulta a GitHub al arrancar; nada se instala sin preguntarte.",
        "start": "Empezar",
    },
}


def _settings() -> QSettings:
    return QSettings("Hylomorph", "Hylomorph Studio")


def needed() -> bool:
    return not _settings().value(SETTING_DONE, False, type=bool)


def check_at_start() -> bool:
    return bool(_settings().value(SETTING_UPDATES, False, type=bool))


def set_check_at_start(on: bool) -> None:
    _settings().setValue(SETTING_UPDATES, bool(on))


class FirstRunDialog(QDialog):
    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        from hylomorph.ui.branding import logo_pixmap

        self.logo = QLabel(alignment=Qt.AlignmentFlag.AlignCenter)
        self._logo_pixmap = logo_pixmap
        self.intro = QLabel(wordWrap=True)

        self.language = QComboBox()
        for code, name in i18n.LANGUAGES.items():
            self.language.addItem(name, code)
        self.language.setCurrentIndex(self.language.findData(i18n.saved_language()))

        self.themes = QButtonGroup(self)
        self.theme_buttons: dict[str, QRadioButton] = {}
        row = QHBoxLayout()
        saved = str(_settings().value(SETTING_THEME, "Dark"))
        for name in theme.THEMES:
            button = QRadioButton()
            button.setChecked(name == saved)
            button.toggled.connect(lambda on, n=name: self._preview_theme(n) if on else None)
            self.themes.addButton(button)
            self.theme_buttons[name] = button
            row.addWidget(button)
        row.addStretch(1)

        self.updates = QCheckBox()
        self.updates.setChecked(True)
        self.updates_note = QLabel(wordWrap=True)

        form = QFormLayout()
        self.language_label, self.theme_label = QLabel(), QLabel()
        form.addRow(self.language_label, self.language)
        form.addRow(self.theme_label, row)

        self.buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok)
        self.buttons.accepted.connect(self.accept)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(28, 24, 28, 20)
        layout.setSpacing(12)
        layout.addWidget(self.logo)
        layout.addWidget(self.intro)
        layout.addLayout(form)
        layout.addWidget(self.updates)
        layout.addWidget(self.updates_note)
        layout.addStretch(1)
        layout.addWidget(self.buttons)
        self.setMinimumWidth(480)

        self.language.currentIndexChanged.connect(self._retranslate)
        self._preview_theme(self.chosen_theme())
        self._retranslate()

    def chosen_language(self) -> str:
        return str(self.language.currentData())

    def chosen_theme(self) -> str:
        return next((n for n, b in self.theme_buttons.items() if b.isChecked()), "Dark")

    def _retranslate(self) -> None:
        t = TEXTS.get(self.chosen_language(), TEXTS["en"])
        self.setWindowTitle(t["title"])
        self.intro.setText(f"<b>{t['title']}</b><br>{t['intro']}")
        self.language_label.setText(t["language"])
        self.theme_label.setText(t["theme"])
        for name, button in self.theme_buttons.items():
            button.setText(t.get(name, name))
        self.updates.setText(t["updates"])
        self.updates_note.setText(t["updates_note"])
        self.buttons.button(QDialogButtonBox.StandardButton.Ok).setText(t["start"])

    def _preview_theme(self, name: str) -> None:
        app = QApplication.instance()
        if app is not None:
            theme.apply(app, name)
        self.logo.setPixmap(
            self._logo_pixmap(300, dark=name == "Dark", ratio=self.devicePixelRatioF())
        )
        self.updates_note.setStyleSheet(f"color: {theme.COLORS['text_secondary']};")

    def save(self) -> None:
        s = _settings()
        i18n.save_language(self.chosen_language())
        s.setValue(SETTING_THEME, self.chosen_theme())
        s.setValue(SETTING_UPDATES, self.updates.isChecked())
        s.setValue(SETTING_DONE, True)


def run_if_needed(app: QApplication) -> None:
    """Show the dialog on the first start. Closed without choosing: the
    defaults shown are kept all the same, so it is not asked again."""
    if not needed():
        return
    dialog = FirstRunDialog()
    dialog.exec()
    dialog.save()
