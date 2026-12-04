"""Dark and light themes matching the Hylomorph design spec.

COLORS holds the active theme's colours (updated in place by apply(), so
code that reads it at draw time follows a switch); STYLESHEET is the
dark theme's sheet, kept for callers that set it once.
"""

from __future__ import annotations

THEMES = {
    "Dark": {
        "bg": "#181B20",
        "panel": "#22262C",
        "toolbar": "#292E36",
        "border": "#363C45",
        "text": "#E5E7EB",
        "text_secondary": "#9CA3AF",
        "accent": "#FF7A1A",  # the logo's orange, lifted for a dark background
        "ok": "#4DB6AC",
        "selection": "#5C3318",
        "warning": "#E9B44C",
        "error": "#E06464",
        "viewport": "#14171B",
        "placeholder": "#2A2F36",
        "canvas": "#1d2127",
        "node": "#2a2f37",
        "node_text": "#E5E7EB",
    },
    "Light": {
        "bg": "#F4F5F7",
        "panel": "#FFFFFF",
        "toolbar": "#E9ECF0",
        "border": "#CDD2D9",
        "text": "#1F2328",
        "text_secondary": "#5B6370",
        "accent": "#E35A00",
        "ok": "#00897B",
        "selection": "#FBD0AE",
        "warning": "#B7791F",
        "error": "#C53030",
        "viewport": "#E6E9ED",
        "placeholder": "#D9DDE2",
        "canvas": "#f7f8fa",
        "node": "#ffffff",
        "node_text": "#1F2328",
    },
}

COLORS: dict[str, str] = dict(THEMES["Dark"])
current = "Dark"


def stylesheet(name: str = "Dark") -> str:
    COLORS = THEMES.get(name, THEMES["Dark"])  # the template below reads COLORS
    return f"""
QMainWindow, QWidget {{
    background-color: {COLORS["bg"]};
    color: {COLORS["text"]};
    font-size: 12px;
}}
QMenuBar {{
    background-color: {COLORS["panel"]};
    border-bottom: 1px solid {COLORS["border"]};
}}
QMenuBar::item:selected {{
    background-color: {COLORS["border"]};
}}
QMenu {{
    background-color: {COLORS["panel"]};
    border: 1px solid {COLORS["border"]};
}}
QMenu::item:selected {{
    background-color: {COLORS["selection"]};
}}
QMenu::item:disabled {{
    color: {COLORS["text_secondary"]};
}}
QToolBar {{
    background-color: {COLORS["toolbar"]};
    border: none;
    spacing: 2px;
    padding: 4px;
}}
QToolButton {{
    background: transparent;
    border-radius: 4px;
    padding: 4px;
}}
QToolButton:hover {{
    background-color: {COLORS["border"]};
}}
QToolButton:checked {{
    background-color: {COLORS["selection"]};
}}
QDockWidget {{
    titlebar-close-icon: none;
    color: {COLORS["text_secondary"]};
}}
QDockWidget::title {{
    background-color: {COLORS["panel"]};
    padding: 6px 8px;
    border-bottom: 1px solid {COLORS["border"]};
    font-weight: 600;
}}
QTreeWidget, QListWidget, QTableWidget {{
    background-color: {COLORS["panel"]};
    border: none;
    alternate-background-color: {COLORS["panel"]};
}}
QTreeWidget::item:selected, QListWidget::item:selected {{
    background-color: {COLORS["selection"]};
}}
QTabBar::tab:selected {{
    border-bottom: 2px solid {COLORS["accent"]};
}}
QProgressBar::chunk {{
    background-color: {COLORS["accent"]};
}}
QStatusBar {{
    background-color: {COLORS["panel"]};
    border-top: 1px solid {COLORS["border"]};
    color: {COLORS["text_secondary"]};
}}
QSplitter::handle {{
    background-color: {COLORS["border"]};
}}
QPlainTextEdit {{
    background-color: {COLORS["bg"]};
    border: none;
    font-family: "JetBrains Mono", monospace;
}}
"""


STYLESHEET = stylesheet("Dark")


def apply(app, name: str) -> None:
    """Switch the application to a theme; widgets that paint with COLORS
    pick it up on their next repaint (call their apply_theme where they
    have one)."""
    global current
    current = name if name in THEMES else "Dark"
    COLORS.clear()
    COLORS.update(THEMES[current])
    app.setStyleSheet(stylesheet(current))
