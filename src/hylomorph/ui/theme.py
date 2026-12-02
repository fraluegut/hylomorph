"""Dark theme stylesheet matching the Hylomorph design spec."""

COLORS = {
    "bg": "#181B20",
    "panel": "#22262C",
    "toolbar": "#292E36",
    "border": "#363C45",
    "text": "#E5E7EB",
    "text_secondary": "#9CA3AF",
    "accent": "#4DB6AC",
    "selection": "#347F91",
    "warning": "#E9B44C",
    "error": "#E06464",
}

STYLESHEET = f"""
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
