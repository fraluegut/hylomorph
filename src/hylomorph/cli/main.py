"""Hylomorph entry point: launches the GUI application."""

from __future__ import annotations

import sys


def main() -> int:
    from PySide6.QtWidgets import QApplication

    from hylomorph.ui.main_window import MainWindow
    from hylomorph.ui.theme import STYLESHEET

    app = QApplication(sys.argv)
    app.setApplicationName("Hylomorph Studio")
    app.setStyleSheet(STYLESHEET)

    window = MainWindow()
    window.show()

    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
