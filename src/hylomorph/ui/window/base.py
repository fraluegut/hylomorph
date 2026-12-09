"""The base of the main window's parts, as type checkers see it."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from PySide6.QtWidgets import QMainWindow

    class WindowPart(QMainWindow):
        """A part of MainWindow: it reaches the window's state and its
        other parts through self, which the checker cannot follow from
        here (they meet in MainWindow), so what is not a QMainWindow's
        reads as Any."""

        def __getattr__(self, name: str) -> Any: ...

else:
    WindowPart = object  # at run time a plain mixin
