"""The main window's central area: the 3D model's viewport, always first,
and a tab for each document opened from the workspace (a photo, a map,
an orthomosaic, a drawing, a Drawing Studio, a Harris matrix…), instead
of windows of their own."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtGui import QImage, QPixmap
from PySide6.QtWidgets import QGraphicsScene, QLabel, QTabBar, QTabWidget, QVBoxLayout, QWidget

KEY = "document_key"


class DocumentTabs(QTabWidget):
    def __init__(self, home: QWidget, home_title: str = "Model") -> None:
        super().__init__()
        self.setDocumentMode(True)
        self.setTabsClosable(True)
        self.setMovable(True)
        self.addTab(home, home_title)
        for side in (QTabBar.ButtonPosition.RightSide, QTabBar.ButtonPosition.LeftSide):
            self.tabBar().setTabButton(0, side, None)  # the model stays
        self.tabCloseRequested.connect(self.close_tab)
        self.tabBar().tabMoved.connect(self._keep_home_first)

    def _keep_home_first(self, _from: int, _to: int) -> None:
        home = next((i for i in range(self.count()) if self.widget(i).property(KEY) is None), 0)
        if home != 0:
            self.tabBar().blockSignals(True)
            self.tabBar().moveTab(home, 0)
            self.tabBar().blockSignals(False)

    def find(self, key: str) -> QWidget | None:
        for i in range(self.count()):
            if self.widget(i).property(KEY) == key:
                return self.widget(i)
        return None

    def focus(self, key: str) -> QWidget | None:
        """Bring the document's tab forward, if it is open."""
        w = self.find(key)
        if w is not None:
            self.setCurrentWidget(w)
        return w

    def open(self, key: str, widget: QWidget, title: str, tooltip: str = "") -> QWidget:
        """Show `widget` in a tab (a dialog becomes a page); the one
        already open for `key` instead, `widget` then discarded."""
        old = self.focus(key)
        if old is not None:
            if widget is not old:
                widget.deleteLater()
            return old
        widget.setWindowFlags(Qt.WindowType.Widget)
        widget.setProperty(KEY, key)
        i = self.addTab(widget, title)
        self.setTabToolTip(i, tooltip or title)
        self.setCurrentIndex(i)
        widget.show()
        return widget

    def retitle(self, widget: QWidget, title: str) -> None:
        i = self.indexOf(widget)
        if i >= 0:
            self.setTabText(i, title)

    def close_tab(self, index: int) -> None:
        w = self.widget(index)
        if w is None or w.property(KEY) is None:
            return
        if not w.close():  # it refused (e.g. asked to keep it)
            return
        i = self.indexOf(w)
        if i >= 0:
            self.removeTab(i)
        w.deleteLater()

    def close_all(self, keep: Callable[[str], bool] | None = None) -> None:
        """Close every document (but those `keep` says to keep)."""
        for i in reversed(range(self.count())):
            key = self.widget(i).property(KEY)
            if key is not None and not (keep and keep(key)):
                self.close_tab(i)


class ImagePage(QWidget):
    """A picture to zoom (wheel) and pan (drag), with a caption."""

    def __init__(self, rgb: np.ndarray, caption: str = "") -> None:
        super().__init__()
        from hylomorph.ui.maps import _ZoomView

        rgb = np.ascontiguousarray(rgb[..., :3].astype(np.uint8))
        h, w = rgb.shape[:2]
        self.scene = QGraphicsScene(self)
        item = self.scene.addPixmap(QPixmap.fromImage(QImage(rgb.data, w, h, 3 * w, QImage.Format.Format_RGB888)
                                                      .copy()))
        item.setTransformationMode(Qt.TransformationMode.SmoothTransformation)
        self.view = _ZoomView(self.scene)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self.view, 1)
        if caption:
            label = QLabel(caption)
            label.setContentsMargins(8, 4, 8, 4)
            layout.addWidget(label)
        self._item = item

    def showEvent(self, event) -> None:
        super().showEvent(event)
        if not getattr(self, "_fitted", False):
            self._fitted = True
            self.view.fitInView(self._item, Qt.AspectRatioMode.KeepAspectRatio)
