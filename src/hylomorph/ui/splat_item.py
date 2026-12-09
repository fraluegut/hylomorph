"""Gaussian splats in the 3D view: each time the view moves, gsplat
renders the splats on the GPU from the view's own camera (2–20 ms), and
the picture is drawn behind everything else (cameras, region, markers
stay on top).

While the view is moving, frames are rendered at a lower resolution if
needed to stay smooth; once it stops, a full-resolution frame follows.
"""

from __future__ import annotations

import math
import time

import numpy as np
from OpenGL import GL
from pyqtgraph.opengl import GLImageItem
from PySide6.QtCore import QTimer
from PySide6.QtGui import QMatrix4x4

#: Aim for frames this fast while moving (seconds).
TARGET_FRAME = 1 / 40
#: Full resolution this long after the view stops moving.
SETTLE = 0.15
#: OpenGL camera (x right, y up, looking down -z) -> OpenCV / gsplat (y down, z forward).
GL_TO_CV = np.diag([1.0, -1.0, -1.0, 1.0])


def _matrix(m) -> np.ndarray:
    return np.array(m.data(), dtype=np.float64).reshape(4, 4).T


class SplatItem(GLImageItem):
    """`renderer`: a splats.SplatRenderer; `cloud_to_item`: 4×4 from the
    reconstruction's coordinates to this item's (the viewport's model
    space)."""

    def __init__(self, renderer, cloud_to_item: np.ndarray, background=(0.08, 0.09, 0.11)) -> None:
        super().__init__(
            np.zeros((2, 2, 4), np.uint8),
            smooth=True,
            glOptions={GL.GL_DEPTH_TEST: False, GL.GL_BLEND: False, GL.GL_CULL_FACE: False},
        )
        self.renderer = renderer
        self.cloud_to_item = np.asarray(cloud_to_item, dtype=np.float64)
        self.background = background
        self.scale = 1.0
        self.last_ms = 0.0
        self._key: tuple | None = None
        self._size = (2, 2)
        self._settle = QTimer()
        self._settle.setSingleShot(True)
        self._settle.timeout.connect(self._full_resolution)
        self.setDepthValue(-1_000_000)

    def set_renderer(self, renderer) -> None:
        """Draw these splats from now on (a training's newer state)."""
        self.renderer = renderer
        self._key = None
        if self.view() is not None:
            self.view().update()

    def set_background(self, rgb) -> None:
        self.background = tuple(rgb)
        self._key = None

    def mvpMatrix(self) -> QMatrix4x4:
        """The picture covers the view: pixel (0, 0) top left."""
        w, h = self._size
        matrix = QMatrix4x4()
        matrix.ortho(0, w, h, 0, -1, 1)
        return matrix

    def _camera(self, width: int, height: int) -> tuple[np.ndarray, float]:
        view = self.view()
        item_to_view = _matrix(view.viewMatrix()) @ _matrix(self.transform())
        viewmat = GL_TO_CV @ item_to_view @ self.cloud_to_item
        # pyqtgraph's projection: `fov` spans the view's width.
        fx = (width / 2) / math.tan(math.radians(view.opts["fov"]) / 2)
        return viewmat, fx

    def _full_resolution(self) -> None:
        if self.scale < 1.0:
            self.scale = 1.0
            self._key = None
            if self.view() is not None:
                self.view().update()

    def paint(self) -> None:
        view = self.view()
        if view is None or not self.visible():
            return
        dpr = view.devicePixelRatioF()
        full_w, full_h = max(2, int(view.width() * dpr)), max(2, int(view.height() * dpr))
        width, height = max(2, int(full_w * self.scale)), max(2, int(full_h * self.scale))
        viewmat, fx = self._camera(width, height)
        key = (width, height, round(fx, 4), tuple(np.round(viewmat, 6).ravel()), self.background)
        if key != self._key:
            moving = self._key is not None and key[:2] == self._key[:2]
            started = time.perf_counter()
            rgb = self.renderer.render(
                viewmat, fx, fx, width / 2, height / 2, width, height, self.background
            )
            self.last_ms = (time.perf_counter() - started) * 1000
            rgba = np.empty((height, width, 4), np.uint8)
            rgba[..., :3] = rgb
            rgba[..., 3] = 255
            self.data = rgba.transpose(1, 0, 2)
            self._needUpdate = True
            self._size = (width, height)
            self._key = key
            if moving and self.last_ms / 1000 > TARGET_FRAME and self.scale > 0.35:
                self.scale = max(0.35, self.scale * 0.75)
            if self.scale < 1.0:
                self._settle.start(int(SETTLE * 1000))
        super().paint()
