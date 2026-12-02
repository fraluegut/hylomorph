"""A pyqtgraph GL item that draws a triangle mesh with a texture atlas.

pyqtgraph's GLMeshItem only does per-vertex/per-face colours, so a
textured model (per-corner UVs into one image) needs its own small item.
Drawn unlit, like Metashape's textured view: the photos already carry
the lighting. Built on the same pattern as pyqtgraph's GLImageItem.
"""

from __future__ import annotations

import importlib
import logging
from typing import ClassVar

import numpy as np
from OpenGL import GL
from OpenGL.GL import shaders
from pyqtgraph.opengl.GLGraphicsItem import GLGraphicsItem
from pyqtgraph.Qt import QT_LIB, QtGui

QtOpenGL = importlib.import_module(f"{QT_LIB}.QtOpenGL")
logger = logging.getLogger(__name__)

_VERTEX = """
uniform mat4 u_mvp;
{attr} vec3 a_position;
{attr} vec2 a_texcoord;
{vary_out} vec2 v_texcoord;
void main() {{
    gl_Position = u_mvp * vec4(a_position, 1.0);
    v_texcoord = a_texcoord;
}}
"""

_FRAGMENT_CORE = """
#ifdef GL_ES
precision mediump float;
#endif
uniform sampler2D u_texture;
in vec2 v_texcoord;
out vec4 fragColor;
void main() { fragColor = texture(u_texture, v_texcoord); }
"""

_FRAGMENT_LEGACY = """
#ifdef GL_ES
precision mediump float;
#endif
uniform sampler2D u_texture;
varying vec2 v_texcoord;
void main() { gl_FragColor = texture2D(u_texture, v_texcoord); }
"""


class GLTexturedMeshItem(GLGraphicsItem):
    _programs: ClassVar[dict[int, object]] = {}

    def __init__(self, glOptions: str = "opaque", parentItem=None) -> None:
        super().__init__()
        self.setGLOptions(glOptions)
        self._vertices = np.zeros((0, 5), dtype=np.float32)
        self._image: np.ndarray | None = None
        self._texture = None
        self._need_vbo = self._need_texture = False
        self._vbo = QtOpenGL.QOpenGLBuffer(QtOpenGL.QOpenGLBuffer.Type.VertexBuffer)
        self.setParentItem(parentItem)

    def setMesh(self, corner_positions: np.ndarray, corner_uvs: np.ndarray) -> None:
        """`corner_positions` (n, 3) and `corner_uvs` (n, 2), three
        consecutive rows per triangle; UVs with v=0 at the image's top row."""
        self._vertices = np.ascontiguousarray(
            np.concatenate([corner_positions, corner_uvs], axis=1), dtype=np.float32
        )
        self._need_vbo = True
        self.update()

    def setTexture(self, image: np.ndarray) -> None:
        """`image` (h, w, 3 or 4) uint8, row 0 at the top."""
        if image.shape[2] == 3:
            image = np.concatenate([image, np.full(image.shape[:2] + (1,), 255, np.uint8)], axis=2)
        self._image = np.ascontiguousarray(image)
        self._need_texture = True
        self.update()

    def _upload(self) -> None:
        if self._need_texture and self._image is not None:
            if self._texture is None:
                self._texture = GL.glGenTextures(1)
            GL.glBindTexture(GL.GL_TEXTURE_2D, self._texture)
            h, w = self._image.shape[:2]
            GL.glTexImage2D(GL.GL_TEXTURE_2D, 0, GL.GL_RGBA, w, h, 0, GL.GL_RGBA, GL.GL_UNSIGNED_BYTE, self._image)
            min_filter = GL.GL_LINEAR
            try:
                GL.glGenerateMipmap(GL.GL_TEXTURE_2D)
                min_filter = GL.GL_LINEAR_MIPMAP_LINEAR
            except Exception:  # noqa: BLE001 — very old GL: plain linear filtering
                logger.debug("glGenerateMipmap unavailable; texture uses linear filtering")
            GL.glTexParameteri(GL.GL_TEXTURE_2D, GL.GL_TEXTURE_MIN_FILTER, min_filter)
            GL.glTexParameteri(GL.GL_TEXTURE_2D, GL.GL_TEXTURE_MAG_FILTER, GL.GL_LINEAR)
            GL.glTexParameteri(GL.GL_TEXTURE_2D, GL.GL_TEXTURE_WRAP_S, GL.GL_CLAMP_TO_EDGE)
            GL.glTexParameteri(GL.GL_TEXTURE_2D, GL.GL_TEXTURE_WRAP_T, GL.GL_CLAMP_TO_EDGE)
            GL.glBindTexture(GL.GL_TEXTURE_2D, 0)
            self._image = None  # uploaded; free the CPU copy
            self._need_texture = False
        if self._need_vbo:
            if not self._vbo.isCreated():
                self._vbo.create()
            self._vbo.bind()
            self._vbo.allocate(self._vertices, self._vertices.nbytes)
            self._vbo.release()
            self._need_vbo = False

    @classmethod
    def _program(cls):
        ctx = QtGui.QOpenGLContext.currentContext()
        key = id(ctx)
        if key in cls._programs:
            return cls._programs[key]
        fmt = ctx.format()
        core = fmt.version() >= ((3, 0) if ctx.isOpenGLES() else (3, 1))
        if core:
            header = "#version 300 es\n" if ctx.isOpenGLES() else "#version 140\n"
            vertex = _VERTEX.format(attr="in", vary_out="out")
            fragment = _FRAGMENT_CORE
        else:
            header = ""
            vertex = _VERTEX.format(attr="attribute", vary_out="varying")
            fragment = _FRAGMENT_LEGACY
        program = shaders.compileProgram(
            shaders.compileShader([header, vertex], GL.GL_VERTEX_SHADER),
            shaders.compileShader([header, fragment], GL.GL_FRAGMENT_SHADER),
        )
        GL.glBindAttribLocation(program, 0, "a_position")
        GL.glBindAttribLocation(program, 1, "a_texcoord")
        GL.glLinkProgram(program)
        cls._programs[key] = program
        return program

    def paint(self) -> None:
        self._upload()
        if self._texture is None or self._vertices.shape[0] == 0:
            return
        self.setupGLState()
        mvp = np.array(self.mvpMatrix().data(), dtype=np.float32)
        program = self._program()

        self._vbo.bind()
        GL.glVertexAttribPointer(0, 3, GL.GL_FLOAT, False, 5 * 4, None)
        GL.glVertexAttribPointer(1, 2, GL.GL_FLOAT, False, 5 * 4, GL.GLvoidp(3 * 4))
        self._vbo.release()
        GL.glEnableVertexAttribArray(0)
        GL.glEnableVertexAttribArray(1)
        GL.glBindTexture(GL.GL_TEXTURE_2D, self._texture)
        with program:
            GL.glUniformMatrix4fv(GL.glGetUniformLocation(program, "u_mvp"), 1, False, mvp)
            GL.glDrawArrays(GL.GL_TRIANGLES, 0, self._vertices.shape[0])
        GL.glBindTexture(GL.GL_TEXTURE_2D, 0)
        GL.glDisableVertexAttribArray(0)
        GL.glDisableVertexAttribArray(1)
