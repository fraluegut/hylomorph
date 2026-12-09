"""A pyqtgraph GL item that draws a triangle mesh with a texture atlas.

pyqtgraph's GLMeshItem only does per-vertex/per-face colours, so a
textured model (per-corner UVs into one image) needs its own small item.
Built on the same pattern as pyqtgraph's GLImageItem.

Two ways to draw it:

- unlit (default), like Metashape's textured view: the photos already
  carry the lighting;
- material shading (`set_shading(True)`), like Blender's Eevee: the
  texture is the base colour of a metallic/roughness material (per
  corner: roughness, metallic), lit by a procedural sky (zenith, horizon
  and ground colours, sharp in reflections on smooth surfaces, blurred
  on rough ones) and a sun, with GGX specular and Schlick Fresnel, then
  tone-mapped. Calibrated so a rough surface facing the viewer keeps
  about the brightness of the unlit view (the photos' lighting is in the
  texture already); what it adds is how gloss and metal respond to the
  angle of view.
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


_PBR_VERTEX = """
uniform mat4 u_mvp;
uniform mat4 u_modelview;
uniform mat3 u_normal;
{attr} vec3 a_position;
{attr} vec2 a_texcoord;
{attr} vec3 a_normal;
{attr} vec2 a_material;
{attr} vec2 a_detail;
{vary_out} vec2 v_texcoord;
{vary_out} vec3 v_normal;
{vary_out} vec3 v_eye;
{vary_out} vec2 v_material;
{vary_out} vec3 v_pos;
{vary_out} vec2 v_detail;
void main() {{
    gl_Position = u_mvp * vec4(a_position, 1.0);
    v_texcoord = a_texcoord;
    v_normal = a_normal;
    v_eye = (u_modelview * vec4(a_position, 1.0)).xyz;
    v_material = a_material;
    v_pos = a_position;
    v_detail = a_detail;
}}
"""

#: Shared body of the material fragment shader ({vary_in}, {out_decl},
#: {texture}, {out} differ between GLSL 1.40 and legacy).
_PBR_FRAGMENT = """
#ifdef GL_ES
precision mediump float;
#endif
uniform sampler2D u_texture;
uniform sampler2D u_detail;  // atlas of the materials' tileable normal maps
uniform float u_cells;       // cells in the atlas (0: none)
uniform mat3 u_normal;
uniform vec3 u_up;       // world up, eye space
uniform vec3 u_sun;      // towards the sun, eye space
uniform float u_strength;
{vary_in} vec2 v_texcoord;
{vary_in} vec3 v_normal;
{vary_in} vec3 v_eye;
{vary_in} vec2 v_material;
{vary_in} vec3 v_pos;
{vary_in} vec2 v_detail;
{out_decl}

const vec3 ZENITH = vec3(0.80, 0.86, 0.96);
const vec3 HORIZON = vec3(1.00, 1.00, 0.98);
const vec3 GROUND = vec3(0.30, 0.29, 0.27);
const vec3 SUN = vec3(1.0, 0.96, 0.90);
const float PI = 3.14159265;

const float INNER = {inner}.0;
const float CELL = {cell}.0;

// the tangent-space normal of a material's tile at c (tile repeats)
vec3 detail(vec2 c, float layer) {{
    vec2 scale = vec2(INNER / (CELL * u_cells), INNER / CELL);
    vec2 uv = vec2(layer * CELL + 0.5 * (CELL - INNER), 0.5 * (CELL - INNER)) / vec2(CELL * u_cells, CELL)
              + fract(c) * scale;
    return {grad}.xyz * 2.0 - 1.0;
}}

vec3 sky(vec3 dir) {{
    float t = dot(dir, u_up);
    return t >= 0.0 ? mix(HORIZON, ZENITH, sqrt(t)) : mix(HORIZON, GROUND, sqrt(-t) * 1.6);
}}

void main() {{
    vec3 base = pow({texture}(u_texture, v_texcoord).rgb, vec3(2.2));
    float rough = clamp(v_material.x, 0.04, 1.0);
    float metal = clamp(v_material.y, 0.0, 1.0);
    vec3 nm = normalize(v_normal);
    float layer = floor(v_detail.x + 0.5);
    if (layer >= 0.0 && u_cells > 0.0) {{
        // triplanar: the tile laid on the three axis planes at its real
        // size, blended by how much the surface faces each
        vec3 p = v_pos * v_detail.y;
        vec3 w = pow(abs(nm), vec3(4.0));
        w /= w.x + w.y + w.z;
        // fade out where a pixel covers many texels: detail too fine to show
        float texels = length(fwidth(p)) * INNER;
        float fade = clamp({fade_from} - log2(max(texels, 1.0)), 0.0, 1.0);
        vec3 tx = detail(p.yz, layer);
        vec3 ty = detail(p.xz, layer);
        vec3 tz = detail(p.xy, layer);
        vec3 bump = w.x * vec3(0.0, tx.x, tx.y) + w.y * vec3(ty.x, 0.0, ty.y) + w.z * vec3(tz.x, tz.y, 0.0);
        nm = normalize(nm + bump * fade);
    }}
    vec3 n = normalize(u_normal * nm);
    vec3 v = normalize(-v_eye);
    if (dot(n, v) < 0.0) n = -n;  // two-sided: mesh normals are not always outward
    float nv = max(dot(n, v), 1e-3);
    vec3 f0 = mix(vec3(0.04), base, metal);
    vec3 albedo = base * (1.0 - metal);

    // diffuse: hemisphere light from the sky and the ground, plus the sun
    float up = dot(n, u_up);
    vec3 ambient = mix(mix(HORIZON, GROUND, 0.5), mix(HORIZON, ZENITH, 0.5), 0.5 + 0.5 * up);
    vec3 l = normalize(u_sun);
    float nl = max(dot(n, l), 0.0);
    vec3 diffuse = albedo * (0.50 * ambient + 0.75 * nl * SUN);

    // specular: the sun (GGX) and the sky seen in the reflection
    vec3 h = normalize(l + v);
    float a2 = rough * rough * rough * rough;
    float nh = max(dot(n, h), 0.0);
    float d = a2 / (PI * pow(nh * nh * (a2 - 1.0) + 1.0, 2.0));
    float k = (rough + 1.0) * (rough + 1.0) / 8.0;
    float g = (nv / (nv * (1.0 - k) + k)) * (nl / (nl * (1.0 - k) + k));
    vec3 fs = f0 + (1.0 - f0) * pow(1.0 - max(dot(h, v), 0.0), 5.0);
    vec3 sun_spec = d * g * fs / max(4.0 * nv * nl, 1e-3) * nl * SUN * 0.8;
    vec3 r = reflect(-v, n);
    vec3 env = mix(sky(r), ambient, rough * rough);
    vec3 fe = f0 + (max(vec3(1.0 - rough), f0) - f0) * pow(1.0 - nv, 5.0);
    // Karis' analytic fit of the split-sum BRDF term
    vec4 c0 = vec4(-1.0, -0.0275, -0.572, 0.022);
    vec4 c1 = vec4(1.0, 0.0425, 1.04, -0.04);
    vec4 q = rough * c0 + c1;
    float a004 = min(q.x * q.x, exp2(-9.28 * nv)) * q.x + q.y;
    vec2 ab = vec2(-1.04, 1.04) * a004 + q.zw;
    // rough surfaces scatter the sky into a haze the photos already show:
    // keep the sky's reflection to what gloss makes visible
    vec3 env_spec = env * (fe * ab.x + ab.y) * mix(1.0, 1.0 - rough, 1.0 - metal);

    vec3 rgb = (diffuse + env_spec + sun_spec) * u_strength;
    rgb = rgb / (1.0 + 0.25 * max(rgb - 0.8, 0.0));  // soft shoulder, no hard clipping
    {out} = vec4(pow(rgb, vec3(1.0 / 2.2)), 1.0);
}}
"""


#: Corner layout: position (3), uv (2), normal (3), roughness, metallic,
#: detail layer (-1: none), detail repeats per model unit.
STRIDE = 12
#: Detail atlas: each material's normal map at DETAIL_INNER px, in a
#: DETAIL_CELL px cell whose border repeats the tile, so mipmaps do not
#: bleed between materials until the detail has faded.
DETAIL_INNER = 512
DETAIL_CELL = 576
#: Detail fades from this many log2 texels per pixel (16 = 4) to one more.
DETAIL_FADE_FROM = 5
#: Material of corners given none: a rough, non-metallic surface.
DEFAULT_ROUGHNESS = 0.8
DEFAULT_METALLIC = 0.0
#: World direction towards the sun (display space, z up): high, from the
#: front left, so walls and the ground both get some of it.
SUN_DIRECTION = (-0.45, -0.55, 0.70)
#: Overall gain of material shading, so a rough surface facing the viewer
#: keeps about the brightness of the unlit view.
SHADING_GAIN = 1.3


def face_normals(corner_positions: np.ndarray) -> np.ndarray:
    """Per corner, the normal of its triangle (three rows per triangle)."""
    tri = corner_positions.reshape(-1, 3, 3).astype(np.float64)
    n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-20)
    return np.repeat(n, 3, axis=0).astype(np.float32)


def detail_atlas(normal_maps: list[np.ndarray]) -> np.ndarray:
    """(DETAIL_CELL, DETAIL_CELL * k, 4) uint8 atlas of k tileable normal
    maps (h, w, 3 or 4, uint8), each resized to DETAIL_INNER and padded
    with its own wrap-around."""
    from PIL import Image

    pad = (DETAIL_CELL - DETAIL_INNER) // 2
    cells = []
    for nm in normal_maps:
        img = np.asarray(
            Image.fromarray(np.ascontiguousarray(nm[..., :3])).resize(
                (DETAIL_INNER, DETAIL_INNER), Image.Resampling.BILINEAR
            )
        )
        cells.append(np.pad(img, ((pad, pad), (pad, pad), (0, 0)), mode="wrap"))
    rgb = np.concatenate(cells, axis=1) if cells else np.zeros((DETAIL_CELL, 0, 3), np.uint8)
    return np.ascontiguousarray(np.dstack([rgb, np.full(rgb.shape[:2], 255, np.uint8)]))


class GLTexturedMeshItem(GLGraphicsItem):
    _programs: ClassVar[dict[tuple[int, bool], object]] = {}

    def __init__(self, glOptions: str = "opaque", parentItem=None) -> None:
        super().__init__()
        self.setGLOptions(glOptions)
        self._vertices = np.zeros((0, STRIDE), dtype=np.float32)
        self._image: np.ndarray | None = None
        self._texture = None
        self._need_vbo = self._need_texture = False
        self._detail_image: np.ndarray | None = None
        self._detail_texture = None
        self._detail_cells = 0
        self._need_detail = False
        self._vbo = QtOpenGL.QOpenGLBuffer(QtOpenGL.QOpenGLBuffer.Type.VertexBuffer)
        #: Material shading (lit, metallic/roughness) instead of unlit.
        self.shading = False
        self.strength = 1.0
        self.setParentItem(parentItem)

    def set_shading(self, on: bool, strength: float | None = None) -> None:
        self.shading = bool(on)
        if strength is not None:
            self.strength = float(strength)
        self.update()

    def setMesh(
        self,
        corner_positions: np.ndarray,
        corner_uvs: np.ndarray,
        corner_normals: np.ndarray | None = None,
        corner_material: np.ndarray | None = None,
        corner_detail: np.ndarray | None = None,
    ) -> None:
        """`corner_positions` (n, 3) and `corner_uvs` (n, 2), three
        consecutive rows per triangle; UVs with v=0 at the image's top row.
        For material shading: `corner_normals` (n, 3; default: each
        triangle's), `corner_material` (n, 2: roughness, metallic) and
        `corner_detail` (n, 2: atlas layer or -1, repeats per unit; the
        same for a triangle's three corners)."""
        n = len(corner_positions)
        normals = face_normals(corner_positions) if corner_normals is None else corner_normals
        material = (
            np.tile(np.array([DEFAULT_ROUGHNESS, DEFAULT_METALLIC], np.float32), (n, 1))
            if corner_material is None
            else corner_material
        )
        detail = (
            np.tile(np.array([-1.0, 0.0], np.float32), (n, 1))
            if corner_detail is None
            else corner_detail
        )
        self._vertices = np.ascontiguousarray(
            np.concatenate([corner_positions, corner_uvs, normals, material, detail], axis=1),
            dtype=np.float32,
        )
        self._need_vbo = True
        self.update()

    def set_detail(self, atlas: np.ndarray | None) -> None:
        """The materials' normal maps (`detail_atlas`), or None."""
        self._detail_image = atlas
        self._detail_cells = 0 if atlas is None else atlas.shape[1] // DETAIL_CELL
        self._need_detail = True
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
            GL.glTexImage2D(
                GL.GL_TEXTURE_2D,
                0,
                GL.GL_RGBA,
                w,
                h,
                0,
                GL.GL_RGBA,
                GL.GL_UNSIGNED_BYTE,
                self._image,
            )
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
        if self._need_detail:
            if self._detail_image is not None and self._detail_cells:
                if self._detail_texture is None:
                    self._detail_texture = GL.glGenTextures(1)
                GL.glBindTexture(GL.GL_TEXTURE_2D, self._detail_texture)
                h, w = self._detail_image.shape[:2]
                GL.glTexImage2D(
                    GL.GL_TEXTURE_2D,
                    0,
                    GL.GL_RGBA,
                    w,
                    h,
                    0,
                    GL.GL_RGBA,
                    GL.GL_UNSIGNED_BYTE,
                    self._detail_image,
                )
                min_filter = GL.GL_LINEAR
                try:
                    GL.glGenerateMipmap(GL.GL_TEXTURE_2D)
                    min_filter = GL.GL_LINEAR_MIPMAP_LINEAR
                except Exception:  # noqa: BLE001
                    logger.debug("glGenerateMipmap unavailable; detail uses linear filtering")
                GL.glTexParameteri(GL.GL_TEXTURE_2D, GL.GL_TEXTURE_MIN_FILTER, min_filter)
                GL.glTexParameteri(GL.GL_TEXTURE_2D, GL.GL_TEXTURE_MAG_FILTER, GL.GL_LINEAR)
                GL.glTexParameteri(GL.GL_TEXTURE_2D, GL.GL_TEXTURE_WRAP_S, GL.GL_CLAMP_TO_EDGE)
                GL.glTexParameteri(GL.GL_TEXTURE_2D, GL.GL_TEXTURE_WRAP_T, GL.GL_CLAMP_TO_EDGE)
                GL.glBindTexture(GL.GL_TEXTURE_2D, 0)
            self._detail_image = None
            self._need_detail = False
        if self._need_vbo:
            if not self._vbo.isCreated():
                self._vbo.create()
            self._vbo.bind()
            self._vbo.allocate(self._vertices, self._vertices.nbytes)
            self._vbo.release()
            self._need_vbo = False

    @classmethod
    def _program(cls, shading: bool):
        ctx = QtGui.QOpenGLContext.currentContext()
        key = (id(ctx), shading)
        if key in cls._programs:
            return cls._programs[key]
        fmt = ctx.format()
        core = fmt.version() >= ((3, 0) if ctx.isOpenGLES() else (3, 1))
        if core:
            header = "#version 300 es\n" if ctx.isOpenGLES() else "#version 140\n"
        else:
            header = ""
        if shading:
            vertex = _PBR_VERTEX.format(
                attr="in" if core else "attribute", vary_out="out" if core else "varying"
            )
            # gradients of the continuous coordinate, not of fract(): no
            # seam where the tile repeats (legacy GLSL: plain sampling)
            grad = (
                "textureGrad(u_detail, uv, dFdx(c) * scale, dFdy(c) * scale)"
                if core
                else "texture2D(u_detail, uv)"
            )
            fragment = _PBR_FRAGMENT.format(
                vary_in="in" if core else "varying",
                out_decl="out vec4 fragColor;" if core else "",
                texture="texture" if core else "texture2D",
                out="fragColor" if core else "gl_FragColor",
                grad=grad,
                inner=DETAIL_INNER,
                cell=DETAIL_CELL,
                fade_from=f"{DETAIL_FADE_FROM:.1f}",
            )
        elif core:
            vertex = _VERTEX.format(attr="in", vary_out="out")
            fragment = _FRAGMENT_CORE
        else:
            vertex = _VERTEX.format(attr="attribute", vary_out="varying")
            fragment = _FRAGMENT_LEGACY
        program = shaders.compileProgram(
            shaders.compileShader([header, vertex], GL.GL_VERTEX_SHADER),
            shaders.compileShader([header, fragment], GL.GL_FRAGMENT_SHADER),
        )
        GL.glBindAttribLocation(program, 0, "a_position")
        GL.glBindAttribLocation(program, 1, "a_texcoord")
        if shading:
            GL.glBindAttribLocation(program, 2, "a_normal")
            GL.glBindAttribLocation(program, 3, "a_material")
            GL.glBindAttribLocation(program, 4, "a_detail")
        GL.glLinkProgram(program)
        cls._programs[key] = program
        return program

    def _eye_direction(self, world: tuple[float, float, float]) -> np.ndarray:
        """A world (display space) direction in eye space: the view's own
        rotation, without this item's model transform."""
        m = np.array(self.view().viewMatrix().data(), dtype=np.float64).reshape(4, 4).T[:3, :3]
        d = m @ np.asarray(world, dtype=np.float64)
        return (d / max(np.linalg.norm(d), 1e-12)).astype(np.float32)

    def paint(self) -> None:
        self._upload()
        if self._texture is None or self._vertices.shape[0] == 0:
            return
        self.setupGLState()
        mvp = np.array(self.mvpMatrix().data(), dtype=np.float32)
        program = self._program(self.shading)
        stride = STRIDE * 4

        self._vbo.bind()
        GL.glVertexAttribPointer(0, 3, GL.GL_FLOAT, False, stride, None)
        GL.glVertexAttribPointer(1, 2, GL.GL_FLOAT, False, stride, GL.GLvoidp(3 * 4))
        attributes = [0, 1]
        if self.shading:
            GL.glVertexAttribPointer(2, 3, GL.GL_FLOAT, False, stride, GL.GLvoidp(5 * 4))
            GL.glVertexAttribPointer(3, 2, GL.GL_FLOAT, False, stride, GL.GLvoidp(8 * 4))
            GL.glVertexAttribPointer(4, 2, GL.GL_FLOAT, False, stride, GL.GLvoidp(10 * 4))
            attributes += [2, 3, 4]
        self._vbo.release()
        for a in attributes:
            GL.glEnableVertexAttribArray(a)
        detail = self.shading and self._detail_texture is not None and self._detail_cells > 0
        if detail:
            GL.glActiveTexture(GL.GL_TEXTURE1)
            GL.glBindTexture(GL.GL_TEXTURE_2D, self._detail_texture)
            GL.glActiveTexture(GL.GL_TEXTURE0)
        GL.glBindTexture(GL.GL_TEXTURE_2D, self._texture)
        with program:
            GL.glUniformMatrix4fv(GL.glGetUniformLocation(program, "u_mvp"), 1, False, mvp)
            if self.shading:
                modelview = self.modelViewMatrix()
                normal = np.array(modelview.normalMatrix().data(), dtype=np.float32)
                GL.glUniformMatrix4fv(
                    GL.glGetUniformLocation(program, "u_modelview"),
                    1,
                    False,
                    np.array(modelview.data(), dtype=np.float32),
                )
                GL.glUniformMatrix3fv(
                    GL.glGetUniformLocation(program, "u_normal"), 1, False, normal
                )
                GL.glUniform3fv(
                    GL.glGetUniformLocation(program, "u_up"),
                    1,
                    self._eye_direction((0.0, 0.0, 1.0)),
                )
                GL.glUniform3fv(
                    GL.glGetUniformLocation(program, "u_sun"), 1, self._eye_direction(SUN_DIRECTION)
                )
                GL.glUniform1f(
                    GL.glGetUniformLocation(program, "u_strength"), SHADING_GAIN * self.strength
                )
                GL.glUniform1i(GL.glGetUniformLocation(program, "u_texture"), 0)
                GL.glUniform1i(GL.glGetUniformLocation(program, "u_detail"), 1)
                GL.glUniform1f(
                    GL.glGetUniformLocation(program, "u_cells"),
                    float(self._detail_cells) if detail else 0.0,
                )
            GL.glDrawArrays(GL.GL_TRIANGLES, 0, self._vertices.shape[0])
        GL.glBindTexture(GL.GL_TEXTURE_2D, 0)
        if detail:
            GL.glActiveTexture(GL.GL_TEXTURE1)
            GL.glBindTexture(GL.GL_TEXTURE_2D, 0)
            GL.glActiveTexture(GL.GL_TEXTURE0)
        for a in attributes:
            GL.glDisableVertexAttribArray(a)
