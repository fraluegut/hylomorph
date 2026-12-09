"""Drawing studio: a technical drawing of the model from any camera, in
layers that can be shown, faded or hidden one by one.

The model is seen from a camera: orthographic (an elevation: parallel
lines stay parallel) or in perspective (with a vanishing point), square
to the façade or from the viewport's own view. One ray per pixel gives
what an elevation drawn by hand needs: the depth, the surface's normal,
its colour (from the texture) and its point in space.

Layers:

- **Structure**: the lines that build the object, long and steady
  (jambs, frames, cornices, the curve of an arch), drawn as clean
  polylines that also export as vectors (SVG, DXF).
- **Ornament**: the short and winding lines of the relief (carvings,
  mouldings' small turns, hardware), from the same depth.
- **Surface lines**: what the photo shows without depth (joints, grain,
  lettering), drawn by a network trained to draw as a person would.
- **Shadows**: cast shadows of a light from any direction, traced in 3D
  (exact in perspective too), and a wash on the faces turned from it.
- **Photo**: the model's texture.

`render` does the expensive part once; `light` recomputes the shadows
for another light; `compose` mixes the layers with their opacities (fast
enough to follow a slider).
"""

from __future__ import annotations

import itertools
import json
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

from hylomorph.engines.cancel import CancelToken, check

#: The classic light of architectural drawings: along a cube's diagonal,
#: from the upper left and in front (shadows as long as their depth).
DEFAULT_LIGHT_ANGLE = 135.0  # in the picture: 0 = from the right, 90 = from above
DEFAULT_LIGHT_ELEVATION = float(np.degrees(np.arcsin(1 / np.sqrt(3))))  # 35.26° out of the picture
#: Run of a line (between sharp turns) that makes it structure: this share
#: of the drawing's longer side, and at least STRUCTURE_MIN_PX.
STRUCTURE_SHARE = 0.04
STRUCTURE_MIN_PX = 40
#: A turn sharper than this splits a line into runs.
CORNER_DEGREES = 50.0
#: Polylines follow the pixels to within this many pixels (the outline,
#: the frayed edge of what was built, more loosely).
SIMPLIFY_PX = 1.2
OUTLINE_SIMPLIFY_PX = 3.0
#: The outline is smoothed over fraying this wide (pixels at 2000 px).
OUTLINE_SMOOTH_PX = 9
#: Runs of structure within this many degrees of vertical or horizontal
#: are made exactly so (as drawn with a set square).
SNAP_DEGREES = 4.0
#: Tones of the wash (1 = paper).
CAST_TONE = 0.62
TURNED_TONE = 0.82
#: The wash's normals are averaged over this share of the longer side:
#: a photogrammetric surface's small bumps are noise, the cast shadows
#: carry the relief.
WASH_SMOOTH_SHARE = 0.003
#: Bounding box of the model from these percentiles (stray triangles).
FRAME_PERCENTILE = 0.5
MARGIN = 0.04
INK = (24, 24, 24)
ORNAMENT_INK = (92, 62, 40)  # sepia, as ornament is often drawn in a second hand
PAPER = (250, 248, 242)
LINE_LAYERS = ("structure", "outline", "ornament", "surface", "shapes", "shapes_ornament")


# ----------------------------------------------------------------- camera


@dataclass
class DrawingCamera:
    """Rows right, up, toward the viewer (model coordinates); `centre`:
    for an orthographic camera the point at the middle of the image, for
    a perspective one the eye. `scale`: model units per pixel
    (orthographic) or the focal length in pixels (perspective)."""

    rows: np.ndarray
    centre: np.ndarray
    projection: str  # "orthographic" | "perspective"
    width: int
    height: int
    scale: float
    #: Depth beyond which nothing is (orthographic rays start there).
    near: float = 0.0
    #: Perspective: where the optical axis (the vanishing point of lines
    #: going away) falls, in pixels from the image's middle (a shifted
    #: lens: verticals stay vertical).
    shift: tuple = (0.0, 0.0)

    @property
    def perspective(self) -> bool:
        return self.projection == "perspective"

    def rays(self, r0: int, r1: int, step: int = 1) -> tuple[np.ndarray, np.ndarray]:
        """Origins and unit directions (n, 3) of the pixels of rows r0..r1."""
        right, up, toward = self.rows
        xs = np.arange(0, self.width, step) + 0.5 * step - self.width / 2
        ys = np.arange(r0, r1, step) + 0.5 * step - self.height / 2
        if self.perspective:
            xs, ys = xs - self.shift[0], ys - self.shift[1]
        gx, gy = np.meshgrid(xs, ys)
        gx, gy = gx.ravel()[:, None], gy.ravel()[:, None]
        if self.perspective:
            d = -toward * self.scale + right * gx - up * gy
            d /= np.linalg.norm(d, axis=1, keepdims=True)
            return np.broadcast_to(self.centre, d.shape).copy(), d
        o = self.centre + (right * gx - up * gy) * self.scale + toward * self.near
        return o, np.broadcast_to(-toward, o.shape).copy()

    def to_json(self) -> dict:
        return {
            "rows": self.rows.tolist(),
            "centre": self.centre.tolist(),
            "projection": self.projection,
            "width": self.width,
            "height": self.height,
            "scale": self.scale,
            "near": self.near,
            "shift": list(self.shift),
        }

    @classmethod
    def from_json(cls, d: dict) -> DrawingCamera:
        return cls(
            np.asarray(d["rows"], float),
            np.asarray(d["centre"], float),
            d["projection"],
            int(d["width"]),
            int(d["height"]),
            float(d["scale"]),
            float(d.get("near", 0.0)),
            tuple(d.get("shift", (0.0, 0.0))),
        )

    def vanishing_point(self) -> tuple[float, float] | None:
        """Pixel where lines along the view meet (perspective only)."""
        if not self.perspective:
            return None
        return self.width / 2 + self.shift[0], self.height / 2 + self.shift[1]


def upright_rows(toward: np.ndarray, up_hint: np.ndarray) -> np.ndarray:
    """Rows right, up, toward with `toward` exact and up as close to
    `up_hint` as it can be."""
    toward = np.asarray(toward, float) / np.linalg.norm(toward)
    up = np.asarray(up_hint, float) - (np.asarray(up_hint, float) @ toward) * toward
    if np.linalg.norm(up) < 1e-6:  # looking straight down or up
        up = (
            np.cross(toward, [1.0, 0.0, 0.0])
            if abs(toward[0]) < 0.9
            else np.cross(toward, [0.0, 1.0, 0.0])
        )
    up /= np.linalg.norm(up)
    return np.array([np.cross(up, toward), up, toward])


def facade_rows(
    vertices: np.ndarray,
    faces: np.ndarray,
    toward_hint: np.ndarray,
    up_hint: np.ndarray,
    within_degrees: float = 25.0,
) -> np.ndarray:
    """The camera square to the façade seen from `toward_hint`: toward =
    the area-weighted mean normal of the faces turned to the viewer, refined
    on those within `within_degrees` of it (the main plane, not the
    reveals); up as `up_hint` (vertical lines stay vertical)."""
    a = vertices[faces[:, 1]] - vertices[faces[:, 0]]
    b = vertices[faces[:, 2]] - vertices[faces[:, 0]]
    n = np.cross(a, b)  # length = 2 x area
    hint = np.asarray(toward_hint, float) / np.linalg.norm(toward_hint)
    n = np.where((n @ hint < 0)[:, None], -n, n)  # winding is not to be trusted
    unit = n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-20)
    toward = hint
    for limit in (60.0, within_degrees, within_degrees):
        near = unit @ toward > np.cos(np.radians(limit))
        if near.sum() < 3:
            break
        mean = n[near].sum(axis=0)
        toward = mean / np.linalg.norm(mean)
    # A façade is vertical: when the hint's up is near the plane, keep it exactly so.
    up = np.asarray(up_hint, float) / np.linalg.norm(up_hint)
    if abs(toward @ up) < np.sin(np.radians(12)):
        toward = toward - (toward @ up) * up
        toward /= np.linalg.norm(toward)
    return upright_rows(toward, up)


def frame_camera(
    vertices: np.ndarray,
    rows: np.ndarray,
    projection: str = "orthographic",
    long_side: int = 2400,
    fov_degrees: float = 40.0,
    eye: np.ndarray | None = None,
    vanishing: tuple[float, float] = (0.0, 0.0),
) -> DrawingCamera:
    """A camera with these rows that shows the whole model (its middle
    99%), long_side pixels on its longer side. Perspective: from `eye`
    if given (the viewport's), else as far back as the field of view
    needs, its vanishing point at the middle."""
    rows = np.asarray(rows, float)
    v = vertices @ rows.T  # right, up, toward
    lo = np.percentile(v, FRAME_PERCENTILE, axis=0)
    hi = np.percentile(v, 100 - FRAME_PERCENTILE, axis=0)
    span = np.maximum(hi - lo, 1e-9)
    span_xy = span[:2] * (1 + 2 * MARGIN)
    if span_xy[0] >= span_xy[1]:
        width, height = long_side, max(16, round(long_side * span_xy[1] / span_xy[0]))
    else:
        width, height = max(16, round(long_side * span_xy[0] / span_xy[1])), long_side
    mid = (lo + hi) / 2
    if projection != "perspective":
        scale = max(span_xy[0] / width, span_xy[1] / height)
        centre = rows.T @ np.array([mid[0], mid[1], mid[2]])
        return DrawingCamera(
            rows, centre, "orthographic", width, height, scale, near=float(hi[2] - mid[2]) + span[2]
        )
    if eye is None:
        # back far enough that the front plane spans the field of view;
        # `vanishing` moves the eye across the façade (-1..1 of its half
        # width and height): where lines going away meet
        half = np.radians(fov_degrees) / 2
        distance = max(span[0], span[1]) * (1 + 2 * MARGIN) / 2 / np.tan(half)
        vx, vy = vanishing
        eye = rows.T @ np.array(
            [mid[0] + vx * span[0] / 2, mid[1] + vy * span[1] / 2, hi[2] + distance]
        )
    return _fit_perspective(vertices, rows, np.asarray(eye, float), long_side)


def _fit_perspective(
    vertices: np.ndarray, rows: np.ndarray, eye: np.ndarray, long_side: int
) -> DrawingCamera:
    """The perspective camera from `eye` along `rows` whose picture holds
    the model (its middle 99%), the lens shifted to frame it."""
    rel = (vertices - eye) @ rows.T
    front = -rel[:, 2] > 1e-6
    if front.sum() < 3:
        raise ValueError("The model is behind the camera")
    sx = rel[front, 0] / -rel[front, 2]
    sy = rel[front, 1] / -rel[front, 2]
    lo_x, hi_x = np.percentile(sx, [FRAME_PERCENTILE, 100 - FRAME_PERCENTILE])
    lo_y, hi_y = np.percentile(sy, [FRAME_PERCENTILE, 100 - FRAME_PERCENTILE])
    pad_x, pad_y = (hi_x - lo_x) * MARGIN, (hi_y - lo_y) * MARGIN
    lo_x, hi_x, lo_y, hi_y = lo_x - pad_x, hi_x + pad_x, lo_y - pad_y, hi_y + pad_y
    tx, ty = hi_x - lo_x, hi_y - lo_y
    if tx >= ty:
        width, height = long_side, max(16, round(long_side * ty / tx))
    else:
        width, height = max(16, round(long_side * tx / ty)), long_side
    focal = min(width / tx, height / ty)
    # image x = width/2 + shift_x + focal * sx; the frame's middle at (lo+hi)/2
    shift = (-focal * (lo_x + hi_x) / 2, focal * (lo_y + hi_y) / 2)
    return DrawingCamera(rows, eye, "perspective", width, height, focal, shift=shift)


# ------------------------------------------------------------------ model


@dataclass
class Model:
    vertices: np.ndarray  # (n, 3) float64
    faces: np.ndarray  # (m, 3) int64
    uvs: np.ndarray | None = None  # (m, 3, 2), v up
    face_page: np.ndarray | None = None
    pages: list = field(default_factory=list)  # (h, w, 3) uint8 each
    colours: np.ndarray | None = None  # (n, 3) uint8, without a texture

    def vertex_normals(self) -> np.ndarray:
        v, f = self.vertices, self.faces
        face_n = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
        out = np.zeros_like(v)
        for k in range(3):
            np.add.at(out, f[:, k], face_n)
        return out / np.maximum(np.linalg.norm(out, axis=1, keepdims=True), 1e-20)


def load_model(texture_dir: Path | None = None, mesh_path: Path | None = None) -> Model:
    """The textured model (viewport.npz and texture*.png), else the mesh
    with its vertex colours."""
    from PIL import Image

    if texture_dir is not None and (Path(texture_dir) / "viewport.npz").is_file():
        data = np.load(Path(texture_dir) / "viewport.npz")
        files = sorted(
            Path(texture_dir).glob("texture*.png"),
            key=lambda p: 0 if p.stem == "texture" else int(p.stem.split("_")[-1]),
        )
        pages = [np.asarray(Image.open(p).convert("RGB")) for p in files]
        return Model(
            np.asarray(data["vertices"], np.float64),
            np.asarray(data["faces"], np.int64),
            np.asarray(data["uvs"], np.float32),
            np.asarray(data["face_page"], np.int64) if "face_page" in data.files else None,
            pages,
        )
    if mesh_path is None or not Path(mesh_path).is_file():
        raise ValueError("Build a model first (Build Model, and Build Texture for its colours)")
    import open3d as o3d

    mesh = o3d.io.read_triangle_mesh(str(mesh_path))
    colours = (
        (np.asarray(mesh.vertex_colors) * 255).astype(np.uint8)
        if mesh.has_vertex_colors()
        else None
    )
    return Model(
        np.asarray(mesh.vertices, np.float64), np.asarray(mesh.triangles, np.int64), colours=colours
    )


# ----------------------------------------------------------------- render


@dataclass
class Render:
    camera: DrawingCamera
    valid: np.ndarray  # (h, w) bool
    depth: np.ndarray  # (h, w) toward the viewer, model units (NaN where none)
    field: np.ndarray  # (h, w) depth in pixels' worth (higher = nearer); NaN where none
    normal: np.ndarray  # (h, w, 3) view coordinates, facing the viewer
    point: np.ndarray  # (h, w, 3) model coordinates
    colour: np.ndarray  # (h, w, 3) uint8
    pixel: np.ndarray  # (h, w) model units per pixel there
    #: Pixels whose face had no photo to colour it (filled from around).
    untextured: np.ndarray | None = None


def _scene(model: Model):
    import open3d as o3d

    centre = model.vertices.mean(axis=0)
    scene = o3d.t.geometry.RaycastingScene()
    scene.add_triangles(
        o3d.core.Tensor((model.vertices - centre).astype(np.float32)),
        o3d.core.Tensor(model.faces.astype(np.uint32)),
    )
    return scene, centre


def render(model: Model, camera: DrawingCamera, cancel_token: CancelToken | None = None) -> Render:
    """One ray per pixel: depth, normal, point and colour."""
    import open3d as o3d

    scene, centre = _scene(model)
    vn = model.vertex_normals()
    h, w = camera.height, camera.width
    depth = np.full((h, w), np.nan)
    normal = np.zeros((h, w, 3), np.float32)
    normal[..., 2] = 1
    point = np.full((h, w, 3), np.nan)
    colour = np.full((h, w, 3), 255, np.uint8)
    bare = np.zeros((h, w), bool)
    # Faces texturing found no photo for have all three corners on one texel.
    no_photo = None
    if model.uvs is not None:
        no_photo = np.abs(model.uvs - model.uvs[:, :1]).max(axis=(1, 2)) < 1e-7
    rows_per = max(1, 2_000_000 // w)
    for r0 in range(0, h, rows_per):
        check(cancel_token)
        r1 = min(h, r0 + rows_per)
        o, d = camera.rays(r0, r1)
        rays = np.concatenate([o - centre, d], axis=1).astype(np.float32)
        hit = scene.cast_rays(o3d.core.Tensor(rays))
        t = hit["t_hit"].numpy().astype(np.float64)
        ok = np.isfinite(t)
        ids = np.where(ok, hit["primitive_ids"].numpy().astype(np.int64), 0)
        uv = hit["primitive_uvs"].numpy().astype(np.float64)
        p = o + d * np.where(ok, t, 0)[:, None]
        tri = model.faces[ids]
        b = np.stack([1 - uv[:, 0] - uv[:, 1], uv[:, 0], uv[:, 1]], axis=1)
        n = (vn[tri] * b[..., None]).sum(axis=1)
        n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
        n = np.where(((n * d).sum(axis=1) > 0)[:, None], -n, n)  # facing the viewer
        nv = n @ camera.rows.T
        nv[~ok] = (0, 0, 1)
        c = np.full((len(t), 3), 255, np.uint8)
        if model.uvs is not None and model.pages:
            tex = (model.uvs[ids] * b[..., None]).sum(axis=1)
            page = (
                model.face_page[ids]
                if model.face_page is not None
                else np.zeros(len(ids), np.int64)
            )
            for k, img in enumerate(model.pages):
                sel = ok & (page == k)
                if sel.any():
                    ph, pw = img.shape[:2]
                    x = np.clip((tex[sel, 0] * pw).astype(np.int64), 0, pw - 1)
                    y = np.clip(((1 - tex[sel, 1]) * ph).astype(np.int64), 0, ph - 1)
                    c[sel] = img[y, x]
        elif model.colours is not None:
            c[ok] = (model.colours[tri[ok]] * b[ok, :, None]).sum(axis=1).astype(np.uint8)
        rr = slice(r0, r1)
        z = (p - camera.centre) @ camera.rows[2]
        depth[rr] = np.where(ok, z, np.nan).reshape(r1 - r0, w)
        normal[rr] = nv.reshape(r1 - r0, w, 3)
        point[rr] = np.where(ok[:, None], p, np.nan).reshape(r1 - r0, w, 3)
        colour[rr] = c.reshape(r1 - r0, w, 3)
        if no_photo is not None:
            bare[rr] = (ok & no_photo[ids]).reshape(r1 - r0, w)
    valid = np.isfinite(depth)
    if camera.perspective:
        dist = np.where(valid, -depth, np.nan)  # along the optical axis
        pixel = dist / camera.scale
        field_ = -camera.scale * np.log(np.maximum(dist, 1e-9))
    else:
        pixel = np.full((h, w), camera.scale)
        field_ = depth / camera.scale
    out = Render(
        camera,
        valid,
        depth.astype(np.float32),
        field_.astype(np.float32),
        normal,
        point,
        colour,
        pixel.astype(np.float32),
        bare,
    )
    return close_holes(out)


def close_holes(r: Render) -> Render:
    """Holes of the model enclosed by its surface (shiny or dark parts
    photogrammetry missed) get the surface around them: depth, normal,
    point and colour, so they are drawn, lit and shaded as surface."""
    import cv2

    from hylomorph.reconstruction import drawing

    cam = r.camera
    filled, normal = drawing.fill_small_holes(
        r.field,
        r.normal,
        max_px=int(drawing.MAX_HOLE_PX * (max(cam.width, cam.height) / 2000) ** 2),
    )
    new = np.isfinite(filled) & ~r.valid
    if not new.any():
        return r
    ys, xs = np.nonzero(new)
    gx = xs + 0.5 - cam.width / 2
    gy = ys + 0.5 - cam.height / 2
    if cam.perspective:
        gx, gy = gx - cam.shift[0], gy - cam.shift[1]
    right, up, toward = cam.rows
    f = filled[new].astype(np.float64)
    if cam.perspective:
        dist = np.exp(-f / cam.scale)
        p = (
            cam.centre
            + (-toward[None] * cam.scale + right[None] * gx[:, None] - up[None] * gy[:, None])
            * (dist / cam.scale)[:, None]
        )
        depth = -dist
        pixel = dist / cam.scale
    else:
        depth = f * cam.scale
        p = (
            cam.centre
            + (right[None] * gx[:, None] - up[None] * gy[:, None]) * cam.scale
            + toward[None] * depth[:, None]
        )
        pixel = np.full(len(f), cam.scale)
    r.depth[new] = depth
    r.field[new] = f
    r.point[new] = p
    r.pixel[new] = pixel
    r.normal = normal
    mask = new.astype(np.uint8) * 255
    if r.untextured is not None:
        mask |= r.untextured.astype(np.uint8) * 255
    r.colour = cv2.inpaint(r.colour, mask, 5, cv2.INPAINT_TELEA)
    r.valid = r.valid | new
    return r


# ------------------------------------------------------------------ light


def light_direction(camera: DrawingCamera, angle: float, elevation: float) -> np.ndarray:
    """Unit vector toward the light (model coordinates): `angle` where it
    comes from in the picture (0 right, 90 above, 135 upper left),
    `elevation` how far out of the picture plane toward the viewer."""
    a, e = np.radians(angle), np.radians(elevation)
    view = np.array([np.cos(e) * np.cos(a), np.cos(e) * np.sin(a), np.sin(e)])
    return camera.rows.T @ view


def light(
    model: Model,
    r: Render,
    angle: float = DEFAULT_LIGHT_ANGLE,
    elevation: float = DEFAULT_LIGHT_ELEVATION,
    step: int = 1,
    scene=None,
) -> tuple[np.ndarray, np.ndarray]:
    """(cast shadow (h, w) bool, wash (h, w) 0–1 darkness) of a light
    from this direction. `step` > 1 traces every step-th pixel (a quick
    preview while the light moves), the result at full size."""
    import cv2
    import open3d as o3d

    if scene is None:
        scene = _scene(model)
    scene, centre = scene
    to_light = light_direction(r.camera, angle, elevation)
    h, w = r.valid.shape
    sub = (slice(None, None, step), slice(None, None, step))
    valid = r.valid[sub]
    pts = r.point[sub][valid]
    nv = r.normal[sub][valid].astype(np.float64)
    n_model = nv @ r.camera.rows
    eps = (r.pixel[sub][valid] * 1.5)[:, None]
    origin = pts - centre + n_model * eps + to_light * eps
    rays = np.concatenate([origin, np.broadcast_to(to_light, origin.shape)], axis=1).astype(
        np.float32
    )
    cast_small = np.zeros(valid.shape, bool)
    if len(rays):
        cast_small[valid] = scene.test_occlusions(o3d.core.Tensor(rays)).numpy().astype(bool)
    from hylomorph.reconstruction import drawing

    sigma = max(1.0, WASH_SMOOTH_SHARE * max(h, w) / step)
    smooth = drawing.smooth_normals(r.normal[sub].astype(np.float32), valid, sigma)
    facing = np.zeros(valid.shape, np.float32)
    facing[valid] = (smooth[valid].astype(np.float64) @ r.camera.rows) @ to_light
    if step > 1:
        cast = cv2.resize(cast_small.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST) > 0
        facing = cv2.resize(facing, (w, h), interpolation=cv2.INTER_LINEAR)
    else:
        cast = cast_small
    cast &= r.valid
    # specks of light or shadow: rays through the model's small holes
    from hylomorph.reconstruction import drawing as _drawing

    cast = _drawing.clean_shadow(
        cast, max(16, int(_drawing.MIN_SHADOW_PX * (max(h, w) / 2000) ** 2))
    )
    front = max(
        float(np.array([0, 0, 1.0]) @ (r.camera.rows @ to_light)), 0.2
    )  # a face toward the viewer
    lit = np.clip(facing / front, 0.0, 1.0)
    tone = TURNED_TONE + (1 - TURNED_TONE) * lit
    tone = np.where(cast, np.minimum(tone, CAST_TONE), tone)
    darkness = np.where(r.valid, 1 - tone, 0.0).astype(np.float32)
    return cast, darkness


# ------------------------------------------------------------------ lines


def thin(mask: np.ndarray) -> np.ndarray:
    """Zhang-Suen thinning: lines one pixel wide, 8-connected."""
    img = np.pad(mask.astype(bool), 1)
    while True:
        changed = False
        for first in (True, False):
            p = img
            n = [
                np.roll(np.roll(p, -dy, 0), -dx, 1)
                for dy, dx in ((-1, 0), (-1, 1), (0, 1), (1, 1), (1, 0), (1, -1), (0, -1), (-1, -1))
            ]  # P2..P9
            count = sum(x.astype(np.uint8) for x in n)
            seq = n + [n[0]]
            trans = sum((~seq[k] & seq[k + 1]).astype(np.uint8) for k in range(8))
            if first:
                c = ~(n[0] & n[2] & n[4]) & ~(n[2] & n[4] & n[6])
            else:
                c = ~(n[0] & n[2] & n[6]) & ~(n[0] & n[4] & n[6])
            remove = p & (count >= 2) & (count <= 6) & (trans == 1) & c
            if remove.any():
                img = img & ~remove
                changed = True
        if not changed:
            return img[1:-1, 1:-1]


def trace_paths(mask: np.ndarray) -> list[np.ndarray]:
    """One-pixel lines -> paths of (x, y) pixels, from end to end or
    junction to junction (a loop is one closed path)."""
    thin_ = thin(mask)
    ys, xs = np.nonzero(thin_)
    if len(xs) == 0:
        return []
    h, w = thin_.shape
    index = -np.ones((h + 2, w + 2), np.int64)
    index[ys + 1, xs + 1] = np.arange(len(xs))
    offsets = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]
    neigh = np.stack([index[ys + 1 + dy, xs + 1 + dx] for dy, dx in offsets], axis=1)
    degree = (neigh >= 0).sum(axis=1)
    visited_edge = set()
    paths = []

    def walk(start: int, nxt: int) -> list[int]:
        path = [start, nxt]
        visited_edge.add((min(start, nxt), max(start, nxt)))
        prev, cur = start, nxt
        while degree[cur] == 2:
            a, b = neigh[cur][neigh[cur] >= 0]
            step = b if a == prev else a
            key = (min(cur, step), max(cur, step))
            if key in visited_edge:
                break
            visited_edge.add(key)
            path.append(step)
            prev, cur = cur, step
        return path

    nodes = np.flatnonzero(degree != 2)
    for s in nodes:
        for nb in neigh[s][neigh[s] >= 0]:
            if (min(s, nb), max(s, nb)) not in visited_edge:
                paths.append(walk(int(s), int(nb)))
    # loops: only degree-2 pixels left
    for s in np.flatnonzero(degree == 2):
        nb = neigh[s][neigh[s] >= 0][0]
        if (min(s, nb), max(s, nb)) not in visited_edge:
            paths.append(walk(int(s), int(nb)))
    return [np.stack([xs[p], ys[p]], axis=1) for p in paths if len(p) >= 2]


def _runs(poly: np.ndarray) -> list[np.ndarray]:
    """A simplified polyline cut where it turns sharper than CORNER_DEGREES."""
    if len(poly) < 3:
        return [poly]
    d = np.diff(poly, axis=0).astype(np.float64)
    d /= np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-9)
    turn = np.degrees(np.arccos(np.clip((d[:-1] * d[1:]).sum(axis=1), -1, 1)))
    cuts = np.flatnonzero(turn > CORNER_DEGREES) + 1
    out, start = [], 0
    for c in cuts:
        out.append(poly[start : c + 1])
        start = c
    out.append(poly[start:])
    return out


def snap(run: np.ndarray, degrees: float = SNAP_DEGREES) -> np.ndarray:
    """A straight run within `degrees` of vertical or horizontal, made
    exactly so (through its mean); others unchanged."""
    if len(run) < 2:
        return run
    a, b = run[0].astype(np.float64), run[-1].astype(np.float64)
    d = b - a
    length = np.linalg.norm(d)
    if length < 1e-9:
        return run
    # straight: every vertex within 2 px of the chord
    rel = run - a
    off = np.abs(d[0] * rel[:, 1] - d[1] * rel[:, 0]) / length
    if off.max() > 2.0:
        return run
    angle = np.degrees(np.arctan2(abs(d[1]), abs(d[0])))
    out = np.array([a, b])
    if angle <= degrees:
        out[:, 1] = run[:, 1].mean()
    elif angle >= 90 - degrees:
        out[:, 0] = run[:, 0].mean()
    else:
        return np.array([a, b])
    return out


def classify_lines(
    mask: np.ndarray, min_run_px: float
) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """Polylines of a line mask split into structure (runs at least
    min_run_px long between sharp turns) and ornament (the rest)."""
    import cv2

    structure, ornament = [], []
    for path in trace_paths(mask):
        poly = cv2.approxPolyDP(
            path.reshape(-1, 1, 2).astype(np.int32), SIMPLIFY_PX, False
        ).reshape(-1, 2)
        for run in _runs(poly):
            length = float(np.linalg.norm(np.diff(run, axis=0), axis=1).sum())
            if length >= min_run_px:
                structure.append(snap(run))
            else:
                ornament.append(run)
    return structure, ornament


def silhouette(valid: np.ndarray) -> list[np.ndarray]:
    """Closed outlines of what was built: the edge smoothed over its
    fraying (opened and closed by OUTLINE_SMOOTH_PX), simplified."""
    import cv2

    k = OUTLINE_SMOOTH_PX * max(valid.shape) // 2000 * 2 + 1
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    m = cv2.morphologyEx(valid.astype(np.uint8), cv2.MORPH_CLOSE, kernel)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, kernel)
    m = (cv2.GaussianBlur(m.astype(np.float32), (0, 0), k / 4) > 0.5).astype(np.uint8)
    contours, _ = cv2.findContours(m, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
    min_len = STRUCTURE_MIN_PX * max(valid.shape) / 2000
    out = []
    for c in contours:
        if cv2.arcLength(c, True) < min_len:
            continue
        p = cv2.approxPolyDP(c, OUTLINE_SIMPLIFY_PX, True).reshape(-1, 2)
        out.append(np.vstack([p, p[:1]]))
    return out


def draw_polylines(shape: tuple[int, int], polylines: list[np.ndarray], width: int) -> np.ndarray:
    """Antialiased ink (h, w) 0–1 of polylines."""
    import cv2

    canvas = np.zeros(shape, np.uint8)
    pts = [p.reshape(-1, 1, 2).astype(np.int32) for p in polylines if len(p) >= 2]
    if pts:
        cv2.polylines(canvas, pts, False, 255, max(1, int(width)), cv2.LINE_AA)
    return canvas.astype(np.float32) / 255.0


# ----------------------------------------------------------------- drawing


@dataclass
class StudioSettings:
    view: str = "Front"  # "Front" (square to the façade) | "Current"
    projection: str = "orthographic"  # | "perspective"
    fov: float = 40.0  # perspective: wider = stronger vanishing
    #: Perspective: where the vanishing point falls on the façade
    #: (-1..1 of its half width and height; 0, 0 = the middle).
    vanishing: tuple = (0.0, 0.0)
    long_side: int = 2400
    surface_lines: bool = True
    detail: str = "Medium"
    structure_px: int = 3
    ornament_px: int = 1
    #: Recognise the parts (columns, mouldings, doors, signs…) with the AI.
    elements: bool = True


@dataclass
class Layers:
    """Everything the studio mixes, at the drawing's size."""

    render: Render
    structure: list  # polylines (x, y pixels)
    ornament: list
    outline: list
    surface: np.ndarray | None  # (h, w) ink 0–1
    settings: StudioSettings
    elements: object = None  # hylomorph.reconstruction.parts.Elements
    #: Closed shapes (hylomorph.reconstruction.shapes.Shape), once found.
    shapes: list | None = None
    #: Stratigraphic units and their relations
    #: (hylomorph.reconstruction.stratigraphy.Stratigraphy), once grouped.
    strat: object = None

    def shape_visibility(self, opacity: dict) -> dict[int, float]:
        """Opacity of each shape: its name's (or kind's) times its
        parent's (a hidden door takes its knob with it)."""
        if not self.shapes:
            return {}
        by_id = {s.id: s for s in self.shapes}
        out: dict[int, float] = {}

        def vis(s) -> float:
            if s.id not in out:
                own = opacity.get(s.name, opacity.get(s.kind, 1.0))
                out[s.id] = own * (vis(by_id[s.parent]) if s.parent >= 0 else 1.0)
            return out[s.id]

        for s in self.shapes:
            vis(s)
        return out

    def shape_weight(self, opacity: dict) -> np.ndarray | None:
        """(h, w) opacity of the shape owning each pixel (1 where none)."""
        if not self.shapes or not opacity:
            return None
        if getattr(self, "_owner", None) is None:
            from hylomorph.reconstruction import shapes as shapes_

            self._owner = shapes_.owner_map(self.shapes, self.render.valid.shape)
        visibility = self.shape_visibility(opacity)
        table = np.ones(max(visibility) + 2, np.float32)
        for k, v in visibility.items():
            table[k] = v
        return table[np.where(self._owner >= 0, self._owner, len(table) - 1)]

    def set_shapes(self, shapes: list | None) -> None:
        self.shapes = shapes
        self.strat = None
        self._owner = None

    def outline_shown(self, opacity: dict) -> None:
        """The outline of what is shown: parts hidden in `opacity` (0)
        leave it, as if they were not built."""
        if not hasattr(self, "_full_outline"):
            self._full_outline = self.outline
        if (self.elements is None and not self.shapes) or not opacity or min(opacity.values()) > 0:
            self.outline = self._full_outline
            return
        shown = self.render.valid.copy()
        if self.elements is not None:
            shown &= self.elements.weight(opacity) > 0
        sw = self.shape_weight(opacity)
        if sw is not None:
            shown &= sw > 0
        self.outline = silhouette(shown)

    def ink(self, name: str, width: int | None = None, look: Look | None = None) -> np.ndarray:
        h, w = self.render.valid.shape
        if name in ("shapes", "shapes_ornament"):
            canvas = np.zeros((h, w), np.float32)
            if not self.shapes:
                return canvas
            visibility = self.shape_visibility(look.elements if look is not None else {})
            ornament = name == "shapes_ornament"
            for s in sorted(self.shapes, key=lambda s: s.area):  # outer ones drawn last, heavier
                if (s.kind == "ornament") != ornament or visibility.get(s.id, 1.0) <= 0:
                    continue
                px = (
                    self.settings.structure_px
                    if s.parent < 0
                    else max(1, self.settings.ornament_px + 1)
                )
                one = draw_polylines((h, w), [np.vstack([s.polygon, s.polygon[:1]])], px)
                canvas = np.maximum(canvas, one * visibility.get(s.id, 1.0))
            return canvas
        if name == "surface":
            return self.surface if self.surface is not None else np.zeros((h, w), np.float32)
        lines = {"structure": self.structure, "outline": self.outline, "ornament": self.ornament}[
            name
        ]
        default = self.settings.ornament_px if name == "ornament" else self.settings.structure_px
        return draw_polylines((h, w), lines, width or default)


def build_layers(
    model: Model,
    camera: DrawingCamera,
    settings: StudioSettings,
    progress: Callable[[str], None] | None = None,
    cancel_token: CancelToken | None = None,
) -> Layers:
    """Render the model and find its lines, split into layers."""
    from hylomorph.reconstruction import drawing

    say = progress or (lambda _m: None)
    say(f"Seeing the model: {camera.width:,} × {camera.height:,} rays ({camera.projection})…")
    r = render(model, camera, cancel_token)
    if not r.valid.any():
        raise ValueError("The camera sees nothing of the model")
    check(cancel_token)
    say("Lines of the depth: outline, steps and creases…")
    depth_px, normal = drawing.fill_small_holes(r.field, r.normal.copy())
    found = drawing.depth_lines(depth_px, 1.0, normal)
    surface = None
    if settings.surface_lines:
        from hylomorph import ai

        if ai.is_available():
            say(f"Lines of the surface from the photo ({settings.detail.lower()} detail)…")
            rgba = np.dstack([r.colour, np.where(r.valid, 255, 0).astype(np.uint8)])
            surface = drawing.surface_ink(rgba, settings.detail)
            found["creases"] = drawing.confirm(found["creases"], surface > 0.3, short_only=False)
            found["steps"] = drawing.confirm(found["steps"], surface > 0.3, short_only=True)
    check(cancel_token)
    say("Structure and ornament…")
    h, w = r.valid.shape
    min_run = max(STRUCTURE_MIN_PX, STRUCTURE_SHARE * max(h, w))
    structure, ornament = classify_lines(found["steps"] | found["creases"], min_run)
    outline = silhouette(r.valid)
    found_elements = None
    if settings.elements:
        from hylomorph import ai

        if ai.is_available():
            from hylomorph.reconstruction import parts as elements_

            found_elements = elements_.find_elements(
                r.colour, r.valid, r.normal, r.field, say, cancel_token
            )
            structure, ornament = _by_element(structure, ornament, found_elements)
    return Layers(r, structure, ornament, outline, surface, settings, found_elements)


def _by_element(structure: list, ornament: list, found) -> tuple[list, list]:
    """A structure run that lies mostly on an ornament (a moulding, carved
    work) is ornament."""
    orn = found.kind_mask("ornament")
    if not orn.any():
        return structure, ornament
    h, w = orn.shape
    keep = []
    for run in structure:
        dense = _densify(run)
        xs = np.clip(dense[:, 0], 0, w - 1)
        ys = np.clip(dense[:, 1], 0, h - 1)
        (ornament if orn[ys, xs].mean() > 0.5 else keep).append(run)
    return keep, ornament


def _densify(poly: np.ndarray) -> np.ndarray:
    pts = [poly[0]]
    for a, b in itertools.pairwise(poly):
        n = max(1, int(np.abs(b - a).max()))
        t = np.arange(1, n + 1)[:, None] / n
        pts.extend(np.rint(a + (b - a) * t).astype(np.int64))
    return np.asarray(pts, np.int64)


@dataclass
class Look:
    """How the layers are mixed: opacity 0–1 of each (0 = hidden)."""

    photo: float = 0.0
    shadows: float = 1.0
    outline: float = 1.0
    structure: float = 1.0
    ornament: float = 1.0
    surface: float = 0.6
    shapes: float = 1.0
    sepia_ornament: bool = True
    #: Stratigraphic units: washed by phase, outlined and numbered.
    units: float = 1.0
    #: The unit picked in the list or the matrix, washed stronger.
    selected_unit: int | None = None
    #: Opacity of the recognised parts, by name ("Sign") or kind
    #: ("fixture"); those not given are shown.
    elements: dict = field(default_factory=dict)


def compose(
    layers: Layers,
    darkness: np.ndarray | None,
    look: Look,
    inks: dict[str, np.ndarray] | None = None,
) -> np.ndarray:
    """The drawing (h, w, 3) uint8 on paper: photo, then the wash, then
    the lines, each at its opacity. `inks`: the line layers already drawn
    (else drawn here)."""
    r = layers.render
    inks = dict(inks or {})
    for k in LINE_LAYERS:
        if k not in inks:
            inks[k] = layers.ink(k, look=look)
    weight = None
    if look.elements:
        weights = [
            w
            for w in (
                (layers.elements.weight(look.elements) if layers.elements is not None else None),
                layers.shape_weight(look.elements),
            )
            if w is not None
        ]
        if weights:
            weight = np.minimum.reduce(weights) if len(weights) > 1 else weights[0]
            if (weight >= 1).all():
                weight = None
    paper = np.empty(r.colour.shape, np.float32)
    paper[:] = PAPER
    base = paper * (1 - look.photo) + r.colour.astype(np.float32) * look.photo
    if weight is not None:  # a hidden part fades to paper, its wash and lines with it
        base = paper + (base - paper) * weight[..., None]
    base = np.where(r.valid[..., None], base, paper)
    if darkness is not None and look.shadows > 0:
        shade = darkness * look.shadows
        base *= (1 - (shade if weight is None else shade * weight))[..., None]
    ornament_ink = ORNAMENT_INK if look.sepia_ornament else INK
    layers_ = (
        ("surface", ornament_ink, look.surface),
        ("ornament", ornament_ink, look.ornament),
        ("outline", INK, look.outline),
        ("structure", INK, look.structure),
        ("shapes_ornament", ornament_ink, look.shapes),
        ("shapes", INK, look.shapes),
    )
    units = None
    if layers.strat is not None and look.units > 0:
        units = inks.get("units") or units_ink(layers, look)
        wash, alpha, _ink = units
        a = (alpha * look.units)[..., None]
        base = base * (1 - a) + wash * a  # under the lines: they stay crisp
    for name, colour, opacity in layers_:
        a = inks[name] * opacity
        if name == "surface":
            a = a * r.valid
        if weight is not None and name not in (
            "outline",
            "shapes",
            "shapes_ornament",
        ):  # shapes fade themselves
            a = a * weight
        base = base * (1 - a[..., None]) + np.array(colour, np.float32) * a[..., None]
    if units is not None:
        ink = units[2]
        a = (ink[..., 3:].astype(np.float32) / 255) * look.units  # RGBA
        base = base * (1 - a) + ink[..., :3].astype(np.float32) * a
    return np.clip(base, 0, 255).astype(np.uint8)


def units_ink(layers: Layers, look: Look) -> tuple:
    """(wash colour, wash alpha, ink RGBA) of the stratigraphic units."""
    from hylomorph.reconstruction import stratigraphy

    return stratigraphy.draw(
        layers.strat,
        layers.render.valid.shape,
        look.selected_unit,
        max(1, layers.settings.structure_px - 1),
    )


# ----------------------------------------------------------------- export


def _model_xy(layers: Layers, poly: np.ndarray) -> np.ndarray:
    """Pixels -> drawing units: model units for an orthographic camera
    (x right, y up, from the image's centre), pixels otherwise."""
    cam = layers.render.camera
    xy = poly.astype(np.float64) - (cam.width / 2, cam.height / 2)
    xy[:, 1] *= -1
    return xy * cam.scale if not cam.perspective else xy


def _shown_shapes(layers: Layers, look: Look) -> list:
    if not layers.shapes or look.shapes <= 0:
        return []
    visibility = layers.shape_visibility(look.elements)
    return [s for s in layers.shapes if visibility.get(s.id, 1.0) > 0]


def _layer_name(shape) -> str:
    return "SHAPE_" + "".join(c if c.isalnum() else "_" for c in shape.name.upper())


def export_svg(layers: Layers, path: Path, look: Look | None = None) -> None:
    """The lines as SVG: open polylines per line layer, and the shapes as
    closed polygons grouped by name (outer shapes first), at the drawing's
    pixel size (with the model's units in a comment)."""
    look = look or Look()
    cam = layers.render.camera
    out = [
        (
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{cam.width}" height="{cam.height}" '
            f'viewBox="0 0 {cam.width} {cam.height}">'
        )
    ]
    if not cam.perspective:
        out.append(f"<!-- 1 px = {cam.scale:.6g} model units -->")
    out.append(f'<rect width="100%" height="100%" fill="rgb{PAPER}"/>')
    sepia = ORNAMENT_INK if look.sepia_ornament else INK
    groups = (
        ("outline", layers.outline, INK, layers.settings.structure_px, look.outline),
        ("structure", layers.structure, INK, layers.settings.structure_px, look.structure),
        ("ornament", layers.ornament, sepia, layers.settings.ornament_px, look.ornament),
    )
    for name, polys, colour, width, opacity in groups:
        if opacity <= 0:
            continue
        out.append(
            f'<g id="{name}" fill="none" stroke="rgb{colour}" stroke-width="{width}" '
            'stroke-linecap="round" stroke-linejoin="round">'
        )
        for p in polys:
            out.append('<polyline points="' + " ".join(f"{x:.1f},{y:.1f}" for x, y in p) + '"/>')
        out.append("</g>")
    shown = _shown_shapes(layers, look)
    if shown:
        out.append('<g id="shapes" fill="none" stroke-linejoin="round">')
        for name in sorted({s.name for s in shown}):
            out.append(f'<g id="{_layer_name(next(s for s in shown if s.name == name)).lower()}">')
            for sh in sorted((s for s in shown if s.name == name), key=lambda s: -s.area):
                colour = sepia if sh.kind == "ornament" else INK
                width = (
                    layers.settings.structure_px
                    if sh.parent < 0
                    else layers.settings.ornament_px + 1
                )
                pts = " ".join(f"{x:.1f},{y:.1f}" for x, y in sh.polygon)
                out.append(
                    f'<polygon points="{pts}" stroke="rgb{colour}" stroke-width="{width}" '
                    f'data-form="{sh.form}"/>'
                )
            out.append("</g>")
        out.append("</g>")
    strat = layers.strat if look.units > 0 else None
    if strat is not None:
        from hylomorph.reconstruction import stratigraphy as su

        out.append('<g id="units" stroke-linejoin="round" font-family="sans-serif">')
        for u in strat.units:
            pts = [
                " ".join(f"{x:.1f},{y:.1f}" for x, y in p)
                for p in (
                    su.outlines(u.mask, u.box, 20)
                    if u.positive and u.mask is not None
                    else [u.polygon]
                )
            ]
            if u.positive:
                fill = "rgb({},{},{})".format(*su.phase_colour(u.phase))
                style = f'fill="{fill}" fill-opacity="0.55" stroke="rgb{INK}" stroke-width="2"'
            else:
                style = (
                    f'fill="none" stroke="rgb{su.CUT_INK}" stroke-width="2" stroke-dasharray="8,6"'
                )
            x, y = su.number_point(strat, u, max(cam.width, cam.height) / 2400)
            out.append(
                f'<g id="su{u.number}" data-phase="{u.phase}" data-kind="{u.kind}">'
                f"<title>SU {u.number}: {su._escape(u.description)}</title>"
                + "".join(f'<polygon points="{p}" {style}/>' for p in pts if p)
                + f'<text x="{x:.1f}" y="{y:.1f}" text-anchor="middle" dominant-baseline="middle" '
                f'font-size="22" fill="{"black" if u.positive else f"rgb{su.CUT_INK}"}">{u.number}</text></g>'
            )
        out.append("</g>")
    out.append("</svg>")
    Path(path).write_text("\n".join(out), encoding="utf-8")


def export_dxf(layers: Layers, path: Path, look: Look | None = None) -> None:
    """The lines as a DXF (R12, readable by AutoCAD and any CAD): layers
    OUTLINE, STRUCTURE and ORNAMENT, and the shapes as closed polylines,
    one layer per name (SHAPE_ASHLAR, SHAPE_DOOR_LEAF…); model units for an
    orthographic drawing (true scale), else pixels."""
    look = look or Look()
    shown = _shown_shapes(layers, look)
    named = sorted({_layer_name(s) for s in shown})
    strat = layers.strat if look.units > 0 else None
    phases = sorted({u.phase for u in strat.units}) if strat is not None else []
    table = [("OUTLINE", 7), ("STRUCTURE", 7), ("ORNAMENT", 30)] + [(n, 5) for n in named]
    if strat is not None:
        table += [(f"SU_PHASE_{p}", 10 + 40 * ((p - 1) % 6)) for p in phases]
        table += [("SU_CUTS", 1), ("SU_NUMBERS", 7)]
    lines = ["0", "SECTION", "2", "TABLES", "0", "TABLE", "2", "LAYER", "70", str(len(table))]
    for name, colour in table:
        lines += ["0", "LAYER", "2", name, "70", "0", "62", str(colour), "6", "CONTINUOUS"]
    lines += ["0", "ENDTAB", "0", "ENDSEC", "0", "SECTION", "2", "ENTITIES"]

    def polyline(name: str, pts: np.ndarray, closed: bool) -> None:
        lines.extend(["0", "POLYLINE", "8", name, "66", "1", "70", "1" if closed else "0"])
        for x, y in _model_xy(layers, pts):
            lines.extend(
                ["0", "VERTEX", "8", name, "10", f"{x:.6f}", "20", f"{y:.6f}", "30", "0.0"]
            )
        lines.extend(["0", "SEQEND", "8", name])

    for name, polys, opacity in (
        ("OUTLINE", layers.outline, look.outline),
        ("STRUCTURE", layers.structure, look.structure),
        ("ORNAMENT", layers.ornament, look.ornament),
    ):
        if opacity > 0:
            for p in polys:
                polyline(name, p, False)
    for sh in sorted(shown, key=lambda s: -s.area):
        polyline(_layer_name(sh), sh.polygon, True)
    if strat is not None:
        from hylomorph.reconstruction import stratigraphy as su

        cam = layers.render.camera
        height = 20.0 if cam.perspective else 20.0 * cam.scale  # as tall as 20 px of the drawing
        for u in strat.units:
            if u.positive and u.mask is not None:
                for p in su.outlines(u.mask, u.box, 20):
                    polyline(f"SU_PHASE_{u.phase}", p, True)
            elif len(u.polygon):
                polyline("SU_CUTS", u.polygon, True)
            ((x, y),) = _model_xy(
                layers, np.array([su.number_point(strat, u, max(cam.width, cam.height) / 2400)])
            )
            lines.extend(
                [
                    "0",
                    "TEXT",
                    "8",
                    "SU_NUMBERS",
                    "10",
                    f"{x:.6f}",
                    "20",
                    f"{y:.6f}",
                    "30",
                    "0.0",
                    "40",
                    f"{height:.6f}",
                    "1",
                    str(u.number),
                    "72",
                    "1",
                    "73",
                    "2",
                    "11",
                    f"{x:.6f}",
                    "21",
                    f"{y:.6f}",
                    "31",
                    "0.0",
                ]
            )
    lines += ["0", "ENDSEC", "0", "EOF"]
    Path(path).write_text("\n".join(lines) + "\n", encoding="ascii")


def save(
    layers: Layers,
    darkness: np.ndarray | None,
    look: Look,
    out_dir: Path,
    light_angles: tuple[float, float],
) -> dict:
    """drawing.png (as mixed), each layer as its own PNG (ink on
    transparent), lines.svg and lines.dxf, shapes.json, and studio.json."""
    from PIL import Image

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    inks = {k: layers.ink(k, look=look) for k in LINE_LAYERS}
    Image.fromarray(compose(layers, darkness, look, inks)).save(out_dir / "drawing.png")
    files = {"drawing": "drawing.png"}
    h, w = layers.render.valid.shape
    pngs = [
        ("structure", inks["structure"], INK),
        ("outline", inks["outline"], INK),
        ("ornament", inks["ornament"], ORNAMENT_INK),
        ("surface", inks["surface"], ORNAMENT_INK),
    ]
    if layers.shapes:
        pngs.append(("shapes", np.maximum(inks["shapes"], inks["shapes_ornament"]), INK))
    for name, ink, colour in pngs:
        rgba = np.zeros((h, w, 4), np.uint8)
        rgba[..., :3] = colour
        rgba[..., 3] = (np.clip(ink, 0, 1) * 255).astype(np.uint8)
        Image.fromarray(rgba).save(out_dir / f"{name}.png")
        files[name] = f"{name}.png"
    if darkness is not None:
        rgba = np.zeros((h, w, 4), np.uint8)
        rgba[..., 3] = (np.clip(darkness, 0, 1) * 255).astype(np.uint8)
        Image.fromarray(rgba).save(out_dir / "shadows.png")
        files["shadows"] = "shadows.png"
    Image.fromarray(
        np.dstack([layers.render.colour, np.where(layers.render.valid, 255, 0).astype(np.uint8)])
    ).save(out_dir / "photo.png")
    files["photo"] = "photo.png"
    export_svg(layers, out_dir / "lines.svg", look)
    export_dxf(layers, out_dir / "lines.dxf", look)
    files.update(svg="lines.svg", dxf="lines.dxf")
    if layers.shapes:
        (out_dir / "shapes.json").write_text(
            json.dumps(
                [
                    {
                        "id": sh.id,
                        "name": sh.name,
                        "kind": sh.kind,
                        "form": sh.form,
                        "parent": sh.parent,
                        "children": sh.children,
                        "area_px": sh.area,
                        "name_score": round(sh.name_score, 3),
                        "polygon_px": np.round(sh.polygon, 2).tolist(),
                        "polygon": np.round(_model_xy(layers, sh.polygon), 6).tolist(),
                    }
                    for sh in layers.shapes
                ],
                indent=1,
            )
        )
        files["shapes_json"] = "shapes.json"
    if layers.strat is not None:
        from hylomorph.reconstruction import stratigraphy as su

        (out_dir / "units.json").write_text(
            json.dumps(layers.strat.to_json(lambda p: _model_xy(layers, p)), indent=1)
        )
        su.matrix_svg(layers.strat, out_dir / "harris_matrix.svg")
        files.update(units_json="units.json", harris_matrix="harris_matrix.svg")
    (out_dir / "studio.json").write_text(
        json.dumps(
            {
                "camera": layers.render.camera.to_json(),
                "settings": asdict(layers.settings),
                "look": asdict(look),
                "light": {"angle": light_angles[0], "elevation": light_angles[1]},
                "files": files,
                "counts": {
                    "structure": len(layers.structure),
                    "ornament": len(layers.ornament),
                    "outline": len(layers.outline),
                    "shapes": len(layers.shapes or []),
                    "units": len(layers.strat.units) if layers.strat is not None else 0,
                },
                "seconds": time.monotonic() - started,
            },
            indent=1,
        )
    )
    return files


def find_studio_shapes(
    studio, progress: Callable[[str], None] | None = None, cancel_token: CancelToken | None = None
) -> list:
    """The closed shapes of the studio's current view, every stone of its
    masonry one of them (a stage: SAM 2 takes a few minutes)."""
    from hylomorph.reconstruction import shapes as shapes_
    from hylomorph.reconstruction import stones

    r = studio.layers.render
    found = shapes_.find_shapes(r.colour, r.valid, r.normal, progress, cancel_token)
    # a perspective's pixel grows with distance: its size on the façade
    scale = float(np.nanmedian(r.pixel[r.valid])) if r.valid.any() else r.camera.scale
    masonry = shapes_.masonry_map(found, r.valid)
    return shapes_.add_stones(
        found, stones.find_stones(r.colour, r.valid, masonry, scale, progress, cancel_token)
    )


def group_studio_units(
    studio, progress: Callable[[str], None] | None = None, cancel_token: CancelToken | None = None
):
    """The stratigraphic units of the studio's shapes, their relations and
    phases (hylomorph.reconstruction.stratigraphy.Stratigraphy)."""
    from hylomorph.reconstruction import stratigraphy

    r = studio.layers.render
    scale = float(np.nanmedian(r.pixel[r.valid])) if r.valid.any() else r.camera.scale
    check(cancel_token)
    return stratigraphy.propose(studio.layers.shapes or [], r.colour, r.valid, scale, progress)


# ---------------------------------------------------------------- session


@dataclass
class ViewSpec:
    """Where the drawing is seen from, in model coordinates: the viewport's
    camera rows (right, up, toward) and eye, and the model's up."""

    rows: np.ndarray
    eye: np.ndarray
    up: np.ndarray
    #: Centres of the aligned photos: the façade is the side they saw.
    cameras: np.ndarray | None = None


@dataclass
class Studio:
    model: Model
    layers: Layers
    view: ViewSpec
    darkness: np.ndarray | None = None
    light_angles: tuple = (DEFAULT_LIGHT_ANGLE, DEFAULT_LIGHT_ELEVATION)
    scene: object = None

    def relight(self, angle: float, elevation: float, step: int = 1) -> np.ndarray:
        if self.scene is None:
            self.scene = _scene(self.model)
        _cast, self.darkness = light(
            self.model, self.layers.render, angle, elevation, step, self.scene
        )
        self.light_angles = (angle, elevation)
        return self.darkness


def make_camera(model: Model, view: ViewSpec, settings: StudioSettings) -> DrawingCamera:
    if settings.view == "Front":
        hint = np.asarray(view.rows[2], float)
        if view.cameras is not None and len(view.cameras):
            seen_from = np.mean(view.cameras, axis=0) - np.median(model.vertices, axis=0)
            if hint @ seen_from < 0:  # the viewport looks at its back: draw the side photographed
                hint = seen_from / max(np.linalg.norm(seen_from), 1e-12)
        rows = facade_rows(model.vertices, model.faces, hint, view.up)
        eye = None
    else:
        rows = upright_rows(view.rows[2], view.rows[1])
        eye = view.eye
    if settings.projection == "perspective" and settings.view == "Current":
        return frame_camera(model.vertices, rows, "perspective", settings.long_side, eye=eye)
    return frame_camera(
        model.vertices,
        rows,
        settings.projection,
        settings.long_side,
        settings.fov,
        vanishing=tuple(settings.vanishing),
    )


def open_studio(
    texture_dir: Path | None,
    mesh_path: Path | None,
    view: ViewSpec,
    settings: StudioSettings,
    model: Model | None = None,
    progress: Callable[[str], None] | None = None,
    cancel_token: CancelToken | None = None,
) -> Studio:
    """Everything the studio shows: the model seen from the chosen view,
    its line layers and parts, and the shadows of the classic light."""
    say = progress or (lambda _m: None)
    started = time.monotonic()
    if model is None:
        say("Reading the model…")
        model = load_model(texture_dir, mesh_path)
    camera = make_camera(model, view, settings)
    layers = build_layers(model, camera, settings, say, cancel_token)
    studio = Studio(model, layers, view)
    say("Shadows…")
    studio.relight(*studio.light_angles)
    say(
        f"Drawing ready: {camera.width:,} × {camera.height:,} px in {time.monotonic() - started:.0f}s"
    )
    return studio
