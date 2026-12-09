"""Technical drawing of an orthomosaic: the lines of an elevation and the
shadows that explain its relief, as drawn by hand.

Input is an orthomosaic seen from a side (or from above). The depth of
every pixel along the view, in the plane's units, comes from the model
(a ray per pixel, with the true surface normal) or the dense cloud (its
points splatted on the pixels, nearest wins), at the orthomosaic's own
resolution; the orthomosaic's surface (a coarse grid) is the fallback.
From the depth alone:

- **Outline**: where the model ends (the edge of what was built).
- **Steps** (heavy): jumps in depth, where one surface stands in front of
  another: a door's reveal, a cornice, the edge of a pilaster. A Canny
  detector run on the depth's own gradient, damped where the gradient
  is no stronger than around it, so a steadily sloping surface (a roof
  seen from the front) draws nothing.
- **Creases** (fine): where the surface turns: the arris of an ashlar, a
  moulding's fillet. Canny on the surface normal's components, so only
  turns sharper than CREASE_DEGREES count.
- **Shadow**: the classic 45° light of architectural elevations, from the
  upper left: rays at 45° both in elevation and in plan, so a shadow is as
  wide and as long as the depth of what casts it, and the relief reads
  from the shadows. Cast shadows are found exactly on the depth map
  (along each diagonal, a point is in shadow when something before it
  stands higher than the ray); faces turned from the light get a wash
  that darkens with the angle.

Lines of the surface itself (joints, slats, carvings, signs, a handle)
have no depth to speak of: they come from the image, drawn by a network
trained to draw what a person would (hylomorph.ai.lineart), as a finer
layer. With it, creases and short steps of the depth are kept only where
the image has a line too: what is left of the model's noise (shiny or
dark parts) has none.
"""

from __future__ import annotations

import json
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from hylomorph.engines.cancel import CancelToken, check

#: Smoothing of the depth before lines are looked for, in pixels (mesh
#: facets and noise would make lines of their own).
SMOOTH_PX = 1.2
#: A step: the depth jumps by at least this many pixels' worth (a 1 cm
#: orthomosaic draws reveals from 3 cm), sharply against its surroundings
#: (a sloping roof rises steadily: no line).
MIN_STEP_PX = 3.0
#: A crease: the surface turns by more than this across a few pixels.
CREASE_DEGREES = 28.0
#: Lines shorter than this many pixels are noise.
MIN_LINE_PX = 12
#: Holes enclosed by the surface are filled before drawing (gaps of a
#: photogrammetric model: shiny or dark parts, trimmed fringes), except
#: those bigger than this many pixels and compact (4 pi area / perimeter²
#: above HOLE_COMPACTNESS), which may be openings.
MAX_HOLE_PX = 4000
HOLE_COMPACTNESS = 0.3
#: The silhouette is closed over gaps narrower than this (frayed edges).
CLOSE_PX = 8
#: Lines spanning fewer pixels than this (in their longer direction) are noise.
MIN_LINE_SPAN_PX = 16
#: Shadow: a point is in shadow when the occluder stands this many pixels
#: (in depth units) above the ray, so flat surfaces do not shade themselves.
SHADOW_BIAS_PX = 1.5
#: Tones of the wash (1 = paper): cast shadow, and the darkest turned face.
CAST_TONE = 0.68
TURNED_TONE = 0.84
#: Smoothing of the normals for the wash, in pixels: the model's small
#: bumps are noise; the cast shadows carry the relief.
SHADE_SMOOTH_PX = 4.0
#: Cast shadows smaller than this many pixels, or than 1/20000 of the
#: image (and gaps in them), are the model's noise, not the relief's.
MIN_SHADOW_PX = 300
#: Surface lines: the network's ink below this is hatching, not a line;
#: drawn at this strength (geometry lines are full black).
SURFACE_FLOOR = 0.22
SURFACE_INK = 0.85
#: A crease, or a step shorter than CONFIRM_SPAN_PX, is kept when this
#: share of it lies on (within 3 px of) a surface line.
CONFIRM_SHARE = 0.3
CONFIRM_SPAN_PX = 80
#: Surface line detail: (network style, the image's longer side for it).
DETAIL_LEVELS = {"Simple": ("coarse", 1024), "Medium": ("coarse", 1536), "Detailed": ("fine", 1536)}
PAPER = (255, 255, 255)
INK = (24, 24, 24)


@dataclass
class DrawingSettings:
    lines: bool = True
    creases: bool = True
    shadows: bool = True
    #: Where the light comes from: "upper left" (the convention) or "upper right".
    light: str = "upper left"
    #: Line widths in pixels at the orthomosaic's resolution.
    outline_px: int = 3
    step_px: int = 2
    crease_px: int = 1
    #: Lines of the surface from the image (needs the AI extra).
    surface_lines: bool = True
    detail: str = "Medium"  # DETAIL_LEVELS


@dataclass
class DrawingResult:
    out_dir: Path
    width: int
    height: int
    resolution: float  # plane units per pixel
    units: str
    files: dict
    counts: dict
    seconds: float


def _view(meta: dict, local: np.ndarray):
    """cloud (n, 3) -> view coordinates (x right, y up, z toward the
    viewer) relative to `local`, float64 (the frame's offsets can be UTM
    sized: subtract before going to float32)."""
    linear = np.asarray(meta["frame"]["linear"], dtype=np.float64)
    offset = np.asarray(meta["frame"]["offset"], dtype=np.float64) - local
    return lambda xyz: np.asarray(xyz, dtype=np.float64) @ linear.T + offset


def _pixel_centres(meta: dict, h: int, w: int) -> tuple[np.ndarray, np.ndarray]:
    res = float(meta["resolution"])
    return meta["x0"] + (np.arange(w) + 0.5) * res, meta["y0"] - (np.arange(h) + 0.5) * res


def raycast_depth(
    mesh_path: Path, meta: dict, shape: tuple[int, int], cancel_token: CancelToken | None = None
) -> tuple[np.ndarray, np.ndarray]:
    """Depth (h, w; NaN where no surface) and unit normals (h, w, 3,
    facing the viewer) of the model, one ray per pixel along the view."""
    import open3d as o3d

    h, w = shape
    xs, ys = _pixel_centres(meta, h, w)
    mesh = o3d.io.read_triangle_mesh(str(mesh_path))
    vertices = np.asarray(mesh.vertices)
    faces = np.asarray(mesh.triangles)
    if len(faces) == 0:
        raise ValueError("The model has no faces")
    local = np.array([xs.mean(), ys.mean(), 0.0])
    to_view = _view(meta, local)
    v = to_view(vertices)
    v[:, 2] -= np.median(v[:, 2])  # depth is relative: keep float32 precise
    top = float(v[:, 2].max()) + 1.0
    scene = o3d.t.geometry.RaycastingScene()
    scene.add_triangles(
        o3d.core.Tensor(v.astype(np.float32)), o3d.core.Tensor(faces.astype(np.uint32))
    )
    # Smooth vertex normals (area weighted), interpolated across each
    # triangle: the surface's shape, not its facets.
    face_n = np.cross(v[faces[:, 1]] - v[faces[:, 0]], v[faces[:, 2]] - v[faces[:, 0]])
    vertex_n = np.zeros_like(v)
    for k in range(3):
        np.add.at(vertex_n, faces[:, k], face_n)
    vertex_n /= np.maximum(np.linalg.norm(vertex_n, axis=1, keepdims=True), 1e-20)
    depth = np.full((h, w), np.nan, np.float32)
    normal = np.zeros((h, w, 3), np.float32)
    normal[..., 2] = 1
    rows_per = max(1, 2_000_000 // w)
    gx = (xs - local[0]).astype(np.float32)
    for r0 in range(0, h, rows_per):
        check(cancel_token)
        r1 = min(h, r0 + rows_per)
        yy = np.repeat((ys[r0:r1] - local[1]).astype(np.float32), w)
        xx = np.tile(gx, r1 - r0)
        rays = np.stack(
            [
                xx,
                yy,
                np.full_like(xx, top),
                np.zeros_like(xx),
                np.zeros_like(xx),
                np.full_like(xx, -1.0),
            ],
            axis=1,
        )
        hit = scene.cast_rays(o3d.core.Tensor(rays))
        t = hit["t_hit"].numpy()
        ids = hit["primitive_ids"].numpy().astype(np.int64)
        uv = hit["primitive_uvs"].numpy().astype(np.float64)
        ok = np.isfinite(t)
        d = np.where(ok, top - t, np.nan).reshape(r1 - r0, w)
        tri = faces[np.where(ok, ids, 0)]
        n = (
            vertex_n[tri[:, 0]] * (1 - uv[:, :1] - uv[:, 1:])
            + vertex_n[tri[:, 1]] * uv[:, :1]
            + vertex_n[tri[:, 2]] * uv[:, 1:]
        )
        n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
        n = np.where((n[:, 2] < 0)[:, None], -n, n)  # facing the viewer
        n[~ok] = (0, 0, 1)
        depth[r0:r1] = d
        normal[r0:r1] = n.reshape(r1 - r0, w, 3)
    return depth, normal


def splat_depth(points: np.ndarray, meta: dict, shape: tuple[int, int]) -> np.ndarray:
    """Depth (h, w; NaN where no point) of a point cloud: per pixel, the
    point nearest the viewer; one-pixel gaps closed."""
    from scipy import ndimage

    h, w = shape
    xs, ys = _pixel_centres(meta, h, w)
    res = float(meta["resolution"])
    local = np.array([xs.mean(), ys.mean(), 0.0])
    v = _view(meta, local)(points)
    v[:, 2] -= np.median(v[:, 2])
    col = np.floor((v[:, 0] + local[0] - meta["x0"]) / res).astype(np.int64)
    row = np.floor((meta["y0"] - (v[:, 1] + local[1])) / res).astype(np.int64)
    ok = (col >= 0) & (col < w) & (row >= 0) & (row < h)
    flat = np.full(h * w, -np.inf)
    np.maximum.at(flat, row[ok] * w + col[ok], v[ok, 2])
    depth = flat.reshape(h, w)
    # Close one-pixel gaps (points sparser than the pixels) with the 3x3 max.
    near = ndimage.maximum_filter(depth, 3)
    count = ndimage.uniform_filter(np.isfinite(depth).astype(np.float32), 3) * 9
    depth = np.where(np.isfinite(depth), depth, np.where(count >= 4, near, -np.inf))
    return np.where(np.isfinite(depth), depth, np.nan).astype(np.float32)


def ortho_depth(
    ortho_dir: Path,
    mesh_path: Path | None = None,
    points: np.ndarray | None = None,
    cancel_token: CancelToken | None = None,
):
    """(depth (h, w) float32 with NaN where none, normals (h, w, 3) or
    None, image (h, w, 3 or 4) uint8, ortho.json, source) of an
    orthomosaic: from the model, else the points, else its surface."""
    from PIL import Image

    from hylomorph.reconstruction import mapping

    ortho_dir = Path(ortho_dir)
    meta = json.loads((ortho_dir / "ortho.json").read_text())
    with Image.open(ortho_dir / meta["file"]) as im:
        image = np.asarray(im)
    h, w = image.shape[:2]
    alpha = image[..., 3] if image.ndim == 3 and image.shape[2] == 4 else None
    if mesh_path is not None and Path(mesh_path).is_file():
        depth, normal = raycast_depth(Path(mesh_path), meta, (h, w), cancel_token)
        return depth, normal, image, meta, "model"
    if points is not None and len(points):
        return splat_depth(points, meta, (h, w)), None, image, meta, "dense cloud"
    z, info = mapping.load_dem(ortho_dir / "surface")
    h, w = image.shape[:2]
    res = float(meta["resolution"])
    cols = (meta["x0"] + (np.arange(w) + 0.5) * res - info.x0) / info.resolution - 0.5
    rows = (info.y0 - (meta["y0"] - (np.arange(h) + 0.5) * res)) / info.resolution - 0.5
    from scipy import ndimage

    valid = (z != mapping.NODATA).astype(np.float32)
    filled = np.where(valid > 0, z, 0).astype(np.float32)
    rr, cc = np.meshgrid(rows, cols, indexing="ij")
    num = ndimage.map_coordinates(filled, [rr, cc], order=1, mode="nearest")
    den = ndimage.map_coordinates(valid, [rr, cc], order=1, mode="constant", cval=0.0)
    depth = np.where(den > 0.5, num / np.maximum(den, 1e-6), np.nan).astype(np.float32)
    if alpha is not None:
        depth[alpha == 0] = np.nan
    return depth, None, image, meta, "surface"


def fill_small_holes(depth: np.ndarray, normal: np.ndarray | None, max_px: int = MAX_HOLE_PX):
    """Holes (no surface) enclosed by the surface, unless big and compact
    (an opening), get the depth and normal of the nearest surface,
    smoothed: else each would be drawn as an outline."""
    import cv2
    from scipy import ndimage

    valid = np.isfinite(depth)
    # A frayed edge (gaps reaching in from outside) is closed first.
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * CLOSE_PX + 1, 2 * CLOSE_PX + 1))
    closed = cv2.morphologyEx(valid.astype(np.uint8), cv2.MORPH_CLOSE, kernel) > 0
    count, labels, stats, _ = cv2.connectedComponentsWithStats(
        (~closed).astype(np.uint8), connectivity=4
    )
    h, w = depth.shape
    x, y, bw, bh, area = (
        stats[:, k]
        for k in (
            cv2.CC_STAT_LEFT,
            cv2.CC_STAT_TOP,
            cv2.CC_STAT_WIDTH,
            cv2.CC_STAT_HEIGHT,
            cv2.CC_STAT_AREA,
        )
    )
    touches = (x == 0) | (y == 0) | (x + bw == w) | (y + bh == h)
    compact = np.zeros(count, bool)
    for k in np.flatnonzero((area > max_px) & ~touches):
        hole = (labels[y[k] : y[k] + bh[k], x[k] : x[k] + bw[k]] == k).astype(np.uint8)
        contours, _ = cv2.findContours(hole, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        perimeter = sum(cv2.arcLength(c, True) for c in contours)
        compact[k] = 4 * np.pi * area[k] / max(perimeter, 1.0) ** 2 > HOLE_COMPACTNESS
    small = ~touches & ~compact
    small[0] = True  # label 0: the closed surface itself
    fill = small[labels] & ~valid
    if not fill.any():
        return depth, normal
    _dist, (rows, cols) = ndimage.distance_transform_edt(~valid, return_indices=True)
    depth = depth.copy()
    near = depth[rows, cols]
    blurred = ndimage.gaussian_filter(np.where(valid, depth, near), 3)
    depth[fill] = blurred[fill]
    if normal is not None:
        normal = normal.copy()
        normal[fill] = normal[rows[fill], cols[fill]]
    return depth, normal


def _smooth(depth: np.ndarray, sigma: float) -> tuple[np.ndarray, np.ndarray]:
    """Normalised Gaussian smoothing that ignores the holes."""
    from scipy import ndimage

    valid = np.isfinite(depth)
    w = ndimage.gaussian_filter(valid.astype(np.float32), sigma)
    v = ndimage.gaussian_filter(np.where(valid, depth, 0).astype(np.float32), sigma)
    return np.where(valid, v / np.maximum(w, 1e-6), np.nan).astype(np.float32), valid


def normals(depth: np.ndarray, resolution: float) -> np.ndarray:
    """(h, w, 3) unit normals of the depth surface (x right, y up, z
    towards the viewer); holes get (0, 0, 1)."""
    z = np.where(
        np.isfinite(depth), depth, np.nanmedian(depth) if np.isfinite(depth).any() else 0.0
    )
    dzdx = np.gradient(z, axis=1) / resolution
    dzdy = -np.gradient(z, axis=0) / resolution  # rows go down, y goes up
    n = np.dstack([-dzdx, -dzdy, np.ones_like(z)])
    n /= np.linalg.norm(n, axis=2, keepdims=True)
    n[~np.isfinite(depth)] = (0, 0, 1)
    return n.astype(np.float32)


def _canny(
    field: np.ndarray, low: float, high: float, scale: float, peaks: bool = False
) -> np.ndarray:
    """Canny on a float field with its own Sobel gradients (per pixel,
    in the field's units), thresholds in the same units. `peaks`: only
    the gradient above its surroundings' counts (no lines along a
    steady slope)."""
    import cv2

    gx = cv2.Sobel(field, cv2.CV_32F, 1, 0, ksize=3) / 8.0
    gy = cv2.Sobel(field, cv2.CV_32F, 0, 1, ksize=3) / 8.0
    if peaks:
        g = np.hypot(gx, gy)
        around = cv2.GaussianBlur(g, (0, 0), 6.0)
        damp = np.clip(1.0 - around / np.maximum(g, 1e-12), 0.0, 1.0)
        gx, gy = gx * damp, gy * damp
    dx = np.clip(gx * scale, -32000, 32000).astype(np.int16)
    dy = np.clip(gy * scale, -32000, 32000).astype(np.int16)
    return cv2.Canny(dx, dy, low * scale, high * scale, L2gradient=True) > 0


def _drop_short(mask: np.ndarray, min_px: int) -> np.ndarray:
    import cv2

    _count, labels, stats, _ = cv2.connectedComponentsWithStats(
        mask.astype(np.uint8), connectivity=8
    )
    span = np.maximum(stats[:, cv2.CC_STAT_WIDTH], stats[:, cv2.CC_STAT_HEIGHT])
    keep = (stats[:, cv2.CC_STAT_AREA] >= min_px) & (span >= MIN_LINE_SPAN_PX)
    keep[0] = False
    return keep[labels]


def smooth_normals(normal: np.ndarray, valid: np.ndarray, sigma: float) -> np.ndarray:
    """The model's normals averaged over a few pixels (facets and noise
    of a photogrammetric mesh would each make a crease)."""
    from scipy import ndimage

    out = np.dstack(
        [ndimage.gaussian_filter(np.where(valid, normal[..., k], 0), sigma) for k in range(3)]
    )
    out /= np.maximum(np.linalg.norm(out, axis=2, keepdims=True), 1e-6)
    out[~valid] = (0, 0, 1)
    return out.astype(np.float32)


def depth_lines(
    depth: np.ndarray, resolution: float, normal: np.ndarray | None = None
) -> dict[str, np.ndarray]:
    """Thin (one pixel) masks: outline, steps and creases. `normal`: the
    surface's own (else from the depth)."""
    import cv2

    smooth, valid = _smooth(depth, SMOOTH_PX)
    filled = np.where(valid, smooth, np.nanmin(smooth) if valid.any() else 0.0).astype(np.float32)
    # Outline: the edge of what was built.
    eroded = cv2.erode(valid.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    outline = valid & ~eroded
    inside = cv2.erode(valid.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    # Steps: Canny on the depth in pixels. Smoothed, a step of MIN_STEP_PX
    # peaks at MIN_STEP_PX / (sigma * sqrt(2 pi)) per pixel.
    peak = MIN_STEP_PX / (SMOOTH_PX * np.sqrt(2 * np.pi))
    steps = _canny(filled / resolution, peak * 0.35, peak * 0.7, 100.0, peaks=True) & inside
    # Creases: Canny on the normal's components.
    n = normals(smooth, resolution) if normal is None else smooth_normals(normal, valid, SMOOTH_PX)
    change = 2 * np.sin(np.radians(CREASE_DEGREES) / 2)  # chord between unit normals
    creases = np.zeros_like(steps)
    for k in range(3):
        creases |= _canny(np.ascontiguousarray(n[..., k]), change * 0.25, change * 0.5, 4000.0)
    creases &= inside & ~cv2.dilate(steps.astype(np.uint8), np.ones((9, 9), np.uint8)).astype(bool)
    return {
        "outline": _drop_short(outline, MIN_LINE_PX),
        "steps": _drop_short(steps, MIN_LINE_PX),
        "creases": _drop_short(creases, MIN_LINE_PX),
    }


def cast_shadow(depth: np.ndarray, resolution: float, light: str = "upper left") -> np.ndarray:
    """Cast shadows of the 45° light: along each diagonal from the light,
    the ray drops one pixel of depth per pixel across (45° in elevation
    and in plan), and a point is shadowed when an earlier point stands
    above the ray."""
    z = np.where(np.isfinite(depth), depth, -np.inf).astype(np.float64)
    if light == "upper right":
        z = z[:, ::-1]
    h, w = z.shape
    # Shear: A[r, c - r + h - 1] = z[r, c]; a ray from the upper left is a column of A.
    sheared = np.full((h, w + h - 1), -np.inf)
    rows = np.arange(h)[:, None]
    cols = np.arange(w)[None, :] - rows + h - 1
    sheared[np.broadcast_to(rows, (h, w)), cols] = z
    # Height of each point plus the ray's drop to the bottom row.
    lifted = sheared + np.arange(h)[:, None] * resolution
    before = np.full_like(lifted, -np.inf)
    before[1:] = np.maximum.accumulate(lifted, axis=0)[:-1]
    shadow_sheared = before > lifted + SHADOW_BIAS_PX * resolution
    shadow = shadow_sheared[np.broadcast_to(rows, (h, w)), cols] & np.isfinite(z)
    return shadow[:, ::-1] if light == "upper right" else shadow


def clean_shadow(cast: np.ndarray, min_px: int = MIN_SHADOW_PX) -> np.ndarray:
    """Without specks of shadow or of light smaller than min_px."""
    import cv2

    out = cast.copy()
    for value in (True, False):
        _count, labels, stats, _ = cv2.connectedComponentsWithStats(
            (out == value).astype(np.uint8), connectivity=4
        )
        small = stats[:, cv2.CC_STAT_AREA] < min_px
        small[0] = False
        out[small[labels] & (out == value)] = not value
    return out


def shade(
    depth: np.ndarray,
    resolution: float,
    light: str = "upper left",
    cast: np.ndarray | None = None,
    normal: np.ndarray | None = None,
) -> np.ndarray:
    """Wash (h, w) in 0–1 (1 = paper): faces turned from the light darken
    with the angle, cast shadows darker."""
    smooth, valid = _smooth(depth, SHADE_SMOOTH_PX)
    n = (
        normals(smooth, resolution)
        if normal is None
        else smooth_normals(normal, valid, SHADE_SMOOTH_PX)
    )
    to_light = np.array([-1.0 if light == "upper left" else 1.0, 1.0, 1.0]) / np.sqrt(3.0)
    facing = n @ to_light
    front = 1 / np.sqrt(3.0)  # a surface facing the viewer
    lit = np.clip(facing / front, 0.0, 1.0)
    tone = TURNED_TONE + (1.0 - TURNED_TONE) * lit
    if cast is not None:
        tone = np.where(cast, np.minimum(tone, CAST_TONE), tone)
    return np.where(valid, tone, 1.0).astype(np.float32)


def surface_ink(image: np.ndarray, detail: str = "Medium") -> np.ndarray:
    """(h, w) ink 0–1 of the surface lines drawn from the image; nothing
    outside the image's alpha."""
    import cv2

    from hylomorph.ai import lineart

    style, long_side = DETAIL_LEVELS.get(detail, DETAIL_LEVELS["Medium"])
    rgb = image[..., :3].copy()
    inside = None
    if image.ndim == 3 and image.shape[2] == 4:
        inside = image[..., 3] > 0
        rgb[~inside] = 255  # paper around the subject, not black
    ink = lineart.line_drawing(rgb, style, long_side)
    ink = np.clip((ink - SURFACE_FLOOR) / (1 - SURFACE_FLOOR), 0, 1)
    if inside is not None:
        # The image's own edge is the outline's business (from the model).
        ink[~(cv2.erode(inside.astype(np.uint8), np.ones((21, 21), np.uint8)) > 0)] = 0
    return ink.astype(np.float32)


def confirm(mask: np.ndarray, support: np.ndarray, short_only: bool) -> np.ndarray:
    """Components of `mask` with at least CONFIRM_SHARE of their pixels on
    `support` (if short_only, longer ones are kept anyway)."""
    import cv2

    near = cv2.dilate(support.astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
    count, labels, stats, _ = cv2.connectedComponentsWithStats(
        mask.astype(np.uint8), connectivity=8
    )
    if count <= 1:
        return mask
    on = np.bincount(labels[mask], weights=near[mask], minlength=count)
    share = on / np.maximum(stats[:, cv2.CC_STAT_AREA], 1)
    keep = share >= CONFIRM_SHARE
    if short_only:
        keep |= (
            np.maximum(stats[:, cv2.CC_STAT_WIDTH], stats[:, cv2.CC_STAT_HEIGHT]) >= CONFIRM_SPAN_PX
        )
    keep[0] = False
    return keep[labels]


def _thicken(mask: np.ndarray, px: int) -> np.ndarray:
    import cv2

    if px <= 1:
        return mask
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (px, px))
    return cv2.dilate(mask.astype(np.uint8), kernel) > 0


def make_drawing(
    ortho_dir: Path,
    out_dir: Path,
    settings: DrawingSettings | None = None,
    mesh_path: Path | None = None,
    points: np.ndarray | None = None,
    progress: Callable[[str], None] | None = None,
    cancel_token: CancelToken | None = None,
) -> DrawingResult:
    """The technical drawing of an orthomosaic: lines.png (ink on
    transparent), shadow.png (the wash), drawing.png (both on paper) and
    drawing_photo.png (the lines and shadows over the image)."""
    from PIL import Image

    settings = settings or DrawingSettings()
    say = progress or (lambda _m: None)
    started = time.monotonic()
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    say(
        "Reading the orthomosaic; depth from the "
        + ("model" if mesh_path else "points" if points is not None else "orthomosaic's surface")
        + "…"
    )
    depth, normal, image, meta, source = ortho_depth(
        Path(ortho_dir), mesh_path, points, cancel_token
    )
    if not np.isfinite(depth).any():
        raise ValueError("The orthomosaic has no surface to draw")
    resolution = float(meta["resolution"])
    depth, normal = fill_small_holes(depth, normal, MAX_HOLE_PX)
    units = meta.get("frame", {}).get("units", "units")
    h, w = depth.shape
    check(cancel_token)

    counts: dict = {}
    surface = None
    if settings.surface_lines:
        from hylomorph import ai

        if ai.is_available():
            say(f"Lines of the surface from the image ({settings.detail.lower()} detail)…")
            surface = surface_ink(image, settings.detail)
            counts["surface"] = int((surface > 0.5).sum())
        else:
            counts["surface"] = "unavailable: " + ai.missing_reason()
    check(cancel_token)
    geometry = np.zeros((h, w), bool)
    if settings.lines:
        say("Lines: outline, steps and creases from the depth…")
        lines = depth_lines(depth, resolution, normal)
        if not settings.creases:
            lines["creases"][:] = False
        if surface is not None:
            lines["creases"] = confirm(lines["creases"], surface > 0.3, short_only=False)
            lines["steps"] = confirm(lines["steps"], surface > 0.3, short_only=True)
            lines["outline"] = confirm(lines["outline"], surface > 0.3, short_only=True)
        widths = {
            "outline": settings.outline_px,
            "steps": settings.step_px,
            "creases": settings.crease_px,
        }
        for name, mask in lines.items():
            counts[name] = int(mask.sum())
            geometry |= _thicken(mask, widths[name])
    check(cancel_token)
    ink = geometry.astype(np.float32)
    if surface is not None:
        ink = np.maximum(ink, surface * SURFACE_INK)
    tone = np.ones((h, w), np.float32)
    if settings.shadows:
        say("Shadows: the 45° light…")
        cast = clean_shadow(
            cast_shadow(depth, resolution, settings.light), min(MIN_SHADOW_PX, int(h * w * 5e-5))
        )
        counts["shadow"] = int(cast.sum())
        tone = shade(depth, resolution, settings.light, cast, normal)
    check(cancel_token)

    say("Writing the drawing…")
    files = {}

    def save_ink(name: str, alpha: np.ndarray) -> None:
        rgba = np.zeros((h, w, 4), np.uint8)
        rgba[..., :3] = INK
        rgba[..., 3] = np.clip(alpha * 255, 0, 255).astype(np.uint8)
        Image.fromarray(rgba).save(out_dir / f"{name}.png")
        files[name] = f"{name}.png"

    save_ink("lines", ink)
    save_ink("lines_geometry", geometry.astype(np.float32))
    if surface is not None:
        save_ink("lines_surface", surface * SURFACE_INK)
    a = ink[..., None]
    ink_rgb = np.array(INK, np.float32)
    if settings.shadows:
        Image.fromarray((tone * 255).astype(np.uint8)).save(out_dir / "shadow.png")
        files["shadow"] = "shadow.png"
    paper = np.array(PAPER, np.float32) * tone[..., None]
    paper = paper * (1 - a) + ink_rgb * a
    Image.fromarray(paper.astype(np.uint8)).save(out_dir / "drawing.png")
    files["drawing"] = "drawing.png"
    photo = image[..., :3].astype(np.float32) * (0.35 + 0.65 * tone[..., None])
    photo = photo * (1 - a) + ink_rgb * a
    if image.ndim == 3 and image.shape[2] == 4:
        photo = np.where(image[..., 3:4] > 0, photo, 255)
    Image.fromarray(photo.astype(np.uint8)).save(out_dir / "drawing_photo.png")
    files["drawing_photo"] = "drawing_photo.png"
    for name in ("pgw", "tfw"):  # the same placement as the orthomosaic's
        world = Path(ortho_dir) / (Path(meta["file"]).stem + "." + name)
        if world.is_file():
            for stem in (*files, "drawing", "drawing_photo"):
                (out_dir / f"{stem}.pgw").write_text(world.read_text())
    counts["depth_from"] = source
    result = DrawingResult(
        out_dir, w, h, resolution, units, files, counts, time.monotonic() - started
    )
    (out_dir / "drawing.json").write_text(
        json.dumps(
            {
                **{k: v for k, v in asdict(result).items() if k != "out_dir"},
                "settings": asdict(settings),
                "orthomosaic": str(ortho_dir),
            },
            indent=1,
        )
    )
    say(f"Drawing done: {w:,} × {h:,} px in {result.seconds:.0f}s")
    return result
