"""Mesh texturing from the aligned photos (Metashape's "Mosaic" blending).

For every triangle the photo that sees it best is chosen — largest
projected area in pixels, which favours close, frontal, sharp views —
after an occlusion test by ray casting against the mesh itself. The
choice is then smoothed over neighbouring faces so the texture is built
from fewer, larger patches (fewer seams). Faces that use the same photo
are grouped by a coarse grid over that photo; each group's footprint is
cut out of the photo and packed into one square texture atlas. (Grid
cells rather than whole connected patches: a long, thin patch has a
bounding box covering half the photo, which would waste most of the
atlas.)

No colour levelling between photos yet, so exposure differences can show
as seams. Faces no aligned photo sees are textured flat grey, never
invented. Works on the undistorted images COLMAP writes for dense stereo
(created here if the dense step was skipped), so a pinhole projection is
exact.

Output: model.obj + model.mtl + texture.png (for Blender and friends) and
viewport.npz (vertices, faces, per-corner UVs) for the viewport.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from hylomorph.core.chunk import Chunk, ReconstructionStatus
from hylomorph.core.exceptions import EngineNotAvailableError
from hylomorph.engines.cancel import CancelToken, check, colmap_token
from hylomorph.engines.colmap.sfm import ProgressCallback
from hylomorph.reconstruction import texture_color

TEXTURE_SIZES = (2048, 4096, 8192)
CHART_PADDING_PX = 2
#: Size (photo pixels) of the grid cells that group faces into patches.
CELL_SIZE_PX = 96
#: Above this many (face, photo) scores the smoothing table is not kept.
MAX_SCORE_TABLE = 80_000_000
GREY = (128, 128, 128)
MAX_PAGES = 8

OBJ_NAME, MTL_NAME, TEXTURE_NAME, VIEWPORT_NAME = (
    "model.obj",
    "model.mtl",
    "texture.png",
    "viewport.npz",
)


def is_available() -> bool:
    try:
        import open3d  # noqa: F401
        import pycolmap  # noqa: F401
    except ImportError:
        return False
    return True


@dataclass
class TextureSettings:
    texture_size: int = 4096
    #: Even out exposure between photos and level the seams.
    color_correction: bool = True
    #: Texture pages; 0 = automatic (enough for the photos' full
    #: resolution, at most MAX_PAGES).
    texture_count: int = 0


@dataclass
class TextureResult:
    output_dir: Path
    texture_size: int
    chart_count: int
    textured_face_fraction: float
    pages: int = 1
    photo_scale: float = 1.0


@dataclass
class _View:
    name: str
    image_path: Path
    rotation: np.ndarray  # cam_from_world 3x3
    translation: np.ndarray
    center: np.ndarray
    fx: float
    fy: float
    cx: float
    cy: float
    width: int
    height: int

    def project(self, points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        cam = points @ self.rotation.T + self.translation
        z = cam[..., 2]
        safe = np.where(np.abs(z) > 1e-12, z, 1e-12)
        uv = np.stack(
            [self.fx * cam[..., 0] / safe + self.cx, self.fy * cam[..., 1] / safe + self.cy],
            axis=-1,
        )
        return uv, z


def build_texture(
    chunk: Chunk,
    mesh_path: Path,
    model_dir: Path,
    image_dir: Path,
    undistorted_dir: Path,
    output_dir: Path,
    progress: ProgressCallback | None = None,
    settings: TextureSettings | None = None,
    cancel_token: CancelToken | None = None,
) -> TextureResult:
    """Texture `mesh_path` from the photos of the alignment in `model_dir`.

    `undistorted_dir` holds undistorted copies of the photos (the dense
    cloud's, when there is one); it is created from `image_dir` if needed.
    `output_dir` is a new, versioned folder.

    Mutates `chunk.texture_status`, `texture_size` and `texture_dir`.
    """
    report = progress or (lambda _msg: None)
    settings = settings or TextureSettings()
    if not is_available():
        raise EngineNotAvailableError(
            "Texturing needs Open3D and pycolmap: pip install hylomorph[mesh,colmap]"
        )
    import open3d as o3d

    chunk.texture_status = ReconstructionStatus.BUILDING

    views = _load_views(model_dir, image_dir, undistorted_dir, report, cancel_token)
    check(cancel_token)
    mesh = o3d.io.read_triangle_mesh(str(mesh_path))
    vertices = np.asarray(mesh.vertices, dtype=np.float64)
    faces = np.asarray(mesh.triangles, dtype=np.int64)
    if faces.size == 0:
        raise ValueError("The mesh has no faces — build the model first")

    view_masks = None
    if chunk.masks_dir and chunk.masks_enabled:
        from hylomorph.reconstruction import masks as photo_masks

        view_masks = photo_masks.undistorted_masks(
            chunk, chunk.masks_dir, model_dir, undistorted_dir / "sparse", max_side=800
        )
        if view_masks:
            report(f"Applying masks to {len(view_masks)} photo(s): masked areas give no texture.")
    labels, scores = _select_views(vertices, faces, views, mesh, report, cancel_token, view_masks)
    neighbours = _face_neighbours(faces, vertices.shape[0])
    gains = corrections = None
    if scores is not None:
        report("Choosing photos per face (fewer, larger patches)…")
        candidates, cand_scores = texture_color.top_candidates(scores)
        del scores
        labels = texture_color.choose_photos(candidates, cand_scores, neighbours)
        check(cancel_token)
        if settings.color_correction:
            gains, corrections = _even_out_colours(
                vertices, faces, labels, candidates, views, report, cancel_token
            )
    textured_fraction = float((labels >= 0).mean())
    vertex_colors = (
        np.asarray(mesh.vertex_colors, dtype=np.float64) if mesh.has_vertex_colors() else None
    )

    report("Packing texture atlas…")
    atlas, uvs, face_page, chart_count, scale = _build_atlas(
        vertices,
        faces,
        labels,
        views,
        settings.texture_size,
        report,
        pages=settings.texture_count,
        gains=gains,
        corrections=corrections,
        vertex_colors=vertex_colors,
        cancel_token=cancel_token,
    )

    report("Writing OBJ, MTL and textures…")
    output_dir.mkdir(parents=True, exist_ok=True)
    _write_outputs(output_dir, vertices, faces, uvs, atlas, face_page)

    chunk.texture_status = ReconstructionStatus.BUILT
    chunk.texture_size = settings.texture_size
    chunk.texture_dir = str(output_dir)
    report(
        f"Done: {len(atlas)} x {settings.texture_size}x{settings.texture_size} texture page(s), "
        f"{chart_count:,} patches at {scale:.0%} of photo resolution, "
        f"{textured_fraction:.1%} of faces seen by a photo."
    )
    return TextureResult(
        output_dir, settings.texture_size, chart_count, textured_fraction, len(atlas), scale
    )


# ----------------------------------------------------------------- cameras


def _load_views(
    model_dir: Path,
    image_dir: Path,
    dense_dir: Path,
    report: ProgressCallback,
    cancel_token: CancelToken | None,
) -> list[_View]:
    import pycolmap

    if not (dense_dir / "sparse").exists():
        if not model_dir.is_dir():
            raise ValueError("No sparse reconstruction found — run Align Photos first")
        report("Undistorting photos for texturing…")
        pycolmap.undistort_images(
            output_path=dense_dir,
            input_path=model_dir,
            image_path=image_dir,
            cancellation_token=colmap_token(cancel_token),
        )
        check(cancel_token)

    rec = pycolmap.Reconstruction(dense_dir / "sparse")
    views = []
    for img in rec.images.values():
        if not img.has_pose:
            continue
        cam = img.camera
        k = np.asarray(cam.calibration_matrix(), dtype=np.float64)
        pose = img.cam_from_world()
        views.append(
            _View(
                name=img.name,
                image_path=dense_dir / "images" / img.name,
                rotation=np.asarray(pose.rotation.matrix(), dtype=np.float64),
                translation=np.asarray(pose.translation, dtype=np.float64),
                center=np.asarray(img.projection_center(), dtype=np.float64),
                fx=float(k[0, 0]),
                fy=float(k[1, 1]),
                cx=float(k[0, 2]),
                cy=float(k[1, 2]),
                width=int(cam.width),
                height=int(cam.height),
            )
        )
    if not views:
        raise ValueError("No aligned photos — run Align Photos first")
    return views


# --------------------------------------------------------- view selection


def _select_views(
    vertices, faces, views, mesh, report, cancel_token=None, view_masks: dict | None = None
) -> tuple[np.ndarray, np.ndarray | None]:
    import open3d as o3d

    scene = o3d.t.geometry.RaycastingScene()
    scene.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(mesh))

    m = faces.shape[0]
    corners = vertices[faces]  # (m, 3, 3)
    centroids = corners.mean(axis=1)
    keep_table = m * len(views) <= MAX_SCORE_TABLE
    scores = np.zeros((m, len(views)), dtype=np.float32) if keep_table else None
    best = np.zeros(m, dtype=np.float32)
    labels = np.full(m, -1, dtype=np.int32)

    started = time.monotonic()
    for j, view in enumerate(views):
        check(cancel_token)
        elapsed = time.monotonic() - started
        eta = f", ~{elapsed / j * (len(views) - j):.0f}s remaining" if j else ""
        report(
            f"Choosing the best photo per face: {j + 1}/{len(views)} photos ({elapsed:.0f}s elapsed{eta})…"
        )

        uv, z = view.project(corners)
        inside = (z > 0).all(axis=1)
        inside &= (
            (uv[..., 0] >= 0)
            & (uv[..., 0] < view.width)
            & (uv[..., 1] >= 0)
            & (uv[..., 1] < view.height)
        ).all(axis=1)
        candidates = np.nonzero(inside)[0]
        if candidates.size == 0:
            continue

        to_face = centroids[candidates] - view.center
        dist = np.linalg.norm(to_face, axis=1)
        rays = np.concatenate(
            [np.broadcast_to(view.center, to_face.shape), to_face / dist[:, None]], axis=1
        )
        hit = scene.cast_rays(o3d.core.Tensor(rays.astype(np.float32)))
        t_hit = hit["t_hit"].numpy()
        prim = hit["primitive_ids"].numpy().astype(np.int64)
        visible = (prim == candidates) | (t_hit >= dist * (1 - 1e-3))
        faces_seen = candidates[visible]
        keep = view_masks.get(view.name) if view_masks else None
        if keep is not None and len(faces_seen):
            centre = uv[faces_seen].mean(axis=1)
            col = np.clip(
                (centre[:, 0] * keep.shape[1] / view.width).astype(np.int64), 0, keep.shape[1] - 1
            )
            row = np.clip(
                (centre[:, 1] * keep.shape[0] / view.height).astype(np.int64), 0, keep.shape[0] - 1
            )
            faces_seen = faces_seen[keep[row, col]]

        p = uv[faces_seen]
        area = 0.5 * np.abs(
            (p[:, 1, 0] - p[:, 0, 0]) * (p[:, 2, 1] - p[:, 0, 1])
            - (p[:, 2, 0] - p[:, 0, 0]) * (p[:, 1, 1] - p[:, 0, 1])
        ).astype(np.float32)
        if scores is not None:
            scores[faces_seen, j] = area
        better = area > best[faces_seen]
        best[faces_seen[better]] = area[better]
        labels[faces_seen[better]] = j
    return labels, scores


def _face_neighbours(faces: np.ndarray, vertex_count: int) -> np.ndarray:
    """(m, 3) index of the face across each edge, -1 on boundaries."""
    m = faces.shape[0]
    edges = np.stack([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]], axis=1).reshape(-1, 2)
    edges.sort(axis=1)
    keys = edges[:, 0] * vertex_count + edges[:, 1]
    order = np.argsort(keys, kind="stable")
    sorted_keys = keys[order]
    same = np.nonzero(sorted_keys[1:] == sorted_keys[:-1])[0]
    a, b = order[same], order[same + 1]
    neighbours = np.full(m * 3, -1, dtype=np.int64)
    neighbours[a] = b // 3
    neighbours[b] = a // 3
    return neighbours.reshape(m, 3)


# ------------------------------------------------------------- colour


SMALL_MAX_SIDE = 640


def _even_out_colours(vertices, faces, labels, candidates, views, report, cancel_token):
    """Global per-photo gains, then per-vertex seam corrections (see
    texture_color). Returns (gains (n, 3), (vertex ids, photo ids, values))."""
    used = np.unique(candidates[candidates >= 0])
    report(f"Reading {len(used)} photos at low resolution to compare colours…")
    small: dict[int, tuple[np.ndarray, float]] = {}
    for j in used:
        check(cancel_token)
        view = views[j]
        scale = min(texture_color.SAMPLE_SCALE, SMALL_MAX_SIDE / max(view.width, view.height))
        w, h = max(int(view.width * scale), 2), max(int(view.height * scale), 2)
        small[int(j)] = (_load_scaled(view.image_path, w, h), w / view.width)
    centroids = vertices[faces].mean(axis=1)

    def face_colour(j: int, rows: np.ndarray) -> np.ndarray:
        if j not in small:
            return np.full((len(rows), 3), np.nan, dtype=np.float32)
        image, scale = small[j]
        uv = views[j].project(centroids[rows])[0] * scale
        return texture_color.sample(image, uv)

    report("Evening out exposure and white balance between photos…")
    gains = texture_color.global_gains(labels, candidates, face_colour, len(views), report)
    check(cancel_token)

    def vertex_colour(j: int, ids: np.ndarray) -> np.ndarray:
        image, scale = small[j]
        uv = views[j].project(vertices[ids])[0] * scale
        return texture_color.sample(image, uv) * gains[j].astype(np.float32)

    corrections = texture_color.seam_corrections(faces, labels, vertex_colour, report)
    return gains, corrections


# ------------------------------------------------------------------ atlas


def _shelf_pack(sizes: np.ndarray, atlas_size: int, pages: int) -> np.ndarray | None:
    """(n, 3) page, x, y per rectangle, filling pages one after another
    with shelves (tallest first); None if they don't fit in `pages`."""
    positions = np.zeros((sizes.shape[0], 3), dtype=np.int64)
    page = x = y = shelf = 0
    for i in np.argsort(-sizes[:, 1], kind="stable"):
        w, h = int(sizes[i, 0]), int(sizes[i, 1])
        if w > atlas_size or h > atlas_size:
            return None
        if x + w > atlas_size:
            y, x, shelf = y + shelf, 0, 0
        if y + h > atlas_size:
            page, x, y, shelf = page + 1, 0, 0, 0
            if page >= pages:
                return None
        positions[i] = (page, x, y)
        x += w
        shelf = max(shelf, h)
    return positions


def _untextured_block(n: int) -> int:
    """Side of the square block holding one 3x3 texel cell per face no
    photo sees (each painted with the mesh's own vertex colour)."""
    return max(int(np.ceil(np.sqrt(max(n, 1)))) * 3, 4)


def _build_atlas(
    vertices,
    faces,
    labels,
    views,
    atlas_size,
    report,
    pages: int = 1,
    gains=None,
    corrections=None,
    vertex_colors=None,
    cancel_token=None,
):
    """Returns (list of page images, per-corner UVs (m, 3, 2), page per
    face (m,), chart count, photo scale used). `pages` = 0: as many pages
    (up to MAX_PAGES) as it takes to keep the photos' full resolution."""
    m = faces.shape[0]
    corners = vertices[faces]
    uv_src = np.zeros((m, 3, 2), dtype=np.float64)
    for j, view in enumerate(views):
        sel = labels == j
        if sel.any():
            uv_src[sel] = view.project(corners[sel])[0]

    cell = np.floor(uv_src.mean(axis=1) / CELL_SIZE_PX).astype(np.int64).clip(0, 9_999)
    charts = labels.astype(np.int64) * 100_000_000 + cell[:, 1] * 10_000 + cell[:, 0]
    textured = np.nonzero(labels >= 0)[0]
    order = textured[np.argsort(charts[textured], kind="stable")]
    chart_ids, starts = np.unique(charts[order], return_index=True)
    chart_view = labels[order[starts]]
    flat = uv_src[order].reshape(-1, 3 * 2)
    if len(order):
        lo = np.minimum.reduceat(
            np.minimum(np.minimum(flat[:, 0:2], flat[:, 2:4]), flat[:, 4:6]), starts
        )
        hi = np.maximum.reduceat(
            np.maximum(np.maximum(flat[:, 0:2], flat[:, 2:4]), flat[:, 4:6]), starts
        )
    else:
        lo = hi = np.zeros((0, 2))
    n_charts = chart_ids.shape[0]

    full = np.array([[v.width, v.height] for v in views], dtype=np.float64)
    pad = CHART_PADDING_PX
    total = float(np.prod(hi - lo + 2 * pad, axis=1).sum()) + 16
    if pages <= 0:  # auto: enough pages for full resolution
        pages = int(np.clip(np.ceil(total / (0.80 * atlas_size**2)), 1, MAX_PAGES))
    scale = min(1.0, np.sqrt(0.85 * pages * atlas_size**2 / max(total, 1.0)))

    def layout(scale):
        scaled_dims = np.maximum(np.round(full * scale), 1)
        factors = scaled_dims / full  # per view (sx, sy)
        f = factors[chart_view] if n_charts else np.zeros((0, 2))
        x0 = np.clip(np.floor(lo * f) - pad, 0, None)
        x1 = np.minimum(np.ceil(hi * f) + pad, scaled_dims[chart_view] if n_charts else 0)
        block = _untextured_block(int((labels < 0).sum()))
        sizes = np.vstack(
            [(x1 - x0).astype(np.int64).reshape(-1, 2), [[block, block]]]
        )  # last = untextured
        return scaled_dims, factors, x0, sizes, _shelf_pack(sizes, atlas_size, pages)

    # Largest photo scale (at most 1: never upsample) whose patches fit.
    fit = layout(scale)
    while fit[-1] is None:
        scale *= 0.92
        fit = layout(scale)
    while scale < 1.0:
        bigger = layout(min(1.0, scale * 1.04))
        if bigger[-1] is None:
            break
        scale, fit = min(1.0, scale * 1.04), bigger
    scaled_dims, factors, x0, sizes, positions = fit
    pages = int(positions[:, 0].max()) + 1
    report(
        f"Texture atlas: {n_charts:,} patches on {pages} page{'s' if pages > 1 else ''} of "
        f"{atlas_size}x{atlas_size}, at {scale:.0%} of photo resolution…"
    )

    atlas = [np.full((atlas_size, atlas_size, 3), GREY, dtype=np.uint8) for _ in range(pages)]
    started = time.monotonic()
    used_views = np.unique(chart_view)
    if corrections is not None:
        pair_vertex, pair_label, pair_values = corrections
    for k, j in enumerate(used_views):
        if cancel_token is not None:
            check(cancel_token)
        report(
            f"Copying photo patches: {k + 1}/{len(used_views)} photos ({time.monotonic() - started:.0f}s elapsed)…"
        )
        width, height = int(scaled_dims[j, 0]), int(scaled_dims[j, 1])
        image = _load_scaled(views[j].image_path, width, height)
        if gains is not None or corrections is not None:
            adjusted = image.astype(np.float32)
            if gains is not None:
                adjusted *= gains[j].astype(np.float32)
            if corrections is not None:
                sel = pair_label == j
                if sel.any():
                    points = views[j].project(vertices[pair_vertex[sel]])[0] * factors[j]
                    adjusted += texture_color.correction_image(
                        points, pair_values[sel], width, height
                    )
            image = np.clip(adjusted + 0.5, 0, 255).astype(np.uint8)
        for c in np.nonzero(chart_view == j)[0]:
            sx0, sy0 = int(x0[c, 0]), int(x0[c, 1])
            w, h = sizes[c]
            page, px, py = positions[c]
            atlas[page][py : py + h, px : px + w] = image[sy0 : sy0 + h, sx0 : sx0 + w]

    # Per-corner atlas UVs (OBJ convention: v grows upward).
    uvs = np.zeros((m, 3, 2), dtype=np.float32)
    face_page = np.zeros(m, dtype=np.int32)
    untextured = np.nonzero(labels < 0)[0]
    if len(untextured):
        # One 3x3 cell per face, all three corners on its centre texel,
        # painted with the face's mean vertex colour (grey if none).
        bpage, bx, by = positions[-1]
        per_row = _untextured_block(len(untextured)) // 3
        cell_id = np.arange(len(untextured))
        cx = bx + (cell_id % per_row) * 3 + 1
        cy = by + (cell_id // per_row) * 3 + 1
        if vertex_colors is not None and len(vertex_colors) == len(vertices):
            colour = np.clip(
                vertex_colors[faces[untextured]].mean(axis=1) * 255 + 0.5, 0, 255
            ).astype(np.uint8)
        else:
            colour = np.tile(np.array(GREY, dtype=np.uint8), (len(untextured), 1))
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                atlas[bpage][cy + dy, cx + dx] = colour
        uvs[untextured, :, 0] = ((cx + 0.5) / atlas_size)[:, None]
        uvs[untextured, :, 1] = (1.0 - (cy + 0.5) / atlas_size)[:, None]
        face_page[untextured] = bpage
    if len(order):
        chart_of_face = np.repeat(np.arange(n_charts), np.diff(np.append(starts, order.shape[0])))
        face_offset = positions[chart_of_face, 1:] - x0[chart_of_face]  # atlas - scaled image
        pix = uv_src[order] * factors[labels[order]][:, None, :] + face_offset[:, None, :]
        uvs[order, :, 0] = pix[..., 0] / atlas_size
        uvs[order, :, 1] = 1.0 - pix[..., 1] / atlas_size
        face_page[order] = positions[chart_of_face, 0]
    return atlas, uvs, face_page, n_charts, scale


def _load_scaled(path: Path, width: int, height: int) -> np.ndarray:
    from PySide6.QtCore import Qt
    from PySide6.QtGui import QImage

    image = QImage(str(path))
    if image.isNull():
        raise ValueError(f"Could not read undistorted photo {path}")
    if (image.width(), image.height()) != (width, height):
        image = image.scaled(
            width,
            height,
            Qt.AspectRatioMode.IgnoreAspectRatio,
            Qt.TransformationMode.SmoothTransformation,
        )
    image = image.convertToFormat(QImage.Format.Format_RGB888)
    stride = image.bytesPerLine()
    data = np.frombuffer(image.constBits(), dtype=np.uint8, count=stride * height).reshape(
        height, stride
    )
    return data[:, : width * 3].reshape(height, width, 3).copy()


# ----------------------------------------------------------------- output


def page_texture_name(page: int) -> str:
    return TEXTURE_NAME if page == 0 else f"texture_{page}.png"


def _write_outputs(
    output_dir: Path, vertices, faces, uvs, atlas: list[np.ndarray], face_page: np.ndarray
) -> None:
    from PySide6.QtGui import QImage

    for page, image in enumerate(atlas):
        h, w, _ = image.shape
        contiguous = np.ascontiguousarray(image)
        QImage(contiguous.data, w, h, 3 * w, QImage.Format.Format_RGB888).save(
            str(output_dir / page_texture_name(page))
        )

    (output_dir / MTL_NAME).write_text(
        "".join(
            f"newmtl hylomorph_texture_{page}\nKa 1 1 1\nKd 1 1 1\nKs 0 0 0\nillum 1\n"
            f"map_Kd {page_texture_name(page)}\n\n"
            for page in range(len(atlas))
        )
    )
    m = faces.shape[0]
    corner_ids = np.arange(3 * m).reshape(m, 3) + 1
    face_rows = np.stack([faces + 1, corner_ids], axis=2).reshape(m, 6)
    with open(output_dir / OBJ_NAME, "w", encoding="utf-8") as fh:
        fh.write(f"# Hylomorph Studio textured model\nmtllib {MTL_NAME}\n")
        np.savetxt(fh, vertices, fmt="v %.6f %.6f %.6f")
        np.savetxt(fh, uvs.reshape(-1, 2), fmt="vt %.6f %.6f")
        for page in range(len(atlas)):
            rows = face_rows[face_page == page]
            if len(rows):
                fh.write(f"usemtl hylomorph_texture_{page}\n")
                np.savetxt(fh, rows, fmt="f %d/%d %d/%d %d/%d")
    np.savez_compressed(
        output_dir / VIEWPORT_NAME,
        vertices=vertices.astype(np.float32),
        faces=faces.astype(np.int32),
        uvs=uvs,
        face_page=face_page.astype(np.int16),
        pages=np.int32(len(atlas)),
    )
