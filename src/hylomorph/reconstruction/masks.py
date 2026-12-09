"""Photo masks, as in Metashape: parts of the photos to leave out.

A mask marks, per photo, what belongs to the subject (kept) and what does
not (sky, background, people walking by, the turntable, a bright window).
Masked parts give no tie points when aligning, no dense points, and no
texture.

Masks are stored one PNG per photo (white = keep, black = masked), at the
photo's own resolution and pixel orientation, in a versioned folder of the
chunk, so undo restores the previous set. They are made:

- **From Model**: the current model rendered from each aligned camera;
  everything it does not cover is masked. Build a rough model, clip it to
  the object (region, delete points), then mask: the next alignment and
  dense cloud see only the object.
- **From Region**: the region box, seen from each camera.
- **From File**: a folder of mask images named after the photos (a
  template such as ``{filename}_mask.png``), as other tools export them.
- **From Alpha**: the photos' own transparency.

Each method can replace the existing masks, add to them (union), keep
only their overlap (intersection) or cut from them (difference), like
Metashape's Import Masks.

COLMAP reads masks as ``<image name>.png`` next to nothing else, at the
size of the image it processes; `write_colmap_masks` and
`undistorted_masks` produce those from the stored set.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from hylomorph.core.chunk import Chunk, staged_names
from hylomorph.engines.cancel import CancelToken, check

METHODS = ("From Model", "From Region", "From File", "From Alpha")
OPERATIONS = ("Replacement", "Union", "Intersection", "Difference")
#: Rendering grid for From Model / Region: long side, in cells.
RENDER_CELLS = 1000
DEFAULT_TEMPLATE = "{filename}_mask.png"


@dataclass
class MaskResult:
    masks_dir: Path
    photos: int  # photos with a mask
    changed: int
    kept_share: float  # mean share of each photo kept
    method: str
    operation: str
    missing: int = 0  # photos the method could not mask (no file, not aligned…)


# ----------------------------------------------------------------- storage


def mask_path(masks_dir: Path, image_id: str) -> Path:
    return Path(masks_dir) / f"{image_id}.png"


def load_mask(masks_dir: str | Path | None, image_id: str) -> np.ndarray | None:
    """Bool array (True = keep) at the photo's resolution, or None."""
    if not masks_dir:
        return None
    path = mask_path(Path(masks_dir), image_id)
    if not path.is_file():
        return None
    from PIL import Image as PILImage

    with PILImage.open(path) as im:
        return np.asarray(im.convert("L")) > 127


def save_mask(masks_dir: Path, image_id: str, keep: np.ndarray) -> None:
    from PIL import Image as PILImage

    Path(masks_dir).mkdir(parents=True, exist_ok=True)
    PILImage.fromarray(np.where(keep, 255, 0).astype(np.uint8)).convert("1").save(
        mask_path(masks_dir, image_id)
    )


def masked_ids(masks_dir: str | Path | None) -> set[str]:
    if not masks_dir or not Path(masks_dir).is_dir():
        return set()
    return {p.stem for p in Path(masks_dir).glob("*.png")}


def photo_size(chunk: Chunk, image_id: str) -> tuple[int, int]:
    image = chunk.images[image_id]
    if image.width and image.height:
        return int(image.width), int(image.height)
    from PIL import Image as PILImage

    with PILImage.open(image.path) as im:
        return im.size


def alignment_names(chunk: Chunk) -> dict[str, str]:
    """COLMAP image name -> image id, as the current alignment named them
    (the photo set's file names, or the staged originals)."""
    photo_set = (
        chunk.photo_sets.get(chunk.alignment_photo_set) if chunk.alignment_photo_set else None
    )
    names = dict(photo_set.files) if photo_set is not None else staged_names(chunk)
    return {name: image_id for image_id, name in names.items()}


def _resize(keep: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    if keep.shape[1] == size[0] and keep.shape[0] == size[1]:
        return keep
    from PIL import Image as PILImage

    im = PILImage.fromarray(keep.astype(np.uint8) * 255).resize(size, PILImage.Resampling.NEAREST)
    return np.asarray(im) > 127


def write_colmap_masks(
    chunk: Chunk,
    masks_dir: str | Path,
    out_dir: Path,
    names: dict[str, str],
    image_dir: Path | None = None,
) -> int:
    """Masks for COLMAP feature extraction: `out_dir/<name>.png` for each
    image name -> id in `names`, at the size of the image COLMAP will read
    from `image_dir` (a reduced photo set has smaller images)."""
    from PIL import Image as PILImage

    out_dir.mkdir(parents=True, exist_ok=True)
    count = 0
    for name, image_id in names.items():
        keep = load_mask(masks_dir, image_id)
        if keep is None:
            continue
        size = (keep.shape[1], keep.shape[0])
        if image_dir is not None and (image_dir / name).exists():
            with PILImage.open(image_dir / name) as im:
                size = im.size
        PILImage.fromarray(np.where(_resize(keep, size), 255, 0).astype(np.uint8)).save(
            out_dir / f"{name}.png"
        )
        count += 1
    return count


def undistorted_masks(
    chunk: Chunk,
    masks_dir: str | Path,
    model_dir: Path,
    undistorted_model_dir: Path,
    sizes: dict[str, tuple[int, int]] | None = None,
    max_side: int | None = None,
) -> dict[str, np.ndarray]:
    """Masks carried into undistorted images (dense / texture): image name
    -> bool array at the undistorted camera's size, or at `sizes[name]`
    (e.g. the depth maps' size) when given, shrunk to `max_side`."""
    import pycolmap

    names = alignment_names(chunk)
    original = pycolmap.Reconstruction(str(model_dir))
    undistorted = pycolmap.Reconstruction(str(undistorted_model_dir))
    by_name = {im.name: im for im in original.images.values()}
    out: dict[str, np.ndarray] = {}
    for image in undistorted.images.values():
        image_id = names.get(image.name)
        source = by_name.get(image.name)
        if image_id is None or source is None:
            continue
        keep = load_mask(masks_dir, image_id)
        if keep is None:
            continue
        cam_u, cam_o = image.camera, source.camera
        w, h = (
            sizes.get(image.name, (cam_u.width, cam_u.height))
            if sizes
            else (cam_u.width, cam_u.height)
        )
        if max_side and max(w, h) > max_side:
            f = max_side / max(w, h)
            w, h = max(round(w * f), 1), max(round(h * f), 1)
        sx, sy = cam_u.width / w, cam_u.height / h
        ys, xs = np.mgrid[0:h, 0:w]
        pix = np.stack([(xs.ravel() + 0.5) * sx - 0.5, (ys.ravel() + 0.5) * sy - 0.5], axis=1)
        rays = np.asarray(cam_u.cam_from_img(pix), dtype=np.float64)
        rays = np.concatenate([rays[:, :2], np.ones((len(rays), 1))], axis=1)
        src = np.asarray(cam_o.img_from_cam(rays), dtype=np.float64)
        # stored mask -> original camera resolution scale
        mx = keep.shape[1] / cam_o.width
        my = keep.shape[0] / cam_o.height
        u = np.clip(((src[:, 0] + 0.5) * mx).astype(np.int64), 0, keep.shape[1] - 1)
        v = np.clip(((src[:, 1] + 0.5) * my).astype(np.int64), 0, keep.shape[0] - 1)
        out[image.name] = keep[v, u].reshape(h, w)
    return out


def write_png_masks(masks: dict[str, np.ndarray], out_dir: Path) -> int:
    from PIL import Image as PILImage

    out_dir.mkdir(parents=True, exist_ok=True)
    for name, keep in masks.items():
        PILImage.fromarray(np.where(keep, 255, 0).astype(np.uint8)).save(out_dir / f"{name}.png")
    return len(masks)


# --------------------------------------------------------------- generation


def _render_coverage(
    triangles_v: np.ndarray,
    triangles_f: np.ndarray,
    chunk: Chunk,
    model_dir: Path,
    image_ids: set[str],
    dilate_px: int,
    say: Callable[[str], None],
    cancel_token: CancelToken | None,
) -> dict[str, np.ndarray]:
    """Per aligned photo: True where the given surface covers the photo."""
    import open3d as o3d
    import pycolmap
    from PIL import Image as PILImage
    from PIL import ImageFilter

    scene = o3d.t.geometry.RaycastingScene()
    scene.add_triangles(
        o3d.core.Tensor(np.asarray(triangles_v, dtype=np.float32)),
        o3d.core.Tensor(np.asarray(triangles_f, dtype=np.uint32)),
    )
    names = alignment_names(chunk)
    rec = pycolmap.Reconstruction(str(model_dir))
    images = [im for im in rec.images.values() if im.has_pose and names.get(im.name) in image_ids]
    out: dict[str, np.ndarray] = {}
    for k, image in enumerate(images):
        check(cancel_token)
        if k % 10 == 0:
            say(f"Rendering masks: {k + 1}/{len(images)} photos")
        cam = image.camera
        step = max(max(cam.width, cam.height) / RENDER_CELLS, 1.0)
        gw, gh = max(int(cam.width / step), 1), max(int(cam.height / step), 1)
        ys, xs = np.mgrid[0:gh, 0:gw]
        pix = np.stack(
            [(xs.ravel() + 0.5) * cam.width / gw, (ys.ravel() + 0.5) * cam.height / gh], axis=1
        )
        local = np.asarray(cam.cam_from_img(pix), dtype=np.float64)
        local = np.concatenate([local[:, :2], np.ones((len(local), 1))], axis=1)
        pose = image.cam_from_world().matrix()
        rot = pose[:, :3]
        world = local @ rot  # R^T applied to row vectors
        world /= np.linalg.norm(world, axis=1, keepdims=True)
        centre = np.broadcast_to(np.asarray(image.projection_center()), world.shape)
        rays = np.concatenate([centre, world], axis=1).astype(np.float32)
        hit = np.isfinite(scene.cast_rays(o3d.core.Tensor(rays))["t_hit"].numpy()).reshape(gh, gw)
        image_id = names[image.name]
        size = photo_size(chunk, image_id)
        im = PILImage.fromarray(hit.astype(np.uint8) * 255)
        if dilate_px > 0:  # grow on the coarse grid: one cell is ~`step` camera pixels
            cells = max(1, round(dilate_px * cam.width / size[0] / step))
            im = im.filter(ImageFilter.MaxFilter(2 * min(cells, 12) + 1))
        out[image_id] = np.asarray(im.resize(size, PILImage.Resampling.NEAREST)) > 127
    return out


def box_mesh(corners: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Triangles of a box from its 8 corners (index bits: x, y, z)."""
    faces = np.array(
        [
            [0, 1, 3],
            [0, 3, 2],
            [4, 6, 7],
            [4, 7, 5],  # z = 0, z = 1  (corner bits: x=1, y=2, z=4)
            [0, 4, 5],
            [0, 5, 1],
            [2, 3, 7],
            [2, 7, 6],
            [0, 2, 6],
            [0, 6, 4],
            [1, 5, 7],
            [1, 7, 3],
        ]
    )
    return np.asarray(corners, dtype=np.float64), faces


def from_model(
    chunk, mesh_path, model_dir, image_ids, dilate_px=4, progress=None, cancel_token=None
):
    import open3d as o3d

    mesh = o3d.io.read_triangle_mesh(str(mesh_path))
    return _render_coverage(
        np.asarray(mesh.vertices),
        np.asarray(mesh.triangles),
        chunk,
        model_dir,
        image_ids,
        dilate_px,
        progress or (lambda _m: None),
        cancel_token,
    )


def from_region(
    chunk, corners, model_dir, image_ids, dilate_px=0, progress=None, cancel_token=None
):
    v, f = box_mesh(corners)
    return _render_coverage(
        v, f, chunk, model_dir, image_ids, dilate_px, progress or (lambda _m: None), cancel_token
    )


def from_files(
    chunk: Chunk, folder: Path, template: str, image_ids: Iterable[str], invert: bool = False
) -> dict[str, np.ndarray]:
    """Masks from image files named by `template`: {filename} = photo name
    without extension, {name} = with it. Dark pixels are masked (or light
    ones with `invert`)."""
    from PIL import Image as PILImage

    out: dict[str, np.ndarray] = {}
    for image_id in image_ids:
        photo = chunk.images[image_id].path
        path = Path(folder) / template.format(filename=photo.stem, name=photo.name)
        if not path.is_file():
            continue
        with PILImage.open(path) as im:
            if im.mode in ("RGBA", "LA"):
                grey = np.asarray(im.getchannel("A"))
            else:
                grey = np.asarray(im.convert("L"))
        keep = grey > 127
        if invert:
            keep = ~keep
        out[image_id] = _resize(keep, photo_size(chunk, image_id))
    return out


def from_alpha(chunk: Chunk, image_ids: Iterable[str]) -> dict[str, np.ndarray]:
    from PIL import Image as PILImage

    out: dict[str, np.ndarray] = {}
    for image_id in image_ids:
        with PILImage.open(chunk.images[image_id].path) as im:
            if "A" not in im.getbands():
                continue
            out[image_id] = np.asarray(im.getchannel("A")) > 127
    return out


def combine(old: np.ndarray | None, new: np.ndarray, operation: str) -> np.ndarray:
    if old is None or operation == "Replacement":
        return new
    if old.shape != new.shape:
        old = _resize(old, (new.shape[1], new.shape[0]))
    # Masks keep (True) the subject: union of *masked* parts = intersection of kept.
    if operation == "Union":
        return old & new
    if operation == "Intersection":
        return old | new
    if operation == "Difference":
        return old | ~new
    raise ValueError(operation)


def import_masks(
    chunk: Chunk,
    method: str,
    out_dir: Path,
    operation: str = "Replacement",
    image_ids: Iterable[str] | None = None,
    model_dir: Path | None = None,
    mesh_path: Path | None = None,
    region_corners: np.ndarray | None = None,
    folder: Path | None = None,
    template: str = DEFAULT_TEMPLATE,
    invert: bool = False,
    dilate_px: int = 4,
    progress: Callable[[str], None] | None = None,
    cancel_token: CancelToken | None = None,
) -> MaskResult:
    """Make masks by `method` for `image_ids` (default: every photo), merge
    them with the chunk's current masks by `operation`, and write the
    whole set into the new folder `out_dir`."""
    import shutil

    say = progress or (lambda _m: None)
    ids = set(image_ids) if image_ids is not None else set(chunk.images)
    if method == "From Model":
        if mesh_path is None or model_dir is None:
            raise ValueError("Masks from the model need a model and an alignment")
        new = from_model(chunk, mesh_path, model_dir, ids, dilate_px, say, cancel_token)
    elif method == "From Region":
        if region_corners is None or model_dir is None:
            raise ValueError("Masks from the region need the region box and an alignment")
        new = from_region(chunk, region_corners, model_dir, ids, dilate_px, say, cancel_token)
    elif method == "From File":
        if folder is None:
            raise ValueError("Choose the folder with the mask files")
        say(f"Reading mask files from {folder}…")
        new = from_files(chunk, folder, template, ids, invert)
    elif method == "From Alpha":
        say("Reading the photos' alpha channel…")
        new = from_alpha(chunk, ids)
    else:
        raise ValueError(method)
    check(cancel_token)

    out_dir.mkdir(parents=True, exist_ok=True)
    previous = Path(chunk.masks_dir) if chunk.masks_dir else None
    if previous is not None and previous.is_dir():
        for path in previous.glob("*.png"):
            if path.stem in chunk.images and path.stem not in new:
                shutil.copy2(path, out_dir / path.name)  # untouched photos keep their masks
    kept = []
    for i, (image_id, keep) in enumerate(new.items()):
        check(cancel_token)
        if i % 20 == 0:
            say(f"Saving masks: {i + 1}/{len(new)} photos")
        merged = combine(load_mask(previous, image_id), keep, operation)
        save_mask(out_dir, image_id, merged)
        kept.append(float(merged.mean()))
    total = len(masked_ids(out_dir))
    say(f"{len(new)} masks made ({method}, {operation.lower()}); {total} photos now have a mask")
    return MaskResult(
        out_dir,
        total,
        len(new),
        float(np.mean(kept)) if kept else 1.0,
        method,
        operation,
        missing=len(ids) - len(new),
    )


def preview(photo_path: Path, keep: np.ndarray | None, size: int = 320) -> np.ndarray:
    """RGB thumbnail with the masked part darkened and tinted, for display."""
    from PIL import Image as PILImage

    with PILImage.open(photo_path) as im:
        im.draft("RGB", (size * 2, size * 2))
        im = im.convert("RGB")
        full = im.size
        im.thumbnail((size, size))
        rgb = np.asarray(im).astype(np.float32)
    if keep is not None:
        k = _resize(keep, (rgb.shape[1], rgb.shape[0])) if keep.shape[:2] != rgb.shape[:2] else keep
        dark = rgb * 0.25 + np.array([60, 0, 70], np.float32) * 0.5
        rgb = np.where(k[..., None], rgb, dark)
    del full
    return np.clip(rgb, 0, 255).astype(np.uint8)
