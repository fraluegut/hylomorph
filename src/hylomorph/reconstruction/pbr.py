"""PBR materials from the photos: a tileable texture set per material,
at real-world scale, ready for Blender's Principled BSDF.

For each material found by `materials`:

1. Exemplars. Sites of that material that are confident, flat (their
   neighbours lie on a plane) and seen closely and frontally in their
   best photo are candidate centres. Around each, a square of the
   surface plane is sampled on a regular 3D grid and projected into that
   photo (lens distortion included; the original photos when the
   alignment used reduced copies), giving a fronto-parallel, undistorted
   patch with a known size in model units — and so in metres when the
   scale is known. A patch is kept only if the surface under the whole
   square is that material and on the plane.
2. Delighting. Shading at the patch's scale (sun gradients, soft
   shadows, vignetting) is divided out; every patch is brought to the
   material's median colour, so exemplars from different photos match.
3. Tiling. Image quilting (Efros & Freeman 2001) on a torus: blocks from
   all exemplars are laid with overlaps, each joined to its neighbours
   along the minimum-error seam, wrapping around the edges so the result
   repeats without a visible border.
4. Maps. Height from the texture's fine detail (dark = recessed), a
   normal map from it (OpenGL convention, as Blender expects), roughness
   from the material kind's typical value modulated by the height, and
   metallic from the kind.

What photos cannot give, honestly: true albedo under unknown light (the
colour is the photo's, delit only at the patch scale) and measured
gloss; roughness and metallic come from the kind, which the user sets.
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

from hylomorph.engines.cancel import CancelToken, check
from hylomorph.reconstruction.materials import KIND_BY_KEY, MaterialMap, SiteFeatures

TEXTURE_PX = 1024
MAX_PATCH_PX = 768
MIN_PATCH_PX = 48
PATCHES_PER_MATERIAL = 8
CANDIDATES = 600
MIN_CONFIDENCE = 0.55
PLANE_NEIGHBOURS = 24
MAX_FLATNESS = 0.08  # smallest / middle singular value of the neighbourhood
MIN_FACING = 0.5
COVERAGE = 0.9
#: Patch side tried first, in metres when the scale is known (else ×voxels).
PATCH_SIDES_M = (1.2, 0.7, 0.4)
PATCH_SIDES_VOXELS = (40, 24, 14)

NORMAL_STRENGTH = {
    "brick": 5.0,
    "stone": 5.0,
    "roof_tile": 5.0,
    "wood": 3.5,
    "gravel": 4.0,
    "vegetation": 3.0,
    "grass": 3.0,
    "concrete": 2.0,
    "plaster": 1.5,
    "asphalt": 2.0,
    "soil": 2.5,
    "sand": 1.5,
    "tile": 1.5,
    "fabric": 2.0,
    "metal": 1.0,
    "plastic": 0.5,
    "glass": 0.2,
    "water": 0.3,
    "other": 2.0,
}

# Seconds: per material (search + quilting + maps), per photo read.
PER_MATERIAL_S = 6.0
PER_PHOTO_S = 0.25


@dataclass
class PbrMaterial:
    name: str
    kind: str
    folder: str
    base_color: tuple[float, float, float]  # linear RGB
    roughness: float
    metallic: float
    normal_strength: float
    tile_size: float  # side of one texture repeat, in model units
    tile_size_m: float | None  # same in metres, when the scale is known
    patches: int  # exemplars used
    texel_mm: float | None  # millimetres per texel, when the scale is known
    maps: dict[str, str] = field(default_factory=dict)  # role -> file name
    note: str = ""


@dataclass
class PbrResult:
    out_dir: Path
    materials: list[PbrMaterial]
    skipped: list[str]


def estimate_seconds(n_materials: int, n_photos: int) -> float:
    return 3.0 + PER_MATERIAL_S * n_materials + PER_PHOTO_S * min(n_photos, 12 * n_materials)


# -- colour --------------------------------------------------------------------


def srgb_to_linear(c: np.ndarray) -> np.ndarray:
    c = np.clip(c, 0, 1)
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def linear_to_srgb(c: np.ndarray) -> np.ndarray:
    c = np.clip(c, 0, 1)
    return np.where(c <= 0.0031308, c * 12.92, 1.055 * c ** (1 / 2.4) - 0.055)


def slug(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9]+", "_", name).strip("_").lower() or "material"


# -- exemplars -------------------------------------------------------------------


def site_planes(centres: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(unit normals, flatness) of every site from its neighbours."""
    from scipy.spatial import cKDTree

    _, idx = cKDTree(centres).query(centres, k=min(PLANE_NEIGHBOURS, len(centres)))
    nb = centres[idx].astype(np.float64)
    nb -= nb.mean(axis=1, keepdims=True)
    cov = np.einsum("nki,nkj->nij", nb, nb)
    values, vectors = np.linalg.eigh(cov)  # ascending
    flatness = np.sqrt(np.maximum(values[:, 0], 0) / np.maximum(values[:, 1], 1e-18))
    return vectors[:, :, 0], flatness


def _frame(normal: np.ndarray, up: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """In-plane axes (u right, v up): v follows the world's up on walls,
    so bricks and planks come out level."""
    v = up - (up @ normal) * normal
    if np.linalg.norm(v) < 0.3:  # floor / roof: any fixed direction
        ref = np.array([1.0, 0.0, 0.0]) if abs(normal[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
        v = ref - (ref @ normal) * normal
    v /= np.linalg.norm(v)
    return np.cross(v, normal), v


@dataclass
class _Candidate:
    site: int
    view: int
    centre: np.ndarray
    u: np.ndarray
    v: np.ndarray
    side: float  # model units
    px: int


def _candidates(
    sites: SiteFeatures,
    mmap: MaterialMap,
    m: int,
    normals,
    flatness,
    cam_centres,
    up,
    side: float,
    pixel_scale: dict[int, float],
    tree,
    max_flatness: float = MAX_FLATNESS,
) -> list[_Candidate]:
    label = mmap.label
    mine = label == m
    conf = mmap.confidence.astype(np.float32)
    # Confident for this material: an absolute bar, or its surer half
    # when the whole material is uncertain (an uncorrected proposal).
    bar = min(MIN_CONFIDENCE, float(np.median(conf[mine]))) if mine.any() else MIN_CONFIDENCE
    ok = mine & (conf >= bar) & (sites.best_view >= 0) & (flatness < max_flatness)
    idx = np.flatnonzero(ok)
    if len(idx) == 0:
        return []
    density = (
        sites.best_scale[idx]
        / sites.voxel
        * np.array([pixel_scale.get(int(v), 1.0) for v in sites.best_view[idx]])
    )
    ray = cam_centres[sites.best_view[idx]] - sites.centres[idx]
    facing = np.abs((ray * normals[idx]).sum(axis=1)) / np.maximum(
        np.linalg.norm(ray, axis=1), 1e-12
    )
    keep = (facing >= MIN_FACING) & (density * side >= MIN_PATCH_PX)
    idx, density, facing = idx[keep], density[keep], facing[keep]
    score = (
        mmap.confidence[idx].astype(np.float64) * np.minimum(density * side, MAX_PATCH_PX) * facing
    )
    order = np.argsort(-score)[:CANDIDATES]
    out = []
    for i in order:
        s = int(idx[i])
        n = normals[s]
        u, v = _frame(n, up)
        out.append(
            _Candidate(
                s,
                int(sites.best_view[s]),
                sites.centres[s].astype(np.float64),
                u,
                v,
                side,
                int(min(MAX_PATCH_PX, density[i] * side)),
            )
        )
    return out


def _covered(c: _Candidate, sites: SiteFeatures, mmap: MaterialMap, m: int, tree) -> bool:
    """The whole square is this material and lies on the plane."""
    t = np.linspace(-0.5, 0.5, 9) * c.side
    grid = c.centre + t[:, None, None] * c.u + t[None, :, None] * c.v
    pts = grid.reshape(-1, 3)
    dist, near = tree.query(pts, k=1, distance_upper_bound=1.6 * sites.voxel)
    found = np.isfinite(dist)
    if found.mean() < COVERAGE:
        return False
    near = near[found]
    normal = np.cross(c.u, c.v)
    off_plane = np.abs((sites.centres[near] - c.centre) @ normal)
    good = (mmap.label[near] == m) & (off_plane < 1.5 * sites.voxel)
    return good.sum() >= COVERAGE * len(pts)


def _sample_patch(
    c: _Candidate, image, camera, pose: np.ndarray, image_scale: float
) -> np.ndarray | None:
    """(px, px, 3) float sRGB 0–1 of the square, rectified."""
    from scipy.ndimage import map_coordinates

    t = (np.arange(c.px) + 0.5) / c.px - 0.5
    # rows go down the image: v decreases
    grid = c.centre + t[None, :, None] * c.side * c.u - t[:, None, None] * c.side * c.v
    pts = grid.reshape(-1, 3)
    cam = pts @ pose[:, :3].T + pose[:, 3]
    if (cam[:, 2] <= 0).any():
        return None
    xy = np.asarray(camera.img_from_cam(cam), dtype=np.float64) * image_scale
    h, w = image.shape[:2]
    if xy[:, 0].min() < 0 or xy[:, 1].min() < 0 or xy[:, 0].max() > w - 1 or xy[:, 1].max() > h - 1:
        return None
    coords = [xy[:, 1] - 0.5, xy[:, 0] - 0.5]
    out = np.stack(
        [map_coordinates(image[..., ch], coords, order=1, mode="nearest") for ch in range(3)],
        axis=-1,
    )
    return out.reshape(c.px, c.px, 3) / 255.0


def delight(patch_linear: np.ndarray) -> np.ndarray:
    """Divide out shading broader than the texture: first a smooth
    quadratic trend of log-luminance (sun gradients, vignetting — exact
    even at the borders), then what is left at about a sixth of the patch
    (soft shadows)."""
    from scipy.ndimage import gaussian_filter

    h, w = patch_linear.shape[:2]
    lum = np.maximum(patch_linear.mean(axis=2), 1e-4)
    y, x = np.mgrid[0:h, 0:w]
    y, x = y / h - 0.5, x / w - 0.5
    basis = np.stack([np.ones_like(x), x, y, x * x, y * y, x * y], axis=-1).reshape(-1, 6)
    log_lum = np.log(lum).reshape(-1)
    step = max(1, len(log_lum) // 20000)
    coef, *_ = np.linalg.lstsq(basis[::step], log_lum[::step], rcond=None)
    trend = np.exp(basis @ coef - coef[0]).reshape(h, w)
    out = patch_linear / trend[..., None]
    lum = out.mean(axis=2)
    low = gaussian_filter(lum, max(h / 6.0, 2.0), mode="reflect")
    gain = np.median(lum) / np.maximum(low, 1e-4)
    return np.clip(out * gain[..., None], 0, 1)


# -- tiling ----------------------------------------------------------------------


def _min_cut(error: np.ndarray) -> np.ndarray:
    """Cheapest top-to-bottom path through (rows, cols) `error`: the column
    of the seam on every row."""
    rows, cols = error.shape
    cost = error.copy()
    for r in range(1, rows):
        prev = cost[r - 1]
        left = np.r_[np.inf, prev[:-1]]
        right = np.r_[prev[1:], np.inf]
        cost[r] += np.minimum(np.minimum(left, prev), right)
    path = np.empty(rows, dtype=np.int64)
    path[-1] = int(np.argmin(cost[-1]))
    for r in range(rows - 2, -1, -1):
        c = path[r + 1]
        lo, hi = max(c - 1, 0), min(c + 2, cols)
        path[r] = lo + int(np.argmin(cost[r, lo:hi]))
    return path


def quilt_tileable(
    sources: list[np.ndarray], out: int, block: int, rng: np.random.Generator, candidates: int = 300
) -> np.ndarray:
    """Tileable texture (about `out` px square) quilted from `sources` (float, each
    at least `block` px): blocks overlap by a sixth, are chosen to match
    what is already laid (and, on the torus, what wraps around), and are
    cut along minimum-error seams."""
    overlap = max(block // 6, 2)
    step = block - overlap
    n = max(out // step, 2)
    size = n * step
    canvas = np.zeros((size, size, 3), dtype=np.float32)
    filled = np.zeros((size, size), dtype=bool)

    # Candidate blocks: random positions in every source.
    pool: list = []
    per = max(candidates // len(sources), 8)
    for src in sources:
        h, w = src.shape[:2]
        ys = rng.integers(0, h - block + 1, per)
        xs = rng.integers(0, w - block + 1, per)
        pool.extend(src[y : y + block, x : x + block] for y, x in zip(ys, xs, strict=True))
    stack = np.stack(pool).astype(np.float32)

    for i in range(n):
        for j in range(n):
            rows = (i * step + np.arange(block)) % size
            cols = (j * step + np.arange(block)) % size
            area = np.ix_(rows, cols)
            old, mask = canvas[area], filled[area]
            if mask.any():
                diff = ((stack - old[None]) ** 2).sum(axis=3) * mask[None]
                err = diff.reshape(len(stack), -1).sum(axis=1)
                best = err.min()
                choices = np.flatnonzero(err <= best * 1.1 + 1e-9)
                k = int(rng.choice(choices))
            else:
                k = int(rng.integers(len(stack)))
            new = stack[k]
            take = np.ones((block, block), dtype=bool)
            if mask.any():
                e = ((new - old) ** 2).sum(axis=2)
                if mask[:, :overlap].all():  # left
                    cut = _min_cut(e[:, :overlap])
                    take &= np.arange(block)[None, :] >= cut[:, None]
                if mask[:, -overlap:].all():  # right (wrapped)
                    cut = _min_cut(e[:, -overlap:][:, ::-1])
                    take &= np.arange(block)[None, ::-1] >= cut[:, None]
                if mask[:overlap, :].all():  # top
                    cut = _min_cut(e[:overlap, :].T)
                    take &= np.arange(block)[:, None] >= cut[None, :]
                if mask[-overlap:, :].all():  # bottom (wrapped)
                    cut = _min_cut(e[-overlap:, :][::-1].T)
                    take &= np.arange(block)[::-1, None] >= cut[None, :]
                take |= ~mask
            canvas[area] = np.where(take[..., None], new, old)
            filled[area] = True
    return canvas  # (n * step) px square: the caller resizes to `out`


def _resize(img: np.ndarray, out: int) -> np.ndarray:
    from scipy.ndimage import zoom

    f = out / img.shape[0]
    return np.clip(zoom(img, (f, f, 1), order=1, grid_mode=True, mode="grid-wrap"), 0, 1)[
        :out, :out
    ]


def offset_blend_tileable(img: np.ndarray) -> np.ndarray:
    """Fallback for small exemplars: blend with a half-shifted copy so the
    edges (taken from the copy's interior) wrap seamlessly."""
    h, w = img.shape[:2]
    rolled = np.roll(img, (h // 2, w // 2), axis=(0, 1))
    y = 1 - np.abs(np.linspace(-1, 1, h))[:, None]
    x = 1 - np.abs(np.linspace(-1, 1, w))[None, :]
    weight = np.clip(np.minimum(y, x) * 3, 0, 1)[..., None]
    return img * weight + rolled * (1 - weight)


# -- maps --------------------------------------------------------------------------


def height_map(albedo_linear: np.ndarray) -> np.ndarray:
    """0–1 height from the texture's detail (dark recesses low), periodic."""
    from scipy.ndimage import gaussian_filter

    lum = albedo_linear.mean(axis=2)
    lum = lum / max(float(np.median(lum)), 1e-4)
    detail = lum - gaussian_filter(lum, lum.shape[0] / 24, mode="wrap")
    detail = gaussian_filter(detail, 0.7, mode="wrap")
    lo, hi = np.percentile(detail, [1, 99])
    return np.clip((detail - lo) / max(hi - lo, 1e-6), 0, 1)


def normal_map(height: np.ndarray, strength: float) -> np.ndarray:
    """OpenGL-convention (green up) normal map, 0–1, periodic."""
    dx = (np.roll(height, -1, axis=1) - np.roll(height, 1, axis=1)) * 0.5
    drow = (np.roll(height, -1, axis=0) - np.roll(height, 1, axis=0)) * 0.5
    n = np.stack([-dx * strength, drow * strength, np.ones_like(height)], axis=-1)
    n /= np.linalg.norm(n, axis=2, keepdims=True)
    return n * 0.5 + 0.5


def roughness_map(height: np.ndarray, base: float) -> np.ndarray:
    return np.clip(base + 0.12 * (0.5 - height), 0.02, 1.0)


def _save_png(path: Path, img: np.ndarray, bits16: bool = False) -> None:
    from PIL import Image

    if img.ndim == 2 and bits16:
        Image.fromarray((np.clip(img, 0, 1) * 65535).astype(np.uint16)).save(path)
        return
    Image.fromarray((np.clip(img, 0, 1) * 255 + 0.5).astype(np.uint8)).save(path)


# -- driver ------------------------------------------------------------------------


def build_pbr(
    sites: SiteFeatures,
    mmap: MaterialMap,
    model_dir: Path,
    image_dir: Path,
    out_dir: Path,
    up: np.ndarray,
    metres_per_unit: float | None = None,
    originals: dict[str, Path] | None = None,
    progress: Callable[[str], None] | None = None,
    cancel_token: CancelToken | None = None,
) -> PbrResult:
    import pycolmap
    from PIL import Image
    from scipy.spatial import cKDTree

    say = progress or (lambda _m: None)
    out_dir.mkdir(parents=True, exist_ok=True)
    up = np.asarray(up, dtype=np.float64) / max(np.linalg.norm(up), 1e-12)
    rec = pycolmap.Reconstruction(str(model_dir))
    by_name = {im.name: im for im in rec.images.values() if im.has_pose}
    views = [by_name.get(name) for name in sites.view_names]
    cam_centres = np.array(
        [np.asarray(v.projection_center()) if v is not None else np.full(3, np.nan) for v in views]
    )

    # Original photos are larger than the model's cameras: a scale per view.
    sources: dict[int, Path] = {}
    pixel_scale: dict[int, float] = {}
    for k, view in enumerate(views):
        if view is None:
            continue
        path = originals.get(view.name) if originals else None
        if path is not None and path.is_file():
            with Image.open(path) as picture:
                width = picture.size[0]
            sources[k], pixel_scale[k] = path, width / view.camera.width
        else:
            sources[k], pixel_scale[k] = image_dir / view.name, 1.0

    say("Measuring how flat the surface is around every site…")
    normals, flatness = site_planes(sites.centres)
    tree = cKDTree(sites.centres)
    check(cancel_token)

    sides = (
        [s / metres_per_unit for s in PATCH_SIDES_M]
        if metres_per_unit
        else [s * sites.voxel for s in PATCH_SIDES_VOXELS]
    )
    rng = np.random.default_rng(0)
    photo_cache: dict[int, np.ndarray] = {}

    def photo(k: int) -> np.ndarray:
        if k not in photo_cache:
            if len(photo_cache) > 6:
                photo_cache.pop(next(iter(photo_cache)))
            with Image.open(sources[k]) as picture:
                photo_cache[k] = np.asarray(picture.convert("RGB"), dtype=np.float32)
        return photo_cache[k]

    results: list[PbrMaterial] = []
    skipped: list[str] = []
    counts = mmap.counts()
    for m, material in enumerate(mmap.materials):
        check(cancel_token)
        say(
            f"Material {m + 1}/{len(mmap.materials)}: {material.name} — looking for clean flat samples"
        )
        if counts[m] == 0:
            skipped.append(f"{material.name}: no points")
            continue
        patches: list[tuple[np.ndarray, float]] = []  # (linear patch, units per px)
        attempts = [(side, MAX_FLATNESS) for side in sides] + [
            (side, 2 * MAX_FLATNESS) for side in sides[1:]
        ]
        for side, max_flat in attempts:
            accepted: list[np.ndarray] = []
            for cand in _candidates(
                sites,
                mmap,
                m,
                normals,
                flatness,
                cam_centres,
                up,
                side,
                pixel_scale,
                tree,
                max_flat,
            ):
                if len(patches) >= PATCHES_PER_MATERIAL:
                    break
                if any(np.linalg.norm(cand.centre - a) < side for a in accepted):
                    continue  # spread the samples out
                if not _covered(cand, sites, mmap, m, tree):
                    continue
                view = views[cand.view]
                assert view is not None  # sources only hold views that exist
                patch = _sample_patch(
                    cand,
                    photo(cand.view),
                    view.camera,
                    view.cam_from_world().matrix(),
                    pixel_scale[cand.view],
                )
                if patch is None:
                    continue
                accepted.append(cand.centre)
                patches.append((delight(srgb_to_linear(patch)), side / cand.px))
            if len(patches) >= 3:
                break
        if not patches:
            skipped.append(f"{material.name}: no flat area large enough was seen closely")
            continue
        results.append(_finish_material(material, patches, out_dir, metres_per_unit, rng, say))
        check(cancel_token)

    manifest = {
        "version": 1,
        "metres_per_unit": metres_per_unit,
        "materials": [asdict(r) for r in results],
        "skipped": skipped,
    }
    (out_dir / "materials.json").write_text(json.dumps(manifest, indent=2))
    return PbrResult(out_dir, results, skipped)


def _finish_material(material, patches, out_dir: Path, metres_per_unit, rng, say) -> PbrMaterial:
    kind = KIND_BY_KEY.get(material.kind, KIND_BY_KEY["other"])
    # One colour for the material: the median of the samples' means.
    means = np.array([p.reshape(-1, 3).mean(axis=0) for p, _ in patches])
    target = np.median(means, axis=0)
    units_per_px = float(np.median([u for _, u in patches]))
    # Bring every sample to that colour and to a common texel size.
    from scipy.ndimage import zoom

    normalised = []
    for p, u in patches:
        p = p * (target / np.maximum(p.reshape(-1, 3).mean(axis=0), 1e-4))
        f = u / units_per_px
        if abs(f - 1) > 0.05:
            p = zoom(p, (f, f, 1), order=1)
        normalised.append(np.clip(p, 0, 1).astype(np.float32))
    smallest = min(p.shape[0] for p in normalised)
    block = int(min(160, max(32, smallest // 2)))
    out_px = TEXTURE_PX
    if smallest >= 2 * block and smallest >= 64:
        say(f"  {material.name}: quilting {len(normalised)} samples into a {out_px} px repeat")
        tile = quilt_tileable(normalised, out_px, block, rng)
        tile_units = units_per_px * tile.shape[0]  # quilting keeps the samples' texel size
        tile = _resize(tile, out_px)
    else:
        tile = offset_blend_tileable(normalised[0])
        tile_units = units_per_px * tile.shape[0]
        tile = _resize(tile, out_px)
    texel = tile_units / out_px
    height = height_map(tile)
    strength = NORMAL_STRENGTH.get(kind.key, 2.0)
    folder = out_dir / slug(material.name)
    folder.mkdir(parents=True, exist_ok=True)
    maps = {
        "base_color": "basecolor.png",
        "normal": "normal.png",
        "roughness": "roughness.png",
        "height": "height.png",
    }
    _save_png(folder / maps["base_color"], linear_to_srgb(tile))
    _save_png(folder / maps["normal"], normal_map(height, strength))
    _save_png(folder / maps["roughness"], roughness_map(height, kind.roughness))
    _save_png(folder / maps["height"], height, bits16=True)
    if kind.metallic > 0:
        maps["metallic"] = "metallic.png"
        _save_png(folder / maps["metallic"], np.full((64, 64), kind.metallic))
    preview = np.concatenate(
        [
            linear_to_srgb(tile),
            normal_map(height, strength),
            np.repeat(roughness_map(height, kind.roughness)[..., None], 3, 2),
        ],
        axis=1,
    )
    _save_png(folder / "preview.png", _resize_rect(preview, 256))
    pbr = PbrMaterial(
        name=material.name,
        kind=kind.key,
        folder=folder.name,
        base_color=tuple(float(c) for c in tile.reshape(-1, 3).mean(axis=0)),  # type: ignore[arg-type]
        roughness=kind.roughness,
        metallic=kind.metallic,
        normal_strength=strength,
        tile_size=float(tile_units),
        tile_size_m=float(tile_units * metres_per_unit) if metres_per_unit else None,
        patches=len(patches),
        texel_mm=float(texel * metres_per_unit * 1000) if metres_per_unit else None,
        maps=maps,
    )
    (folder / "material.json").write_text(json.dumps(asdict(pbr), indent=2))
    return pbr


def _resize_rect(img: np.ndarray, height: int) -> np.ndarray:
    from scipy.ndimage import zoom

    f = height / img.shape[0]
    return np.clip(zoom(img, (f, f, 1), order=1), 0, 1)
