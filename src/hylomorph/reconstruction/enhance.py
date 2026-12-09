"""Photo enhancement before photogrammetry, in two branches.

Making a photo *look* better does not make it better for photogrammetry:
a network that invents detail (super-resolution, aggressive deblurring)
invents it differently in each photo, and those differences become false
matches and false geometry. So the enhanced photos go to one of two
branches, never silently mixed:

- **geometric**: used by Align Photos and the dense cloud. By default
  only low-risk steps are offered: evening out exposure and colour across
  the photos, lifting dark photos, and removing noise.
- **visual**: used only for the texture. Anything is allowed, including
  deblurring and super-resolution ×2 / ×4; the geometry is never computed
  from these photos.

Steps, in this order:

=================  ==========================================  ==========
Step               Method                                      Risk
=================  ==========================================  ==========
illumination       per-photo gain to the set's median colour   low
low light          CLAHE on lightness (dark photos only)       low
denoise            SCUNet / Restormer (real noise)             low
deblur             Restormer (motion or defocus)               medium
super-resolution   Real-ESRGAN ×2 / ×4, SwinIR ×4              high
=================  ==========================================  ==========

The networks are loaded with spandrel (MIT), Restormer with its own
module (restormer.py, MIT); their weights are
downloaded once from their authors' GitHub releases into the cache, each
under its own licence (listed in MODELS). Big photos are processed in
overlapping tiles so any size fits the GPU.

`consistency()` measures what a branch did to the geometry: for pairs of
photos that see the same points, SIFT matches on the original and on the
enhanced photos are checked against the epipolar geometry of the
alignment (from the original photos). Fewer matches agreeing with the
known cameras means the enhancement made the photos disagree.

The originals are never modified: the result is a new photo set (with
the EXIF copied), like a photo copy.
"""

from __future__ import annotations

import io
import json
import shutil
import time
import urllib.request
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING
from uuid import uuid4

import numpy as np

from hylomorph.engines.cancel import CancelToken, check

if TYPE_CHECKING:
    from hylomorph.core.chunk import PhotoSet

ProgressCallback = Callable[[str], None]

BRANCHES = ("geometric", "visual")
RISK = {
    "illumination": "low",
    "low_light": "low",
    "denoise": "low",
    "deblur": "medium",
    "super_resolution": "high",
}
#: Steps allowed in the geometric branch unless the user takes the risk.
GEOMETRIC_SAFE = frozenset({"illumination", "low_light", "denoise"})
TILE = 512
OVERLAP = 32
JPEG_QUALITY = 95


@dataclass(frozen=True)
class Model:
    task: str
    url: str
    licence: str
    source: str
    scale: int = 1


MODELS: dict[str, Model] = {
    "SCUNet (real noise)": Model(
        "denoise",
        "https://github.com/cszn/KAIR/releases/download/v1.0/scunet_color_real_psnr.pth",
        "Apache-2.0",
        "https://github.com/cszn/SCUNet",
    ),
    "Restormer (real noise)": Model(
        "denoise",
        "https://github.com/swz30/Restormer/releases/download/v1.0/real_denoising.pth",
        "MIT",
        "https://github.com/swz30/Restormer",
    ),
    "Restormer (motion blur)": Model(
        "deblur",
        "https://github.com/swz30/Restormer/releases/download/v1.0/motion_deblurring.pth",
        "MIT",
        "https://github.com/swz30/Restormer",
    ),
    "Restormer (defocus blur)": Model(
        "deblur",
        "https://github.com/swz30/Restormer/releases/download/v1.0/single_image_defocus_deblurring.pth",
        "MIT",
        "https://github.com/swz30/Restormer",
    ),
    "Real-ESRGAN ×2": Model(
        "super_resolution",
        "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.1/RealESRGAN_x2plus.pth",
        "BSD-3-Clause",
        "https://github.com/xinntao/Real-ESRGAN",
        2,
    ),
    "Real-ESRGAN ×4": Model(
        "super_resolution",
        "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.1.0/RealESRGAN_x4plus.pth",
        "BSD-3-Clause",
        "https://github.com/xinntao/Real-ESRGAN",
        4,
    ),
    "SwinIR ×4 (real)": Model(
        "super_resolution",
        "https://github.com/JingyunLiang/SwinIR/releases/download/v0.0/"
        "003_realSR_BSRGAN_DFO_s64w8_SwinIR-M_x4_GAN.pth",
        "Apache-2.0",
        "https://github.com/JingyunLiang/SwinIR",
        4,
    ),
}


#: Seconds per megapixel of a network's input (RTX 4080, measured on 154
#: drone photos at 1600 px: SCUNet 5.4 min, Restormer motion 16.7 min,
#: Real-ESRGAN ×2 6.9 min, illumination alone 1.7 min). Restormer's two
#: other weights share its architecture; ×4 networks work at the full
#: input size (×2 unshuffles it first); SwinIR is a guess until measured.
NETWORK_S_PER_MEGAPIXEL = {
    "SCUNet (real noise)": 0.75,
    "Restormer (real noise)": 3.0,
    "Restormer (motion blur)": 3.0,
    "Restormer (defocus blur)": 3.0,
    "Real-ESRGAN ×2": 1.05,
    "Real-ESRGAN ×4": 4.2,
    "SwinIR ×4 (real)": 8.0,
}
#: Reading the original, resizing and writing the result, per photo.
PHOTO_IO_S = 0.6
WRITE_S_PER_MEGAPIXEL = 0.03
#: The consistency check (SIFT on pairs of photos), per photo.
CHECK_S_PER_PHOTO = 0.4


def estimate_seconds(
    settings: EnhanceSettings, photos: int, width: int, height: int, check: bool = False
) -> float:
    """Time to enhance `photos` photos of width x height."""
    longest = max(width, height, 1)
    scale = (
        1.0
        if settings.work_size <= 0 or longest <= settings.work_size
        else settings.work_size / longest
    )
    megapixels = width * height * scale * scale / 1e6
    per_photo = PHOTO_IO_S + (0.1 * megapixels if settings.low_light else 0.0)
    for task in ("denoise", "deblur", "super_resolution"):
        name = getattr(settings, task)
        if not name:
            continue
        per_photo += NETWORK_S_PER_MEGAPIXEL.get(name, 3.0) * megapixels
        if task == "super_resolution":
            megapixels *= MODELS[name].scale ** 2 if name in MODELS else 4
    per_photo += WRITE_S_PER_MEGAPIXEL * megapixels
    return 5.0 + photos * (per_photo + (CHECK_S_PER_PHOTO if check else 0.0))


def models_for(task: str) -> list[str]:
    return [name for name, m in MODELS.items() if m.task == task]


@dataclass
class EnhanceSettings:
    branch: str = "geometric"
    illumination: bool = True
    low_light: bool = False
    denoise: str = ""  # a MODELS name, or "" for none
    deblur: str = ""
    super_resolution: str = ""
    #: Longest side the photos are brought to before the networks (-1: as they are).
    work_size: int = 3200
    #: Let the geometric branch use deblurring / super-resolution anyway.
    allow_risky: bool = False

    def steps(self) -> list[str]:
        out = []
        if self.illumination:
            out.append("illumination")
        if self.low_light:
            out.append("low light")
        for task in ("denoise", "deblur", "super_resolution"):
            name = getattr(self, task)
            if name:
                out.append(name)
        return out

    def problems(self) -> list[str]:
        out = []
        if self.branch not in BRANCHES:
            out.append(f"branch must be one of {', '.join(BRANCHES)}")
        for task in ("denoise", "deblur", "super_resolution"):
            name = getattr(self, task)
            if name and (name not in MODELS or MODELS[name].task != task):
                out.append(f"{name!r} is not a {task.replace('_', ' ')} model")
            if (
                name
                and self.branch == "geometric"
                and task not in GEOMETRIC_SAFE
                and not self.allow_risky
            ):
                out.append(
                    f"{task.replace('_', ' ')} invents detail differently in each photo: "
                    "use it in the visual branch (texture), or allow risky steps"
                )
        if not self.steps():
            out.append("choose at least one step")
        return out


@dataclass
class EnhanceResult:
    photo_set: PhotoSet
    report_path: Path
    seconds: float
    photos: int
    scale: float  # output size / work size
    peak_vram_mb: float
    steps: str
    #: Consistency.summary() against the alignment, when checked.
    consistency: dict | None = None


# ------------------------------------------------------------------ models


def cache_dir() -> Path:
    return Path.home() / ".cache" / "hylomorph" / "models"


def weights(name: str, say: ProgressCallback | None = None) -> Path:
    """The model's weights, downloaded once."""
    model = MODELS[name]
    target = cache_dir() / model.url.rsplit("/", 1)[-1]
    if target.exists() and target.stat().st_size > 0:
        return target
    target.parent.mkdir(parents=True, exist_ok=True)
    if say:
        say(f"Downloading {name} ({model.licence}, {model.source})…")
    partial = target.with_suffix(".part")
    with urllib.request.urlopen(model.url, timeout=60) as response, open(partial, "wb") as f:
        shutil.copyfileobj(response, f)
    partial.rename(target)
    return target


def load_model(name: str, say: ProgressCallback | None = None):
    import torch

    if name.startswith("Restormer"):
        from hylomorph.reconstruction.restormer import RestormerModel

        return RestormerModel(weights(name, say), "cuda" if torch.cuda.is_available() else "cpu")
    import spandrel

    descriptor = spandrel.ModelLoader(
        device="cuda" if torch.cuda.is_available() else "cpu"
    ).load_from_file(str(weights(name, say)))
    descriptor.eval()
    if torch.cuda.is_available() and descriptor.supports_half:
        descriptor.half()
    return descriptor


def run_tiled(descriptor, image: np.ndarray, cancel_token: CancelToken | None = None) -> np.ndarray:
    """Apply a model to an RGB float image (H, W, 3) in [0, 1], in
    overlapping tiles; returns (H·s, W·s, 3)."""
    import torch

    scale = int(descriptor.scale)
    h, w = image.shape[:2]
    out = np.zeros((h * scale, w * scale, 3), np.float32)
    device = descriptor.device
    dtype = descriptor.dtype
    step = TILE - 2 * OVERLAP
    multiple = int(getattr(descriptor.size_requirements, "multiple_of", 1) or 1)
    with torch.inference_mode():
        for y0 in range(0, h, step):
            for x0 in range(0, w, step):
                check(cancel_token)
                # tile with margins, cut to the image
                ya, yb = max(0, y0 - OVERLAP), min(h, y0 + step + OVERLAP)
                xa, xb = max(0, x0 - OVERLAP), min(w, x0 + step + OVERLAP)
                tile = image[ya:yb, xa:xb]
                th, tw = tile.shape[:2]
                ph, pw = (-th) % multiple, (-tw) % multiple
                if ph or pw:
                    tile = np.pad(tile, ((0, ph), (0, pw), (0, 0)), mode="reflect")
                tensor = torch.from_numpy(np.ascontiguousarray(tile.transpose(2, 0, 1)))[None].to(
                    device, dtype
                )
                result = descriptor(tensor)[0].float().clamp(0, 1).cpu().numpy().transpose(1, 2, 0)
                result = result[: th * scale, : tw * scale]
                # keep the tile's centre (its margins overlap the neighbours)
                cy0, cx0 = (y0 - ya) * scale, (x0 - xa) * scale
                cy1 = cy0 + (min(h, y0 + step) - y0) * scale
                cx1 = cx0 + (min(w, x0 + step) - x0) * scale
                out[
                    y0 * scale : min(h, y0 + step) * scale, x0 * scale : min(w, x0 + step) * scale
                ] = result[cy0:cy1, cx0:cx1]
    return out


# ------------------------------------------------------- classical steps


def _thumb_stats(path: Path) -> np.ndarray:
    """Mean linear RGB of a small copy."""
    from PIL import Image as PILImage

    with PILImage.open(path) as photo:
        photo.draft("RGB", (256, 256))
        small = np.asarray(photo.convert("RGB").resize((128, 128)), np.float32) / 255.0
    return _linear(small).reshape(-1, 3).mean(axis=0)


def _linear(c: np.ndarray) -> np.ndarray:
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def _srgb(c: np.ndarray) -> np.ndarray:
    c = np.clip(c, 0, 1)
    return np.where(c <= 0.0031308, 12.92 * c, 1.055 * c ** (1 / 2.4) - 0.055)


def equalize(image: np.ndarray, mean: np.ndarray, target: np.ndarray) -> np.ndarray:
    """Per-channel gain (in linear light) bringing the photo's mean colour
    to the set's: exposure and white balance evened out. Gains are
    limited to ×0.5–×2."""
    gain = np.clip(target / np.maximum(mean, 1e-4), 0.5, 2.0)
    return _srgb(_linear(image) * gain)


def lift_low_light(image: np.ndarray) -> np.ndarray:
    """Local contrast on lightness (CLAHE) for dark photos; colours kept."""
    import cv2

    lab = cv2.cvtColor((np.clip(image, 0, 1) * 255).astype(np.uint8), cv2.COLOR_RGB2LAB)
    if lab[..., 0].mean() > 0.45 * 255:
        return image  # not dark
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    lab[..., 0] = clahe.apply(lab[..., 0])
    return cv2.cvtColor(lab, cv2.COLOR_LAB2RGB).astype(np.float32) / 255.0


# --------------------------------------------------------------- running


def _names(chunk) -> dict[str, str]:
    """image id -> file name: the alignment's names when the chunk is
    aligned (so the texture can use the set), else new ones."""
    from hylomorph.core.chunk import staged_names
    from hylomorph.core.photo_sets import _file_names

    if chunk.alignment_photo_set in chunk.photo_sets:
        return dict(chunk.photo_sets[chunk.alignment_photo_set].files)
    if chunk.sparse_model_dir:
        return staged_names(chunk)
    return _file_names(chunk)


def _read(path: Path, work_size: int) -> tuple[np.ndarray, bytes | None, bytes | None]:
    from PIL import Image as PILImage

    with PILImage.open(path) as photo:
        exif, icc = photo.info.get("exif"), photo.info.get("icc_profile")
        photo = photo.convert("RGB")
        if work_size > 0 and max(photo.size) > work_size:
            photo.thumbnail((work_size, work_size), PILImage.Resampling.LANCZOS)
        return np.asarray(photo, np.float32) / 255.0, exif, icc


def _write(image: np.ndarray, path: Path, exif: bytes | None, icc: bytes | None) -> int:
    from PIL import Image as PILImage

    out = io.BytesIO()
    kwargs: dict = {"quality": JPEG_QUALITY, "subsampling": 0}
    if exif:
        kwargs["exif"] = exif
    if icc:
        kwargs["icc_profile"] = icc
    PILImage.fromarray((np.clip(image, 0, 1) * 255 + 0.5).astype(np.uint8)).save(
        out, "JPEG", **kwargs
    )
    path.write_bytes(out.getvalue())
    return len(out.getvalue())


def enhance_image(
    image: np.ndarray,
    settings: EnhanceSettings,
    models: dict,
    stats: tuple | None = None,
    cancel_token: CancelToken | None = None,
) -> np.ndarray:
    """One photo through the chosen steps. `models`: task -> loaded model;
    `stats`: (this photo's mean, the set's target) for illumination."""
    if settings.illumination and stats is not None:
        image = equalize(image, *stats)
    if settings.low_light:
        image = lift_low_light(image)
    for task in ("denoise", "deblur", "super_resolution"):
        if task in models:
            image = run_tiled(models[task], image, cancel_token)
    return image.astype(np.float32)


def enhance_chunk(
    chunk,
    root_dir: Path,
    settings: EnhanceSettings | None = None,
    progress: ProgressCallback | None = None,
    cancel_token: CancelToken | None = None,
    image_ids: list[str] | None = None,
) -> EnhanceResult:
    """Enhance the chunk's photos into a new photo set under `root_dir`."""
    from hylomorph.core.chunk import PhotoSet

    say = progress or (lambda _m: None)
    s = settings or EnhanceSettings()
    problems = s.problems()
    if problems:
        raise ValueError("; ".join(problems))
    started = time.monotonic()
    images = [img for img in chunk.images.values() if image_ids is None or img.id in image_ids]
    names = _names(chunk)
    set_id = uuid4().hex[:8]
    directory = root_dir / set_id
    partial = root_dir / f"{set_id}.part"
    partial.mkdir(parents=True, exist_ok=True)
    models: dict = {}
    peak = 0.0
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
    except ImportError:
        torch = None
    try:
        for task in ("denoise", "deblur", "super_resolution"):
            name = getattr(s, task)
            if name:
                if torch is None:
                    raise RuntimeError("The enhancement networks need PyTorch: uv sync --extra ai")
                say(f"Loading {name}…")
                models[task] = load_model(name, say)
        target = None
        means: dict[str, np.ndarray] = {}
        if s.illumination:
            say("Measuring exposure and colour of every photo…")
            for image in images:
                check(cancel_token)
                means[image.id] = _thumb_stats(image.path)
            target = np.median(np.array(list(means.values())), axis=0)
        total, scale = 0, 1.0
        for k, image in enumerate(images, 1):
            check(cancel_token)
            pixels, exif, icc = _read(image.path, s.work_size)
            stats = (means[image.id], target) if target is not None else None
            out = enhance_image(pixels, s, models, stats, cancel_token)
            scale = out.shape[1] / pixels.shape[1]
            total += _write(out, partial / names[image.id], exif, icc)
            elapsed = time.monotonic() - started
            say(
                f"Enhancing: {k}/{len(images)} photos ({elapsed:.0f}s elapsed, "
                f"~{elapsed / k * (len(images) - k):.0f}s remaining)…"
            )
        if torch is not None and torch.cuda.is_available():
            peak = torch.cuda.max_memory_allocated() / 2**20
    except BaseException:
        shutil.rmtree(partial, ignore_errors=True)
        raise
    finally:
        models.clear()
        if torch is not None and torch.cuda.is_available():
            torch.cuda.empty_cache()
    partial.rename(directory)
    steps = ", ".join(s.steps())
    label = f"Enhanced ({s.branch}): {steps}"
    photo_set = PhotoSet(
        id=set_id,
        label=label,
        kind="enhanced",
        branch=s.branch,
        operations=s.steps(),
        max_size=-1 if s.work_size <= 0 else int(s.work_size * scale),
        jpeg_quality=JPEG_QUALITY,
        directory=str(directory),
        total_bytes=total,
        files={img.id: names[img.id] for img in images},
    )
    seconds = time.monotonic() - started
    report = directory / "enhancement.json"
    report.write_text(
        json.dumps(
            {
                "settings": asdict(s),
                "steps": s.steps(),
                "photos": len(images),
                "seconds": round(seconds, 1),
                "peak_vram_mb": round(peak, 1),
                "scale": scale,
                "models": {
                    getattr(s, t): {
                        "licence": MODELS[getattr(s, t)].licence,
                        "source": MODELS[getattr(s, t)].source,
                        "url": MODELS[getattr(s, t)].url,
                    }
                    for t in ("denoise", "deblur", "super_resolution")
                    if getattr(s, t)
                },
            },
            indent=1,
        )
    )
    say(
        f"Done: {len(images)} photos in {seconds / 60:.1f} min"
        + (f", up to {peak:,.0f} MB of GPU memory" if peak else "")
        + "."
    )
    return EnhanceResult(photo_set, report, seconds, len(images), scale, peak, steps)


# ----------------------------------------------------------- consistency


@dataclass
class PairCheck:
    a: str
    b: str
    matches: int
    agreeing: int

    @property
    def share(self) -> float:
        return self.agreeing / self.matches if self.matches else 0.0


@dataclass
class Consistency:
    original: list[PairCheck] = field(default_factory=list)
    enhanced: list[PairCheck] = field(default_factory=list)
    tolerance_px: float = 2.0

    def summary(self) -> dict[str, float]:
        def total(checks, attr):
            return sum(getattr(c, attr) for c in checks)

        o_match, e_match = total(self.original, "matches"), total(self.enhanced, "matches")
        o_ok, e_ok = total(self.original, "agreeing"), total(self.enhanced, "agreeing")
        return {
            "pairs": len(self.original),
            "matches_original": o_match,
            "matches_enhanced": e_match,
            "agreeing_original": o_ok,
            "agreeing_enhanced": e_ok,
            "share_original": o_ok / o_match if o_match else 0.0,
            "share_enhanced": e_ok / e_match if e_match else 0.0,
            "agreeing_change": (e_ok - o_ok) / o_ok if o_ok else 0.0,
        }


def _pairs(model, count: int) -> list[tuple[int, int]]:
    """Pairs of photos sharing the most points, each photo used once or twice."""
    shared: dict[tuple[int, int], int] = {}
    for point in model.points3D.values():
        ids = sorted({el.image_id for el in point.track.elements})
        if len(ids) > 12:
            ids = ids[:: max(1, len(ids) // 12)]
        for i, a in enumerate(ids):
            for b in ids[i + 1 :]:
                shared[(a, b)] = shared.get((a, b), 0) + 1
    chosen, used = [], {}
    for (a, b), _n in sorted(shared.items(), key=lambda kv: -kv[1]):
        if used.get(a, 0) < 2 and used.get(b, 0) < 2:
            chosen.append((a, b))
            used[a] = used.get(a, 0) + 1
            used[b] = used.get(b, 0) + 1
        if len(chosen) >= count:
            break
    return chosen


def _check_pair(
    model, a: int, b: int, path_a: Path, path_b: Path, tolerance: float
) -> tuple[int, int]:
    """(ratio-test SIFT matches, those within `tolerance` px of the
    epipolar line given by the alignment)."""
    import cv2

    def load(path: Path, camera):
        image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        if image is None:
            raise FileNotFoundError(path)
        factor = camera.width / image.shape[1]  # back to the alignment's pixels
        work = 1600 / max(image.shape)
        if work < 1:
            image = cv2.resize(image, None, fx=work, fy=work, interpolation=cv2.INTER_AREA)
            factor /= work
        return image, factor

    img_a, img_b = model.images[a], model.images[b]
    cam_a, cam_b = model.cameras[img_a.camera_id], model.cameras[img_b.camera_id]
    grey_a, fa = load(path_a, cam_a)
    grey_b, fb = load(path_b, cam_b)
    sift = cv2.SIFT_create(nfeatures=4000)
    ka, da = sift.detectAndCompute(grey_a, None)
    kb, db = sift.detectAndCompute(grey_b, None)
    if da is None or db is None or len(ka) < 8 or len(kb) < 8:
        return 0, 0
    raw = cv2.BFMatcher(cv2.NORM_L2).knnMatch(da, db, k=2)
    good = [m for m, n in (p for p in raw if len(p) == 2) if m.distance < 0.8 * n.distance]
    if not good:
        return 0, 0
    pa = np.array([ka[m.queryIdx].pt for m in good], np.float64) * fa
    pb = np.array([kb[m.trainIdx].pt for m in good], np.float64) * fb
    xa = np.asarray(cam_a.cam_from_img(pa))
    xb = np.asarray(cam_b.cam_from_img(pb))
    ra = img_a.cam_from_world().matrix()
    rb = img_b.cam_from_world().matrix()
    rel_r = rb[:, :3] @ ra[:, :3].T
    rel_t = rb[:, 3] - rel_r @ ra[:, 3]
    tx = np.array([[0, -rel_t[2], rel_t[1]], [rel_t[2], 0, -rel_t[0]], [-rel_t[1], rel_t[0], 0]])
    essential = tx @ rel_r
    ha = np.c_[xa, np.ones(len(xa))]
    hb = np.c_[xb, np.ones(len(xb))]
    lines = ha @ essential.T  # epipolar lines in b (normalised coords)
    distance = np.abs(np.sum(lines * hb, axis=1)) / np.maximum(
        np.hypot(lines[:, 0], lines[:, 1]), 1e-12
    )
    focal = float(np.mean(cam_b.calibration_matrix()[[0, 1], [0, 1]]))
    return len(good), int((distance * focal <= tolerance).sum())


def consistency(
    model_dir: Path,
    original_dir: Path,
    enhanced_dir: Path,
    pairs: int = 12,
    tolerance_px: float = 2.0,
    original_names: dict[str, str] | None = None,
    progress: ProgressCallback | None = None,
    cancel_token: CancelToken | None = None,
) -> Consistency:
    """Matches that agree with the alignment's cameras, on the original
    photos and on the enhanced ones (same pairs). Photos are named as in
    the alignment in both folders, unless `original_names` maps the
    alignment's names to the original files."""
    import pycolmap

    say = progress or (lambda _m: None)
    model = pycolmap.Reconstruction(str(model_dir))
    chosen = _pairs(model, pairs)
    result = Consistency(tolerance_px=tolerance_px)
    for k, (a, b) in enumerate(chosen, 1):
        check(cancel_token)
        name_a, name_b = model.images[a].name, model.images[b].name
        orig = [Path((original_names or {}).get(n, original_dir / n)) for n in (name_a, name_b)]
        for target, paths in (
            (result.original, orig),
            (result.enhanced, [enhanced_dir / name_a, enhanced_dir / name_b]),
        ):
            try:
                matches, agreeing = _check_pair(model, a, b, paths[0], paths[1], tolerance_px)
            except FileNotFoundError:
                matches, agreeing = 0, 0
            target.append(PairCheck(name_a, name_b, matches, agreeing))
        say(f"Checking consistency: {k}/{len(chosen)} photo pairs…")
    return result


def enhance_and_check(
    chunk,
    root_dir: Path,
    settings: EnhanceSettings | None = None,
    check_consistency: bool = True,
    progress: ProgressCallback | None = None,
    cancel_token: CancelToken | None = None,
) -> EnhanceResult:
    """enhance_chunk(), then (when the chunk is aligned) consistency() of
    the new set against the alignment, written into enhancement.json."""
    say = progress or (lambda _m: None)
    result = enhance_chunk(chunk, root_dir, settings, progress, cancel_token)
    if check_consistency and chunk.sparse_model_dir and chunk.alignment_image_dir:
        try:
            checked = consistency(
                Path(chunk.sparse_model_dir),
                Path(chunk.alignment_image_dir),
                Path(result.photo_set.directory),
                progress=progress,
                cancel_token=cancel_token,
            )
        except ImportError as error:  # OpenCV missing
            say(f"Consistency not checked: {error}")
        else:
            result.consistency = checked.summary()
            say(describe(result.consistency))
            report = json.loads(result.report_path.read_text())
            report["consistency"] = result.consistency
            report["consistency_pairs"] = [asdict(c) for c in checked.enhanced]
            result.report_path.write_text(json.dumps(report, indent=1))
    return result


def describe(summary: dict[str, float]) -> str:
    change = summary["agreeing_change"]
    verdict = (
        "the enhanced photos agree better with the cameras"
        if change > 0.05
        else "the enhanced photos agree worse with the cameras: check before using them for geometry"
        if change < -0.05
        else "about the same agreement with the cameras"
    )
    return (
        f"{summary['pairs']} pairs: {summary['agreeing_original']:,} → {summary['agreeing_enhanced']:,} matches "
        f"agreeing with the alignment ({change:+.0%}); share {summary['share_original']:.0%} → "
        f"{summary['share_enhanced']:.0%}: {verdict}."
    )


def scale_of(photo_dir: Path, model_dir: Path) -> float:
    """How much bigger the photos in `photo_dir` are than the alignment's
    (1 when the same), from one photo the model knows."""
    import pycolmap
    from PIL import Image as PILImage

    model = pycolmap.Reconstruction(str(model_dir))
    for image in model.images.values():
        path = photo_dir / image.name
        if path.exists():
            with PILImage.open(path) as photo:
                return photo.size[0] / model.cameras[image.camera_id].width
    raise FileNotFoundError(f"None of the alignment's photos are in {photo_dir}")


def rescaled_model(model_dir: Path, scale: float, out_dir: Path) -> Path:
    """A copy of the alignment with its cameras scaled (for photos `scale`
    times bigger)."""
    import pycolmap

    model = pycolmap.Reconstruction(str(model_dir))
    for camera in model.cameras.values():
        camera.rescale(round(camera.width * scale), round(camera.height * scale))
    out_dir.mkdir(parents=True, exist_ok=True)
    model.write(str(out_dir))
    return out_dir


def texture_sources(model_dir: Path, photo_dir: Path, work_dir: Path) -> tuple[Path, Path, Path]:
    """(model, photos, undistorted folder) for texturing from the photos in
    `photo_dir` instead of the alignment's: when they are bigger (super-
    resolution) the cameras are scaled to match. Each set gets its own
    undistorted folder, so the dense cloud's is never mixed with it."""
    scale = scale_of(photo_dir, model_dir)
    if abs(scale - 1.0) > 1e-3:
        target = work_dir / f"model_x{scale:.3f}"
        if not (target / "cameras.bin").exists():
            rescaled_model(model_dir, scale, target)
        model_dir = target
    return model_dir, photo_dir, work_dir / "texture_views"


__all__ = [
    "BRANCHES",
    "MODELS",
    "Consistency",
    "EnhanceResult",
    "EnhanceSettings",
    "consistency",
    "describe",
    "enhance_and_check",
    "enhance_chunk",
    "models_for",
    "rescaled_model",
    "scale_of",
    "texture_sources",
    "weights",
]
