"""Clean Gaussian splats: crop, remove floaters, prune what no photo needs.

Training leaves Gaussians that do not help the result: nearly
transparent ones, huge blurry ones (floaters in the air, the sky), ones
outside the region of interest, and ones no photo ever shows. Removing
them makes the file lighter, quicker to draw and cleaner to look at.

Pruning goes by contribution: each Gaussian's share of the colour of
every pixel of the photos (the sum of its alpha times the light left in
front of it), measured as the gradient of the rendered image with
respect to a unit colour of each. The least contributing are removed
until the share given up reaches the setting. The PSNR on a set of
photos before and after says what it cost.
"""

from __future__ import annotations

import math
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from hylomorph.engines.cancel import CancelToken, check
from hylomorph.reconstruction import splats as S


@dataclass
class CleanSettings:
    #: Gaussians more transparent than this (0–1) go.
    min_opacity: float = 0.02
    #: Gaussians whose largest axis is longer than this share of the
    #: scene's size go; 0: keep every size. Off by default: the few huge
    #: ones are mostly the sky and the far background, which the photos
    #: see (on the Abrevadero, 273 of them were worth 1.4 dB).
    max_size: float = 0.0
    #: Only the Gaussians inside the region box stay (when there is one).
    crop_to_region: bool = True
    #: Share of the photos' colour the pruning may give up (0–1): the
    #: least contributing Gaussians go until it is reached; 0: no pruning.
    prune: float = 0.01
    #: Photos used to measure contribution (spread over the set); 0: all.
    contribution_photos: int = 200
    #: Photos the PSNR before and after is measured on.
    check_photos: int = 16
    #: Longest side of the photos for both (pixels).
    max_image_size: int = 800


@dataclass
class CleanResult:
    ply_path: Path
    before: int
    after: int
    bytes_before: int
    bytes_after: int
    psnr_before: float
    psnr_after: float
    #: reason -> Gaussians removed for it.
    removed: dict[str, int] = field(default_factory=dict)
    seconds: float = 0.0


def _spread(count: int, wanted: int) -> list[int]:
    if wanted <= 0 or wanted >= count:
        return list(range(count))
    return sorted({int(i) for i in np.linspace(0, count - 1, wanted)})


def _tensors(splats: S.Splats):
    import torch

    return {
        k: torch.tensor(getattr(splats, k), device="cuda", dtype=torch.float32)
        for k in ("means", "scales", "quats", "opacities", "sh0", "shN")
    }


def contribution(splats: S.Splats, views, indices: list[int], say, cancel_token=None) -> np.ndarray:
    """Each Gaussian's summed weight over the pixels of the photos
    `indices` (alpha times transmittance: how much of them it paints)."""
    import torch
    from gsplat import rasterization

    t = _tensors(splats)
    n = len(splats)
    total = torch.zeros(n, device="cuda")
    opacities = t["opacities"].sigmoid()
    scales = t["scales"].exp()
    for j, k in enumerate(indices):
        if j % 20 == 0:
            check(cancel_token)
            say(f"Measuring what each Gaussian adds: {j + 1}/{len(indices)} photos")
        height, width = views.images[k].shape[:2]
        unit = torch.ones(n, 1, device="cuda", requires_grad=True)
        image, _alpha, _info = rasterization(
            means=t["means"],
            quats=t["quats"],
            scales=scales,
            opacities=opacities,
            colors=unit,
            viewmats=views.viewmats[k][None],
            Ks=views.Ks[k][None],
            width=width,
            height=height,
            packed=False,
        )
        image.sum().backward()
        assert unit.grad is not None
        total += unit.grad[:, 0]
    return total.cpu().numpy()


def psnr(splats: S.Splats, views, indices: list[int]) -> float:
    import torch

    t = _tensors(splats)
    values = []
    with torch.no_grad():
        for k in indices:
            target = views.images[k].to("cuda").float() / 255.0
            image, _info = S._render(
                t,
                views.viewmats[k],
                views.Ks[k],
                target.shape[1],
                target.shape[0],
                splats.sh_degree,
            )
            mse = float(((image.clamp(0, 1) - target) ** 2).mean())
            values.append(-10 * math.log10(max(mse, 1e-10)))
    return float(np.mean(values)) if values else float("nan")


def subset(splats: S.Splats, keep: np.ndarray) -> S.Splats:
    return S.Splats(
        splats.means[keep],
        splats.scales[keep],
        splats.quats[keep],
        splats.opacities[keep],
        splats.sh0[keep],
        splats.shN[keep],
    )


def clean(
    source: Path,
    output_dir: Path,
    sparse_model_dir: Path,
    image_dir: Path,
    settings: CleanSettings | None = None,
    region_mask: np.ndarray | None = None,
    progress: Callable[[str], None] | None = None,
    cancel_token: CancelToken | None = None,
) -> CleanResult:
    """Clean the splats in `source` into `output_dir/splats.ply`.
    `region_mask`: per Gaussian, True inside the region box (the caller
    knows where the box is)."""
    say = progress or (lambda _m: None)
    s = settings or CleanSettings()
    started = time.monotonic()
    splats = S.read_ply(Path(source))
    before = len(splats)
    removed: dict[str, int] = {}
    keep = np.ones(before, bool)

    def drop(reason: str, mask: np.ndarray) -> None:
        newly = keep & mask
        removed[reason] = int(newly.sum())
        keep[newly] = False

    opacity = 1.0 / (1.0 + np.exp(-splats.opacities.astype(np.float64)))
    drop("nearly transparent", opacity < s.min_opacity)
    output_dir.mkdir(parents=True, exist_ok=True)
    views = S._prepare(
        Path(sparse_model_dir), Path(image_dir), output_dir, s.max_image_size, say, cancel_token
    )
    if s.max_size > 0:
        largest = np.exp(splats.scales.astype(np.float64)).max(axis=1)
        drop("too large", largest > s.max_size * views.scene_scale)
    if s.crop_to_region and region_mask is not None and len(region_mask) == before:
        drop("outside the region", ~np.asarray(region_mask, bool))
    checks = _spread(len(views.images), s.check_photos)
    say("Measuring the splats on the photos before cleaning…")
    psnr_before = psnr(splats, views, checks)
    if s.prune > 0:
        kept = subset(splats, keep)
        weight = contribution(
            kept, views, _spread(len(views.images), s.contribution_photos), say, cancel_token
        )
        order = np.argsort(weight)
        given_up = np.cumsum(weight[order]) / max(float(weight.sum()), 1e-12)
        cut = int(np.searchsorted(given_up, s.prune, side="right"))
        unseen = int((weight <= 0).sum())
        prune = np.zeros(len(kept), bool)
        prune[order[: max(cut, unseen)]] = True
        indices = np.flatnonzero(keep)
        drop("adding little to the photos", np.isin(np.arange(before), indices[prune]))
    cleaned = subset(splats, keep)
    if len(cleaned) == 0:
        raise ValueError("Cleaning would remove every Gaussian: loosen the settings")
    say("Measuring the splats on the photos after cleaning…")
    psnr_after = psnr(cleaned, views, checks)
    path = S.write_ply(cleaned, output_dir / "splats.ply")
    import shutil

    shutil.rmtree(output_dir / "undistorted", ignore_errors=True)
    del views
    try:
        import torch

        torch.cuda.empty_cache()
    except ImportError:
        pass
    result = CleanResult(
        path,
        before,
        len(cleaned),
        Path(source).stat().st_size,
        path.stat().st_size,
        psnr_before,
        psnr_after,
        removed,
        time.monotonic() - started,
    )
    say(
        f"Splats cleaned: {before:,} -> {len(cleaned):,} Gaussians, "
        f"{result.bytes_before / 1e6:.0f} -> {result.bytes_after / 1e6:.0f} MB, "
        f"PSNR {psnr_before:.2f} -> {psnr_after:.2f} dB"
    )
    return result
