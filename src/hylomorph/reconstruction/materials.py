"""Material recognition on the point cloud (metal, wood, sand, …).

1. Sites: the dense cloud on a voxel grid (≤ MAX_SITES points), each with
   a normal.
2. Fusion: every aligned photo goes through DINOv2, which gives a vector
   per 14 px patch describing its texture. Each site is projected into
   each photo (with the photo's own lens distortion), kept only where a
   per-photo depth buffer says nothing nearer hides it, and gets the
   weighted mean of the vectors of the photos that see it — weighted by
   how frontally and how closely each one sees it. One descriptor per
   site from all its views: more reliable than any single photo, and
   free of what happens to be in front of it in one of them.
3. Proposal (no input needed): the sites are grouped into clusters of
   similar texture; crops of each cluster from its best photos go
   through SigLIP, compared with text such as "rusty metal" or
   "weathered wood planks", and each cluster gets the material that fits
   best (clusters with the same material merge).
4. Correction: the user assigns surfaces or selected points to a
   material; a small classifier learns from those examples (plus the
   confident part of the proposal) and labels every site again.
   Labels are smoothed over 3D neighbours and carry a confidence.

Labels live on the sites, so any version of the cloud (cleaned, refined)
gets them by nearest site. Each material has a preset kind with physical
defaults (metallic, roughness) used to rebuild it in Blender.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from hylomorph.engines.cancel import CancelToken, check

MAX_SITES = 250_000
FEATURE_DIM = 128
WORK_LONG_SIDE = 1526  # 109 DINOv2 patches
PCA_IMAGES = 8
PCA_TOKENS_PER_IMAGE = 6000
DEPTH_TOLERANCE = 0.03  # share of the depth
MIN_FACING = 0.1
CLUSTERS = 16
CROPS_PER_CLUSTER = 16
CROP_VOXELS = 20
CROP_MIN, CROP_MAX = 224, 640
# SigLIP prompt per scene: drone photos look down from far away.
AERIAL_TEMPLATE = "an aerial drone photo of {}"
GROUND_TEMPLATE = "a close-up photo of {}"
NEIGHBOURS = 8
PRIOR_PER_CLASS = 10_000
CLUSTER_AGREEMENT = 0.7
UNKNOWN = -1

# Seconds: model loading, per photo (decode + DINOv2 + projection), naming.
LOAD_S = 6.0
PER_IMAGE_S = 0.35
PROPOSAL_S = 25.0


@dataclass(frozen=True)
class MaterialKind:
    key: str
    name: str
    color: tuple[float, float, float]
    prompts: tuple[str, ...]
    metallic: float = 0.0
    roughness: float = 0.8


KINDS: tuple[MaterialKind, ...] = (
    MaterialKind(
        "metal",
        "Metal",
        (0.55, 0.6, 0.68),
        (
            "bare metal",
            "rusty metal",
            "painted metal sheet",
            "corrugated metal sheet",
            "steel beam",
        ),
        1.0,
        0.45,
    ),
    MaterialKind(
        "wood",
        "Wood",
        (0.6, 0.38, 0.18),
        ("wood", "weathered wood planks", "wooden beam", "wooden door"),
        0.0,
        0.7,
    ),
    MaterialKind("sand", "Sand", (0.93, 0.82, 0.55), ("sand", "sandy ground"), 0.0, 0.95),
    MaterialKind("soil", "Soil", (0.45, 0.33, 0.22), ("bare dirt", "dry soil", "mud"), 0.0, 0.95),
    MaterialKind("gravel", "Gravel", (0.62, 0.6, 0.56), ("gravel", "small pebbles"), 0.0, 0.9),
    MaterialKind(
        "stone", "Stone", (0.5, 0.5, 0.47), ("stone wall", "rock", "rough stone"), 0.0, 0.85
    ),
    MaterialKind("brick", "Brick", (0.72, 0.3, 0.22), ("brick wall", "red bricks"), 0.0, 0.85),
    MaterialKind(
        "plaster",
        "Plaster",
        (0.9, 0.88, 0.82),
        ("plaster wall", "stucco", "whitewashed wall", "painted wall"),
        0.0,
        0.9,
    ),
    MaterialKind("concrete", "Concrete", (0.7, 0.7, 0.7), ("concrete", "cement floor"), 0.0, 0.9),
    MaterialKind("asphalt", "Asphalt", (0.22, 0.22, 0.24), ("asphalt road", "tarmac"), 0.0, 0.85),
    MaterialKind(
        "roof_tile",
        "Roof tiles",
        (0.75, 0.4, 0.25),
        ("clay roof tiles", "roof tiles", "terracotta roof tiles", "old tiled roof"),
        0.0,
        0.7,
    ),
    MaterialKind(
        "tile", "Ceramic tile", (0.85, 0.85, 0.9), ("ceramic tiles", "tiled floor"), 0.0, 0.3
    ),
    MaterialKind("glass", "Glass", (0.55, 0.8, 0.9), ("glass window", "glass pane"), 0.0, 0.05),
    MaterialKind("plastic", "Plastic", (0.95, 0.6, 0.8), ("plastic", "plastic sheet"), 0.0, 0.4),
    MaterialKind("fabric", "Fabric", (0.7, 0.5, 0.75), ("fabric", "canvas tarp"), 0.0, 0.95),
    MaterialKind("grass", "Grass", (0.45, 0.75, 0.3), ("grass", "lawn"), 0.0, 0.9),
    MaterialKind(
        "vegetation",
        "Vegetation",
        (0.15, 0.5, 0.15),
        ("tree leaves", "bushes", "shrubs"),
        0.0,
        0.85,
    ),
    MaterialKind("water", "Water", (0.2, 0.45, 0.85), ("water", "puddle"), 0.0, 0.05),
    MaterialKind("other", "Other", (0.8, 0.8, 0.3), (), 0.0, 0.8),
)
KIND_BY_KEY = {kind.key: kind for kind in KINDS}
UNKNOWN_COLOR = (0.45, 0.45, 0.45)


@dataclass
class Material:
    name: str
    kind: str
    color: tuple[float, float, float]

    @classmethod
    def of_kind(cls, key: str, name: str | None = None) -> Material:
        kind = KIND_BY_KEY.get(key, KIND_BY_KEY["other"])
        return cls(name or kind.name, kind.key, kind.color)

    def to_json(self) -> dict:
        return {"name": self.name, "kind": self.kind, "color": list(self.color)}

    @classmethod
    def from_json(cls, data: dict) -> Material:
        return cls(str(data["name"]), str(data["kind"]), tuple(float(c) for c in data["color"]))  # type: ignore[arg-type]


@dataclass
class SiteFeatures:
    """The fused, per-site descriptors (computed once per cloud)."""

    centres: np.ndarray  # (n, 3) float32
    features: np.ndarray  # (n, d) float16, unit length (zero = never seen)
    weight: np.ndarray  # (n,) float32: total view weight
    best_view: np.ndarray  # (n,) int32 into view_names, -1 = unseen
    best_px: np.ndarray  # (n, 2) float32: pixel in that photo
    best_scale: np.ndarray  # (n,) float32: photo pixels per voxel there
    voxel: float
    view_names: list[str]

    def __len__(self) -> int:
        return len(self.centres)

    @property
    def seen(self) -> np.ndarray:
        return self.weight > 0

    def save(self, path: Path) -> None:
        np.savez(
            path,
            centres=self.centres,
            features=self.features,
            weight=self.weight,
            best_view=self.best_view,
            best_px=self.best_px,
            best_scale=self.best_scale,
            voxel=np.float64(self.voxel),
            view_names=np.array(json.dumps(self.view_names)),
        )

    @classmethod
    def load(cls, path: Path) -> SiteFeatures:
        with np.load(path) as data:
            return cls(
                data["centres"],
                data["features"],
                data["weight"],
                data["best_view"],
                data["best_px"],
                data["best_scale"],
                float(data["voxel"]),
                json.loads(str(data["view_names"])),
            )


@dataclass
class MaterialMap:
    """Material of every site: label (index into materials or UNKNOWN),
    confidence 0–1, and the user's own assignments (UNKNOWN where none)."""

    materials: list[Material]
    label: np.ndarray  # (n,) int16
    confidence: np.ndarray  # (n,) float16
    user_label: np.ndarray  # (n,) int16
    proposal: list[dict] = field(default_factory=list)  # what SigLIP said per cluster
    cluster: np.ndarray = field(
        default_factory=lambda: np.zeros(0, dtype=np.int16)
    )  # texture of each site

    def save(self, path: Path) -> None:
        np.savez(
            path,
            label=self.label,
            confidence=self.confidence,
            user_label=self.user_label,
            materials=np.array(json.dumps([m.to_json() for m in self.materials])),
            proposal=np.array(json.dumps(self.proposal)),
            cluster=self.cluster,
        )

    @classmethod
    def load(cls, path: Path) -> MaterialMap:
        with np.load(path) as data:
            return cls(
                [Material.from_json(m) for m in json.loads(str(data["materials"]))],
                data["label"],
                data["confidence"],
                data["user_label"],
                json.loads(str(data["proposal"])),
                data["cluster"] if "cluster" in data else np.zeros(0, dtype=np.int16),
            )

    def counts(self) -> np.ndarray:
        valid = self.label >= 0
        return np.bincount(self.label[valid], minlength=len(self.materials))

    def palette(self) -> np.ndarray:
        return np.array([m.color for m in self.materials] + [UNKNOWN_COLOR], dtype=np.float32)


@dataclass
class MaterialResult:
    sites: SiteFeatures
    map: MaterialMap
    features_path: Path
    labels_path: Path
    point_site: np.ndarray | None = None  # site of each input point


def estimate_seconds(images: int, cached: bool = False) -> float:
    return LOAD_S + PROPOSAL_S + (0 if cached else PER_IMAGE_S * images)


# -- sites ---------------------------------------------------------------------


def _voxelize(xyz: np.ndarray, voxel: float) -> tuple[np.ndarray, np.ndarray]:
    keys = np.floor((xyz - xyz.min(axis=0)) / voxel).astype(np.int64)
    _, inverse, counts = np.unique(keys, axis=0, return_inverse=True, return_counts=True)
    inverse = inverse.reshape(-1)
    sums = np.zeros((len(counts), 3))
    np.add.at(sums, inverse, xyz)
    return sums / counts[:, None], inverse


def make_sites(xyz: np.ndarray, max_sites: int = MAX_SITES) -> tuple[np.ndarray, np.ndarray, float]:
    """(site centres, site of every point, voxel size)."""
    from hylomorph.reconstruction.cleaning import median_spacing

    xyz = np.asarray(xyz, dtype=np.float64)
    voxel = max(median_spacing(xyz) * 2.0, 1e-9)
    centres, inverse = _voxelize(xyz, voxel)
    while len(centres) > max_sites:
        voxel *= 1.25
        centres, inverse = _voxelize(xyz, voxel)
    return centres, inverse, voxel


def _normals(centres: np.ndarray) -> np.ndarray | None:
    try:
        import open3d as o3d
    except ImportError:
        return None
    cloud = o3d.geometry.PointCloud()
    cloud.points = o3d.utility.Vector3dVector(centres)
    cloud.estimate_normals(o3d.geometry.KDTreeSearchParamKNN(16))
    return np.asarray(cloud.normals)


# -- fusion --------------------------------------------------------------------


def _work_size(width: int, height: int) -> tuple[int, int]:
    from hylomorph.ai.backbones import PATCH

    scale = min(1.0, WORK_LONG_SIDE / max(width, height))
    return (
        max(PATCH, round(width * scale / PATCH) * PATCH),
        max(PATCH, round(height * scale / PATCH) * PATCH),
    )


def _load_rgb(path: Path, size: tuple[int, int]) -> np.ndarray:
    from PIL import Image

    with Image.open(path) as picture:
        picture.draft("RGB", size)  # JPEG: decode at reduced size directly
        return np.asarray(picture.convert("RGB").resize(size, Image.Resampling.BILINEAR))


def _pca_basis(images: list, image_dir: Path, say: Callable[[str], None]):
    """Mean and top FEATURE_DIM directions of DINOv2 patch features over
    a few photos: compresses 768-d to 128-d with little loss."""
    import torch

    from hylomorph.ai import backbones

    picks = np.unique(
        np.linspace(0, len(images) - 1, min(PCA_IMAGES, len(images))).round().astype(int)
    )
    samples = []
    rng = np.random.default_rng(0)
    for i, index in enumerate(picks):
        image = images[index]
        say(f"Learning the feature space {i + 1}/{len(picks)} photos")
        size = _work_size(image.camera.width, image.camera.height)
        tokens = backbones.patch_features(_load_rgb(image_dir / image.name, size))
        tokens = tokens.reshape(tokens.shape[0], -1).T
        keep = rng.choice(len(tokens), min(PCA_TOKENS_PER_IMAGE, len(tokens)), replace=False)
        samples.append(tokens[torch.from_numpy(keep).to(tokens.device)])
    x = torch.cat(samples)
    x = x / x.norm(dim=1, keepdim=True).clamp_min(1e-6)
    mean = x.mean(dim=0)
    cov = (x - mean).T @ (x - mean) / len(x)
    _, vectors = torch.linalg.eigh(cov)
    return mean, vectors[:, -FEATURE_DIM:].flip(1).contiguous()


def fuse_features(
    xyz: np.ndarray,
    model_dir: Path,
    image_dir: Path,
    progress: Callable[[str], None] | None = None,
    cancel_token: CancelToken | None = None,
) -> tuple[SiteFeatures, np.ndarray]:
    """Per-site multi-view DINOv2 descriptors. Returns (sites, site of
    every input point)."""
    import pycolmap
    import torch
    import torch.nn.functional as F

    from hylomorph.ai import backbones

    say = progress or (lambda _m: None)
    say(f"Grouping {len(xyz):,} points into sites…")
    centres, point_site, voxel = make_sites(xyz)
    n = len(centres)
    say(f"{n:,} sites, {voxel:.3g} wide")
    normals = _normals(centres)
    check(cancel_token)

    rec = pycolmap.Reconstruction(str(model_dir))
    images = sorted(
        (im for im in rec.images.values() if im.has_pose and (image_dir / im.name).is_file()),
        key=lambda im: im.name,
    )
    if not images:
        raise ValueError("None of the aligned photos was found in " + str(image_dir))
    say("Loading DINOv2…")
    backbones.dino()
    check(cancel_token)
    mean, basis = _pca_basis(images, image_dir, say)
    device = basis.device

    sums = torch.zeros((n, FEATURE_DIM), device=device)
    weight = np.zeros(n, dtype=np.float32)
    best_w = np.zeros(n, dtype=np.float32)
    best_view = np.full(n, -1, dtype=np.int32)
    best_px = np.zeros((n, 2), dtype=np.float32)
    best_scale = np.zeros(n, dtype=np.float32)
    names = [im.name for im in images]

    for view, image in enumerate(images):
        check(cancel_token)
        say(f"Reading materials in the photos {view + 1}/{len(images)} photos")
        camera = image.camera
        pose = image.cam_from_world().matrix()
        cam = centres @ pose[:, :3].T + pose[:, 3]
        front = np.flatnonzero(cam[:, 2] > 1e-9)
        if len(front) == 0:
            continue
        px = np.asarray(camera.img_from_cam(cam[front]), dtype=np.float64)
        inside = (
            (px[:, 0] >= 0)
            & (px[:, 0] < camera.width)
            & (px[:, 1] >= 0)
            & (px[:, 1] < camera.height)
        )
        idx, px, depth = front[inside], px[inside], cam[front[inside], 2]
        if len(idx) == 0:
            continue
        w, h = _work_size(camera.width, camera.height)
        gw, gh = w // backbones.PATCH, h // backbones.PATCH
        cell = np.minimum(
            (px[:, 1] / camera.height * gh).astype(np.int64), gh - 1
        ) * gw + np.minimum((px[:, 0] / camera.width * gw).astype(np.int64), gw - 1)
        zbuf = np.full(gw * gh, np.inf)
        np.minimum.at(zbuf, cell, depth)
        visible = depth <= zbuf[cell] * (1 + DEPTH_TOLERANCE) + 1.5 * voxel
        focal = camera.mean_focal_length()
        resolution = focal / depth  # photo pixels per unit
        if normals is not None:
            ray = np.asarray(image.projection_center()) - centres[idx]
            facing = np.abs((ray * normals[idx]).sum(axis=1)) / np.maximum(
                np.linalg.norm(ray, axis=1), 1e-12
            )
            visible &= facing > MIN_FACING
        else:
            facing = np.ones(len(idx))
        idx, px, resolution, facing = (
            idx[visible],
            px[visible],
            resolution[visible],
            facing[visible],
        )
        if len(idx) == 0:
            continue
        w_view = (facing * resolution).astype(np.float32)

        tokens = backbones.patch_features(_load_rgb(image_dir / image.name, (w, h)))
        grid = torch.from_numpy(
            np.stack([px[:, 0] / camera.width * 2 - 1, px[:, 1] / camera.height * 2 - 1], axis=1)
        ).to(device, torch.float32)
        sampled = F.grid_sample(
            tokens[None], grid[None, None], mode="bilinear", align_corners=False
        )[0, :, 0].T
        sampled = sampled / sampled.norm(dim=1, keepdim=True).clamp_min(1e-6)
        reduced = (sampled - mean) @ basis
        reduced = reduced / reduced.norm(dim=1, keepdim=True).clamp_min(1e-6)
        index_t = torch.from_numpy(idx).to(device)
        sums.index_add_(0, index_t, reduced * torch.from_numpy(w_view).to(device)[:, None])
        weight[idx] += w_view
        better = w_view > best_w[idx]
        sel = idx[better]
        best_w[sel] = w_view[better]
        best_view[sel] = view
        best_px[sel] = px[better]
        best_scale[sel] = resolution[better] * voxel

    features = sums / sums.norm(dim=1, keepdim=True).clamp_min(1e-6)
    features[torch.from_numpy(weight == 0).to(device)] = 0
    seen = int((weight > 0).sum())
    say(f"{seen:,} of {n:,} sites seen by at least one photo")
    sites = SiteFeatures(
        centres.astype(np.float32),
        features.cpu().numpy().astype(np.float16),
        weight,
        best_view,
        best_px,
        best_scale,
        float(voxel),
        names,
    )
    return sites, point_site


# -- proposal ------------------------------------------------------------------


def _kmeans(x, k: int, iterations: int = 25, seed: int = 0):
    """Cosine k-means on unit vectors (torch). Returns centroids (k, d)."""
    import torch

    gen = torch.Generator(device="cpu").manual_seed(seed)
    k = min(k, len(x))
    # k-means++ seeding on a sample
    sample = x[torch.randperm(len(x), generator=gen)[: min(len(x), 20000)].to(x.device)]
    centroids = [sample[torch.randint(len(sample), (1,), generator=gen).item()]]
    for _ in range(1, k):
        sim = torch.stack([sample @ c for c in centroids], dim=1).max(dim=1).values
        dist = (1 - sim).clamp_min(0) ** 2
        probs = (dist / dist.sum().clamp_min(1e-12)).cpu()
        centroids.append(sample[torch.multinomial(probs, 1, generator=gen).item()])
    c = torch.stack(centroids)
    for _ in range(iterations):
        assign = (x @ c.T).argmax(dim=1)
        new = torch.zeros_like(c).index_add_(0, assign, x)
        empty = new.norm(dim=1) < 1e-6
        new[empty] = c[empty]
        c = new / new.norm(dim=1, keepdim=True).clamp_min(1e-6)
    return c


def _crops(
    sites: SiteFeatures, chosen: np.ndarray, image_dir: Path, say, cancel_token
) -> list[np.ndarray]:
    """One crop around each chosen site in its best photo (same order)."""
    from PIL import Image

    out: list[np.ndarray | None] = [None] * len(chosen)
    views = sites.best_view[chosen]
    for i, view in enumerate(np.unique(views)):
        check(cancel_token)
        if i % 10 == 0:
            say(f"Cutting sample crops {i + 1}/{len(np.unique(views))} photos")
        with Image.open(image_dir / sites.view_names[view]) as picture:
            rgb = picture.convert("RGB")
            width, height = rgb.size
            for j in np.flatnonzero(views == view):
                site = chosen[j]
                side = int(np.clip(CROP_VOXELS * sites.best_scale[site], CROP_MIN, CROP_MAX))
                side = min(side, width, height)
                x0 = int(np.clip(sites.best_px[site, 0] - side / 2, 0, width - side))
                y0 = int(np.clip(sites.best_px[site, 1] - side / 2, 0, height - side))
                out[j] = _stretch(np.asarray(rgb.crop((x0, y0, x0 + side, y0 + side))))
    return [c for c in out if c is not None]


def _stretch(crop: np.ndarray) -> np.ndarray:
    """Stretch the crop's levels to the full range: haze, dusk and
    under-exposure otherwise wash every material out to the same grey
    (SigLIP names hazy drone crops far better after this)."""
    values = crop.astype(np.float32)
    lo, hi = np.percentile(values, 1), np.percentile(values, 99)
    return np.clip((values - lo) / max(hi - lo, 1.0) * 255, 0, 255).astype(np.uint8)


def _kind_probabilities(crop_embeddings, aerial: bool) -> np.ndarray:
    """(crops, kinds) softmax over material kinds ("other" excluded)."""
    import torch

    from hylomorph.ai import backbones

    named = [k for k in KINDS if k.prompts]
    template = AERIAL_TEMPLATE if aerial else GROUND_TEMPLATE
    texts = [template.format(p) for k in named for p in k.prompts]
    owner = torch.tensor(
        [i for i, k in enumerate(named) for _ in k.prompts], device=crop_embeddings.device
    )
    sims = crop_embeddings @ backbones.text_embeddings(texts).T  # (crops, prompts)
    per_kind = torch.full((len(crop_embeddings), len(named)), -1.0, device=sims.device)
    per_kind = per_kind.scatter_reduce(1, owner.expand(len(sims), -1), sims, reduce="amax")
    scale, _ = backbones.logit_scale()
    return torch.softmax(per_kind * scale, dim=1).cpu().numpy()


def propose_materials(
    sites: SiteFeatures,
    image_dir: Path,
    progress: Callable[[str], None] | None = None,
    cancel_token: CancelToken | None = None,
    clusters: int = CLUSTERS,
    aerial: bool = False,
) -> MaterialMap:
    import torch

    from hylomorph.ai import device

    say = progress or (lambda _m: None)
    n = len(sites)
    seen = np.flatnonzero(sites.seen)
    empty = np.full(n, UNKNOWN, dtype=np.int16)
    if len(seen) < clusters:
        return MaterialMap([], empty, np.zeros(n, dtype=np.float16), empty.copy())
    say(f"Grouping sites into {clusters} textures…")
    x = torch.from_numpy(sites.features[seen].astype(np.float32)).to(device())
    centroids = _kmeans(x, clusters)
    sim = x @ centroids.T
    assign = sim.argmax(dim=1).cpu().numpy()
    closeness = sim.max(dim=1).values.cpu().numpy()
    check(cancel_token)

    rng = np.random.default_rng(0)
    chosen, owner = [], []
    for c in range(len(centroids)):
        members = np.flatnonzero(assign == c)
        if len(members) == 0:
            continue
        typical = members[closeness[members] >= np.median(closeness[members])]  # the cluster's core
        pick = rng.choice(typical, min(CROPS_PER_CLUSTER, len(typical)), replace=False)
        chosen.extend(seen[pick])
        owner.extend([c] * len(pick))
    chosen_arr, owner_arr = np.asarray(chosen), np.asarray(owner)
    crops = _crops(sites, chosen_arr, image_dir, say, cancel_token)
    say("Loading SigLIP and naming each texture…")
    from hylomorph.ai import backbones

    probs = _kind_probabilities(backbones.image_embeddings(crops), aerial)
    named = [k for k in KINDS if k.prompts]

    cluster_probs = np.zeros((len(centroids), len(named)))
    for c in range(len(centroids)):
        rows = owner_arr == c
        if rows.any():
            cluster_probs[c] = probs[rows].mean(axis=0)
    kind_of = cluster_probs.argmax(axis=1)
    sizes = np.bincount(assign, minlength=len(centroids))

    # One material per kind found, biggest first.
    order: list[int] = []
    for c in np.argsort(-sizes):
        if sizes[c] and kind_of[c] not in order:
            order.append(int(kind_of[c]))
    materials = [Material.of_kind(named[k].key) for k in order]
    material_of_cluster = np.array([order.index(k) if k in order else UNKNOWN for k in kind_of])

    site_probs = np.zeros((n, len(materials)), dtype=np.float32)
    for c in range(len(centroids)):
        rows = seen[assign == c]
        for m, k in enumerate(order):
            site_probs[rows, m] = cluster_probs[c, k]
    site_probs /= np.maximum(site_probs.sum(axis=1, keepdims=True), 1e-9)
    site_probs[~sites.seen] = 0
    say("Smoothing over neighbouring points…")
    site_probs = smooth(sites, site_probs)
    label, conf = _decide(site_probs)
    proposal = [
        {
            "cluster": int(c),
            "sites": int(sizes[c]),
            "material": int(material_of_cluster[c]),
            "top": [
                [named[k].key, round(float(cluster_probs[c, k]), 3)]
                for k in np.argsort(-cluster_probs[c])[:3]
            ],
        }
        for c in range(len(centroids))
    ]
    cluster = np.full(n, UNKNOWN, dtype=np.int16)
    cluster[seen] = assign
    return MaterialMap(materials, label, conf, empty.copy(), proposal, cluster)


# -- classification ------------------------------------------------------------


def _neighbours(sites: SiteFeatures) -> np.ndarray:
    from scipy.spatial import cKDTree

    _, idx = cKDTree(sites.centres).query(sites.centres, k=NEIGHBOURS + 1)
    return idx[:, 1:]


def smooth(
    sites: SiteFeatures,
    probs: np.ndarray,
    iterations: int = 3,
    keep_mask: np.ndarray | None = None,
    neighbours: np.ndarray | None = None,
) -> np.ndarray:
    """Average each site's probabilities with its 3D neighbours': isolated
    odd labels give way, unseen sites take their neighbours'. Sites in
    `keep_mask` (the user's own labels) are left as they are."""
    if probs.shape[1] == 0:
        return probs
    nb = _neighbours(sites) if neighbours is None else neighbours
    seen = sites.seen
    p = probs.astype(np.float32)
    for _ in range(iterations):
        around = p[nb].mean(axis=1)
        new = np.where(seen[:, None], 0.5 * p + 0.5 * around, around)
        if keep_mask is not None:
            new[keep_mask] = p[keep_mask]
        p = new
    return p


def _decide(probs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    n = len(probs)
    if probs.shape[1] == 0:
        return np.full(n, UNKNOWN, dtype=np.int16), np.zeros(n, dtype=np.float16)
    total = probs.sum(axis=1)
    label = np.where(total > 1e-6, probs.argmax(axis=1), UNKNOWN).astype(np.int16)
    conf = np.where(total > 1e-6, probs.max(axis=1) / np.maximum(total, 1e-9), 0).astype(np.float16)
    return label, conf


def classify(
    sites: SiteFeatures,
    current: MaterialMap,
    progress: Callable[[str], None] | None = None,
    cancel_token: CancelToken | None = None,
    prior_weight: float = 0.2,
    epochs: int = 300,
) -> MaterialMap:
    """Relabel every site from the user's examples (`current.user_label`)
    plus, at a lower weight, the confident current labels the user has not
    contradicted. Logistic regression on the fused features."""
    import torch

    from hylomorph.ai import device

    say = progress or (lambda _m: None)
    n_mat = len(current.materials)
    user = current.user_label.astype(np.int64)
    seen = sites.seen
    labelled = (user >= 0) & seen
    prior = (current.label >= 0) & ~(user >= 0) & seen
    prior_target = current.label.astype(np.int64)
    # A texture the user corrected (examples of another material inside
    # it) follows the user: all of it becomes that material when the
    # examples agree, and stops teaching anything when they disagree.
    if len(current.cluster) == len(user):
        for c in np.unique(current.cluster[labelled]):
            members = current.cluster == c
            votes = np.bincount(user[labelled & members], minlength=n_mat)
            proposed = np.bincount(
                current.label[members & ~labelled & (current.label >= 0)], minlength=n_mat
            )
            if votes.argmax() == proposed.argmax():
                continue
            if votes.max() >= CLUSTER_AGREEMENT * votes.sum():
                prior_target[members] = votes.argmax()
            else:
                prior &= ~members
    rng = np.random.default_rng(0)
    prior_parts = []
    for m in range(n_mat):  # at most PRIOR_PER_CLASS per material
        idx = np.flatnonzero(prior & (prior_target == m))
        prior_parts.append(rng.choice(idx, min(len(idx), PRIOR_PER_CLASS), replace=False))
    prior_idx = np.concatenate(prior_parts) if prior_parts else np.zeros(0, dtype=np.int64)
    train = np.concatenate([np.flatnonzero(labelled), prior_idx])
    target = np.concatenate([user[labelled], prior_target[prior_idx]])
    weights = np.concatenate(
        [
            np.ones(int(labelled.sum())),
            prior_weight * current.confidence[prior_idx].astype(np.float64),
        ]
    )
    if len(np.unique(target)) < 2:
        raise ValueError("Give examples of at least two materials (or detect materials first).")
    # User examples count as much as the rest of their class together.
    for m in np.unique(user[labelled]):
        own = (target == m) & (np.arange(len(target)) < int(labelled.sum()))
        other = (target == m) & ~own
        if other.any():
            weights[own] *= max(1.0, weights[other].sum() / max(weights[own].sum(), 1e-9))
    # Balance the classes, so a big wall does not drown a small door.
    class_total = np.bincount(target, weights=weights, minlength=n_mat)
    weights = weights / np.maximum(class_total[target], 1e-9) * len(train) / len(np.unique(target))

    dev = device()
    x_all = torch.from_numpy(sites.features.astype(np.float32)).to(dev)
    mu, sd = (
        x_all[torch.from_numpy(seen).to(dev)].mean(0),
        x_all[torch.from_numpy(seen).to(dev)].std(0) + 1e-4,
    )
    x_all = (x_all - mu) / sd
    x = x_all[torch.from_numpy(train).to(dev)]
    y = torch.from_numpy(target).to(dev)
    wt = torch.from_numpy(weights.astype(np.float32)).to(dev)
    present = torch.zeros(n_mat, dtype=torch.bool, device=dev)
    present[y.unique()] = True
    linear = torch.nn.Linear(x.shape[1], n_mat).to(dev)
    optim = torch.optim.Adam(linear.parameters(), lr=0.02, weight_decay=1e-4)
    say(
        f"Learning {int(present.sum())} materials from {int(labelled.sum()):,} examples "
        f"(+{len(prior_idx):,} from the current labels)…"
    )
    for epoch in range(epochs):
        if epoch % 50 == 0:
            check(cancel_token)
        logits = linear(x).masked_fill(~present, -1e4)
        loss = (torch.nn.functional.cross_entropy(logits, y, reduction="none") * wt).mean()
        optim.zero_grad()
        loss.backward()
        optim.step()
    with torch.no_grad():
        probs = torch.softmax(linear(x_all).masked_fill(~present, -1e4), dim=1).cpu().numpy()
    probs[~seen] = 0
    probs[labelled] = np.eye(n_mat, dtype=np.float32)[user[labelled]]
    say("Smoothing over neighbouring points…")
    probs = smooth(sites, probs, keep_mask=labelled)
    label, conf = _decide(probs)
    return MaterialMap(
        list(current.materials),
        label,
        conf,
        current.user_label.copy(),
        current.proposal,
        current.cluster,
    )


# -- points ----------------------------------------------------------------------


def site_of_points(sites: SiteFeatures, xyz: np.ndarray) -> np.ndarray:
    """Nearest site of each point (UNKNOWN when none is within 2 voxels:
    points added after the materials were detected)."""
    from scipy.spatial import cKDTree

    dist, idx = cKDTree(sites.centres).query(
        np.asarray(xyz, dtype=np.float32), k=1, distance_upper_bound=2 * sites.voxel
    )
    return np.where(np.isfinite(dist), idx, UNKNOWN).astype(np.int64)


def point_colors(
    material_map: MaterialMap, point_site: np.ndarray, shade_confidence: bool = True
) -> np.ndarray:
    """(n, 4) float32 RGBA per point; less confident labels are darker."""
    palette = material_map.palette()
    label = np.where(
        point_site >= 0, material_map.label[np.maximum(point_site, 0)], UNKNOWN
    ).astype(np.int64)
    rgb = palette[np.where(label >= 0, label, len(palette) - 1)]
    if shade_confidence:
        conf = np.where(
            point_site >= 0, material_map.confidence[np.maximum(point_site, 0)], 0
        ).astype(np.float32)
        rgb = rgb * (0.45 + 0.55 * conf)[:, None]
    return np.c_[rgb, np.ones(len(rgb), dtype=np.float32)].astype(np.float32)


def vertex_materials(
    sites: SiteFeatures, material_map: MaterialMap, xyz: np.ndarray, with_labels: bool = False
):
    """(n, 2) float32 roughness and metallic of each point, from the kind
    of its site's material; the less confident the label, the closer to
    a plain rough surface (as are points with no site). `with_labels`:
    also the label (UNKNOWN: none) and its confidence per point."""
    default = np.float32([KIND_BY_KEY["other"].roughness, KIND_BY_KEY["other"].metallic])
    table = np.array(
        [
            [
                KIND_BY_KEY.get(m.kind, KIND_BY_KEY["other"]).roughness,
                KIND_BY_KEY.get(m.kind, KIND_BY_KEY["other"]).metallic,
            ]
            for m in material_map.materials
        ]
        + [default],
        dtype=np.float32,
    ).reshape(-1, 2)
    site = site_of_points(sites, xyz)
    known = site >= 0
    label = np.where(known, material_map.label[np.maximum(site, 0)], UNKNOWN).astype(np.int64)
    conf = np.where(known & (label >= 0), material_map.confidence[np.maximum(site, 0)], 0).astype(
        np.float32
    )
    value = table[np.where(label >= 0, label, len(table) - 1)]
    values = (default + conf[:, None] * (value - default)).astype(np.float32)
    return (values, label, conf) if with_labels else values


def looks_aerial(model_dir: Path, centres: np.ndarray, up: np.ndarray) -> bool:
    """Most cameras above nearly all of the model: a drone flight."""
    import pycolmap

    up = np.asarray(up, dtype=np.float64) / max(np.linalg.norm(up), 1e-12)
    rec = pycolmap.Reconstruction(str(model_dir))
    cams = np.array(
        [np.asarray(im.projection_center()) for im in rec.images.values() if im.has_pose]
    )
    if len(cams) == 0:
        return False
    top = np.percentile(centres @ up, 95)
    return bool(np.mean(cams @ up > top) > 0.6)


def detect_materials(
    xyz: np.ndarray,
    model_dir: Path,
    image_dir: Path,
    work_dir: Path,
    features_path: Path | None = None,
    up: np.ndarray | None = None,
    progress: Callable[[str], None] | None = None,
    cancel_token: CancelToken | None = None,
) -> MaterialResult:
    """Fuse features (or reuse `features_path` from an earlier run on the
    same cloud), propose materials and save both under `work_dir`."""
    say = progress or (lambda _m: None)
    work_dir.mkdir(parents=True, exist_ok=True)
    point_site = None
    if features_path is not None and features_path.is_file():
        say("Reusing the photo features computed before")
        sites = SiteFeatures.load(features_path)
    else:
        sites, point_site = fuse_features(xyz, model_dir, image_dir, say, cancel_token)
        features_path = work_dir / "features.npz"
        sites.save(features_path)
    aerial = up is not None and looks_aerial(model_dir, sites.centres, up)
    say("Scene seen from the air (drone)" if aerial else "Scene photographed from the ground")
    material_map = propose_materials(sites, image_dir, say, cancel_token, aerial=aerial)
    labels_path = work_dir / "labels_auto.npz"
    material_map.save(labels_path)
    for row in material_map.proposal:
        name = material_map.materials[row["material"]].name if row["material"] >= 0 else "?"
        say(
            f"  texture {row['cluster']:2d}: {row['sites']:7,} sites -> {name}  "
            + ", ".join(f"{k} {p:.0%}" for k, p in row["top"])
        )
    return MaterialResult(sites, material_map, features_path, labels_path, point_site)
