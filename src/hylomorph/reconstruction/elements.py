"""Building elements: wall, door, window, floor, roof, vegetation, for
sections that show what was cut, as an architect draws it.

Two kinds of evidence, combined:

1. **Photos (DINOv2 + SigLIP).** The dense cloud on sites, each with one
   DINOv2 descriptor fused from every photo that sees it (as Detect
   Materials does, and reusing its features when there are some). Sites
   are grouped by texture; crops a few metres wide from each group's best
   photos go through SigLIP against text such as "a wooden door" or "a
   tiled roof", and each group gets a probability per element.
2. **Geometry.** Each site's normal and height over the ground: a
   vertical face is a wall (or a door or a window in one), a horizontal
   one low down is floor or ground, high up a roof; colour picks out
   vegetation. Photos alone confuse a flat roof and a courtyard; geometry
   alone a door and the wall around it.

The two multiply (photos × geometry), are smoothed over neighbouring
sites, and each site keeps its element and a confidence.

**Openings.** Flat walls are found in the cloud (region growing, see
segmentation) and each is laid flat on its own plane as a grid of
occupied cells. A hole with wall on both sides and above it is an
opening: reaching the bottom of the wall, a door; with wall under it
(a sill), a window. A gap open at the top is a ruin or the end of a wall,
not an opening. Groups of sites the photos call door or window on a wall
(a closed door, shutters) are openings too.

Sections then colour each cut segment by the element of the sites around
it, and draw doors and windows that the plane crosses with their symbols
(see `style`).
"""

from __future__ import annotations

import json
import math
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

from hylomorph.engines.cancel import CancelToken, check


@dataclass(frozen=True)
class Element:
    key: str
    name: str
    color: tuple[float, float, float]
    prompts: tuple[str, ...]


ELEMENTS: tuple[Element, ...] = (
    Element(
        "wall",
        "Wall",
        (0.55, 0.6, 0.7),
        (
            "a stone wall",
            "a plastered wall",
            "a brick wall",
            "the facade of a house",
            "a whitewashed wall",
        ),
    ),
    Element(
        "door",
        "Door",
        (0.6, 0.38, 0.18),
        ("a wooden door", "a metal door", "a doorway", "a garage door", "a door in a wall"),
    ),
    Element(
        "window",
        "Window",
        (0.35, 0.7, 0.95),
        ("a window", "a glass window", "window shutters", "a barred window", "a window in a wall"),
    ),
    Element(
        "floor",
        "Floor / ground",
        (0.82, 0.72, 0.52),
        ("the ground", "a dirt path", "a concrete floor", "a paved courtyard", "grass", "gravel"),
    ),
    Element(
        "roof",
        "Roof",
        (0.8, 0.42, 0.3),
        ("a tiled roof", "clay roof tiles", "a corrugated metal roof", "a flat roof", "a roof"),
    ),
    Element(
        "vegetation", "Vegetation", (0.25, 0.6, 0.25), ("trees", "bushes", "shrubs", "a hedge")
    ),
    Element("other", "Other", (0.6, 0.6, 0.6), ()),
)
KEYS = [e.key for e in ELEMENTS]
INDEX = {k: i for i, k in enumerate(KEYS)}
UNKNOWN = -1
CLUSTERS = 40
CROPS_PER_CLUSTER = 12
#: Crop side around a site, in metres (in units without a scale: voxels x 40).
CROP_METRES = 3.0
#: Opening sizes kept, metres.
OPENING_WIDTH = (0.45, 4.0)
OPENING_HEIGHT = (0.4, 3.5)
#: A door is at least this tall and starts this close to the ground; a window has a sill higher than this.
DOOR_MIN_HEIGHT = 1.6
DOOR_MAX_SILL = 0.35
WINDOW_MIN_SILL = 0.25
DEFAULT_THICKNESS = 0.3
GREEN_INDEX = 0.06


@dataclass
class Opening:
    kind: str  # door | window
    p0: tuple[float, float]  # ends on the wall face, map frame x, y
    p1: tuple[float, float]
    z0: float
    z1: float
    normal: tuple[float, float]  # of the wall face, horizontal
    thickness: float = DEFAULT_THICKNESS
    source: str = "geometry"  # or "photos"

    @property
    def width(self) -> float:
        return math.dist(self.p0, self.p1)


@dataclass
class ElementMap:
    """Element of each site (map frame), and the openings found."""

    centres: np.ndarray  # (n, 3) float32, map frame
    label: np.ndarray  # (n,) int16 into KEYS, UNKNOWN where none
    confidence: np.ndarray  # (n,) float16
    voxel: float
    openings: list[Opening] = field(default_factory=list)
    units: str = "m"

    def save(self, path: Path) -> Path:
        np.savez(
            path,
            centres=self.centres,
            label=self.label,
            confidence=self.confidence,
            voxel=np.float64(self.voxel),
            units=np.array(self.units),
            openings=np.array(json.dumps([asdict(o) for o in self.openings])),
        )
        return path

    @classmethod
    def load(cls, path: Path) -> ElementMap:
        with np.load(path) as data:
            openings = [
                Opening(
                    **{
                        **o,
                        "p0": tuple(o["p0"]),
                        "p1": tuple(o["p1"]),
                        "normal": tuple(o["normal"]),
                    }
                )
                for o in json.loads(str(data["openings"]))
            ]
            return cls(
                data["centres"],
                data["label"],
                data["confidence"],
                float(data["voxel"]),
                openings,
                str(data["units"]),
            )

    def counts(self) -> dict[str, int]:
        valid = self.label >= 0
        n = np.bincount(self.label[valid], minlength=len(KEYS))
        return {k: int(n[i]) for i, k in enumerate(KEYS)}

    def summary(self) -> str:
        doors = sum(1 for o in self.openings if o.kind == "door")
        windows = sum(1 for o in self.openings if o.kind == "window")
        counts = self.counts()
        total = max(sum(counts.values()), 1)
        shares = ", ".join(
            f"{e.name.lower()} {counts[e.key] / total:.0%}" for e in ELEMENTS if counts[e.key]
        )
        return f"{doors} door(s), {windows} window(s); {shares}"


# ------------------------------------------------------------------ geometry


def ground_heights(
    xyz: np.ndarray, cell: float, window: float
) -> Callable[[np.ndarray], np.ndarray]:
    """Ground under any x, y. Progressive morphological filter (Zhang et
    al. 2003): the lowest point per cell, opened with growing windows up
    to `window` (wider than a building); a cell that a window lowers by
    more than the terrain's slope allows is not ground (roof, tree, car).
    The ground left is filled in under what was taken out, and smoothed.
    Unlike one wide opening, sloping and terraced ground stays ground."""
    from scipy import ndimage

    lo = xyz[:, :2].min(axis=0)
    ij = ((xyz[:, :2] - lo) / cell).astype(np.int64)
    shape = tuple(ij.max(axis=0) + 1)
    grid = np.full(shape, np.inf)
    np.minimum.at(grid, (ij[:, 0], ij[:, 1]), xyz[:, 2])
    seen = np.isfinite(grid)
    if not seen.any():
        base = float(np.percentile(xyz[:, 2], 1))
        return lambda q: np.full(len(q), base)
    # empty cells take their nearest seen cell's height
    _, (ni, nj) = ndimage.distance_transform_edt(~seen, return_indices=True)
    surface = grid[ni, nj]
    # stray points far below their neighbours (matching errors) are not ground
    median = ndimage.median_filter(surface, size=5)
    surface = np.where(surface < median - 4 * cell, median, surface)
    ground = np.ones(shape, bool)
    slope, dh0, dh_max = 0.3, 0.6 * cell, 6.0 * cell
    previous, size = 1, 3
    top = max(3, int(window / cell) | 1)
    while True:
        opened = ndimage.grey_opening(surface, size=(size, size))
        dh = min(dh0 + slope * (size - previous) * cell, dh_max)
        ground &= surface - opened <= dh
        surface = opened
        if size >= top:
            break
        previous, size = size, min(2 * size - 1, top)
    keep = ground & seen
    if not keep.any():
        keep = seen
    _, (gi, gj) = ndimage.distance_transform_edt(~keep, return_indices=True)
    smooth = ndimage.uniform_filter(np.where(keep, grid, grid[gi, gj]), size=3)

    def at(q: np.ndarray) -> np.ndarray:
        k = np.clip(((np.asarray(q)[:, :2] - lo) / cell).astype(np.int64), 0, np.array(shape) - 1)
        return smooth[k[:, 0], k[:, 1]]

    return at


def geometric_prior(
    normals: np.ndarray | None,
    height: np.ndarray,
    rgb: np.ndarray | None,
    metres: bool,
    scale: float,
) -> np.ndarray:
    """(n, elements) what the shape and height allow, before the photos."""
    n = len(height)
    prior = np.ones((n, len(KEYS)), np.float32)
    if normals is not None:
        up = np.abs(normals[:, 2])
        vertical = up < 0.35
        flat = up > 0.8
        prior[vertical, INDEX["floor"]] *= 0.1
        prior[vertical, INDEX["roof"]] *= 0.15
        for k in ("wall", "door", "window"):
            prior[flat, INDEX[k]] *= 0.08
            prior[~vertical & ~flat, INDEX[k]] *= 0.4
    unit = 1.0 if metres else scale
    low = height < 0.5 * unit
    high = height > 2.0 * unit
    prior[low, INDEX["roof"]] *= 0.1
    prior[high, INDEX["floor"]] *= 0.15
    prior[height > 3.5 * unit, INDEX["door"]] *= 0.2  # doors are on the ground floor (mostly)
    prior[height < 0.3 * unit, INDEX["window"]] *= 0.3
    if rgb is not None:
        c = rgb.astype(np.float32) / max(float(rgb.max()), 1.0)
        green = (2 * c[:, 1] - c[:, 0] - c[:, 2]) / np.maximum(c.sum(axis=1), 1e-6)
        veg = green > GREEN_INDEX
        prior[veg, INDEX["vegetation"]] *= 4.0
        prior[~veg, INDEX["vegetation"]] *= 0.3
    prior[:, INDEX["other"]] *= 0.3
    return prior


def find_openings(
    xyz: np.ndarray,
    rgb: np.ndarray | None,
    spacing: float,
    metres: bool,
    progress: Callable[[str], None] | None = None,
    cancel_token: CancelToken | None = None,
) -> list[Opening]:
    """Holes in the flat walls of the cloud (map frame, z up)."""
    from scipy import ndimage

    from hylomorph.reconstruction import segmentation

    say = progress or (lambda _m: None)
    say("Finding the walls…")
    seg = segmentation.detect_surfaces(xyz, rgb, np.array([0.0, 0.0, 1.0]), say, cancel_token)
    unit = 1.0 if metres else spacing / 0.02
    cell = max(2.5 * spacing, 0.04 * unit)
    found: list[Opening] = []
    walls = [s for s in seg.surfaces if s.kind == "wall"]
    say(f"Looking for doors and windows in {len(walls)} walls…")
    for surface in walls:
        check(cancel_token)
        pts = xyz[seg.labels == surface.id]
        if len(pts) < 200:
            continue
        nrm = np.array([surface.normal[0], surface.normal[1], 0.0])
        if np.linalg.norm(nrm) < 1e-6:
            continue
        nrm /= np.linalg.norm(nrm)
        d = np.array([-nrm[1], nrm[0], 0.0])
        along, z = pts @ d, pts[:, 2]
        a_lo, z_lo = along.min(), z.min()
        cols = int((along.max() - a_lo) / cell) + 1
        rows = int((z.max() - z_lo) / cell) + 1
        if cols < 6 or rows < 6 or cols * rows > 4_000_000:
            continue
        occ = np.zeros((rows, cols), bool)
        occ[((z - z_lo) / cell).astype(int), ((along - a_lo) / cell).astype(int)] = True
        occ = ndimage.binary_closing(occ, structure=np.ones((3, 3)), iterations=1, border_value=1)
        holes, count = ndimage.label(~occ)
        if count == 0:
            continue
        face = float(np.median(pts @ nrm))
        for index, sl in enumerate(ndimage.find_objects(holes), start=1):
            if sl is None:
                continue
            r0, r1 = sl[0].start, sl[0].stop
            c0, c1 = sl[1].start, sl[1].stop
            if c0 == 0 or c1 == cols or r1 == rows:
                continue  # open at a side or at the top: the end of a wall, a ruin
            width, height = (c1 - c0) * cell / unit, (r1 - r0) * cell / unit
            if not (
                OPENING_WIDTH[0] <= width <= OPENING_WIDTH[1]
                and OPENING_HEIGHT[0] <= height <= OPENING_HEIGHT[1]
            ):
                continue
            if (holes[sl] == index).mean() < 0.6:
                continue  # not a rectangle-ish hole
            kind = "door" if r0 <= 1 else "window"
            a0, a1 = a_lo + c0 * cell, a_lo + c1 * cell
            p0 = d[:2] * a0 + nrm[:2] * face
            p1 = d[:2] * a1 + nrm[:2] * face
            found.append(
                Opening(
                    kind,
                    (float(p0[0]), float(p0[1])),
                    (float(p1[0]), float(p1[1])),
                    float(z_lo + r0 * cell),
                    float(z_lo + r1 * cell),
                    (float(nrm[0]), float(nrm[1])),
                    DEFAULT_THICKNESS * unit,
                )
            )
    return merge_openings(found, unit)


def merge_openings(openings: list[Opening], unit: float = 1.0) -> list[Opening]:
    """One opening for the two faces of a wall: same kind, overlapping,
    facing apart less than a wall's thickness; the gap is the thickness."""
    kept: list[Opening] = []
    for o in sorted(openings, key=lambda o: -o.width):
        n = np.array(o.normal)
        mid = (np.array(o.p0) + np.array(o.p1)) / 2
        twin = None
        for k in kept:
            kn = np.array(k.normal)
            if abs(abs(float(n @ kn)) - 1) > 0.05:
                continue
            kmid = (np.array(k.p0) + np.array(k.p1)) / 2
            across = abs(float((mid - kmid) @ kn))
            along = abs(float((mid - kmid) @ np.array([-kn[1], kn[0]])))
            if (
                across < 0.9 * unit
                and along < max(o.width, k.width) / 2
                and min(o.z1, k.z1) > max(o.z0, k.z0)
            ):
                twin = k
                if across > 0.05 * unit:
                    k.thickness = float(across)
                break
        if twin is None:
            kept.append(o)
    return kept


def plausible(
    openings: list[Opening], ground: Callable[[np.ndarray], np.ndarray], unit: float = 1.0
) -> list[Opening]:
    """Doors from the ground up and tall enough; windows with a sill."""
    kept = []
    for o in openings:
        mid = (np.array(o.p0) + np.array(o.p1)) / 2
        base = float(ground(np.array([[mid[0], mid[1], 0.0]]))[0])
        sill, height = (o.z0 - base) / unit, (o.z1 - o.z0) / unit
        if o.kind == "door" and (sill > DOOR_MAX_SILL or height < DOOR_MIN_HEIGHT):
            if sill > WINDOW_MIN_SILL and o.source == "geometry":
                o.kind = "window"  # a hole off the ground: a window after all
            else:
                continue
        elif o.kind == "window" and sill < WINDOW_MIN_SILL:
            if height >= DOOR_MIN_HEIGHT:
                o.kind = "door"
            else:
                continue
        kept.append(o)
    return kept


# ------------------------------------------------------------------ photos


def _crops(
    sites, chosen: np.ndarray, image_dir: Path, metres: bool, say, cancel_token
) -> list[np.ndarray]:
    """A few metres of the scene around each chosen site, from its best photo."""
    from PIL import Image

    from hylomorph.reconstruction.materials import _stretch

    out: list[np.ndarray | None] = [None] * len(chosen)
    views = sites.best_view[chosen]
    unique = np.unique(views)
    for i, view in enumerate(unique):
        check(cancel_token)
        if i % 10 == 0:
            say(f"Cutting sample crops {i + 1}/{len(unique)} photos")
        with Image.open(image_dir / sites.view_names[view]) as picture:
            rgb = picture.convert("RGB")
            width, height = rgb.size
            for j in np.flatnonzero(views == view):
                site = chosen[j]
                per_unit = sites.best_scale[site] / max(sites.voxel, 1e-12)
                side = int(CROP_METRES * per_unit) if metres else int(40 * sites.best_scale[site])
                side = int(np.clip(side, 160, 900))
                side = min(side, width, height)
                x0 = int(np.clip(sites.best_px[site, 0] - side / 2, 0, width - side))
                y0 = int(np.clip(sites.best_px[site, 1] - side / 2, 0, height - side))
                out[j] = _stretch(np.asarray(rgb.crop((x0, y0, x0 + side, y0 + side))))
    return [c for c in out if c is not None]


def photo_probabilities(
    sites, image_dir: Path, aerial: bool, metres: bool, progress=None, cancel_token=None
) -> np.ndarray:
    """(n, elements) from SigLIP on texture groups (DINOv2)."""
    import torch

    from hylomorph.ai import backbones, device
    from hylomorph.reconstruction.materials import AERIAL_TEMPLATE, GROUND_TEMPLATE, _kmeans

    say = progress or (lambda _m: None)
    n = len(sites)
    seen = np.flatnonzero(sites.seen)
    probs = np.zeros((n, len(KEYS)), np.float32)
    if len(seen) < CLUSTERS:
        return probs + 1.0 / len(KEYS)
    say(f"Grouping sites into {CLUSTERS} textures…")
    x = torch.from_numpy(sites.features[seen].astype(np.float32)).to(device())
    centroids = _kmeans(x, CLUSTERS)
    sim = x @ centroids.T
    assign = sim.argmax(dim=1).cpu().numpy()
    closeness = sim.max(dim=1).values.cpu().numpy()
    rng = np.random.default_rng(0)
    chosen: list[int] = []
    owner: list[int] = []
    for c in range(len(centroids)):
        members = np.flatnonzero(assign == c)
        if len(members) == 0:
            continue
        typical = members[closeness[members] >= np.median(closeness[members])]
        pick = rng.choice(typical, min(CROPS_PER_CLUSTER, len(typical)), replace=False)
        chosen.extend(seen[pick])
        owner.extend([c] * len(pick))
    crops = _crops(sites, np.asarray(chosen), image_dir, metres, say, cancel_token)
    say("Naming each texture with SigLIP (wall, door, window, floor, roof…)…")
    named = [e for e in ELEMENTS if e.prompts]
    template = AERIAL_TEMPLATE if aerial else GROUND_TEMPLATE
    texts = [template.format(p) for e in named for p in e.prompts]
    emb = backbones.image_embeddings(crops)
    sims = emb @ backbones.text_embeddings(texts).T
    who = torch.tensor([i for i, e in enumerate(named) for _ in e.prompts], device=sims.device)
    per = torch.full((len(sims), len(named)), -1.0, device=sims.device)
    per = per.scatter_reduce(1, who.expand(len(sims), -1), sims, reduce="amax")
    scale, _ = backbones.logit_scale()
    crop_probs = torch.softmax(per * scale, dim=1).cpu().numpy()
    owner_arr = np.asarray(owner)
    for c in range(len(centroids)):
        rows = owner_arr == c
        if rows.any():
            p = crop_probs[rows].mean(axis=0)
            probs[seen[assign == c], : len(named)] = p
    probs[:, INDEX["other"]] = 0.05
    probs[~sites.seen] = 1.0 / len(KEYS)
    return probs


def photo_openings(
    centres: np.ndarray, label: np.ndarray, voxel: float, metres: bool
) -> list[Opening]:
    """Groups of sites the photos call door or window, standing upright:
    closed doors, shutters (no hole in the cloud)."""
    from scipy import ndimage

    unit = 1.0 if metres else voxel / 0.05
    out: list[Opening] = []
    for kind in ("door", "window"):
        pts = centres[label == INDEX[kind]]
        if len(pts) < 20:
            continue
        cell = max(voxel * 1.5, 0.1 * unit)
        lo = pts.min(axis=0)
        ijk = ((pts - lo) / cell).astype(np.int64)
        grid = np.zeros(tuple(ijk.max(axis=0) + 1), bool)
        grid[ijk[:, 0], ijk[:, 1], ijk[:, 2]] = True
        groups, count = ndimage.label(grid, structure=np.ones((3, 3, 3)))
        for g in range(1, count + 1):
            member = groups[ijk[:, 0], ijk[:, 1], ijk[:, 2]] == g
            p = pts[member]
            if len(p) < 15:
                continue
            centred = p[:, :2] - p[:, :2].mean(axis=0)
            _, _, vt = np.linalg.svd(centred, full_matrices=False)
            d = vt[0]
            along = centred @ d
            width = (along.max() - along.min()) / unit
            height = (p[:, 2].max() - p[:, 2].min()) / unit
            if not (
                OPENING_WIDTH[0] <= width <= OPENING_WIDTH[1]
                and OPENING_HEIGHT[0] * 0.8 <= height <= OPENING_HEIGHT[1]
            ):
                continue
            mid = p[:, :2].mean(axis=0)
            p0, p1 = mid + d * along.min(), mid + d * along.max()
            normal = np.array([-d[1], d[0]])
            out.append(
                Opening(
                    kind,
                    (float(p0[0]), float(p0[1])),
                    (float(p1[0]), float(p1[1])),
                    float(p[:, 2].min()),
                    float(p[:, 2].max()),
                    (float(normal[0]), float(normal[1])),
                    DEFAULT_THICKNESS * unit,
                    "photos",
                )
            )
    return out


# ------------------------------------------------------------------ whole


def detect_elements(
    xyz: np.ndarray,
    rgb: np.ndarray | None,
    frame,
    model_dir: Path,
    image_dir: Path,
    work_dir: Path,
    features_path: Path | None = None,
    progress: Callable[[str], None] | None = None,
    cancel_token: CancelToken | None = None,
) -> tuple[ElementMap, Path, Path]:
    """Elements of the dense cloud `xyz` (reconstruction coordinates;
    `frame` the upright map frame). Returns (map, saved path, features
    path)."""
    from hylomorph.reconstruction import materials
    from hylomorph.reconstruction.materials import SiteFeatures, fuse_features, looks_aerial

    say = progress or (lambda _m: None)
    work_dir.mkdir(parents=True, exist_ok=True)
    if features_path is not None and features_path.is_file():
        say("Reusing the photo features computed before (Detect Materials)")
        sites = SiteFeatures.load(features_path)
    else:
        sites, _point_site = fuse_features(xyz, model_dir, image_dir, say, cancel_token)
        features_path = work_dir / "features.npz"
        sites.save(features_path)
    check(cancel_token)
    metres = frame.units == "m"
    centres = frame.to_plane(sites.centres.astype(np.float64))
    up_cloud = np.asarray(frame.linear, dtype=np.float64)[2]
    aerial = looks_aerial(model_dir, sites.centres, up_cloud / np.linalg.norm(up_cloud))
    say("Scene seen from the air (drone)" if aerial else "Scene photographed from the ground")
    photo = photo_probabilities(sites, image_dir, aerial, metres, say, cancel_token)
    check(cancel_token)

    say("Combining with the shape: normals and height over the ground…")
    normals = materials._normals(centres)
    unit = 1.0 if metres else sites.voxel / 0.05
    ground = ground_heights(centres, max(0.5 * unit, 2 * sites.voxel), 30.0 * unit)
    height = centres[:, 2] - ground(centres)
    site_rgb = None
    if rgb is not None and len(rgb) == len(xyz):
        from scipy.spatial import cKDTree

        sample = np.random.default_rng(0).choice(len(xyz), min(len(xyz), 2_000_000), replace=False)
        _, nearest = cKDTree(np.asarray(xyz)[sample]).query(sites.centres, workers=-1)
        site_rgb = np.asarray(rgb)[sample][nearest]
    probs = photo * geometric_prior(normals, height, site_rgb, metres, unit)
    probs /= np.maximum(probs.sum(axis=1, keepdims=True), 1e-9)
    probs = materials.smooth(sites, probs)
    label, conf = materials._decide(probs)

    sample = np.random.default_rng(1).choice(len(xyz), min(len(xyz), 3_000_000), replace=False)
    points = frame.to_plane(np.asarray(xyz)[sample])
    openings = find_openings(
        points,
        None if rgb is None else np.asarray(rgb)[sample],
        sites.voxel / 2,
        metres,
        say,
        cancel_token,
    )
    from_photos = photo_openings(centres, label, sites.voxel, metres)
    for o in from_photos:  # only where the cloud had no hole
        mid = (np.array(o.p0) + np.array(o.p1)) / 2
        if all(
            np.linalg.norm(mid - (np.array(g.p0) + np.array(g.p1)) / 2) > max(g.width, o.width)
            for g in openings
        ):
            openings.append(o)
    openings = plausible(openings, ground, unit)
    emap = ElementMap(centres.astype(np.float32), label, conf, sites.voxel, openings, frame.units)
    path = emap.save(work_dir / "elements.npz")
    say(f"Elements: {emap.summary()}")
    return emap, path, features_path


# ------------------------------------------------------------------ sections


CLASS_OF = {
    "wall": "wall",
    "door": "door",
    "window": "window",
    "floor": "floor",
    "roof": "roof",
    "vegetation": "vegetation",
    "other": "other",
}


class SectionStyler:
    """Colours and symbols for sections from an ElementMap (map frame)."""

    def __init__(self, emap: ElementMap) -> None:
        from scipy.spatial import cKDTree

        self.emap = emap
        self.tree = cKDTree(emap.centres)
        self.palette = np.array([e.color for e in ELEMENTS] + [(0.5, 0.5, 0.5)], np.float32)
        self._beyond_cache: tuple[int, np.ndarray] | None = None

    def labels_at(self, xyz: np.ndarray) -> np.ndarray:
        """Element index (or UNKNOWN) of map-frame points, from the nearest site."""
        if len(xyz) == 0:
            return np.zeros(0, np.int64)
        dist, idx = self.tree.query(xyz, workers=-1)
        label = self.emap.label[idx].astype(np.int64)
        label[dist > 4 * self.emap.voxel] = UNKNOWN
        return label

    def beyond_colours(self, points: np.ndarray) -> np.ndarray:
        """Light element colours for the beyond picture (cached per cloud)."""
        if self._beyond_cache is not None and self._beyond_cache[0] == id(points):
            return self._beyond_cache[1]
        label = self.labels_at(points)
        rgb = 0.55 * self.palette[label] + 0.45 * 0.35  # muted toward grey
        self._beyond_cache = (id(points), rgb)
        return rgb

    def classes_of(self, cut, s) -> np.ndarray:
        """Element of each cut segment (or cut point) from the sites around it."""
        from hylomorph.reconstruction import sections as sc

        mids = cut.segments.mean(axis=1) if len(cut.segments) else cut.points
        if len(mids) == 0:
            return np.zeros(0, dtype=object)
        label = self.labels_at(sc.from_paper(mids, s))
        return np.array([KEYS[k] if k >= 0 else "cut" for k in label], dtype=object)

    def mark(self, cut, s, classes: np.ndarray) -> tuple[np.ndarray, list[tuple[str, np.ndarray]]]:
        """Doors and windows the section crosses: their cut pieces take
        their class, and their symbols (paper coordinates) are drawn."""
        classes = np.asarray(classes, dtype=object).copy()
        symbols: list[tuple[str, np.ndarray]] = []
        for o in self.emap.openings:
            if s.kind == "horizontal":
                if not (o.z0 < s.height < o.z1):
                    continue
                self._mark_plan(o, s, cut, classes, symbols)
            else:
                self._mark_vertical(o, s, cut, classes, symbols)
        return classes, symbols

    def style(self, cut, s):
        """(Styled, symbols, None) from the sites alone."""
        from hylomorph.reconstruction import sections as sc

        classes, symbols = self.mark(cut, s, self.classes_of(cut, s))
        seg = classes if len(cut.segments) else np.zeros(0, dtype=object)
        return (
            sc.Styled(np.asarray(seg, dtype=str), sc.loop_classes(cut, seg) if len(seg) else []),
            symbols,
            None,
        )

    def _mark_plan(self, o: Opening, s, cut, classes, symbols) -> None:
        from hylomorph.reconstruction import sections as sc

        p0, p1, n = np.array(o.p0), np.array(o.p1), np.array(o.normal)
        d = (p1 - p0) / max(o.width, 1e-9)
        t = o.thickness
        # which side of the face the wall body is: from the cut around the opening
        side = -1.0
        if len(cut.segments):
            mids = sc.from_paper(cut.segments.mean(axis=1), s)[:, :2]
            rel = mids - p0
            along, across = rel @ d, rel @ n
            near = (np.abs(across) < t + 0.3) & (
                (np.abs(along) < 1.0) | (np.abs(along - o.width) < 1.0)
            )
            if near.any():
                side = -1.0 if np.median(across[near]) < 0 else 1.0
            jamb_a = (np.abs(across) < t + 0.3) & (along > -0.6) & (along < 0.1)
            jamb_b = (np.abs(across) < t + 0.3) & (along > o.width - 0.1) & (along < o.width + 0.6)
            if not (jamb_a.any() and jamb_b.any()):
                return  # no wall cut on both sides here: nothing to draw
            inside = (along > 0.02) & (along < o.width - 0.02) & (np.abs(across) < t + 0.15)
            classes[inside] = o.kind
        else:
            return
        body = n * side  # from the face into the wall
        a, b = p0, p1
        a_in, b_in = p0 + body * t, p1 + body * t

        def paper(*pts):
            return sc.to_paper(np.array([[*p, s.height] for p in pts]), s)[0]

        symbols.append((o.kind, paper(a, a_in)))  # jambs
        symbols.append((o.kind, paper(b, b_in)))
        if o.kind == "window":
            for f in (0.0, 0.5, 1.0):
                symbols.append(("window", paper(a + body * t * f, b + body * t * f)))
        else:
            # leaf open 90° to the outside of the face, hinged at a, and its swing
            out = -body
            leaf_end = a + out * o.width
            symbols.append(("door", paper(a, leaf_end)))
            angles = np.linspace(0, math.pi / 2, 16)
            arc = [a + o.width * (math.cos(t_) * d + math.sin(t_) * out) for t_ in angles]
            symbols.append(("door", paper(*arc)))

    def _mark_vertical(self, o: Opening, s, cut, classes, symbols) -> None:
        from hylomorph.reconstruction import sections as sc

        p0, p1 = np.array(o.p0), np.array(o.p1)
        corners = np.array([[*p0, o.z0], [*p1, o.z0], [*p1, o.z1], [*p0, o.z1]])
        paper, dist = sc.to_paper(corners, s)
        if dist[0] * dist[1] < 0:
            # the plane cuts the wall through the opening: a section through it
            t = dist[0] / (dist[0] - dist[1]) if dist[0] != dist[1] else 0.5
            u = float(paper[0, 0] + t * (paper[1, 0] - paper[0, 0]))
            half = o.thickness / 2 + 0.1
            if len(cut.segments):
                mids = cut.segments.mean(axis=1)
                inside = (
                    (np.abs(mids[:, 0] - u) < half + 0.15)
                    & (mids[:, 1] > o.z0 + 0.02)
                    & (mids[:, 1] < o.z1 - 0.02)
                )
                classes[inside] = o.kind
            symbols.append((o.kind, np.array([[u - half, o.z1], [u + half, o.z1]])))  # head
            if o.kind == "window":
                symbols.append(("window", np.array([[u - half, o.z0], [u + half, o.z0]])))  # sill
                symbols.append(("window", np.array([[u, o.z0], [u, o.z1]])))  # glazing
        elif dist.min() >= 0 and (s.depth <= 0 or dist.max() <= s.depth):
            # beyond: its outline in elevation
            symbols.append((o.kind, np.r_[paper, paper[:1]]))


__all__ = [
    "ELEMENTS",
    "KEYS",
    "ElementMap",
    "Opening",
    "SectionStyler",
    "detect_elements",
    "find_openings",
    "geometric_prior",
    "merge_openings",
]
