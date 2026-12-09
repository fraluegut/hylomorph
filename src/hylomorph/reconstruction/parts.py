"""What a drawing shows, part by part: columns, mouldings, carved
ornament, doors, signs… so each can be shown, faded or hidden.

1. DINOv2 describes every 14 px patch of the rendered view; the
   surface's shape there (its normal, how rough its relief is) is added,
   so a carved panel parts from the flat wall of the same stone.
2. The patches are grouped (k-means), the groups tidied (a patch takes
   its neighbours' group when they agree) and split into connected parts.
3. Each part is cut out of the view and SigLIP 2 names it from a
   vocabulary of architectural elements; each name belongs to a kind:
   structure, ornament, opening, fixture (signs, boxes, cables) or ground.

Needs the AI extra (torch, transformers); weights are those material
detection already uses.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np

from hylomorph.engines.cancel import CancelToken, check

#: The view is described at this longer side (a multiple of 14).
WORK_LONG_SIDE = 1120
GROUPS = 12
#: Weights of the shape against the look in the grouping.
NORMAL_WEIGHT = 0.35
RELIEF_WEIGHT = 0.35
#: Parts smaller than this many patches join their neighbours.
MIN_PATCHES = 10
TEMPLATE = "a photo of {}"

#: (name shown, kind, prompts)
VOCABULARY: tuple[tuple[str, str, tuple[str, ...]], ...] = (
    (
        "Column",
        "structure",
        ("a stone column", "a classical column with a capital", "a fluted column"),
    ),
    ("Pilaster", "structure", ("a pilaster on a wall", "a flat stone pilaster")),
    ("Ashlar wall", "structure", ("a wall of stone blocks", "ashlar masonry", "a stone wall")),
    ("Brick wall", "structure", ("a brick wall",)),
    (
        "Plastered wall",
        "structure",
        ("a painted plaster wall", "a rendered wall", "a stucco facade"),
    ),
    (
        "Stone frame",
        "structure",
        ("a stone door frame", "a stone jamb and lintel around a door", "a stone window surround"),
    ),
    ("Arch", "structure", ("a stone arch", "an archway")),
    (
        "Cornice",
        "structure",
        ("a cornice", "a stone cornice at the top of a wall", "eaves of a roof"),
    ),
    (
        "Moulding",
        "ornament",
        ("a decorative moulding", "a carved stone moulding", "a profiled molding"),
    ),
    (
        "Floral ornament",
        "ornament",
        (
            "floral carved ornament",
            "carved acanthus leaves",
            "a floral relief",
            "decorative scrollwork",
        ),
    ),
    (
        "Carved relief",
        "ornament",
        ("a carved relief sculpture", "a stone carving", "a coat of arms"),
    ),
    ("Statue", "ornament", ("a statue", "a sculpted figure")),
    (
        "Ironwork",
        "ornament",
        ("decorative wrought ironwork", "an iron grille", "a balcony railing"),
    ),
    (
        "Wooden door",
        "opening",
        ("a wooden door", "a wooden gate made of planks", "a varnished wooden door"),
    ),
    ("Metal door", "opening", ("a metal door", "a garage door", "a metal sheet")),
    ("Window", "opening", ("a window", "a glass window")),
    ("Roof", "structure", ("a tiled roof", "roof tiles")),
    ("Steps", "ground", ("stone steps", "a doorstep")),
    ("Pavement", "ground", ("pavement", "a cobbled street", "a paved sidewalk", "asphalt")),
    (
        "Sign",
        "fixture",
        ("a sign with text", "a poster", "a plaque with writing", "a street number plate"),
    ),
    ("Box", "fixture", ("an electrical box on a wall", "a meter cabinet", "an intercom")),
    ("Lamp", "fixture", ("a wall lamp", "a street light")),
    ("Cable", "fixture", ("electrical cables on a wall", "pipes on a wall")),
    ("Vegetation", "fixture", ("plants", "a tree", "ivy")),
)
KINDS = ("structure", "ornament", "opening", "fixture", "ground")
KIND_NAMES = {
    "structure": "Structure",
    "ornament": "Ornament",
    "opening": "Doors and windows",
    "fixture": "Fixtures (signs, boxes, cables)",
    "ground": "Ground",
}


@dataclass
class Element:
    id: int
    name: str
    kind: str
    score: float  # SigLIP's probability of the name
    area: float  # share of the drawing
    bbox: tuple[int, int, int, int]  # x0, y0, x1, y1 pixels
    #: Next best names, for the user to pick another.
    alternatives: list = field(default_factory=list)


@dataclass
class Elements:
    labels: np.ndarray  # (h, w) int32: element id, -1 = none
    elements: list[Element]

    def kind_mask(self, kind: str) -> np.ndarray:
        ids = [e.id for e in self.elements if e.kind == kind]
        return np.isin(self.labels, ids)

    def weight(self, opacity: dict[str, float]) -> np.ndarray:
        """(h, w) 0–1: per pixel, the opacity of its element's name (or
        kind) in `opacity`; 1 where not given or no element."""
        table = np.ones(len(self.elements) + 1, np.float32)
        for e in self.elements:
            table[e.id] = opacity.get(e.name, opacity.get(e.kind, 1.0))
        out = table[np.where(self.labels >= 0, self.labels, len(self.elements))]
        return out.astype(np.float32)


def _work(colour: np.ndarray, valid: np.ndarray) -> tuple[np.ndarray, int, int]:
    import cv2

    h, w = valid.shape
    scale = WORK_LONG_SIDE / max(h, w)
    ww, hh = max(14, round(w * scale / 14) * 14), max(14, round(h * scale / 14) * 14)
    rgb = np.where(valid[..., None], colour, 255).astype(np.uint8)
    return cv2.resize(rgb, (ww, hh), interpolation=cv2.INTER_AREA), hh // 14, ww // 14


def _patch_mean(a: np.ndarray, gh: int, gw: int) -> np.ndarray:
    import cv2

    return cv2.resize(a.astype(np.float32), (gw, gh), interpolation=cv2.INTER_AREA)


def _tidy(labels: np.ndarray, rounds: int = 2) -> np.ndarray:
    """Majority of each 3x3 neighbourhood (ignoring -1)."""
    k = labels.max() + 1
    if k <= 0:
        return labels
    from scipy import ndimage

    out = labels
    for _ in range(rounds):
        votes = np.stack(
            [ndimage.uniform_filter((out == c).astype(np.float32), 3) for c in range(k)]
        )
        best = votes.argmax(axis=0)
        out = np.where(labels >= 0, best, -1)
    return out


def _parts(labels: np.ndarray) -> np.ndarray:
    """Connected parts of each group; small ones take their surroundings'."""
    import cv2
    from scipy import ndimage

    parts = -np.ones_like(labels)
    n = 0
    for c in range(labels.max() + 1):
        count, comp = cv2.connectedComponents((labels == c).astype(np.uint8), connectivity=8)
        for j in range(1, count):
            sel = comp == j
            if sel.sum() >= MIN_PATCHES:
                parts[sel] = n
                n += 1
    orphan = (parts < 0) & (labels >= 0)
    if orphan.any() and (parts >= 0).any():
        _d, (rr, cc) = ndimage.distance_transform_edt(parts < 0, return_indices=True)
        parts[orphan] = parts[rr[orphan], cc[orphan]]
    return parts


def find_elements(
    colour: np.ndarray,
    valid: np.ndarray,
    normal: np.ndarray,
    field: np.ndarray,
    progress: Callable[[str], None] | None = None,
    cancel_token: CancelToken | None = None,
) -> Elements:
    """The elements of a rendered view: colour (h, w, 3) uint8, valid,
    normals in view coordinates (h, w, 3) and depth in pixels (h, w)."""
    import cv2
    import torch

    from hylomorph.ai import backbones
    from hylomorph.reconstruction import materials

    say = progress or (lambda _m: None)
    h, w = valid.shape
    rgb, gh, gw = _work(colour, valid)
    say("Elements: describing the view (DINOv2)…")
    feats = backbones.patch_features(rgb)  # (C, gh, gw)
    check(cancel_token)
    x = feats.permute(1, 2, 0).reshape(gh * gw, -1)
    x = x / x.norm(dim=1, keepdim=True).clamp_min(1e-6)
    # shape: mean normal and relief roughness per patch
    n = np.dstack([_patch_mean(np.where(valid, normal[..., k], 0), gh, gw) for k in range(3)])
    filled = np.where(valid, field, np.nanmedian(field[valid]) if valid.any() else 0).astype(
        np.float32
    )
    relief = filled - cv2.GaussianBlur(filled, (0, 0), max(h, w) / 80)
    rough = np.sqrt(_patch_mean(relief**2, gh, gw))
    rough = rough / (np.percentile(rough, 95) + 1e-6)
    shape = np.concatenate(
        [n.reshape(-1, 3) * NORMAL_WEIGHT, np.clip(rough, 0, 2).reshape(-1, 1) * RELIEF_WEIGHT],
        axis=1,
    )
    x = torch.cat([x, torch.from_numpy(shape).to(x.device, x.dtype)], dim=1)
    x = x / x.norm(dim=1, keepdim=True).clamp_min(1e-6)
    inside = _patch_mean(valid, gh, gw).reshape(-1) > 0.5
    if inside.sum() < GROUPS:
        return Elements(-np.ones((h, w), np.int32), [])
    say("Elements: grouping the parts…")
    idx = torch.from_numpy(np.flatnonzero(inside)).to(x.device)
    centroids = materials._kmeans(x[idx], GROUPS)
    assign = (x @ centroids.T).argmax(dim=1).cpu().numpy()
    labels = np.where(inside, assign, -1).reshape(gh, gw)
    parts = _parts(_tidy(labels))
    check(cancel_token)

    # full size: the parts' one-hot maps smoothed, the strongest wins
    count = int(parts.max()) + 1
    best = np.full((h, w), -1.0, np.float32)
    full = -np.ones((h, w), np.int32)
    for p in range(count):
        m = cv2.resize((parts == p).astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR)
        better = m > best
        best[better] = m[better]
        full[better] = p
    full[~valid] = -1

    say(f"Elements: naming {count} parts (SigLIP 2)…")
    crops, boxes = [], []
    for p in range(count):
        ys, xs = np.nonzero(full == p)
        if len(xs) == 0:
            crops.append(np.full((32, 32, 3), 255, np.uint8))
            boxes.append((0, 0, 0, 0))
            continue
        x0, x1, y0, y1 = xs.min(), xs.max() + 1, ys.min(), ys.max() + 1
        pad = int(0.08 * max(x1 - x0, y1 - y0))
        cx0, cy0, cx1, cy1 = max(0, x0 - pad), max(0, y0 - pad), min(w, x1 + pad), min(h, y1 + pad)
        crop = colour[cy0:cy1, cx0:cx1].astype(np.float32)
        own = (full[cy0:cy1, cx0:cx1] == p)[..., None]
        crop = np.where(own, crop, 255.0)  # the part alone: a neighbour would lend it its name
        crops.append(crop.astype(np.uint8))
        boxes.append((int(x0), int(y0), int(x1), int(y1)))
    with torch.no_grad():
        emb = backbones.image_embeddings(crops)
        texts = [TEMPLATE.format(p) for _n, _k, prompts in VOCABULARY for p in prompts]
        owner = torch.tensor(
            [i for i, (_n, _k, prompts) in enumerate(VOCABULARY) for _ in prompts],
            device=emb.device,
        )
        sims = emb @ backbones.text_embeddings(texts).T
        per = torch.full((len(emb), len(VOCABULARY)), -1.0, device=sims.device)
        per = per.scatter_reduce(1, owner.expand(len(sims), -1), sims, reduce="amax")
        scale, _ = backbones.logit_scale()
        probs = torch.softmax(per * scale, dim=1).cpu().numpy()
    # Shape: a part facing up (the view's up is +y) is ground; ground
    # seen face on is not.
    up = np.array(
        [
            float(np.mean(normal[..., 1][full == p])) if (full == p).any() else 0.0
            for p in range(count)
        ]
    )
    ground = np.array([k == "ground" for _n, k, _p in VOCABULARY])
    probs[:, ground] *= np.clip((up[:, None] - 0.3) / 0.4, 0.05, 3.0)
    probs /= probs.sum(axis=1, keepdims=True)
    elements = []
    total = max(int(valid.sum()), 1)
    for p in range(count):
        order = np.argsort(-probs[p])
        name, kind, _ = VOCABULARY[order[0]]
        elements.append(
            Element(
                p,
                name,
                kind,
                float(probs[p, order[0]]),
                float((full == p).sum() / total),
                boxes[p],
                [VOCABULARY[o][0] for o in order[1:4]],
            )
        )
    full, elements = _merge_same(full, elements)
    say("Elements: " + ", ".join(sorted({e.name for e in elements})))
    return Elements(full, elements)


def _merge_same(labels: np.ndarray, elements: list[Element]) -> tuple[np.ndarray, list[Element]]:
    """Touching parts with the same name become one element."""
    import cv2

    n = len(elements)
    parent = list(range(n))

    def root(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    grown = {
        e.id: cv2.dilate((labels == e.id).astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
        for e in elements
    }
    for a in elements:
        for b in elements:
            if a.id < b.id and a.name == b.name and (grown[a.id] & (labels == b.id)).any():
                parent[root(b.id)] = root(a.id)
    roots = sorted({root(e.id) for e in elements})
    new_id = {r: k for k, r in enumerate(roots)}
    table = np.array([new_id[root(i)] for i in range(n)] + [-1], np.int32)
    out_labels = table[np.where(labels >= 0, labels, n)]
    merged = []
    for r in roots:
        members = [e for e in elements if root(e.id) == r]
        area = sum(e.area for e in members)
        ys, xs = np.nonzero(out_labels == new_id[r])
        box = (
            (int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1)
            if len(xs)
            else (0, 0, 0, 0)
        )
        best = max(members, key=lambda e: e.area)
        merged.append(
            Element(
                new_id[r],
                best.name,
                best.kind,
                float(sum(e.score * e.area for e in members) / max(area, 1e-9)),
                area,
                box,
                best.alternatives,
            )
        )
    return out_labels, merged
