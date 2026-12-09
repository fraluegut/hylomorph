"""The things a drawing shows, each a closed shape: every ashlar, the door's
leaves, a kick plate, a plaque, the knob.

1. Proposals: SAM 2 (Meta, Apache-2.0) cuts the rendered view into
   objects, on its colours and on its relief (the surface shaded from its
   normals: joints between ashlars are geometry more than colour), on the
   whole view and zoomed on overlapping tiles (small things: a knob, a
   hinge). A tile's cut that its own edge truncates is dropped.
2. Tidy: each proposal cleaned (specks, pinholes; its main piece),
   duplicates merged (the sharper, more confident one kept), what covers
   most of the view or lies outside the model dropped.
3. Nesting: each shape's parent is the smallest one that holds it (the
   knob in its leaf, the leaf in the doorway).
4. Form: a shape that fills its bounding rectangle is a rectangle
   (levelled when within a few degrees), one that fills its ellipse an
   ellipse (a circle when round), else a polygon following it closely.
5. Names: SigLIP 2 names each shape from a vocabulary of parts (leaf,
   plate, knob, hinge, ashlar, plaque…), of the kinds of
   hylomorph.reconstruction.parts.

Weights (SAM 2.1 large, ~900 MB) download from Hugging Face on first use.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np

from hylomorph.engines.cancel import CancelToken, check

SAM_MODEL = "facebook/sam2.1-hiera-large"
#: Tiles: this share of each side, 2 x 2 overlapping.
TILE_SHARE = 0.6
PRED_IOU = 0.82
STABILITY = 0.9
#: Two proposals are one shape above this overlap (intersection / union).
SAME_IOU = 0.7
#: A shape is inside another when this share of it lies in it.
INSIDE = 0.85
#: Shapes smaller than this share of the view, or covering more of it
#: than MAX_SHARE, are dropped.
MIN_SHARE = 2e-5
MAX_SHARE = 0.35
#: A rectangle when the shape fills this much of its fitted rectangle;
#: an ellipse likewise; levelled within LEVEL_DEGREES.
RECT_FILL = 0.88
ELLIPSE_FILL = 0.9
ROUND = 0.9  # axis ratio above which an ellipse is a circle
LEVEL_DEGREES = 3.0
#: ...and only when the outline strays from the form by at most this
#: share of its smaller side (a kick plate's waves keep it a polygon).
FORM_TOLERANCE = 0.04
#: Two shapes neither of which holds the other may share at most this
#: share of the smaller: beyond it the less confident goes.
MAX_CROSSING = 0.15
#: Polygons follow the shape within this share of its size (at least 1.5 px).
POLY_SHARE = 0.006

VOCABULARY: tuple[tuple[str, str, tuple[str, ...]], ...] = (
    ("Ashlar", "structure", ("a single stone block", "an ashlar block in a wall", "a cut stone")),
    ("Wall", "structure", ("a wall", "a plastered wall", "a stone wall")),
    ("Stone frame", "structure", ("a stone door frame", "a stone lintel", "a stone jamb")),
    ("Column", "structure", ("a column", "a pilaster")),
    ("Cornice", "structure", ("a cornice", "eaves", "a roof edge")),
    ("Moulding", "ornament", ("a moulding", "a carved moulding")),
    (
        "Ornament",
        "ornament",
        ("floral carved ornament", "a carved relief", "decorative scrollwork", "a coat of arms"),
    ),
    (
        "Door leaf",
        "opening",
        ("a wooden door leaf", "one leaf of a wooden door", "wooden planks of a door"),
    ),
    (
        "Kick plate",
        "opening",
        ("a metal kick plate on a door", "a metal sheet at the bottom of a door"),
    ),
    ("Door", "opening", ("a door", "a double door", "a garage door")),
    ("Window", "opening", ("a window", "a window pane")),
    ("Knob", "fixture", ("a round door knob", "a metal door knob")),
    ("Handle", "fixture", ("a door handle", "a lever handle and lock")),
    ("Hinge", "fixture", ("a door hinge", "a metal hinge")),
    ("Bar", "fixture", ("a metal strip", "a metal bar on a door")),
    ("Plaque", "fixture", ("a plaque with text", "a small sign", "a number plate")),
    ("Sign", "fixture", ("a sign with text", "a poster", "a notice board")),
    ("Box", "fixture", ("an electrical box", "a meter box", "an intercom", "a switch")),
    ("Cable", "fixture", ("cables", "a pipe")),
    ("Pavement", "ground", ("pavement", "cobblestones", "a street")),
)


Box = tuple  # (x0, y0, x1, y1) pixels, x1 and y1 excluded


@dataclass
class Shape:
    id: int
    mask: np.ndarray  # (y1 - y0, x1 - x0) bool: the shape within its box
    box: Box
    polygon: np.ndarray  # (n, 2) closed (first point not repeated), pixels of the view
    form: str  # "rectangle" | "ellipse" | "circle" | "polygon"
    area: int
    score: float
    source: str  # "colour" | "relief"
    parent: int = -1
    children: list = field(default_factory=list)
    name: str = ""
    kind: str = ""
    name_score: float = 0.0
    alternatives: list = field(default_factory=list)

    def full_mask(self, shape: tuple[int, int]) -> np.ndarray:
        out = np.zeros(shape, bool)
        x0, y0, x1, y1 = self.box
        out[y0:y1, x0:x1] = self.mask
        return out


def _crop(mask: np.ndarray, x0: int = 0, y0: int = 0) -> tuple[np.ndarray, Box] | None:
    """A mask cut to its bounding box (offset by x0, y0)."""
    rows, cols = np.flatnonzero(mask.any(axis=1)), np.flatnonzero(mask.any(axis=0))
    if len(rows) == 0:
        return None
    r0, r1, c0, c1 = rows[0], rows[-1] + 1, cols[0], cols[-1] + 1
    return mask[r0:r1, c0:c1].copy(), (int(c0 + x0), int(r0 + y0), int(c1 + x0), int(r1 + y0))


def overlap(a: np.ndarray, abox: Box, b: np.ndarray, bbox: Box) -> int:
    """Pixels two cropped masks share."""
    x0, y0 = max(abox[0], bbox[0]), max(abox[1], bbox[1])
    x1, y1 = min(abox[2], bbox[2]), min(abox[3], bbox[3])
    if x0 >= x1 or y0 >= y1:
        return 0
    pa = a[y0 - abox[1] : y1 - abox[1], x0 - abox[0] : x1 - abox[0]]
    pb = b[y0 - bbox[1] : y1 - bbox[1], x0 - bbox[0] : x1 - bbox[0]]
    return int((pa & pb).sum())


# ---------------------------------------------------------------- proposals


def relief_image(normal: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """(h, w, 3) uint8: the surface shaded from the upper left, local
    contrast raised (joints and edges stand out), paper outside."""
    import cv2

    sm = np.dstack(
        [cv2.GaussianBlur(normal[..., k].astype(np.float32), (0, 0), 1.5) for k in range(3)]
    )
    light = np.array([-1.0, 1.0, 1.0], np.float32) / np.sqrt(3)
    shade = np.clip((sm @ light) * np.sqrt(3), 0, 1)
    shade = cv2.createCLAHE(3.0, (8, 8)).apply((shade * 255).astype(np.uint8))
    shade = np.where(valid, shade, 255).astype(np.uint8)
    return np.dstack([shade] * 3)


def _tiles(h: int, w: int) -> list[tuple[int, int, int, int]]:
    th, tw = int(h * TILE_SHARE), int(w * TILE_SHARE)
    return [(0, 0, w, h)] + [(x0, y0, tw, th) for y0 in (0, h - th) for x0 in (0, w - tw)]


def propose(
    colour: np.ndarray,
    valid: np.ndarray,
    normal: np.ndarray,
    say: Callable[[str], None],
    cancel_token: CancelToken | None = None,
) -> list[tuple[np.ndarray, Box, float, str]]:
    """(mask cut to its box, box, score, source) proposals of SAM 2 over
    the whole view and its tiles, on colours and relief."""
    from PIL import Image

    from hylomorph.ai import sam

    h, w = valid.shape
    images = {
        "colour": np.where(valid[..., None], colour, 255).astype(np.uint8),
        "relief": relief_image(normal, valid),
    }
    out = []
    tiles = _tiles(h, w)
    for k, (x0, y0, tw, th) in enumerate(tiles):
        for source, img in images.items():
            check(cancel_token)
            say(f"Shapes: cutting the view into objects ({source}, part {k + 1}/{len(tiles)})…")
            crop = img[y0 : y0 + th, x0 : x0 + tw]
            for m, score in sam.generate(Image.fromarray(crop), PRED_IOU, STABILITY):
                if k > 0:  # a tile: drop cuts its inner edges truncate
                    edges = [
                        (m[0].any() and y0 > 0),
                        (m[-1].any() and y0 + th < h),
                        (m[:, 0].any() and x0 > 0),
                        (m[:, -1].any() and x0 + tw < w),
                    ]
                    if any(edges):
                        continue
                cut = _crop(m, x0, y0)
                if cut is not None:
                    out.append((cut[0], cut[1], float(score), source))
    return out


# -------------------------------------------------------------------- tidy


def _clean(mask: np.ndarray) -> np.ndarray:
    """The main piece of a mask, its specks and pinholes gone."""
    import cv2

    m = mask.astype(np.uint8)
    k = np.ones((3, 3), np.uint8)
    edge = {"borderType": cv2.BORDER_CONSTANT, "borderValue": 0}  # nothing beyond the crop
    m = cv2.morphologyEx(cv2.morphologyEx(m, cv2.MORPH_OPEN, k, **edge), cv2.MORPH_CLOSE, k, **edge)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    if count <= 1:
        return m > 0
    main = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    m = labels == main
    # fill pinholes (holes smaller than 1% of the shape)
    inv = (~m).astype(np.uint8)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(inv, connectivity=4)
    small = stats[:, cv2.CC_STAT_AREA] < 0.01 * m.sum()
    touches = (
        (stats[:, cv2.CC_STAT_LEFT] == 0)
        | (stats[:, cv2.CC_STAT_TOP] == 0)
        | (stats[:, cv2.CC_STAT_LEFT] + stats[:, cv2.CC_STAT_WIDTH] == m.shape[1])
        | (stats[:, cv2.CC_STAT_TOP] + stats[:, cv2.CC_STAT_HEIGHT] == m.shape[0])
    )
    fill = small & ~touches
    fill[0] = False
    return m | fill[labels]


def tidy(proposals: list, valid: np.ndarray) -> list[tuple[np.ndarray, Box, float, str]]:
    """Cleaned, inside the model, not the whole view, without duplicates
    or shapes crossing a more confident one."""
    total = max(int(valid.sum()), 1)
    cands = []
    for m, box, score, source in proposals:
        x0, y0, x1, y1 = box
        inside = m & valid[y0:y1, x0:x1]
        if inside.sum() < 0.8 * m.sum():
            continue
        cut = _crop(_clean(np.pad(inside, 1)), x0 - 1, y0 - 1)
        if cut is None:
            continue
        m, box = cut
        area = int(m.sum())
        if area < MIN_SHARE * total or area > MAX_SHARE * total:
            continue
        cands.append((m, box, score, source, area))
    cands.sort(key=lambda c: -c[2])  # most confident first
    kept: list = []
    for m, box, score, source, area in cands:
        keep = True
        for km, kbox, _ks, _kso, karea in kept:
            inter = overlap(m, box, km, kbox)
            if inter == 0:
                continue
            small = min(area, karea)
            if inter / (area + karea - inter) > SAME_IOU:  # the same thing again
                keep = False
                break
            if MAX_CROSSING * small < inter < INSIDE * small:  # crossing, neither holds the other
                keep = False
                break
        if keep:
            kept.append((m, box, score, source, area))
    return [(m, box, score, source) for m, box, score, source, _a in kept]


# ------------------------------------------------------------------ nesting


def nest(shapes: list[Shape]) -> None:
    """Each shape's parent: the smallest other shape holding INSIDE of it."""
    order = sorted(range(len(shapes)), key=lambda i: shapes[i].area)
    for i in order:
        a = shapes[i]
        a.parent = -1
        for j in order:
            b = shapes[j]
            if b.area <= a.area * 1.15:
                continue
            if overlap(a.mask, a.box, b.mask, b.box) >= INSIDE * a.area:
                a.parent = b.id
                break  # the smallest: `order` goes up in area
    by_id = {s.id: s for s in shapes}
    for s in shapes:
        s.children = []
    for s in shapes:
        if s.parent >= 0:
            by_id[s.parent].children.append(s.id)


def owner_map(shapes: list[Shape], shape: tuple[int, int]) -> np.ndarray:
    """(h, w) int32: per pixel the id of the smallest shape there, -1 none."""
    out = -np.ones(shape, np.int32)
    for s in sorted(shapes, key=lambda s: -s.area):
        x0, y0, x1, y1 = s.box
        view = out[y0:y1, x0:x1]
        view[s.mask] = s.id
    return out


# --------------------------------------------------------------------- form


def _deviation(contour: np.ndarray, polygon: np.ndarray) -> float:
    """The 98th percentile of the contour's distance to a closed polygon:
    how far the shape strays from the form fitted to it."""
    import cv2

    poly = np.asarray(polygon, np.float32).reshape(-1, 1, 2)
    pts = contour.reshape(-1, 2).astype(np.float32)
    if len(pts) > 400:
        pts = pts[:: len(pts) // 400]
    d = [abs(cv2.pointPolygonTest(poly, (float(x), float(y)), True)) for x, y in pts]
    return float(np.percentile(d, 98))


def fit_form(mask: np.ndarray, origin: tuple[int, int] = (0, 0)) -> tuple[str, np.ndarray]:
    """(form, closed polygon (n, 2) float) of a mask whose top left pixel
    is at `origin`."""
    form, poly = _fit_form(np.pad(mask, 2))
    return form, poly + (origin[0] - 2, origin[1] - 2)


def _fit_form(mask: np.ndarray) -> tuple[str, np.ndarray]:
    import cv2

    contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    c = max(contours, key=cv2.contourArea)
    area = max(float(mask.sum()), 1.0)
    rect = cv2.minAreaRect(c)
    (cx, cy), (rw, rh), angle = rect
    if (
        rw * rh > 0
        and area / (rw * rh) >= RECT_FILL
        and _deviation(c, cv2.boxPoints(rect)) <= max(4.0, FORM_TOLERANCE * min(rw, rh))
    ):
        # level: the nearest multiple of 90° within LEVEL_DEGREES
        near = round(angle / 90) * 90
        if abs(angle - near) <= LEVEL_DEGREES:
            angle = near
        pts = cv2.boxPoints(((cx, cy), (rw, rh), angle))
        return "rectangle", pts.astype(np.float64)
    if len(c) >= 5:
        (ex, ey), (ea, eb), eang = cv2.fitEllipse(c)
        ell_area = np.pi * ea * eb / 4
        if ell_area > 0:
            inside = np.zeros_like(mask, np.uint8)
            cv2.ellipse(inside, ((ex, ey), (ea, eb), eang), 1, -1)
            iou = (inside.astype(bool) & mask).sum() / max((inside.astype(bool) | mask).sum(), 1)
            ell_pts = cv2.ellipse2Poly(
                (int(ex), int(ey)), (int(ea / 2), int(eb / 2)), int(eang), 0, 360, 5
            )
            if iou >= ELLIPSE_FILL and _deviation(c, ell_pts) <= max(
                4.0, FORM_TOLERANCE * min(ea, eb)
            ):
                t = np.linspace(0, 2 * np.pi, 48, endpoint=False)
                if min(ea, eb) / max(ea, eb) >= ROUND:
                    r = (ea + eb) / 4
                    return "circle", np.stack([ex + r * np.cos(t), ey + r * np.sin(t)], axis=1)
                a, b, th = ea / 2, eb / 2, np.radians(eang)
                x, y = a * np.cos(t), b * np.sin(t)
                return "ellipse", np.stack(
                    [ex + x * np.cos(th) - y * np.sin(th), ey + x * np.sin(th) + y * np.cos(th)],
                    axis=1,
                )
    # smoothed along the outline (the mask's pixel steps), then simplified
    # finely: curves stay curves, straight runs become single edges
    pts = c.reshape(-1, 2).astype(np.float64)
    if len(pts) >= 9:
        from scipy.ndimage import gaussian_filter1d

        pts = np.stack([gaussian_filter1d(pts[:, k], 2.0, mode="wrap") for k in range(2)], axis=1)
    size = np.sqrt(area)
    eps = float(np.clip(POLY_SHARE * size, 1.0, 2.5))
    poly = cv2.approxPolyDP(pts.astype(np.float32).reshape(-1, 1, 2), eps, True).reshape(-1, 2)
    return "polygon", poly.astype(np.float64)


# -------------------------------------------------------------------- names


def name_shapes(shapes: list[Shape], colour: np.ndarray, say: Callable[[str], None]) -> None:
    """SigLIP 2 names each shape from VOCABULARY (cut out on white, with a
    little of its surroundings faded, so small things keep their context)."""
    import torch

    from hylomorph.ai import backbones

    if not shapes:
        return
    say(f"Shapes: naming {len(shapes)} shapes (SigLIP 2)…")
    h, w = colour.shape[:2]
    crops = []
    for s in shapes:
        x0, y0, x1, y1 = s.box
        side = max(x1 - x0, y1 - y0)
        pad = int(0.15 * side) + 4
        cx0, cy0, cx1, cy1 = max(0, x0 - pad), max(0, y0 - pad), min(w, x1 + pad), min(h, y1 + pad)
        crop = colour[cy0:cy1, cx0:cx1].astype(np.float32)
        own = np.zeros(crop.shape[:2], bool)
        own[y0 - cy0 : y1 - cy0, x0 - cx0 : x1 - cx0] = s.mask
        own = own[..., None]
        crops.append(np.where(own, crop, crop * 0.25 + 255 * 0.75).astype(np.uint8))
    with torch.no_grad():
        emb = backbones.image_embeddings(crops)
        texts = [f"a photo of {p}" for _n, _k, prompts in VOCABULARY for p in prompts]
        owner = torch.tensor(
            [i for i, (_n, _k, prompts) in enumerate(VOCABULARY) for _ in prompts],
            device=emb.device,
        )
        sims = emb @ backbones.text_embeddings(texts).T
        per = torch.full((len(emb), len(VOCABULARY)), -1.0, device=sims.device)
        per = per.scatter_reduce(1, owner.expand(len(sims), -1), sims, reduce="amax")
        scale, _ = backbones.logit_scale()
        probs = torch.softmax(per * scale, dim=1).cpu().numpy()
    for s, p in zip(shapes, probs, strict=True):
        order = np.argsort(-p)
        s.name, s.kind, _ = VOCABULARY[order[0]]
        s.name_score = float(p[order[0]])
        s.alternatives = [VOCABULARY[o][0] for o in order[1:4]]


# ------------------------------------------------------------------- stones


#: Kinds of shape stones are never found on.
NOT_MASONRY = ("opening", "fixture", "ground")


def masonry_map(shapes: list[Shape], valid: np.ndarray) -> np.ndarray:
    """Where stones may be: the model, less what was named a door, a
    fixture or the ground."""
    out = valid.copy()
    for s in shapes:
        if s.kind in NOT_MASONRY:
            x0, y0, x1, y1 = s.box
            out[y0:y1, x0:x1] &= ~s.mask
    return out


def add_stones(shapes: list[Shape], stones: list) -> list[Shape]:
    """The shapes with each stone (mask, box, score) as an Ashlar; a shape
    that is the same as a stone, or a stone-sized structure crossing
    stones (a bad cut of the masonry), gives way to them. Renested."""
    kept = []
    for s in shapes:
        drop = False
        if s.kind not in NOT_MASONRY:
            for m, box, _q in stones:
                inter = overlap(s.mask, s.box, m, box)
                if not inter:
                    continue
                area = int(m.sum())
                small = min(area, s.area)
                if (
                    inter / (area + s.area - inter) > SAME_IOU
                    or MAX_CROSSING * small < inter < INSIDE * small
                ):
                    drop = True
                    break
        if not drop:
            kept.append(s)
    next_id = max((s.id for s in shapes), default=-1) + 1
    for k, (m, box, q) in enumerate(stones):
        form, poly = fit_form(m, box[:2])
        kept.append(
            Shape(
                next_id + k,
                m,
                box,
                poly,
                form,
                int(m.sum()),
                float(q),
                "stones",
                name="Ashlar",
                kind="structure",
                name_score=1.0,
            )
        )
    nest(kept)
    return kept


# -------------------------------------------------------------------- entry


def find_shapes(
    colour: np.ndarray,
    valid: np.ndarray,
    normal: np.ndarray,
    progress: Callable[[str], None] | None = None,
    cancel_token: CancelToken | None = None,
    proposals: list | None = None,
) -> list[Shape]:
    """The closed shapes of a rendered view, nested and named."""
    say = progress or (lambda _m: None)
    started = time.monotonic()
    if proposals is None:
        proposals = propose(colour, valid, normal, say, cancel_token)
    say(f"Shapes: tidying {len(proposals)} proposals…")
    kept = tidy(proposals, valid)
    check(cancel_token)
    shapes = []
    for k, (m, box, score, source) in enumerate(kept):
        form, poly = fit_form(m, box[:2])
        shapes.append(Shape(k, m, box, poly, form, int(m.sum()), score, source))
    nest(shapes)
    from hylomorph import ai

    if ai.is_available():
        name_shapes(shapes, colour, say)
    say(f"Shapes: {len(shapes)} closed shapes in {time.monotonic() - started:.0f}s")
    return shapes
