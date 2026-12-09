"""Every stone of a wall, each a closed shape: the stone-by-stone drawing
of the archaeology of standing walls.

SAM 2 cut over the whole view misses most stones: at that zoom an ashlar
is a few dozen pixels for a model that sees 1024. Here the view is cut
into overlapping tiles of a few metres, so a stone fills a fair part of
what the model sees, and on each tile:

1. Grid: a grid of point prompts; per point the most confident of SAM's
   three masks, if confident and stable (its outline barely moves with
   the threshold).
2. Stones: of those, the masks of the size of a stone (STONE_MIN to
   STONE_MAX metres a side), compact (a stone is a solid blob, not a
   strip of mortar), in the masonry (not on the door, a sign, a box),
   and not truncated by the tile's own edge.
3. Greedy: most confident first, each kept unless the ones kept already
   hold much of it.
4. Fill: the masonry still uncovered is prompted again at the heart of
   each gap (the point farthest from what is kept), so a stone the grid
   missed gets its own prompt; twice over.

One image embedding per tile serves both the grid and the fill.
Sizes are in model units taken as metres (a scaled model).
"""

from __future__ import annotations

import time
from collections.abc import Callable

import numpy as np

from hylomorph.engines.cancel import CancelToken, check

#: Tiles of this side (metres), overlapping by half; within TILE_PX.
TILE_M = 3.0
TILE_PX = (192, 1024)
GRID = 24  # points a side per tile
#: SAM's own confidence, and how stable a mask must be (its area at a
#: logit threshold of +1 over that at -1).
PRED_IOU = 0.78
STABILITY = 0.85
#: A stone's sides, metres.
STONE_MIN = 0.08
STONE_MAX = 1.5
#: Its area over its convex hull's.
SOLIDITY = 0.85
#: A mask whose this share lies on what is not masonry is not a stone.
OFF_MASONRY = 0.3
#: A mask whose this share is already kept is dropped.
TAKEN = 0.15
#: Fill: gaps at least this wide (metres) get a prompt, FILL_ROUNDS times,
#: on tiles of FILL_TILE_M (closer: a faint stone shows better).
FILL_GAP = 0.1
FILL_ROUNDS = 2
FILL_TILE_M = 1.5
#: ...where SAM, prompted right on the gap, may be less sure.
FILL_IOU = 0.7
FILL_STABILITY = 0.75
PROMPT_BATCH = 64

Box = tuple  # (x0, y0, x1, y1)


def _tiles(h: int, w: int, scale: float, metres: float = 0.0) -> list[tuple[int, int, int]]:
    """(x0, y0, side) of square tiles overlapping by half, covering the view."""
    side = int(np.clip(round((metres or TILE_M) / scale), *TILE_PX))
    side = min(side, h, w) if min(h, w) >= TILE_PX[0] else min(h, w)
    step = max(1, side // 2)

    def starts(n):
        s = list(range(0, max(1, n - side) + 1, step))
        if s[-1] + side < n:
            s.append(n - side)
        return s

    return [(x0, y0, side) for y0 in starts(h) for x0 in starts(w)]


class _Sam:
    """SAM 2's model (shared with the automatic generator) and processor,
    prompted on one tile's embedding at a time."""

    def __init__(self):
        import torch
        from transformers import Sam2Processor

        from hylomorph.ai import sam

        self.torch = torch
        self.model = sam.generator().model
        self.processor = Sam2Processor.from_pretrained(sam.MODEL)
        self.device = self.model.device

    def embed(self, tile: np.ndarray) -> None:
        from PIL import Image

        inputs = self.processor(images=Image.fromarray(tile), return_tensors="pt").to(self.device)
        with self.torch.no_grad():
            self.embeddings = self.model.get_image_embeddings(inputs["pixel_values"])
        self.size = tile.shape[:2]

    def masks(
        self, points: np.ndarray, pred_iou: float = PRED_IOU, stability: float = STABILITY
    ) -> list[list[tuple[np.ndarray, float]]]:
        """Per point (x, y) of the tile: those of SAM's three masks (tile-sized
        bool) confident and stable enough, with their scores, best first."""
        torch = self.torch
        out: list = []
        h, w = self.size
        for k in range(0, len(points), PROMPT_BATCH):
            pts = points[k : k + PROMPT_BATCH]
            inputs = self.processor(
                input_points=[[[[float(x), float(y)]] for x, y in pts]],
                input_labels=[[[1] for _ in pts]],
                original_sizes=[[h, w]],
                return_tensors="pt",
            ).to(self.device)
            with torch.no_grad():
                res = self.model(
                    image_embeddings=self.embeddings,
                    input_points=inputs["input_points"],
                    input_labels=inputs["input_labels"],
                    multimask_output=True,
                )
                logits = res.pred_masks[0]  # (n, 3, 256, 256)
                iou = res.iou_scores[0]  # (n, 3)
                hi, lo = (logits > 1).sum((-1, -2)).float(), (logits > -1).sum((-1, -2)).float()
                good = ((iou >= pred_iou) & (hi / lo.clamp(min=1) >= stability)).cpu().numpy()
                # SAM 2 sees the tile squashed to a square: back to its size
                up = torch.nn.functional.interpolate(
                    logits, size=(h, w), mode="bilinear", align_corners=False
                )
                up = (up > 0).cpu().numpy()
                iou = iou.cpu().numpy()
            for i in range(len(pts)):
                order = [j for j in np.argsort(-iou[i]) if good[i, j]]
                out.append([(up[i, j], float(iou[i, j])) for j in order])
        return out


def _stone(
    mask: np.ndarray, x0: int, y0: int, scale: float, at_edge: tuple, masonry: np.ndarray
) -> tuple[np.ndarray, Box, float] | None:
    """(mask cut to its box, box in the view, solidity) when a tile's mask
    looks like a stone, else None."""
    import cv2

    rows, cols = np.flatnonzero(mask.any(axis=1)), np.flatnonzero(mask.any(axis=0))
    if len(rows) == 0:
        return None
    r0, r1, c0, c1 = rows[0], rows[-1] + 1, cols[0], cols[-1] + 1
    th, tw = mask.shape
    top, bottom, left, right = at_edge  # the tile's edges that are not the view's
    if (r0 == 0 and top) or (r1 == th and bottom) or (c0 == 0 and left) or (c1 == tw and right):
        return None  # truncated by the tile: another tile sees it whole
    lo, hi = STONE_MIN / scale, STONE_MAX / scale
    if min(r1 - r0, c1 - c0) < lo or max(r1 - r0, c1 - c0) > hi:
        return None
    m = mask[r0:r1, c0:c1]
    n, lab, stats, _ = cv2.connectedComponentsWithStats(m.astype(np.uint8), connectivity=8)
    if n > 2:  # its main piece
        m = lab == 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    box = (int(c0 + x0), int(r0 + y0), int(c1 + x0), int(r1 + y0))
    if (~masonry[box[1] : box[3], box[0] : box[2]][m]).mean() > OFF_MASONRY:
        return None
    contours, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    hull = cv2.contourArea(cv2.convexHull(max(contours, key=cv2.contourArea)))
    solidity = float(m.sum() / max(hull, 1.0))
    if solidity < SOLIDITY:
        return None
    return m, box, solidity


def find_stones(
    colour: np.ndarray,
    valid: np.ndarray,
    masonry: np.ndarray,
    scale: float,
    progress: Callable[[str], None] | None = None,
    cancel_token: CancelToken | None = None,
) -> list[tuple[np.ndarray, Box, float]]:
    """(mask cut to its box, box, score) of each stone of the masonry
    (a bool map of the view: where stones may be) of a rendered view of
    `scale` metres a pixel."""
    from scipy import ndimage

    say = progress or (lambda _m: None)
    started = time.monotonic()
    h, w = valid.shape
    masonry = masonry & valid
    image = np.where(valid[..., None], colour, 255).astype(np.uint8)
    tiles = [
        t
        for t in _tiles(h, w, scale)
        if masonry[t[1] : t[1] + t[2], t[0] : t[0] + t[2]].mean() > 0.05
    ]
    sam = _Sam()
    found: list[tuple[float, np.ndarray, Box]] = []
    for k, (x0, y0, side) in enumerate(tiles):
        check(cancel_token)
        say(f"Stones: tile {k + 1}/{len(tiles)}…")
        sam.embed(image[y0 : y0 + side, x0 : x0 + side])
        g = (np.arange(GRID) + 0.5) * side / GRID
        pts = np.array([(x, y) for y in g for x in g])
        inside = masonry[y0 + pts[:, 1].astype(int), x0 + pts[:, 0].astype(int)]
        edge = (y0 > 0, y0 + side < h, x0 > 0, x0 + side < w)
        for options in sam.masks(pts[inside]):
            for m, score in options:
                st = _stone(m, x0, y0, scale, edge, masonry)
                if st is not None:
                    found.append((score * st[2], st[0], st[1]))
    found.sort(key=lambda f: -f[0])
    owner = np.zeros((h, w), np.int32)
    kept: list[tuple[np.ndarray, Box, float]] = []

    def keep(m, box, q) -> bool:
        x0, y0, x1, y1 = box
        region = owner[y0:y1, x0:x1]
        if (region[m] > 0).mean() > TAKEN:
            return False
        region[m & (region == 0)] = len(kept) + 1
        kept.append((m & (region == len(kept) + 1), box, q))
        return True

    for q, m, box in found:
        keep(m, box, q)
    say(f"Stones: {len(kept)} from the grid; filling the gaps…")
    for _round in range(FILL_ROUNDS):
        free = masonry & (owner == 0)
        dist = ndimage.distance_transform_edt(free)
        gap = FILL_GAP / scale / 2
        peaks = (dist >= gap) & (dist == ndimage.maximum_filter(dist, size=max(3, int(3 * gap))))
        seeds = np.argwhere(peaks)
        added = 0
        # each seed to the tile it lies most central in
        near = _tiles(h, w, scale, FILL_TILE_M)
        centres = np.array([(y0 + side / 2, x0 + side / 2) for x0, y0, side in near])
        nearest = np.abs(seeds[:, None, :] - centres[None]).max(-1).argmin(1) if len(seeds) else []
        for t, (x0, y0, side) in enumerate(near):
            check(cancel_token)
            mine = [
                s for s, n in zip(seeds, nearest, strict=True) if n == t and owner[s[0], s[1]] == 0
            ]
            if not mine:
                continue
            sam.embed(image[y0 : y0 + side, x0 : x0 + side])
            pts = np.array([(s[1] - x0, s[0] - y0) for s in mine], float)
            edge = (y0 > 0, y0 + side < h, x0 > 0, x0 + side < w)
            for options, (sy, sx) in zip(
                sam.masks(pts, FILL_IOU, FILL_STABILITY), mine, strict=True
            ):
                for m, score in options:
                    if owner[sy, sx] or not m[sy - y0, sx - x0]:
                        break
                    st = _stone(m, x0, y0, scale, edge, masonry)
                    if st is not None and keep(st[0], st[1], score * st[2]):
                        added += 1
                        break
        say(f"Stones: {added} more in the gaps")
        if not added:
            break
    say(f"Stones: {len(kept)} in {time.monotonic() - started:.0f}s")
    return kept
