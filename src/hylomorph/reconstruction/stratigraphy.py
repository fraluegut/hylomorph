"""Stratigraphic units of a standing wall (the archaeology of standing
walls: UE / USM), proposed from the drawing's closed shapes, and the
Harris matrix they make.

A unit is one building action: a masonry fabric (stones alike in colour
and size, laid together), the door put in, the cut made for it, a plaque
fixed on, the pavement laid against the wall. Proposed here, for the
archaeologist to correct:

1. Fabrics: the masonry (what is not door, fixture or ground) shared out
   among its stones (each pixel to the nearest stone, within FAR metres);
   neighbouring stones merged, most alike first, while their fabrics stay
   alike (colour, and the size of the stones); fabrics of a few stones
   go to the neighbour they share most edge with. Masonry farther than FAR
   from any stone (rendered, plastered) is its own unit.
2. Openings: each outermost door or window, with what it holds (leaves,
   knob, plates), is a unit, and the cut made for it a negative unit (an
   interface: no area, only its outline).
3. Fixtures and the ground: each outermost fixture a unit, the ground one.
4. Relations (the later one first): a cut cuts the fabrics it touches; a
   door fills its cut; a fixture leans on what is under it; the ground
   abuts the wall; of two fabrics one above the other the upper leans on
   the lower (a raising), side by side the smaller abuts the larger (a
   repair), unsure.
5. Phases: from the Harris matrix, the units in order of their place in
   it (earliest phase 1); units bonded or equal share theirs.

Numbers go by phase, then from the top left.
"""

from __future__ import annotations

import itertools
from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np

#: Masonry within this distance (metres) of a stone is its fabric's.
FAR = 0.6
#: Two fabrics are one while their difference (colour: CIELAB distance
#: over COLOUR_STEP; size: log ratio over SIZE_STEP; combined) is below
#: this.
SAME_FABRIC = 1.0
COLOUR_STEP = 12.0
SIZE_STEP = 0.45
#: A fabric of fewer stones joins its neighbour.
MIN_STONES = 6
#: Rendered masonry (no stones) smaller than this (square metres) is not
#: a unit of its own.
MIN_RENDER_M2 = 0.5
#: Doors, windows and fixtures smaller than this (square metres) are not
#: units: specks a name was given to.
MIN_UNIT_M2 = 0.01
MIN_OPENING_M2 = 0.15
#: A boundary is horizontal when its run is this much wider than tall.
HORIZONTAL = 1.5

#: Relations, each read "later <relation> earlier" (and its reverse).
RELATIONS = {
    "cuts": "cut by",
    "fills": "filled by",
    "leans on": "supports",
    "abuts": "abutted by",
    "covers": "covered by",
}
#: Relations that make two units one moment, not one after another.
SAME_TIME = ("bonds with", "equal to")

#: Phase colours (soft washes, as on a survey plate), earliest first.
PHASE_COLOURS = (
    (214, 168, 118),
    (139, 179, 214),
    (160, 200, 140),
    (220, 140, 150),
    (190, 160, 215),
    (230, 205, 120),
    (130, 200, 195),
    (205, 150, 110),
)

Box = tuple  # (x0, y0, x1, y1) pixels


@dataclass
class Unit:
    number: int
    kind: str  # "fabric" | "render" | "opening" | "cut" | "fixture" | "ground"
    description: str
    mask: np.ndarray | None  # cut to box; a cut has the area it opened, for drawing only
    box: Box
    polygon: np.ndarray  # (n, 2) closed outline, pixels
    shapes: list = field(default_factory=list)  # ids of the shapes it is made of
    phase: int = 1
    #: Its stones' mean colour (CIELAB) and size (metres, median side).
    colour: tuple | None = None
    size: float | None = None

    @property
    def positive(self) -> bool:
        return self.kind != "cut"

    @property
    def area(self) -> int:
        return int(self.mask.sum()) if self.mask is not None else 0


@dataclass
class Relation:
    later: int  # unit number
    relation: str  # a key of RELATIONS, or one of SAME_TIME
    earlier: int
    sure: bool = True

    def text(self) -> str:
        return f"SU {self.later} {self.relation} SU {self.earlier}"


@dataclass
class Stratigraphy:
    units: list[Unit]
    relations: list[Relation]
    #: (h, w) number of the positive unit at each pixel, 0 where none.
    labels: np.ndarray | None = None

    def unit(self, number: int) -> Unit:
        return next(u for u in self.units if u.number == number)

    def label_map(self, shape: tuple[int, int]) -> np.ndarray:
        if self.labels is None or self.labels.shape != shape:
            out = np.zeros(shape, np.int32)
            for u in sorted(
                (u for u in self.units if u.positive and u.mask is not None), key=lambda u: -u.area
            ):
                x0, y0, x1, y1 = u.box
                out[y0:y1, x0:x1][u.mask] = u.number
            self.labels = out
        return self.labels

    # --------------------------------------------------------- edits

    def merge(self, keep: int, gone: int) -> None:
        """Unit `gone` becomes part of `keep` (its relations move over)."""
        if keep == gone:
            return
        a, b = self.unit(keep), self.unit(gone)
        a.mask, a.box = _union(a.mask, a.box, b.mask, b.box)
        if a.mask is not None:
            a.polygon = outline(a.mask, a.box)
        a.shapes = a.shapes + b.shapes
        self.units.remove(b)
        for r in self.relations:
            r.later = keep if r.later == gone else r.later
            r.earlier = keep if r.earlier == gone else r.earlier
        self.relations = _unique([r for r in self.relations if r.later != r.earlier])
        self.labels = None

    def delete(self, number: int) -> None:
        self.units = [u for u in self.units if u.number != number]
        self.relations = [r for r in self.relations if number not in (r.later, r.earlier)]
        self.labels = None

    def relate(self, later: int, relation: str, earlier: int) -> None:
        """Add (or replace) the relation between two units."""
        self.relations = [r for r in self.relations if {r.later, r.earlier} != {later, earlier}]
        if later != earlier:
            self.relations.append(Relation(later, relation, earlier))

    def flip(self, relation: Relation) -> None:
        relation.later, relation.earlier = relation.earlier, relation.later
        relation.sure = True

    # --------------------------------------------------------- matrix

    def matrix(self) -> Matrix:
        return harris_matrix([u.number for u in self.units], self.relations)

    def phases_from_matrix(self) -> None:
        """Each unit's phase: 1 + the longest chain of building actions
        before it in the Harris matrix (a fill shares its cut's phase: one
        action; units of one moment share theirs)."""
        m = self.matrix()
        kinds = {u.number: u.kind for u in self.units}
        fills = {(r.later, r.earlier) for r in self.relations if r.relation == "fills"}
        earlier: dict[int, list] = {n: [] for n in m.level}
        for a, b in m.edges:
            earlier[a].append(b)
        rank: dict[int, int] = {}

        def phase(n) -> int:
            if n not in rank:
                rank[n] = 0  # loops were cut in the matrix; this only guards
                rank[n] = max(
                    (
                        phase(b) + (0 if (n, b) in fills and kinds.get(b) == "cut" else 1)
                        for b in earlier[n]
                    ),
                    default=1,
                )
            return rank[n]

        for n in m.level:
            phase(n)
        for a, b in m.same:
            rank[a] = rank[b] = max(rank[a], rank[b])
        for u in self.units:
            u.phase = rank.get(u.number, 1)

    def renumber(self, start: int = 1) -> None:
        """Numbers by phase, then from the top left (a cut just before what fills it)."""

        def key(u: Unit):
            x0, y0, _x1, _y1 = u.box
            return (u.phase, y0, x0, u.kind != "cut")

        new = {u.number: start + k for k, u in enumerate(sorted(self.units, key=key))}
        for u in self.units:
            u.number = new[u.number]
        for r in self.relations:
            r.later, r.earlier = new[r.later], new[r.earlier]
        self.units.sort(key=lambda u: u.number)
        self.labels = None

    def to_json(self, to_model: Callable[[np.ndarray], np.ndarray] | None = None) -> dict:
        m = self.matrix()
        units = []
        for u in self.units:
            d = {
                "number": u.number,
                "kind": u.kind,
                "positive": u.positive,
                "description": u.description,
                "phase": u.phase,
                "shapes": u.shapes,
                "area_px": u.area,
                "polygon_px": np.round(u.polygon, 2).tolist(),
            }
            if to_model is not None:
                d["polygon"] = np.round(to_model(u.polygon), 6).tolist()
            if u.colour is not None:
                d["stone_colour_lab"] = [round(float(c), 1) for c in u.colour]
            if u.size is not None:
                d["stone_size"] = round(u.size, 3)
            units.append(d)
        return {
            "units": units,
            "relations": [
                {"later": r.later, "relation": r.relation, "earlier": r.earlier, "sure": r.sure}
                for r in self.relations
            ],
            "matrix": {
                "levels": {str(k): v for k, v in m.level.items()},
                "edges": [list(e) for e in m.edges],
                "cycles": m.cycles,
            },
        }


def _unique(relations: list[Relation]) -> list[Relation]:
    seen, out = set(), []
    for r in relations:
        key = frozenset((r.later, r.earlier))
        if key not in seen:
            seen.add(key)
            out.append(r)
    return out


def _union(a, abox, b, bbox):
    if a is None:
        return b, bbox
    if b is None:
        return a, abox
    x0, y0 = min(abox[0], bbox[0]), min(abox[1], bbox[1])
    x1, y1 = max(abox[2], bbox[2]), max(abox[3], bbox[3])
    out = np.zeros((y1 - y0, x1 - x0), bool)
    out[abox[1] - y0 : abox[3] - y0, abox[0] - x0 : abox[2] - x0] |= a
    out[bbox[1] - y0 : bbox[3] - y0, bbox[0] - x0 : bbox[2] - x0] |= b
    return out, (x0, y0, x1, y1)


def outline(mask: np.ndarray, box: Box) -> np.ndarray:
    """The closed outline of a mask's largest piece, simplified a little."""
    import cv2

    m = np.pad(mask.astype(np.uint8), 1)
    contours, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not contours:
        return np.zeros((0, 2))
    c = max(contours, key=cv2.contourArea)
    eps = float(np.clip(0.004 * np.sqrt(mask.sum()), 1.0, 3.0))
    poly = cv2.approxPolyDP(c, eps, True).reshape(-1, 2).astype(np.float64)
    return poly + (box[0] - 1, box[1] - 1)


def outlines(mask: np.ndarray, box: Box, min_px: int = 0) -> list[np.ndarray]:
    """Every outer outline of a mask (a unit may come in pieces)."""
    import cv2

    m = np.pad(mask.astype(np.uint8), 1)
    contours, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    out = []
    for c in contours:
        if cv2.contourArea(c) < min_px:
            continue
        eps = float(np.clip(0.004 * np.sqrt(cv2.contourArea(c)), 1.0, 3.0))
        out.append(
            cv2.approxPolyDP(c, eps, True).reshape(-1, 2).astype(np.float64)
            + (box[0] - 1, box[1] - 1)
        )
    return out


def _crop(mask: np.ndarray) -> tuple[np.ndarray, Box] | None:
    rows, cols = np.flatnonzero(mask.any(axis=1)), np.flatnonzero(mask.any(axis=0))
    if len(rows) == 0:
        return None
    r0, r1, c0, c1 = rows[0], rows[-1] + 1, cols[0], cols[-1] + 1
    return mask[r0:r1, c0:c1].copy(), (int(c0), int(r0), int(c1), int(r1))


# ------------------------------------------------------------------ fabrics


def _lab(colour: np.ndarray) -> np.ndarray:
    import cv2

    lab = cv2.cvtColor(colour.astype(np.uint8), cv2.COLOR_RGB2LAB).astype(np.float32)
    lab[..., 0] *= 100 / 255
    lab[..., 1:] -= 128
    return lab


def _difference(a: tuple, b: tuple) -> float:
    """How unlike two fabrics are: (Lab colour, stone size m) each."""
    colour = float(np.linalg.norm(np.subtract(a[0], b[0]))) / COLOUR_STEP
    size = abs(np.log(max(a[1], 1e-3) / max(b[1], 1e-3))) / SIZE_STEP
    return float(np.hypot(colour, size))


def _adjacency(labels: np.ndarray) -> dict[tuple[int, int], tuple[int, int]]:
    """(a, b) a < b, both > 0 -> (boundary pixels where b is below a or a below b, beside)
    : counts of vertical-step and horizontal-step contacts between labels."""
    out: dict = {}
    for axis, slot in ((0, 0), (1, 1)):  # axis 0: one above the other
        a = labels[:-1, :] if axis == 0 else labels[:, :-1]
        b = labels[1:, :] if axis == 0 else labels[:, 1:]
        diff = (a != b) & (a > 0) & (b > 0)
        pairs = np.stack([np.minimum(a[diff], b[diff]), np.maximum(a[diff], b[diff])], axis=1)
        if not len(pairs):
            continue
        uniq, counts = np.unique(pairs, axis=0, return_counts=True)
        for (p, q), n in zip(uniq, counts, strict=True):
            v = list(out.get((int(p), int(q)), (0, 0)))
            v[slot] += int(n)
            out[(int(p), int(q))] = tuple(v)
    return out


def fabrics(
    stones: list,
    masonry: np.ndarray,
    colour: np.ndarray,
    scale: float,
) -> tuple[np.ndarray, dict[int, list], dict[int, tuple]]:
    """(labels of the masonry by fabric (0 none), fabric -> its stones'
    shape ids, fabric -> (Lab colour, stone size m)). `stones`: shapes."""
    from scipy import ndimage

    h, w = masonry.shape
    seeds = np.zeros((h, w), np.int32)
    lab = _lab(colour)
    feats = {}
    for k, s in enumerate(stones, start=1):
        x0, y0, x1, y1 = s.box
        seeds[y0:y1, x0:x1][s.mask] = k
        px = lab[y0:y1, x0:x1][s.mask]
        side = float(np.sqrt(s.area)) * scale
        feats[k] = (tuple(np.median(px, axis=0)), side, 1)
    if not stones:
        return np.zeros((h, w), np.int32), {}, {}
    # each masonry pixel to its nearest stone, within FAR
    dist, (iy, ix) = ndimage.distance_transform_edt(seeds == 0, return_indices=True)
    region = np.where(masonry & (dist * scale <= FAR), seeds[iy, ix], 0)
    region[seeds > 0] = seeds[seeds > 0]

    # merge neighbours, most alike first, while their fabrics stay alike
    parent = {k: k for k in feats}

    def find(k):
        while parent[k] != k:
            parent[k] = parent[parent[k]]
            k = parent[k]
        return k

    groups = {
        k: {"colour": np.array(f[0], float), "size": [f[1]], "n": 1} for k, f in feats.items()
    }
    edges = list(_adjacency(region))

    def summary(g):
        return (tuple(g["colour"]), float(np.median(g["size"])))

    while True:
        best, pair = SAME_FABRIC, None
        for a, b in edges:
            ra, rb = find(a), find(b)
            if ra == rb:
                continue
            d = _difference(summary(groups[ra]), summary(groups[rb]))
            if d < best:
                best, pair = d, (ra, rb)
        if pair is None:
            break
        ra, rb = pair
        ga, gb = groups[ra], groups.pop(rb)
        n = ga["n"] + gb["n"]
        ga["colour"] = (ga["colour"] * ga["n"] + gb["colour"] * gb["n"]) / n
        ga["size"] += gb["size"]
        ga["n"] = n
        parent[rb] = ra
        edges = list(
            {(min(find(a), find(b)), max(find(a), find(b))) for a, b in edges if find(a) != find(b)}
        )

    # small fabrics join the neighbour they share most edge with
    while True:
        lut = np.zeros(len(stones) + 1, np.int32)
        for k in feats:
            lut[k] = find(k)
        fab = lut[region]
        small = [r for r, g in groups.items() if g["n"] < MIN_STONES]
        if not small or len(groups) == 1:
            break
        contacts = _adjacency(fab)
        moved = False
        for r in sorted(small, key=lambda r: groups[r]["n"]):
            near = [(sum(n), b if a == r else a) for (a, b), n in contacts.items() if r in (a, b)]
            if not near:
                continue
            _n, into = max(near)
            into = find(into)
            if into == r or r not in groups:
                continue
            g, gi = groups.pop(r), groups[into]
            n = g["n"] + gi["n"]
            gi["colour"] = (gi["colour"] * gi["n"] + g["colour"] * g["n"]) / n
            gi["size"] += g["size"]
            gi["n"] = n
            parent[r] = into
            moved = True
            break  # contacts change: recount
        if not moved:
            break
    lut = np.zeros(len(stones) + 1, np.int32)
    for k in feats:
        lut[k] = find(k)
    fab = lut[region]
    members: dict[int, list] = {}
    for k, s in enumerate(stones, start=1):
        members.setdefault(find(k), []).append(s.id)
    return fab, members, {r: summary(g) for r, g in groups.items()}


# ---------------------------------------------------------------- proposal


def _describe_fabric(colour: tuple, size: float, n: int) -> str:
    light = "light" if colour[0] > 62 else "dark" if colour[0] < 42 else "mid-toned"
    warm = "warm" if colour[2] > 14 else "grey" if abs(colour[2]) < 6 and abs(colour[1]) < 6 else ""
    tone = " ".join(t for t in (light, warm) if t)
    grain = "large ashlars" if size > 0.45 else "ashlars" if size > 0.2 else "small stones"
    return f"Masonry of {grain}, {tone} ({n} stones, ~{size * 100:.0f} cm)"


def _ring_owner(mask: np.ndarray, box: Box, labels: np.ndarray, width: int = 4) -> int:
    """The label most found just outside a mask (0 if none)."""
    import cv2

    x0, y0, x1, y1 = box
    h, w = labels.shape
    pad = width + 1
    X0, Y0, X1, Y1 = max(0, x0 - pad), max(0, y0 - pad), min(w, x1 + pad), min(h, y1 + pad)
    full = np.zeros((Y1 - Y0, X1 - X0), np.uint8)
    full[y0 - Y0 : y1 - Y0, x0 - X0 : x1 - X0] = mask
    ring = cv2.dilate(full, np.ones((2 * width + 1, 2 * width + 1), np.uint8)).astype(
        bool
    ) & ~full.astype(bool)
    vals = labels[Y0:Y1, X0:X1][ring]
    vals = vals[vals > 0]
    if not len(vals):
        return 0
    u, c = np.unique(vals, return_counts=True)
    return int(u[np.argmax(c)])


def _touching(
    mask: np.ndarray, box: Box, labels: np.ndarray, width: int = 4, share: float = 0.05
) -> list[int]:
    """Labels making up at least `share` of the ring just outside a mask."""
    import cv2

    x0, y0, x1, y1 = box
    h, w = labels.shape
    pad = width + 1
    X0, Y0, X1, Y1 = max(0, x0 - pad), max(0, y0 - pad), min(w, x1 + pad), min(h, y1 + pad)
    full = np.zeros((Y1 - Y0, X1 - X0), np.uint8)
    full[y0 - Y0 : y1 - Y0, x0 - X0 : x1 - X0] = mask
    ring = cv2.dilate(full, np.ones((2 * width + 1, 2 * width + 1), np.uint8)).astype(
        bool
    ) & ~full.astype(bool)
    vals = labels[Y0:Y1, X0:X1][ring]
    vals = vals[vals > 0]
    if not len(vals):
        return []
    u, c = np.unique(vals, return_counts=True)
    return [int(v) for v, n in zip(u, c, strict=True) if n >= share * len(vals)]


def propose(
    shapes: list,
    colour: np.ndarray,
    valid: np.ndarray,
    scale: float,
    progress: Callable[[str], None] | None = None,
) -> Stratigraphy:
    """Units and their relations from a view's closed shapes (each with
    name, kind, parent), its colours and valid map, `scale` metres a pixel."""
    from hylomorph.reconstruction import shapes as sh

    say = progress or (lambda _m: None)
    h, w = valid.shape
    by_id = {s.id: s for s in shapes}

    def outermost(s) -> bool:
        """Not held by a door, a fixture or the ground (a knob is its door's)."""
        p = by_id.get(s.parent)
        while p is not None:
            if p.kind in ("opening", "fixture", "ground"):
                return False
            p = by_id.get(p.parent)
        return True

    stones = [s for s in shapes if s.name == "Ashlar"]
    masonry = sh.masonry_map(shapes, valid)
    say(f"Stratigraphy: grouping {len(stones)} stones into fabrics…")
    fab, members, summaries = fabrics(stones, masonry, colour, scale)

    units: list[Unit] = []
    number = 0

    def add(kind, description, mask, box, ids, **kw) -> Unit:
        nonlocal number
        number += 1
        u = Unit(
            number,
            kind,
            description,
            mask,
            box,
            outline(mask, box) if mask is not None else np.zeros((0, 2)),
            list(ids),
            **kw,
        )
        units.append(u)
        return u

    fabric_of: dict[int, int] = {}
    for f, ids in sorted(members.items(), key=lambda kv: -len(kv[1])):
        cut = _crop(fab == f)
        if cut is None:
            continue
        if len(ids) < MIN_STONES and cut[0].sum() * scale**2 < MIN_RENDER_M2:
            continue  # a stray stone, alone: not a fabric
        c, size = summaries[f]
        u = add(
            "fabric", _describe_fabric(c, size, len(ids)), cut[0], cut[1], ids, colour=c, size=size
        )
        fabric_of[f] = u.number
    labels = np.zeros((h, w), np.int32)
    for f, n in fabric_of.items():
        labels[fab == f] = n

    # masonry no stone reaches: rendered or plastered
    from scipy import ndimage

    bare = masonry & (labels == 0)
    pieces, count = ndimage.label(bare)
    for k in range(1, count + 1):
        piece = pieces == k
        if piece.sum() * scale**2 < MIN_RENDER_M2:
            continue
        cut = _crop(piece)
        held = [
            s.id
            for s in shapes
            if s.kind == "structure"
            and s.name != "Ashlar"
            and piece[
                int(np.clip(s.polygon[:, 1].mean(), 0, h - 1)),
                int(np.clip(s.polygon[:, 0].mean(), 0, w - 1)),
            ]
        ]
        u = add(
            "render",
            "Wall face without visible stones (render, plaster or rubble)",
            cut[0],
            cut[1],
            held,
        )
        labels[piece] = u.number

    relations: list[Relation] = []

    # openings: the door with what it holds, and the cut made for it
    def family(s) -> list[int]:
        out = [s.id]
        for c in s.children:
            out += family(by_id[c])
        return out

    for s in sorted(shapes, key=lambda s: -s.area):
        if s.kind not in ("opening", "fixture", "ground") or not outermost(s):
            continue
        full = s.full_mask((h, w))
        cut = _crop(full)
        least = MIN_OPENING_M2 if s.kind == "opening" else MIN_UNIT_M2
        if cut is None or s.area * scale**2 < least:
            continue
        around = _touching(cut[0], cut[1], labels)
        if s.kind == "opening":
            painted = filling = add(
                "opening", f"{s.name} (with what it holds)", cut[0], cut[1], family(s)
            )
            negative = add("cut", f"Cut made for the {s.name.lower()}", cut[0], cut[1], [])
            relations.append(Relation(filling.number, "fills", negative.number))
            for n in around:
                if by_kind(units, n) in ("fabric", "render"):
                    relations.append(Relation(negative.number, "cuts", n, sure=False))
        elif s.kind == "fixture":
            painted = add("fixture", s.name, cut[0], cut[1], family(s))
            under = _ring_owner(cut[0], cut[1], labels)
            if under:
                relations.append(Relation(painted.number, "leans on", under))
        else:
            painted = add("ground", s.name, cut[0], cut[1], family(s))
            for n in around:
                if by_kind(units, n) in ("fabric", "render"):
                    relations.append(Relation(painted.number, "abuts", n))
        labels[full] = painted.number

    # fabric against fabric
    walls = {u.number for u in units if u.kind in ("fabric", "render")}
    for (a, b), (vertical, beside) in _adjacency(labels).items():
        if a not in walls or b not in walls:
            continue
        ua, ub = next(u for u in units if u.number == a), next(u for u in units if u.number == b)
        if vertical >= HORIZONTAL * beside:  # one above the other: the upper leans on the lower
            upper, lower = (ua, ub) if ua.box[1] + ua.box[3] < ub.box[1] + ub.box[3] else (ub, ua)
            relations.append(Relation(upper.number, "leans on", lower.number, sure=False))
        else:  # side by side: the smaller abuts the larger
            small, large = (ua, ub) if ua.area < ub.area else (ub, ua)
            relations.append(Relation(small.number, "abuts", large.number, sure=False))
    # fabrics alike but apart (a door between): perhaps one
    near = {frozenset((r.later, r.earlier)) for r in relations}
    fabs = [u for u in units if u.kind == "fabric" and u.size is not None]
    for i, a in enumerate(fabs):
        for b in fabs[i + 1 :]:
            if (
                frozenset((a.number, b.number)) not in near
                and _difference((a.colour, a.size), (b.colour, b.size)) < SAME_FABRIC
                and min(len(a.shapes), len(b.shapes)) >= MIN_STONES
            ):
                relations.append(Relation(a.number, "equal to", b.number, sure=False))
    strat = Stratigraphy(units, _unique(relations))
    strat.phases_from_matrix()
    strat.renumber()
    say(
        f"Stratigraphy: {len(strat.units)} units, {len(strat.relations)} relations, "
        f"{max((u.phase for u in strat.units), default=0)} phases"
    )
    return strat


def by_kind(units: list[Unit], number: int) -> str:
    return next((u.kind for u in units if u.number == number), "")


# ----------------------------------------------------------- harris matrix


@dataclass
class Matrix:
    """The Harris matrix: units as nodes, an edge (later, earlier) for each
    relation left once the redundant ones (implied through others) go;
    `level` 0 at the top (the latest), `order` the place in its level."""

    edges: list[tuple[int, int]]
    level: dict[int, int]
    order: dict[int, float]
    #: Units bonded or equal: drawn side by side, joined by a double line.
    same: list[tuple[int, int]]
    #: Relations contradicting the others (a loop): listed, not drawn.
    cycles: list[list[int]]


def harris_matrix(numbers: list[int], relations: list[Relation]) -> Matrix:
    """Levels and order of the units in the Harris matrix."""
    # units of one moment drawn as one node
    rep = {n: n for n in numbers}

    def find(n):
        while rep[n] != n:
            rep[n] = rep[rep[n]]
            n = rep[n]
        return n

    same = []
    for r in relations:
        if r.relation in SAME_TIME and r.later in rep and r.earlier in rep:
            rep[find(r.later)] = find(r.earlier)
            same.append((r.later, r.earlier))
    after: dict[int, set] = {find(n): set() for n in numbers}
    for r in relations:
        if r.relation in SAME_TIME or r.later not in rep or r.earlier not in rep:
            continue
        a, b = find(r.later), find(r.earlier)
        if a != b:
            after[a].add(b)
    # loops: drop the edges that close them (found by depth-first search)
    cycles: list[list[int]] = []
    state: dict[int, int] = {}

    def visit(n, path):
        state[n] = 1
        path.append(n)
        for m in sorted(after[n]):
            if state.get(m) == 1:
                cycles.append(path[path.index(m) :] + [m])
                after[n].discard(m)
            elif m not in state:
                visit(m, path)
        path.pop()
        state[n] = 2

    for n in sorted(after):
        if n not in state:
            visit(n, [])
    # everything earlier than each node, to drop edges implied by a longer path
    below: dict[int, set] = {}

    def reach(n) -> set:
        if n not in below:
            below[n] = set()
            for m in after[n]:
                below[n] |= {m} | reach(m)
        return below[n]

    edges = []
    for a, nexts in after.items():
        for b in nexts:
            if not any(b in reach(c) for c in nexts if c != b):
                edges.append((a, b))
    # level: from the bottom, the longest chain of earlier units below (the
    # earliest at the bottom, each unit just above what it follows); the
    # top is level 0
    later_of: dict[int, set] = {n: set() for n in after}
    for a, b in edges:
        later_of[b].add(a)
    height: dict[int, int] = {}

    def rise(n) -> int:
        if n not in height:
            height[n] = 1 + max((rise(m) for m in after[n]), default=-1)
        return height[n]

    for n in after:
        rise(n)
    top = max(height.values(), default=0)
    level = {n: top - v for n, v in height.items()}
    # order in levels: barycentre sweeps
    rows: dict[int, list] = {}
    for n, lv in level.items():
        rows.setdefault(lv, []).append(n)
    for row in rows.values():
        row.sort()
    order = {n: float(i) for lv in rows for i, n in enumerate(rows[lv])}
    for _sweep in range(6):
        for lv in sorted(rows)[1:]:
            for n in rows[lv]:
                ups = [order[m] for m in later_of[n]]
                if ups:
                    order[n] = float(np.mean(ups))
            rows[lv].sort(key=lambda n: order[n])
            for i, n in enumerate(rows[lv]):
                order[n] = float(i)
        for lv in sorted(rows, reverse=True)[1:]:
            for n in rows[lv]:
                downs = [order[b] for a, b in edges if a == n]
                if downs:
                    order[n] = float(np.mean(downs))
            rows[lv].sort(key=lambda n: order[n])
            for i, n in enumerate(rows[lv]):
                order[n] = float(i)
    # places: each box toward the mean of its neighbours', the row's order
    # kept, a box's width apart
    earlier_of = {n: [b for a, b in edges if a == n] for n in after}
    x = dict(order)

    def place(row: list, want: dict) -> None:
        row.sort(key=lambda n: (want[n], order[n]))
        xs_ = []
        for n in row:
            xs_.append(max(want[n], xs_[-1] + 1) if xs_ else want[n])
        shift = float(
            np.mean([want[n] for n in row]) - np.mean(xs_)
        )  # keep the row where it wants to be
        for n, v in zip(row, xs_, strict=True):
            x[n] = v + shift
        for i, n in enumerate(row):
            order[n] = float(i)

    for _sweep in range(8):
        for lv in sorted(rows, reverse=True):  # from the bottom up: over what it follows
            place(
                rows[lv],
                {
                    n: float(np.mean([x[m] for m in earlier_of[n]])) if earlier_of[n] else x[n]
                    for n in rows[lv]
                },
            )
        for lv in sorted(rows):  # and down: under what follows it
            place(
                rows[lv],
                {
                    n: float(np.mean([x[m] for m in later_of[n]] + [x[n]])) if later_of[n] else x[n]
                    for n in rows[lv]
                },
            )
    # empty stretches across every row closed up to a box and a half
    shift, last, moved = 0.0, None, {}
    for n in sorted(x, key=lambda n: x[n]):
        if last is not None and x[n] - last > 1.5:
            shift += x[n] - last - 1.5
        last = x[n]
        moved[n] = x[n] - shift
    least = min(moved.values(), default=0.0)
    order = {n: v - least for n, v in moved.items()}
    # every unit: those of one moment beside their representative
    full_level, full_order = {}, {}
    for n in numbers:
        r = find(n)
        full_level[n] = level[r]
        mates = sorted(m for m in numbers if find(m) == r)
        full_order[n] = order[r] + 0.3 * mates.index(n)
    return Matrix(edges, full_level, full_order, same, cycles)


def phase_colour(phase: int) -> tuple[int, int, int]:
    return PHASE_COLOURS[(max(1, phase) - 1) % len(PHASE_COLOURS)]


# ------------------------------------------------------------------ drawing


def label_point(u: Unit) -> tuple[float, float]:
    """Where a unit's number goes: the point of its area farthest from its
    edge (its outline's centre for a cut)."""
    cached = getattr(u, "_label", None)
    if cached is not None and cached[0] is u.mask:
        return cached[1]
    if u.mask is None or not u.mask.any() or u.kind == "cut":
        if len(u.polygon):
            at = float(u.polygon[:, 0].mean()), float(u.polygon[:, 1].mean())
        else:
            at = float((u.box[0] + u.box[2]) / 2), float((u.box[1] + u.box[3]) / 2)
    else:
        from scipy import ndimage

        d = ndimage.distance_transform_edt(np.pad(u.mask, 1))[1:-1, 1:-1]
        y, x = np.unravel_index(int(np.argmax(d)), d.shape)
        at = float(x + u.box[0]), float(y + u.box[1])
    u._label = (u.mask, at)
    return at


def number_point(strat: Stratigraphy, u: Unit, size: float = 1.0) -> tuple[float, float]:
    """Where a unit's number is written: a cut's beside its fill's."""
    if not u.positive:
        fill = next(
            (r.later for r in strat.relations if r.earlier == u.number and r.relation == "fills"),
            None,
        )
        if fill is not None and any(f.number == fill for f in strat.units):
            x, y = label_point(strat.unit(fill))
            return x + (len(str(fill)) + len(str(u.number))) * 11 * size + 14 * size, y
    return label_point(u)


def draw(
    strat: Stratigraphy, shape: tuple[int, int], selected: int | None = None, line_px: int = 2
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(wash colour (h, w, 3) float, wash alpha (h, w) 0–1, ink (h, w, 4)
    uint8 RGBA): each unit washed in its phase's colour, outlined and
    numbered; a cut dashed in red; `selected` washed stronger."""
    import cv2

    h, w = shape
    labels = strat.label_map(shape)
    lut = np.zeros((max([u.number for u in strat.units] + [0]) + 1, 3), np.float32)
    alpha_lut = np.zeros(len(lut), np.float32)
    for u in strat.units:
        if u.positive:
            lut[u.number] = phase_colour(u.phase)
            alpha_lut[u.number] = 0.9 if u.number == selected else 0.55
    colour = lut[labels]
    alpha = alpha_lut[labels]
    ink = np.zeros((h, w, 4), np.uint8)
    black, red = (0, 0, 0, 255), (*CUT_INK, 255)
    for u in strat.units:
        if not u.positive or u.mask is None:
            continue
        polys = [np.rint(p).astype(np.int32) for p in outlines(u.mask, u.box, 20)]
        cv2.polylines(
            ink, polys, True, black, line_px + (2 if u.number == selected else 0), cv2.LINE_AA
        )
    for u in strat.units:  # cuts: dashed
        if u.positive or not len(u.polygon):
            continue
        pts = np.vstack([u.polygon, u.polygon[:1]])
        dash = max(6, 4 * line_px)
        for a, b in itertools.pairwise(pts):
            n = max(1, int(np.hypot(*(b - a)) // dash))
            for k in range(0, n, 2):
                p = a + (b - a) * k / n
                q = a + (b - a) * min(k + 1, n) / n
                cv2.line(
                    ink,
                    tuple(np.rint(p).astype(int)),
                    tuple(np.rint(q).astype(int)),
                    red,
                    line_px + 1,
                    cv2.LINE_AA,
                )
    size = max(h, w) / 2400
    for u in strat.units:
        x, y = number_point(strat, u, size)
        text = str(u.number)
        scale = 0.9 * size * (1.25 if u.number == selected else 1.0)
        thick = max(1, round(2 * size))
        (tw, th), _b = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, thick)
        org = (int(x - tw / 2), int(y + th / 2))
        pad = int(5 * size) + 1
        p0, p1 = (org[0] - pad, org[1] - th - pad), (org[0] + tw + pad, org[1] + pad)
        cv2.rectangle(colour, p0, p1, (255, 255, 255), -1)
        cv2.rectangle(alpha, p0, p1, 1.0, -1)
        pen = black if u.positive else red
        cv2.rectangle(ink, p0, p1, pen, max(1, thick - 1), cv2.LINE_AA)
        cv2.putText(ink, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, pen, thick, cv2.LINE_AA)
    return colour, alpha, ink


CUT_INK = (176, 32, 32)


def matrix_svg(strat: Stratigraphy, path=None, highlight: int | None = None) -> str:
    """The Harris matrix as SVG: a box per unit (its phase's colour; a cut
    with a dashed edge), a line from each to those just before it; units
    of one moment joined by a double line; loops listed below."""
    m = strat.matrix()
    bw, bh, gx, gy = 70, 30, 30, 50
    xs = {n: 20 + m.order[n] * (bw + gx) for n in m.level}
    ys = {n: 20 + m.level[n] * (bh + gy) for n in m.level}
    width = int(max(xs.values(), default=0) + bw + 20)
    height = int(max(ys.values(), default=0) + bh + 20 + 18 * len(m.cycles))
    out = [
        (
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
            f'viewBox="0 0 {width} {height}" font-family="sans-serif" font-size="13">'
        ),
        '<rect width="100%" height="100%" fill="white"/>',
    ]
    for a, b in m.edges:
        x1, y1 = xs[a] + bw / 2, ys[a] + bh
        x2, y2 = xs[b] + bw / 2, ys[b]
        out.append(
            f'<line x1="{x1:.0f}" y1="{y1:.0f}" x2="{x2:.0f}" y2="{y2:.0f}" stroke="black"/>'
        )
    for a, b in m.same:
        left, right = sorted((a, b), key=lambda n: xs[n])
        y = ys[left] + bh / 2
        for dy in (-3, 3):
            out.append(
                f'<line x1="{xs[left] + bw:.0f}" y1="{y + dy:.0f}" x2="{xs[right]:.0f}" y2="{y + dy:.0f}" '
                'stroke="black"/>'
            )
    for u in strat.units:
        if u.number not in xs:
            continue
        r, g, b = phase_colour(u.phase) if u.positive else (255, 255, 255)
        dash = ' stroke-dasharray="5,3"' if not u.positive else ""
        stroke = f"rgb{CUT_INK}" if not u.positive else "black"
        width_ = 3 if u.number == highlight else 1
        out.append(
            f'<g id="su{u.number}"><title>{_escape(u.description)} (phase {u.phase})</title>'
            f'<rect x="{xs[u.number]:.0f}" y="{ys[u.number]:.0f}" width="{bw}" height="{bh}" '
            f'fill="rgb({r},{g},{b})" stroke="{stroke}" stroke-width="{width_}"{dash}/>'
            f'<text x="{xs[u.number] + bw / 2:.0f}" y="{ys[u.number] + bh / 2 + 5:.0f}" '
            f'text-anchor="middle">{u.number}</text></g>'
        )
    for k, loop in enumerate(m.cycles):
        out.append(
            f'<text x="20" y="{height - 18 * (len(m.cycles) - k) + 4}" fill="rgb{CUT_INK}">'
            f"Contradiction: {' → '.join(str(n) for n in loop)}</text>"
        )
    out.append("</svg>")
    text = "\n".join(out)
    if path is not None:
        from pathlib import Path

        Path(path).write_text(text, encoding="utf-8")
    return text


def _escape(s: str) -> str:
    return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
