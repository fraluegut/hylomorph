"""Stones: tiles, what passes for a stone, the grid then the gaps (SAM
stood in for by a fake that knows the wall), and stones among the shapes."""

from __future__ import annotations

import numpy as np

from hylomorph.reconstruction import shapes as sh
from hylomorph.reconstruction import stones as st

SCALE = 0.01  # 1 cm a pixel


def _wall(h=300, w=600, course=50, stone=100):
    """Labels of a coursed wall: stones of course x stone px, offset each course."""
    lab = np.zeros((h, w), np.int32)
    n = 0
    for r, y0 in enumerate(range(0, h, course)):
        off = (stone // 2) * (r % 2)
        for x0 in range(-off, w, stone):
            n += 1
            lab[y0 + 2 : y0 + course - 2, max(0, x0 + 2) : max(0, x0 + stone - 2)] = n
    return lab


class _FakeSam:
    """Prompted at a point: the stone under it, else the whole wall (as SAM
    does on faint joints); `hidden` stones the grid never sees whole."""

    def __init__(self, lab, hidden=()):
        self.lab, self.hidden = lab, set(hidden)

    def embed(self, tile):
        pass

    def at(self, x0, y0, side):
        self.x0, self.y0, self.side = x0, y0, side

    def masks(self, points, pred_iou=st.PRED_IOU, stability=st.STABILITY):
        out = []
        view = self.lab[self.y0 : self.y0 + self.side, self.x0 : self.x0 + self.side]
        for x, y in points.astype(int):
            n = view[y, x]
            if n == 0:
                out.append([])
            elif n in self.hidden and pred_iou >= st.PRED_IOU:
                out.append([(view > 0, 0.9)])
            else:
                out.append([(view == n, 0.95)])
        return out


def test_tiles_cover_the_view_overlapping():
    tiles = st._tiles(700, 1300, SCALE)
    side = tiles[0][2]
    assert side == 300
    cover = np.zeros((700, 1300), int)
    for x0, y0, s in tiles:
        cover[y0 : y0 + s, x0 : x0 + s] += 1
    assert cover.min() >= 1 and cover[150:550, 150:1150].min() >= 2


def test_a_stone_is_whole_stone_sized_compact_and_in_the_masonry():
    masonry = np.ones((300, 300), bool)
    m = np.zeros((300, 300), bool)
    m[100:150, 100:200] = True
    edges = (True, True, True, True)
    assert st._stone(m, 0, 0, SCALE, edges, masonry) is not None
    cut = np.zeros_like(m)
    cut[0:50, 100:200] = True  # truncated by the tile's top
    assert st._stone(cut, 0, 0, SCALE, edges, masonry) is None
    assert (
        st._stone(cut, 0, 0, SCALE, (False, True, True, True), masonry) is not None
    )  # the view's own edge
    tiny = np.zeros_like(m)
    tiny[100:104, 100:200] = True  # a strip of mortar
    assert st._stone(tiny, 0, 0, SCALE, edges, masonry) is None
    ell = np.zeros_like(m)
    ell[100:150, 100:110] = True
    ell[140:150, 100:200] = True  # an L: not compact
    assert st._stone(ell, 0, 0, SCALE, edges, masonry) is None
    door = masonry.copy()
    door[:, 150:] = False
    assert st._stone(m, 0, 0, SCALE, edges, door) is None


def test_find_stones_grid_then_gaps(monkeypatch):
    lab = _wall()
    hidden = {int(lab[125, 350]), int(lab[225, 150])}

    fake = _FakeSam(lab, hidden)
    monkeypatch.setattr(st, "_Sam", lambda: fake)
    real_tiles = st._tiles

    def tiles(h, w, scale, metres=0.0):  # each tells the fake where it is
        return [_Tile(t, fake) for t in real_tiles(h, w, scale, metres)]

    monkeypatch.setattr(st, "_tiles", tiles)
    colour = np.full(lab.shape + (3,), 180, np.uint8)
    valid = np.ones(lab.shape, bool)
    found = st.find_stones(colour, valid, valid, SCALE)
    got = set()
    for m, box, _q in found:
        x0, y0, x1, y1 = box
        ids = np.unique(lab[y0:y1, x0:x1][m])
        ids = ids[ids > 0]
        assert len(ids) == 1  # one stone each
        got.add(int(ids[0]))
    whole = {n for n in range(1, lab.max() + 1) if _sized(lab == n)}
    assert hidden <= got  # the gaps were filled
    assert len(got) >= 0.9 * len(whole)


def _sized(m):
    ys, xs = np.nonzero(m)
    return min(np.ptp(ys), np.ptp(xs)) + 1 >= st.STONE_MIN / SCALE


class _Tile(tuple):
    """A tile (x0, y0, side) that tells the fake SAM where it is when unpacked."""

    def __new__(cls, t, fake):
        obj = super().__new__(cls, t)
        obj.fake = fake
        return obj

    def __iter__(self):
        self.fake.at(*tuple.__iter__(self))
        return tuple.__iter__(self)


def test_stones_join_the_shapes_nested_in_their_wall():
    h, w = 200, 300
    wall = np.zeros((h, w), bool)
    wall[10:190, 10:290] = True
    door = np.zeros((h, w), bool)
    door[60:190, 120:180] = True
    shapes = []
    for k, (m, name, kind) in enumerate([(wall, "Wall", "structure"), (door, "Door", "opening")]):
        c, box = sh._crop(m)
        shapes.append(
            sh.Shape(
                k,
                c,
                box,
                np.zeros((4, 2)),
                "rectangle",
                int(c.sum()),
                0.9,
                "colour",
                name=name,
                kind=kind,
            )
        )
    dup = np.zeros((h, w), bool)
    dup[20:60, 20:100] = True
    c, box = sh._crop(dup)
    shapes.append(
        sh.Shape(
            2,
            c,
            box,
            np.zeros((4, 2)),
            "rectangle",
            int(c.sum()),
            0.9,
            "colour",
            name="Ashlar",
            kind="structure",
        )
    )
    sh.nest(shapes)
    masonry = sh.masonry_map(shapes, np.ones((h, w), bool))
    assert not masonry[100, 150] and masonry[30, 30]
    stone = np.zeros((h, w), bool)
    stone[21:59, 21:99] = True
    c, box = sh._crop(stone)
    out = sh.add_stones(shapes, [(c, box, 0.8)])
    names = sorted(s.name for s in out)
    assert names == ["Ashlar", "Door", "Wall"]  # the duplicate gave way
    ashlar = next(s for s in out if s.name == "Ashlar")
    assert ashlar.source == "stones" and ashlar.form == "rectangle"
    assert next(s for s in out if s.id == ashlar.parent).name == "Wall"
