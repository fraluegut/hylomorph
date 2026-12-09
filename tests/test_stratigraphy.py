"""Stratigraphy: fabrics from stones, a door and its cut, a plaque, the
relations between them, phases and the Harris matrix."""

from __future__ import annotations

import numpy as np

from hylomorph.reconstruction import shapes as sh
from hylomorph.reconstruction import stratigraphy as su

SCALE = 0.01  # 1 cm a pixel
H, W = 400, 600
OCHRE, GREY = (190, 150, 100), (120, 120, 125)


def _shape(i, mask, name, kind, parent=-1):
    cut = sh._crop(mask)
    form, poly = sh.fit_form(cut[0], cut[1][:2])
    return sh.Shape(
        i,
        cut[0],
        cut[1],
        poly,
        form,
        int(cut[0].sum()),
        0.9,
        "test",
        parent=parent,
        name=name,
        kind=kind,
    )


def _scene():
    """A wall: below y=200 big ochre ashlars (100 x 50 cm), above small grey
    stones (40 x 20 cm); a door cut in the lower fabric; a plaque on the
    upper one."""
    colour = np.zeros((H, W, 3), np.uint8)
    shapes = []
    door = np.zeros((H, W), bool)
    door[230:H, 250:350] = True
    plaque = np.zeros((H, W), bool)
    plaque[60:100, 420:500] = True

    def stones(y_from, y_to, sw, sh_, tone):
        for r, y0 in enumerate(range(y_from, y_to, sh_)):
            off = (sw // 2) * (r % 2)
            for x0 in range(-off, W, sw):
                m = np.zeros((H, W), bool)
                m[y0 + 2 : y0 + sh_ - 2, max(0, x0 + 2) : max(0, x0 + sw - 2)] = True
                m &= ~door & ~plaque
                if m.sum() < 0.6 * (sw - 4) * (sh_ - 4):
                    continue
                colour[m] = tone
                shapes.append(_shape(len(shapes), m, "Ashlar", "structure"))

    stones(200, H, 100, 50, OCHRE)
    stones(0, 200, 40, 20, GREY)
    colour[door] = (90, 60, 40)
    colour[plaque] = (240, 240, 240)
    d = _shape(len(shapes), door, "Door", "opening")
    shapes.append(d)
    knob = np.zeros((H, W), bool)
    knob[300:310, 330:340] = True
    shapes.append(_shape(len(shapes), knob, "Knob", "fixture", parent=d.id))
    d.children = [shapes[-1].id]
    shapes.append(_shape(len(shapes), plaque, "Plaque", "fixture"))
    joints = colour.sum(-1) == 0
    colour[joints] = (200, 195, 185)  # mortar
    return shapes, colour, np.ones((H, W), bool)


def test_two_fabrics_a_door_its_cut_and_a_plaque():
    shapes, colour, valid = _scene()
    strat = su.propose(shapes, colour, valid, SCALE)
    kinds = sorted(u.kind for u in strat.units)
    assert kinds == ["cut", "fabric", "fabric", "fixture", "opening"], kinds
    lower = next(u for u in strat.units if u.kind == "fabric" and u.box[1] >= 190)
    upper = next(u for u in strat.units if u.kind == "fabric" and u.box[3] <= 210)
    assert abs(lower.size - 0.7) < 0.15 and abs(upper.size - 0.28) < 0.1
    door = next(u for u in strat.units if u.kind == "opening")
    cut = next(u for u in strat.units if u.kind == "cut")
    plaque = next(u for u in strat.units if u.kind == "fixture")
    assert plaque.description == "Plaque"
    knob = next(s for s in shapes if s.name == "Knob")
    assert knob.id in door.shapes  # the knob is the door's, not a unit of its own
    rel = {(r.later, r.relation, r.earlier) for r in strat.relations}
    assert (door.number, "fills", cut.number) in rel
    assert (cut.number, "cuts", lower.number) in rel
    assert (plaque.number, "leans on", upper.number) in rel
    assert (upper.number, "leans on", lower.number) in rel  # the upper fabric raised on the lower
    # phases: lower 1; upper and the cut 2; the door with its cut; the plaque after the upper
    assert lower.phase == 1
    assert cut.phase == door.phase == 2
    assert upper.phase == 2 and plaque.phase == 3
    # numbered by phase
    assert lower.number == 1
    assert sorted(u.number for u in strat.units) == list(range(1, 6))


def test_matrix_drops_implied_edges_and_reports_loops():
    rels = [
        su.Relation(3, "leans on", 2),
        su.Relation(2, "leans on", 1),
        su.Relation(3, "abuts", 1),
        su.Relation(4, "bonds with", 2),
    ]
    m = su.harris_matrix([1, 2, 3, 4], rels)
    assert sorted(m.edges) == [(2, 1), (3, 2)]  # 3 over 1 is implied through 2
    assert m.level[3] == 0 and m.level[2] == m.level[4] == 1 and m.level[1] == 2
    assert m.order[4] != m.order[2]
    loop = su.harris_matrix([1, 2], [su.Relation(1, "cuts", 2), su.Relation(2, "cuts", 1)])
    assert loop.cycles and len(loop.edges) == 1


def test_merge_relate_flip_and_json():
    shapes, colour, valid = _scene()
    strat = su.propose(shapes, colour, valid, SCALE)
    fabrics = [u for u in strat.units if u.kind == "fabric"]
    plaque = next(u for u in strat.units if u.kind == "fixture")
    keep, gone = fabrics[0].number, fabrics[1].number
    area = fabrics[0].area + fabrics[1].area
    strat.merge(keep, gone)
    assert strat.unit(keep).area == area and all(u.number != gone for u in strat.units)
    assert all(gone not in (r.later, r.earlier) for r in strat.relations)
    assert any(r.later == plaque.number and r.earlier == keep for r in strat.relations)
    strat.relate(keep, "abuts", plaque.number)
    r = next(r for r in strat.relations if {r.later, r.earlier} == {keep, plaque.number})
    assert r.later == keep
    strat.flip(r)
    assert r.later == plaque.number
    d = strat.to_json(lambda p: p * SCALE)
    assert len(d["units"]) == len(strat.units) and d["relations"]
    labels = strat.label_map((H, W))
    assert labels[300, 50] == keep and labels[80, 460] == plaque.number


def test_studio_draws_and_saves_the_units(tmp_path):
    from hylomorph.reconstruction import drawing_studio as ds

    shapes, colour, valid = _scene()
    cam = ds.DrawingCamera(np.eye(3), np.zeros(3), "orthographic", W, H, SCALE)
    render = ds.Render.__new__(ds.Render)
    render.__dict__.update(colour=colour, valid=valid, camera=cam, pixel=np.full((H, W), SCALE))
    layers = ds.Layers(render, [], [], [], None, ds.StudioSettings())
    layers.set_shapes(shapes)
    studio = ds.Studio(None, layers, None)
    layers.strat = ds.group_studio_units(studio)
    look = ds.Look()
    plain = ds.compose(layers, None, ds.Look(units=0.0))
    drawn = ds.compose(layers, None, look)
    assert (drawn != plain).any()
    files = ds.save(layers, None, look, tmp_path, (135.0, 35.0))
    assert files["units_json"] == "units.json" and (tmp_path / "harris_matrix.svg").is_file()
    svg = (tmp_path / "lines.svg").read_text()
    assert 'id="units"' in svg and "stroke-dasharray" in svg
    dxf = (tmp_path / "lines.dxf").read_text()
    assert "SU_PHASE_1" in dxf and "SU_CUTS" in dxf and "SU_NUMBERS" in dxf
