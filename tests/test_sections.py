"""Sections: exact mesh cuts, cloud cuts, the beyond picture, exports,
building elements (openings, styling) and the panel."""

from __future__ import annotations

import math
import xml.etree.ElementTree as ET

import numpy as np
import pytest

from hylomorph.reconstruction import elements as el
from hylomorph.reconstruction import sections as sc


def _box(x0, y0, z0, x1, y1, z1, offset=0):
    v = np.array([[x, y, z] for x in (x0, x1) for y in (y0, y1) for z in (z0, z1)], float)
    f = (
        np.array(
            [
                [0, 1, 3],
                [0, 3, 2],
                [4, 6, 7],
                [4, 7, 5],
                [0, 4, 5],
                [0, 5, 1],
                [2, 3, 7],
                [2, 7, 6],
                [0, 2, 6],
                [0, 6, 4],
                [1, 5, 7],
                [1, 7, 3],
            ]
        )
        + offset
    )
    return v, f


def _room():
    """A 4 x 3 room with 0.2 walls, 2.5 high: two closed shells."""
    vo, fo = _box(-0.2, -0.2, 0, 4.2, 3.2, 2.5)
    vi, fi = _box(0, 0, 0, 4, 3, 2.5, offset=8)
    return np.r_[vo, vi], np.r_[fo, fi]


def test_axes_are_right_handed_and_look_along_n():
    for s in (
        sc.SectionDef(kind="horizontal", height=1),
        sc.SectionDef(kind="vertical", angle=30),
        sc.SectionDef(kind="vertical", angle=30, flip=True),
    ):
        _o, u, v, n = sc.axes(s)
        assert np.allclose(np.cross(u, v), -n)  # paper right x paper up points at the viewer
    h = sc.SectionDef(kind="horizontal", height=2.0)
    paper, dist = sc.to_paper(np.array([[1.0, 2.0, 0.5]]), h)
    assert np.allclose(paper, [[1, 2]]) and dist[0] == pytest.approx(1.5)  # below a plan is beyond
    assert np.allclose(sc.from_paper(paper, h, dist[0]), [[1, 2, 0.5]])


def test_cut_mesh_gives_closed_outlines():
    v, f = _room()
    cut = sc.cut_mesh(v, f, sc.SectionDef(kind="horizontal", height=1.0))
    assert len(cut.segments) == 16 and len(cut.loops) == 2
    sizes = sorted(np.ptp(loop, axis=0).tolist() for loop in cut.loops)
    assert np.allclose(sizes, [[4.0, 3.0], [4.4, 3.4]])
    vertical = sc.cut_mesh(v, f, sc.SectionDef(kind="vertical", x=2, y=1.5, angle=0))
    assert len(vertical.loops) == 2
    heights = sorted(np.ptp(loop[:, 1]) for loop in vertical.loops)
    assert np.allclose(heights, [2.5, 2.5])
    assert len(sc.cut_mesh(v, f, sc.SectionDef(height=10)).segments) == 0
    back = sc.cut_in_3d(cut, sc.SectionDef(kind="horizontal", height=1.0))
    assert np.allclose(back[..., 2], 1.0)


def test_cut_cloud_keeps_a_band():
    pts = np.c_[np.zeros(5), np.zeros(5), [0.0, 0.98, 1.0, 1.03, 2.0]]
    cut = sc.cut_cloud(pts, sc.SectionDef(height=1.0), 0.05)
    assert sorted(cut.source.tolist()) == [1, 2, 3] and cut.points.shape == (3, 2)


def test_beyond_draws_the_nearest_point_fading_with_distance():
    pts = np.array([[0.5, 0.5, 0.0], [0.5, 0.5, -3.0], [1.5, 1.5, -2.0], [0.5, 0.5, 5.0]])
    s = sc.SectionDef(height=1.0)
    view = sc.beyond(pts, s, (0, 0, 2, 2), pixels=4)
    assert view.image.shape == (4, 4, 3)
    assert (
        view.index[3, 1] == 0
    )  # pixel (u 0.5, v 0.5): the nearest of the two, not the one above the cut
    assert 3 not in view.index
    near, far = view.image[3, 1, 0], view.image[1, 3, 0]
    assert near < far < 255  # farther is paler, never white
    assert (view.index >= 0).sum() == 2


def test_extent_follows_the_cut():
    v, f = _room()
    s = sc.SectionDef(height=1.0)
    cut = sc.cut_mesh(v, f, s)
    far = np.array([[100.0, 100.0, 0.0], [-100.0, -100.0, 0.0]])
    u0, _v0, u1, _v1 = sc.extent_of(np.r_[v, far], s, cut)
    assert -2 < u0 < -0.2 and 4.2 < u1 < 6.5  # room around the cut, not out to the far points


def test_exports(tmp_path):
    v, f = _room()
    s = sc.SectionDef(name="Plan <1>", height=1.0)
    cut = sc.cut_mesh(v, f, s)
    view = sc.beyond(v, s, sc.extent_of(v, s, cut))
    styled = sc.Styled(np.array(["wall"] * 8 + ["door"] * 8), ["wall", "cut"])
    symbols = [("door", np.array([[0.0, 0.0], [1.0, 1.0]]))]
    svg = sc.export_svg(tmp_path / "s.svg", s, cut, view, "m", 50, styled=styled, symbols=symbols)
    root = ET.parse(svg).getroot()
    ids = {g.get("id") for g in root.iter() if g.get("id")}
    assert {"beyond", "poche", "cut-wall", "cut-door", "scale"} <= ids
    assert root.get("width").endswith("mm")
    dxf = sc.export_dxf(tmp_path / "s.dxf", s, cut, styled, symbols).read_text().split("\n")
    assert (
        dxf.count("LINE") == 16 and "CUT_WALL" in dxf and "SYMBOL_DOOR" in dxf and dxf[-2] == "EOF"
    )


def test_section_def_round_trip():
    s = sc.SectionDef(name="A", kind="vertical", x=1, y=2, angle=33, flip=True, depth=4)
    assert sc.SectionDef.from_json({**s.to_json(), "unknown": 1}) == s


# ------------------------------------------------------------------ elements


def _wall_points(rng, y, n):
    x, z = rng.uniform(0, 6, n), rng.uniform(0, 3, n)
    keep = ~(((x > 1) & (x < 2) & (z < 2.1)) | ((x > 3.5) & (x < 4.7) & (z > 0.9) & (z < 2.0)))
    return np.c_[x[keep], np.full(keep.sum(), y), z[keep]]


def test_find_openings_in_a_wall():
    pytest.importorskip("open3d")
    rng = np.random.default_rng(0)
    ground = np.c_[rng.uniform(-3, 9, 150_000), rng.uniform(-4, 4, 150_000), np.zeros(150_000)]
    pts = np.r_[_wall_points(rng, 0.0, 60_000), _wall_points(rng, 0.3, 60_000), ground]
    pts += rng.normal(0, 0.004, pts.shape)
    found = {o.kind: o for o in el.find_openings(pts, None, 0.02, True)}
    assert set(found) == {"door", "window"}
    door, window = found["door"], found["window"]
    assert door.width == pytest.approx(1.0, abs=0.12) and door.z1 == pytest.approx(2.1, abs=0.12)
    assert window.z0 == pytest.approx(0.9, abs=0.12) and window.width == pytest.approx(
        1.2, abs=0.12
    )
    assert door.thickness == pytest.approx(0.3, abs=0.05)  # both faces seen: one opening, measured


def test_plausible_openings():
    flat = lambda q: np.zeros(len(q))
    mk = lambda kind, z0, z1, src="geometry": el.Opening(
        kind, (0, 0), (1, 0), z0, z1, (0, 1), source=src
    )
    kept = el.plausible(
        [
            mk("door", 0.0, 2.0),
            mk("door", 0.9, 2.0),
            mk("door", 0.0, 0.6, "photos"),
            mk("window", 1.0, 2.0),
            mk("window", 0.0, 0.5),
        ],
        flat,
    )
    assert [o.kind for o in kept] == ["door", "window", "window"]


def _wall_with_door_map():
    """Sites on a wall along x (y in 0..0.3), labelled wall, with a door from x 1 to 2."""
    xs, zs = np.meshgrid(np.arange(-1, 5, 0.1), np.arange(0, 3, 0.1))
    centres = np.c_[xs.ravel(), np.full(xs.size, 0.15), zs.ravel()].astype(np.float32)
    label = np.full(len(centres), el.INDEX["wall"], np.int16)
    door = el.Opening("door", (1.0, 0.0), (2.0, 0.0), 0.0, 2.1, (0.0, -1.0), 0.3)
    return el.ElementMap(centres, label, np.ones(len(centres), np.float16), 0.1, [door])


def _wall_mesh_with_gap():
    v1, f1 = _box(-1, 0, 0, 1, 0.3, 3)
    v2, f2 = _box(2, 0, 0, 5, 0.3, 3, offset=8)
    v3, f3 = _box(1, 0, 2.1, 2, 0.3, 3, offset=16)  # lintel
    return np.r_[v1, v2, v3], np.r_[f1, f2, f3]


def test_styler_marks_doors_in_plans_and_sections():
    styler = el.SectionStyler(_wall_with_door_map())
    v, f = _wall_mesh_with_gap()
    plan = sc.SectionDef(height=1.0)
    styled, symbols, _ = styler.style(sc.cut_mesh(v, f, plan), plan)
    assert set(styled.classes.tolist()) == {"wall"}
    assert styled.loop_classes == ["wall", "wall"]
    kinds = [k for k, _ in symbols]
    assert kinds.count("door") == 4  # two jambs, the leaf and its swing
    arc = next(p for k, p in symbols if k == "door" and len(p) > 2)
    radius = np.linalg.norm(arc - np.array([1.0, 0.0]), axis=1)
    assert np.allclose(radius, 1.0, atol=1e-6)  # swing of a 1 m leaf hinged at a jamb
    assert (
        styler.style(sc.cut_mesh(v, f, sc.SectionDef(height=2.5)), sc.SectionDef(height=2.5))[1]
        == []
    )
    across = sc.SectionDef(kind="vertical", x=1.5, y=0.0, angle=90)
    _styled, symbols, _ = styler.style(sc.cut_mesh(v, f, across), across)
    head = [p for k, p in symbols if k == "door"]
    assert len(head) == 1 and np.allclose(head[0][:, 1], 2.1)
    along = sc.SectionDef(kind="vertical", x=0, y=-2.0, angle=0)
    _styled, symbols, _ = styler.style(sc.cut_mesh(v, f, along), along)
    outline = [p for k, p in symbols if k == "door"]
    assert len(outline) == 1 and np.ptp(outline[0][:, 0]) == pytest.approx(
        1.0
    )  # seen beyond, in elevation


def test_element_map_round_trip(tmp_path):
    emap = _wall_with_door_map()
    back = el.ElementMap.load(emap.save(tmp_path / "e.npz"))
    assert back.openings[0] == emap.openings[0] and np.array_equal(back.label, emap.label)
    assert back.summary().startswith("1 door(s), 0 window(s); wall 100%")


# ------------------------------------------------------------------ panel


def _scene():
    from hylomorph.ui.sections_panel import SectionScene

    v, f = _room()
    rng = np.random.default_rng(0)
    pts = np.c_[rng.uniform(-1, 5, 20000), rng.uniform(-1, 4, 20000), rng.uniform(0, 2.5, 20000)]
    return SectionScene(
        v,
        f,
        pts,
        (rng.uniform(0, 255, (20000, 3))).astype(np.uint8),
        0.02,
        "m",
        0.0,
        np.array([-0.2, -0.2, 0.0]),
        np.array([4.2, 3.2, 2.5]),
        "Room",
        0.0,
    )


def test_panel_moves_the_cut_and_draws_sections_on_the_plan(qtbot):
    from hylomorph.ui.sections_panel import SectionsPanel

    panel = SectionsPanel()
    qtbot.addWidget(panel)
    overlays, saved = [], []
    panel.overlay_changed.connect(overlays.append)
    panel.sections_changed.connect(saved.append)
    panel.set_scene(_scene())
    assert len(panel.sections) == 1 and panel.section.kind == "horizontal"
    assert panel.section.height == pytest.approx(1.2)
    assert len(panel.cut.loops) == 2 and overlays[-1]["quad"].shape == (4, 3)
    panel.position.setValue(3.0)  # above the room: nothing cut
    panel._update(full=True)
    assert panel.cut.empty
    panel.position.setValue(1.0)
    panel._settle()
    assert len(panel.cut.loops) == 2 and saved[-1][0]["height"] == pytest.approx(1.0)
    _point, normal = overlays[-1]["clip"]
    assert normal[2] > 0  # hide what is above a plan
    panel._line_drawn((2.0, -1.0), (2.0, 4.0))  # paper = plan coordinates
    s = panel.section
    assert s.kind == "vertical" and s.angle == pytest.approx(90) and s.x == pytest.approx(2.0)
    assert len(panel.cut.loops) == 2 and len(panel.sections) == 2
    assert math.isfinite(panel._value())
    panel._along_walls()
    assert panel.section.angle % 180 == pytest.approx(0)
    panel._choose(0)
    assert any(
        item.isVisible() for item in panel._mark_items
    )  # the vertical section marked on the plan
    panel.set_scene(_scene(), [s.to_json() for s in panel.sections])
    assert [x.name for x in panel.sections] == ["Plan 1", "Section A"]


def test_main_window_opens_the_sections_panel(qtbot):
    from hylomorph.ui.main_window import MainWindow

    window = MainWindow()
    qtbot.addWidget(window)
    assert window.act_floor_plan.text() == "Sections…"
    window._show_sections()
    assert not window._docks["sections"].isHidden()
    assert window.sections_panel.scene_data is None  # nothing to cut without a project


def test_geometric_classes_from_shape_and_colour():
    normals = np.array([[1, 0, 0], [0, 0, 1], [0, 0, 1], [1, 0, 0]], float)
    colours = np.array([[120, 120, 120], [120, 120, 120], [120, 120, 120], [40, 160, 40]], np.uint8)
    height = np.array([1.0, 0.0, 3.0, 1.0])
    got = [sc.CLASS_KEYS[k] for k in sc.geometric_classes(normals, colours, height)]
    assert got == ["wall", "floor", "roof", "vegetation"]


def test_without_drops_segments_and_their_outlines():
    v, f = _room()
    s = sc.SectionDef("Plan", "horizontal", height=1.2)
    cut = sc.cut_mesh(v, f, s)
    outer = cut.segments.mean(axis=1)[:, 0] < -0.1  # left face of the outer shell
    kept = sc.without(cut, ~outer)
    assert len(kept.segments) == len(cut.segments) - outer.sum()
    assert len(kept.loops) == 2  # most of each outline is still there
    assert len(sc.without(cut, np.zeros(len(cut.segments), bool)).loops) == 0


def test_stack_keeps_what_most_cuts_cross():
    v, f = _room()
    clutter_v, clutter_f = _box(1.5, 1.0, 0.0, 2.5, 2.0, 0.6, offset=len(v))  # a low table
    v, f = np.r_[v, clutter_v], np.r_[f, clutter_f]
    s = sc.SectionDef("Plan", "horizontal", height=2.4)
    offsets = np.arange(0.0, 2.2, 0.1)  # cuts from 2.4 down to 0.3
    st = sc.stack(v, f, s, offsets, (-1.0, -1.0, 5.0, 4.0), pixels=600)
    u0, _v0, _u1, v1 = st.extent

    def at(x, y):
        return st.persistence[int((v1 - y) / st.pixel), int((x - u0) / st.pixel)]

    assert at(-0.2, 1.5) == pytest.approx(1.0) and at(1.5, 1.5) < 0.5
    polygons = sc.simplify(st, 0.5, min_area=0.05)
    assert len(polygons) == 2  # the walls' outer and inner outlines, not the table
    sizes = sorted(np.ptp(p, axis=0)[0] for p in polygons)
    assert sizes[0] == pytest.approx(4.0, abs=0.1) and sizes[1] == pytest.approx(4.4, abs=0.1)


def test_panel_hides_vegetation_and_stacks(qtbot):
    from hylomorph.ui.sections_panel import SectionsPanel

    scene = _scene()
    tri = scene.vertices[scene.faces]
    scene.face_class = np.where(
        tri.mean(axis=1)[:, 0] > 4.1, sc.CLASS_INDEX["vegetation"], sc.CLASS_INDEX["wall"]
    ).astype(np.int8)
    panel = SectionsPanel()
    qtbot.addWidget(panel)
    panel.set_scene(scene)
    assert not any(
        panel.cut.segments.mean(axis=1)[:, 0] > 4.1
    )  # the right wall's outside face hidden
    panel.no_vegetation.setChecked(False)
    panel._update(full=True)
    assert any(panel.cut.segments.mean(axis=1)[:, 0] > 4.1)
    panel.mode.setCurrentIndex(1)  # stacked plan
    panel._update(full=True)
    assert panel._stack is not None and panel._stack.persistence.max() == pytest.approx(1.0)
