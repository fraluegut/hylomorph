"""Drawing studio: cameras, the render of a wall with a block on it, its
shadows, lines and layers, and the exports."""

from __future__ import annotations

import numpy as np
import pytest

from hylomorph.reconstruction import drawing_studio as ds

pytest.importorskip("open3d")


def _box(lo, hi):
    (x0, y0, z0), (x1, y1, z1) = lo, hi
    v = np.array(
        [
            [x0, y0, z0],
            [x1, y0, z0],
            [x1, y1, z0],
            [x0, y1, z0],
            [x0, y0, z1],
            [x1, y0, z1],
            [x1, y1, z1],
            [x0, y1, z1],
        ],
        float,
    )
    f = np.array(
        [
            [0, 2, 1],
            [0, 3, 2],
            [4, 5, 6],
            [4, 6, 7],
            [0, 1, 5],
            [0, 5, 4],
            [1, 2, 6],
            [1, 6, 5],
            [2, 3, 7],
            [2, 7, 6],
            [3, 0, 4],
            [3, 4, 7],
        ]
    )
    return v, f


def _wall_with_block() -> ds.Model:
    """A 4 x 3 wall facing +z (0.2 thick) and a 1 x 1 block 0.5 proud of it."""
    v1, f1 = _box((-2, -1.5, -0.2), (2, 1.5, 0.0))
    v2, f2 = _box((-0.5, -0.5, 0.0), (0.5, 0.5, 0.5))
    return ds.Model(
        np.vstack([v1, v2]), np.vstack([f1, f2 + len(v1)]), colours=np.full((16, 3), 200, np.uint8)
    )


FRONT = np.eye(3)  # right x, up y, toward z


def test_facade_rows_square_to_the_wall():
    m = _wall_with_block()
    rows = ds.facade_rows(m.vertices, m.faces, toward_hint=[0.3, 0.1, 1.0], up_hint=[0.1, 1.0, 0.0])
    assert np.allclose(rows[2], [0, 0, 1], atol=1e-6)
    assert np.allclose(rows[1], [0, 1, 0], atol=0.12)


def test_orthographic_render_measures_depth():
    m = _wall_with_block()
    cam = ds.frame_camera(m.vertices, FRONT, "orthographic", long_side=400)
    r = ds.render(m, cam)
    h, w = r.valid.shape
    assert r.valid[h // 2, w // 2] and r.valid[h // 10, w // 10]
    assert (
        abs((r.depth[h // 2, w // 2] - r.depth[h // 10, w // 10]) - 0.5) < 1e-3
    )  # the block stands 0.5 proud
    assert np.allclose(r.normal[h // 2, w // 2], [0, 0, 1], atol=0.02)  # smooth normals


def test_classic_light_casts_the_block_shadow_down_and_right():
    m = _wall_with_block()
    cam = ds.frame_camera(m.vertices, FRONT, "orthographic", long_side=400)
    r = ds.render(m, cam)
    cast, dark = ds.light(m, r)
    # wall pixels just right of and below the block's lower right corner, within 0.5 of it
    px = lambda x, y: (int(cam.height / 2 - y / cam.scale), int(cam.width / 2 + x / cam.scale))
    assert cast[px(0.6, -0.6)]
    assert not cast[px(-0.9, 0.9)]  # upper left of the block: lit
    assert not cast[px(0.0, 0.0)]  # the block's own face
    assert dark[px(0.6, -0.6)] > dark[px(-0.9, 0.9)]


def test_light_from_the_right_moves_the_shadow():
    m = _wall_with_block()
    cam = ds.frame_camera(m.vertices, FRONT, "orthographic", long_side=300)
    r = ds.render(m, cam)
    left, _ = ds.light(m, r, angle=135)
    right, _ = ds.light(m, r, angle=45)
    cols = np.nonzero(left.any(axis=0))[0].mean(), np.nonzero(right.any(axis=0))[0].mean()
    assert cols[0] > cols[1]  # light from the left throws to the right, and back


def test_perspective_sees_the_block_sides_and_frames_it():
    m = _wall_with_block()
    cam = ds.frame_camera(
        m.vertices, FRONT, "perspective", long_side=400, fov_degrees=60, vanishing=(-0.5, 0.0)
    )
    r = ds.render(m, cam)
    assert r.valid.mean() > 0.6  # the lens shift frames the wall tightly
    vx, _vy = cam.vanishing_point()
    assert vx < cam.width / 2  # the eye stands left of the middle
    # from the left, the block's left side shows: normals pointing -x
    assert (r.normal[..., 0] < -0.9).sum() > 50


def test_lines_split_into_structure_and_ornament():
    mask = np.zeros((200, 200), bool)
    mask[20, 10:190] = True  # a long straight line
    t = np.linspace(0, 4 * np.pi, 200)
    ys = (120 + 6 * np.sin(t * 3)).astype(int)
    xs = (60 + t * 4).astype(int)
    mask[ys, xs] = True  # a short wiggle
    structure, ornament = ds.classify_lines(mask, min_run_px=60)
    assert any(np.ptp(s[:, 0]) > 150 and np.ptp(s[:, 1]) == 0 for s in structure)  # snapped level
    assert ornament


def test_compose_hides_a_part_and_exports():
    from hylomorph.reconstruction import parts as el

    m = _wall_with_block()
    cam = ds.frame_camera(m.vertices, FRONT, "orthographic", long_side=300)
    layers = ds.build_layers(m, cam, ds.StudioSettings(surface_lines=False, elements=False))
    labels = np.where(layers.render.valid, 0, -1).astype(np.int32)
    h, w = labels.shape
    labels[h // 3 : 2 * h // 3, w // 3 : 2 * w // 3] = 1
    layers.elements = el.Elements(
        labels,
        [
            el.Element(0, "Ashlar wall", "structure", 1, 0.8, (0, 0, w, h)),
            el.Element(1, "Sign", "fixture", 1, 0.2, (0, 0, w, h)),
        ],
    )
    _cast, dark = ds.light(m, layers.render)
    shown = ds.compose(layers, dark, ds.Look(photo=1.0))
    hidden = ds.compose(layers, dark, ds.Look(photo=1.0, elements={"fixture": 0.0}))
    assert np.allclose(hidden[h // 2, w // 2], ds.PAPER, atol=2)
    assert not np.allclose(shown[h // 2, w // 2], ds.PAPER, atol=2)
    assert np.array_equal(hidden[5:20, 5:20], shown[5:20, 5:20])


def test_save_writes_svg_and_dxf(tmp_path):
    m = _wall_with_block()
    cam = ds.frame_camera(m.vertices, FRONT, "orthographic", long_side=300)
    layers = ds.build_layers(m, cam, ds.StudioSettings(surface_lines=False, elements=False))
    files = ds.save(layers, None, ds.Look(), tmp_path, (135.0, 35.0))
    for f in files.values():
        assert (tmp_path / f).is_file()
    svg = (tmp_path / "lines.svg").read_text()
    assert "<polyline" in svg
    dxf = (tmp_path / "lines.dxf").read_text().split("\n")
    assert "POLYLINE" in dxf and dxf[-2] == "EOF"
    # orthographic: true scale; the wall is 4 wide
    xs = [float(dxf[i + 1]) for i, v in enumerate(dxf) if v == "10" and dxf[i - 1] == "OUTLINE"]
    assert 3.6 < max(xs) - min(xs) < 4.4


def test_front_view_is_the_side_photographed():
    m = _wall_with_block()
    behind = ds.ViewSpec(
        np.array([[-1.0, 0, 0], [0, 1.0, 0], [0, 0, -1.0]]),
        np.array([0, 0, -10.0]),
        np.array([0, 1.0, 0]),
        cameras=np.array([[0, 0, 8.0], [1, 0, 9.0]]),
    )
    cam = ds.make_camera(m, behind, ds.StudioSettings(long_side=200))
    assert np.allclose(cam.rows[2], [0, 0, 1], atol=1e-6)
