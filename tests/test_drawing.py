"""Technical drawing of an orthomosaic: lines from the depth, 45° shadows."""

from __future__ import annotations

import json

import numpy as np
import pytest

from hylomorph.reconstruction import drawing


def test_cast_shadow_is_as_wide_as_the_depth():
    """A block standing 10 px proud of a wall casts, with the 45° light
    from the upper left, a shadow 10 px to its right and 10 px below."""
    res = 0.01
    depth = np.zeros((80, 80), np.float32)
    depth[20:40, 20:40] = 10 * res
    shadow = drawing.cast_shadow(depth, res)
    assert not shadow[20:40, 20:40].any()  # the block's face is lit
    right = shadow[30, 40:60]
    assert 8 <= right.sum() <= 11 and right[:8].all()
    below = shadow[40:60, 30]
    assert 8 <= below.sum() <= 11 and below[:8].all()
    assert not shadow[:20].any() and not shadow[:, :20].any()  # nothing up or left of it
    mirrored = drawing.cast_shadow(depth, res, "upper right")
    assert mirrored[30, 10:20].sum() >= 8 and not mirrored[30, 40:60].any()


def _box_scene(tmp_path):
    """A wall (z = 0) with a box 5 cm proud of it, as an orthomosaic of
    120 × 80 px at 1 cm seen from the front (view frame = the cloud's)."""
    import open3d as o3d
    from PIL import Image

    wall = o3d.geometry.TriangleMesh.create_box(1.2, 0.8, 0.01).translate((0, 0, -0.01))
    box = o3d.geometry.TriangleMesh.create_box(0.4, 0.3, 0.05).translate((0.4, 0.25, 0.0))
    mesh = wall + box
    path = tmp_path / "model.ply"
    o3d.io.write_triangle_mesh(str(path), mesh)
    ortho = tmp_path / "ortho"
    ortho.mkdir()
    Image.fromarray(np.full((80, 120, 3), 180, np.uint8)).save(ortho / "orthomosaic.png")
    (ortho / "ortho.json").write_text(json.dumps({
        "width": 120, "height": 80, "resolution": 0.01, "x0": 0.0, "y0": 0.8, "file": "orthomosaic.png",
        "frame": {"linear": np.eye(3).tolist(), "offset": [0, 0, 0], "units": "m"}}))
    (ortho / "orthomosaic.pgw").write_text("0.01\n0\n0\n-0.01\n0.005\n0.795\n")
    return ortho, path


def test_drawing_of_a_box_on_a_wall(tmp_path):
    pytest.importorskip("open3d")
    ortho, mesh = _box_scene(tmp_path)
    depth, normal, _image, _meta, source = drawing.ortho_depth(ortho, mesh)
    assert source == "model"
    assert np.nanmax(depth) - np.nanmin(depth) == pytest.approx(0.05, abs=0.002)  # box face to wall face
    assert normal[40, 60, 2] > 0.99  # the box faces the viewer

    result = drawing.make_drawing(ortho, tmp_path / "out", mesh_path=mesh)
    assert result.width == 120 and result.height == 80 and result.counts["depth_from"] == "model"
    for name in ("lines.png", "drawing.png", "drawing_photo.png", "shadow.png", "drawing.json", "drawing.pgw"):
        assert (tmp_path / "out" / name).is_file()
    from PIL import Image

    ink = np.asarray(Image.open(tmp_path / "out" / "lines.png"))[..., 3] > 0
    # The box's edges are drawn (rows 25..55, cols 40..80 in the image: y up).
    top_edge = 80 - 55
    assert ink[top_edge - 2:top_edge + 3, 50:70].any(axis=0).mean() > 0.8
    assert ink[30:50, 38:43].any(axis=1).mean() > 0.8
    assert not ink[5:15, 5:30].any()  # plain wall: no lines
    tone = np.asarray(Image.open(tmp_path / "out" / "shadow.png"))
    assert tone[40, 81:84].min() < 200 < tone[40, 60]  # 5 cm of shadow right of the box, its face lit
    assert tone[40, 90] > 240  # and no further


def test_drawing_viewer_and_menu(qtbot, tmp_path, monkeypatch):
    """Tools > Technical Drawing explains what it needs without an
    orthomosaic; the viewer shows the drawing, over the photo, the lines."""
    pytest.importorskip("open3d")
    from hylomorph.ui import maps
    from hylomorph.ui.main_window import MainWindow

    ortho, mesh = _box_scene(tmp_path)
    drawing.make_drawing(ortho, tmp_path / "out", mesh_path=mesh)
    viewer = maps.DrawingViewer(None, tmp_path / "out", "Front")
    qtbot.addWidget(viewer)
    assert viewer.choice.count() == 3
    viewer.choice.setCurrentIndex(2)  # the lines, put on paper
    assert viewer.item.pixmap().width() == 120

    window = MainWindow()
    qtbot.addWidget(window)
    notices = []
    monkeypatch.setattr(window, "_notice", lambda title, text: notices.append(text))
    window.act_technical_drawing.trigger()
    assert notices and "orthomosaic" in notices[0]
