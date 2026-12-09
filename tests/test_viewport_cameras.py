"""Camera frustums in the 3D view: every photo drawn on a small set, only
the selected ones on a big set, and a new selection keeps what is drawn."""

from __future__ import annotations

import math

import numpy as np

from hylomorph.core.chunk import Chunk
from hylomorph.engines.colmap import sfm
from hylomorph.ui import viewport as viewport_module
from hylomorph.ui.viewport import Viewport


def _poses(count: int) -> list[sfm.CameraPose]:
    poses = []
    for k in range(count):
        a = 2 * math.pi * k / count
        c, s = math.cos(a), math.sin(a)
        rot = [[-s, 0.0, -c], [0.0, 1.0, 0.0], [c, 0.0, -s]]
        poses.append(sfm.CameraPose(f"{k:04d}.jpg", (5 * c, 0.0, 5 * s), rot, 4000, 3000, 3500.0))
    return poses


def _view(qtbot, count: int) -> tuple[Viewport, list[sfm.CameraPose]]:
    view = Viewport()
    qtbot.addWidget(view)
    photo = np.full((96, 72, 4), 200, np.uint8)
    view._thumbnail = lambda name: photo  # type: ignore[method-assign]
    rng = np.random.default_rng(0)
    cloud = sfm.SparsePointCloud(
        xyz=rng.normal(size=(100, 3)), rgb=np.full((100, 3), 128, np.uint8)
    )
    poses = _poses(count)
    view.refresh(Chunk(name="c"), cloud, None, poses)
    view._update_cameras()
    return view, poses


def test_a_small_set_shows_every_photo(qtbot):
    view, poses = _view(qtbot, 20)
    assert set(view._thumb_items) == {p.image_name for p in poses}


def test_a_big_set_shows_only_the_selected_photos(qtbot):
    limit = viewport_module.THUMBNAILS_FOR_ALL_UP_TO
    view, poses = _view(qtbot, limit + 50)
    assert view._thumb_items == {}
    names = [p.image_name for p in poses]
    view.set_selected_cameras(names[:3])
    assert set(view._thumb_items) == set(names[:3])
    first = view._thumb_items[names[0]][0]
    view.set_selected_cameras(names[:5])
    assert set(view._thumb_items) == set(names[:5])
    assert view._thumb_items[names[0]][0] is first  # kept, not uploaded again
    view.set_selected_cameras(names)
    assert len(view._thumb_items) == limit
    view.set_selected_cameras([])
    assert view._thumb_items == {}
