import numpy as np

from hylomorph.engines.colmap import refine
from hylomorph.engines.colmap.sfm import SparsePointCloud


def _wall(rng):
    y, z = np.meshgrid(np.linspace(0, 4, 200), np.linspace(0, 2, 100))
    return np.c_[np.full(y.size, 1.0) + rng.normal(0, 0.002, y.size), y.ravel(), z.ravel()]


def test_box_hugs_the_surface_with_room_for_relief():
    rng = np.random.default_rng(0)
    wall = _wall(rng)
    box = refine.box_for_surface(wall, np.array([1.0, 0, 0]), spacing=0.02)
    assert abs(abs(box.axes[2] @ [1, 0, 0]) - 1) < 1e-6  # normal axis = wall normal
    assert box.contains(wall).mean() > 0.97
    assert box.half[2] >= refine.THICKNESS_SPACINGS * 0.02  # relief kept
    assert not box.contains(np.array([[1.5, 2.0, 1.0]]))[0]  # well off the wall


def test_flatten_keeps_relief_and_merge_replaces_the_area():
    rng = np.random.default_rng(1)
    wall = _wall(rng)
    box = refine.box_for_surface(wall, np.array([1.0, 0, 0]), spacing=0.02)
    noisy = wall.copy()
    noisy[:, 0] += rng.normal(0, 0.01, len(noisy))
    relief = np.array([[1.2, 2.0, 1.0]])  # a cornice 0.2 out
    flat = refine._flatten(np.vstack([noisy, relief]), box, 0.02, 0.85)
    assert np.std(flat[:-1, 0]) < np.std(noisy[:, 0]) * 0.5
    assert abs(flat[-1, 0] - 1.2) < 1e-9

    old = SparsePointCloud(
        np.vstack([wall[::10], [[5.0, 5.0, 5.0]]]), np.zeros((len(wall[::10]) + 1, 3))
    )
    new = SparsePointCloud(wall, np.full((len(wall), 3), 255))
    merged = refine._concat(old.subset(~box.contains(old.xyz)), new)
    assert len(merged) == len(wall) + 1  # the far point kept, the wall replaced
