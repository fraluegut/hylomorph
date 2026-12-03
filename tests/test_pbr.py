"""PBR texture building blocks: colour space, delighting, tileable
quilting and the derived maps."""

from __future__ import annotations

import numpy as np

from hylomorph.reconstruction import pbr


def test_srgb_roundtrip():
    x = np.linspace(0, 1, 101)
    assert np.allclose(pbr.linear_to_srgb(pbr.srgb_to_linear(x)), x, atol=1e-6)


def test_delight_removes_a_broad_gradient():
    rng = np.random.default_rng(0)
    texture = 0.4 + 0.05 * rng.standard_normal((128, 128, 3))
    shade = np.linspace(0.3, 1.0, 128)[None, :, None]
    out = pbr.delight(np.clip(texture * shade, 0, 1))
    left, right = out[:, :20].mean(), out[:, -20:].mean()
    assert abs(left - right) / right < 0.1  # was 0.3 vs 1.0 before


def test_min_cut_follows_the_cheap_column():
    err = np.ones((20, 6))
    err[:, 4] = 0
    assert (pbr._min_cut(err) == 4).all()


def _wrap_jump(img: np.ndarray) -> float:
    """Mean step across the wrap-around edge vs. inside the image."""
    edge = np.abs(img[:, 0] - img[:, -1]).mean() + np.abs(img[0] - img[-1]).mean()
    inner = np.abs(np.diff(img, axis=1)).mean() + np.abs(np.diff(img, axis=0)).mean()
    return edge / inner


def test_quilting_tiles_seamlessly():
    rng = np.random.default_rng(1)
    # A smooth-ish random texture (not periodic itself).
    from scipy.ndimage import gaussian_filter

    src = gaussian_filter(rng.random((200, 200, 3)), (2, 2, 0)).astype(np.float32)
    assert _wrap_jump(src) > 3
    tile = pbr.quilt_tileable([src], 256, 48, rng)
    assert tile.shape[0] == tile.shape[1] and tile.shape[0] >= 200
    assert _wrap_jump(tile) < 2.5


def test_offset_blend_is_tileable():
    rng = np.random.default_rng(2)
    from scipy.ndimage import gaussian_filter

    src = gaussian_filter(rng.random((96, 96, 3)), (2, 2, 0))
    assert _wrap_jump(pbr.offset_blend_tileable(src)) < 2.5


def test_maps_from_flat_and_bumpy_height():
    flat = np.full((32, 32), 0.5)
    n = pbr.normal_map(flat, 3.0)
    assert np.allclose(n, [0.5, 0.5, 1.0])
    ramp = np.tile(np.linspace(0, 1, 32), (32, 1))  # rising to the right
    n = pbr.normal_map(ramp, 3.0)
    assert n[16, 10, 0] < 0.5  # normal leans left, away from the slope
    r = pbr.roughness_map(ramp, 0.8)
    assert r.min() >= 0.02 and r.max() <= 1.0 and r[0, 0] > r[0, -1]


def test_site_planes_on_a_plane():
    rng = np.random.default_rng(3)
    pts = np.c_[rng.uniform(0, 10, (2000, 2)), 0.001 * rng.standard_normal(2000)]
    normals, flatness = pbr.site_planes(pts)
    assert np.median(np.abs(normals[:, 2])) > 0.99
    assert np.median(flatness) < pbr.MAX_FLATNESS


def test_frame_keeps_walls_level():
    u, v = pbr._frame(np.array([1.0, 0, 0]), np.array([0, 0, 1.0]))
    assert np.allclose(v, [0, 0, 1]) and abs(u @ np.array([1.0, 0, 0])) < 1e-9
