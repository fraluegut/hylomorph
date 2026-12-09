"""Architecture zones: what each part of the reconstruction needs."""

from __future__ import annotations

import numpy as np

from hylomorph.reconstruction import elements
from hylomorph.reconstruction import sections as sc
from hylomorph.reconstruction import zones as Z
from hylomorph.reconstruction.precision import PrecisionMap


def _pmap(n, precision, noise=0.0, views=10, angle=60.0):
    full = lambda v, t=np.float32: np.broadcast_to(np.asarray(v, t), (n,)).copy()
    return PrecisionMap(
        full(views, np.int16),
        full(0.01),
        full(0.01),
        full(angle),
        full(noise),
        full(precision),
        0.5,
    )


def _wall(rng, x0, n=4000):
    """A 2 m wall, 3 m high, at x = x0, 1 cm point spacing in its plane."""
    return np.c_[
        np.full(n, x0) + rng.normal(0, 0.001, n), rng.uniform(0, 2, n), rng.uniform(0, 3, n)
    ]


def test_zone_states_follow_error_photos_and_class():
    rng = np.random.default_rng(0)
    a, b, c = _wall(rng, 0.0), _wall(rng, 5.0), _wall(rng, 10.0)
    hedge = _wall(rng, 15.0)
    xyz = np.r_[a, b, c, hedge]
    n = len(a)
    precision = np.r_[np.full(n, 0.005), np.full(n, 0.03), np.full(n, 0.03), np.full(n, 0.005)]
    pm = _pmap(len(xyz), 0.0)
    pm.precision = precision.astype(np.float32)
    pm.views[2 * n : 3 * n] = 2  # wall c: barely seen
    classes = np.r_[
        np.full(3 * n, sc.CLASS_INDEX["wall"]), np.full(n, sc.CLASS_INDEX["vegetation"])
    ]
    zm = Z.zone_map(xyz, pm, classes, size=0.5, target=0.02, full_resolution_gain=2.0)
    state = zm.point_states()
    names = [Z.STATES[int(np.bincount(state[i * n : (i + 1) * n]).argmax())] for i in range(4)]
    assert names == ["good", "refine", "photos", "ignored"]
    worst = zm.worst()
    assert len(worst) and (zm.state[worst] == Z.STATE_INDEX["refine"]).all()
    assert zm.priority[worst[0]] >= zm.priority[worst[-1]]
    # matched at full resolution already: no computing helps
    assert not (Z.zone_map(xyz, pm, classes, 0.5, 0.02, 1.0).state == Z.STATE_INDEX["refine"]).any()
    rgba = zm.colours()
    assert rgba.shape == (len(xyz), 4)
    areas = zm.areas()
    assert 3.0 < areas["good"] < 9.0  # a 2 x 3 m wall


def test_open_ground_is_not_architecture_but_floor_by_walls_is():
    rng = np.random.default_rng(1)
    wall = _wall(rng, 0.0)
    near = np.c_[rng.uniform(0.1, 0.9, 3000), rng.uniform(0, 2, 3000), np.zeros(3000)]
    far = np.c_[rng.uniform(8, 9, 3000), rng.uniform(0, 2, 3000), np.zeros(3000)]
    xyz = np.r_[wall, near, far]
    classes = np.r_[
        np.full(len(wall), sc.CLASS_INDEX["wall"]), np.full(6000, sc.CLASS_INDEX["floor"])
    ]
    zm = Z.zone_map(xyz, _pmap(len(xyz), 0.001), classes, 0.5, 0.02, 2.0)
    state = zm.point_states()
    assert (state[len(wall) : len(wall) + 3000] == Z.STATE_INDEX["good"]).mean() > 0.9
    assert (state[-3000:] == Z.STATE_INDEX["ignored"]).all()


def test_ground_follows_a_slope_under_a_building():
    rng = np.random.default_rng(2)
    x, y = rng.uniform(0, 60, 60000), rng.uniform(0, 60, 60000)
    z = 0.15 * x  # 9 m rise over 60 m
    roof = (x > 25) & (x < 35) & (y > 25) & (y < 35)
    z = np.where(roof, 0.15 * x + 4.0, z)  # a 10 x 10 m building, 4 m high
    xyz = np.c_[x, y, z]
    ground = elements.ground_heights(xyz, 0.5, 30.0)
    h = z - ground(xyz)
    assert np.abs(np.median(h[~roof])) < 0.2
    assert 3.0 < np.median(h[roof]) < 5.0
