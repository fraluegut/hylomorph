"""Fill holes: a hole inside a surface is closed, an open edge is not."""

from __future__ import annotations

import numpy as np
import pytest

from hylomorph.reconstruction import hole_fill

o3d = pytest.importorskip("open3d")


def _plane(step=0.01, size=1.0, hole=None, notch=None):
    """Points of a 1x1 plane (z = 0) on a jittered grid, minus a round
    hole (centre, radius) and/or an edge notch (x from, y range)."""
    rng = np.random.default_rng(0)
    g = np.arange(0, size, step)
    xs, ys = np.meshgrid(g, g)
    xyz = np.stack([xs.ravel(), ys.ravel(), np.zeros(xs.size)], axis=1)
    xyz[:, :2] += rng.normal(scale=step * 0.2, size=(len(xyz), 2))
    keep = np.ones(len(xyz), dtype=bool)
    if hole is not None:
        keep &= np.linalg.norm(xyz[:, :2] - hole[0], axis=1) > hole[1]
    if notch is not None:
        keep &= ~((xyz[:, 0] > notch[0]) & (xyz[:, 1] > notch[1][0]) & (xyz[:, 1] < notch[1][1]))
    xyz = xyz[keep]
    return xyz, np.tile([0.0, 0.0, 1.0], (len(xyz), 1))


def _candidates(xyz, normals):
    spacing = hole_fill.spacing_of(xyz)
    mesh = hole_fill.smooth_surface(xyz, normals, lambda _m: None, depth=8, trim=0.0)
    return hole_fill.hole_candidates(xyz, mesh, spacing, lambda _m: None)[0]


def test_a_hole_inside_a_surface_is_filled():
    xyz, normals = _plane(hole=((0.5, 0.5), 0.12))
    cand = _candidates(xyz, normals)
    inside = np.linalg.norm(cand[:, :2] - (0.5, 0.5), axis=1) < 0.12
    assert inside.sum() > 50  # the hole gets points
    assert np.abs(cand[inside, 2]).max() < 0.01  # on the plane
    # the measured surface around it gets almost nothing
    assert (~inside).sum() < 0.2 * inside.sum()


def test_an_open_edge_is_left_alone():
    xyz, normals = _plane(notch=(0.7, (0.4, 0.6)))
    cand = _candidates(xyz, normals)
    in_notch = (
        (cand[:, 0] > 0.7) & (cand[:, 1] > 0.4) & (cand[:, 1] < 0.6) & (np.abs(cand[:, 2]) < 0.05)
    )
    assert in_notch.sum() < 10


def test_dense_settings_offer_fill_holes_off_by_default():
    from hylomorph.core import batch
    from hylomorph.engines.colmap import mvs

    assert mvs.DenseSettings().fill_holes is False
    job = batch.BatchJob("Build Dense Cloud")
    assert job.settings().fill_holes is False


def test_exposure_gains_from_tie_points():
    """A photo twice as bright as the others gets gain 2; the colours of
    a point then agree once divided by their photo's gain."""
    from hylomorph.reconstruction import exposure

    rng = np.random.default_rng(0)
    truth = rng.uniform(0.05, 0.5, size=(200, 3))
    exposures = {
        1: np.array([1.0, 1.0, 1.0]),
        2: np.array([2.0, 2.0, 2.0]),
        3: np.array([1.0, 0.8, 1.2]),
    }
    samples = {photo: {pid: truth[pid] * e for pid in range(200)} for photo, e in exposures.items()}
    gains = exposure.gains_from_samples(samples)
    mean = np.exp(np.mean([np.log(e) for e in exposures.values()], axis=0))
    for photo, e in exposures.items():
        assert np.allclose(gains[photo], e / mean, rtol=1e-6)
    a = samples[2][7] / gains[2]
    b = samples[3][7] / gains[3]
    assert np.allclose(a, b)
