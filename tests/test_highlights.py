"""Remove reflections: a bright patch only one photo shows is taken out;
exposure, edges and grain are not."""

from __future__ import annotations

import numpy as np

from hylomorph.reconstruction import highlights

H, W = 60, 80


def _scene(seed=0):
    """A textured surface (linear rgb per cell) and 6 neighbours that see
    it with a little noise."""
    rng = np.random.default_rng(seed)
    base = rng.uniform(0.1, 0.3, size=(H, W, 3)).astype(np.float32)
    others = np.stack(
        [base + rng.normal(scale=0.005, size=base.shape).astype(np.float32) for _ in range(6)]
    )
    return base, others


def _run(own, others):
    layer, mask = highlights.highlight_layer(
        own.reshape(-1, 3), others.reshape(len(others), -1, 3), (H, W)
    )
    return layer.reshape(H, W, 3), mask.reshape(H, W)


def test_a_reflection_only_this_photo_shows_is_taken_out():
    base, others = _scene()
    own = base.copy()
    own[20:35, 30:50] += 0.4  # a sheen
    layer, mask = _run(own, others)
    assert mask[22:33, 32:48].mean() > 0.9
    assert mask[:, :20].sum() == 0
    cleaned = own - layer
    assert np.abs(cleaned[24:31, 34:46] - base[24:31, 34:46]).mean() < 0.05


def test_a_brighter_photo_is_exposure_not_reflection():
    base, others = _scene()
    _, mask = _run(base * 1.6, others)
    assert mask.mean() < 0.01


def test_edges_off_by_a_cell_are_not_reflections():
    """Bright lines the neighbours see one cell over (a misregistration)."""
    base, others = _scene()
    own = base.copy()
    own[:, ::8] = 0.9
    others[:, :, 1::8] = 0.9
    _, mask = _run(own, others)
    assert mask.mean() < 0.01


def test_the_faint_edge_of_a_sheen_goes_with_it():
    base, others = _scene()
    own = base.copy()
    ys, xs = np.mgrid[0:H, 0:W]
    sheen = np.clip(0.5 - np.hypot(ys - 30, xs - 40) / 40, 0, None)  # fades out to 0 at r = 20
    own += sheen[..., None].astype(np.float32)
    layer, _ = _run(own, others)
    ring = (np.hypot(ys - 30, xs - 40) > 14) & (np.hypot(ys - 30, xs - 40) < 18)
    # the faint tail (0.05..0.15 over the surface) is taken out too
    assert (layer[ring].sum(axis=1) > 0.5 * 3 * sheen[ring]).mean() > 0.8


def test_too_few_views_decide_nothing():
    base, others = _scene()
    own = base + 0.4
    others[2:] = np.nan
    _, mask = _run(own, others)
    assert not mask.any()


def test_dense_settings_offer_remove_highlights_off_by_default():
    from hylomorph.core import batch
    from hylomorph.engines.colmap import mvs

    assert mvs.DenseSettings().remove_highlights is False
    assert batch.BatchJob("Build Dense Cloud").settings().remove_highlights is False
