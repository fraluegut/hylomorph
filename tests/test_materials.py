"""Material labels: storage, smoothing, classification from examples.

Synthetic sites only — no photos or pretrained models needed.
"""

from __future__ import annotations

import numpy as np
import pytest

from hylomorph.reconstruction import materials as M


def _sites(n_side: int = 30, dim: int = 16, seed: int = 0) -> tuple[M.SiteFeatures, np.ndarray]:
    """A flat grid: left half one texture, right half another."""
    rng = np.random.default_rng(seed)
    g = (
        np.stack(np.meshgrid(np.arange(n_side), np.arange(n_side)), -1)
        .reshape(-1, 2)
        .astype(np.float32)
    )
    centres = np.c_[g, np.zeros(len(g), dtype=np.float32)]
    truth = (g[:, 0] >= n_side / 2).astype(int)
    protos = rng.normal(size=(2, dim))
    feats = protos[truth] + 0.6 * rng.normal(size=(len(g), dim))
    feats /= np.linalg.norm(feats, axis=1, keepdims=True)
    n = len(g)
    sites = M.SiteFeatures(
        centres,
        feats.astype(np.float16),
        np.ones(n, np.float32),
        np.zeros(n, np.int32),
        np.zeros((n, 2), np.float32),
        np.ones(n, np.float32),
        1.0,
        ["a.jpg"],
    )
    return sites, truth


def _empty_map(n: int, kinds=("metal", "wood")) -> M.MaterialMap:
    return M.MaterialMap(
        [M.Material.of_kind(k) for k in kinds],
        np.full(n, M.UNKNOWN, np.int16),
        np.zeros(n, np.float16),
        np.full(n, M.UNKNOWN, np.int16),
    )


def test_save_load_roundtrip(tmp_path):
    sites, truth = _sites()
    sites.save(tmp_path / "f.npz")
    back = M.SiteFeatures.load(tmp_path / "f.npz")
    assert back.view_names == ["a.jpg"] and back.voxel == 1.0
    assert np.array_equal(back.centres, sites.centres)
    m = _empty_map(len(sites))
    m.label[:] = truth
    m.save(tmp_path / "l.npz")
    again = M.MaterialMap.load(tmp_path / "l.npz")
    assert [x.name for x in again.materials] == ["Metal", "Wood"]
    assert np.array_equal(again.label, m.label)
    assert again.counts().tolist() == np.bincount(truth).tolist()


def test_smoothing_removes_isolated_labels_and_fills_unseen():
    sites, truth = _sites()
    probs = np.eye(2, dtype=np.float32)[truth]
    odd = 5 * 30 + 3  # a site deep in the left half, labelled right
    probs[odd] = [0, 1]
    unseen = 10 * 30 + 4
    sites.weight[unseen] = 0
    probs[unseen] = 0
    label, _ = M._decide(M.smooth(sites, probs))
    assert label[odd] == 0
    assert label[unseen] == 0


def test_classify_learns_from_a_few_examples():
    pytest.importorskip("torch")
    sites, truth = _sites()
    m = _empty_map(len(sites))
    rng = np.random.default_rng(1)
    for cls in (0, 1):
        pick = rng.choice(np.flatnonzero(truth == cls), 12, replace=False)
        m.user_label[pick] = cls
    out = M.classify(sites, m)
    assert (out.label == truth).mean() > 0.95
    assert np.all(out.label[m.user_label >= 0] == m.user_label[m.user_label >= 0])


def test_corrected_texture_follows_the_user():
    """A whole proposed texture was wrong: examples inside it relabel it."""
    pytest.importorskip("torch")
    sites, truth = _sites()
    m = _empty_map(len(sites), ("metal", "wood", "sand"))
    m.label[:] = np.where(truth == 0, 0, 2).astype(np.int16)  # right half proposed as sand
    m.confidence[:] = 0.6
    m.cluster = truth.astype(np.int16)
    right = np.flatnonzero(truth == 1)
    m.user_label[right[:10]] = 1  # the user says: that's wood
    out = M.classify(sites, m)
    assert (out.label[right] == 1).mean() > 0.95
    assert (out.label[truth == 0] == 0).mean() > 0.95


def test_site_of_points_and_colours():
    sites, truth = _sites(10)
    m = _empty_map(len(sites))
    m.label[:] = truth
    m.confidence[:] = 1
    pts = np.array([[0.1, 0.2, 0.0], [9.0, 9.0, 0.1], [100.0, 0.0, 0.0]])
    site = M.site_of_points(sites, pts)
    assert site[2] == M.UNKNOWN and site[0] >= 0
    rgba = M.point_colors(m, site)
    assert rgba.shape == (3, 4)
    assert np.allclose(rgba[0, :3], M.KIND_BY_KEY["metal"].color)
    assert np.allclose(rgba[1, :3], M.KIND_BY_KEY["wood"].color)
    assert np.allclose(rgba[2, :3], M.UNKNOWN_COLOR, atol=0.3)


def test_make_sites_caps_count():
    rng = np.random.default_rng(0)
    xyz = rng.uniform(0, 10, size=(20000, 3))
    centres, inverse, voxel = M.make_sites(xyz, max_sites=500)
    assert len(centres) <= 500 and len(inverse) == len(xyz) and voxel > 0


def test_vertex_materials_follow_the_kind_and_its_confidence():
    """Metal shines, wood is rough; unsure labels and points far from any
    site fall back to a plain rough surface."""
    sites, truth = _sites(10)
    m = _empty_map(len(sites))
    m.label[:] = truth
    m.confidence[:] = 1
    m.confidence[truth == 1] = 0.5
    pts = np.array([[0.1, 0.2, 0.0], [9.0, 9.0, 0.1], [100.0, 0.0, 0.0]])
    rm = M.vertex_materials(sites, m, pts)
    metal, wood, other = (M.KIND_BY_KEY[k] for k in ("metal", "wood", "other"))
    assert rm.shape == (3, 2) and rm.dtype == np.float32
    assert np.allclose(rm[0], [metal.roughness, metal.metallic])
    assert np.allclose(rm[1], [(wood.roughness + other.roughness) / 2, 0.0])
    assert np.allclose(rm[2], [other.roughness, other.metallic])
