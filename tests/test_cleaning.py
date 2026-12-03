import numpy as np

from hylomorph.reconstruction import cleaning


def test_finds_floating_blob_and_strays_but_keeps_the_ground():
    rng = np.random.default_rng(1)
    ground = np.c_[rng.uniform(0, 10, (40000, 2)), rng.normal(0, 0.01, 40000)]
    blob = rng.normal([5, 5, 4], 0.05, (30, 3))  # a speck hanging in the air
    strays = rng.uniform([0, 0, 1], [10, 10, 8], (20, 3))
    xyz = np.vstack([ground, blob, strays])

    result = cleaning.find_floating_points(xyz, "Normal")

    assert result.mask[40000:].mean() > 0.9  # blob and strays found
    assert result.mask[:40000].mean() < 0.01  # the ground stays
