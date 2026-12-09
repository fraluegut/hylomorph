import numpy as np

from hylomorph.reconstruction import segmentation as sg


def test_finds_ground_walls_and_vegetation():
    rng = np.random.default_rng(3)
    step = 0.02
    g = np.arange(0, 4, step)
    gx, gy = np.meshgrid(g, g)
    ground = np.c_[gx.ravel(), gy.ravel(), np.zeros(gx.size)]
    h = np.arange(0, 1.5, step)
    wy, wz = np.meshgrid(np.arange(1, 3, step), h)
    wall_a = np.c_[np.full(wy.size, 1.0), wy.ravel(), wz.ravel() + step]
    wall_b = np.c_[wy.ravel() + 0.5, np.full(wy.size, 3.2), wz.ravel() + step]
    bush = rng.normal([3.2, 0.8, 0.5], 0.2, (4000, 3))
    xyz = np.vstack([ground, wall_a, wall_b, bush]) + rng.normal(
        0, 0.001, (len(ground) + 2 * len(wall_a) + 4000, 3)
    )
    rgb = np.full((len(xyz), 3), 128, dtype=np.uint8)
    rgb[-4000:] = (60, 150, 50)

    result = sg.detect_surfaces(xyz, rgb, up=np.array([0, 0, 1.0]))

    kinds = [s.kind for s in result.surfaces]
    assert kinds.count("ground") == 1
    assert kinds.count("wall") >= 2
    ground_label = result.labels[: len(ground)]
    assert np.mean(ground_label == next(s.id for s in result.surfaces if s.kind == "ground")) > 0.8
    assert np.mean(result.labels[-4000:] == sg.VEGETATION) > 0.5
