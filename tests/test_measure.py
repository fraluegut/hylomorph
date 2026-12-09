"""DEM measurements against shapes with known answers: a cone stockpile
on a tilted ground, a straight profile, round contour lines."""

from __future__ import annotations

import math

import numpy as np
import pytest

from hylomorph.reconstruction import measure
from hylomorph.reconstruction.mapping import NODATA, DemInfo


def _dem(fn, size: float = 40.0, res: float = 0.1) -> tuple[np.ndarray, DemInfo]:
    n = int(size / res)
    cols, rows = np.meshgrid(np.arange(n), np.arange(n))
    x = (cols + 0.5) * res
    y = size - (rows + 0.5) * res
    z = fn(x, y).astype(np.float32)
    info = DemInfo(n, n, res, 0.0, size, float(z.min()), float(z.max()), 1.0, "test", "Disabled")
    return z, info


def _cone(height: float = 3.0, radius: float = 5.0, tilt: float = 0.05):
    def fn(x, y):
        r = np.hypot(x - 20, y - 20)
        return 100 + tilt * x + np.clip(height * (1 - r / radius), 0, None)

    return fn


def _square(cx: float, cy: float, half: float) -> np.ndarray:
    return np.array(
        [
            [cx - half, cy - half],
            [cx + half, cy - half],
            [cx + half, cy + half],
            [cx - half, cy + half],
        ]
    )


def test_stockpile_volume_on_a_tilted_ground():
    z, info = _dem(_cone())
    poly = _square(20, 20, 8)
    expected = math.pi * 5**2 * 3 / 3  # the cone: 78.5
    v = measure.volume(z, info, poly, "Best fit plane")
    assert v.area == pytest.approx(256.0)
    assert v.cut == pytest.approx(expected, rel=0.01)
    assert v.fill == pytest.approx(0.0, abs=0.5)
    assert v.covered == pytest.approx(1.0)
    # A level base at the lowest outline point counts the tilt too.
    low = measure.volume(z, info, poly, "Lowest point")
    assert low.cut > v.cut + 100
    custom = measure.volume(z, info, poly, "Custom level", level=200.0)
    assert custom.cut == 0 and custom.fill > 0
    # The surface over the slope and the cone is larger than the flat area.
    assert v.surface_area > v.area


def test_missing_heights_are_reported():
    z, info = _dem(_cone())
    z[:, : z.shape[1] // 2] = NODATA
    v = measure.volume(z, info, _square(20, 20, 4), "Mean level")
    assert 0.45 < v.covered < 0.55


def test_profile_across_the_cone():
    z, info = _dem(_cone(tilt=0.0))
    p = measure.profile(z, info, np.array([[10.0, 20.0], [30.0, 20.0]]))
    assert p.length == pytest.approx(20.0)
    assert np.nanmax(p.z) == pytest.approx(103.0, abs=0.05)
    assert p.climb == pytest.approx(3.0, abs=0.05) and p.descent == pytest.approx(3.0, abs=0.05)
    assert p.surface_length > p.length
    assert p.to_csv().startswith("distance,x,y,z\n")


def test_contours_of_a_cone_are_circles(tmp_path):
    z, info = _dem(_cone(tilt=0.0))
    lines = measure.contours(z, info, interval=1.0, major_every=2, smoothing=0)
    levels = sorted({c.level for c in lines})
    assert levels == [
        100.0,
        101.0,
        102.0,
    ]  # 100: the foot of the cone on flat ground; 103 is its tip
    for c in lines:
        assert c.closed
        r = np.hypot(c.points[:, 0] - 20, c.points[:, 1] - 20)
        assert r.mean() == pytest.approx(5 * (1 - (c.level - 100) / 3), abs=0.1)
    assert {c.major for c in lines} == {True, False}
    measure.contours_dxf(lines, tmp_path / "c.dxf")
    text = (tmp_path / "c.dxf").read_text()
    assert "CONTOUR_MAJOR" in text and "CONTOUR_MINOR" in text and text.rstrip().endswith("EOF")
    measure.contours_geojson(lines, tmp_path / "c.geojson", epsg=32630)
    assert "EPSG::32630" in (tmp_path / "c.geojson").read_text()


def test_nice_interval_and_simplify():
    assert measure.nice_interval(0, 37) == 2.0
    line = np.c_[np.linspace(0, 10, 101), np.zeros(101)]
    assert len(measure.simplify(line, 0.01)) == 2
