"""Maps: GeoTIFF writing, DEM gridding and hole filling, map frames."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from hylomorph.core import georef
from hylomorph.reconstruction import mapping as MP


def _frame(units: str = "m", epsg: int | None = None) -> MP.MapFrame:
    return MP.MapFrame(np.eye(3), np.zeros(3), units, epsg)


def test_geotiff_carries_georeference(tmp_path: Path):
    tifffile = pytest.importorskip("tifffile")
    z = np.arange(600 * 700, dtype=np.float32).reshape(600, 700)
    MP.write_georeferenced(
        tmp_path / "a.tif",
        MP._tiles(z),
        z.shape,
        np.float32,
        440000.0,
        4475000.0,
        0.5,
        32630,
        MP.NODATA,
    )
    with tifffile.TiffFile(tmp_path / "a.tif") as tif:
        page = tif.pages[0]
        assert np.array_equal(page.asarray(), z)
        assert page.tags["ModelPixelScaleTag"].value[:2] == (0.5, 0.5)
        assert page.tags["ModelTiepointTag"].value[3:5] == (440000.0, 4475000.0)
        assert 32630 in page.tags["GeoKeyDirectoryTag"].value
        assert page.tags["GDAL_NODATA"].value == "-32767"
    tfw = (tmp_path / "a.tfw").read_text().split()
    assert float(tfw[0]) == 0.5 and float(tfw[3]) == -0.5 and float(tfw[4]) == 440000.25
    assert "UTM_Zone_30N" in (tmp_path / "a.prj").read_text()


def test_dem_of_a_slope_with_a_hole(tmp_path: Path):
    rng = np.random.default_rng(0)
    xy = rng.uniform(0, 20, (200_000, 2))
    hole = np.hypot(xy[:, 0] - 10, xy[:, 1] - 10) < 1.0
    xy = xy[~hole]
    xyz = np.c_[xy, 0.1 * xy[:, 0] + 0.05 * xy[:, 1]]
    stray = np.array(
        [[60.0, 60.0, 5.0], [61.0, 60.0, 5.0]]
    )  # far-out noise: no effect on the bounds
    settings = MP.DemSettings(interpolation="Disabled", resolution=0.25)
    result = MP.build_dem(np.r_[xyz, stray], None, _frame(), tmp_path / "d1", settings)
    z, info = MP.load_dem(result.out_dir)
    assert info.width == pytest.approx(80, abs=2) and info.height == pytest.approx(80, abs=2)
    _xmin, _ymin, xmax, ymax = info.bounds
    assert xmax < 25 and ymax < 25
    centre = MP.height_at(z, info, 10.0, 10.0)
    assert centre is None  # the hole stays a hole
    assert MP.height_at(z, info, 5.0, 15.0) == pytest.approx(0.1 * 5 + 0.05 * 15, abs=0.03)

    settings.interpolation = "Enabled"
    z2, info2 = MP.load_dem(MP.build_dem(xyz, None, _frame(), tmp_path / "d2", settings).out_dir)
    filled = MP.height_at(z2, info2, 10.0, 10.0)
    assert filled == pytest.approx(1.5, abs=0.05)  # filled from around, on the slope

    sampler = MP.DemSampler(z2, info2)
    got = sampler(np.array([4.0, 100.0]), np.array([6.0, 100.0]))
    assert got[0] == pytest.approx(0.7, abs=0.03) and got[1] == MP.NODATA


def test_automatic_resolution_follows_mean_density(tmp_path: Path):
    rng = np.random.default_rng(1)
    sparse = rng.uniform(0, 100, (10_000, 2))  # 1 point per m^2
    dense = rng.uniform(40, 41, (40_000, 2))  # a small, very dense patch
    xy = np.r_[sparse, dense]
    (_b, spacing) = MP._dense_bounds(xy)
    # The patch barely moves the area-mean spacing (a median of
    # nearest-neighbour distances would be ~0.01 here).
    assert 0.7 < spacing < 1.1


def test_local_frame_without_gps_uses_view_and_scale():
    class Chunk:
        def __init__(self) -> None:
            self.metres_per_unit = 2.0
            self.images: dict = {}
            self.photo_sets: dict = {}
            self.alignment_photo_set = None

    rotation = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    frame = MP.map_frame(Chunk(), None, (rotation, np.array([1.0, 0.0, 0.0])))
    assert frame.epsg is None and frame.units == "m"
    assert np.allclose(frame.to_plane(np.array([[1.0, 0.0, 0.0]])), [[2.0, 2.0, 0.0]])
    assert np.allclose(frame.to_cloud(frame.to_plane(np.eye(3))), np.eye(3))
    back = MP.MapFrame.from_json(frame.to_json())
    assert np.allclose(back.linear, frame.linear)


def test_utm_round_trip_through_the_geo_frame():
    frame = georef.GeoFrame.from_gps(
        np.array([40.40, 40.41]), np.array([-3.70, -3.69]), np.array([650.0, 660.0])
    )
    enu = np.array([[0.0, 0.0, 0.0], [100.0, 50.0, 10.0]])
    geo = frame.to_geodetic(enu)
    again = frame.to_enu(geo[:, 0], geo[:, 1], geo[:, 2])
    assert np.allclose(again, enu, atol=1e-3)
    zone, north = georef.utm_zone(geo[0, 0], geo[0, 1])
    utm = georef.geodetic_to_utm(geo[:, 0], geo[:, 1], zone, north)
    assert zone == 30 and north
    # 100 m east, 50 m north on the ground: about the same on the map
    # (UTM scale ~0.9996 plus grid convergence of under a degree here).
    assert np.hypot(*(utm[1] - utm[0])) == pytest.approx(np.hypot(100, 50), rel=2e-3)


def test_plane_surface_sits_on_the_ground_under_the_cameras(tmp_path: Path):
    rng = np.random.default_rng(2)
    ground = np.c_[rng.uniform(-50, 50, (5000, 2)), rng.normal(0, 0.05, 5000)]
    roofs = np.c_[rng.uniform(-5, 5, (3000, 2)), np.full(3000, 6.0)]  # a building: above the ground
    horizon = np.c_[
        rng.uniform(400, 900, (4000, 2)), rng.normal(0, 1, 4000)
    ]  # seen by oblique photos
    cams = np.c_[rng.uniform(-20, 20, (30, 2)), np.full(30, 30.0)]
    result = MP.plane_surface(np.r_[ground, roofs, horizon], _frame(), tmp_path / "p", cams)
    z, info = MP.load_dem(result.out_dir)
    assert abs(info.zmin) < 0.1 and (z == info.zmin).all()  # the ground, not the roofs
    xmin, _ymin, xmax, ymax = info.bounds
    assert xmax < 200 and ymax < 200  # not out to the horizon
    assert xmin <= -49 and xmax >= 49  # but the whole flown area
