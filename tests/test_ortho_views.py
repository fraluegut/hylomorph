"""Orthomosaics from any view: view frames, the front surface of a cloud,
region clipping, output formats, estimates, the materials layer."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image as PILImage

from hylomorph.core import batch
from hylomorph.reconstruction import mapping as MP
from hylomorph.reconstruction import materials as MAT


def _frame(epsg: int | None = None) -> MP.MapFrame:
    return MP.MapFrame(
        np.eye(3), np.zeros(3), "m", epsg, "WGS 84 / UTM zone 30N" if epsg else "Local"
    )


def _walls(rng) -> np.ndarray:
    """A box seen from the front: front wall at y = 0, back wall at y = 5."""
    xz = rng.uniform(0, 10, (60_000, 2))
    front = np.c_[xz[:, 0], np.zeros(len(xz)), xz[:, 1]]
    back = np.c_[xz[:, 0], np.full(len(xz), 5.0), xz[:, 1]]
    return np.r_[front, back]


def test_view_axes_follow_the_viewport_views():
    # viewer along (cos e cos a, cos e sin a, sin e): Front from -Y, Right from +X
    assert np.allclose(MP.view_axes(*MP.VIEWS["Top"]), np.eye(3))
    front = MP.view_axes(*MP.VIEWS["Front"])
    assert np.allclose(front, [[1, 0, 0], [0, 0, 1], [0, -1, 0]])
    assert np.allclose(MP.view_axes(*MP.VIEWS["Right"])[2], [1, 0, 0])
    for elevation, azimuth in MP.VIEWS.values():
        assert np.linalg.det(MP.view_axes(elevation, azimuth)) == pytest.approx(1.0)

    base = _frame(32630)
    assert MP.view_frame(base, np.eye(3)) is base  # a top view keeps the map and its CRS
    vf = MP.view_frame(base, front, "Front view")
    assert vf.epsg is None and "UTM" in vf.crs_name
    # x stays, the height goes up the image, depth grows towards the viewer (-y)
    assert np.allclose(vf.to_plane(np.array([[2.0, -3.0, 7.0]])), [[2.0, 7.0, 3.0]])
    # a scaled, rotated base: the camera's cloud directions become orthonormal rows
    scaled = MP.MapFrame(2.0 * np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1.0]]), np.zeros(3), "m")
    rows = MP.rows_in_frame(scaled, np.array([[0, -1, 0], [0, 0, 1.0], [-1, 0, 0]]))
    assert np.allclose(rows, front)


def test_front_surface_of_a_cloud_is_the_nearest_wall(tmp_path: Path):
    rng = np.random.default_rng(0)
    vf = MP.view_frame(_frame(), MP.view_axes(*MP.VIEWS["Front"]))
    mean = MP.build_dem(_walls(rng), None, vf, tmp_path / "mean", MP.DemSettings(resolution=0.25))
    front = MP.build_dem(
        _walls(rng),
        None,
        vf,
        tmp_path / "front",
        MP.DemSettings(resolution=0.25, aggregate="Front"),
    )
    z_mean, _ = MP.load_dem(mean.out_dir)
    z_front, info = MP.load_dem(front.out_dir)
    # depth = -y: the front wall is at 0, the back one at -5
    assert np.median(z_mean[z_mean != MP.NODATA]) == pytest.approx(-2.5, abs=0.3)
    assert np.median(z_front[z_front != MP.NODATA]) == pytest.approx(0.0, abs=0.05)
    assert info.width == pytest.approx(40, abs=2) and info.height == pytest.approx(40, abs=2)

    # the region box keeps the left half only
    corners = np.array(
        [
            [(0 if k & 1 == 0 else 5), (-1 if k & 2 == 0 else 6), (-1 if k & 4 == 0 else 11)]
            for k in range(8)
        ],
        dtype=float,
    )
    assert MP.inside_box(corners, np.array([[2.0, 0, 5], [7.0, 0, 5]])).tolist() == [True, False]
    half = MP.build_dem(
        _walls(rng), None, vf, tmp_path / "half", MP.DemSettings(resolution=0.25), region=corners
    )
    assert half.info.bounds[2] <= 5.5


def test_formats_and_georeference(tmp_path: Path):
    tifffile = pytest.importorskip("tifffile")
    rgba = np.zeros((300, 520, 4), np.uint8)
    rgba[:, :260] = (200, 100, 50, 255)
    tiles = lambda: MP._tiles(rgba)
    MP.write_image(tmp_path / "a.png", tiles(), rgba.shape, "PNG", 100.0, 50.0, 0.1, 32630, True)
    MP.write_image(
        tmp_path / "a.jpg", tiles(), rgba.shape, "JPEG", 100.0, 50.0, 0.1, None, True, 80
    )
    MP.write_image(
        tmp_path / "plain.tif", tiles(), rgba.shape, "TIFF", 100.0, 50.0, 0.1, 32630, False
    )
    png = np.asarray(PILImage.open(tmp_path / "a.png"))
    assert png.shape == (300, 520, 4) and (png == rgba).all()
    jpg = np.asarray(PILImage.open(tmp_path / "a.jpg"))
    assert jpg.shape == (300, 520, 3) and jpg[10, 400].min() > 240  # no data turns white
    assert (
        (tmp_path / "a.pgw").is_file()
        and (tmp_path / "a.prj").is_file()
        and (tmp_path / "a.jgw").is_file()
    )
    assert float((tmp_path / "a.jgw").read_text().split()[4]) == pytest.approx(100.05)
    assert not (tmp_path / "plain.tfw").exists()
    with tifffile.TiffFile(tmp_path / "plain.tif") as tif:
        assert "GeoKeyDirectoryTag" not in tif.pages[0].tags
    with pytest.raises(ValueError):
        MP.write_image(tmp_path / "x.jpg", iter(()), (10, 70_000, 4), "JPEG", 0, 0, 1, None, False)


def test_estimate_size_quality_and_photos():
    rng = np.random.default_rng(1)
    front = _walls(rng)[:60_000]  # the front wall, 10 x 10 m
    # cameras 10 m in front (y = -10), focal 1000 px: 1 cm on the wall
    looking_y = np.array(
        [[1.0, 0, 0], [0, 0, -1], [0, 1, 0]]
    ).T  # columns: camera x = +X, y (down) = -Z, z = +Y
    cams = [
        MP.EstimateCamera(np.array([x, -10.0, 5.0]), looking_y, 2000, 2000, 1000.0)
        for x in (2, 5, 8)
    ]
    settings = MP.OrthoSettings(surface="Dense cloud", view="Front")
    e = MP.estimate_orthomosaic(front, _frame(), cams, settings, surface_points=len(front))
    assert e.photos == 3 and e.photo_pixel == pytest.approx(0.01, rel=0.05)
    # slant views are a bit over 1 cm: the next round size up, as the build picks it
    assert e.resolution == pytest.approx(0.02) and e.quality.startswith("High")
    assert e.width == pytest.approx(500, rel=0.05) and e.coverage > 0.9
    fine = MP.estimate_orthomosaic(
        front,
        _frame(),
        cams,
        MP.OrthoSettings(surface="Dense cloud", view="Front", resolution=0.01),
    )
    assert fine.quality.startswith("Full detail") and fine.bytes > 3 * e.bytes
    jpeg = MP.estimate_orthomosaic(
        front, _frame(), cams, MP.OrthoSettings(surface="Dense cloud", view="Front", format="JPEG")
    )
    assert jpeg.bytes < e.bytes / 3
    coarse = MP.estimate_orthomosaic(
        front, _frame(), cams, MP.OrthoSettings(surface="Dense cloud", view="Front", resolution=0.1)
    )
    assert (
        coarse.quality.startswith("Low")
        and coarse.bytes < e.bytes / 20
        and coarse.seconds < e.seconds
    )
    back = MP.estimate_orthomosaic(
        front, _frame(), cams, MP.OrthoSettings(surface="Dense cloud", view="Back")
    )
    assert back.photos == 0 and "No photo" in back.note


def test_batch_keeps_the_camera_view_and_hides_it():
    axes = MP.view_axes(30.0, -60.0).tolist()
    job = batch.BatchJob("Build Orthomosaic", {"view": "Front", "view_axes": axes, "format": "PNG"})
    settings = job.settings()
    assert settings.view_axes == axes and settings.format == "PNG"
    assert np.allclose(settings.rows(), MP.view_axes(30.0, -60.0))
    assert "View axes" not in job.summary() and "View: Front" in job.summary()
    assert "view_axes" not in batch.BatchJob("Build Orthomosaic", {}).values


def test_materials_layer_and_export(tmp_path: Path):
    rng = np.random.default_rng(3)
    ground = np.c_[rng.uniform(0, 20, (50_000, 2)), np.zeros(50_000)]
    dem = MP.build_dem(
        ground, None, _frame(32630), tmp_path / "o" / "surface", MP.DemSettings(resolution=0.5)
    )
    info = MP.OrthoInfo(
        40,
        40,
        0.5,
        dem.info.x0,
        dem.info.y0,
        3,
        1.0,
        "Mosaic",
        _frame(32630).to_json(),
        name="Orthomosaic Top view",
        file="orthomosaic.png",
        format="PNG",
    )
    out = tmp_path / "o"
    PILImage.fromarray(np.full((40, 40, 4), 255, np.uint8)).save(out / "orthomosaic.png")
    MP.write_world_file(out / "orthomosaic.png", ".pgw", info.x0, info.y0, 0.5, 32630)
    (out / "ortho.json").write_text(json.dumps({**info.__dict__, "old_key": 1}))
    centres = np.array(
        [[x, y, 0.0] for x in np.arange(0.5, 20, 1.0) for y in np.arange(0.5, 20, 1.0)], np.float32
    )
    n = len(centres)
    sites = MAT.SiteFeatures(
        centres,
        np.zeros((n, 1), np.float16),
        np.ones(n, np.float32),
        np.zeros(n, np.int32),
        np.zeros((n, 2), np.float32),
        np.ones(n, np.float32),
        1.0,
        [],
    )
    label = np.where(centres[:, 0] < 10, 0, 1).astype(np.int16)
    mat_map = MAT.MaterialMap(
        [MAT.Material.of_kind("grass"), MAT.Material.of_kind("asphalt")],
        label,
        np.ones(n, np.float16),
        np.full(n, -1, np.int16),
    )
    path = MP.material_layer(out / "surface", MP.OrthoResult(out, info), sites, mat_map)
    layer = pytest.importorskip("tifffile").imread(path)
    assert layer[20, 5] == 0 and layer[20, 35] == 1
    legend = json.loads((out / "materials.json").read_text())["legend"]
    assert [m["value"] for m in legend] == [0, 1] and legend[0]["share"] == pytest.approx(
        0.5, abs=0.05
    )
    loaded = MP.load_ortho_info(out)  # unknown keys of other versions are ignored
    assert loaded.materials_file == "materials.tif"

    written = MP.export_orthomosaic(out, tmp_path / "export", "site")
    names = {p.name for p in written}
    assert {
        "site.png",
        "site.pgw",
        "site.prj",
        "site_materials.tif",
        "site_materials.json",
    } <= names
