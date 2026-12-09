"""Standard exports: point clouds in map coordinates (LAS/LAZ with the
EPSG, PLY in double precision, XYZ) and 3D Tiles from a textured mesh."""

from __future__ import annotations

import json
import struct

import numpy as np
import pytest
from PIL import Image as PILImage

from hylomorph.core import georef
from hylomorph.reconstruction import standard_export as SE
from hylomorph.reconstruction.mapping import MapFrame


def _frame(epsg: int | None = 32630) -> MapFrame:
    return MapFrame(
        2.0 * np.eye(3), np.array([440000.0, 4474000.0, 650.0]), "m", epsg, "WGS 84 / UTM zone 30N"
    )


def _cloud(n: int = 2000):
    rng = np.random.default_rng(0)
    return (
        rng.uniform(-50, 50, (n, 3)),
        rng.integers(0, 256, (n, 3)).astype(np.uint8),
        np.tile([0, 0, 1.0], (n, 1)),
    )


@pytest.mark.parametrize("fmt", ["LAS", "LAZ"])
def test_las_keeps_map_coordinates_and_crs(tmp_path, fmt):
    import laspy

    xyz, rgb, _n = _cloud()
    frame = _frame()
    path = SE.export_points(xyz, rgb, None, frame, tmp_path / f"c{SE.SUFFIX[fmt]}", fmt)
    las = laspy.read(str(path))
    plane = frame.to_plane(xyz)
    assert len(las.points) == len(xyz)
    assert np.abs(np.c_[las.x, las.y, las.z] - plane).max() < 0.001
    assert (np.asarray(las.red) // 257 == rgb[:, 0]).all()
    keys = las.header.vlrs.get("GeoKeyDirectoryVlr")[0]
    assert any(k.id == 3072 and k.value_offset == 32630 for k in keys.geo_keys)
    assert path.with_suffix(".prj").read_text().startswith('PROJCS["WGS_1984_UTM_Zone_30N"')


def test_ply_double_and_xyz(tmp_path):
    xyz, rgb, normals = _cloud(100)
    frame = _frame()
    ply = SE.export_points(xyz, rgb, normals, frame, tmp_path / "c.ply", "PLY")
    raw = ply.read_bytes()
    body = raw[raw.index(b"end_header\n") + len(b"end_header\n") :]
    rec = np.dtype(
        [
            ("x", "<f8"),
            ("y", "<f8"),
            ("z", "<f8"),
            ("nx", "<f4"),
            ("ny", "<f4"),
            ("nz", "<f4"),
            ("r", "u1"),
            ("g", "u1"),
            ("b", "u1"),
        ]
    )
    data = np.frombuffer(body, dtype=rec)
    assert np.allclose(np.c_[data["x"], data["y"], data["z"]], frame.to_plane(xyz), atol=1e-6)
    assert np.allclose(data["nz"], 1.0)
    txt = (
        SE.export_points(xyz, rgb, None, frame, tmp_path / "c.xyz", "XYZ").read_text().splitlines()
    )
    assert txt[0].startswith("//") and len(txt) == 101


def _textured_grid(folder, n: int = 60):
    """A gently curved n x n grid, textured with a gradient."""
    g = np.linspace(0, 100, n)
    x, y = np.meshgrid(g, g)
    vertices = np.c_[x.ravel(), y.ravel(), 2 * np.sin(x.ravel() / 20)]
    faces = []
    for r in range(n - 1):
        for c in range(n - 1):
            a = r * n + c
            faces += [[a, a + 1, a + n], [a + 1, a + n + 1, a + n]]
    faces = np.array(faces, dtype=np.int32)
    uv_v = np.c_[x.ravel() / 100, y.ravel() / 100]
    np.savez(
        folder / "viewport.npz",
        vertices=vertices.astype(np.float32),
        faces=faces,
        uvs=uv_v[faces].astype(np.float32),
    )
    tex = np.zeros((64, 64, 3), dtype=np.uint8)
    tex[..., 0] = np.linspace(0, 255, 64)[None, :]
    PILImage.fromarray(tex).save(folder / "texture.png")
    return len(faces)


def _read_glb(path):
    raw = path.read_bytes()
    magic, version, total = struct.unpack("<III", raw[:12])
    assert magic == 0x46546C67 and version == 2 and total == len(raw)
    length, kind = struct.unpack("<II", raw[12:20])
    assert kind == 0x4E4F534A
    return json.loads(raw[20 : 20 + length])


def test_3d_tiles_tree_georeferenced(tmp_path):
    src = tmp_path / "tex"
    src.mkdir()
    faces = _textured_grid(src)
    out = SE.export_tiles(src, _frame(), None, tmp_path / "tiles", leaf_faces=1500)
    assert out.georeferenced and out.tiles > 4 and out.depth >= 1
    tileset = json.loads((tmp_path / "tiles" / "tileset.json").read_text())
    root = tileset["root"]
    assert tileset["asset"]["version"] == "1.1" and root["refine"] == "REPLACE"
    # Root transform: ECEF of the site (Madrid area), east axis horizontal.
    t = np.array(root["transform"]).reshape(4, 4).T
    lat, lon, _h = georef.ecef_to_geodetic(t[None, :3, 3])[0]
    assert 40 < lat < 41 and -4.5 < lon < -3
    leaves, total = [], 0

    def walk(tile):
        nonlocal total
        if "children" in tile:
            assert tile["geometricError"] > 0
            for child in tile["children"]:
                walk(child)
        else:
            leaves.append(tile)
            gltf = _read_glb(tmp_path / "tiles" / tile["content"]["uri"])
            assert gltf["images"][0]["uri"] == "texture.jpg"
            total += gltf["accessors"][gltf["meshes"][0]["primitives"][0]["indices"]]["count"] // 3

    walk(root)
    assert total == faces  # every face in exactly one leaf
    assert (tmp_path / "tiles" / "tiles" / "texture.jpg").is_file()


def test_3d_tiles_local_has_no_transform(tmp_path):
    src = tmp_path / "tex"
    src.mkdir()
    _textured_grid(src, 10)
    SE.export_tiles(src, _frame(None), None, tmp_path / "t")
    root = json.loads((tmp_path / "t" / "tileset.json").read_text())["root"]
    assert "transform" not in root and "content" in root
