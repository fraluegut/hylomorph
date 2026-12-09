"""Blender export: face labels, box UVs and a valid GLB."""

from __future__ import annotations

import json
import struct

import numpy as np
import pytest

from hylomorph.reconstruction import export
from hylomorph.reconstruction import materials as M


def _grid_mesh(n: int = 10):
    ys, xs = np.mgrid[0 : n + 1, 0 : n + 1]
    vertices = np.c_[xs.reshape(-1), ys.reshape(-1), np.zeros((n + 1) ** 2)].astype(np.float64)
    faces = []
    for y in range(n):
        for x in range(n):
            a = y * (n + 1) + x
            faces += [[a, a + 1, a + n + 2], [a, a + n + 2, a + n + 1]]
    return vertices, np.array(faces)


def test_smoothing_fixes_isolated_faces_and_fills_unknown():
    _, faces = _grid_mesh()
    labels = np.zeros(len(faces), dtype=np.int64)
    labels[50] = 1
    labels[120] = M.UNKNOWN
    out = export.smooth_face_labels(faces, labels, 2)
    assert out[50] == 0 and out[120] == 0


def test_box_uvs_scale_and_split():
    vertices, faces = _grid_mesh(4)
    new_faces, source, uvs = export.box_uvs(vertices, faces, tile=2.0)
    assert new_faces.shape == faces.shape
    assert np.allclose(uvs[:, 0], vertices[source, 0] / 2.0)  # floor: u = x / tile
    # A vertical face shared with the floor gets its own copies of the vertices.
    wall_v = np.array([[0, 0, 0], [1, 0, 0], [1, 0, 1.0]])
    v2 = np.vstack([vertices, wall_v])
    f2 = np.vstack([faces, [len(vertices), len(vertices) + 1, len(vertices) + 2]])
    _, source2, _ = export.box_uvs(v2, f2, 1.0)
    assert len(source2) == len(source) + 3


def _read_glb(path):
    data = path.read_bytes()
    magic, version, total = struct.unpack("<III", data[:12])
    assert magic == 0x46546C67 and version == 2 and total == len(data)
    json_len, json_type = struct.unpack("<II", data[12:20])
    assert json_type == 0x4E4F534A and json_len % 4 == 0
    gltf = json.loads(data[20 : 20 + json_len])
    bin_len, bin_type = struct.unpack("<II", data[20 + json_len : 28 + json_len])
    assert bin_type == 0x004E4942 and bin_len == gltf["buffers"][0]["byteLength"]
    return gltf


def test_export_writes_valid_glb(tmp_path):
    o3d = pytest.importorskip("open3d")
    vertices, faces = _grid_mesh()
    mesh = o3d.geometry.TriangleMesh(
        o3d.utility.Vector3dVector(vertices), o3d.utility.Vector3iVector(faces)
    )
    mesh_path = tmp_path / "m.ply"
    o3d.io.write_triangle_mesh(str(mesh_path), mesh)
    centres = (vertices[faces].mean(axis=1)).astype(np.float32)
    n = len(centres)
    sites = M.SiteFeatures(
        centres,
        np.zeros((n, 4), np.float16),
        np.ones(n, np.float32),
        np.zeros(n, np.int32),
        np.zeros((n, 2), np.float32),
        np.ones(n, np.float32),
        0.5,
        ["a"],
    )
    label = (centres[:, 0] > 5).astype(np.int16)
    mmap = M.MaterialMap(
        [M.Material.of_kind("plaster"), M.Material.of_kind("metal")],
        label,
        np.ones(n, np.float16),
        np.full(n, -1, np.int16),
    )
    result = export.export_model(
        mesh_path, sites, mmap, None, tmp_path / "out", (np.eye(3), np.zeros(3)), 2.0
    )
    gltf = _read_glb(result.glb)
    assert [m["name"] for m in gltf["materials"]] == ["Plaster", "Metal"]
    assert sum(f for _, f in result.materials) == len(faces)
    pos = gltf["accessors"][gltf["meshes"][0]["primitives"][0]["attributes"]["POSITION"]]
    assert pos["max"][0] <= 20.0 + 1e-6 and pos["max"][1] == 0.0  # metres, and y-up (flat floor)
    assert (tmp_path / "out" / "blender_setup.py").is_file()
