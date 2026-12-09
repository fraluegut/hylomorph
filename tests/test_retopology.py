"""Clean Model: flat areas collapse, relief is kept, creases come out sharp."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from hylomorph.reconstruction import retopology as R


def _grid(n: int, size: float = 1.0, height=None):
    ys, xs = np.mgrid[0:n, 0:n] * (size / (n - 1))
    z = np.zeros_like(xs) if height is None else height(xs, ys)
    vertices = np.c_[xs.reshape(-1), ys.reshape(-1), z.reshape(-1)]
    idx = np.arange(n * n).reshape(n, n)
    a, b, c, d = (
        idx[:-1, :-1].ravel(),
        idx[:-1, 1:].ravel(),
        idx[1:, :-1].ravel(),
        idx[1:, 1:].ravel(),
    )
    return vertices, np.r_[np.c_[a, b, d], np.c_[a, d, c]]


def test_flat_square_collapses_to_two_triangles():
    vertices, faces = _grid(60)
    out_v, out_f, _, origin = R.simplify(vertices, faces, np.full(len(vertices), 1e-3))
    assert len(out_f) == 2
    # The corners survive, exactly where they were.
    corners = {(0.0, 0.0), (0.0, 1.0), (1.0, 0.0), (1.0, 1.0)}
    assert {tuple(np.round(p[:2], 6)) for p in out_v} == corners
    assert origin.min() >= 0 and origin.max() < len(vertices)


def test_bump_keeps_its_triangles_and_stays_within_tolerance():
    bump = lambda x, y: 0.05 * np.exp(-((x - 0.5) ** 2 + (y - 0.5) ** 2) / (2 * 0.06**2))
    vertices, faces = _grid(80, height=bump)
    tol = 0.002
    out_v, out_f, _, _ = R.simplify(
        vertices, faces, np.full(len(vertices), tol), strict=np.ones(len(vertices), bool)
    )
    assert len(out_f) < len(faces) / 10
    near = np.hypot(out_v[:, 0] - 0.5, out_v[:, 1] - 0.5) < 0.2
    assert near.sum() > 0.6 * len(out_v)  # the vertices went to the bump
    # Every original vertex is close to the simplified surface.
    import open3d as o3d

    mesh = o3d.t.geometry.TriangleMesh(
        o3d.core.Tensor(out_v.astype(np.float32)), o3d.core.Tensor(out_f.astype(np.int32))
    )
    scene = o3d.t.geometry.RaycastingScene()
    scene.add_triangles(mesh)
    distance = scene.compute_distance(o3d.core.Tensor(vertices.astype(np.float32))).numpy()
    assert distance.max() < 2.5 * tol


def test_edge_flip_turns_two_needles_into_fat_triangles():
    # A flat rhombus split along its long diagonal: flipping to the short
    # one gives far better triangles.
    vertices = np.array([[-1.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.1, 0.0], [0.0, -0.1, 0.0]])
    faces = np.array([[0, 1, 2], [1, 0, 3]])
    before = R._quality(vertices[faces[:, 0]], vertices[faces[:, 1]], vertices[faces[:, 2]]).min()
    flipped, count = R._flip_edges(vertices, faces, np.full(len(vertices), 1.0))
    assert count == 1
    assert sorted(map(sorted, flipped.tolist())) == [[0, 2, 3], [1, 2, 3]]
    after = R._quality(
        vertices[flipped[:, 0]], vertices[flipped[:, 1]], vertices[flipped[:, 2]]
    ).min()
    assert after > before
    # Same orientation as before (normals still +z).
    n = np.cross(
        vertices[flipped[:, 1]] - vertices[flipped[:, 0]],
        vertices[flipped[:, 2]] - vertices[flipped[:, 0]],
    )
    assert (n[:, 2] > 0).all()


def _scene(rng: np.random.Generator, step: float = 0.02, noise: float = 0.002):
    """A wall (y = 0) with a 4 cm deep chip, on flat ground (z = 0)."""
    from hylomorph.engines.colmap.sfm import SparsePointCloud

    x, z = np.meshgrid(np.arange(0, 2, step), np.arange(0, 1.5, step))
    x = x.ravel() + rng.uniform(0, step, x.size)
    z = z.ravel() + rng.uniform(0, step, x.size)
    r = np.hypot(x - 1.0, z - 0.8)
    y = np.where(r < 0.2, 0.04 * (1 - (r / 0.2) ** 2), 0.0) + rng.normal(0, noise, x.size)
    wall = np.c_[x, y, z]
    gx, gy = np.meshgrid(np.arange(0, 2, step), np.arange(-1.5, 0, step))
    gx = gx.ravel() + rng.uniform(0, step, gx.size)
    gy = gy.ravel() + rng.uniform(0, step, gx.size)
    ground = np.c_[gx, gy, rng.normal(0, noise, gx.size)]
    xyz = np.r_[wall, ground]
    normals = np.r_[
        np.tile([0.0, -1.0, 0.0], (len(wall), 1)), np.tile([0.0, 0.0, 1.0], (len(ground), 1))
    ]
    return SparsePointCloud(xyz, np.full((len(xyz), 3), 140, np.uint8), normals)


def test_clean_model_flattens_the_wall_and_keeps_the_chip(tmp_path: Path):
    pytest.importorskip("open3d")
    cloud = _scene(np.random.default_rng(1))
    result = R.clean_model(
        cloud, tmp_path / "clean.ply", R.CleanSettings(), np.array([0.0, 0.0, 1.0])
    )
    assert result.planes == 2
    assert result.relief_patches >= 1
    assert result.faces_after < result.faces_before / 15

    import open3d as o3d

    mesh = o3d.io.read_triangle_mesh(str(result.mesh_path))
    v = np.asarray(mesh.vertices)
    classes = np.load(result.classes_path)["classes"]
    assert len(classes) == len(v)
    # Flat wall vertices lie on the plane; the chip keeps its depth. The
    # meshing is not bit-identical across platforms: a vertex at the edge
    # of the wall may sit a little off it, so the 95th percentile is
    # held tight and the worst only to the noise.
    wall = (classes == R.FLAT) & (np.abs(v[:, 1]) < 0.02) & (v[:, 2] > 0.1)
    off = np.abs(v[wall, 1])
    assert wall.sum() > 3 and np.percentile(off, 95) < 0.002 and off.max() < 0.005
    chip = np.hypot(v[:, 0] - 1.0, v[:, 2] - 0.8) < 0.12
    assert chip.sum() >= 10 and v[chip, 1].max() > 0.025
    # The crease between wall and ground is snapped onto the planes' line.
    edge = classes == R.EDGE
    assert edge.sum() >= 2 and np.abs(v[edge, 1]).max() < 0.004 and np.abs(v[edge, 2]).max() < 0.004


def test_curved_blob_is_not_taken_for_a_plane():
    from hylomorph.reconstruction import segmentation as seg

    rng = np.random.default_rng(0)
    theta = rng.uniform(0, 2 * np.pi, 5000)
    phi = np.arccos(rng.uniform(0, 1, 5000))
    dome = np.c_[np.sin(phi) * np.cos(theta), np.sin(phi) * np.sin(theta), np.cos(phi)] * 0.5
    flat = np.c_[rng.uniform(-2, 2, (5000, 2)), rng.normal(0, 0.002, 5000)]
    xyz = np.r_[dome, flat]
    labels = np.r_[np.zeros(5000, np.int32), np.ones(5000, np.int32)]
    surfaces = [
        seg.Surface(0, "top", np.array([0.0, 0.0, 1.0]), 0.0, area=0.8),
        seg.Surface(1, "ground", np.array([0.0, 0.0, 1.0]), 0.0, area=16.0),
    ]
    planes = R.fit_planes(xyz, seg.Segmentation(labels, surfaces, 0.01))
    assert list(planes) == [1]
    assert planes[1].sigma == pytest.approx(0.002, rel=0.3)
