"""Delaunay meshing on lines of sight: a cube seen from all round comes
out closed with its own area; ground seen from above comes out as an
open sheet (Poisson would close it into a slab)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from hylomorph.reconstruction import delaunay as DL


def _cube(rng, n_per_face=6000):
    pts, normals = [], []
    for axis in range(3):
        for sign in (-1, 1):
            p = rng.uniform(-1, 1, (n_per_face, 3))
            p[:, axis] = sign
            pts.append(p)
            nrm = np.zeros((n_per_face, 3))
            nrm[:, axis] = sign
            normals.append(nrm)
    return np.vstack(pts), np.vstack(normals)


def _visibility(pts, normals, cameras):
    """Cameras in front of each point's surface see it."""
    facing = np.einsum("pk,pck->pc", normals, cameras[None, :, :] - pts[:, None, :]) > 0.2
    return [np.flatnonzero(row) for row in facing]


def test_cube_comes_out_closed():
    pytest.importorskip("open3d")
    rng = np.random.default_rng(0)
    pts, normals = _cube(rng)
    pts += rng.normal(0, 0.003, pts.shape)
    t = np.linspace(0, 2 * np.pi, 24, endpoint=False)
    cameras = np.vstack(
        [np.c_[4 * np.cos(t), 4 * np.sin(t), h * np.ones_like(t)] for h in (-2.5, 0, 2.5)]
    )
    cameras = np.vstack([cameras, [[0, 0, 5], [0, 0, -5]]])
    mesh = DL.visibility_surface(pts, None, _visibility(pts, normals, cameras), cameras)
    assert mesh.get_surface_area() == pytest.approx(24.0, rel=0.08)
    v = np.asarray(mesh.vertices)
    assert np.abs(np.abs(v).max(axis=1) - 1).max() < 0.05  # on the cube's faces
    assert mesh.is_edge_manifold()


def test_ground_seen_from_above_stays_open():
    pytest.importorskip("open3d")
    rng = np.random.default_rng(1)
    xy = rng.uniform(-5, 5, (40000, 2))
    pts = np.c_[xy, 0.05 * np.sin(xy[:, 0]) + rng.normal(0, 0.003, len(xy))]
    normals = np.tile([0.0, 0.0, 1.0], (len(pts), 1))
    gx, gy = np.meshgrid(np.linspace(-5, 5, 6), np.linspace(-5, 5, 6))
    cameras = np.c_[gx.ravel(), gy.ravel(), np.full(gx.size, 6.0)]
    mesh = DL.visibility_surface(pts, None, _visibility(pts, normals, cameras), cameras)
    # one sheet of about 10 x 10, not a closed slab (twice that and the sides)
    assert mesh.get_surface_area() == pytest.approx(100.0, rel=0.1)


def test_visibility_file_round_trip(tmp_path: Path):
    vis = [np.array([0, 3]), np.array([], int), np.array([7])]
    data = [np.uint64(len(vis)).tobytes()]
    for v in vis:
        data.append(np.uint32(len(v)).tobytes() + v.astype(np.uint32).tobytes())
    (tmp_path / "fused.ply.vis").write_bytes(b"".join(data))
    back = DL.read_visibility(tmp_path / "fused.ply.vis")
    assert [b.tolist() for b in back] == [[0, 3], [], [7]]
