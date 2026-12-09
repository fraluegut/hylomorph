"""Refine Mesh: a model off the true surface moves back to where the
photos agree (a textured plane seen by three pinhole cameras)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from hylomorph.reconstruction import refine_mesh as RM

SIZE, FOCAL = 400, 500.0


class _Pinhole:
    def mean_focal_length(self) -> float:
        return FOCAL

    def img_from_cam(self, pc: np.ndarray) -> np.ndarray:
        return FOCAL * pc[:, :2] / pc[:, 2:3] + SIZE / 2


def _texture(x, y):
    """A random-looking but smooth pattern on the plane z = 0."""
    return 128 + 60 * np.sin(13 * x + 3 * np.sin(7 * y)) * np.cos(11 * y + 2 * np.cos(5 * x))


class _FakeViews(RM._Views):
    def __init__(self, centres):
        self.names, self.images, self.cams, self.Rt = [], [], [], []
        self.centres = np.array(centres, float)
        for k, c in enumerate(self.centres):
            # looking down at the origin
            z = -c / np.linalg.norm(c)
            x = np.cross([0, 1.0, 0], z)
            x /= np.linalg.norm(x)
            y = np.cross(z, x)
            R = np.array([x, y, z])
            self.Rt.append(np.c_[R, -R @ c])
            # render: ray through each pixel to the plane z = 0
            u, v = np.meshgrid(np.arange(SIZE) + 0.5, np.arange(SIZE) + 0.5)
            d = np.stack([(u - SIZE / 2) / FOCAL, (v - SIZE / 2) / FOCAL, np.ones_like(u)], -1) @ R
            t = -c[2] / d[..., 2]
            hit = c + t[..., None] * d
            self.images.append(_texture(hit[..., 0], hit[..., 1]).astype(np.float32))
            self.cams.append(_Pinhole())
            self.names.append(f"v{k}")


def test_refine_pulls_the_model_onto_the_photographed_surface(tmp_path: Path):
    o3d = pytest.importorskip("open3d")
    views = _FakeViews([[0, 0, 3.0], [0.6, 0, 2.9], [-0.6, 0.2, 2.9], [0, -0.6, 2.9]])
    grid = 60
    xs = np.linspace(-0.8, 0.8, grid)
    gx, gy = np.meshgrid(xs, xs)
    verts = np.c_[gx.ravel(), gy.ravel(), np.full(gx.size, 0.03)]  # 3 cm above the true plane
    tris = []
    for i in range(grid - 1):
        for j in range(grid - 1):
            a = i * grid + j
            tris += [[a, a + 1, a + grid], [a + 1, a + grid + 1, a + grid]]
    mesh = o3d.geometry.TriangleMesh(
        o3d.utility.Vector3dVector(verts), o3d.utility.Vector3iVector(np.array(tris))
    )
    path = tmp_path / "m.ply"
    o3d.io.write_triangle_mesh(str(path), mesh)
    result = RM.refine(
        path,
        tmp_path,
        tmp_path,
        tmp_path / "r.ply",
        RM.RefineSettings(rounds=3, search=2.0),
        views=views,
    )
    out = np.asarray(o3d.io.read_triangle_mesh(str(tmp_path / "r.ply")).vertices)
    inner = np.abs(out[:, :2]).max(axis=1) < 0.6
    assert np.median(np.abs(out[inner, 2])) < 0.008  # was 0.03
    assert result.mean_ncc_after > result.mean_ncc_before
