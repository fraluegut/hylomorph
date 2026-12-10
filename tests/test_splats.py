"""Gaussian splats: PLY round trip, .splat export, rendering from a known
camera, a short training run, and the viewport's fly mode."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from hylomorph.reconstruction import splats

AVAILABLE, WHY = splats.is_available()
SAMPLES = sorted(
    (Path(__file__).resolve().parents[1] / "src/hylomorph/resources/sample_photos").glob("*.JPG")
)


def _few(n=3, degree=1) -> splats.Splats:
    rng = np.random.default_rng(0)
    k = (degree + 1) ** 2 - 1
    return splats.Splats(
        means=rng.normal(size=(n, 3)).astype(np.float32),
        scales=np.log(np.full((n, 3), 0.2, np.float32)),
        quats=np.tile(np.array([1, 0, 0, 0], np.float32), (n, 1)),
        opacities=np.full(n, 4.0, np.float32),
        sh0=rng.normal(size=(n, 1, 3)).astype(np.float32),
        shN=rng.normal(size=(n, k, 3)).astype(np.float32),
    )


def test_ply_round_trip_and_splat_export(tmp_path):
    original = _few(5, degree=3)
    path = splats.write_ply(original, tmp_path / "s.ply")
    back = splats.read_ply(path)
    for name in ("means", "scales", "quats", "opacities", "sh0", "shN"):
        assert np.allclose(getattr(back, name), getattr(original, name)), name
    assert back.sh_degree == 3 and len(back) == 5
    web = splats.export(path, tmp_path / "s.splat")
    assert web.stat().st_size == 5 * 32
    assert splats.export(path, tmp_path / "copy.ply").read_bytes() == path.read_bytes()
    (tmp_path / "bad.ply").write_bytes(b"ply\nformat ascii 1.0\nend_header\n")
    with pytest.raises(ValueError):
        splats.read_ply(tmp_path / "bad.ply")


@pytest.mark.skipif(not AVAILABLE, reason=WHY)
def test_renders_a_gaussian_where_the_camera_sees_it(tmp_path):
    one = splats.Splats(
        means=np.array([[0.5, -0.25, 4.0]], np.float32),  # right of centre, above it (y down)
        scales=np.log(np.full((1, 3), 0.15, np.float32)),
        quats=np.array([[1, 0, 0, 0]], np.float32),
        opacities=np.array([8.0], np.float32),
        sh0=((np.array([[[1.0, 0.0, 0.0]]]) - 0.5) / splats.SH_C0).astype(np.float32),
        shN=np.zeros((1, 0, 3), np.float32),
    )
    renderer = splats.SplatRenderer(splats.write_ply(one, tmp_path / "one.ply"))
    image = renderer.render(np.eye(4), 200, 200, 160, 120, 320, 240, background=(0, 0, 0))
    u, v = 160 + 200 * 0.5 / 4, 120 + 200 * -0.25 / 4
    assert image[int(v), int(u), 0] > 200 and image[int(v), int(u), 2] < 40
    assert image[5, 5].max() < 10  # background far from it


@pytest.mark.skipif(not AVAILABLE or len(SAMPLES) < 100, reason=WHY or "needs the sample photos")
def test_short_training_on_aligned_photos(tmp_path, monkeypatch):
    from hylomorph.core.chunk import Chunk
    from hylomorph.engines.colmap import sfm

    chunk = Chunk(name="c")
    chunk.add_photos(SAMPLES[::3])
    result = sfm.align_photos(
        chunk,
        tmp_path / "a",
        tmp_path / "s",
        settings=sfm.AlignmentSettings(accuracy="Medium", max_num_features=4096),
    )
    assert result.model_dir is not None
    chunk.sparse_model_dir, chunk.alignment_image_dir = str(result.model_dir), str(result.image_dir)
    messages: list[str] = []
    live: list[splats.LiveSplats] = []
    monkeypatch.setattr(splats, "PREVIEW_EVERY", 0.0)
    out = splats.train_chunk(
        chunk,
        tmp_path / "splats",
        splats.SplatSettings(iterations=600, max_gaussians=60_000, max_image_size=400),
        progress=messages.append,
        preview=live.append,
    )
    assert out.ply_path.exists() and out.gaussian_count > 100
    assert out.psnr > 12
    assert any("600/600 iterations" in m for m in messages)
    assert len(splats.read_ply(out.ply_path)) == out.gaussian_count
    # the training was drawn as it went: from a photo's camera, the last
    # picture looks like the scene, not like the background
    assert len(live) == 600 and [p.step for p in live[:2]] == [1, 2]
    assert live[-1].count == out.gaussian_count
    import pycolmap

    del live[:-1]
    image = next(iter(pycolmap.Reconstruction(str(chunk.sparse_model_dir)).images.values()))
    viewmat = np.eye(4)
    viewmat[:3] = image.cam_from_world().matrix()
    picture = live[0].render(viewmat, 300, 300, 200, 150, 400, 300, background=(0, 0, 0))
    assert picture.shape == (300, 400, 3) and (picture.max(axis=2) > 20).mean() > 0.5


def test_fly_mode_moves_and_turns(qtbot):
    from PySide6.QtCore import QEvent, Qt
    from PySide6.QtGui import QKeyEvent

    from hylomorph.ui.viewport import Viewport

    view = Viewport()
    qtbot.addWidget(view)
    view._spread = 10.0
    view.set_fly_mode(True)
    start = view.gl_view.opts["center"]
    start = np.array([start.x(), start.y(), start.z()])
    _eye, forward, _right = view._camera_vectors()
    view._fly_event(
        QEvent.Type.KeyPress,
        QKeyEvent(QEvent.Type.KeyPress, Qt.Key.Key_W, Qt.KeyboardModifier.NoModifier),
    )
    view._fly_last = 0.0
    view._fly_step()
    moved = view.gl_view.opts["center"]
    moved = np.array([moved.x(), moved.y(), moved.z()]) - start
    assert np.dot(moved, forward) > 0 and np.linalg.norm(np.cross(moved, forward)) < 1e-6
    eye_before, _f, _r = view._camera_vectors()
    view._fly_turn(30, 0)
    eye_after, forward_after, _r = view._camera_vectors()
    assert np.allclose(eye_before, eye_after, atol=1e-6)  # looks around, does not orbit
    assert not np.allclose(forward, forward_after)
    view._fly_event(
        QEvent.Type.KeyPress,
        QKeyEvent(QEvent.Type.KeyPress, Qt.Key.Key_Escape, Qt.KeyboardModifier.NoModifier),
    )
    assert not view.fly_mode


def test_viewport_draws_a_training_live_then_lets_it_go(qtbot):
    """Each preview replaces the picture's splats (one item, newest
    renderer); when the stage ends the chunk is shown as before."""
    from hylomorph.core.chunk import Chunk, ReconstructionStatus
    from hylomorph.engines.colmap.sfm import SparsePointCloud
    from hylomorph.ui.viewport import Viewport

    class Fake:
        def __init__(self, step):
            self.step, self.count, self.sh_degree = step, 10, 0

        def render(self, viewmat, fx, fy, cx, cy, width, height, background=(0, 0, 0)):
            return np.zeros((height, width, 3), np.uint8)

    view = Viewport()
    qtbot.addWidget(view)
    view.show_live_splats(Fake(1))  # nothing shown yet: ignored
    assert view._splat_item is None
    chunk = Chunk(name="c")
    chunk.add_photos(SAMPLES[:2] or [Path("a.jpg"), Path("b.jpg")])
    chunk.sparse_cloud_status = ReconstructionStatus.BUILT
    cloud = SparsePointCloud(
        xyz=np.random.default_rng(0).normal(size=(50, 3)), rgb=np.full((50, 3), 128, np.uint8)
    )
    view.refresh(chunk, cloud, None, [])
    view.show_live_splats(Fake(1))
    item = view._splat_item
    view.show_live_splats(Fake(2))
    assert view._splat_item is item and item.renderer.step == 2 and view._splat_path == view.LIVE
    assert view._splats_active
    view.end_live()
    assert view._splat_item is None and view._splat_path is None and not view._splats_active
    view.end_live()  # nothing live: no-op


@pytest.mark.skipif(not AVAILABLE, reason=WHY)
def test_2dgs_disc_depth_and_normal_where_it_is():
    """A disc facing the camera 4 units away: its median depth is 4 and
    its normal points back at the camera."""
    import torch

    def t(a):
        return torch.tensor(np.asarray(a, np.float32), device="cuda")

    disc = {
        "means": t([[0.0, 0.0, 4.0]]),
        "scales": t(np.log([[0.5, 0.5, 1e-6]])),
        "quats": t([[1, 0, 0, 0]]),
        "opacities": t([8.0]),
        "sh0": t([[[1.0, 1.0, 1.0]]]),
        "shN": torch.zeros(1, 0, 3, device="cuda"),
    }
    K = t([[100, 0, 50], [0, 100, 50], [0, 0, 1]])
    out, _info = splats._render_2dgs(disc, t(np.eye(4)), K, 100, 100, 0, distortion=False)
    assert float(out["alpha"][50, 50, 0]) > 0.9
    assert abs(float(out["median"][50, 50, 0]) - 4.0) < 0.05
    assert abs(float(out["normals"][50, 50, 2])) > 0.95


def test_surface_voxel_and_blocks_follow_the_scene():
    assert splats._auto_voxel(5.12) == pytest.approx(0.01)
    rng = np.random.default_rng(0)
    wall = np.c_[rng.uniform(0, 4, 5000), rng.uniform(0, 2, 5000), np.zeros(5000)]
    voxel = 0.02
    blocks = splats._surface_blocks(np.r_[wall, [[500.0, 500.0, 500.0]]], voxel)
    side = voxel * (splats.SURFACE_BLOCK - 1)
    corners = np.array(blocks)
    # every point of the wall is inside a block; the stray far point made none
    for p in wall[::250]:
        assert np.any(np.all((corners <= p) & (p < corners + side), axis=1))
    assert np.abs(corners).max() < 10


@pytest.mark.skipif(not AVAILABLE, reason=WHY)
def test_2dgs_surface_of_a_wall_of_discs(tmp_path):
    """Discs tiling a wall, seen by a few cameras: the fused surface is a
    flat sheet where the wall is."""
    import torch

    from hylomorph.reconstruction.splats import _Views

    xs, ys = np.meshgrid(np.linspace(-1, 1, 41), np.linspace(-0.6, 0.6, 25))
    n = xs.size
    means = np.c_[xs.ravel(), ys.ravel(), np.full(n, 3.0)].astype(np.float32)

    def t(a):
        return torch.tensor(np.asarray(a, np.float32), device="cuda")

    wall = {
        "means": t(means),
        "scales": t(np.log(np.tile([0.05, 0.05, 1e-6], (n, 1)))),
        "quats": t(np.tile([1, 0, 0, 0], (n, 1))),
        "opacities": t(np.full(n, 8.0)),
        "sh0": t(np.zeros((n, 1, 3))),
        "shN": torch.zeros(n, 0, 3, device="cuda"),
    }
    viewmats = []
    for x in (-0.4, 0.0, 0.4):
        m = np.eye(4)
        m[0, 3] = -x  # camera at (x, 0, 0) looking down +z
        viewmats.append(m)
    K = [[120, 0, 80], [0, 120, 60], [0, 0, 1]]
    views = _Views(
        images=[torch.full((120, 160, 3), 128, dtype=torch.uint8) for _ in viewmats],
        viewmats=t(viewmats),
        Ks=t([K] * 3),
        names=["a", "b", "c"],
        points=means,
        colours=np.full((n, 3), 0.5, np.float32),
        scene_scale=1.0,
    )
    path, faces = splats.fuse_surface(wall, views, tmp_path / "s.ply", 0.02, lambda m: None)
    assert faces > 1000
    import open3d as o3d

    z = np.asarray(o3d.io.read_triangle_mesh(str(path)).vertices)[:, 2]
    assert np.percentile(np.abs(z - 3.0), 95) < 0.03


def test_the_splat_surface_becomes_the_model(qtbot, tmp_path):
    import open3d as o3d

    from hylomorph.core.chunk import ReconstructionStatus
    from hylomorph.ui.main_window import MainWindow

    window = MainWindow()
    window.headless = True
    qtbot.addWidget(window)
    window.project.save_as(tmp_path / "p.hyl")
    chunk = window.project.active_chunk
    window._refresh_all()
    assert not window.act_splat_surface.isEnabled()
    surface = tmp_path / "splat_surface.ply"
    o3d.io.write_triangle_mesh(str(surface), o3d.geometry.TriangleMesh.create_box())
    chunk.splat_surface_path = str(surface)
    chunk.texture_status, chunk.texture_dir = ReconstructionStatus.BUILT, str(tmp_path)
    window._refresh_all()
    assert window.act_splat_surface.isEnabled()
    window.act_splat_surface.trigger()
    assert chunk.mesh_path == str(surface) and chunk.mesh_face_count == 12
    assert chunk.mesh_status == ReconstructionStatus.BUILT
    assert chunk.texture_status == ReconstructionStatus.NOT_BUILT and chunk.texture_dir is None
