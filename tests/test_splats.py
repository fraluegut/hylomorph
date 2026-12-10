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


def test_spz_round_trip_within_its_quantisation(tmp_path):
    from hylomorph.reconstruction import splat_files

    rng = np.random.default_rng(1)
    n = 500
    quats = rng.normal(size=(n, 4)).astype(np.float32)
    quats /= np.linalg.norm(quats, axis=1, keepdims=True)
    original = splats.Splats(
        means=rng.uniform(-50, 50, (n, 3)).astype(np.float32),
        scales=rng.uniform(-6, 1, (n, 3)).astype(np.float32),
        quats=quats,
        opacities=rng.uniform(-4, 4, n).astype(np.float32),
        sh0=rng.uniform(-1.5, 1.5, (n, 1, 3)).astype(np.float32),
        shN=rng.uniform(-0.4, 0.4, (n, 15, 3)).astype(np.float32),
    )
    path = splats.export(splats.write_ply(original, tmp_path / "s.ply"), tmp_path / "s.spz")
    raw = splat_files.gzip.decompress(path.read_bytes())
    assert raw[:4] == b"NGSP" and raw[4] == 3 and raw[12] == 3  # version 3, degree 3
    assert path.stat().st_size < (tmp_path / "s.ply").stat().st_size / 3
    back = splat_files.read_spz(path)
    assert np.abs(back.means - original.means).max() <= 0.5 / 4096 + 1e-6
    assert np.abs(back.scales - original.scales).max() <= 1 / 32 + 1e-6
    assert np.abs(back.sh0 - original.sh0).max() <= 0.5 / (255 * 0.15) + 1e-6
    alpha = lambda o: 1 / (1 + np.exp(-o))
    assert np.abs(alpha(back.opacities) - alpha(original.opacities)).max() <= 0.5 / 255 + 1e-6
    # a quaternion and its negative are the same rotation
    dots = np.abs((back.quats * original.quats).sum(axis=1))
    assert dots.min() > 0.999
    assert np.abs(back.shN[:, :3] - original.shN[:, :3]).max() <= 4.5 / 128 + 1e-6
    assert np.abs(back.shN[:, 3:] - original.shN[:, 3:]).max() <= 8.5 / 128 + 1e-6


def test_lighter_ply_with_fewer_harmonics(tmp_path):
    source = splats.write_ply(_few(5, degree=3), tmp_path / "s.ply")
    light = splats.export(source, tmp_path / "light.ply", sh_degree=1)
    back = splats.read_ply(light)
    assert back.sh_degree == 1 and np.allclose(back.shN, splats.read_ply(source).shN[:, :3])
    assert light.stat().st_size < source.stat().st_size


def _wall_views(n_cams=3):
    import torch

    from hylomorph.reconstruction.splats import _Views

    viewmats = []
    for x in np.linspace(-0.4, 0.4, n_cams):
        m = np.eye(4)
        m[0, 3] = -x
        viewmats.append(m)
    K = [[120, 0, 80], [0, 120, 60], [0, 0, 1]]
    return _Views(
        images=[torch.full((120, 160, 3), 200, dtype=torch.uint8) for _ in viewmats],
        viewmats=torch.tensor(np.array(viewmats), dtype=torch.float32, device="cuda"),
        Ks=torch.tensor(np.array([K] * n_cams), dtype=torch.float32, device="cuda"),
        names=[str(i) for i in range(n_cams)],
        points=np.zeros((10, 3), np.float32),
        colours=np.zeros((10, 3), np.float32),
        scene_scale=1.0,
    )


def _scene() -> splats.Splats:
    """A wall of opaque Gaussians 3 units in front of the cameras, one
    hidden behind it, one faint, one huge, one far to the side."""
    xs, ys = np.meshgrid(np.linspace(-3, 3, 61), np.linspace(-2.2, 2.2, 45))
    wall = np.c_[xs.ravel(), ys.ravel(), np.full(xs.size, 3.0)]
    extra = np.array([[0, 0, 5.0], [0.2, 0.1, 2.0], [0, 0, 2.5], [40, 0, 3.0]])
    means = np.r_[wall, extra].astype(np.float32)
    n = len(means)
    scales = np.full((n, 3), np.log(0.08), np.float32)
    scales[-2] = np.log(3.0)  # huge
    opacities = np.full(n, 6.0, np.float32)
    opacities[-3] = -6.0  # faint
    colour = ((200 / 255 - 0.5) / splats.SH_C0) * np.ones((n, 1, 3), np.float32)
    return splats.Splats(
        means=means,
        scales=scales,
        quats=np.tile(np.array([1, 0, 0, 0], np.float32), (n, 1)),
        opacities=opacities,
        sh0=colour.astype(np.float32),
        shN=np.zeros((n, 0, 3), np.float32),
    )


@pytest.mark.skipif(not AVAILABLE, reason=WHY)
def test_hidden_and_unseen_gaussians_contribute_nothing():
    from hylomorph.reconstruction import splat_clean

    scene = _scene()
    weight = splat_clean.contribution(scene, _wall_views(), [0, 1, 2], lambda m: None)
    wall = weight[: len(scene) - 4]
    seen = np.median(wall[wall > 0])
    assert seen > 1
    assert weight[-4] < 1e-3 * seen  # behind the wall
    assert weight[-1] == 0  # outside every photo


@pytest.mark.skipif(not AVAILABLE, reason=WHY)
def test_cleaning_removes_floaters_and_keeps_the_picture(tmp_path, monkeypatch):
    from hylomorph.reconstruction import splat_clean

    scene = _scene()
    source = splats.write_ply(scene, tmp_path / "s.ply")
    monkeypatch.setattr(splats, "_prepare", lambda *a, **k: _wall_views())
    region = np.ones(len(scene), bool)
    region[-1] = False
    out = splat_clean.clean(
        source,
        tmp_path / "clean",
        tmp_path,
        tmp_path,
        splat_clean.CleanSettings(min_opacity=0.02, max_size=0.5, prune=0.001),
        region_mask=region,
    )
    assert out.removed["nearly transparent"] == 1 and out.removed["too large"] == 1
    assert out.removed["outside the region"] == 1
    assert out.removed["adding little to the photos"] >= 1  # the hidden one
    assert out.after == len(scene) - 4 - (out.removed["adding little to the photos"] - 1)
    assert out.bytes_after < out.bytes_before
    assert out.psnr_after > 40  # the picture is still the wall


def test_export_offers_spz_and_a_lighter_colour(qtbot, tmp_path, monkeypatch):
    from PySide6.QtWidgets import QFileDialog, QInputDialog

    from hylomorph.core.chunk import ReconstructionStatus
    from hylomorph.ui.main_window import MainWindow

    window = MainWindow()
    window.headless = True
    qtbot.addWidget(window)
    chunk = window.project.active_chunk
    chunk.splats_path = str(splats.write_ply(_few(4, degree=3), tmp_path / "s.ply"))
    chunk.splats_status = ReconstructionStatus.BUILT
    target = tmp_path / "out.spz"
    monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *a, **k: (str(target), ""))
    monkeypatch.setattr(
        QInputDialog, "getItem", lambda parent, t, label, items, *a: (items[2], True)
    )
    window._export_splats()
    from hylomorph.reconstruction import splat_files

    assert splat_files.read_spz(target).sh_degree == 1
