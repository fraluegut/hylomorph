"""Photo enhancement: classic steps, tiling, settings checks, a photo set
from the samples, consistency against an alignment, texturing from
upscaled photos, the benchmark's measures and the dialog."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from hylomorph.reconstruction import enhance
from hylomorph.reconstruction import enhance_benchmark as bench

SAMPLES = sorted(
    (Path(__file__).resolve().parents[1] / "src/hylomorph/resources/sample_photos").glob("*.JPG")
)

try:
    import torch
except ImportError:  # pragma: no cover
    torch = None


def test_equalize_brings_the_mean_to_the_target():
    rng = np.random.default_rng(0)
    image = rng.uniform(0.1, 0.5, (32, 32, 3)).astype(np.float32)
    mean = enhance._linear(image).reshape(-1, 3).mean(0)
    target = mean * np.array([1.5, 1.0, 0.8])
    out = enhance.equalize(image, mean, target)
    assert np.allclose(enhance._linear(out).reshape(-1, 3).mean(0), target, rtol=0.02)
    # gains limited to x0.5-x2
    capped = enhance.equalize(image, mean, mean * 10)
    assert np.allclose(enhance._linear(capped).reshape(-1, 3).mean(0), mean * 2, rtol=0.05)


def test_low_light_only_lifts_dark_photos():
    pytest.importorskip("cv2")
    dark = np.tile(np.linspace(0.02, 0.2, 64, dtype=np.float32)[None, :, None], (64, 1, 3))
    bright = dark + 0.6
    assert enhance.lift_low_light(dark).mean() > dark.mean() + 0.02
    assert enhance.lift_low_light(bright) is bright


def test_settings_problems():
    assert enhance.EnhanceSettings().problems() == []
    risky = enhance.EnhanceSettings(super_resolution="Real-ESRGAN ×2")
    assert any("invents detail" in p for p in risky.problems())
    assert (
        enhance.EnhanceSettings(branch="visual", super_resolution="Real-ESRGAN ×2").problems() == []
    )
    assert (
        enhance.EnhanceSettings(super_resolution="Real-ESRGAN ×2", allow_risky=True).problems()
        == []
    )
    assert any(
        "not a denoise model" in p
        for p in enhance.EnhanceSettings(denoise="Real-ESRGAN ×2").problems()
    )
    assert "choose at least one step" in enhance.EnhanceSettings(illumination=False).problems()
    assert all(
        m.licence and m.url.startswith("https://github.com/") for m in enhance.MODELS.values()
    )


class _Fake:
    """A model descriptor: nearest-neighbour upscale by `scale`."""

    def __init__(self, scale: int, multiple: int = 1) -> None:
        self.scale = scale
        self.device = torch.device("cpu")
        self.dtype = torch.float32
        self.size_requirements = type("S", (), {"multiple_of": multiple})()

    def __call__(self, x):
        return x.repeat_interleave(self.scale, 2).repeat_interleave(self.scale, 3)


@pytest.mark.skipif(torch is None, reason="needs PyTorch")
@pytest.mark.parametrize(("scale", "multiple"), [(1, 1), (2, 8), (4, 1)])
def test_tiles_join_without_seams(scale, multiple):
    image = np.random.default_rng(1).uniform(0, 1, (700, 1100, 3)).astype(np.float32)
    out = enhance.run_tiled(_Fake(scale, multiple), image)
    assert out.shape == (700 * scale, 1100 * scale, 3)
    assert np.allclose(out, image.repeat(scale, 0).repeat(scale, 1), atol=1e-6)


@pytest.mark.skipif(torch is None, reason="needs PyTorch")
def test_restormer_loads_the_official_weights_strictly():
    from hylomorph.reconstruction.restormer import Restormer, RestormerModel

    cached = enhance.cache_dir() / Path(enhance.MODELS["Restormer (real noise)"].url).name
    if not cached.exists():
        # The architecture alone: a state dict of its own loads strictly.
        net = Restormer(dim=8, num_blocks=(1, 1, 1, 1), num_refinement_blocks=1)
        Restormer(dim=8, num_blocks=(1, 1, 1, 1), num_refinement_blocks=1).load_state_dict(
            net.state_dict()
        )
        x = torch.rand(1, 3, 32, 32)
        assert net(x).shape == x.shape
        pytest.skip("weights not downloaded")
    model = RestormerModel(cached, "cpu")
    yy, xx = torch.meshgrid(torch.linspace(0, 1, 64), torch.linspace(0, 1, 64), indexing="ij")
    clean = torch.stack([0.2 + 0.6 * xx, 0.3 + 0.4 * yy, 0.5 + 0.2 * xx * yy])[None]
    noisy = (
        clean + 0.06 * torch.randn(clean.shape, generator=torch.Generator().manual_seed(0))
    ).clamp(0, 1)
    with torch.inference_mode():
        out = model(noisy)
    assert out.shape == noisy.shape
    # The right architecture with the right weights removes most of the noise.
    assert (out - clean).abs().mean() < 0.5 * (noisy - clean).abs().mean()


@pytest.mark.skipif(len(SAMPLES) < 4, reason="needs the sample photos")
def test_enhance_chunk_makes_a_photo_set_with_exif(tmp_path):
    from PIL import Image

    from hylomorph.core.chunk import Chunk

    chunk = Chunk(name="c")
    chunk.add_photos(SAMPLES[:4])
    messages: list[str] = []
    settings = enhance.EnhanceSettings(illumination=True, low_light=True, work_size=400)
    result = enhance.enhance_chunk(chunk, tmp_path, settings, messages.append)
    photo_set = result.photo_set
    assert photo_set.kind == "enhanced" and photo_set.branch == "geometric"
    assert photo_set.operations == ["illumination", "low light"]
    assert len(photo_set.files) == 4 and photo_set.total_bytes > 0
    first = Path(photo_set.directory) / next(iter(photo_set.files.values()))
    with Image.open(first) as image, Image.open(SAMPLES[0]) as original:
        assert max(image.size) == 400
        assert image.info.get("exif") == original.info.get("exif")
    report = json.loads(result.report_path.read_text())
    assert report["photos"] == 4 and report["steps"] == ["illumination", "low light"]
    assert not list(tmp_path.glob("*.part"))
    with pytest.raises(ValueError, match="invents detail"):
        enhance.enhance_chunk(
            chunk, tmp_path, enhance.EnhanceSettings(super_resolution="Real-ESRGAN ×2")
        )


@pytest.fixture(scope="module")
def aligned(tmp_path_factory):
    pytest.importorskip("cv2")
    from hylomorph.core.chunk import Chunk
    from hylomorph.engines.colmap import sfm

    if len(SAMPLES) < 100 or not sfm.is_available():
        pytest.skip("needs the sample photos and pycolmap")
    root = tmp_path_factory.mktemp("aligned")
    chunk = Chunk(name="c")
    chunk.add_photos(SAMPLES[::3])
    result = sfm.align_photos(
        chunk,
        root / "a",
        root / "s",
        settings=sfm.AlignmentSettings(accuracy="Medium", max_num_features=4096),
    )
    assert result.model_dir is not None
    chunk.sparse_model_dir, chunk.alignment_image_dir = str(result.model_dir), str(result.image_dir)
    return chunk, result, root


def test_consistency_of_the_photos_with_themselves(aligned):
    _chunk, result, _root = aligned
    checked = enhance.consistency(result.model_dir, result.image_dir, result.image_dir, pairs=4)
    summary = checked.summary()
    assert 1 <= summary["pairs"] <= 4  # COLMAP may register fewer photos on some runs
    assert summary["agreeing_original"] == summary["agreeing_enhanced"] > 20
    assert summary["share_original"] > 0.5
    assert "about the same" in enhance.describe(summary)


def test_texture_sources_scale_the_cameras_for_bigger_photos(aligned):
    import pycolmap
    from PIL import Image

    _chunk, result, root = aligned
    big = root / "big"
    big.mkdir()
    model = pycolmap.Reconstruction(str(result.model_dir))
    for image in list(model.images.values())[:3]:
        with Image.open(Path(result.image_dir) / image.name) as photo:
            photo.resize((photo.width * 2, photo.height * 2)).save(big / image.name)
    assert enhance.scale_of(big, result.model_dir) == pytest.approx(2.0, abs=0.01)
    model_dir, image_dir, views = enhance.texture_sources(result.model_dir, big, root / "tex")
    assert image_dir == big and views == root / "tex" / "texture_views"
    scaled = pycolmap.Reconstruction(str(model_dir))
    for camera_id, camera in model.cameras.items():
        assert scaled.cameras[camera_id].width == 2 * camera.width
        assert scaled.cameras[camera_id].calibration_matrix()[0, 0] == pytest.approx(
            2 * camera.calibration_matrix()[0, 0]
        )
    assert (
        enhance.texture_sources(result.model_dir, Path(result.image_dir), root / "same")[0]
        == result.model_dir
    )


def test_cloud_distances_and_camera_fit():
    rng = np.random.default_rng(0)
    reference = rng.uniform(0, 1, (5000, 3))
    same = bench.cloud_distances(reference, reference, 0.005)
    assert same["chamfer"] == 0 and same["completeness"] == 1 and same["accuracy"] == 1
    half = bench.cloud_distances(reference[reference[:, 0] < 0.5], reference, 0.005)
    assert half["accuracy"] == 1 and 0.4 < half["completeness"] < 0.6
    noisy = bench.cloud_distances(
        reference + rng.normal(0, 0.01, reference.shape), reference, 0.005
    )
    assert 0.005 < noisy["rmse"] < 0.02
    centres = {str(k): p for k, p in enumerate(rng.uniform(-1, 1, (10, 3)))}
    angle = 0.3
    r = np.array([[np.cos(angle), -np.sin(angle), 0], [np.sin(angle), np.cos(angle), 0], [0, 0, 1]])
    moved = {k: 3 * r @ p + np.array([1, 2, 3]) for k, p in centres.items()}
    (s, _rot, _t), fit = bench.fit_to(moved, centres)
    assert fit < 1e-9 and s == pytest.approx(1 / 3)
    with pytest.raises(ValueError, match="in common"):
        bench.fit_to({"x": np.zeros(3)}, centres)


def test_enhance_dialog_blocks_risky_geometry(qtbot):
    from PySide6.QtWidgets import QDialogButtonBox

    from hylomorph.core.chunk import Chunk
    from hylomorph.ui.enhance_dialog import EnhanceDialog

    chunk = Chunk(name="c")
    if SAMPLES:
        chunk.add_photos(SAMPLES[:2])
    dialog = EnhanceDialog(chunk)
    qtbot.addWidget(dialog)
    ok = dialog.buttons.button(QDialogButtonBox.StandardButton.Ok)
    assert ok.isEnabled() and dialog.settings().branch == "geometric"
    sr = dialog.combos["super_resolution"]
    sr.setCurrentIndex(sr.findData("Real-ESRGAN ×2"))
    assert not ok.isEnabled() and "invents detail" in dialog.problems.text()
    for button in dialog.branch_group.buttons():
        if button.property("branch") == "visual":
            button.setChecked(True)
    assert ok.isEnabled() and dialog.settings().super_resolution == "Real-ESRGAN ×2"
    assert not dialog.check.isEnabled()  # not aligned
