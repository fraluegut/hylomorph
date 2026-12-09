"""Alignment: lens models from the photos, pair preselection, and adding
photos to an existing alignment (on the bundled sample photos)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from hylomorph.core.chunk import Chunk
from hylomorph.core.image import ExifData, Image
from hylomorph.engines.colmap import sfm

SAMPLES = sorted(
    (Path(__file__).resolve().parents[1] / "src/hylomorph/resources/sample_photos").glob("*.JPG")
)


def _image(width=4000, height=3000, f35=None):
    return Image(
        id="x", path=Path("x.jpg"), width=width, height=height, exif=ExifData(focal_length_35mm=f35)
    )


def test_lens_model_from_the_photos():
    assert sfm.lens_model([_image(f35=24)] * 30) == "OPENCV"
    assert sfm.lens_model([_image(f35=24)] * 3) == "SIMPLE_RADIAL"
    assert sfm.lens_model([_image(f35=8)] * 30) == "OPENCV_FISHEYE"
    assert sfm.lens_model([_image(f35=8)] * 3) == "SIMPLE_RADIAL_FISHEYE"
    assert sfm.lens_model([_image(6000, 3000)] * 30) == "EQUIRECTANGULAR"
    assert sfm.lens_model([_image(f35=24)] * 30, "Fisheye") == "OPENCV_FISHEYE"
    assert sfm.lens_model([_image(f35=8)] * 30, "Standard") == "OPENCV"


def test_auto_uses_the_vocabulary_tree_for_big_sets(tmp_path: Path):
    chunk = Chunk(name="c")
    for k in range(sfm.AUTO_EXHAUSTIVE_LIMIT + 1):
        chunk.images[str(k)] = Image(id=str(k), path=Path(f"{k}.jpg"))
    assert sfm._choose_pairing(chunk, sfm.AlignmentSettings(), tmp_path / "db") == "Vocabulary tree"


@pytest.mark.skipif(
    not sfm.is_available() or len(SAMPLES) < 100, reason="needs pycolmap and the sample photos"
)
def test_add_photos_to_an_alignment(tmp_path: Path):
    chunk = Chunk(name="c")
    chunk.add_photos(SAMPLES[::3])
    settings = sfm.AlignmentSettings(accuracy="Medium", max_num_features=4096)
    staging = tmp_path / "staging"
    first = sfm.align_photos(chunk, tmp_path / "a1", staging, settings=settings)
    # GPU SIFT (pycolmap-cuda) aligns ~25 of the 37, the CPU build ~17:
    # enough either way for what this checks, the photos added after
    assert first.cameras_aligned >= 12
    before = {p.image_name: np.array(p.center) for p in first.camera_poses}

    added = [p for k, p in enumerate(SAMPLES) if k % 3 == 1]
    chunk.add_photos(added)
    messages: list[str] = []
    second = sfm.align_photos(
        chunk,
        tmp_path / "a2",
        staging,
        settings=settings,
        extend=tmp_path / "a1",
        progress=messages.append,
    )
    assert any(f"Adding {len(added)} photo(s)" in m for m in messages)
    assert second.cameras_aligned > first.cameras_aligned
    after = {p.image_name: np.array(p.center) for p in second.camera_poses}
    # the cameras already aligned are held where they were
    common = sorted(set(before) & set(after))
    spread = np.ptp(np.array([before[n] for n in common]), axis=0).max()
    moved = max(np.linalg.norm(before[n] - after[n]) for n in common)
    assert moved < 1e-6 * spread

    with pytest.raises(ValueError, match="No new photos"):
        sfm.align_photos(chunk, tmp_path / "a3", staging, settings=settings, extend=tmp_path / "a2")


@pytest.mark.skipif(
    not sfm.is_available() or len(SAMPLES) < 100, reason="needs pycolmap and the sample photos"
)
def test_a_fixed_lens_calibration_is_kept(tmp_path: Path):
    import pycolmap

    from hylomorph.reconstruction.lens_calibration import LensCalibration

    chunk = Chunk(name="c")
    chunk.add_photos(SAMPLES[::3])
    first = next(iter(chunk.images.values()))
    params = [1350.0, 1350.0, first.width / 2, first.height / 2, -0.02, 0.01, 0.0, 0.0]
    chunk.lens_calibrations.append(
        LensCalibration(
            first.width,
            first.height,
            params,
            0.2,
            12,
            first.exif.camera_make,
            first.exif.camera_model,
        ).to_json()
    )
    messages: list[str] = []
    result = sfm.align_photos(
        chunk,
        tmp_path / "a",
        tmp_path / "s",
        progress=messages.append,
        settings=sfm.AlignmentSettings(accuracy="Medium", max_num_features=4096),
    )
    assert any("chessboard calibration" in m for m in messages)
    cameras = pycolmap.Reconstruction(result.model_dir).cameras
    assert len(cameras) == 1
    camera = next(iter(cameras.values()))
    assert camera.model.name == "OPENCV"
    # scaled from the calibration's size (the EXIF's) to the photos' files
    scale = camera.width / first.width
    expected = [v * scale for v in params[:4]] + params[4:]
    assert np.allclose(list(camera.params), expected, rtol=1e-6, atol=1e-9)


@pytest.mark.skipif(
    not sfm.is_available() or len(SAMPLES) < 100, reason="needs pycolmap and the sample photos"
)
def test_the_alignment_is_shown_while_it_forms(tmp_path: Path):
    chunk = Chunk(name="c")
    chunk.add_photos(SAMPLES[::3])
    seen: list[sfm.LiveAlignment] = []
    result = sfm.align_photos(
        chunk,
        tmp_path / "a",
        tmp_path / "s",
        preview=seen.append,
        settings=sfm.AlignmentSettings(accuracy="Medium", max_num_features=4096),
    )
    assert len(seen) >= 2
    assert all(
        live.total == len(chunk.images) and len(live.poses) == live.registered for live in seen
    )
    assert all(len(live.cloud) > 0 for live in seen)
    # the model grows; leftover models far smaller than it are not shown
    biggest = 0
    for live in seen:
        assert live.registered >= 0.8 * biggest
        biggest = max(biggest, live.registered)
    assert seen[-1].registered <= result.cameras_aligned
    assert not (tmp_path / "a" / "snapshots").exists()


def test_viewport_draws_an_alignment_live_then_lets_it_go(qtbot):
    """Each preview replaces the points and cameras drawn; the view is
    reframed only when the model outgrows it; when the stage ends the
    chunk's own cloud comes back."""
    from hylomorph.core.chunk import ReconstructionStatus
    from hylomorph.ui.viewport import Viewport

    rng = np.random.default_rng(0)

    def live(scale: float, cameras: int) -> sfm.LiveAlignment:
        cloud = sfm.SparsePointCloud(
            xyz=rng.normal(size=(200, 3)) * scale, rgb=np.full((200, 3), 128, np.uint8)
        )
        poses = [
            sfm.CameraPose(
                f"{k}.jpg",
                (float(k) * scale / 10, 0.0, -scale),
                np.eye(3).tolist(),
                400,
                300,
                300.0,
            )
            for k in range(cameras)
        ]
        return sfm.LiveAlignment(cloud, poses, cameras, 20)

    view = Viewport()
    qtbot.addWidget(view)
    view.show_live_alignment(live(1, 3))  # no chunk shown yet: ignored
    assert view._live is None
    chunk = Chunk(name="c")
    chunk.add_photos(SAMPLES[:2] or [Path("a.jpg"), Path("b.jpg")])
    chunk.sparse_cloud_status = ReconstructionStatus.BUILT
    own = sfm.SparsePointCloud(xyz=rng.normal(size=(50, 3)), rgb=np.full((50, 3), 128, np.uint8))
    view.refresh(chunk, own, None, [])

    first = live(1, 3)
    view.show_live_alignment(first)
    assert (
        view._live == "alignment"
        and view._source_cloud is first.cloud
        and len(view._camera_poses) == 3
    )
    fits = view._live_fits
    view.show_live_alignment(live(1.2, 4))  # about as big: the view stays put
    assert view._live_fits == fits
    view.show_live_alignment(live(5, 8))  # outgrown: reframed
    assert view._live_fits == fits + 1

    view.end_live()
    assert view._live is None and view._source_cloud is own and view._camera_poses == []
    view.end_live()  # nothing live: no-op


@pytest.mark.skipif(
    not sfm.is_available() or len(SAMPLES) < 100, reason="needs pycolmap and the sample photos"
)
def test_an_alignment_of_the_same_photos_reuses_the_database(tmp_path: Path):
    """Quick then Precise on the same photos: the features and matches are
    made once; other key points mean new features."""
    chunk = Chunk(name="c")
    chunk.add_photos(SAMPLES[::3])
    staging = tmp_path / "staging"
    root = tmp_path / "sparse"
    quick = sfm.AlignmentSettings(accuracy="Medium", max_num_features=4096, mapper="Global")
    sfm.align_photos(chunk, root / "align_1", staging, settings=quick)

    messages: list[str] = []
    precise = sfm.AlignmentSettings(accuracy="Medium", max_num_features=4096)
    result = sfm.align_photos(
        chunk, root / "align_2", staging, settings=precise, progress=messages.append
    )
    assert any("Reusing the features and matches of align_1" in m for m in messages)
    assert not any(m.startswith("Extracting SIFT") for m in messages)
    assert result.cameras_aligned >= 8

    messages.clear()
    pairs = sfm.AlignmentSettings(
        accuracy="Medium", max_num_features=4096, pair_preselection="Sequential"
    )
    sfm.align_photos(chunk, root / "align_3", staging, settings=pairs, progress=messages.append)
    assert any("Reusing the features of align_" in m for m in messages)
    assert any(m.startswith("Matching each photo with the next") for m in messages)

    messages.clear()
    more = sfm.AlignmentSettings(accuracy="Medium", max_num_features=8192)
    sfm.align_photos(chunk, root / "align_4", staging, settings=more, progress=messages.append)
    assert not any("Reusing" in m for m in messages)
    assert any(m.startswith("Extracting SIFT") for m in messages)
