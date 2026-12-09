from pathlib import Path

from PIL import Image as PILImage

from hylomorph.core import photo_sets, storage
from hylomorph.core.history import History
from hylomorph.core.project import Project
from hylomorph.engines.colmap import mvs


def test_history_undo_redo_and_new_branch() -> None:
    history = History()
    history.reset("start", {"v": 0})
    history.commit("a", {"v": 1})
    history.commit("b", {"v": 2})
    assert history.undo_label == "b"
    assert history.undo() == {"v": 1}
    assert history.redo() == {"v": 2}
    history.undo()
    history.commit("c", {"v": 3})  # a new change drops the redo branch
    assert not history.can_redo
    assert [label for label, _, _ in history.entries()] == ["start", "a", "c"]


def test_history_survives_save_and_reopen(tmp_path: Path) -> None:
    project = Project.new("p")
    project.save_as(tmp_path / "p.hyl")
    project.active_chunk.up_axis = "-Y"
    project.commit("Define Ground Plane")
    project.save()
    reopened = Project.open(tmp_path / "p.hyl")
    assert reopened.history.undo_label == "Define Ground Plane"
    reopened.restore(reopened.history.undo())
    assert reopened.active_chunk.up_axis == "+Z"


def test_unreferenced_keeps_what_any_state_uses(tmp_path: Path) -> None:
    used = tmp_path / "sparse/c1/align_1/dense_low_1"
    unused = tmp_path / "sparse/c1/align_1/dense_medium_2"
    old_alignment = tmp_path / "sparse/c1/align_0"
    for folder in (used, unused, old_alignment):
        folder.mkdir(parents=True)
    states = [{"chunks": {"c1": {"dense_cloud_path": str(used / "fused.ply")}}}]
    assert set(storage.unreferenced(tmp_path, states)) == {unused, old_alignment}


def test_photo_copy_keeps_exif_and_originals(tmp_path: Path) -> None:
    source = tmp_path / "photos"
    source.mkdir()
    exif = PILImage.Exif()
    exif[0x010F] = "TestMake"  # Make
    for i in range(2):
        PILImage.new("RGB", (800, 600), (i * 90, 120, 200)).save(
            source / f"p{i}.jpg", quality=100, exif=exif
        )
    project = Project.new("p")
    chunk = project.active_chunk
    chunk.add_photos(sorted(source.glob("*.jpg")))
    before = {p: p.read_bytes() for p in source.glob("*.jpg")}
    photo_set = photo_sets.create_photo_set(chunk, tmp_path / "sets", max_size=400)
    assert {p: p.read_bytes() for p in source.glob("*.jpg")} == before
    copies = sorted(Path(photo_set.directory).glob("*.jpg"))
    assert len(copies) == 2
    with PILImage.open(copies[0]) as copy:
        assert max(copy.size) == 400
        assert copy.getexif().get(0x010F) == "TestMake"


def test_dense_estimate_scales_with_preset() -> None:
    high = mvs.estimate_seconds(mvs.QUALITY_PRESETS["High"], 100, 6000, 4000, 0.04)
    medium = mvs.estimate_seconds(mvs.QUALITY_PRESETS["Medium"], 100, 6000, 4000, 0.04)
    assert high > 3 * medium > 0


def test_gps_fit_recovers_scale_and_rejects_bad_gps():
    import numpy as np

    from hylomorph.core import georef

    rng = np.random.default_rng(4)
    enu = np.c_[rng.uniform(-80, 80, (60, 2)), rng.uniform(40, 60, 60)]  # a drone flight, metres
    angle = 0.7
    rot = np.array(
        [[np.cos(angle), -np.sin(angle), 0], [np.sin(angle), np.cos(angle), 0], [0, 0, 1]]
    )
    model = (enu - [5, 3, 1]) @ rot / 12.5  # unknown frame, 1 unit = 12.5 m
    noisy = enu + rng.normal(0, 0.8, enu.shape)
    noisy[:4] += 60  # four photos with broken GPS
    fit = georef.fit_gps(model, noisy)
    assert fit is not None
    assert abs(fit.scale - 12.5) / 12.5 < 0.01
    assert fit.used <= 56 and fit.rms < 1.5


def test_enu_of_points_100m_apart():
    import numpy as np

    from hylomorph.core import georef

    lat = np.array([37.0, 37.0 + 100 / 111_000])
    enu = georef.to_enu(lat, np.array([-6.0, -6.0]), np.array([0.0, 0.0]))
    assert abs(np.linalg.norm(enu[1] - enu[0]) - 100) < 1.0


def test_paths_of_every_system_count_as_references() -> None:
    found: set[str] = set()
    storage._paths_in(
        {
            "a": "C:\\Users\\ana\\p_data\\dense_1",
            "b": ["/home/ana/x", "D:/fotos"],
            "c": "\\\\server\\share\\y",
            "d": "relative/name",
            "e": "Medium",
        },
        found,
    )
    assert len(found) == 4
