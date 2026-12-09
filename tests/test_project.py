from pathlib import Path

import pytest
from PySide6.QtGui import QColor, QImage

from hylomorph.core.exceptions import ImageImportError, ProjectError
from hylomorph.core.image import AlignmentStatus
from hylomorph.core.project import DATA_SUBDIRS, Project


@pytest.fixture
def sample_photos(tmp_path: Path) -> list[Path]:
    paths = []
    for i in range(3):
        path = tmp_path / f"IMG_{i:03d}.jpg"
        img = QImage(640, 480, QImage.Format.Format_RGB32)
        img.fill(QColor(50 + i * 10, 60, 70))
        assert img.save(str(path))
        paths.append(path)
    return paths


def test_new_project_has_one_chunk() -> None:
    project = Project.new("Demo")
    assert project.name == "Demo"
    assert project.active_chunk is not None
    assert project.active_chunk.photo_count == 0
    assert project.dirty is True


def test_import_photos_reads_dimensions(sample_photos: list[Path]) -> None:
    project = Project.new()
    added = project.active_chunk.add_photos(sample_photos)
    assert len(added) == 3
    for image in added:
        assert image.width == 640
        assert image.height == 480
        assert image.alignment_status == AlignmentStatus.PENDING


def test_import_rejects_unsupported_extension(tmp_path: Path) -> None:
    bogus = tmp_path / "notes.txt"
    bogus.write_text("not an image")
    project = Project.new()
    with pytest.raises(ImageImportError):
        project.active_chunk.add_photos([bogus])


def test_save_and_reopen_roundtrip(tmp_path: Path, sample_photos: list[Path]) -> None:
    project = Project.new("Roundtrip")
    project.active_chunk.add_photos(sample_photos)

    manifest_path = tmp_path / "myproject.hyl"
    project.save_as(manifest_path)

    assert manifest_path.exists()
    assert project.dirty is False
    for sub in DATA_SUBDIRS:
        assert (project.data_dir / sub).is_dir()

    reopened = Project.open(manifest_path)
    assert reopened.name == "Roundtrip"
    assert reopened.active_chunk is not None
    assert reopened.active_chunk.photo_count == 3


def test_open_missing_file_raises(tmp_path: Path) -> None:
    with pytest.raises(ProjectError):
        Project.open(tmp_path / "missing.hyl")


def test_open_corrupt_file_raises(tmp_path: Path) -> None:
    bad = tmp_path / "bad.hyl"
    bad.write_text("{ not json")
    with pytest.raises(ProjectError):
        Project.open(bad)


def _target(link: Path) -> Path:
    """Where a link points, without Windows' long-path prefix."""
    return Path(str(link.readlink()).removeprefix("\\\\?\\"))


def test_links_follow_the_results_into_the_saved_project(tmp_path: Path) -> None:
    """Photos gathered for COLMAP are links; those into the unsaved
    session's scratch folder (video frames) move with it on the first save."""
    project = Project.new()
    scratch = project.processing_dir
    frame = scratch / "video" / "c" / "f_000.jpg"
    frame.parent.mkdir(parents=True)
    frame.write_bytes(b"jpg")
    outside = tmp_path / "photo.jpg"
    outside.write_bytes(b"jpg")
    staged = scratch / "images" / "c" / "original"
    staged.mkdir(parents=True)
    (staged / "f_000.jpg").symlink_to(frame)
    (staged / "photo.jpg").symlink_to(outside)

    project.save_as(tmp_path / "p.hyl")
    moved = project.data_dir / "images" / "c" / "original"
    assert (moved / "f_000.jpg").read_bytes() == b"jpg"
    assert _target(moved / "f_000.jpg") == project.data_dir / "video" / "c" / "f_000.jpg"
    assert _target(moved / "photo.jpg") == outside


def test_open_repairs_links_left_into_a_gone_scratch_folder(tmp_path: Path) -> None:
    import tempfile

    project = Project.new()
    project.save_as(tmp_path / "p.hyl")
    frame = project.data_dir / "video" / "c" / "f_000.jpg"
    frame.parent.mkdir(parents=True)
    frame.write_bytes(b"jpg")
    staged = project.data_dir / "images" / "c" / "original"
    staged.mkdir(parents=True)
    gone = Path(tempfile.gettempdir()) / "hylomorph_gone1234" / "video" / "c" / "f_000.jpg"
    (staged / "f_000.jpg").symlink_to(gone)
    (staged / "other.jpg").symlink_to(
        Path(tempfile.gettempdir()) / "hylomorph_gone1234" / "video" / "nope.jpg"
    )

    Project.open(tmp_path / "p.hyl")
    assert (staged / "f_000.jpg").read_bytes() == b"jpg"
    assert not (staged / "other.jpg").exists()  # nothing to point it at: left as it was
