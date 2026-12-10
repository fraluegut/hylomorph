"""The project format: paths that travel with the project, migrations
from every released format, crash recovery."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest

from hylomorph.core import references
from hylomorph.core.chunk import ReconstructionStatus
from hylomorph.core.exceptions import ProjectError
from hylomorph.core.project import (
    DATA_TOKEN,
    MIGRATIONS,
    PROJECT_FORMAT_VERSION,
    Project,
    local,
    portable,
)

FIXTURES = Path(__file__).parent / "fixtures" / "projects"


def test_every_older_format_has_a_migration() -> None:
    assert sorted(MIGRATIONS) == list(range(1, PROJECT_FORMAT_VERSION))


def test_paths_inside_the_data_folder_are_written_portable(tmp_path: Path) -> None:
    data = tmp_path / "p_data"
    state = {
        "a": str(data / "dense" / "fused.ply"),
        "b": [str(data), "/elsewhere/photo.jpg", 3],
        "c": str(tmp_path / "p_data_other" / "x"),  # only a prefix in common
    }
    out = portable(state, data)
    assert out == {
        "a": f"{DATA_TOKEN}/dense/fused.ply",
        "b": [DATA_TOKEN, "/elsewhere/photo.jpg", 3],
        "c": state["c"],
    }
    assert local(out, data) == state


def test_windows_paths_become_portable_and_open_anywhere(tmp_path: Path) -> None:
    out = portable({"m": "C:\\work\\p_data\\meshes\\m.ply"}, Path("C:\\work\\p_data"))
    if out["m"].startswith(DATA_TOKEN):  # a Windows path is one only on Windows
        assert out["m"] == f"{DATA_TOKEN}/meshes/m.ply"
    moved = local({"m": "C:\\work\\p_data\\meshes\\m.ply"}, tmp_path / "p_data", "p_data")
    assert moved["m"] == str(tmp_path / "p_data" / "meshes" / "m.ply")


def _built(tmp_path: Path) -> Project:
    project = Project.new()
    project.save_as(tmp_path / "site" / "p.hyl")
    cloud = project.data_dir / "dense" / "fused.ply"
    cloud.write_text("ply", encoding="utf-8")
    chunk = project.active_chunk
    chunk.dense_cloud_path = str(cloud)
    chunk.dense_cloud_status = ReconstructionStatus.BUILT
    photo = project.data_dir / "video" / "f.jpg"
    photo.parent.mkdir(parents=True)
    photo.write_bytes(b"jpg")
    staged = project.data_dir / "images" / "c"
    staged.mkdir(parents=True)
    (staged / "f.jpg").symlink_to(photo)
    project.commit("Dense cloud")
    references.save(project, "Before Mesh")
    project.save()
    return project


def test_saved_files_hold_no_absolute_path_into_the_project(tmp_path: Path) -> None:
    project = _built(tmp_path)
    root = str(project.data_dir)
    for path in (
        project.manifest_path,
        project.history_path,
        *references.folder(project).glob("*.json"),
    ):
        text = path.read_text(encoding="utf-8")
        assert root not in text and f"{DATA_TOKEN}/dense/fused.ply" in text, path
    assert json.loads(project.manifest_path.read_text(encoding="utf-8"))["format_version"] == (
        PROJECT_FORMAT_VERSION
    )


def test_a_moved_project_opens_with_all_its_results(tmp_path: Path) -> None:
    _built(tmp_path)
    shutil.move(tmp_path / "site", tmp_path / "other disk" / "site")
    project = Project.open(tmp_path / "other disk" / "site" / "p.hyl")
    chunk = project.active_chunk
    assert Path(chunk.dense_cloud_path).read_text(encoding="utf-8") == "ply"
    assert Path(chunk.dense_cloud_path).is_relative_to(tmp_path / "other disk")
    assert (project.data_dir / "images" / "c" / "f.jpg").read_bytes() == b"jpg"  # link repaired
    for state in project.history.all_states() + references.all_states(project):
        path = state["chunks"][chunk.id]["dense_cloud_path"]
        assert path is None or Path(path).is_relative_to(project.data_dir)


def test_a_format_1_project_from_another_machine_opens(tmp_path: Path) -> None:
    """Fixture: a format-1 project, its paths absolute on the machine that
    made it (one Linux, one Windows)."""
    shutil.copytree(FIXTURES / "format1", tmp_path / "copy")
    project = Project.open(tmp_path / "copy" / "old.hyl")
    chunk = project.active_chunk
    assert project.manifest.format_version == PROJECT_FORMAT_VERSION
    assert Path(chunk.dense_cloud_path) == tmp_path / "copy" / "old_data" / "dense" / "fused.ply"
    assert Path(chunk.mesh_path) == tmp_path / "copy" / "old_data" / "meshes" / "model.ply"
    assert Path(chunk.dense_cloud_path).exists() and Path(chunk.mesh_path).exists()
    project.save()
    assert '"format_version": 2' in (tmp_path / "copy" / "old.hyl").read_text(encoding="utf-8")


def test_a_project_from_a_newer_version_is_refused_and_left_alone(tmp_path: Path) -> None:
    path = tmp_path / "new.hyl"
    text = json.dumps({"format_version": PROJECT_FORMAT_VERSION + 1, "name": "x"})
    path.write_text(text, encoding="utf-8")
    with pytest.raises(ProjectError, match="newer Hylomorph version"):
        Project.open(path)
    assert path.read_text(encoding="utf-8") == text


def test_changes_left_by_a_crash_are_offered_back(tmp_path: Path) -> None:
    project = _built(tmp_path)
    assert project.recovery() is None
    project.active_chunk.name = "Renamed, never saved"
    project.commit("Rename")
    assert project.has_unsaved_changes and project.save_recovery()
    # the program dies here; the next start opens the project again
    again = Project.open(project.manifest_path)
    assert again.active_chunk.name != "Renamed, never saved"
    when, state = again.recovery()
    assert when > 0 and state["chunks"][again.active_chunk.id]["name"] == "Renamed, never saved"
    assert Path(state["chunks"][again.active_chunk.id]["dense_cloud_path"]).exists()
    again.save()  # a save leaves nothing to recover
    assert again.recovery() is None


def test_an_untouched_new_project_has_nothing_to_lose() -> None:
    project = Project.new()
    assert not project.has_unsaved_changes
    project.active_chunk.name = "x"
    project.commit("Rename")
    assert project.has_unsaved_changes


@pytest.fixture
def asking():
    from PySide6.QtCore import QSettings

    from hylomorph.ui.main_window import MainWindow

    settings = QSettings("Hylomorph", "Hylomorph Studio")
    settings.setValue(MainWindow.ASK_UNSAVED, True)
    yield
    settings.setValue(MainWindow.ASK_UNSAVED, False)


def test_closing_with_unsaved_changes_asks_first(qtbot, tmp_path, monkeypatch, asking) -> None:
    from PySide6.QtWidgets import QMessageBox

    from hylomorph.ui.main_window import MainWindow

    window = MainWindow()
    qtbot.addWidget(window)
    window.project.save_as(tmp_path / "p.hyl")
    window.project.active_chunk.name = "changed"
    window._commit("Rename")
    assert window.project.recovery() is not None  # kept for a crash as it happened
    answers = [QMessageBox.StandardButton.Cancel, QMessageBox.StandardButton.Save]
    monkeypatch.setattr(QMessageBox, "question", lambda *a, **k: answers.pop(0))
    assert not window.close()  # cancelled: the window stays
    assert window.close()  # saved, then closed
    assert not answers and not window.project.has_unsaved_changes
    assert '"changed"' in (tmp_path / "p.hyl").read_text(encoding="utf-8")
    assert window.project.recovery() is None


def test_opening_after_a_crash_offers_the_changes_back(qtbot, tmp_path, monkeypatch) -> None:
    from PySide6.QtWidgets import QMessageBox

    from hylomorph.ui.main_window import MainWindow

    project = Project.new()
    project.save_as(tmp_path / "p.hyl")
    project.active_chunk.name = "kept for recovery"
    project.commit("Rename")
    project.save_recovery()  # then the program died

    window = MainWindow()
    qtbot.addWidget(window)
    asked: list[str] = []

    def answer(parent, title, text, *a, **k):
        asked.append(title)
        return QMessageBox.StandardButton.Yes

    monkeypatch.setattr(QMessageBox, "question", answer)
    window._open_project_path(tmp_path / "p.hyl")
    qtbot.waitUntil(lambda: window._stage_thread is None, timeout=30_000)
    assert asked == ["Recover unsaved changes"]
    assert window.project.active_chunk.name == "kept for recovery"
    assert window.project.has_unsaved_changes
