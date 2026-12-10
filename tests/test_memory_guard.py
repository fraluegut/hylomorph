"""Short of memory: reading it, stages in their own process, reference
saves, the warning window, the guide and the guided tour."""

from __future__ import annotations

import errno
import os
import signal
import sys
import time
from pathlib import Path

import pytest

from hylomorph.core import references
from hylomorph.core.project import Project
from hylomorph.engines import isolated, memory
from hylomorph.engines.cancel import CancelToken, StageCancelled, check

GB = memory.GB


def _meminfo(tmp_path: Path, total_gb: float, available_gb: float) -> Path:
    path = tmp_path / "meminfo"
    path.write_text(
        f"MemTotal:       {int(total_gb * 1024**2)} kB\n"
        f"MemFree:        1000 kB\n"
        f"MemAvailable:   {int(available_gb * 1024**2)} kB\n"
        "SwapTotal:      8388608 kB\n"
        "SwapFree:       8000000 kB\n"
    )
    return path


def test_memory_is_read_and_judged(tmp_path: Path) -> None:
    mem = memory.read(_meminfo(tmp_path, 24, 9))
    assert mem is not None and mem.total == 24 * GB and mem.available == 9 * GB
    assert not mem.saturated and mem.recovered
    assert "9.0 GB free of 24.0 GB" in mem.describe()
    low = memory.read(_meminfo(tmp_path, 24, 1.2))
    assert low.saturated and not low.recovered
    # Between saturated and recovered: neither (no warning flapping).
    middle = memory.read(_meminfo(tmp_path, 24, 3))
    assert not middle.saturated and not middle.recovered
    assert memory.read() is not None  # this machine


def test_out_of_memory_is_recognised() -> None:
    assert memory.is_out_of_memory(MemoryError())
    assert memory.is_out_of_memory(OSError(errno.ENOMEM, "Cannot allocate memory"))
    assert not memory.is_out_of_memory(OSError(errno.ENOENT, "missing"))
    assert not memory.is_out_of_memory(ValueError("no"))


def test_wait_for_memory_waits_then_goes_on(monkeypatch) -> None:
    states = iter([1, 1, 10])
    monkeypatch.setattr(memory, "read", lambda *a: memory.Memory(24 * GB, next(states, 10) * GB))
    said: list[str] = []
    assert memory.wait_for_memory(2 * GB, said.append, poll=0.01)
    assert said[0].startswith("Waiting for free memory") and said[-1].startswith("Memory is back")
    monkeypatch.setattr(memory, "read", lambda *a: memory.Memory(24 * GB, 1 * GB))
    assert not memory.wait_for_memory(2 * GB, None, poll=0.01, patience=0.05)
    token = CancelToken()
    token.cancel()
    with pytest.raises(StageCancelled):
        memory.wait_for_memory(2 * GB, None, token, poll=0.01)


# -- stages in their own process (module-level: the child imports them) --


def stage_ok(n, progress, cancel_token=None):
    progress(f"working in {os.getpid()}")
    return {"n": n * 2, "pid": os.getpid()}


def stage_fails(progress):
    progress("about to fail")
    raise ValueError("bad input")


def stage_out_of_memory(progress):
    raise MemoryError("no room")


def stage_long(progress, cancel_token=None):
    for _ in range(400):
        check(cancel_token)
        time.sleep(0.05)
    return "not cancelled"


def stage_killed(progress):
    os.kill(os.getpid(), signal.SIGKILL)


def test_stage_runs_in_its_own_process() -> None:
    said: list[str] = []
    result = isolated.run(stage_ok, (21,), {}, said.append)
    assert result["n"] == 42 and result["pid"] != os.getpid()
    assert said == [f"working in {result['pid']}"]


def test_stage_errors_come_back_with_their_traceback() -> None:
    said: list[str] = []
    with pytest.raises(isolated.StageProcessError) as info:
        isolated.run(stage_fails, (), {}, said.append)
    assert str(info.value) == "bad input" and said == ["about to fail"]
    assert "ValueError: bad input" in info.value.details and "stage_fails" in info.value.details
    with pytest.raises(isolated.StageProcessError) as info:
        isolated.run(stage_out_of_memory, (), {}, said.append)
    assert info.value.out_of_memory and str(info.value).startswith("Out of memory")


def test_stage_in_its_process_is_cancelled() -> None:
    token = CancelToken()
    started = time.monotonic()

    def progress(_m):
        pass

    import threading

    threading.Timer(1.5, token.cancel).start()
    with pytest.raises(StageCancelled):
        isolated.run(stage_long, (), {}, progress, token)
    assert time.monotonic() - started < 10


@pytest.mark.skipif(sys.platform == "win32", reason="SIGKILL is POSIX")
def test_a_stage_the_system_stops_leaves_a_clear_message() -> None:
    with pytest.raises(isolated.StageProcessError) as info:
        isolated.run(stage_killed, (), {}, lambda m: None)
    assert info.value.out_of_memory and "ran out of memory" in str(info.value)


# -- reference saves ------------------------------------------------------


def test_reference_saves_are_kept_listed_and_pruned(tmp_path: Path) -> None:
    project = Project.new("Site")
    assert references.save(project, "Before Align") is None  # not saved yet: nowhere to go
    project.save_as(tmp_path / "site.hyl")
    manifest = (tmp_path / "site.hyl").read_text()
    first = references.save(project, "Before Align Photos")
    project.active_chunk.name = "Changed"
    for i in range(4):
        time.sleep(0.01)
        references.save(project, f"Before step {i}", keep=3)
    listed = references.listed(project)
    assert [r.label for r in listed] == ["Before step 3", "Before step 2", "Before step 1"]
    assert not first.path.exists()  # pruned
    assert references.state(listed[0])["chunks"][project.active_chunk.id]["name"] == "Changed"
    assert len(references.all_states(project)) == 3
    assert (tmp_path / "site.hyl").read_text() == manifest  # the project file is not touched


# -- the window -----------------------------------------------------------


def test_memory_window_waits_until_memory_eases(qtbot, monkeypatch) -> None:
    from PySide6.QtWidgets import QDialog

    from hylomorph.ui import memory_guard

    free = {"gb": 1.0}
    monkeypatch.setattr(memory, "read", lambda *a: memory.Memory(24 * GB, int(free["gb"] * GB)))
    saved: list[bool] = []
    dialog = memory_guard.RamDialog(None, lambda: saved.append(True), before="Build Orthomosaic")
    qtbot.addWidget(dialog)
    assert "1.0 GB free of 24.0 GB" in dialog.state.text()
    assert dialog.go_button.isVisibleTo(dialog)  # before a stage: Start Anyway
    dialog.save_button.click()
    assert saved == [True] and not dialog.save_button.isEnabled()
    dialog.wait_button.click()
    assert dialog.waited and "Waiting" in dialog.state.text()
    free["gb"] = 12.0
    with qtbot.waitSignal(dialog.finished, timeout=5000) as blocker:
        pass
    assert blocker.args[0] == QDialog.DialogCode.Accepted.value
    assert memory_guard.top_programs()  # at least this process


def test_main_stage_asks_first_when_memory_is_saturated(qtbot, monkeypatch) -> None:
    from PySide6.QtCore import QSettings

    from hylomorph.ui import memory_guard
    from hylomorph.ui.main_window import MainWindow

    window = MainWindow()
    qtbot.addWidget(window)
    QSettings("Hylomorph", "Hylomorph Studio").setValue(memory_guard.SETTING, True)
    try:
        monkeypatch.setattr(memory, "read", lambda *a: memory.Memory(24 * GB, 1 * GB))
        asked: list[str] = []

        def refuse(parent, label, save):
            asked.append(label)
            return False

        monkeypatch.setattr(memory_guard, "ready_for_stage", refuse)
        window._run_stage("Build DEM", stage_ok, (1,), lambda r: None, isolated=True)
        assert asked == ["Build DEM"] and window._stage_thread is None
    finally:
        QSettings("Hylomorph", "Hylomorph Studio").setValue(memory_guard.SETTING, False)


def test_isolated_stage_from_the_window_with_a_reference_save(qtbot, tmp_path: Path) -> None:
    from hylomorph.ui.main_window import MainWindow

    window = MainWindow()
    qtbot.addWidget(window)
    window.project.save_as(tmp_path / "p.hyl")
    results: list = []
    window._run_stage(
        "Build DEM", stage_ok, (5,), results.append, step=("Build DEM", {}, None), isolated=True
    )
    qtbot.waitUntil(lambda: window._stage_thread is None, timeout=60_000)
    assert results and results[0]["n"] == 10 and results[0]["pid"] != os.getpid()
    assert [r.label for r in references.listed(window.project)] == ["Before Build DEM"]


def test_failed_stage_logs_its_traceback(qtbot, tmp_path: Path) -> None:
    from hylomorph.ui.main_window import MainWindow

    window = MainWindow()
    qtbot.addWidget(window)
    window.headless = True  # no message box
    window._run_stage("Fails", stage_fails, (), lambda r: None, log_dir=tmp_path, isolated=True)
    qtbot.waitUntil(lambda: window._stage_thread is None, timeout=60_000)
    log = next(tmp_path.glob("*.log")).read_text()
    assert "Traceback" in log and "ValueError: bad input" in log


def test_viewer_gets_most_of_the_window(qtbot) -> None:
    from hylomorph.ui.main_window import MainWindow

    window = MainWindow()
    qtbot.addWidget(window)
    window.resize(1440, 900)
    window.show()
    qtbot.waitUntil(lambda: window.documents.width() > 0)
    qtbot.wait(50)
    view = window.documents
    assert view.width() > 0.6 * window.width()
    assert view.width() > 2 * window._docks["workspace"].width()
    assert view.height() > 2 * window._docks["bottom"].height()


def test_guide_and_guided_tour(qtbot) -> None:
    from hylomorph.ui import guide
    from hylomorph.ui.main_window import MainWindow

    window = MainWindow()
    qtbot.addWidget(window)
    window.show()
    qtbot.waitUntil(window.isVisible)
    dialog = guide.GuideDialog(window, None)
    qtbot.addWidget(dialog)
    assert "Align Photos" in dialog.findChild(guide.QTextBrowser).toPlainText()

    window.start_tour()
    tour = window._tour
    steps = guide.standard_steps(window)
    assert tour.isVisible() and tour.count.text() == f"1 / {len(steps)}"
    tour.next.click()
    tour.next.click()
    tour.next.click()  # 4: Add photos, on its toolbar button
    assert tour.title.text() == "1. Add photos" and tour._hole is not None
    button_rect = steps[3].target()
    assert tour._hole.contains(button_rect)
    # The button is reachable through the hole, and using it goes on (the
    # tour listens to the action; its real dialog is not opened here).
    assert not tour.mask().contains(button_rect.center())
    assert tour._connected is window.act_import_photos
    tour._done_by_user()
    qtbot.waitUntil(lambda: tour.title.text() == "2. Align photos")
    tour.back.click()
    assert tour.title.text() == "1. Add photos"
    for _ in range(len(steps)):
        if not tour.isVisible():
            break
        tour.next.click()
    assert not tour.isVisible()


def stage_records_on_chunk(chunk, progress, note=None):
    chunk.name = "Built"
    chunk.texture_dir = "/somewhere/texture"
    return "done"


def test_what_a_stage_records_on_its_chunk_comes_back() -> None:
    from hylomorph.core.chunk import Chunk

    chunk = Chunk(name="Chunk 1")
    chunk.mesh_path = "/kept/model.ply"
    assert isolated.run(stage_records_on_chunk, (chunk,), {}, lambda m: None) == "done"
    assert chunk.name == "Built" and chunk.texture_dir == "/somewhere/texture"
    assert chunk.mesh_path == "/kept/model.ply"  # untouched fields stay


def stage_sums(points, progress, extra=None):
    import numpy as np

    mapped = isinstance(points, np.memmap)
    points[0, 0] += 1.0  # copy-on-write: allowed, not written back to the file
    return float(points.sum()), mapped, float(extra.sum()) if extra is not None else 0.0


def test_large_arrays_reach_the_stage_through_a_mapped_file(monkeypatch) -> None:
    import numpy as np

    monkeypatch.setattr(isolated, "MAP_BYTES", 1024)
    before = set(isolated._scratch().glob("stage_*"))
    points = np.arange(30_000, dtype=np.float64).reshape(-1, 3)
    small = np.ones(10)
    total, mapped, extra = isolated.run(stage_sums, (points,), {"extra": small}, lambda m: None)
    assert mapped and total == points.sum() + 1.0 and extra == 10.0
    assert points[0, 0] == 0.0  # the caller's array is untouched
    assert set(isolated._scratch().glob("stage_*")) == before  # its files removed


def test_files_left_by_a_killed_stage_are_removed_later(tmp_path, monkeypatch) -> None:
    import os
    import time

    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path))
    folder = tmp_path / "hylomorph" / "stages"
    old, recent = folder / "stage_old", folder / "stage_recent"
    for f in (old, recent):
        f.mkdir(parents=True)
        (f / "a.npy").write_bytes(b"x")
    past = time.time() - isolated.STALE_SECONDS - 60
    os.utime(old, (past, past))
    if sys.platform != "win32":
        assert isolated._scratch() == folder
        assert not old.exists() and recent.exists()
