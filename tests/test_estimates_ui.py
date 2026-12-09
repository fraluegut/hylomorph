"""Time estimates while choosing, and the resources panel."""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from hylomorph.engines import estimates
from hylomorph.reconstruction import enhance


def test_live_estimate_writes_each_choice_and_keeps_the_values(qtbot):
    from PySide6.QtWidgets import QComboBox, QFormLayout, QSpinBox, QWidget

    from hylomorph.ui.estimate_ui import LiveEstimate, base_text

    host = QWidget()
    qtbot.addWidget(host)
    form = QFormLayout(host)
    quality = QComboBox(host)
    for name, steps in (("Draft", 10), ("High", 1000)):
        quality.addItem(name, steps)
    count = QSpinBox(host)
    count.setRange(1, 10)
    count.setValue(2)
    live = LiveEstimate(
        "test_stage_never_run", lambda: {"a": quality.currentData() * count.value(), "b": 5.0}, form
    )
    live.per_item(quality).watch(count).update()
    assert quality.itemText(0) == "Draft   ·   ~25 s" and quality.itemText(1).endswith("~33 min")
    assert (
        quality.currentIndex() == 0
        and quality.currentData() == 10
        and base_text(quality) == "Draft"
    )
    assert "~25 s" in live.label.text() and "a ~20 s" in live.label.text()
    count.setValue(1)
    assert quality.itemText(0) == "Draft   ·   ~15 s"


def test_time_models_match_the_measured_runs():
    def minutes(settings):
        return enhance.estimate_seconds(settings, 154, 4864, 3648) / 60

    base = enhance.EnhanceSettings(illumination=False, work_size=1600)
    assert minutes(enhance.EnhanceSettings(illumination=True, work_size=1600)) == pytest.approx(
        1.7, rel=0.25
    )
    assert minutes(
        enhance.EnhanceSettings(**{**base.__dict__, "denoise": "SCUNet (real noise)"})
    ) == pytest.approx(5.4, rel=0.15)
    assert minutes(
        enhance.EnhanceSettings(**{**base.__dict__, "deblur": "Restormer (motion blur)"})
    ) == pytest.approx(16.7, rel=0.15)
    assert minutes(
        enhance.EnhanceSettings(**{**base.__dict__, "super_resolution": "Real-ESRGAN ×2"})
    ) == pytest.approx(6.9, rel=0.15)
    assert estimates.splat_seconds(7000, 1600, 193_120 / 0.6, 31) == pytest.approx(296, rel=0.25)
    high, low = (estimates.mesh_seconds(325_156, "Poisson", f) for f in ("High", "Low"))
    assert high == pytest.approx(35, rel=0.35) and low == pytest.approx(10, rel=0.35)


def test_disk_usage_splits_in_use_from_earlier_versions(tmp_path: Path):
    from hylomorph.ui.panels.resources_panel import kind_of, measure_disk

    data = tmp_path / "site_data"

    def write(rel: str, size: int) -> Path:
        path = data / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"x" * size)
        return path

    current = write("sparse/c1/align_20260101_000000/dense_low_20260102_000000/fused.ply", 1000)
    write(
        "sparse/c1/align_20260101_000000/dense_high_20260101_120000/fused.ply", 5000
    )  # an earlier dense cloud
    write("sparse/c1/align_20260101_000000/sparse/0/points3D.bin", 300)
    write("meshes/c1/model_20260103_000000.ply", 200)
    old_mesh = write("meshes/c1/model_20260101_000000.ply", 700)
    write("history.json", 50)
    photo = write("../photos/IMG_1.JPG", 400)
    usage = measure_disk(
        data,
        [photo],
        [
            current,
            data / "sparse/c1/align_20260101_000000/sparse/0",
            data / "meshes/c1/model_20260103_000000.ply",
        ],
    )
    assert usage.kinds["Dense clouds"] == [1000, 5000]
    assert usage.kinds["Alignments"] == [300, 0]
    assert usage.kinds["Models"] == [200, 700]
    assert usage.kinds["Photos (originals)"] == [400, 0]
    assert usage.kinds["Project files"] == [50, 0]
    assert usage.total == 1000 + 5000 + 300 + 200 + 700 + 50 + 400
    assert kind_of(old_mesh.relative_to(data)) == "Models"


def test_resources_panel_samples(qtbot, tmp_path: Path):
    from hylomorph.ui.panels.resources_panel import ResourcesPanel

    panel = ResourcesPanel()
    qtbot.addWidget(panel)
    (tmp_path / "meshes").mkdir()
    (tmp_path / "meshes" / "model_20260101_000000.ply").write_bytes(os.urandom(2048))
    panel.project_source = lambda: (tmp_path, [], [])
    panel.memory_source = lambda: [("Dense clouds", 3 * 2**20)]
    panel.sample()
    assert "threads" in panel.rows["cpu"][0].text() and "of" in panel.rows["ram"][0].text()
    assert "Dense clouds" in panel.memory_label.text()
    panel.measure_disk()
    qtbot.waitUntil(lambda: panel._last_disk is not None, timeout=5000)
    assert panel._last_disk.kinds["Models"] == [0, 2048]
    assert panel.disk_table.rowCount() == 2
