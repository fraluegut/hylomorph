"""The time left while a stage runs: revised part by part, and each part
learning its own correction (one number for a whole alignment, learned on
small sets, made a 907-photo one look four times shorter)."""

from __future__ import annotations

import pytest
from PySide6.QtCore import QSettings

from hylomorph.ui import dialogs
from hylomorph.ui.progress import PhaseClock

PARTS = {"features": 100.0, "matching (vocabulary tree)": 200.0, "structure-from-motion": 300.0}


@pytest.fixture(autouse=True)
def clean_calibration():
    settings = QSettings("Hylomorph", "Hylomorph Studio")
    settings.remove("calibration")
    yield
    settings.remove("calibration")


def test_before_any_part_the_plan_stands():
    assert PhaseClock(PARTS).remaining(0.0) == 600.0


def test_parts_start_from_their_messages_and_only_go_forward():
    clock = PhaseClock(PARTS)
    clock.step(0.0, "Extracting SIFT features from 907 photos…")
    clock.step(120.0, "Matching each photo with the 50 that look most like it…")
    clock.step(130.0, "Feature extraction done (128s elapsed).")  # late, not a way back
    assert clock.order[clock.current] == "matching (vocabulary tree)"
    clock.step(400.0, "Running incremental Structure-from-Motion — the slow step…")
    clock.step(401.0, "Some cameras have no calibration")  # no part: nothing changes
    assert clock.durations(500.0) == {
        "features": 120.0,
        "matching (vocabulary tree)": 280.0,
        "structure-from-motion": 100.0,
    }


def test_the_running_part_is_projected_from_its_own_pace():
    clock = PhaseClock(PARTS)
    clock.step(0.0, "Structure-from-Motion: 0/900 photos registered")
    # the plan said 300 s; 450 photos in 1200 s says 1200 s more
    clock.step(1200.0, "Structure-from-Motion: 450/900 photos registered", 450, 900)
    assert clock.remaining(1200.0) == pytest.approx(1200.0)


def test_a_running_part_without_counts_counts_down_its_plan():
    clock = PhaseClock(PARTS)
    clock.step(0.0, "Matching all 400,000 photo pairs (exhaustive) — no per-pair progress…")
    assert clock.remaining(50.0) == pytest.approx(150.0 + 300.0)
    assert clock.remaining(500.0) == pytest.approx(300.0)  # over its plan: not negative


def test_a_stage_never_measured_by_parts_keeps_its_one_correction():
    dialogs.record_stage_time("align", 30.0, 100.0)
    assert dialogs.part_factors("align", PARTS) == dict.fromkeys(PARTS, pytest.approx(0.3))
    assert dialogs.calibrated_seconds("align", PARTS) == pytest.approx(180.0)


def test_each_part_learns_its_own_correction():
    dialogs.record_stage_time("align", 30.0, 100.0)
    dialogs.record_part_time("align", "features", 50.0, 100.0)
    dialogs.record_part_time("align", "structure-from-motion", 1500.0, 300.0)
    factors = dialogs.part_factors("align", PARTS)
    assert factors == {
        "features": pytest.approx(0.5),
        "matching (vocabulary tree)": 1.0,  # never measured: the model as is
        "structure-from-motion": pytest.approx(5.0),
    }
    assert dialogs.calibrated_seconds("align", 100.0) == pytest.approx(30.0)
