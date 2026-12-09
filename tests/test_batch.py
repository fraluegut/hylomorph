"""Batch Process jobs: defaults, settings, save/load and run order."""

from __future__ import annotations

from pathlib import Path

import pytest

from hylomorph.core import batch
from hylomorph.reconstruction import mapping, meshing


def test_jobs_default_to_the_stage_settings_without_app_fields():
    job = batch.BatchJob("Build Model")
    assert "limited_to_region" not in job.values
    assert job.settings() == meshing.MeshSettings()
    dem = batch.BatchJob("Build DEM", {"interpolation": "Extrapolated", "resolution": 0.5})
    assert dem.settings() == mapping.DemSettings(interpolation="Extrapolated", resolution=0.5)
    assert "bounds" not in dem.values
    assert batch.BatchJob("Analyse Precision").settings() is None
    assert "Resolution: automatic" in batch.BatchJob("Build Orthomosaic").summary()
    with pytest.raises(ValueError):
        batch.BatchJob("Make Coffee")


def test_every_choice_field_default_is_one_of_its_choices():
    for name, job_type in batch.JOB_TYPES.items():
        values = batch.default_values(name)
        for field_name, choices in job_type.choices.items():
            assert values[field_name] in choices, (name, field_name)


def test_save_and_load_round_trip(tmp_path: Path):
    jobs = [
        batch.BatchJob("Align Photos", {"accuracy": "Medium"}),
        batch.BatchJob("Export DEM", {"folder": "/x"}, all_chunks=False, enabled=False),
    ]
    batch.save_jobs(tmp_path / "b.json", jobs)
    back = batch.load_jobs(tmp_path / "b.json")
    assert [j.kind for j in back] == ["Align Photos", "Export DEM"]
    assert back[0].values["accuracy"] == "Medium" and back[1].values == {"folder": "/x"}
    assert not back[1].all_chunks and not back[1].enabled


def test_plan_runs_each_job_over_its_chunks_then_the_next():
    jobs = [
        batch.BatchJob("Align Photos"),
        batch.BatchJob("Build Dense Cloud", all_chunks=False),
        batch.BatchJob("Build Model", enabled=False),
        batch.BatchJob("Save Project"),
    ]
    steps = batch.plan(jobs, ["a", "b"], "b")
    assert [(c, j.kind) for c, j in steps] == [
        ("a", "Align Photos"),
        ("b", "Align Photos"),
        ("b", "Build Dense Cloud"),
        (None, "Save Project"),
    ]
