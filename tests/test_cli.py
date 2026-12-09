"""The command line: steps and settings to batch jobs, and a real run
without a window."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from hylomorph.cli import main as cli
from hylomorph.engines.colmap import sfm

SAMPLES = Path(__file__).resolve().parents[1] / "src/hylomorph/resources/sample_photos"


def test_steps_and_settings_become_jobs(tmp_path: Path):
    jobs = cli.jobs_from(
        "align,dense",
        None,
        ["align.accuracy=Low", "dense.quality=Lowest", "align.max_num_features=2048"],
    )
    assert [j.kind for j in jobs] == ["Align Photos", "Build Dense Cloud", "Save Project"]
    assert jobs[0].values["accuracy"] == "Low" and jobs[0].values["max_num_features"] == 2048
    assert jobs[1].values["quality"] == "Lowest"
    with pytest.raises(SystemExit, match="unknown step"):
        cli.jobs_from("align,fly", None, [])
    with pytest.raises(SystemExit, match="must be one of"):
        cli.jobs_from("align", None, ["align.accuracy=Extreme"])
    with pytest.raises(SystemExit, match="no setting"):
        cli.jobs_from("align", None, ["align.colour=red"])


def test_version_and_jobs(capsys):
    with pytest.raises(SystemExit):
        cli.main(["--version"])
    assert "0." in capsys.readouterr().out
    assert cli.main(["jobs"]) == 0
    assert "Align Photos (align)" in capsys.readouterr().out


@pytest.mark.skipif(
    not sfm.is_available() or not SAMPLES.is_dir(), reason="needs pycolmap and the sample photos"
)
def test_process_without_a_window(tmp_path: Path, qapp):
    photos = tmp_path / "photos"
    photos.mkdir()
    for path in sorted(SAMPLES.glob("*.JPG"))[::3]:
        (photos / path.name).symlink_to(path)
    out = tmp_path / "p.hyl"
    code = cli.main(
        [
            "process",
            str(photos),
            "-o",
            str(out),
            "--steps",
            "align",
            "--set",
            "align.accuracy=Medium",
            "--set",
            "align.max_num_features=4096",
            "--json",
            str(tmp_path / "r.json"),
            "-q",
        ]
    )
    result = json.loads((tmp_path / "r.json").read_text())
    assert code == 0, result
    assert [s["status"] for s in result["steps"]] == ["done", "done"]
    assert out.exists() and Path(result["outputs"]["sparse_model"]).is_dir()
