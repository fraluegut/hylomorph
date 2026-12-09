"""Custom nodes (plugins), user graph templates and render farm files."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from hylomorph.core import batch, farm, graph, plugins
from hylomorph.engines.colmap.mvs import read_ply_points, write_ply_points
from hylomorph.engines.colmap.sfm import SparsePointCloud


@pytest.fixture
def config(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    monkeypatch.setenv("APPDATA", str(tmp_path / "config"))  # where Windows keeps it
    monkeypatch.setenv("HYLOMORPH_PLUGINS", "")
    saved = dict(batch.JOB_TYPES), batch.PER_CHUNK, dict(graph.PORTS), dict(plugins.PLUGINS)
    yield tmp_path / "config" / "hylomorph"
    batch.JOB_TYPES.clear()
    batch.JOB_TYPES.update(saved[0])
    batch.PER_CHUNK = saved[1]
    graph.PORTS.clear()
    graph.PORTS.update(saved[2])
    plugins.PLUGINS.clear()
    plugins.PLUGINS.update(saved[3])


def test_example_plugin_loads_and_runs(config, tmp_path):
    folder = plugins.plugin_dirs()[0]
    folder.mkdir(parents=True)
    (folder / "thin.py").write_text(plugins.EXAMPLE)
    (folder / "broken.py").write_text("NODE = 3\n")
    report = dict(plugins.load())
    assert report[folder / "thin.py"] is None
    assert "NODE" in report[folder / "broken.py"]

    name = "Thin Dense Cloud"
    assert name in batch.JOB_TYPES and name in batch.PER_CHUNK
    assert graph.PORTS[name] == (("dense",), "dense")
    job = batch.BatchJob(name)
    assert job.values == {"keep_every": 2}

    cloud = SparsePointCloud(xyz=np.arange(30.0).reshape(10, 3), rgb=np.zeros((10, 3)))
    source = tmp_path / "dense.ply"
    write_ply_points(cloud, source)
    context = plugins.PluginContext("Chunk 1", tmp_path / "out", dense_cloud_path=source)
    result = plugins.run(name, context, {"keep_every": 3})
    assert len(read_ply_points(Path(result["dense_cloud_path"]))) == 4


def test_plugin_cannot_replace_a_builtin_or_return_junk(config, tmp_path):
    folder = tmp_path / "p"
    folder.mkdir()
    (folder / "clash.py").write_text(
        'NODE = {"name": "Build Model", "input": "dense", "output": "mesh"}\ndef run(c, s, p): pass\n'
    )
    (folder / "junk.py").write_text(
        'NODE = {"name": "Junk", "input": "mesh", "output": None}\n'
        'def run(c, s, p):\n    return {"mesh_path": "/no/such/file.ply"}\n'
    )
    report = dict(plugins.load([folder]))
    assert "built-in" in report[folder / "clash.py"]
    assert report[folder / "junk.py"] is None
    with pytest.raises(ValueError, match="does not exist"):
        plugins.run("Junk", plugins.PluginContext("c", tmp_path / "o"), {})


def test_cli_accepts_plugin_steps(config, tmp_path):
    from hylomorph.cli.main import jobs_from

    folder = tmp_path / "p"
    folder.mkdir()
    (folder / "thin.py").write_text(plugins.EXAMPLE)
    plugins.load([folder])
    jobs = jobs_from("align,thin-dense-cloud", None, ["thin-dense-cloud.keep_every=5"])
    assert [j.kind for j in jobs] == ["Align Photos", "Thin Dense Cloud", "Save Project"]
    assert jobs[1].values["keep_every"] == 5


def test_user_templates(config):
    g = graph.from_template(next(iter(graph.TEMPLATES)))
    path = graph.save_template(g, "My flow / v2")
    assert path.parent == config / "templates"
    (name,) = graph.user_templates()
    assert name == "My flow v2"
    again = graph.from_template(name)
    assert [n.kind for n in again.nodes.values()] == [n.kind for n in g.nodes.values()]


@pytest.mark.parametrize("kind", farm.FARMS)
def test_farm_files(tmp_path, kind):
    project = tmp_path / "site.hyl"
    project.write_text("{}")
    jobs = [batch.BatchJob("Align Photos"), batch.BatchJob("Save Project")]
    settings = farm.FarmSettings(farm=kind, pool="gpu", submit=False, executable="hylomorph")
    job = farm.prepare(project, jobs, settings)
    assert job.folder == tmp_path / "site_farm"
    assert not job.submitted
    assert job.command[:2] == ["hylomorph", "run"] and str(project) in job.command
    saved = json.loads((job.folder / "jobs.json").read_text())
    assert [j["kind"] for j in saved["jobs"]] == ["Align Photos", "Save Project"]
    names = {p.name for p in job.files}
    if kind == "Deadline":
        assert {"job_info.job", "plugin_info.job"} <= names
        assert "Pool=gpu" in (job.folder / "job_info.job").read_text()
        assert "Executable=hylomorph" in (job.folder / "plugin_info.job").read_text()
    elif kind == "SLURM":
        text = (job.folder / "submit.sbatch").read_text()
        assert "--partition=gpu" in text and "--gres=gpu:1" in text and "hylomorph run" in text
    else:
        assert {"run.sh", "run.bat"} <= names
