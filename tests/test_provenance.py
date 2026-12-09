"""Processing record: steps, flow files, replay plans, comparison, report."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pytest
from PIL import Image as PILImage

from hylomorph.core import batch, flow_report, provenance
from hylomorph.core.chunk import Chunk
from hylomorph.reconstruction import mapping, meshing


@dataclass
class _Info:
    width: int
    resolution: float
    frame: dict


@dataclass
class _Result:
    point_count: int
    quality: str
    out_dir: Path
    info: _Info
    poses: list


def _chunk(tmp_path: Path, count: int = 3) -> Chunk:
    tmp_path.mkdir(parents=True, exist_ok=True)
    paths = []
    for i in range(count):
        path = tmp_path / f"P{i}.jpg"
        PILImage.new("RGB", (40, 30), (10 * i, 50, 90)).save(path)
        paths.append(path)
    chunk = Chunk(name="c")
    chunk.add_photos(paths)
    return chunk


def test_result_metrics_take_numbers_paths_and_nested_info():
    result = _Result(1200, "Low", Path("/x/d"), _Info(30, 0.5, {"a": 1}), [1, 2, 3])
    metrics, outputs = provenance.result_metrics(result)
    assert metrics == {
        "point_count": 1200,
        "quality": "Low",
        "info.width": 30,
        "info.resolution": 0.5,
        "poses_count": 3,
    }
    assert outputs == {"out_dir": str(Path("/x/d"))}  # the system's own form


def test_step_records_settings_engine_and_seed():
    step = provenance.make_step(
        "Build Model", meshing.MeshSettings(face_count="Low"), None, 0.0, 12.345
    )
    assert step["replayable"] and step["seed"] == provenance.SEED
    assert step["settings"]["face_count"] == "Low" and step["seconds"] == 12.35
    assert step["engine"]["name"].startswith("Open3D") and step["engine"]["package"] == "open3d"
    assert not provenance.manual_step("Delete 10 point(s)")["replayable"]


def test_flow_round_trip_fingerprint_and_replay_plan(tmp_path: Path):
    chunk = _chunk(tmp_path / "photos")
    chunk.processing_steps = [
        {**provenance.manual_step("Add 3 photo(s)"), "input": True},
        provenance.make_step("Photo Copy", {"max_size": 2000}, None, 0, 0, None),
        provenance.make_step(
            "Align Photos", {"accuracy": "Medium", "max_num_features": 8192}, None, 0, 1
        ),
        provenance.manual_step("Delete 50 point(s)"),
        provenance.make_step("Build DEM", mapping.DemSettings(resolution=0.5), None, 0, 1),
    ]
    photos = provenance.photo_manifest(chunk)
    assert len(photos) == 3 and all(len(p["sha256"]) == 64 for p in photos)
    flow = provenance.build_flow("Proj", chunk, photos, env={"python": "3.12"})
    provenance.save_flow(tmp_path / "f.hylflow", flow)
    back = provenance.load_flow(tmp_path / "f.hylflow")
    assert back["fingerprint"] == flow["fingerprint"] == provenance.fingerprint(back)

    jobs, manual = provenance.replay_plan(back)
    assert [k for k, _ in jobs] == ["Photo Copy", "Align Photos", "Build DEM"]
    assert [m["stage"] for m in manual] == [
        "Delete 50 point(s)"
    ]  # the photo import is an input, not manual
    # Every replayable step becomes a valid batch job with its settings.
    built = [batch.BatchJob(kind, settings) for kind, settings in jobs]
    assert built[1].settings().accuracy == "Medium"
    assert built[2].settings().resolution == 0.5

    # The same steps on other photos is another flow.
    other = dict(flow, photos=[dict(p, sha256="0" * 64) for p in photos])
    assert provenance.fingerprint(other) != flow["fingerprint"]

    with pytest.raises(ValueError):
        (tmp_path / "bad.hylflow").write_text('{"format": "other"}')
        provenance.load_flow(tmp_path / "bad.hylflow")


def test_photos_are_matched_by_fingerprint_not_name(tmp_path: Path):
    chunk = _chunk(tmp_path / "photos")
    flow = provenance.build_flow("P", chunk, provenance.photo_manifest(chunk), env={})
    renamed = tmp_path / "renamed"
    renamed.mkdir()
    for i, image in enumerate(sorted(chunk.images.values(), key=lambda im: im.name)):
        if i < 2:
            (renamed / f"copy_{i}.jpg").write_bytes(Path(image.path).read_bytes())
    found, missing = provenance.match_photos(flow, provenance.hash_folder(renamed))
    assert [p.name for p in found] == ["copy_0.jpg", "copy_1.jpg"] and missing == ["P2.jpg"]


def test_compare_and_reports_render(tmp_path: Path):
    chunk = _chunk(tmp_path / "photos")
    chunk.processing_steps = [
        provenance.make_step("Build Dense Cloud", {"quality": "Low"}, None, 0, 60)
    ]
    chunk.processing_steps[0]["metrics"] = {"point_count": 1000}
    a = provenance.build_flow(
        "P", chunk, provenance.photo_manifest(chunk), env={"packages": {"numpy": "2"}}
    )
    chunk.processing_steps = [
        provenance.make_step("Build Dense Cloud", {"quality": "Medium"}, None, 0, 90)
    ]
    chunk.processing_steps[0]["metrics"] = {"point_count": 1500}
    b = provenance.build_flow("P", chunk, a["photos"], env={})
    cmp = provenance.compare(a, b)
    assert cmp["same_photos"] and not cmp["same_flow"]
    assert cmp["steps"][0]["settings_diff"] == {"quality": ("Low", "Medium")}
    assert ("dense_points", 1000, 1500, pytest.approx(0.5)) in cmp["results"]

    jpeg = tmp_path / "x.png"
    PILImage.fromarray(np.zeros((20, 30, 4), np.uint8)).save(jpeg)
    page = flow_report.render_report(a, {"Ortho": flow_report.preview_jpeg(jpeg)}, "a.hylflow")
    assert (
        "Build Dense Cloud" in page
        and a["photos"][0]["sha256"] in page
        and "data:image/jpeg;base64" in page
    )
    assert "a.hylflow" in page and "<script" not in page
    comparison = flow_report.render_comparison(a, b, "a", "b")
    assert "+50.0%" in comparison and "Low → Medium" in comparison
