"""Camera export (USD, Blender, Nuke): the exported cameras project the
tie points where COLMAP does; Nuke's angles rebuild the rotation."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

from hylomorph.core.chunk import Chunk
from hylomorph.engines.colmap import sfm
from hylomorph.reconstruction import camera_export as CE

SAMPLES = sorted(
    (Path(__file__).resolve().parents[1] / "src/hylomorph/resources/sample_photos").glob("*.JPG")
)


def test_nuke_angles_rebuild_the_rotation():
    rng = np.random.default_rng(0)
    for _ in range(20):
        q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
        q *= np.sign(np.linalg.det(q))
        rx, ry, rz = (math.radians(a) for a in CE._euler_zxy(q))
        Rx = np.array(
            [[1, 0, 0], [0, math.cos(rx), -math.sin(rx)], [0, math.sin(rx), math.cos(rx)]]
        )
        Ry = np.array(
            [[math.cos(ry), 0, math.sin(ry)], [0, 1, 0], [-math.sin(ry), 0, math.cos(ry)]]
        )
        Rz = np.array(
            [[math.cos(rz), -math.sin(rz), 0], [math.sin(rz), math.cos(rz), 0], [0, 0, 1]]
        )
        assert np.allclose(Rz @ Rx @ Ry, q, atol=1e-9)


@pytest.mark.skipif(
    not sfm.is_available() or len(SAMPLES) < 100, reason="needs pycolmap and the sample photos"
)
def test_exported_cameras_project_like_colmap(tmp_path: Path):
    import pycolmap

    chunk = Chunk(name="c")
    chunk.add_photos(SAMPLES[::3])
    result = sfm.align_photos(
        chunk,
        tmp_path / "a",
        tmp_path / "s",
        settings=sfm.AlignmentSettings(accuracy="Medium", max_num_features=4096),
    )
    out = tmp_path / "export"
    files = CE.export_cameras(
        result.model_dir,
        result.image_dir,
        out,
        CE.ExportCamerasSettings(undistort=True, metres_per_unit=0.01),
    )
    assert {f.name for f in files} >= {
        "cameras.usda",
        "cameras_blender.py",
        "camera.chan",
        "camera_nuke.txt",
    }
    usd = (out / "cameras.usda").read_text()
    assert usd.startswith("#usda 1.0") and usd.count('def Camera "') == result.cameras_aligned + 1
    assert "metersPerUnit = 0.01" in usd and "timeSamples" in usd
    compile((out / "cameras_blender.py").read_text(), "cameras_blender.py", "exec")
    assert len((out / "camera.chan").read_text().splitlines()) == result.cameras_aligned

    # the cameras written for the undistorted photos: pinhole, -Z forward, +Y up
    model = out / "undistorted" / "sparse"
    rec = pycolmap.Reconstruction(model)
    shots = {s.name: s for s in CE.shots_from_model(model, None)}
    errors = []
    for point in list(rec.points3D.values())[:300]:
        for element in point.track.elements[:2]:
            image = rec.images[element.image_id]
            expected = np.asarray(image.points2D[element.point2D_idx].xy)
            shot = shots[image.name]
            p = np.linalg.inv(shot.world_from_cam) @ np.r_[point.xyz, 1.0]
            got = np.array(
                [shot.cx + shot.focal_px * p[0] / -p[2], shot.cy - shot.focal_px * p[1] / -p[2]]
            )
            errors.append(np.linalg.norm(got - expected))
    assert np.median(errors) < 1.5  # pixels: the reprojection error, nothing more
