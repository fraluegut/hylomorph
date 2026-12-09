"""Ground control: triangulation, the control fit and its checkpoints,
coordinate import, and the map frame the fit gives."""

from types import SimpleNamespace

import numpy as np

from hylomorph.core import gcp
from hylomorph.reconstruction import mapping


def test_triangulate_rays_meet_at_the_point():
    point = np.array([1.0, 2.0, 3.0])
    centres = np.array([[0, 0, 10.0], [5, 0, 10.0], [0, 5, 9.0], [-3, -2, 12.0]])
    directions = point - centres
    found, miss = gcp.triangulate(centres, directions)
    assert np.allclose(found, point, atol=1e-9)
    assert miss.max() < 1e-9


def _rotation(deg: float) -> np.ndarray:
    a = np.radians(deg)
    return np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])


def test_fit_recovers_the_similarity_and_reports_checkpoints_apart():
    rng = np.random.default_rng(0)
    cloud = rng.uniform(-50, 50, (8, 3))
    s, r, t = 2.5, _rotation(30), np.array([431000.0, 4581000.0, 95.0])
    survey = s * cloud @ r.T + t
    markers, located = [], {}
    for k, (c, x) in enumerate(zip(cloud, survey, strict=True)):
        kind = gcp.CONTROL if k < 5 else gcp.CHECK
        position = x + (np.array([0, 0, 0.3]) if k == 7 else 0)  # a checkpoint surveyed 30 cm off
        markers.append(
            gcp.Marker(f"m{k}", f"P{k}", kind, position.tolist(), None, True, {"a": [0, 0]})
        )
        located[f"m{k}"] = (c, 0.5)
    markers.append(gcp.Marker("x", "unplaced", gcp.CONTROL, survey[0].tolist(), None, True, {}))
    located["x"] = (None, None)
    fit, results = gcp.fit(markers, located, 32630, "UTM 30N", "model")
    assert fit is not None
    assert abs(fit.scale - s) < 1e-9
    assert np.allclose(fit.rotation, r, atol=1e-9)
    assert np.allclose(fit.apply(cloud), survey, atol=1e-6)
    assert fit.control_count == 5 and fit.check_count == 3
    assert fit.control_rmse[3] < 1e-6  # the control fits exactly
    assert abs(fit.check_rmse[2] - 0.3 / np.sqrt(3)) < 1e-6  # only the bad checkpoint, only in Z
    assert results[-1].estimated is None and results[-1].error is None
    # Round trip through the project file.
    again = gcp.GcpFit.from_json(fit.to_json())
    assert np.allclose(again.apply(cloud), survey, atol=1e-6)


def test_fit_needs_three_control_markers():
    markers = [
        gcp.Marker(f"m{k}", f"P{k}", gcp.CONTROL, [k, 0, 0], None, True, {}) for k in range(2)
    ]
    located = {m.id: (np.array([k, 0.0, 0.0]), None) for k, m in enumerate(markers)}
    fit, results = gcp.fit(markers, located, None, "Local", "model")
    assert fit is None and len(results) == 2


def test_parse_csv_variants():
    comma = "label,x,y,z\n# survey\nGCP1, 431000.12, 4581000.5, 95.2\nGCP2,431010,4581010,96,0.02\n"
    rows = gcp.parse_csv(comma)
    assert rows == [
        ("GCP1", 431000.12, 4581000.5, 95.2, None),
        ("GCP2", 431010.0, 4581010.0, 96.0, 0.02),
    ]
    semicolon = "nombre;x;y;z\nA;431000,5;4581000,25;95,1\n"
    assert gcp.parse_csv(semicolon) == [("A", 431000.5, 4581000.25, 95.1, None)]
    spaces = "A  1.0  2.0  3.0\nB 4 5 6\n"
    assert [r[:4] for r in gcp.parse_csv(spaces)] == [("A", 1.0, 2.0, 3.0), ("B", 4.0, 5.0, 6.0)]


def test_geographic_to_utm():
    e, n, h, epsg = gcp.geographic_to_utm(40.4168, -3.7038, 650.0)  # Madrid
    assert epsg == 32630
    assert abs(e - 440291) < 5 and abs(n - 4474254) < 5 and h == 650.0
    assert "zone 30N" in gcp.crs_label(epsg)


def test_map_frame_prefers_the_fit_on_the_current_alignment():
    r = _rotation(10)
    data = gcp.GcpFit(
        2.0,
        r.tolist(),
        [100.0, 200.0, 5.0],
        32630,
        "UTM 30N",
        "model_a",
        [0.01, 0.01, 0.02, 0.025],
        None,
        4,
        0,
    ).to_json()
    chunk = SimpleNamespace(gcp_fit=data, sparse_model_dir="model_a", metres_per_unit=None)
    frame = mapping.map_frame(chunk, None, (np.eye(3), np.zeros(3)))
    assert frame.epsg == 32630 and frame.units == "m"
    assert np.allclose(frame.to_plane(np.array([[1.0, 0, 0]])), 2.0 * r[:, 0] + [100, 200, 5])
    chunk.sparse_model_dir = "model_b"  # realigned: the fit no longer applies
    assert mapping.gcp_frame(chunk) is None
