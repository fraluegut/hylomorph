"""Accuracy report: footprints and hulls, and a PDF from report data."""

from __future__ import annotations

import numpy as np
import pytest
from PySide6.QtWidgets import QApplication

from hylomorph.core import accuracy
from hylomorph.ui import accuracy_report


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


def test_convex_hull():
    rng = np.random.default_rng(0)
    pts = rng.uniform(-1, 1, (500, 2))
    pts = np.vstack([pts, [[-2, -2], [2, -2], [2, 2], [-2, 2]]])
    hull = accuracy.convex_hull(pts)
    assert {tuple(p) for p in hull} == {(-2, -2), (2, -2), (2, 2), (-2, 2)}


def _data(gcp: dict | None) -> accuracy.ReportData:
    rng = np.random.default_rng(1)
    overlap = rng.integers(0, 12, (40, 60)).astype(np.int32)
    model = accuracy.CameraModel(
        "OPENCV",
        (4000, 3000),
        20,
        3000.0,
        [("fx", 3000.0), ("k1", -0.01)],
        [
            (x, y, (x - 2000) * 1e-3, (y - 1500) * 1e-3)
            for x in range(0, 4001, 500)
            for y in range(0, 3001, 500)
        ],
    )
    cams = rng.uniform(0, 100, (20, 2))
    return accuracy.ReportData(
        "Project",
        "Chunk 1",
        "2026-12-03 12:00",
        "m",
        "WGS 84 / UTM zone 30N",
        20,
        20,
        60.0,
        0.015,
        9000.0,
        5000,
        21000,
        0.4,
        0.55,
        4.2,
        overlap,
        (0.0, 0.0, 120.0, 80.0),
        cams,
        [model],
        rng.normal(0, 1.5, (20, 3)),
        [f"p{i}" for i in range(20)],
        [1.5, 1.4, 1.6, 2.0, 2.6],
        gcp,
        None,
        None,
        1_000_000,
        None,
        [{"stage": "Align Photos", "settings": {"accuracy": "High"}, "started": "2026-12-03"}],
    )


def test_pdf_from_report_data(app, tmp_path):
    gcp = {
        "crs_name": "UTM 30N",
        "control_count": 3,
        "check_count": 1,
        "control_rmse": [0.01, 0.01, 0.02, 0.025],
        "check_rmse": [0.02, 0.01, 0.03, 0.037],
        "results": [
            {
                "label": f"G{i}",
                "kind": "control" if i < 3 else "check",
                "error": [0.01, -0.01, 0.02],
                "estimated": [10.0 * i, 5.0 * i, 1.0],
                "projections": 6,
                "error_px": 0.6,
            }
            for i in range(4)
        ],
    }
    html, figures = accuracy_report.build(_data(gcp))
    assert "Ground Control" in html and "Check points" in html and "RMSE" in html
    assert {"overlap", "dist0", "cameras", "gcp"} <= set(figures)
    path = accuracy_report.write_pdf(_data(gcp), tmp_path / "r.pdf")
    head = path.read_bytes()
    assert head.startswith(b"%PDF") and len(head) > 20_000
    # Without GCP or GPS the sections are left out, not empty.
    html, figures = accuracy_report.build(_data(None))
    assert "Ground Control" not in html
