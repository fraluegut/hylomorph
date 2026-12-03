"""Floor plans: walls cut at a height, thickness from both faces, openings,
squared directions, corners, SVG and DXF."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

from hylomorph.reconstruction import mapping as MP
from hylomorph.reconstruction import plans as PL


def _face(rng, a, b, z0, z1, step=0.02):
    a, b = np.array(a, float), np.array(b, float)
    n = max(int(np.linalg.norm(b - a) / step), 2)
    t = rng.uniform(0, 1, n * int((z1 - z0) / step))
    z = rng.uniform(z0, z1, len(t))
    xy = a + t[:, None] * (b - a)
    return np.c_[xy, z] + rng.normal(0, 0.003, (len(t), 3))


def _room(angle_deg=20.0):
    """A 6 x 4 m room, walls 0.25 m thick seen from both sides, a 0.9 m door
    in the south wall, a floor; turned by angle_deg."""
    rng = np.random.default_rng(0)
    t = 0.25
    parts = []
    # outer and inner faces of 4 walls
    out = [(-t, -t), (6 + t, -t), (6 + t, 4 + t), (-t, 4 + t)]
    inn = [(0, 0), (6, 0), (6, 4), (0, 4)]
    for ring in (out, inn):
        for k in range(4):
            a, b = ring[k], ring[(k + 1) % 4]
            if k == 0:  # south wall: a door from x = 2.5 to 3.4
                parts.append(_face(rng, a, (2.5, a[1]), 0, 2.6))
                parts.append(_face(rng, (3.4, b[1]), b, 0, 2.6))
            else:
                parts.append(_face(rng, a, b, 0, 2.6))
    floor = np.c_[rng.uniform(-0.3, 6.3, 60000), rng.uniform(-0.3, 4.3, 60000), rng.normal(0, 0.003, 60000)]
    xyz = np.vstack(parts + [floor])
    c, s = math.cos(math.radians(angle_deg)), math.sin(math.radians(angle_deg))
    rot = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
    return xyz @ rot.T, rot


def test_room_plan(tmp_path: Path):
    pytest.importorskip("open3d")
    xyz, rot = _room()
    frame = MP.MapFrame(np.eye(3), np.zeros(3), "m")
    data = PL.prepare(xyz, frame, camera_centres=np.array([[3.0, 2.0, 1.5]]) @ rot.T)
    assert abs(data.floor) < 0.05
    settings = PL.defaults(data)
    assert settings.height == pytest.approx(1.1, abs=0.05)
    plan = PL.floor_plan(data, settings)
    assert plan.main_direction % 90 == pytest.approx(20, abs=1.5)
    measured = [w for w in plan.walls if w.measured]
    assert len(measured) >= 4
    for w in measured:
        assert w.thickness == pytest.approx(0.25, abs=0.04)
    # total centreline length: 2 x (6.25 + 4.25) minus the door, give or take the corners
    assert plan.total_length == pytest.approx(2 * (6.25 + 4.25) - 0.9, rel=0.12)
    assert any(o.width == pytest.approx(0.9, abs=0.1) for o in plan.openings)
    # squared: every wall along the room's axes
    for w in plan.walls:
        ang = math.degrees(math.atan2(w.b[1] - w.a[1], w.b[0] - w.a[0])) % 90
        assert min(abs(ang - 20), abs(ang - 20 - 90), abs(ang - 20 + 90)) < 0.5

    svg = PL.export_svg(plan, tmp_path / "plan.svg", 50, "Room")
    text = svg.read_text()
    assert text.count("<polygon") == len(plan.walls) and "1:50" in text
    dxf = PL.export_dxf(plan, tmp_path / "plan.dxf").read_text()
    assert dxf.count("\nSOLID\n") == len(plan.walls) and dxf.rstrip().endswith("EOF")


def test_cut_above_the_walls_is_empty():
    pytest.importorskip("open3d")
    xyz, _rot = _room(0.0)
    data = PL.prepare(xyz, MP.MapFrame(np.eye(3), np.zeros(3), "m"))
    plan = PL.floor_plan(data, PL.PlanSettings(height=3.5))
    assert plan.walls == []
