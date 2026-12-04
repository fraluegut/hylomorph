"""Floor plans: walls cut at a height above the ground, thickness from both
faces, openings, squared directions, corners, clutter and roofs left out,
SVG and DXF."""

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
    assert settings.height == pytest.approx(1.5)  # above the ground
    assert np.allclose(np.median(np.abs(data.heights - data.points[:, 2])), 0, atol=0.05)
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


def _house_on_a_slope():
    """A 10 x 8 m house seen from outside (one face per wall), 6 m to a flat
    roof, on ground rising 1 m in 10 (so 1.5 m across the house), with a
    1.5 m high car beside it."""
    rng = np.random.default_rng(1)

    def ground(x):
        return 0.1 * x

    parts = []
    corners = [(0, 0), (10, 0), (10, 8), (0, 8)]
    for k in range(4):
        (ax, ay), (bx, by) = corners[k], corners[(k + 1) % 4]
        n = int(math.dist((ax, ay), (bx, by)) / 0.04) * 150
        t = rng.uniform(0, 1, n)
        x, y = ax + t * (bx - ax), ay + t * (by - ay)
        z = rng.uniform(ground(x), 6.0)
        parts.append(np.c_[x, y, z])
    roof = np.c_[rng.uniform(0, 10, 50000), rng.uniform(0, 8, 50000), np.full(50000, 6.0)]
    gx, gy = rng.uniform(-8, 18, 150000), rng.uniform(-8, 16, 150000)
    outside = ~((gx > 0) & (gx < 10) & (gy > 0) & (gy < 8))
    terrain = np.c_[gx, gy, ground(gx)][outside]
    car = []
    for (ax, ay), (bx, by) in (((12, 2), (16, 2)), ((16, 2), (16, 3.8)), ((16, 3.8), (12, 3.8)), ((12, 3.8), (12, 2))):
        t = rng.uniform(0, 1, 6000)
        x, y = ax + t * (bx - ax), ay + t * (by - ay)
        car.append(np.c_[x, y, ground(x) + rng.uniform(0.2, 1.5, len(t))])
    xyz = np.vstack(parts + [roof, terrain] + car)
    return xyz + rng.normal(0, 0.004, xyz.shape)


def test_house_on_a_slope_follows_the_ground_and_skips_the_car():
    pytest.importorskip("open3d")
    data = PL.prepare(_house_on_a_slope(), MP.MapFrame(np.eye(3), np.zeros(3), "m"))
    lengths = []
    for height in (1.2, 1.8, 2.6):
        plan = PL.floor_plan(data, PL.PlanSettings(height=height))
        assert plan.walls, height
        xs = np.vstack([w.polygon() for w in plan.walls])
        # all four walls, none at the car (x 12 to 16)
        assert xs[:, 0].min() == pytest.approx(-0.2, abs=0.25) and xs[:, 0].max() == pytest.approx(10.2, abs=0.25)
        assert xs[:, 1].min() == pytest.approx(-0.2, abs=0.25) and xs[:, 1].max() == pytest.approx(8.2, abs=0.25)
        lengths.append(plan.total_length)
    # the plan barely changes with the cut height
    assert max(lengths) - min(lengths) < 0.05 * max(lengths)
    assert lengths[0] == pytest.approx(36, rel=0.1)
