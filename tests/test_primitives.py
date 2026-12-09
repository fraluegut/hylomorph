import numpy as np

from hylomorph.reconstruction import primitives as pr


def _wall_with_bump(n: int = 60_000, seed: int = 0):
    """A 2 x 1 wall (plane y = 0) with a 5 cm boss and 2 mm of noise,
    plus a floor (z = 0) in front of it."""
    rng = np.random.default_rng(seed)
    x, z = rng.uniform(0, 2, n), rng.uniform(0.05, 1, n)
    y = np.where((x - 1) ** 2 + (z - 0.5) ** 2 < 0.04, 0.05, 0.0) + rng.normal(0, 0.002, n)
    wall = np.stack([x, y, z], 1)
    floor = np.stack(
        [rng.uniform(0, 2, n // 2), rng.uniform(-1, 0, n // 2), rng.normal(0, 0.002, n // 2)], 1
    )
    xyz = np.concatenate([wall, floor])
    rgb = np.full((len(xyz), 3), 128, np.uint8)
    return xyz, rgb


def test_planes_and_relief_rebuild_the_cloud():
    xyz, rgb = _wall_with_bump()
    up = np.array([0.0, 0.0, 1.0])
    segmentation = pr.detect_planes(xyz, up, threshold=0.02)
    assert {s.kind for s in segmentation.surfaces} >= {"wall", "top"}
    model = pr.parametrize(xyz, rgb, segmentation, up, cell=0.02, step=0.001)
    assert len(model.rest_xyz) < 0.05 * len(xyz)  # the boss is relief, not loose points
    rebuilt, colour = model.points()
    assert colour is not None and len(colour) == len(rebuilt)
    error = pr.compare(xyz, rebuilt)
    assert error["p95"] < 0.02  # within about a cell
    thin, _ = pr.thinned(xyz, rgb, 0.02)
    assert len(model.to_bytes()) < thin.astype(np.float32).nbytes


def test_duplicate_planes_are_merged():
    xyz, _ = _wall_with_bump(seed=1)
    segmentation = pr.detect_planes(xyz, np.array([0.0, 0.0, 1.0]), threshold=0.004)
    offsets = sorted(round(s.offset, 2) for s in segmentation.surfaces if s.kind == "wall")
    assert len(offsets) == len(set(offsets))


def test_no_point_is_lost_by_more_than_max_error():
    """An overhang (a shelf 10 cm out over the wall) is a second layer
    over the same cells: it must stay as loose points, not be averaged in."""
    xyz, rgb = _wall_with_bump(seed=2)
    rng = np.random.default_rng(2)
    shelf = np.stack(
        [
            rng.uniform(0.2, 0.6, 4000),
            rng.uniform(0.06, 0.10, 4000),
            np.full(4000, 0.8) + rng.normal(0, 0.002, 4000),
        ],
        1,
    )
    xyz = np.concatenate([xyz, shelf])
    rgb = np.concatenate([rgb, np.full((len(shelf), 3), 200, np.uint8)])
    up = np.array([0.0, 0.0, 1.0])
    segmentation = pr.detect_planes(xyz, up, threshold=0.02)
    model = pr.parametrize(xyz, rgb, segmentation, up, cell=0.02, step=0.001, max_error=0.02)
    rebuilt, _ = model.points()
    error = pr.compare(xyz, rebuilt)
    assert error["max"] < 0.04  # a cell diagonal plus the bound, not the 10 cm of the shelf


def test_bytes_round_trip():
    xyz, rgb = _wall_with_bump(seed=3)
    up = np.array([0.0, 0.0, 1.0])
    model = pr.parametrize(
        xyz, rgb, pr.detect_planes(xyz, up, threshold=0.02), up, cell=0.02, step=0.001
    )
    back = pr.Parametric.from_bytes(model.to_bytes(colour_quality=None))
    assert [p.kind for p in back.patches] == [p.kind for p in model.patches]
    a, ca = model.points()
    b, cb = back.points()
    assert np.allclose(a, b, atol=1e-5)
    assert (
        np.abs(ca.astype(int) - cb.astype(int)).max() <= 2
    )  # lossless WebP (YUV rounding at most)


def test_outline_of_a_frame_is_a_polygon_with_a_hole():
    """A 1 x 1 m plate with a 40 cm window: one outer ring of ~4 corners
    and one hole, in plane units."""
    cell = 0.01
    height = np.zeros((100, 100), np.int16)
    height[30:70, 30:70] = pr.EMPTY
    patch = pr.Patch(
        0,
        "wall",
        np.zeros(3),
        np.array([1.0, 0, 0]),
        np.array([0, 0, 1.0]),
        np.array([0, -1.0, 0]),
        cell,
        0.001,
        height,
    )
    shapes = patch.outlines()
    assert len(shapes) == 1
    outer, holes = shapes[0]
    assert 4 <= len(outer) <= 6 and len(holes) == 1
    assert np.allclose(outer.min(0), 0.0, atol=0.02) and np.allclose(outer.max(0), 1.0, atol=0.02)
    assert np.allclose(holes[0].min(0), 0.3, atol=0.02) and np.allclose(
        holes[0].max(0), 0.7, atol=0.02
    )


def test_snap_makes_a_leaning_wall_plumb_and_the_lean_stays_in_the_relief():
    """A wall leaning ~2.9 degrees next to a level floor: snapped, the wall's
    plane is plumb, and the rebuilt points still lean (relief keeps it)."""
    rng = np.random.default_rng(4)
    n = 20_000
    x, z = rng.uniform(0, 2, n), rng.uniform(0, 2, n)
    wall = np.stack([x, 0.05 * z + rng.normal(0, 0.002, n), z], 1)
    floor = np.stack([rng.uniform(0, 2, n), rng.uniform(-3, 0, n), rng.normal(0, 0.002, n)], 1)
    xyz = np.concatenate([wall, floor])
    up = np.array([0.0, 0.0, 1.0])
    leaning = pr.detect_planes(xyz, up, threshold=0.2)
    plumb = pr.detect_planes(xyz, up, threshold=0.2, snap_deg=5.0)

    def tilt(segmentation, vertical):
        return max(abs(s.normal @ vertical) for s in segmentation.surfaces if s.kind == "wall")

    assert tilt(leaning, up) > 0.03
    vertical = pr.refine_up(plumb.surfaces, up)  # floor and wall both vote
    assert tilt(plumb, vertical) < 1e-4
    assert all(abs(s.normal @ vertical) > 1 - 1e-8 for s in plumb.surfaces if s.kind != "wall")
    model = pr.parametrize(xyz, None, plumb, up, cell=0.02, step=0.001)
    assert pr.compare(xyz, model.points()[0])["p95"] < 0.02


def test_rectangle_shape_is_four_corners_square_to_the_axes():
    cell = 0.01
    height = np.full((100, 100), pr.EMPTY, np.int16)
    yy, xx = np.mgrid[:100, :100]
    height[(yy > 10) & (yy < 80) & (xx > 20) & (xx < 70) & ((xx + yy) % 17 != 0)] = (
        0  # ragged, with pinholes
    )
    height[10:14, 40:45] = 0  # a bump on the top edge
    patch = pr.Patch(
        0,
        "wall",
        np.zeros(3),
        np.array([1.0, 0, 0]),
        np.array([0, 0, 1.0]),
        np.array([0, -1.0, 0]),
        cell,
        0.001,
        height,
    )
    ((outer, holes),) = patch.outlines(shape="rectangle")
    assert len(outer) == 4 and not holes
    assert len(np.unique(outer[:, 0].round(6))) == 2 and len(np.unique(outer[:, 1].round(6))) == 2


def test_higher_levels_are_simpler():
    xyz = _facade(seed=8)
    up = np.array([0.0, 0.0, 1.0])
    counts = []
    for level in (1, 5):
        result = pr.simplify(
            xyz, None, up, level, cell=0.03, spacing=0.014, viewpoint=np.array([2.0, -5.0, 1.5])
        )
        counts.append(
            (
                len(result.patches),
                sum(len(o) + sum(len(h) for h in hs) for ps in result.shapes for o, hs in ps),
            )
        )
    assert counts[1][0] <= counts[0][0] and counts[1][1] < counts[0][1]


def test_plumb_comes_from_the_planes_not_the_cameras():
    """Cameras say up is 4 degrees off; a floor and two walls say where it is."""
    from hylomorph.reconstruction import segmentation as seg

    true_up = np.array([0.0, 0.0, 1.0])
    a = np.radians(4.0)
    camera_up = np.array([np.sin(a), 0.0, np.cos(a)])
    surfaces = [
        seg.Surface(0, "ground", true_up, 0.0, area=10.0),
        seg.Surface(1, "wall", np.array([0.0, 1.0, 0.0]), 0.0, area=6.0),
        seg.Surface(2, "wall", np.array([1.0, 0.0, 0.0]), 0.0, area=4.0),
    ]
    assert np.allclose(pr.refine_up(surfaces, camera_up), true_up, atol=1e-6)


def _facade(seed: int = 6):
    """Wall y = 0 (x 0-4, z 0.1-3) with a door opening (x 1.5-2.5, z < 2.2),
    the door leaf 0.5 behind it, a sign 5 cm in front (x 0.2-0.8, z 1-1.6)
    hiding the wall, an unseen patch (x 3-3.5, z 1-2), and a floor z = 0
    that stops 15 cm short of the wall. Cameras at y = -5."""
    rng = np.random.default_rng(seed)

    def sheet(n, x, y, z):
        return np.stack(
            [x(rng.uniform(0, 1, n)), y(rng.uniform(0, 1, n)), z(rng.uniform(0, 1, n))], 1
        )

    wall = sheet(60_000, lambda t: 4 * t, lambda t: 0 * t, lambda t: 0.1 + 2.9 * t)
    x, z = wall[:, 0], wall[:, 2]
    door_hole = (x > 1.5) & (x < 2.5) & (z < 2.2)
    behind_sign = (x > 0.2) & (x < 0.8) & (z > 1.0) & (z < 1.6)
    unseen = (x > 3.0) & (x < 3.5) & (z > 1.0) & (z < 2.0)
    wall = wall[~(door_hole | behind_sign | unseen)]
    door = sheet(12_000, lambda t: 1.5 + t, lambda t: 0.5 + 0 * t, lambda t: 2.2 * t)
    sign = sheet(3_000, lambda t: 0.2 + 0.6 * t, lambda t: -0.05 + 0 * t, lambda t: 1.0 + 0.6 * t)
    floor = sheet(40_000, lambda t: 4 * t, lambda t: -0.15 - 1.85 * t, lambda t: 0 * t)
    return np.concatenate([wall, door, sign, floor])


def _covers(patch, footprint, point):
    d = np.asarray(point) - patch.origin
    c, r = int(d @ patch.u / patch.cell), int(d @ patch.v / patch.cell)
    return bool(footprint.mask[r, c]), bool(footprint.synthetic[r, c])


def test_connect_fills_unseen_wall_keeps_the_door_open_and_joins_the_floor():
    xyz = _facade()
    up = np.array([0.0, 0.0, 1.0])
    segmentation = pr.detect_planes(xyz, up, threshold=0.02, min_share=0.002)
    model = pr.parametrize(xyz, None, segmentation, up, cell=0.02, step=0.001)
    patches, footprints = pr.connect(
        model.patches, bridge=0.3, viewpoint=np.array([2.0, -5.0, 1.5]), threshold=0.02
    )
    walls = [i for i, p in enumerate(patches) if p.kind == "wall" and abs(p.origin[1]) < 0.01]
    floors = [i for i, p in enumerate(patches) if p.kind != "wall"]
    assert len(walls) == 1 and len(floors) == 1
    w, f = walls[0], floors[0]
    wall, foot = patches[w], footprints[w]
    assert _covers(wall, foot, (3.25, 0, 1.5)) == (True, True)  # unseen: filled
    assert _covers(wall, foot, (0.5, 0, 1.3)) == (True, True)  # behind the sign: filled
    assert _covers(wall, foot, (2.0, 0, 1.0))[0] is False  # the door opening stays open
    assert _covers(wall, foot, (1.0, 0, 0.03)) == (True, True)  # wall grown down to the floor
    floor, ffoot = patches[f], footprints[f]
    assert _covers(floor, ffoot, (1.0, -0.03, 0)) == (True, True)  # floor grown up to the wall
    d = np.array([1.0, 0.05, 0.0]) - floor.origin  # but not through it
    c, r = int(d @ floor.u / floor.cell), int(d @ floor.v / floor.cell)
    inside = 0 <= r < ffoot.mask.shape[0] and 0 <= c < ffoot.mask.shape[1]
    assert not (inside and ffoot.mask[r, c])


def test_a_fin_cuts_the_wall_only_where_it_stands():
    """A fin (x = 2, sticking 50 cm out, z < 1) on a wall: the fin's RANSAC
    slab also catches a strip of the wall at x = 2 all the way up, which
    must not cut the wall above the fin."""
    rng = np.random.default_rng(7)
    wall = np.stack([rng.uniform(0, 4, 60_000), np.zeros(60_000), rng.uniform(0, 3, 60_000)], 1)
    fin = np.stack([np.full(6_000, 2.0), rng.uniform(-0.5, 0, 6_000), rng.uniform(0, 1, 6_000)], 1)
    xyz = np.concatenate([wall, fin])
    up = np.array([0.0, 0.0, 1.0])
    segmentation = pr.detect_planes(xyz, up, threshold=0.03, min_share=0.002)
    model = pr.parametrize(xyz, None, segmentation, up, cell=0.02, step=0.001)
    patches, footprints = pr.connect(
        model.patches, bridge=0.3, viewpoint=np.array([2.0, -5.0, 1.5]), threshold=0.03
    )
    w = max(range(len(patches)), key=lambda i: abs(patches[i].normal[1]) * footprints[i].mask.sum())
    for x in (1.85, 1.95, 2.05, 2.15):
        assert _covers(patches[w], footprints[w], (x, 0, 2.5))[0], x


def test_a_box_on_the_wall_does_not_cut_it():
    """A 40 cm box standing 20 cm out of a wall: its top meets the wall
    along a line with wall above and below; the wall stays whole."""
    rng = np.random.default_rng(9)
    wall = np.stack([rng.uniform(0, 4, 60_000), np.zeros(60_000), rng.uniform(0, 3, 60_000)], 1)
    wall = wall[
        ~((wall[:, 0] > 1.8) & (wall[:, 0] < 2.2) & (wall[:, 2] > 1.2) & (wall[:, 2] < 1.6))
    ]
    top = np.stack(
        [rng.uniform(1.8, 2.2, 3_000), rng.uniform(-0.2, 0, 3_000), np.full(3_000, 1.6)], 1
    )
    front = np.stack(
        [rng.uniform(1.8, 2.2, 3_000), np.full(3_000, -0.2), rng.uniform(1.2, 1.6, 3_000)], 1
    )
    xyz = np.concatenate([wall, top, front])
    up = np.array([0.0, 0.0, 1.0])
    segmentation = pr.detect_planes(xyz, up, threshold=0.03, min_share=0.002)
    model = pr.parametrize(xyz, None, segmentation, up, cell=0.02, step=0.001)
    patches, footprints = pr.connect(
        model.patches, bridge=0.3, viewpoint=np.array([2.0, -5.0, 1.5]), threshold=0.03
    )
    w = max(range(len(patches)), key=lambda i: abs(patches[i].normal[1]) * footprints[i].mask.sum())
    for x, z in ((1.0, 1.55), (1.0, 1.65), (3.0, 1.6), (2.0, 1.4)):  # beside the box, and behind it
        assert _covers(patches[w], footprints[w], (x, 0, z))[0], (x, z)


def test_a_wall_grows_until_it_meets_the_next_one():
    """Front wall (y = 0) seen only for x < 2.4; side wall (x = 3) seen
    from y = 0 back. The front wall is extended to x = 3, and no further."""
    rng = np.random.default_rng(10)
    front = np.stack([rng.uniform(0, 2.4, 50_000), np.zeros(50_000), rng.uniform(0, 3, 50_000)], 1)
    side = np.stack([np.full(30_000, 3.0), rng.uniform(0, 2, 30_000), rng.uniform(0, 3, 30_000)], 1)
    xyz = np.concatenate([front, side])
    up = np.array([0.0, 0.0, 1.0])
    model = pr.parametrize(
        xyz, None, pr.detect_planes(xyz, up, threshold=0.03), up, cell=0.02, step=0.001
    )
    patches, footprints = pr.connect(
        model.patches,
        bridge=0.3,
        threshold=0.03,
        coverage=0.3,
        bounds=(np.array([-0.5, -1.0, -0.2]), np.array([4.0, 2.5, 3.2])),
    )
    w = max(range(len(patches)), key=lambda i: abs(patches[i].normal[1]))
    assert _covers(patches[w], footprints[w], (2.8, 0, 1.5)) == (True, True)  # grown across the gap
    d = np.array([3.3, 0, 1.5]) - patches[w].origin  # but cut at the side wall
    c, r = int(d @ patches[w].u / patches[w].cell), int(d @ patches[w].v / patches[w].cell)
    assert not footprints[w].mask[r, c]


def test_an_opening_framed_by_jambs_and_lintel_stays_open_by_itself():
    """A wall with a 1 x 2 m opening whose jambs and lintel (30 cm deep)
    were scanned; nothing behind, no viewpoint: the face inside the frame
    has no points, so it is left open."""
    rng = np.random.default_rng(11)
    wall = np.stack([rng.uniform(0, 4, 80_000), np.zeros(80_000), rng.uniform(0, 3, 80_000)], 1)
    wall = wall[~((wall[:, 0] > 1.5) & (wall[:, 0] < 2.5) & (wall[:, 2] < 2.0))]
    jambs = [
        np.stack([np.full(6_000, x), rng.uniform(0, 0.3, 6_000), rng.uniform(0, 2, 6_000)], 1)
        for x in (1.5, 2.5)
    ]
    lintel = np.stack(
        [rng.uniform(1.5, 2.5, 4_000), rng.uniform(0, 0.3, 4_000), np.full(4_000, 2.0)], 1
    )
    xyz = np.concatenate([wall, *jambs, lintel])
    up = np.array([0.0, 0.0, 1.0])
    model = pr.parametrize(
        xyz,
        None,
        pr.detect_planes(xyz, up, threshold=0.02, min_share=0.002),
        up,
        cell=0.02,
        step=0.001,
    )
    patches, footprints = pr.connect(model.patches, bridge=0.3, threshold=0.02, coverage=0.3)
    w = max(range(len(patches)), key=lambda i: abs(patches[i].normal[1]) * footprints[i].mask.sum())
    assert _covers(patches[w], footprints[w], (2.0, 0, 1.0))[0] is False  # the opening
    assert _covers(patches[w], footprints[w], (2.0, 0, 2.5))[0] is True  # wall above the lintel
    assert _covers(patches[w], footprints[w], (1.0, 0, 1.0))[0] is True  # wall beside it


def test_a_sign_nothing_cuts_keeps_its_own_outline():
    """A 60 x 60 cm sign 5 cm off a wall: no plane cuts it, so its face is
    its whole plane; it must stay a 60 cm square, not vanish or fill."""
    xyz = _facade(seed=12)
    up = np.array([0.0, 0.0, 1.0])
    model = pr.parametrize(
        xyz,
        None,
        pr.detect_planes(xyz, up, threshold=0.01, min_share=0.002),
        up,
        cell=0.02,
        step=0.001,
    )
    patches, footprints = pr.connect(
        model.patches,
        bridge=0.3,
        viewpoint=np.array([2.0, -5.0, 1.5]),
        threshold=0.01,
        coverage=0.3,
    )
    s = [
        i
        for i, p in enumerate(patches)
        if abs(p.normal[1]) > 0.9
        and abs(p.normal @ (p.origin - np.array([0.0, -0.05, 0.0]))) < 0.01
    ]
    assert len(s) == 1
    sign, foot = patches[s[0]], footprints[s[0]]
    assert _covers(sign, foot, (0.5, -0.05, 1.3))[0]
    area = foot.mask.sum() * sign.cell**2
    assert 0.3 < area < 0.6


def test_a_plane_does_not_grow_into_empty_space():
    """The door leaf 50 cm behind the wall has no neighbour beside it: it
    must not spread sideways behind the wall to the edge of the scene."""
    xyz = _facade(seed=13)
    up = np.array([0.0, 0.0, 1.0])
    model = pr.parametrize(
        xyz,
        None,
        pr.detect_planes(xyz, up, threshold=0.02, min_share=0.002),
        up,
        cell=0.02,
        step=0.001,
    )
    patches, footprints = pr.connect(
        model.patches,
        bridge=0.3,
        viewpoint=np.array([2.0, -5.0, 1.5]),
        threshold=0.02,
        coverage=0.15,
    )
    d = [
        i
        for i, p in enumerate(patches)
        if abs(p.normal[1]) > 0.9 and abs(p.normal @ (p.origin - np.array([0.0, 0.5, 0.0]))) < 0.01
    ]
    assert len(d) == 1
    area = footprints[d[0]].mask.sum() * patches[d[0]].cell ** 2
    assert (
        area < 2.2 * 1.0 * 1.6
    )  # the 1 x 2.2 m leaf, give or take the bridge; not the 4 x 3 m scene
