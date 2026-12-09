"""Closed shapes: forms fitted, duplicates and crossings dropped, nesting,
and what hiding a shape does to the drawing."""

from __future__ import annotations

import cv2
import numpy as np

from hylomorph.reconstruction import shapes as sh


def _rect(h, w, x0, y0, x1, y1):
    m = np.zeros((h, w), bool)
    m[y0:y1, x0:x1] = True
    return m


def _disc(h, w, cx, cy, r):
    yy, xx = np.mgrid[0:h, 0:w]
    return (xx - cx) ** 2 + (yy - cy) ** 2 <= r * r


def _prop(mask, score=0.9, source="colour"):
    m, box = sh._crop(mask)
    return (m, box, score, source)


def test_forms_rectangle_circle_and_wavy_polygon():
    form, poly = sh.fit_form(_rect(100, 200, 0, 0, 200, 100), (40, 50))
    assert form == "rectangle"
    assert np.allclose(min(poly[:, 0]), 40, atol=1.5) and np.allclose(
        max(poly[:, 1]), 149, atol=1.5
    )
    form, poly = sh.fit_form(_disc(81, 81, 40, 40, 38))
    assert form == "circle"
    # a plate whose top edge waves (as a kick plate): not a rectangle
    m = _rect(160, 300, 0, 0, 300, 160)
    xs = np.arange(300)
    top = (20 + 14 * np.sin(xs / 300 * 6 * np.pi)).astype(int)
    for x in xs:
        m[: top[x], x] = False
    form, poly = sh.fit_form(m)
    assert form == "polygon" and len(poly) > 12


def test_tidy_drops_duplicates_crossings_and_the_background():
    h, w = 400, 600
    valid = np.ones((h, w), bool)
    leaf = _rect(h, w, 100, 50, 250, 350)
    again = _rect(h, w, 102, 52, 251, 349)  # the same leaf, proposed twice
    knob = _disc(h, w, 220, 200, 8)
    crossing = _rect(h, w, 200, 100, 400, 300)  # half on the leaf, half off
    background = valid.copy()
    kept = sh.tidy(
        [
            _prop(leaf, 0.95),
            _prop(again, 0.9),
            _prop(knob, 0.9),
            _prop(crossing, 0.85),
            _prop(background, 0.99),
        ],
        valid,
    )
    boxes = [b for _m, b, _s, _src in kept]
    assert len(kept) == 2
    assert (100, 50, 250, 350) in boxes


def test_nesting_and_owner_map():
    h, w = 300, 300
    door = _rect(h, w, 50, 50, 250, 290)
    leaf = _rect(h, w, 60, 60, 150, 280)
    knob = _disc(h, w, 130, 170, 6)
    shapes = []
    for k, m in enumerate((door, leaf, knob)):
        cm, box = sh._crop(m)
        form, poly = sh.fit_form(cm, box[:2])
        shapes.append(sh.Shape(k, cm, box, poly, form, int(m.sum()), 1.0, "colour"))
    sh.nest(shapes)
    assert shapes[2].parent == 1 and shapes[1].parent == 0 and shapes[0].parent == -1
    owner = sh.owner_map(shapes, (h, w))
    assert (
        owner[170, 130] == 2
        and owner[100, 100] == 1
        and owner[100, 200] == 0
        and owner[10, 10] == -1
    )


def test_hiding_a_shape_hides_what_it_holds():
    from hylomorph.reconstruction import drawing_studio as ds

    h, w = 120, 160
    door = _rect(h, w, 20, 10, 140, 110)
    knob = _disc(h, w, 110, 60, 5)
    shapes = []
    for k, (m, name, kind) in enumerate(
        ((door, "Door leaf", "opening"), (knob, "Knob", "fixture"))
    ):
        cm, box = sh._crop(m)
        form, poly = sh.fit_form(cm, box[:2])
        shapes.append(
            sh.Shape(k, cm, box, poly, form, int(m.sum()), 1.0, "colour", name=name, kind=kind)
        )
    sh.nest(shapes)
    cam = ds.DrawingCamera(np.eye(3), np.zeros(3), "orthographic", w, h, 0.01)
    r = ds.Render(
        cam,
        np.ones((h, w), bool),
        np.zeros((h, w), np.float32),
        np.zeros((h, w), np.float32),
        np.dstack([np.zeros((h, w, 2)), np.ones((h, w))]).astype(np.float32),
        np.zeros((h, w, 3)),
        np.full((h, w, 3), 120, np.uint8),
        np.full((h, w), 0.01, np.float32),
    )
    layers = ds.Layers(r, [], [], [], None, ds.StudioSettings(surface_lines=False, elements=False))
    layers.set_shapes(shapes)
    look = ds.Look(photo=1.0, elements={"Door leaf": 0.0})
    assert layers.shape_visibility(look.elements) == {0: 0.0, 1: 0.0}
    out = ds.compose(layers, None, look)
    assert np.allclose(out[60, 110], ds.PAPER, atol=2)  # the knob went with its door
    assert np.allclose(out[60, 5], 120, atol=2)  # outside the door: the photo
    assert cv2.countNonZero((layers.ink("shapes", look=look) > 0.5).astype(np.uint8)) == 0
