"""Documents in tabs, and a Drawing Studio kept and opened again."""

from __future__ import annotations

import numpy as np
from PySide6.QtWidgets import QLabel, QWidget
from test_stratigraphy import SCALE, H, W, _scene

from hylomorph.reconstruction import drawing_studio as ds
from hylomorph.reconstruction import studio_session
from hylomorph.ui.documents import DocumentTabs, ImagePage


def test_tabs_open_once_keep_the_model_and_close(qtbot):
    home = QWidget()
    tabs = DocumentTabs(home)
    qtbot.addWidget(tabs)
    a = tabs.open("photo:1", ImagePage(np.zeros((20, 30, 3), np.uint8), "one"), "One")
    again = tabs.open("photo:1", QLabel("duplicate"), "One")
    assert again is a and tabs.count() == 2 and tabs.currentWidget() is a
    tabs.open("map:c", QLabel("map"), "Map")
    tabs.close_tab(0)  # the model never closes
    assert tabs.widget(0) is home
    tabs.close_all()
    assert tabs.count() == 1 and tabs.find("photo:1") is None


def _studio():
    shapes, colour, valid = _scene()
    cam = ds.DrawingCamera(np.eye(3), np.zeros(3), "orthographic", W, H, SCALE)
    nan = np.full((H, W), np.nan)
    render = ds.Render(
        cam,
        valid,
        nan.copy(),
        nan.copy(),
        np.zeros((H, W, 3), np.float32),
        np.zeros((H, W, 3)),
        colour,
        np.full((H, W), SCALE),
    )
    layers = ds.Layers(
        render,
        [np.array([[0, 0], [10, 0]])],
        [],
        [np.array([[0, 0], [0, 10]])],
        None,
        ds.StudioSettings(),
    )
    layers.set_shapes(shapes)
    view = ds.ViewSpec(np.eye(3), np.zeros(3), np.array([0, 0, 1.0]))
    studio = ds.Studio(None, layers, view, np.full((H, W), 0.25, np.float32), (200.0, 30.0))
    layers.strat = ds.group_studio_units(studio)
    return studio


def test_studio_kept_and_opened_again(tmp_path):
    studio = _studio()
    look = ds.Look(photo=0.4, selected_unit=2, elements={"Plaque": 0.0})
    studio_session.save(studio, look, tmp_path)
    assert studio_session.exists(tmp_path)
    again, look2 = studio_session.load(tmp_path)
    assert look2.selected_unit == 2 and look2.photo == 0.4 and look2.elements == {"Plaque": 0.0}
    assert again.light_angles == (200.0, 30.0)
    assert len(again.layers.shapes) == len(studio.layers.shapes)
    assert [u.number for u in again.layers.strat.units] == [
        u.number for u in studio.layers.strat.units
    ]
    assert len(again.layers.strat.relations) == len(studio.layers.strat.relations)
    a = ds.compose(studio.layers, studio.darkness, look)
    b = ds.compose(again.layers, again.darkness, look2)
    assert np.abs(a.astype(int) - b).max() <= 2
    # an edit is kept without writing the render again
    base = (tmp_path / "base.npz").stat().st_mtime_ns
    again.layers.strat.delete(again.layers.strat.units[-1].number)
    studio_session.save(again, look2, tmp_path)
    assert (tmp_path / "base.npz").stat().st_mtime_ns == base
    third, _ = studio_session.load(tmp_path)
    assert len(third.layers.strat.units) == len(studio.layers.strat.units) - 1
