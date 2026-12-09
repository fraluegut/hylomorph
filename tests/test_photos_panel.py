"""Photos panel: column filters, one selection for both views, mask
overlays; per-photo stats; themes."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from PIL import Image as PILImage
from PySide6.QtWidgets import QApplication

from hylomorph.core.chunk import Chunk
from hylomorph.ui import theme
from hylomorph.ui.panels import photos_panel as PP


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


def _chunk(tmp_path: Path, count: int = 5) -> Chunk:
    paths = []
    for i in range(count):
        path = tmp_path / f"IMG_{i}.jpg"
        PILImage.new("RGB", (80 + 40 * i, 60), (30 * i, 90, 120)).save(path)
        paths.append(path)
    chunk = Chunk(name="c")
    chunk.add_photos(paths)
    return chunk


def test_filter_syntax():
    assert PP.matches(">0.5", 0.7, True) and not PP.matches(">0.5", 0.3, True)
    assert (
        PP.matches("<=2", 2.0, True)
        and PP.matches("1..3", 2.5, True)
        and not PP.matches("3..1", 0.5, True)
    )
    assert PP.matches("=40", 40, True) and not PP.matches(">1", None, True)
    assert PP.matches("fc63", "DJI FC6310", False) and not PP.matches("canon", "DJI FC6310", False)
    assert PP.matches("12", 3120, True)  # no operator: text anywhere
    assert PP.matches("", None, False)


def test_details_filters_and_shared_selection(app, tmp_path: Path):
    chunk = _chunk(tmp_path)
    panel = PP.PhotosPanel()
    panel.refresh(chunk)
    assert panel.proxy.rowCount() == 5
    ids = sorted(chunk.images, key=lambda i: chunk.images[i].name)
    from hylomorph.core.photo_stats import PhotoStats

    panel.set_stats(
        {image_id: PhotoStats(100 * k, 0.2 * k, 3.0, 0.01, 10.0) for k, image_id in enumerate(ids)},
        "m",
    )
    panel.set_mode("details")
    error = PP.KEYS.index("error")
    panel.filters.edits[error].setText(">0.5")
    shown = {panel.proxy.index(r, 0).data(PP.ID_ROLE) for r in range(panel.proxy.rowCount())}
    assert shown == set(ids[3:])  # errors 0.6 and 0.8
    panel.quick.setText("IMG_4")
    assert panel.proxy.rowCount() == 1

    seen = []
    panel.selection_changed.connect(seen.append)
    panel.select_ids([ids[0]])  # hidden by the filters: they are cleared
    assert panel.proxy.rowCount() == 5 and panel.selected_ids() == [ids[0]] and seen[-1] == [ids[0]]
    panel.set_mode("thumbnails")  # the same selection in the other view
    assert panel.selected_ids() == [ids[0]]
    panel.select_ids(ids[1:3])
    assert set(panel.selected_ids()) == set(ids[1:3]) and "2 selected" in panel.count.text()


def test_mask_overlay_darkens_the_masked_out_part(app, tmp_path: Path):
    from hylomorph.ui import thumbnails

    chunk = _chunk(tmp_path, 1)
    image = next(iter(chunk.images.values()))
    thumbnails.thumbnail(Path(image.path))  # into the cache
    rgb = PP._thumb_rgb(str(image.path))
    assert rgb is not None
    keep = np.ones(rgb.shape[:2], bool)
    keep[:, : rgb.shape[1] // 2] = False
    plain = PP._icon(str(image.path)).pixmap(rgb.shape[1], rgb.shape[0]).toImage()
    masked = (
        PP._icon(str(image.path), keep, masked_key=True)
        .pixmap(rgb.shape[1], rgb.shape[0])
        .toImage()
    )
    left = masked.pixelColor(2, rgb.shape[0] // 2)
    right = masked.pixelColor(rgb.shape[1] - 3, rgb.shape[0] // 2)
    assert left.red() > left.blue() and right == plain.pixelColor(
        rgb.shape[1] - 3, rgb.shape[0] // 2
    )


def test_themes_switch_colours(app):
    light = theme.stylesheet("Light")
    assert theme.THEMES["Light"]["panel"] in light and theme.THEMES["Dark"]["panel"] not in light
    theme.apply(app, "Light")
    assert theme.COLORS["bg"] == theme.THEMES["Light"]["bg"] and theme.current == "Light"
    theme.apply(app, "Dark")
    assert theme.COLORS["bg"] == theme.THEMES["Dark"]["bg"]
