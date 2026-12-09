"""The logo and the application icon are shipped and load."""

from __future__ import annotations

import xml.etree.ElementTree as ET

from hylomorph.ui import branding


def test_logo_files_are_valid_svg():
    for path in (branding.mark_path(), branding.logo_path(True), branding.logo_path(False)):
        root = ET.parse(path).getroot()
        assert root.tag.endswith("svg") and root.get("viewBox")
        assert len(root.findall(".//{http://www.w3.org/2000/svg}path")) >= 7  # 4 swooshes, 3 dots
    _x, _y, w, h = map(float, ET.parse(branding.mark_path()).getroot().get("viewBox").split())
    assert w == h  # the icon is square


def test_icon_and_logo_render(qtbot):
    icon = branding.app_icon()
    assert {16, 32, 256} <= {s.width() for s in icon.availableSizes()}
    pixmap = branding.logo_pixmap(300, dark=True)
    assert pixmap.width() == 300 and 60 < pixmap.height() < 90
    image = pixmap.toImage()
    assert (
        not image.isNull()
        and max(image.pixelColor(x, image.height() // 2).alpha() for x in range(0, 300, 5)) == 255
    )
