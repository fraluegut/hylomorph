"""Trace the Hylomorph logo (docs/branding/logo-source.png) into SVGs and
render the application icons from them.

    uv run --with potracer python tools/vectorize_logo.py

Writes to src/hylomorph/resources/branding/:

- logo.svg       symbol and name, for light backgrounds
- logo-dark.svg  the same with a light "Hylo", for dark backgrounds
- mark.svg       the symbol alone, square (the icon)
- icon-<n>.png   the icon at 16 to 512 px, and hylomorph.ico (Windows)

The symbol's swooshes keep their shading as a linear gradient each,
fitted to the photo's colours; the dots and the letters are flat. Edges
are traced from the anti-aliased coverage, upsampled, so they are
smooth to sub-pixel accuracy.
"""

from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np
import potrace

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "docs" / "branding" / "logo-source.png"
OUT = ROOT / "src" / "hylomorph" / "resources" / "branding"
ICON_SIZES = (16, 24, 32, 48, 64, 128, 256, 512)
NAME_LIGHT = "#ECEDEF"  # "Hylo" on dark backgrounds

src = cv2.imread(str(SOURCE))
if src is None:
    sys.exit(f"Cannot read {SOURCE}")
img = src[:, :, ::-1].astype(np.float32)
background = np.median(np.r_[img[:20].reshape(-1, 3), img[-20:].reshape(-1, 3)], axis=0)
dist = np.linalg.norm(img - background, axis=2)


def trace(mask: np.ndarray, smooth: float = 1.0) -> str:
    """SVG path data of a shape, from its anti-aliased coverage (distance
    from the background over the shape's core distance) upsampled 4x and
    cut at one half."""
    near = cv2.dilate(mask.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
    core = cv2.erode(mask.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
    full = np.median(dist[core]) if core.any() else dist[mask].max()
    cover = np.where(near, np.clip(dist / full, 0, 1), 0).astype(np.float32)
    cover = np.where(near & ~mask & (dist > 110), 0, cover)  # a neighbouring shape is not this one
    up = cv2.resize(cover, None, fx=4, fy=4, interpolation=cv2.INTER_CUBIC)
    up = cv2.GaussianBlur(up, (0, 0), 1.5) > 0.5
    curves = potrace.Bitmap(~up).trace(
        turdsize=150,
        turnpolicy=potrace.POTRACE_TURNPOLICY_MINORITY,
        alphamax=smooth,
        opticurve=False,
    )  # potracer: False is ink

    def pt(p) -> str:
        return f"{p.x / 4:.2f},{p.y / 4:.2f}"

    parts = []
    for curve in curves:
        d = [f"M{pt(curve.start_point)}"]
        for seg in curve.segments:
            if seg.is_corner:
                d.append(f"L{pt(seg.c)}L{pt(seg.end_point)}")
            else:
                d.append(f"C{pt(seg.c1)} {pt(seg.c2)} {pt(seg.end_point)}")
        parts.append("".join(d) + "Z")
    return "".join(parts)


def hex_colour(c) -> str:
    r, g, b = np.clip(np.round(c), 0, 255).astype(int)
    return f"#{r:02X}{g:02X}{b:02X}"


def mean_colour(mask: np.ndarray) -> str:
    return hex_colour(
        img[cv2.erode(mask.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)].mean(axis=0)
    )


def gradient(mask: np.ndarray, gid: str) -> str:
    """A linear gradient fitted to the shape's colours (least squares),
    along the direction they change fastest."""
    core = cv2.erode(mask.astype(np.uint8), np.ones((7, 7), np.uint8)).astype(bool)
    ys, xs = np.nonzero(core)
    coef, *_ = np.linalg.lstsq(np.c_[np.ones(len(xs)), xs, ys], img[ys, xs], rcond=None)
    g = coef[1:].sum(axis=1)
    u = g / max(np.linalg.norm(g), 1e-9)
    centre = np.array([xs.mean(), ys.mean()])
    t0, t1 = np.percentile((np.c_[xs, ys] - centre) @ u, [2, 98])
    p0, p1 = centre + u * t0, centre + u * t1
    c0, c1 = (coef[0] + coef[1] * p[0] + coef[2] * p[1] for p in (p0, p1))
    return (
        f'<linearGradient id="{gid}" gradientUnits="userSpaceOnUse" x1="{p0[0]:.1f}" y1="{p0[1]:.1f}" '
        f'x2="{p1[0]:.1f}" y2="{p1[1]:.1f}"><stop offset="0" stop-color="{hex_colour(c0)}"/>'
        f'<stop offset="1" stop-color="{hex_colour(c1)}"/></linearGradient>'
    )


ink = dist > 110
count, label, stats, _ = cv2.connectedComponentsWithStats(ink.astype(np.uint8), 8)
width = img.shape[1]
symbol = [
    i for i in range(1, count) if stats[i, 4] > 2000 and stats[i, 0] + stats[i, 2] < 0.3 * width
]
letters = [i for i in range(1, count) if stats[i, 4] > 1000 and stats[i, 0] > 0.28 * width]

# The two upper swooshes touch: split them by colour (watershed from a
# seed in each); the lighter one is drawn over the other, which runs on
# under it.
joined = max(symbol, key=lambda i: stats[i, 4])
both = label == joined
markers = np.zeros(label.shape, np.int32)
markers[~cv2.dilate(both.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)] = 1
for (x, y), r, k in (((310, 180), 12, 2), ((450, 280), 8, 2), ((200, 300), 12, 3)):
    cv2.circle(markers, (x, y), r, k, -1)
split = cv2.watershed(cv2.GaussianBlur(src, (5, 5), 0), markers)
upper = (cv2.GaussianBlur(((split == 2) & both).astype(np.float32), (0, 0), 7) > 0.5) & both

defs, paths = [], []
pieces = [(both, (split == 3) & both), (upper, upper)] + [
    (label == i, label == i) for i in symbol if i != joined
]
for k, (shape, colour_from) in enumerate(pieces):
    if shape.sum() < 5000:  # the dots
        fill = mean_colour(shape)
    else:
        defs.append(gradient(colour_from, f"g{k}"))
        fill = f"url(#g{k})"
    paths.append(f'<path fill="{fill}" d="{trace(shape)}"/>')

text = np.isin(label, letters)
dark = text & ((img[:, :, 0] - img[:, :, 2]) < 80)  # grey "Hylo", not orange "morph"
orange = text & ~dark
dark_colour, orange_colour = mean_colour(dark), mean_colour(orange)
dark_d, orange_d = trace(dark), trace(orange)

ys, xs = np.nonzero(ink)
pad = 24
x0, y0, x1, y1 = xs.min() - pad, ys.min() - pad, xs.max() + pad, ys.max() + pad
sx0 = min(stats[i, 0] for i in symbol)
sy0 = min(stats[i, 1] for i in symbol)
sx1 = max(stats[i, 0] + stats[i, 2] for i in symbol)
sy1 = max(stats[i, 1] + stats[i, 3] for i in symbol)
side = max(sx1 - sx0, sy1 - sy0) + 24
cx, cy = (sx0 + sx1) / 2, (sy0 + sy1) / 2
symbol_svg = "<g>" + "".join(paths) + "</g>"


def svg(viewbox: str, body: str) -> str:
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="{viewbox}" role="img"><title>Hylomorph</title>'
        f"<defs>{''.join(defs)}</defs>{body}</svg>\n"
    )


OUT.mkdir(parents=True, exist_ok=True)
full = f"{x0} {y0} {x1 - x0} {y1 - y0}"
(OUT / "logo.svg").write_text(
    svg(
        full,
        symbol_svg + f'<path fill="{dark_colour}" d="{dark_d}"/>'
        f'<path fill="{orange_colour}" d="{orange_d}"/>',
    )
)
(OUT / "logo-dark.svg").write_text(
    svg(
        full,
        symbol_svg + f'<path fill="{NAME_LIGHT}" d="{dark_d}"/>'
        f'<path fill="{orange_colour}" d="{orange_d}"/>',
    )
)
(OUT / "mark.svg").write_text(
    svg(f"{cx - side / 2:.1f} {cy - side / 2:.1f} {side} {side}", symbol_svg)
)

# icons, rendered by Qt from the symbol
from PySide6.QtCore import QRectF
from PySide6.QtGui import QGuiApplication, QImage, QPainter
from PySide6.QtSvg import QSvgRenderer

app = QGuiApplication.instance() or QGuiApplication(["vectorize_logo"])
renderer = QSvgRenderer(str(OUT / "mark.svg"))
for n in ICON_SIZES:
    image = QImage(n, n, QImage.Format.Format_ARGB32)
    image.fill(0)
    painter = QPainter(image)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing)
    renderer.render(painter, QRectF(0, 0, n, n))
    painter.end()
    image.save(str(OUT / f"icon-{n}.png"))

from PIL import Image

Image.open(OUT / "icon-256.png").save(
    OUT / "hylomorph.ico", sizes=[(n, n) for n in ICON_SIZES if n <= 256]
)
print(f"name {dark_colour}, morph {orange_colour}; written to {OUT}")
