"""The accuracy report as a PDF (File > Export > Accuracy Report…), drawn
with Qt alone: an HTML document laid out by QTextDocument on A4 pages,
its figures painted on images (image overlap with the camera stations,
camera location errors, ground control errors, lens distortion) and the
maps' previews. The numbers come from core.accuracy.
"""

from __future__ import annotations

import html
import math
from pathlib import Path

import numpy as np
from PySide6.QtCore import QMarginsF, QPointF, QRectF, QSizeF, Qt, QUrl
from PySide6.QtGui import (
    QColor,
    QFont,
    QImage,
    QPageLayout,
    QPageSize,
    QPainter,
    QPdfWriter,
    QPen,
    QPolygonF,
    QTextDocument,
)

from hylomorph.core import flow_report
from hylomorph.core.accuracy import ReportData

FIG_W, FIG_H = 1500, 1050
#: Image count colours, as Metashape's overlap legend: 1 … 9+.
OVERLAP_COLOURS = [
    "#5e0b0b",
    "#c0392b",
    "#e67e22",
    "#f1c40f",
    "#a8d43a",
    "#2ecc71",
    "#1abc9c",
    "#3498db",
    "#2c3e99",
]

CSS = """
body { font-family: 'DejaVu Sans', sans-serif; font-size: 9pt; color: #222; }
h1 { font-size: 20pt; margin-bottom: 2px; }
h2 { font-size: 13pt; margin-top: 4px; border-bottom: 1px solid #999; }
h3 { font-size: 10pt; margin-top: 10px; }
table.t { border-collapse: collapse; margin-top: 4px; }
table.t th { background: #e8e8e8; padding: 3px 8px; text-align: left; font-weight: bold; }
table.t td { padding: 2px 8px; border-bottom: 1px solid #ddd; }
td.n { text-align: right; }
.meta { color: #666; }
.cap { color: #444; font-size: 8pt; }
"""


# ------------------------------------------------------------- formatting


def _m(value: float | None, units: str, digits: int = 3) -> str:
    if value is None:
        return "—"
    if units != "m":
        return f"{value:.{digits}g} units"
    if abs(value) < 1:
        return f"{value * 100:.{max(digits - 2, 1)}f} cm"
    return f"{value:.{digits}g} m" if abs(value) < 1000 else f"{value:,.0f} m"


def _area(value: float | None, units: str) -> str:
    if value is None:
        return "—"
    if units != "m":
        return f"{value:.3g} units²"
    return f"{value / 1e6:.3f} km²" if value >= 1e5 else f"{value:,.0f} m²"


def _rows(rows: list[tuple[str, str]]) -> str:
    cells = "".join(f"<tr><th>{html.escape(k)}</th><td>{html.escape(v)}</td></tr>" for k, v in rows)
    return f"<table class='t'>{cells}</table>"


def _grid(head: list[str], rows: list[list[str]], numeric_from: int = 1) -> str:
    th = "".join(f"<th>{html.escape(h)}</th>" for h in head)
    body = ""
    for row in rows:
        body += (
            "<tr>"
            + "".join(
                f"<td class='{'n' if i >= numeric_from else ''}'>{html.escape(c)}</td>"
                for i, c in enumerate(row)
            )
            + "</tr>"
        )
    return f"<table class='t'><tr>{th}</tr>{body}</table>"


# ---------------------------------------------------------------- figures


class _Plot:
    """A plane (map) figure: world x/y to image pixels, north up, equal
    scale, with a scale bar."""

    def __init__(
        self, extent: tuple[float, float, float, float], units: str, legend_w: int = 0
    ) -> None:
        self.image = QImage(FIG_W, FIG_H, QImage.Format.Format_RGB32)
        self.image.fill(QColor("white"))
        self.painter = QPainter(self.image)
        self.painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        x0, y0, x1, y1 = extent
        pad = 0.04 * max(x1 - x0, y1 - y0, 1e-9)
        x0, y0, x1, y1 = x0 - pad, y0 - pad, x1 + pad, y1 + pad
        area = QRectF(40, 40, FIG_W - 80 - legend_w, FIG_H - 120)
        self.k = min(area.width() / max(x1 - x0, 1e-9), area.height() / max(y1 - y0, 1e-9))
        self.ox = area.left() + (area.width() - (x1 - x0) * self.k) / 2 - x0 * self.k
        self.oy = area.top() + (area.height() + (y1 - y0) * self.k) / 2 + y0 * self.k
        self.units = units
        self.frame = QRectF(self.px(x0, y1), self.px(x1, y0))

    def px(self, x: float, y: float) -> QPointF:
        return QPointF(self.ox + x * self.k, self.oy - y * self.k)

    def scale_bar(self) -> None:
        p = self.painter
        target = (FIG_W - 80) / 5 / self.k
        nice = 10 ** math.floor(math.log10(max(target, 1e-12)))
        length = nice
        for m in (1, 2, 5):
            if nice * m * self.k <= (FIG_W - 80) / 4:
                length = nice * m
        y = FIG_H - 45
        p.setPen(QPen(QColor("black"), 4))
        p.drawLine(QPointF(40, y), QPointF(40 + length * self.k, y))
        p.setFont(QFont("DejaVu Sans", 16))
        p.drawText(
            QPointF(50 + length * self.k, y + 7),
            _m(length, self.units) if self.units == "m" else f"{length:g} units",
        )
        if self.units == "m":
            p.drawText(QPointF(FIG_W - 70, 70), "N")
            p.setPen(QPen(QColor("black"), 3))
            p.drawLine(QPointF(FIG_W - 62, 120), QPointF(FIG_W - 62, 80))
            p.setBrush(QColor("black"))
            p.drawPolygon(
                QPolygonF(
                    [QPointF(FIG_W - 62, 78), QPointF(FIG_W - 70, 95), QPointF(FIG_W - 54, 95)]
                )
            )

    def legend(self, items: list[tuple[QColor, str]], x: float, title: str = "") -> None:
        p = self.painter
        p.setFont(QFont("DejaVu Sans", 15))
        y = 60
        if title:
            p.setPen(QColor("black"))
            p.drawText(QPointF(x, y), title)
            y += 30
        for colour, text in items:
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(colour)
            p.drawRect(QRectF(x, y - 16, 26, 20))
            p.setPen(QColor("black"))
            p.drawText(QPointF(x + 36, y), text)
            y += 30

    def done(self) -> QImage:
        self.painter.end()
        return self.image


def overlap_figure(data: ReportData) -> QImage | None:
    if data.overlap is None or data.overlap_extent is None:
        return None
    x0, y0, x1, y1 = data.overlap_extent
    extent = (
        min(x0, *data.cameras_xy[:, 0]) if len(data.cameras_xy) else x0,
        min(y0, *data.cameras_xy[:, 1]) if len(data.cameras_xy) else y0,
        max(x1, *data.cameras_xy[:, 0]) if len(data.cameras_xy) else x1,
        max(y1, *data.cameras_xy[:, 1]) if len(data.cameras_xy) else y1,
    )
    plot = _Plot(extent, data.units, legend_w=170)
    ny, nx = data.overlap.shape
    rgb = np.full((ny, nx, 4), 255, dtype=np.uint8)
    rgb[..., 3] = 0
    palette = np.array(
        [[QColor(c).red(), QColor(c).green(), QColor(c).blue()] for c in OVERLAP_COLOURS],
        dtype=np.uint8,
    )
    seen = data.overlap > 0
    idx = np.clip(data.overlap - 1, 0, len(palette) - 1)
    rgb[seen, :3] = palette[idx[seen]]
    rgb[seen, 3] = 255
    rgb = np.ascontiguousarray(rgb[::-1])  # north up
    grid = QImage(rgb.data, nx, ny, nx * 4, QImage.Format.Format_RGBA8888).copy()
    plot.painter.drawImage(QRectF(plot.px(x0, y1), plot.px(x1, y0)), grid)
    plot.painter.setPen(QPen(QColor("black"), 1))
    plot.painter.setBrush(QColor("black"))
    for x, y in data.cameras_xy:
        plot.painter.drawEllipse(plot.px(x, y), 4, 4)
    plot.scale_bar()
    plot.legend(
        [
            (QColor(c), f"{i + 1}{'+' if i == len(OVERLAP_COLOURS) - 1 else ''}")
            for i, c in enumerate(OVERLAP_COLOURS)
        ],
        FIG_W - 190 + 20,
        "Photos",
    )
    return plot.done()


def _error_colour(value: float, limit: float) -> QColor:
    """Blue (-limit) through white to red (+limit)."""
    t = max(-1.0, min(1.0, value / max(limit, 1e-12)))
    if t < 0:
        return QColor.fromRgbF(1 + t, 1 + t * 0.6, 1.0)
    return QColor.fromRgbF(1.0, 1 - t * 0.8, 1 - t)


def error_figure(
    xy: np.ndarray,
    errors: np.ndarray,
    units: str,
    labels: list[str] | None = None,
    extent_xy: np.ndarray | None = None,
) -> QImage:
    """Points at their places; the XY error as an arrow (scaled to read)
    and the Z error as the fill colour."""
    pts = xy if extent_xy is None else np.vstack([xy, extent_xy])
    extent = (
        float(pts[:, 0].min()),
        float(pts[:, 1].min()),
        float(pts[:, 0].max()),
        float(pts[:, 1].max()),
    )
    plot = _Plot(extent, units, legend_w=230)
    span = max(extent[2] - extent[0], extent[3] - extent[1], 1e-9)
    horizontal = np.hypot(errors[:, 0], errors[:, 1])
    arrow_scale = (
        0.08 * span / max(float(np.percentile(horizontal, 90)) if len(horizontal) else 0, 1e-9)
    )
    limit = max(float(np.abs(errors[:, 2]).max()) if len(errors) else 0, 1e-9)
    p = plot.painter
    for k, ((x, y), e) in enumerate(zip(xy, errors, strict=True)):
        start = plot.px(x, y)
        end = plot.px(x + e[0] * arrow_scale, y + e[1] * arrow_scale)
        p.setPen(QPen(QColor("#333"), 2))
        p.drawLine(start, end)
        p.setBrush(_error_colour(e[2], limit))
        p.setPen(QPen(QColor("black"), 1.5))
        p.drawEllipse(start, 9, 9)
        if labels:
            p.setFont(QFont("DejaVu Sans", 13))
            p.drawText(start + QPointF(12, -10), labels[k])
    plot.scale_bar()
    p.setFont(QFont("DejaVu Sans", 14))
    p.setPen(QColor("black"))
    ref = float(np.percentile(horizontal, 90)) if len(horizontal) else 0
    p.drawText(QPointF(FIG_W - 250, FIG_H - 70), f"Arrow: XY error ×{arrow_scale:.3g}")
    p.drawText(QPointF(FIG_W - 250, FIG_H - 45), f"(90% under {_m(ref, units)})")
    plot.legend(
        [
            (_error_colour(v * limit, limit), f"{'+' if v > 0 else ''}{_m(v * limit, units)}")
            for v in (1, 0.5, 0, -0.5, -1)
        ],
        FIG_W - 250,
        "Z error",
    )
    return plot.done()


def distortion_figure(model) -> QImage:
    image = QImage(
        FIG_W,
        int(FIG_W * model.resolution[1] / model.resolution[0]) + 80,
        QImage.Format.Format_RGB32,
    )
    image.fill(QColor("white"))
    p = QPainter(image)
    p.setRenderHint(QPainter.RenderHint.Antialiasing)
    w, h = model.resolution
    k = (FIG_W - 80) / w
    p.setPen(QPen(QColor("#999"), 2))
    p.drawRect(QRectF(40, 40, w * k, h * k))
    largest = max((math.hypot(dx, dy) for _x, _y, dx, dy in model.field), default=0.0)
    arrow = 0.06 * w / max(largest, 1e-9)
    p.setPen(QPen(QColor("#c0392b"), 2.5))
    for x, y, dx, dy in model.field:
        a = QPointF(40 + x * k, 40 + y * k)
        b = QPointF(40 + (x + dx * arrow) * k, 40 + (y + dy * arrow) * k)
        p.drawLine(a, b)
        p.drawEllipse(a, 2, 2)
    p.setPen(QColor("black"))
    p.setFont(QFont("DejaVu Sans", 15))
    p.drawText(
        QPointF(40, image.height() - 20),
        f"Lens distortion, arrows ×{arrow:.3g}: up to {largest:.1f} px at the edges",
    )
    p.end()
    return image


# ----------------------------------------------------------------- report


def _gcp_section(data: ReportData, figures: dict[str, QImage]) -> str:
    fit = data.gcp
    if not fit:
        return ""
    results = fit.get("results") or []
    rows_by_kind: dict[str, list] = {"control": [], "check": []}
    xy, errs, labels = [], [], []
    for r in results:
        if r.get("error") is None:
            continue
        e = r["error"]
        total = math.sqrt(sum(v * v for v in e))
        rows_by_kind.setdefault(r["kind"], []).append(
            [
                r["label"],
                f"{e[0] * 100:.2f}",
                f"{e[1] * 100:.2f}",
                f"{e[2] * 100:.2f}",
                f"{total * 100:.2f}",
                str(r.get("projections", "")),
                f"{r['error_px']:.2f}" if r.get("error_px") is not None else "—",
            ]
        )
        if r.get("estimated"):
            xy.append(r["estimated"][:2])
            errs.append(e)
            labels.append(r["label"])
    out = "<h2 style='page-break-before: always'>Ground Control and Check Points</h2>"
    out += _rows(
        [
            ("Coordinate system", fit.get("crs_name") or ""),
            ("Control points", str(fit.get("control_count"))),
            ("Check points", str(fit.get("check_count"))),
        ]
    )
    head = [
        "Label",
        "X error (cm)",
        "Y error (cm)",
        "Z error (cm)",
        "Total (cm)",
        "Photos",
        "Image (px)",
    ]
    for kind, title, rmse in (
        ("control", "Control points", fit.get("control_rmse")),
        ("check", "Check points", fit.get("check_rmse")),
    ):
        rows = rows_by_kind.get(kind) or []
        if not rows:
            continue
        if rmse:
            rows.append(
                [
                    "RMSE",
                    f"{rmse[0] * 100:.2f}",
                    f"{rmse[1] * 100:.2f}",
                    f"{rmse[2] * 100:.2f}",
                    f"{rmse[3] * 100:.2f}",
                    "",
                    "",
                ]
            )
        out += f"<h3>{title}</h3>" + _grid(head, rows)
    if xy:
        figures["gcp"] = error_figure(
            np.asarray(xy),
            np.asarray(errs),
            "m",
            labels,
            extent_xy=data.cameras_xy if len(data.cameras_xy) else None,
        )
        out += (
            "<p><img src='fig://gcp' width='1000'></p><p class='cap'>GCP locations and error estimates: "
            "the colour is the Z error, the arrow the XY error.</p>"
        )
    return out


def build(data: ReportData, title: str = "Accuracy Report") -> tuple[str, dict[str, QImage]]:
    """The report's HTML (QTextDocument's subset) and its figures."""
    figures: dict[str, QImage] = {}
    u = data.units
    parts = [f"<html><head><style>{CSS}</style></head><body>"]
    parts.append(
        f"<h1>{html.escape(title)}</h1><p class='meta'>{html.escape(data.project)} · "
        f"{html.escape(data.chunk)} · {data.created}</p>"
    )
    overview = data.ortho.get("preview") if data.ortho else None
    overview = overview or (data.dem.get("preview") if data.dem else None)
    if overview:
        figures["overview"] = QImage(overview)
        parts.append("<p><img src='fig://overview' width='1000'></p>")

    parts.append("<h2>Survey Data</h2>")
    overlap = overlap_figure(data)
    if overlap is not None:
        figures["overlap"] = overlap
        parts.append(
            "<p><img src='fig://overlap' width='1000'></p><p class='cap'>Camera locations (black) and "
            "image overlap: how many photos see each part of the site.</p>"
        )
    parts.append(
        _rows(
            [
                ("Number of images", f"{data.photos:,}"),
                ("Camera stations (aligned)", f"{data.aligned:,}"),
                ("Flying altitude", _m(data.flying_altitude, u)),
                (
                    "Ground resolution",
                    _m(data.ground_resolution, u, 3) + "/pix" if data.ground_resolution else "—",
                ),
                ("Coverage area", _area(data.coverage_area, u)),
                ("Tie points", f"{data.tie_points:,}"),
                ("Projections", f"{data.projections:,}"),
                ("Mean track length", f"{data.mean_track_length:.2f} photos"),
                (
                    "Reprojection error",
                    f"{data.reprojection_error:.3f} px (RMS {data.reprojection_rms:.3f} px)",
                ),
                ("Coordinate system", data.crs),
            ]
        )
    )

    parts.append("<h2 style='page-break-before: always'>Camera Calibration</h2>")
    for n, model in enumerate(data.camera_models):
        parts.append(
            f"<h3>{model.model}, {model.resolution[0]} × {model.resolution[1]} px — {model.photos} "
            f"photos</h3>"
        )
        parts.append(_grid(["Parameter", "Value"], [[k, f"{v:.6g}"] for k, v in model.params]))
        figures[f"dist{n}"] = distortion_figure(model)
        parts.append(f"<p><img src='fig://dist{n}' width='800'></p>")

    if data.gps_errors is not None and len(data.gps_errors) and data.gps_rmse is not None:
        r = data.gps_rmse
        parts.append("<h2 style='page-break-before: always'>Camera Locations</h2>")
        parts.append(
            "<p>Aligned camera positions against the photos' GPS, in "
            f"{html.escape(data.crs)}. The GPS is the error here as much as the model: a drone's is "
            "good to a few metres.</p>"
        )
        parts.append(
            _grid(
                ["X error", "Y error", "Z error", "XY error", "Total error"],
                [[_m(v, "m") for v in r]],
                numeric_from=0,
            )
        )
        cams = data.cameras_xy
        located = np.asarray(data.gps_errors)
        if len(cams) == len(located):
            figures["cameras"] = error_figure(cams, located, "m")
            parts.append(
                "<p><img src='fig://cameras' width='1000'></p><p class='cap'>Camera locations and error "
                "estimates: the colour is the Z error, the arrow the XY error.</p>"
            )
    parts.append(_gcp_section(data, figures))

    maps = []
    if data.dense_points:
        maps.append(("Dense cloud", f"{data.dense_points:,} points"))
    if data.mesh_faces:
        maps.append(("Model", f"{data.mesh_faces:,} faces"))
    if data.dem:
        maps.append(
            (
                "DEM",
                (
                    f"{data.dem['width']:,} × {data.dem['height']:,} px, "
                    f"{_m(data.dem['resolution'], u)}/pix, heights {data.dem['zmin']:.2f} … "
                    f"{data.dem['zmax']:.2f}"
                ),
            )
        )
    if data.ortho:
        maps.append(
            (
                "Orthomosaic",
                (
                    f"{data.ortho['width']:,} × {data.ortho['height']:,} px, "
                    f"{_m(data.ortho['resolution'], u)}/pix, {data.ortho.get('view', 'Top')}"
                ),
            )
        )
    if maps:
        parts.append("<h2 style='page-break-before: always'>Products</h2>" + _rows(maps))
        if data.dem and data.dem.get("preview"):
            figures["dem"] = QImage(data.dem["preview"])
            parts.append("<h3>Digital Elevation Model</h3><p><img src='fig://dem' width='900'></p>")

    if data.steps:
        parts.append("<h2 style='page-break-before: always'>Processing Parameters</h2>")
        for step in data.steps:
            settings = dict(step.get("settings") or {})
            settings.update(step.get("context") or {})
            rows = [[flow_report.label(k), flow_report.fmt(v)] for k, v in settings.items()]
            when = step.get("started", "")
            parts.append(
                f"<h3>{html.escape(step.get('stage', ''))} <span class='meta'>{html.escape(when)}"
                f"</span></h3>"
            )
            if rows:
                parts.append(_grid(["Setting", "Value"], rows, numeric_from=9))
    parts.append("</body></html>")
    return "".join(parts), figures


def write_pdf(data: ReportData, path: Path, title: str = "Accuracy Report") -> Path:
    text, figures = build(data, title)
    doc = QTextDocument()
    for name, image in figures.items():
        doc.addResource(QTextDocument.ResourceType.ImageResource, QUrl(f"fig://{name}"), image)
    doc.setHtml(text)
    writer = QPdfWriter(str(path))
    writer.setResolution(150)
    writer.setPageLayout(
        QPageLayout(
            QPageSize(QPageSize.PageSizeId.A4),
            QPageLayout.Orientation.Portrait,
            QMarginsF(15, 15, 15, 15),
            QPageLayout.Unit.Millimeter,
        )
    )
    writer.setTitle(title)
    writer.setCreator("Hylomorph")
    layout = writer.pageLayout()
    doc.setPageSize(QSizeF(layout.paintRectPixels(writer.resolution()).size()))
    doc.print_(writer)
    return path
