"""Processing report: one self-contained HTML page (images embedded) that
says which photos went in, every step taken with its exact settings,
engine and version, and what came out — and how to reproduce it. Plus a
side-by-side comparison of two flows."""

from __future__ import annotations

import base64
import html
import io
from pathlib import Path
from typing import Any

from hylomorph.core import provenance

CSS = """
body{font-family:system-ui,-apple-system,Segoe UI,Roboto,sans-serif;margin:0;background:#f6f7f9;color:#1d2330}
main{max-width:1080px;margin:0 auto;padding:32px 28px 64px}
h1{font-size:26px;margin:0 0 4px}h2{font-size:19px;margin:36px 0 12px;border-bottom:1px solid #dde1e7;padding-bottom:6px}
h3{font-size:15px;margin:0}
.sub{color:#5b6475;margin:0 0 20px}
.cards{display:grid;grid-template-columns:repeat(auto-fill,minmax(170px,1fr));gap:10px}
.card{background:#fff;border:1px solid #e3e6eb;border-radius:8px;padding:10px 12px}
.card .v{font-size:20px;font-weight:600}.card .k{color:#5b6475;font-size:12px}
.step{background:#fff;border:1px solid #e3e6eb;border-radius:8px;padding:12px 14px;margin:10px 0}
.step.manual{border-left:4px solid #d08a00}
.step .head{display:flex;gap:10px;align-items:baseline;flex-wrap:wrap}
.n{background:#1d2330;color:#fff;border-radius:10px;padding:1px 8px;font-size:12px}
.meta{color:#5b6475;font-size:12px}
.cols{display:grid;grid-template-columns:1fr 1fr;gap:14px;margin-top:8px}
table{border-collapse:collapse;width:100%;font-size:13px}
td,th{padding:3px 6px;border-bottom:1px solid #eef0f3;text-align:left;vertical-align:top}
th{color:#5b6475;font-weight:500}
td.num{text-align:right;font-variant-numeric:tabular-nums}
.warn{background:#fff6e5;border:1px solid #f0d49b;border-radius:8px;padding:10px 12px;margin:10px 0}
.ok{color:#1d7a3a}.bad{color:#b3261e}
.imgs{display:grid;grid-template-columns:repeat(auto-fit,minmax(300px,1fr));gap:12px}
figure{margin:0;background:#fff;border:1px solid #e3e6eb;border-radius:8px;padding:8px}
figure img{width:100%;display:block;border-radius:4px}figcaption{color:#5b6475;font-size:12px;margin-top:4px}
code,.mono{font-family:ui-monospace,SFMono-Regular,Menlo,monospace;font-size:12px}
details summary{cursor:pointer;color:#2b5fb3}
ol.how li{margin:4px 0}
"""

LABELS = {
    "cameras_aligned": "Cameras aligned",
    "cameras_total": "Cameras total",
    "sparse_point_count": "Tie points",
    "mean_reprojection_error": "Mean reprojection error (px)",
    "mean_reprojection_error_px": "Mean reprojection error (px)",
    "mean_track_length": "Mean track length",
    "point_count": "Points",
    "dense_points": "Dense points",
    "tie_points": "Tie points",
    "model_faces": "Model faces",
    "face_count": "Faces",
    "vertex_count": "Vertices",
    "metres_per_unit": "Metres per unit",
    "median_precision": "Median precision (units)",
    "photos": "Photos",
}


def label(key: str) -> str:
    if key in LABELS:
        return LABELS[key]
    key = key.removeprefix("info.")
    return key.replace("_", " ").replace(".", " ").capitalize()


def fmt(value: Any) -> str:
    if value is None:
        return "—"
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, int):
        return f"{value:,}"
    if isinstance(value, float):
        if value == 0:
            return "0"
        if abs(value) >= 1000:
            return f"{value:,.0f}"
        if abs(value) >= 1:
            return f"{value:.3g}" if abs(value) < 100 else f"{value:.1f}"
        return f"{value:.3g}"
    if isinstance(value, list | tuple):
        return ", ".join(fmt(v) for v in value)
    if isinstance(value, dict):
        return ", ".join(f"{k}: {fmt(v)}" for k, v in value.items())
    return str(value)


def esc(value: Any) -> str:
    return html.escape(fmt(value))


def preview_jpeg(path: Path, max_side: int = 1400) -> bytes | None:
    """A preview image as JPEG bytes (transparent parts on white)."""
    from PIL import Image as PILImage

    if not Path(path).is_file():
        return None
    with PILImage.open(path) as im:
        im.thumbnail((max_side, max_side))
        if im.mode in ("RGBA", "LA", "P"):
            rgba = im.convert("RGBA")
            flat = PILImage.new("RGB", rgba.size, (255, 255, 255))
            flat.paste(rgba, mask=rgba.split()[3])
            im = flat  # type: ignore[assignment]
        buf = io.BytesIO()
        im.convert("RGB").save(buf, "JPEG", quality=85)
    return buf.getvalue()


def _img(data: bytes, mime: str = "image/jpeg") -> str:
    return f'<img src="data:{mime};base64,{base64.b64encode(data).decode()}" alt="">'


def _table(rows: list[tuple[str, Any]], numeric: bool = True) -> str:
    if not rows:
        return '<p class="meta">—</p>'
    cells = "".join(
        f"<tr><th>{html.escape(k)}</th><td class='{'num' if numeric else ''}'>{esc(v)}</td></tr>"
        for k, v in rows
    )
    return f"<table>{cells}</table>"


def _duration(seconds: float | None) -> str:
    if not seconds:
        return "—"
    seconds = float(seconds)
    if seconds < 60:
        return f"{seconds:.0f} s"
    if seconds < 3600:
        return f"{seconds // 60:.0f} min {seconds % 60:.0f} s"
    return f"{seconds // 3600:.0f} h {seconds % 3600 // 60:.0f} min"


def _step_html(n: int, step: dict[str, Any]) -> str:
    manual = not step.get("replayable")
    engine = step.get("engine") or {}
    head = (
        f"<div class='head'><span class='n'>{n}</span><h3>{html.escape(step.get('stage', ''))}</h3>"
        f"<span class='meta'>{html.escape(step.get('started', ''))}"
        f"{' · ' + _duration(step.get('seconds')) if step.get('seconds') else ''}</span></div>"
    )
    if step.get("input"):
        return (
            f"<div class='step'>{head}<div class='meta'>Input: the photos listed above.</div></div>"
        )
    if manual:
        context = step.get("context") or {}
        detail = f"<div class='meta'>{esc(context)}</div>" if context else ""
        return (
            f"<div class='step manual'>{head}<div class='meta'>Manual step: recorded but not replayable — "
            f"a replay will differ from here on unless it is repeated by hand.</div>{detail}</div>"
        )
    version = engine.get("version")
    eng = f"{engine.get('name', '')}" + (
        f" — {engine.get('package') or 'hylomorph'} {version}" if version else ""
    )
    settings = [(label(k), v) for k, v in (step.get("settings") or {}).items()]
    context = step.get("context") or {}
    settings += [(label(k), v) for k, v in context.items()]
    if step.get("seed") is not None:
        settings.append(("Random seed", step["seed"]))
    metrics = [
        (label(k), v)
        for k, v in (step.get("metrics") or {}).items()
        if not k.endswith(("seconds", "work_units"))
    ]
    return (
        f"<div class='step'>{head}<div class='meta'>Engine: {html.escape(eng)}</div>"
        f"<div class='cols'><div><b>Settings</b>{_table(settings, numeric=False)}</div>"
        f"<div><b>Results</b>{_table(metrics)}</div></div></div>"
    )


def render_report(
    flow: dict[str, Any],
    images: dict[str, bytes] | None = None,
    flow_file_name: str = "flow.hylflow",
) -> str:
    photos = flow.get("photos", [])
    steps = flow.get("steps", [])
    result = flow.get("result", {})
    env = flow.get("environment", {})
    total_bytes = sum(p.get("bytes") or 0 for p in photos)
    cameras = sorted({p.get("camera") or "unknown camera" for p in photos})
    with_gps = sum(1 for p in photos if p.get("gps"))
    manual = [s for s in steps if not s.get("replayable") and not s.get("input")]
    total_seconds = sum(s.get("seconds") or 0 for s in steps)
    title = f"{flow.get('project', 'Project')} — {flow.get('chunk', '')}"

    cards = [
        ("Photos", f"{len(photos):,}"),
        ("Input size", f"{total_bytes / 1e9:.2f} GB"),
        ("Steps", f"{len(steps)}"),
        ("Processing time", _duration(total_seconds)),
    ]
    cards += [(label(k), fmt(v)) for k, v in result.items() if k != "photos"]
    cards_html = "".join(
        f"<div class='card'><div class='v'>{html.escape(str(v))}</div>"
        f"<div class='k'>{html.escape(k)}</div></div>"
        for k, v in cards
    )

    warn = ""
    if manual:
        names = ", ".join(html.escape(s.get("stage", "")) for s in manual[:8]) + (
            "…" if len(manual) > 8 else ""
        )
        warn = (
            f"<div class='warn'><b>{len(manual)} manual step(s)</b> ({names}). They are listed in the flow "
            "but a replay cannot repeat them, so a replay matches this result only up to the first of "
            "them.</div>"
        )
    if not steps:
        warn += (
            "<div class='warn'>No processing steps were recorded for this chunk (processed before "
            "Hylomorph recorded flows): run the stages again to record them.</div>"
        )

    imgs = ""
    if images:
        imgs = (
            "<h2>Result</h2><div class='imgs'>"
            + "".join(
                f"<figure>{_img(data)}<figcaption>{html.escape(name)}</figcaption></figure>"
                for name, data in images.items()
            )
            + "</div>"
        )

    steps_html = "".join(_step_html(n + 1, s) for n, s in enumerate(steps))

    photo_rows = "".join(
        f"<tr><td>{html.escape(p['name'])}</td><td class='num'>{esc(p.get('width'))}×{esc(p.get('height'))}</td>"
        f"<td class='num'>{esc(p.get('bytes'))}</td><td>{html.escape(p.get('camera') or '')}</td>"
        f"<td class='mono'>{html.escape(p.get('sha256') or '')}</td></tr>"
        for p in photos
    )
    packages = env.get("packages", {})
    env_rows = [
        ("Python", env.get("python")),
        ("Platform", env.get("platform")),
        ("GPU", env.get("gpu")),
        ("Hylomorph commit", env.get("hylomorph_commit")),
    ]
    env_rows += [(name, version) for name, version in packages.items()]

    return f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><title>{html.escape(title)} — processing report</title>
<style>{CSS}</style></head><body><main>
<h1>{html.escape(title)}</h1>
<p class="sub">Processing report · {html.escape(flow.get("created", ""))} · flow id
<span class="mono">{html.escape(flow.get("fingerprint", ""))}</span></p>
<div class="cards">{cards_html}</div>
{warn}
{imgs}
<h2>Input photos</h2>
<p>{len(photos):,} photos, {total_bytes / 1e6:,.0f} MB, {with_gps:,} with GPS. Cameras:
{html.escape(", ".join(cameras))}. Each is identified by its SHA-256, so a replay uses exactly these files.</p>
<details><summary>All photos with their fingerprints</summary>
<table><tr><th>Name</th><th>Pixels</th><th>Bytes</th><th>Camera</th><th>SHA-256</th></tr>{photo_rows}</table>
</details>
<h2>Processing flow</h2>
<p class="meta">In order, the steps that led to this result (undone steps are not included).</p>
{steps_html}
<h2>How to reproduce</h2>
<ol class="how">
<li>Get the original photos (any folder; they are matched by fingerprint, names may differ) and
<span class="mono">{html.escape(flow_file_name)}</span>.</li>
<li>In Hylomorph: <b>File &gt; New Project</b>, then <b>File &gt; Replay Processing Flow…</b>, choose the flow
file and the photo folder. Every recorded step runs with the same settings and seeds.</li>
<li>Then <b>File &gt; Export Processing Report</b> and <b>Tools &gt; Compare Flows</b> with this one: the
flow ids match when the same photos went through the same steps.</li>
</ol>
<p class="meta">Results match within a small tolerance, not bit for bit: matching samples at random (the seed is
fixed) and GPU and multi-threaded work differs slightly between runs and machines. Different versions of the
software below can change results more.</p>
<h2>Software</h2>
{_table(env_rows, numeric=False)}
</main></body></html>
"""


def render_comparison(
    a: dict[str, Any], b: dict[str, Any], name_a: str = "A", name_b: str = "B"
) -> str:
    cmp = provenance.compare(a, b)
    rows = []
    for key, va, vb, change in cmp["results"]:
        cls = ""
        if change is not None and abs(change) > 1e-9:
            cls = "ok" if abs(change) < 0.02 else "bad"
        ch = f"{100 * change:+.1f}%" if change is not None else ""
        rows.append(
            f"<tr><th>{html.escape(label(key))}</th><td class='num'>{esc(va)}</td>"
            f"<td class='num'>{esc(vb)}</td><td class='num {cls}'>{ch}</td></tr>"
        )
    step_rows = []
    for n, s in enumerate(cmp["steps"], 1):
        sa, sb = s["a"], s["b"]
        diff = "; ".join(
            f"{label(k)}: {fmt(x)} → {fmt(y)}" for k, (x, y) in s["settings_diff"].items()
        )
        if not s["same_stage"]:
            diff = "different step"
        ta = f"{_duration(sa.get('seconds'))}" if sa else ""
        tb = f"{_duration(sb.get('seconds'))}" if sb else ""
        step_rows.append(
            f"<tr><td class='num'>{n}</td><td>{html.escape(sa.get('stage', '') if sa else '—')}</td>"
            f"<td>{html.escape(sb.get('stage', '') if sb else '—')}</td><td>{html.escape(diff or 'same settings')}"
            f"</td><td class='num'>{ta}</td><td class='num'>{tb}</td></tr>"
        )
    photos = (
        "<span class='ok'>the same photos</span>"
        if cmp["same_photos"]
        else f"<span class='bad'>different photos</span> ({cmp['photos_only_a']} only in {html.escape(name_a)}, "
        f"{cmp['photos_only_b']} only in {html.escape(name_b)})"
    )
    flow = (
        "<span class='ok'>the same flow (same steps and settings)</span>"
        if cmp["same_flow"]
        else "<span class='bad'>different flows</span>"
    )
    return f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><title>Flow comparison</title><style>{CSS}</style></head>
<body><main>
<h1>Flow comparison</h1>
<p class="sub"><b>A</b>: {html.escape(name_a)} ({html.escape(a.get("created", ""))}) ·
<b>B</b>: {html.escape(name_b)} ({html.escape(b.get("created", ""))})</p>
<p>{photos}; {flow}.</p>
<h2>Results</h2>
<table><tr><th></th><th>A</th><th>B</th><th>Change</th></tr>{"".join(rows)}</table>
<p class="meta">Green: under 2%, about what reruns of the same flow vary (under 0.5% on the test set).</p>
<h2>Steps</h2>
<table><tr><th>#</th><th>A</th><th>B</th><th>Settings</th><th>Time A</th><th>Time B</th></tr>
{"".join(step_rows)}</table>
</main></body></html>
"""
