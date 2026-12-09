"""A Drawing Studio kept with the project, to open again as it was left:
the view and its render, the line layers and parts, the shapes, the
stratigraphic units and their relations, the light and the look.

Three files in the studio's folder: base.npz (the render, its lines and
parts: written once per view), session.npz (the light's shadows, the
shapes and units: small, written after each change) and session.json
(everything else). Arrays compressed, masks packed to bits. The model is
not in them: it is read again from the chunk (the light needs it).
"""

from __future__ import annotations

import json
from dataclasses import asdict, fields
from pathlib import Path

import numpy as np

FORMAT = 1


def _bits(mask: np.ndarray) -> np.ndarray:
    return np.packbits(mask.astype(bool), axis=None)


def _unbits(bits: np.ndarray, shape) -> np.ndarray:
    n = int(np.prod(shape))
    return np.unpackbits(bits, count=n).astype(bool).reshape(shape)


def _pack_masks(masks: list[np.ndarray | None]) -> tuple[np.ndarray, list]:
    """All masks' bits in one array, with (offset, length, shape) each."""
    parts, index, at = [], [], 0
    for m in masks:
        if m is None:
            index.append(None)
            continue
        b = _bits(m)
        parts.append(b)
        index.append([at, len(b), list(m.shape)])
        at += len(b)
    return (np.concatenate(parts) if parts else np.zeros(0, np.uint8)), index


def _unpack_mask(bits: np.ndarray, entry) -> np.ndarray | None:
    if entry is None:
        return None
    at, n, shape = entry
    return _unbits(bits[at : at + n], shape)


def _pack_lines(lines: list) -> tuple[np.ndarray, np.ndarray]:
    lengths = np.array([len(p) for p in lines], np.int64)
    pts = (
        np.concatenate([np.asarray(p, np.float32).reshape(-1, 2) for p in lines])
        if lines
        else np.zeros((0, 2), np.float32)
    )
    return pts, lengths


def _unpack_lines(pts: np.ndarray, lengths: np.ndarray, dtype) -> list:
    out, at = [], 0
    for n in lengths:
        out.append(pts[at : at + n].astype(dtype))
        at += int(n)
    return out


def _write_npz(path: Path, arrays: dict) -> None:
    tmp = path.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, **arrays)
    tmp.replace(path)


def save(studio, look, folder: Path) -> Path:
    """Write the studio (ds.Studio) and its look (ds.Look) to `folder`;
    the render only when it is not the one written there already."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    layers, r = studio.layers, studio.layers.render
    base_written = (
        getattr(studio, "_saved_base", None) == (str(folder), id(r))
        and (folder / "base.npz").is_file()
    )
    base: dict[str, np.ndarray] = {}
    arrays: dict[str, np.ndarray] = {}
    if not base_written:
        base = {
            "colour": r.colour,
            "valid": _bits(r.valid),
            "depth": r.depth.astype(np.float32),
            "field": r.field.astype(np.float32),
            "normal": r.normal.astype(np.float16),
            "point": r.point.astype(np.float32),
            "pixel": r.pixel.astype(np.float32),
        }
    if r.untextured is not None and not base_written:
        base["untextured"] = _bits(r.untextured)
    line_dtypes = {}
    for name in ("structure", "ornament", "outline"):
        lines = (
            getattr(layers, "_full_outline", layers.outline)
            if name == "outline"
            else getattr(layers, name)
        )
        if not base_written:
            base[f"{name}_pts"], base[f"{name}_len"] = _pack_lines(lines)
        line_dtypes[name] = str(np.asarray(lines[0]).dtype) if lines else "float64"
    if layers.surface is not None and not base_written:
        base["surface"] = layers.surface.astype(np.float16)
    if studio.darkness is not None:
        arrays["darkness"] = studio.darkness.astype(np.float16)
    meta: dict = {
        "format": FORMAT,
        "camera": r.camera.to_json(),
        "settings": asdict(layers.settings),
        "look": asdict(look),
        "light": list(studio.light_angles),
        "line_dtypes": line_dtypes,
        "view": {
            "rows": np.asarray(studio.view.rows).tolist(),
            "eye": np.asarray(studio.view.eye).tolist(),
            "up": np.asarray(studio.view.up).tolist(),
            "cameras": None
            if studio.view.cameras is None
            else np.asarray(studio.view.cameras).tolist(),
        },
    }
    if layers.elements is not None:
        if not base_written:
            base["element_labels"] = layers.elements.labels.astype(np.int16)
        meta["elements"] = [asdict(e) for e in layers.elements.elements]
    if layers.shapes:
        arrays["shape_bits"], index = _pack_masks([s.mask for s in layers.shapes])
        arrays["shape_polys"], arrays["shape_poly_len"] = _pack_lines(
            [s.polygon for s in layers.shapes]
        )
        meta["shapes"] = [
            {k: v for k, v in s.__dict__.items() if k not in ("mask", "polygon")} | {"mask": i}
            for s, i in zip(layers.shapes, index, strict=True)
        ]
        for d in meta["shapes"]:
            d["box"] = [int(v) for v in d["box"]]
    strat = layers.strat
    if strat is not None:
        arrays["unit_bits"], index = _pack_masks([u.mask for u in strat.units])
        arrays["unit_polys"], arrays["unit_poly_len"] = _pack_lines(
            [u.polygon for u in strat.units]
        )
        meta["units"] = [
            {
                "number": u.number,
                "kind": u.kind,
                "description": u.description,
                "box": [int(v) for v in u.box],
                "shapes": [int(s) for s in u.shapes],
                "phase": u.phase,
                "colour": None if u.colour is None else [float(c) for c in u.colour],
                "size": u.size,
                "mask": i,
            }
            for u, i in zip(strat.units, index, strict=True)
        ]
        meta["relations"] = [asdict(x) for x in strat.relations]
    if not base_written:
        _write_npz(folder / "base.npz", base)
        studio._saved_base = (str(folder), id(r))
    _write_npz(folder / "session.npz", arrays)
    (folder / "session.json").write_text(
        json.dumps(meta, default=_plain, indent=1), encoding="utf-8"
    )
    return folder


def _plain(o):
    if isinstance(o, np.generic):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    raise TypeError(type(o))


def exists(folder: Path) -> bool:
    return all((Path(folder) / f).is_file() for f in ("session.json", "session.npz", "base.npz"))


def load(folder: Path, model=None):
    """(ds.Studio, ds.Look) as saved; the studio's model is `model`
    (read it from the chunk: the light needs it)."""
    from hylomorph.reconstruction import drawing_studio as ds
    from hylomorph.reconstruction import parts
    from hylomorph.reconstruction import shapes as sh
    from hylomorph.reconstruction import stratigraphy as su

    folder = Path(folder)
    meta = json.loads((folder / "session.json").read_text(encoding="utf-8"))
    a = dict(np.load(folder / "base.npz"))
    a.update(np.load(folder / "session.npz"))
    cam = ds.DrawingCamera.from_json(meta["camera"])
    shape = (cam.height, cam.width)
    render = ds.Render(
        cam,
        _unbits(a["valid"], shape),
        a["depth"].astype(np.float64),
        a["field"].astype(np.float64),
        a["normal"].astype(np.float32),
        a["point"].astype(np.float64),
        a["colour"],
        a["pixel"].astype(np.float64),
        _unbits(a["untextured"], shape) if "untextured" in a else None,
    )
    names = {f.name for f in fields(ds.StudioSettings)}
    settings = ds.StudioSettings(
        **{
            k: (tuple(v) if k == "vanishing" else v)
            for k, v in meta["settings"].items()
            if k in names
        }
    )
    lines = {
        n: _unpack_lines(a[f"{n}_pts"], a[f"{n}_len"], meta["line_dtypes"].get(n, "float64"))
        for n in ("structure", "ornament", "outline")
    }
    elements = None
    if "elements" in meta:
        elements = parts.Elements(
            a["element_labels"].astype(np.int32),
            [parts.Element(**{**e, "bbox": tuple(e["bbox"])}) for e in meta["elements"]],
        )
    layers = ds.Layers(
        render,
        lines["structure"],
        lines["ornament"],
        lines["outline"],
        a["surface"].astype(np.float32) if "surface" in a else None,
        settings,
        elements,
    )
    if "shapes" in meta:
        polys = _unpack_lines(a["shape_polys"], a["shape_poly_len"], np.float64)
        layers.set_shapes(
            [
                sh.Shape(
                    **{
                        **{k: v for k, v in d.items() if k != "mask"},
                        "box": tuple(d["box"]),
                        "mask": _unpack_mask(a["shape_bits"], d["mask"]),
                        "polygon": p,
                    }
                )
                for d, p in zip(meta["shapes"], polys, strict=True)
            ]
        )
    if "units" in meta:
        polys = _unpack_lines(a["unit_polys"], a["unit_poly_len"], np.float64)
        units = [
            su.Unit(
                d["number"],
                d["kind"],
                d["description"],
                _unpack_mask(a["unit_bits"], d["mask"]),
                tuple(d["box"]),
                p,
                d["shapes"],
                d["phase"],
                None if d["colour"] is None else tuple(d["colour"]),
                d["size"],
            )
            for d, p in zip(meta["units"], polys, strict=True)
        ]
        layers.strat = su.Stratigraphy(units, [su.Relation(**x) for x in meta["relations"]])
    v = meta["view"]
    view = ds.ViewSpec(
        np.asarray(v["rows"]),
        np.asarray(v["eye"]),
        np.asarray(v["up"]),
        None if v["cameras"] is None else np.asarray(v["cameras"]),
    )
    studio = ds.Studio(
        model,
        layers,
        view,
        a["darkness"].astype(np.float32) if "darkness" in a else None,
        tuple(meta["light"]),
    )
    studio._saved_base = (str(folder), id(render))
    look_names = {f.name for f in fields(ds.Look)}
    look = ds.Look(**{k: v for k, v in meta["look"].items() if k in look_names})
    return studio, look


def open_saved(
    folder: Path, texture_dir: Path | None, mesh_path: Path | None, progress=None, cancel_token=None
):
    """(ds.Studio, ds.Look) of a kept studio, with the chunk's model read
    again (a stage)."""
    from hylomorph.reconstruction import drawing_studio as ds

    say = progress or (lambda _m: None)
    say("Reading the model…")
    model = ds.load_model(texture_dir, mesh_path)
    say("Reading the drawing…")
    return load(folder, model)
