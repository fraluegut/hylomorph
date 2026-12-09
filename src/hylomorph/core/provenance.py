"""Processing record ("flow"): what was done to which photos, with what.

Every main stage that runs on a chunk appends a step to
``chunk.processing_steps``: the stage, the engine and its version, the
exact settings, the random seed, when and how long, and the result's
metrics. Other edits (deleting points, moving the ground…) are recorded as
manual steps: they are listed, but cannot be replayed. Steps live in the
chunk, so undo/redo keeps the record matching the current result.

A flow file (``.hylflow``, JSON) adds the input photos (name, size, SHA-256)
and the software environment, so anyone with the same photos can replay
it (File > Replay Processing Flow) and compare (Tools > Compare Flows).

Reproducing is not bit-identical: feature matching uses random sampling
(seeded here) and GPU/multi-threaded work varies slightly, so results
match within a tolerance that the metrics show.
"""

from __future__ import annotations

import hashlib
import json
import platform
import subprocess
import sys
import time
from collections.abc import Callable
from dataclasses import asdict, fields, is_dataclass
from importlib import metadata
from pathlib import Path
from typing import Any

import numpy as np

from hylomorph.engines.cancel import CancelToken, check

FORMAT = "hylomorph-flow"
FORMAT_VERSION = 1
SEED = 0

#: stage -> (engine, python package whose version identifies it)
ENGINES: dict[str, tuple[str, str | None]] = {
    "Align Photos": ("COLMAP feature matching + SfM", "pycolmap"),
    "Add Photos to Alignment": ("COLMAP feature matching + SfM", "pycolmap"),
    "Build Dense Cloud": ("COLMAP PatchMatch stereo + fusion", "pycolmap"),
    "Build Model": ("Open3D screened Poisson or Hylomorph Delaunay graph cut", "open3d"),
    "Clean Model": ("Hylomorph adaptive retopology", None),
    "Refine Mesh": ("Hylomorph photo-consistency refinement", None),
    "Build Texture": ("Hylomorph mosaic texturing", None),
    "Build Gaussian Splats": ("gsplat 3D Gaussian Splatting", "gsplat"),
    "Build DEM": ("Hylomorph DEM", None),
    "Build Orthomosaic": ("Hylomorph orthomosaic", None),
    "Analyse Precision": ("Hylomorph precision map", None),
    "Enhance Photos": (
        "Hylomorph enhancement (SCUNet, Restormer, Real-ESRGAN, SwinIR via spandrel)",
        "spandrel",
    ),
    "Photo Copy": ("Hylomorph photo copies (Pillow JPEG)", "pillow"),
    "Set Scale": ("Scale", None),
}

#: Stages a replay can run (as Batch Process jobs).
REPLAYABLE = frozenset(ENGINES)

#: Lists in results whose length says nothing new.
SKIP_COUNTS = frozenset({"frame", "points_per_image", "camera_poses"})

PACKAGES = (
    "hylomorph",
    "pycolmap",
    "open3d",
    "numpy",
    "scipy",
    "pillow",
    "tifffile",
    "PySide6",
    "torch",
)


# ------------------------------------------------------------ environment


#: Distributions that provide a package under another name (CUDA builds).
ALIASES = {"pycolmap": ("pycolmap", "pycolmap-cuda12", "pycolmap-cuda11")}


def _version(package: str | None) -> str | None:
    if package is None:
        return None
    for name in ALIASES.get(package, (package,)):
        try:
            version = metadata.version(name)
        except metadata.PackageNotFoundError:
            continue
        return f"{version} ({name})" if name != package else version
    try:
        module = __import__(package)
    except ImportError:
        return None
    return getattr(module, "__version__", None)


def _git_commit() -> str | None:
    root = Path(__file__).resolve().parents[3]
    if not (root / ".git").exists():
        return None
    try:
        out = subprocess.run(
            ["git", "-C", str(root), "describe", "--always", "--dirty"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return out.stdout.strip() or None


def _gpu() -> str | None:
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    line = out.stdout.strip().splitlines()[0] if out.stdout.strip() else ""
    return (
        f"{line.split(',')[0].strip()} (driver {line.split(',')[1].strip()})"
        if "," in line
        else None
    )


def environment() -> dict[str, Any]:
    env: dict[str, Any] = {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "hylomorph_commit": _git_commit(),
        "gpu": _gpu(),
        "packages": {p: v for p in PACKAGES if (v := _version(p))},
    }
    try:
        import pycolmap

        env["pycolmap_cuda"] = bool(getattr(pycolmap, "has_cuda", False))
    except ImportError:
        pass
    return env


def engine_info(stage: str) -> dict[str, Any]:
    name, package = ENGINES.get(stage, (stage, None))
    return {
        "name": name,
        "package": package,
        "version": _version(package) if package else _version("hylomorph"),
    }


# ------------------------------------------------------------------ steps


def _plain(value: Any) -> Any:
    """JSON-friendly copy of settings and metrics."""
    if is_dataclass(value) and not isinstance(value, type):
        return _plain(asdict(value))
    if isinstance(value, dict):
        return {str(k): _plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(v) for v in value]
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


def result_metrics(result: Any) -> tuple[dict[str, Any], dict[str, str]]:
    """(metrics, output paths) from a stage result: its numbers and text
    (one level of nested results flattened), and its paths."""
    metrics: dict[str, Any] = {}
    outputs: dict[str, str] = {}
    if result is None:
        return metrics, outputs
    if (
        hasattr(result, "precision")
        and hasattr(result, "views")
        and isinstance(result.views, np.ndarray)
    ):
        sigma = np.asarray(result.precision, dtype=np.float64)
        finite = np.isfinite(sigma)
        metrics["points"] = len(sigma)
        metrics["median_precision"] = float(np.median(sigma[finite])) if finite.any() else None
        metrics["median_views"] = float(np.median(result.views))
        metrics["share_measurable"] = float(finite.mean()) if len(sigma) else 0.0
        metrics["sigma_px"] = float(result.sigma_px)
        return metrics, outputs
    if not is_dataclass(result):
        return metrics, outputs

    def walk(obj: Any, prefix: str) -> None:
        for f in fields(obj):
            value = getattr(obj, f.name)
            key = f"{prefix}{f.name}"
            if isinstance(value, Path):
                outputs[key] = str(value)
            elif isinstance(value, bool | int | float | str) and not isinstance(value, np.ndarray):
                if f.name in ("frame",):
                    continue
                metrics[key] = _plain(value)
            elif is_dataclass(value) and not prefix:
                walk(value, f"{f.name}.")
            elif isinstance(value, list | dict) and f.name not in SKIP_COUNTS and not prefix:
                metrics[f"{key}_count"] = len(value)

    walk(result, "")
    for key in [k for k in metrics if k.endswith("point_cloud_count")]:
        del metrics[key]
    return metrics, outputs


def make_step(
    stage: str,
    settings: Any,
    result: Any,
    started: float,
    seconds: float,
    seed: int | None = SEED,
    context: dict[str, Any] | None = None,
) -> dict[str, Any]:
    metrics, outputs = result_metrics(result)
    return {
        "stage": stage,
        "replayable": stage in REPLAYABLE,
        "engine": engine_info(stage),
        "settings": _plain(settings) if settings is not None else {},
        "seed": seed,
        "context": _plain(context or {}),
        "started": time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime(started)),
        "seconds": round(float(seconds), 2),
        "metrics": metrics,
        "outputs": outputs,
    }


def manual_step(label: str, context: dict[str, Any] | None = None) -> dict[str, Any]:
    return {
        "stage": label,
        "replayable": False,
        "manual": True,
        "context": _plain(context or {}),
        "started": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }


# ----------------------------------------------------------------- photos


def file_hash(path: Path, chunk_size: int = 1 << 20) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        while block := handle.read(chunk_size):
            digest.update(block)
    return digest.hexdigest()


def photo_manifest(
    chunk, progress: Callable[[str], None] | None = None, cancel_token: CancelToken | None = None
) -> list[dict[str, Any]]:
    """Name, size, SHA-256, pixels and camera of every original photo."""
    say = progress or (lambda _m: None)
    images = sorted(chunk.images.values(), key=lambda im: im.name)
    out = []
    for k, image in enumerate(images):
        check(cancel_token)
        if k % 10 == 0:
            say(f"Fingerprinting photos: {k + 1}/{len(images)} photos")
        path = Path(image.path)
        exif = image.exif
        entry: dict[str, Any] = {
            "name": path.name,
            "bytes": path.stat().st_size if path.is_file() else None,
            "sha256": file_hash(path) if path.is_file() else None,
            "width": image.width,
            "height": image.height,
            "camera": " ".join(x for x in (exif.camera_make, exif.camera_model) if x) or None,
            "gps": exif.gps_latitude is not None,
        }
        if exif.focal_length_mm:
            entry["focal_mm"] = exif.focal_length_mm
        out.append(entry)
    return out


def hash_folder(
    folder: Path,
    progress: Callable[[str], None] | None = None,
    cancel_token: CancelToken | None = None,
) -> dict[str, Path]:
    """SHA-256 -> path for every image file in a folder (not recursive)."""
    from hylomorph.core.image import SUPPORTED_EXTENSIONS

    say = progress or (lambda _m: None)
    files = sorted(
        p
        for p in Path(folder).iterdir()
        if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS
    )
    out: dict[str, Path] = {}
    for k, path in enumerate(files):
        check(cancel_token)
        if k % 10 == 0:
            say(f"Fingerprinting photos: {k + 1}/{len(files)} photos")
        out.setdefault(file_hash(path), path)
    return out


def match_photos(flow: dict[str, Any], available: dict[str, Path]) -> tuple[list[Path], list[str]]:
    """(the flow's photos found among `available` by SHA-256, in the flow's
    order; names of those missing)."""
    found, missing = [], []
    for photo in flow.get("photos", []):
        path = available.get(photo.get("sha256") or "")
        if path is None:
            missing.append(photo["name"])
        else:
            found.append(path)
    return found, missing


# ------------------------------------------------------------------ flows


def current_result(chunk) -> dict[str, Any]:
    """What the chunk holds now, in a few numbers."""

    def last(stage: str) -> dict[str, Any]:
        for step in reversed(chunk.processing_steps):
            if step.get("stage") == stage:
                return step.get("metrics", {})
        return {}

    align = last("Align Photos")
    result: dict[str, Any] = {
        "photos": chunk.photo_count,
        "cameras_aligned": align.get("cameras_aligned"),
        "mean_reprojection_error_px": align.get("mean_reprojection_error"),
        "tie_points": align.get("sparse_point_count"),
        "dense_points": last("Build Dense Cloud").get("point_count"),
        "model_faces": (
            last("Clean Model").get("faces_after")
            if chunk.mesh_detail_path
            else last("Build Model").get("face_count")
        ),
        "texture_size": last("Build Texture").get("texture_size"),
        "metres_per_unit": chunk.metres_per_unit,
        "dem_resolution": last("Build DEM").get("info.resolution"),
        "ortho_resolution": last("Build Orthomosaic").get("info.resolution"),
        "median_precision": last("Analyse Precision").get("median_precision"),
    }
    return {k: v for k, v in result.items() if v is not None}


def fingerprint(flow: dict[str, Any]) -> str:
    """Short id of what was done to what: the photos' hashes and the
    steps' stages and settings (not times, paths or results). Two runs of
    the same flow on the same photos share it."""
    core = {
        "photos": sorted(p.get("sha256") or p["name"] for p in flow.get("photos", [])),
        "steps": [
            [s.get("stage"), s.get("settings", {}), s.get("seed")] for s in flow.get("steps", [])
        ],
    }
    return hashlib.sha256(json.dumps(core, sort_keys=True).encode()).hexdigest()[:12]


def build_flow(
    project_name: str, chunk, photos: list[dict[str, Any]], env: dict[str, Any] | None = None
) -> dict:
    flow = {
        "format": FORMAT,
        "format_version": FORMAT_VERSION,
        "created": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "project": project_name,
        "chunk": chunk.name,
        "environment": env if env is not None else environment(),
        "photos": photos,
        "steps": [dict(s) for s in chunk.processing_steps],
        "result": current_result(chunk),
    }
    flow["fingerprint"] = fingerprint(flow)
    return flow


def save_flow(path: Path, flow: dict[str, Any]) -> None:
    Path(path).write_text(json.dumps(flow, indent=1, ensure_ascii=False), encoding="utf-8")


def load_flow(path: Path) -> dict[str, Any]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(data, dict) or data.get("format") != FORMAT:
        raise ValueError("Not a Hylomorph processing flow")
    if int(data.get("format_version", 0)) > FORMAT_VERSION:
        raise ValueError("This flow was written by a newer Hylomorph")
    return data


def replay_plan(
    flow: dict[str, Any],
) -> tuple[list[tuple[str, dict[str, Any]]], list[dict[str, Any]]]:
    """(jobs as (batch job kind, settings) in order, the manual steps that
    cannot be replayed). Only the steps leading to the result are listed,
    so a stage run twice counts once per run, in order."""
    jobs: list[tuple[str, dict[str, Any]]] = []
    manual: list[dict[str, Any]] = []
    for step in flow.get("steps", []):
        stage = step.get("stage", "")
        if step.get("replayable") and stage in REPLAYABLE:
            jobs.append((stage, dict(step.get("settings", {}))))
        elif not step.get("input"):
            manual.append(step)
    return jobs, manual


def compare(a: dict[str, Any], b: dict[str, Any]) -> dict[str, Any]:
    """Side by side: photos in common, steps (settings that differ) and
    results (with the relative change)."""
    hashes_a = {p.get("sha256") for p in a.get("photos", [])}
    hashes_b = {p.get("sha256") for p in b.get("photos", [])}
    steps = []
    for k in range(max(len(a.get("steps", [])), len(b.get("steps", [])))):
        sa = a["steps"][k] if k < len(a.get("steps", [])) else None
        sb = b["steps"][k] if k < len(b.get("steps", [])) else None
        diff = {}
        if sa and sb:
            keys = set(sa.get("settings", {})) | set(sb.get("settings", {}))
            diff = {
                key: (sa.get("settings", {}).get(key), sb.get("settings", {}).get(key))
                for key in sorted(keys)
                if sa.get("settings", {}).get(key) != sb.get("settings", {}).get(key)
            }
        steps.append(
            {
                "a": sa,
                "b": sb,
                "settings_diff": diff,
                "same_stage": bool(sa and sb and sa.get("stage") == sb.get("stage")),
            }
        )
    results = []
    ra, rb = a.get("result", {}), b.get("result", {})
    for key in list(dict.fromkeys([*ra, *rb])):
        va, vb = ra.get(key), rb.get(key)
        change = None
        if isinstance(va, int | float) and isinstance(vb, int | float) and va:
            change = (vb - va) / abs(va)
        results.append((key, va, vb, change))
    return {
        "same_photos": hashes_a == hashes_b,
        "photos_only_a": len(hashes_a - hashes_b),
        "photos_only_b": len(hashes_b - hashes_a),
        "same_flow": a.get("fingerprint") == b.get("fingerprint"),
        "steps": steps,
        "results": results,
    }
