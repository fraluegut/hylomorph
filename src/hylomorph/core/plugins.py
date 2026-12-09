"""Custom nodes: Python files that add a processing step to the graph,
the batch and the command line (as Meshroom's custom nodes do).

A plugin is a `.py` file in the plugins folder (`~/.config/hylomorph/
plugins`, `%APPDATA%\\hylomorph\\plugins` on Windows, or any folder in
the HYLOMORPH_PLUGINS environment variable, separated like PATH). It is
your own code and runs with your rights: only put files there you trust.

It defines a node and a function::

    NODE = {
        "name": "Thin Dense Cloud",          # shown in Add Node, batch, `hylomorph jobs`
        "input": "dense",                    # photos | sparse | dense | mesh | textured
        "output": "dense",                   # the same types, or None (an export)
        "settings": {"keep_every": 2},       # defaults; their types are kept
        "choices": {},                       # setting -> allowed values (optional)
        "help": "Keep one point in N",
    }

    def run(context, settings, progress):
        ...                                  # read context.dense_cloud_path, write into context.output_dir
        return {"dense_cloud_path": str(path)}   # what changed: dense_cloud_path and/or mesh_path

`context` (PluginContext) gives the chunk's files: photos, alignment,
dense cloud, model, texture, scale, and a new folder for the outputs.
"""

from __future__ import annotations

import importlib.util
import os
import sys
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from types import ModuleType
from typing import Any

TYPES = ("photos", "sparse", "dense", "mesh", "textured", "dem", "ortho")
#: Outputs a plugin may hand back (chunk fields).
RESULT_KEYS = ("dense_cloud_path", "mesh_path")

#: name -> module of every loaded plugin
PLUGINS: dict[str, ModuleType] = {}


def config_dir() -> Path:
    if sys.platform == "win32" and os.environ.get("APPDATA"):
        return Path(os.environ["APPDATA"]) / "hylomorph"
    return Path(os.environ.get("XDG_CONFIG_HOME") or Path.home() / ".config") / "hylomorph"


def plugin_dirs() -> list[Path]:
    dirs = [config_dir() / "plugins"]
    dirs += [Path(p) for p in os.environ.get("HYLOMORPH_PLUGINS", "").split(os.pathsep) if p]
    return dirs


@dataclass
class PluginContext:
    chunk_name: str
    output_dir: Path
    photos: dict[str, Path] = field(default_factory=dict)  # image id -> file
    sparse_model_dir: Path | None = None
    image_dir: Path | None = None
    dense_cloud_path: Path | None = None
    mesh_path: Path | None = None
    texture_dir: Path | None = None
    metres_per_unit: float | None = None


def _validate(module: ModuleType, path: Path) -> dict[str, Any]:
    node = getattr(module, "NODE", None)
    if not isinstance(node, dict) or not callable(getattr(module, "run", None)):
        raise TypeError("it needs a NODE dict and a run(context, settings, progress) function")
    name = node.get("name")
    if not isinstance(name, str) or not name.strip():
        raise ValueError("NODE needs a name")
    if node.get("input") not in TYPES or (
        node.get("output") is not None and node.get("output") not in TYPES
    ):
        raise ValueError(
            f"NODE input/output must be one of {', '.join(TYPES)} (output may be None)"
        )
    if not isinstance(node.get("settings", {}), dict):
        raise TypeError("NODE settings must be a dict of defaults")
    return node


def register(module: ModuleType, path: Path | None = None) -> str:
    """Add a plugin's node to the graph, the batch and the command line."""
    from hylomorph.core import batch, graph

    node = _validate(module, path or Path("?"))
    name = node["name"]
    if name in batch.JOB_TYPES and name not in PLUGINS:
        raise ValueError(f"'{name}' is already a built-in step")
    choices = {k: tuple(v) for k, v in (node.get("choices") or {}).items()}
    batch.JOB_TYPES[name] = batch.JobType(
        name,
        None,
        choices,
        extra=dict(node.get("settings") or {}),
        help=str(node.get("help", "Custom node")) + " (plugin)",
    )
    batch.PER_CHUNK = frozenset(batch.PER_CHUNK | {name})
    graph.PORTS[name] = ((node["input"],), node.get("output"))
    PLUGINS[name] = module
    return name


def load(dirs: list[Path] | None = None) -> list[tuple[Path, str | None]]:
    """Load every plugin file; (path, None) when loaded, (path, error)."""
    report: list[tuple[Path, str | None]] = []
    for folder in dirs if dirs is not None else plugin_dirs():
        if not folder.is_dir():
            continue
        for path in sorted(folder.glob("*.py")):
            if path.name.startswith("_"):
                continue
            try:
                spec = importlib.util.spec_from_file_location(f"hylomorph_plugin_{path.stem}", path)
                if spec is None or spec.loader is None:
                    raise ImportError(f"cannot load {path}")
                module = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(module)
                register(module, path)
                report.append((path, None))
            except Exception as exc:  # noqa: BLE001 — a broken plugin is reported, never fatal
                report.append((path, f"{type(exc).__name__}: {exc}"))
    return report


_LOADED: list[tuple[Path, str | None]] | None = None


def load_once() -> list[tuple[Path, str | None]]:
    """load() the plugins folders the first time; then the same report."""
    global _LOADED
    if _LOADED is None:
        _LOADED = load()
    return _LOADED


def run(
    name: str,
    context: PluginContext,
    settings: dict[str, Any],
    progress: Callable[[str], None] | None = None,
    cancel_token=None,
) -> dict[str, str]:
    """Run a plugin node; returns the chunk fields it changed."""
    module = PLUGINS[name]
    say = progress or (lambda _m: None)
    context.output_dir.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    result = module.run(context, dict(settings), say) or {}
    if not isinstance(result, dict):
        raise TypeError(f"{name}: run() must return a dict (or None)")
    unknown = set(result) - set(RESULT_KEYS)
    if unknown:
        raise ValueError(
            f"{name}: unknown results {', '.join(sorted(unknown))} (allowed: {', '.join(RESULT_KEYS)})"
        )
    for key, value in result.items():
        if not Path(value).exists():
            raise ValueError(f"{name}: {key} {value} does not exist")
    say(f"{name} done ({time.monotonic() - started:.0f}s).")
    return {k: str(v) for k, v in result.items()}


EXAMPLE = '''"""Example Hylomorph plugin: keep one dense point in N (a lighter cloud)."""

NODE = {
    "name": "Thin Dense Cloud",
    "input": "dense",
    "output": "dense",
    "settings": {"keep_every": 2},
    "help": "Keep one dense point in N",
}


def run(context, settings, progress):
    from hylomorph.engines.colmap.mvs import read_ply_points, write_ply_points

    cloud = read_ply_points(context.dense_cloud_path)
    n = max(1, int(settings["keep_every"]))
    thinned = cloud.subset(slice(None, None, n))
    out = context.output_dir / "thinned.ply"
    write_ply_points(thinned, out)
    progress(f"{len(cloud):,} points -> {len(thinned):,}")
    return {"dense_cloud_path": str(out)}
'''
