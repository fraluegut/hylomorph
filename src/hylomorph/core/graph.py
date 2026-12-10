"""Processing graph, as in Meshroom: stages as nodes joined by typed links.

Each node is a stage (Align Photos, Build Dense Cloud…) with an engine, its
settings, and one input linked to the output of an upstream node. What a
node is linked to decides where it takes its data from: Build Model from
the dense or the sparse cloud, Build DEM from the dense cloud or the
model, Build Orthomosaic onto the DEM, the model or a plane from the tie
points.

A node's state comes from the chunk's processing record (core.provenance):
it is *done* when the last run of its stage used the node's engine and
settings, after its upstream node's run, and the upstream node is done
too; *outdated* when it ran but something changed; *not run* otherwise.
Computing a node runs it and whatever is not done upstream, skipping the
rest (Meshroom's cache, from the record).

A chunk holds one result per stage, so each stage appears once.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from hylomorph.core import batch, provenance

FORMAT = "hylomorph-graph"

#: kind -> (accepted input types, output type)
PORTS: dict[str, tuple[tuple[str, ...], str | None]] = {
    "Photos": ((), "photos"),
    "Photo Copy": (("photos",), "photos"),
    "Enhance Photos": (("photos",), "photos"),
    "Align Photos": (("photos",), "sparse"),
    "Set Scale": (("sparse",), "sparse"),
    "Build Dense Cloud": (("sparse",), "dense"),
    "Build Model": (("dense", "sparse"), "mesh"),
    "Clean Model": (("dense",), "mesh"),
    "Refine Mesh": (("mesh",), "mesh"),
    "Build Texture": (("mesh",), "textured"),
    "Build Gaussian Splats": (("sparse",), "splats"),
    "Clean Gaussian Splats": (("splats",), "splats"),
    "Build DEM": (("dense", "mesh"), "dem"),
    "Build Orthomosaic": (("dem", "mesh", "dense", "sparse"), "ortho"),
    "Analyse Precision": (("dense",), "precision"),
    "Export DEM": (("dem",), None),
    "Export Orthomosaic": (("ortho",), None),
}

TYPE_NAMES = {
    "photos": "photos",
    "sparse": "tie points",
    "dense": "dense cloud",
    "mesh": "model",
    "textured": "textured model",
    "dem": "DEM",
    "ortho": "orthomosaic",
    "precision": "precision map",
    "splats": "Gaussian splats",
}

#: The setting the link decides: kind -> (setting, {input type: value}).
SOURCE: dict[str, tuple[str, dict[str, str]]] = {
    "Build Model": ("source", {"dense": "Dense cloud", "sparse": "Sparse cloud"}),
    "Build DEM": ("source", {"dense": "Dense cloud", "mesh": "Mesh"}),
    "Build Orthomosaic": (
        "surface",
        {"dem": "DEM", "mesh": "Mesh", "dense": "Dense cloud", "sparse": "Plane"},
    ),
}

#: Engines per stage: key -> (shown name, the engine name the record keeps).
#: One each for now; other engines (AliceVision, OpenMVS, MicMac) plug in here.
ENGINES: dict[str, dict[str, str]] = {
    kind: {"Hylomorph" if name.startswith("Hylomorph") else name.split()[0]: name}
    for kind, (name, _package) in provenance.ENGINES.items()
}

#: A few results shown on each node.
KEY_METRICS: dict[str, tuple[str, ...]] = {
    "Align Photos": ("cameras_aligned", "cameras_total", "mean_reprojection_error"),
    "Build Dense Cloud": ("point_count",),
    "Build Model": ("face_count",),
    "Clean Model": ("faces_after", "tolerance"),
    "Build Texture": ("texture_size", "pages", "textured_face_fraction"),
    "Build DEM": ("info.resolution", "info.coverage"),
    "Build Orthomosaic": ("info.resolution", "info.photos_used"),
    "Analyse Precision": ("median_precision",),
    "Build Gaussian Splats": ("gaussian_count", "psnr"),
    "Clean Gaussian Splats": ("after", "psnr_after"),
    "Photo Copy": ("max_size",),
    "Enhance Photos": ("photos", "peak_vram_mb"),
    "Set Scale": ("metres_per_unit",),
}

DONE, OUTDATED, NOT_RUN, ALWAYS = "done", "outdated", "not run", "runs every time"


@dataclass
class Node:
    id: str
    kind: str
    values: dict[str, Any] = field(default_factory=dict)  # settings (the link-decided one excluded)
    engine: str = ""
    x: float = 0.0
    y: float = 0.0
    input: str | None = None  # upstream node id
    collapsed: bool = False  # drawn as its header only (editor)

    def __post_init__(self) -> None:
        if self.kind not in PORTS:
            raise ValueError(f"Unknown node: {self.kind}")
        if self.kind != "Photos":
            defaults = batch.default_values(self.kind)
            hidden = SOURCE.get(self.kind, ("", {}))[0]
            self.values = {k: self.values.get(k, v) for k, v in defaults.items() if k != hidden}
        engines = ENGINES.get(self.kind, {})
        if engines and self.engine not in engines:
            self.engine = next(iter(engines))


@dataclass
class Graph:
    nodes: dict[str, Node] = field(default_factory=dict)

    # -- editing ---------------------------------------------------------

    def add(self, kind: str, x: float = 0.0, y: float = 0.0, values: dict | None = None) -> Node:
        if kind != "Photos" and any(n.kind == kind for n in self.nodes.values()):
            raise ValueError(f"The graph already has {kind}: a chunk keeps one result per stage")
        if kind == "Photos" and any(n.kind == "Photos" for n in self.nodes.values()):
            raise ValueError("The graph already has its photos")
        number = 1
        while f"n{number}" in self.nodes:
            number += 1
        node = Node(f"n{number}", kind, dict(values or {}), x=x, y=y)
        self.nodes[node.id] = node
        return node

    def remove(self, node_id: str) -> None:
        self.nodes.pop(node_id, None)
        for node in self.nodes.values():
            if node.input == node_id:
                node.input = None

    def can_link(self, source_id: str, target_id: str) -> bool:
        source, target = self.nodes.get(source_id), self.nodes.get(target_id)
        if source is None or target is None or source_id == target_id:
            return False
        out_type = PORTS[source.kind][1]
        if out_type is None or out_type not in PORTS[target.kind][0]:
            return False
        return target_id not in self.upstream(source_id) | {source_id}  # no cycles

    def link(self, source_id: str, target_id: str) -> None:
        if not self.can_link(source_id, target_id):
            raise ValueError("Those cannot be linked")
        self.nodes[target_id].input = source_id

    def upstream(self, node_id: str) -> set[str]:
        seen: set[str] = set()
        node = self.nodes.get(node_id)
        while node is not None and node.input and node.input not in seen:
            seen.add(node.input)
            node = self.nodes.get(node.input)
        return seen

    def input_type(self, node: Node) -> str | None:
        source = self.nodes.get(node.input) if node.input else None
        return PORTS[source.kind][1] if source is not None else None

    def settings(self, node: Node) -> dict[str, Any]:
        """The node's settings with the link-decided one filled in."""
        values = dict(node.values)
        if node.kind in SOURCE:
            name, by_type = SOURCE[node.kind]
            kind = self.input_type(node)
            if kind in by_type:
                values[name] = by_type[kind]
        return values

    def order(self) -> list[Node]:
        """Upstream first (topological)."""
        depth = {nid: len(self.upstream(nid)) for nid in self.nodes}
        return sorted(self.nodes.values(), key=lambda n: (depth[n.id], n.y, n.id))

    def problems(self) -> list[str]:
        out = []
        for node in self.order():
            if node.kind != "Photos" and not node.input:
                accepted = " or ".join(TYPE_NAMES[t] for t in PORTS[node.kind][0])
                out.append(f"{node.kind} needs an input ({accepted})")
        return out

    def layout(
        self, heights: dict[str, float] | None = None, column: float = 300.0, gap: float = 40.0
    ) -> None:
        """Columns by depth, nodes in a column one under another (`heights`:
        node id -> drawn height, for the gaps; 130 when not given)."""
        columns: dict[int, list[Node]] = {}
        for node in self.order():
            columns.setdefault(len(self.upstream(node.id)), []).append(node)
        for depth, nodes in columns.items():
            y = 0.0
            for node in nodes:
                node.x, node.y = depth * column, y
                y += (heights or {}).get(node.id, 130.0) + gap

    # -- identity --------------------------------------------------------

    def node_hash(self, node: Node, photos: str = "") -> str:
        """Id of what the node computes: its stage, engine and settings
        and everything upstream (like Meshroom's node uid)."""
        parts: list[Any] = []
        current: Node | None = node
        while current is not None:
            parts.append([current.kind, current.engine, self.settings(current)])
            current = self.nodes.get(current.input) if current.input else None
        parts.append(photos)
        return hashlib.sha256(json.dumps(parts, sort_keys=True, default=str).encode()).hexdigest()[
            :10
        ]

    # -- state from the processing record ---------------------------------

    def states(self, steps: list[dict[str, Any]], photo_count: int) -> dict[str, dict[str, Any]]:
        """node id -> {state, step (the matching run, or None), index,
        edited (manual edits after it)}."""
        out: dict[str, dict[str, Any]] = {}
        last_input = max((i for i, s in enumerate(steps) if s.get("input")), default=-1)
        manual_after = [
            i for i, s in enumerate(steps) if not s.get("replayable") and not s.get("input")
        ]
        for node in self.order():
            if node.kind == "Photos":
                out[node.id] = {
                    "state": DONE if photo_count else NOT_RUN,
                    "step": None,
                    "index": last_input,
                    "edited": False,
                }
                continue
            if node.kind.startswith("Export"):
                out[node.id] = {"state": ALWAYS, "step": None, "index": -1, "edited": False}
                continue
            index = max(
                (i for i, s in enumerate(steps) if s.get("stage") == node.kind), default=None
            )
            if index is None:
                out[node.id] = {"state": NOT_RUN, "step": None, "index": -1, "edited": False}
                continue
            step = steps[index]
            up = out.get(node.input) if node.input else None
            fresh = (
                up is not None
                and up["state"] == DONE
                and up["index"] < index
                and _engine_matches(node, step)
                and _settings_match(self.settings(node), step.get("settings", {}))
            )
            edited = any(i > index for i in manual_after)
            out[node.id] = {
                "state": DONE if fresh else OUTDATED,
                "step": step,
                "index": index,
                "edited": edited,
            }
        return out

    def run_plan(self, targets: Iterable[str], states: dict[str, dict[str, Any]]) -> list[Node]:
        """The nodes to run, upstream first, for these targets: each target
        and whatever upstream of it is not done. A node downstream of one
        that runs is not done any more, so it runs too if it is a target."""
        wanted: set[str] = set()
        for target in targets:
            wanted.add(target)
            wanted |= self.upstream(target)
        plan: list[Node] = []
        rerun: set[str] = set()
        for node in self.order():
            if node.id not in wanted or node.kind == "Photos":
                continue
            upstream_reruns = node.input in rerun
            if states.get(node.id, {}).get("state") != DONE or upstream_reruns:
                plan.append(node)
                rerun.add(node.id)
        return plan

    def jobs(self, plan: list[Node]) -> list[batch.BatchJob]:
        return [batch.BatchJob(node.kind, self.settings(node), all_chunks=False) for node in plan]

    # -- files and templates ---------------------------------------------

    def to_json(self) -> dict[str, Any]:
        return {"format": FORMAT, "nodes": [asdict(n) for n in self.nodes.values()]}

    @classmethod
    def from_json(cls, data: dict[str, Any]) -> Graph:
        if data.get("format") != FORMAT:
            raise ValueError("Not a Hylomorph processing graph")
        graph = cls()
        for item in data.get("nodes", []):
            node = Node(**item)
            graph.nodes[node.id] = node
        for node in graph.nodes.values():
            if node.input and node.input not in graph.nodes:
                node.input = None
        return graph

    def save(self, path: Path) -> None:
        Path(path).write_text(json.dumps(self.to_json(), indent=1), encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> Graph:
        return cls.from_json(json.loads(Path(path).read_text(encoding="utf-8")))


def _engine_matches(node: Node, step: dict[str, Any]) -> bool:
    expected = ENGINES.get(node.kind, {}).get(node.engine)
    recorded = (step.get("engine") or {}).get("name")
    return expected is None or recorded is None or expected == recorded


def _settings_match(wanted: dict[str, Any], recorded: dict[str, Any]) -> bool:
    for key, value in wanted.items():
        if key == "folder":
            continue
        got: Any = recorded.get(key)
        if isinstance(value, float) or isinstance(got, float):
            try:
                if abs(float(value) - float(got)) > 1e-9 * max(1.0, abs(float(value))):
                    return False
            except (TypeError, ValueError):
                return False
        elif isinstance(value, (list, tuple)) or isinstance(got, (list, tuple)):
            if list(value or []) != list(got or []):
                return False
        elif value != got:
            return False
    return True


TEMPLATES: dict[str, list[tuple[str, str | None, dict[str, Any]]]] = {
    # (kind, upstream kind, settings)
    "3D model (textured)": [
        ("Photos", None, {}),
        ("Align Photos", "Photos", {}),
        ("Build Dense Cloud", "Align Photos", {}),
        ("Build Model", "Build Dense Cloud", {}),
        ("Build Texture", "Build Model", {}),
    ],
    "Light model (clean)": [
        ("Photos", None, {}),
        ("Align Photos", "Photos", {}),
        ("Build Dense Cloud", "Align Photos", {}),
        ("Clean Model", "Build Dense Cloud", {}),
        ("Build Texture", "Clean Model", {}),
    ],
    "Drone map (DEM + orthomosaic)": [
        ("Photos", None, {}),
        ("Align Photos", "Photos", {}),
        ("Build Dense Cloud", "Align Photos", {"quality": "Low"}),
        ("Build DEM", "Build Dense Cloud", {}),
        ("Build Orthomosaic", "Build DEM", {}),
        ("Analyse Precision", "Build Dense Cloud", {}),
    ],
    "Quick orthomosaic (plane, no dense cloud)": [
        ("Photos", None, {}),
        ("Align Photos", "Photos", {}),
        ("Build Orthomosaic", "Align Photos", {}),
    ],
}


def templates_dir() -> Path:
    from hylomorph.core.plugins import config_dir

    return config_dir() / "templates"


def user_templates() -> dict[str, Path]:
    """Graphs saved as templates by the user: name -> file."""
    folder = templates_dir()
    return (
        {p.stem.replace("_", " "): p for p in sorted(folder.glob("*.json"))}
        if folder.is_dir()
        else {}
    )


def save_template(graph: Graph, name: str) -> Path:
    safe = (
        "_".join("".join(c if c.isalnum() or c == "-" else " " for c in name).split()) or "template"
    )
    path = templates_dir() / f"{safe}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    graph.save(path)
    return path


def from_template(name: str) -> Graph:
    if name not in TEMPLATES and name in user_templates():
        return Graph.load(user_templates()[name])
    graph = Graph()
    ids: dict[str, str] = {}
    for kind, upstream, values in TEMPLATES[name]:
        node = graph.add(kind, values=values)
        ids[kind] = node.id
        if upstream:
            graph.link(ids[upstream], node.id)
    graph.layout()
    return graph


def from_steps(steps: list[dict[str, Any]]) -> Graph:
    """The graph of what was done: each replayable step as a node with its
    settings, linked to the latest node whose output it can take (the one
    its recorded source says, when it says)."""
    graph = Graph()
    photos = graph.add("Photos")
    latest: dict[str, str] = {"photos": photos.id}  # output type -> node id
    for step in steps:
        kind = step.get("stage", "")
        if not step.get("replayable") or kind not in PORTS:
            continue
        settings = dict(step.get("settings", {}))
        existing = next((n for n in graph.nodes.values() if n.kind == kind), None)
        if existing is not None:
            graph.remove(existing.id)  # run again later: the later run is what counts
        node = graph.add(kind, values=settings)
        engine_name = (step.get("engine") or {}).get("name")
        for key, name in ENGINES.get(kind, {}).items():
            if name == engine_name:
                node.engine = key
        accepted = PORTS[kind][0]
        wanted = accepted
        if kind in SOURCE:
            name, by_type = SOURCE[kind]
            chosen = [t for t, v in by_type.items() if v == settings.get(name)]
            wanted = tuple(chosen) or accepted
        for kind_wanted in wanted:
            if kind_wanted in latest and graph.can_link(latest[kind_wanted], node.id):
                graph.link(latest[kind_wanted], node.id)
                break
        out = PORTS[kind][1]
        if out:
            latest[out] = node.id
    graph.layout()
    return graph
