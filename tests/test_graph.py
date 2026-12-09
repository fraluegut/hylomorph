"""Processing graph: links, link-decided settings, states from the record,
what Compute runs, templates and graphs from the record."""

from __future__ import annotations

from pathlib import Path

import pytest

from hylomorph.core import graph as G
from hylomorph.core import provenance


def _chain() -> tuple[G.Graph, dict[str, str]]:
    graph = G.from_template("Drone map (DEM + orthomosaic)")
    ids = {n.kind: n.id for n in graph.nodes.values()}
    return graph, ids


def _steps(graph: G.Graph, kinds: list[str]) -> list[dict]:
    steps = [{**provenance.manual_step("Add 3 photo(s)"), "input": True}]
    by_kind = {n.kind: n for n in graph.nodes.values()}
    for kind in kinds:
        steps.append(provenance.make_step(kind, graph.settings(by_kind[kind]), None, 0, 1))
    return steps


def test_links_follow_port_types_and_set_the_source():
    graph, ids = _chain()
    assert graph.settings(graph.nodes[ids["Build Orthomosaic"]])["surface"] == "DEM"
    assert not graph.can_link(ids["Build DEM"], ids["Build Dense Cloud"])  # a DEM is not tie points
    assert not graph.can_link(
        ids["Build Orthomosaic"], ids["Align Photos"]
    )  # no output that fits / cycle
    graph.link(ids["Align Photos"], ids["Build Orthomosaic"])  # onto a plane from the tie points
    assert graph.settings(graph.nodes[ids["Build Orthomosaic"]])["surface"] == "Plane"
    with pytest.raises(ValueError):
        graph.add("Build DEM")  # one result per stage in a chunk
    node = graph.nodes[ids["Build DEM"]]
    assert "source" not in node.values  # decided by the link, not edited


def test_states_come_from_the_record():
    graph, ids = _chain()
    kinds = [
        "Align Photos",
        "Build Dense Cloud",
        "Build DEM",
        "Build Orthomosaic",
        "Analyse Precision",
    ]
    steps = _steps(graph, kinds)
    states = graph.states(steps, photo_count=3)
    assert all(states[ids[k]]["state"] == G.DONE for k in kinds)
    assert graph.run_plan(list(graph.nodes), states) == []

    # A setting changes: that node and everything after it is outdated.
    graph.nodes[ids["Build Dense Cloud"]].values["quality"] = "High"
    states = graph.states(steps, 3)
    assert states[ids["Align Photos"]]["state"] == G.DONE
    assert states[ids["Build Dense Cloud"]]["state"] == G.OUTDATED
    assert states[ids["Build DEM"]]["state"] == G.OUTDATED
    plan = graph.run_plan([ids["Build DEM"]], states)
    assert [n.kind for n in plan] == ["Build Dense Cloud", "Build DEM"]

    # Photos added after aligning: the whole chain is outdated.
    graph.nodes[ids["Build Dense Cloud"]].values["quality"] = "Low"
    steps.append({**provenance.manual_step("Add 2 photo(s)"), "input": True})
    states = graph.states(steps, 5)
    assert states[ids["Align Photos"]]["state"] == G.OUTDATED


def test_a_stage_rerun_upstream_outdates_what_followed():
    graph, ids = _chain()
    steps = _steps(graph, ["Align Photos", "Build Dense Cloud", "Build DEM", "Build Dense Cloud"])
    states = graph.states(steps, 3)
    assert states[ids["Build Dense Cloud"]]["state"] == G.DONE
    assert states[ids["Build DEM"]]["state"] == G.OUTDATED  # made from the previous dense cloud
    plan = graph.run_plan([ids["Build Orthomosaic"]], states)
    assert [n.kind for n in plan] == ["Build DEM", "Build Orthomosaic"]


def test_manual_edits_are_flagged():
    graph, ids = _chain()
    steps = _steps(graph, ["Align Photos", "Build Dense Cloud"])
    steps.append(provenance.manual_step("Delete 10 point(s)"))
    states = graph.states(steps, 3)
    assert (
        states[ids["Build Dense Cloud"]]["edited"]
        and states[ids["Build Dense Cloud"]]["state"] == G.DONE
    )


def test_graph_from_record_and_files(tmp_path: Path):
    steps = [
        provenance.make_step("Align Photos", {"accuracy": "Low"}, None, 0, 1),
        provenance.make_step("Build Dense Cloud", {"quality": "Low"}, None, 0, 1),
        provenance.make_step(
            "Build Model", {"source": "Dense cloud", "face_count": "Low"}, None, 0, 1
        ),
        provenance.make_step("Build Orthomosaic", {"surface": "Mesh"}, None, 0, 1),
        provenance.manual_step("Edit Region"),
    ]
    graph = G.from_steps(steps)
    by_kind = {n.kind: n for n in graph.nodes.values()}
    assert set(by_kind) == {
        "Photos",
        "Align Photos",
        "Build Dense Cloud",
        "Build Model",
        "Build Orthomosaic",
    }
    assert (
        graph.nodes[by_kind["Build Orthomosaic"].input].kind == "Build Model"
    )  # its recorded surface
    assert by_kind["Build Model"].values["face_count"] == "Low"
    assert not graph.problems()

    graph.save(tmp_path / "g.hylgraph")
    back = G.Graph.load(tmp_path / "g.hylgraph")
    assert {n.kind for n in back.nodes.values()} == set(by_kind)
    assert back.node_hash(back.nodes[by_kind["Build Model"].id]) == graph.node_hash(
        by_kind["Build Model"]
    )

    jobs = graph.jobs([by_kind["Build Orthomosaic"]])
    assert jobs[0].settings().surface == "Mesh"


def test_every_template_is_complete():
    for name in G.TEMPLATES:
        graph = G.from_template(name)
        assert not graph.problems(), name
