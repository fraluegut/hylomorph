"""Graph Editor nodes (sockets, fields on the node, folding, linking by
dragging), Task Manager and Script Editor."""

from __future__ import annotations

from PySide6.QtCore import QPoint, Qt
from PySide6.QtTest import QTest

from hylomorph.core import graph as G
from hylomorph.ui.graph_editor import GraphEditor, NodeItem, category
from hylomorph.ui.script_editor import ScriptEditor
from hylomorph.ui.task_manager import ERROR, RUNNING, SUCCESS, TaskList, TaskManagerPanel


def _editor(qtbot, graph=None):
    ran = []
    editor = GraphEditor(
        None,
        graph or G.from_template("3D model (textured)"),
        lambda: ([], 5),
        lambda jobs, title: ran.append((title, [j.kind for j in jobs])),
    )
    qtbot.addWidget(editor)
    editor.resize(1200, 600)
    editor.show()
    return editor, ran


def _item(editor, kind) -> NodeItem:
    return next(i for i in editor.items.values() if i.node.kind == kind)


def test_nodes_have_sockets_and_setting_rows(qtbot):
    editor, _ran = _editor(qtbot)
    dense = _item(editor, "Build Dense Cloud")
    kinds = [row for row, _v in dense.rows]
    assert kinds[:2] == ["output", "input"] and "attr" in kinds
    assert dense.height() > 100
    # the input socket sits on its row, the output on the right edge
    assert dense.in_port().x() == dense.scenePos().x()
    assert dense.out_port().x() == dense.scenePos().x() + 240
    assert category("Build Dense Cloud")[0] == "Dense" and category("Some Plugin")[0] == "Custom"
    editor.toggle_collapsed(dense)
    assert dense.node.collapsed and dense.height() < 40


def test_fields_on_the_node_change_settings(qtbot):
    editor, _ran = _editor(qtbot)
    item, key = next(
        (i, k)
        for i in editor.items.values()
        for k, v in i.node.values.items()
        if isinstance(v, bool)
    )
    before = item.node.values[key]
    editor.edit_on_node(item, key, QPoint(0, 0))
    assert item.node.values[key] is (not before)
    align = _item(editor, "Align Photos")
    editor.set_value(align.node, "accuracy", "Low")
    assert editor.graph.nodes[align.node.id].values["accuracy"] == "Low"


def test_dragging_from_an_output_to_an_input_links(qtbot):
    graph = G.Graph()
    photos = graph.add("Photos", 0, 0)
    align = graph.add("Align Photos", 400, 0)
    editor, _ran = _editor(qtbot, graph)
    editor.view.resetTransform()
    editor.view.centerOn(300, 60)
    view = editor.view

    def at(point):
        return view.mapFromScene(point)

    source, target = editor.items[photos.id], editor.items[align.id]
    QTest.mousePress(
        view.viewport(),
        Qt.MouseButton.LeftButton,
        Qt.KeyboardModifier.NoModifier,
        at(source.out_port()),
    )
    assert editor.drag == (photos.id, "out")
    QTest.mouseMove(view.viewport(), at(target.in_port()))
    QTest.mouseRelease(
        view.viewport(),
        Qt.MouseButton.LeftButton,
        Qt.KeyboardModifier.NoModifier,
        at(target.in_port()),
    )
    assert graph.nodes[align.id].input == photos.id
    # dragging the linked input away unhooks it
    QTest.mousePress(
        view.viewport(),
        Qt.MouseButton.LeftButton,
        Qt.KeyboardModifier.NoModifier,
        at(target.in_port()),
    )
    QTest.mouseRelease(
        view.viewport(),
        Qt.MouseButton.LeftButton,
        Qt.KeyboardModifier.NoModifier,
        at(target.in_port()) + QPoint(0, 200),
    )
    assert graph.nodes[align.id].input is None


def test_add_node_search_and_compute(qtbot):
    from hylomorph.ui.graph_editor import AddNodeMenu

    editor, ran = _editor(qtbot)
    menu = AddNodeMenu(editor, None)
    menu.search.setText("dem")
    menu._first()
    assert any(n.kind == "Build DEM" for n in editor.graph.nodes.values())
    menu = AddNodeMenu(editor, None)
    menu.search.setText("build dem")
    assert not menu._actions[0].isEnabled()  # already in the graph
    editor.compute_kinds("Build Model")
    assert ran and ran[-1][1] == ["Align Photos", "Build Dense Cloud", "Build Model"]


def test_node_panel_tabs(qtbot):
    editor, _ran = _editor(qtbot)
    item = _item(editor, "Build Model")
    item.setSelected(True)
    tabs = [editor.node_tabs.tabText(k) for k in range(editor.node_tabs.count())]
    assert tabs == ["Attributes", "Log", "Statistics", "Status", "Documentation"]
    assert "Build Model" in editor.docs.toPlainText() and "Poisson" in editor.docs.toPlainText()
    assert editor.status_table.rowCount() >= 2


def test_task_list_and_panel(qtbot):
    tasks = TaskList()
    panel = TaskManagerPanel(tasks)
    qtbot.addWidget(panel)
    a = tasks.add("Align Photos", "Chunk 1")
    b = tasks.add("Build Dense Cloud", "Chunk 1")
    assert panel.table.rowCount() == 2 and a.progress() == 0
    tasks.start(a, estimate=100)
    assert tasks.running() is a and 0 <= a.progress() < 0.1
    a.fraction = 0.5
    assert a.progress() == 0.5
    tasks.finish(a, SUCCESS)
    tasks.start(b)
    assert b.state == RUNNING and b.progress() is None
    tasks.finish(b, ERROR, "no GPU")
    assert panel.table.item(1, 3).text() == ERROR and panel.table.item(1, 3).toolTip() == "no GPU"
    tasks.clear_finished()
    assert panel.table.rowCount() == 0


def test_script_editor_runs_with_names(qtbot):
    seen = {}
    editor = ScriptEditor(lambda: {"chunk": "Chunk 7", "seen": seen})
    qtbot.addWidget(editor)
    assert editor.run("seen['x'] = chunk\nprint('hello', chunk)")
    assert seen["x"] == "Chunk 7" and "hello Chunk 7" in editor.output.toPlainText()
    assert editor.run("y = 2")
    assert editor.run("print(y * 3)") and "6" in editor.output.toPlainText().splitlines()[-1]
    assert not editor.run("1 / 0")
    assert "ZeroDivisionError" in editor.output.toPlainText()


def test_main_window_tabs_and_stage_task(qtbot):
    from hylomorph.ui.main_window import MainWindow

    window = MainWindow()
    qtbot.addWidget(window)
    window.headless = True
    tabs = [window.bottom_tabs.tabText(k) for k in range(window.bottom_tabs.count())]
    assert {"Graph Editor", "Task Manager", "Script Editor"} <= set(tabs)

    def stage(progress=None):
        progress("2/4 photos")
        return 1

    window._run_stage("Test stage", stage, (), lambda _r: None)
    qtbot.waitUntil(lambda: window._stage_thread is None, timeout=5000)
    task = window.tasks.tasks[-1]
    assert task.node == "Test stage" and task.state == SUCCESS and task.mode == "LOCAL"
    assert window.script_editor.run("print(type(window).__name__, editor is window.graph_editor)")
    assert "MainWindow True" in window.script_editor.output.toPlainText()
