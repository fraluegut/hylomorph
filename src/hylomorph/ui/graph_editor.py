"""Processing graph editor (Workflow > Processing Graph), as in Meshroom.

Nodes are stages joined by links from an output port (right) to an input
port (left); drag from an output to a node to link them. The colour strip
says each node's state: green done, amber outdated (its settings or
something upstream changed), grey not run, blue running. The inspector
edits the selected node's engine and settings and shows its last results.
Compute runs the selected node and what it needs; Compute All runs every
node that is not done.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

from PySide6.QtCore import QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QAction, QBrush, QColor, QFont, QKeySequence, QPainter, QPainterPath, QPen
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QGraphicsItem,
    QGraphicsObject,
    QGraphicsPathItem,
    QGraphicsScene,
    QGraphicsView,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMenu,
    QMessageBox,
    QPushButton,
    QSpinBox,
    QSplitter,
    QTableWidget,
    QTableWidgetItem,
    QToolBar,
    QVBoxLayout,
    QWidget,
)

from hylomorph.core import batch
from hylomorph.core import graph as G
from hylomorph.ui.theme import COLORS

NODE_W, NODE_H = 210.0, 112.0
PORT_R = 7.0
STATE_COLOURS = {
    G.DONE: QColor("#2e9d57"),
    G.OUTDATED: QColor("#d89a1d"),
    G.NOT_RUN: QColor("#9aa3af"),
    G.ALWAYS: QColor("#6b7f99"),
    "running": QColor("#2f6fd6"),
    "failed": QColor("#c8402f"),
}
TYPE_COLOURS = {
    "photos": QColor("#7b8794"), "sparse": QColor("#8e6bd1"), "dense": QColor("#2f8fd6"),
    "mesh": QColor("#d9822b"), "textured": QColor("#c2566e"), "dem": QColor("#3a9a6a"),
    "ortho": QColor("#4aa3a3"), "precision": QColor("#a0a032"),
}


def _fmt(value: Any) -> str:
    if isinstance(value, float):
        return f"{value:.3g}" if abs(value) < 1000 else f"{value:,.0f}"
    if isinstance(value, int) and not isinstance(value, bool):
        return f"{value:,}"
    return str(value)


class NodeItem(QGraphicsObject):
    def __init__(self, editor: GraphEditor, node: G.Node) -> None:
        super().__init__()
        self.editor = editor
        self.node = node
        self.state: dict[str, Any] = {"state": G.NOT_RUN}
        self.running = False
        self.setFlags(QGraphicsItem.GraphicsItemFlag.ItemIsMovable | QGraphicsItem.GraphicsItemFlag.ItemIsSelectable
                      | QGraphicsItem.GraphicsItemFlag.ItemSendsGeometryChanges)
        self.setPos(node.x, node.y)
        self.setZValue(1)

    def boundingRect(self) -> QRectF:
        return QRectF(-PORT_R - 2, -2, NODE_W + 2 * PORT_R + 4, NODE_H + 4)

    def in_port(self) -> QPointF:
        return self.mapToScene(QPointF(0, NODE_H / 2))

    def out_port(self) -> QPointF:
        return self.mapToScene(QPointF(NODE_W, NODE_H / 2))

    def on_out_port(self, scene_pos: QPointF) -> bool:
        return G.PORTS[self.node.kind][1] is not None and (self.mapFromScene(scene_pos) - QPointF(
            NODE_W, NODE_H / 2)).manhattanLength() <= PORT_R * 2

    def paint(self, painter: QPainter, _option, _widget=None) -> None:
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        rect = QRectF(0, 0, NODE_W, NODE_H)
        selected = self.isSelected()
        painter.setPen(QPen(QColor("#2f6fd6") if selected else QColor(COLORS["border"]), 2.4 if selected else 1.2))
        painter.setBrush(QColor(COLORS["node"]))
        painter.drawRoundedRect(rect, 7, 7)
        state = "running" if self.running else self.state.get("state", G.NOT_RUN)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(STATE_COLOURS.get(state, STATE_COLOURS[G.NOT_RUN]))
        painter.drawRoundedRect(QRectF(0, 0, 6, NODE_H), 3, 3)

        painter.setPen(QColor(COLORS["node_text"]))
        title = QFont()
        title.setBold(True)
        title.setPointSizeF(9.5)
        painter.setFont(title)
        painter.drawText(QRectF(14, 6, NODE_W - 20, 18), Qt.AlignmentFlag.AlignLeft, self.node.kind)
        small = QFont()
        small.setPointSizeF(8)
        painter.setFont(small)
        painter.setPen(QColor(COLORS["text_secondary"]))
        engine = G.ENGINES.get(self.node.kind, {}).get(self.node.engine, "")
        sub = state + (" · edited by hand after" if self.state.get("edited") else "")
        painter.drawText(QRectF(14, 24, NODE_W - 20, 14), Qt.AlignmentFlag.AlignLeft, sub)
        if engine:
            painter.drawText(QRectF(14, 38, NODE_W - 20, 14), Qt.AlignmentFlag.AlignLeft,
                             painter.fontMetrics().elidedText(engine, Qt.TextElideMode.ElideRight, int(NODE_W - 22)))
        lines = self._summary()
        painter.setPen(QColor(COLORS["node_text"]))
        for k, line in enumerate(lines[:3]):
            painter.drawText(QRectF(14, 56 + 16 * k, NODE_W - 20, 14), Qt.AlignmentFlag.AlignLeft,
                             painter.fontMetrics().elidedText(line, Qt.TextElideMode.ElideRight, int(NODE_W - 22)))

        inputs, output = G.PORTS[self.node.kind]
        if inputs:
            painter.setPen(QPen(QColor(COLORS["node"]), 1.5))
            colour = TYPE_COLOURS.get(self.editor.graph.input_type(self.node) or inputs[0], QColor("#888"))
            painter.setBrush(colour if self.node.input else QColor(COLORS["placeholder"]))
            painter.drawEllipse(QPointF(0, NODE_H / 2), PORT_R, PORT_R)
        if output:
            painter.setPen(QPen(QColor(COLORS["node"]), 1.5))
            painter.setBrush(TYPE_COLOURS.get(output, QColor("#888")))
            painter.drawEllipse(QPointF(NODE_W, NODE_H / 2), PORT_R, PORT_R)

    def _summary(self) -> list[str]:
        node = self.node
        if node.kind == "Photos":
            return [f"{self.editor.photo_count:,} photos"]
        settings = self.editor.graph.settings(node)
        lines = []
        step = self.state.get("step")
        if step:
            metrics = step.get("metrics", {})
            parts = []
            for key in G.KEY_METRICS.get(node.kind, ()):
                value = metrics.get(key, step.get("settings", {}).get(key))
                if value is not None:
                    parts.append(f"{key.removeprefix('info.').replace('_', ' ')} {_fmt(value)}")
            if parts:
                lines.append(" · ".join(parts))
        shown = [f"{k.replace('_', ' ')}: {_fmt(v)}" for k, v in settings.items()
                 if not isinstance(v, bool) and k not in ("custom_face_count", "max_num_features", "folder")]
        lines.append(", ".join(shown[:3]))
        return lines

    def itemChange(self, change, value):
        if change == QGraphicsItem.GraphicsItemChange.ItemPositionHasChanged:
            self.node.x, self.node.y = self.pos().x(), self.pos().y()
            self.editor.update_edges()
        elif change == QGraphicsItem.GraphicsItemChange.ItemSelectedHasChanged:
            self.editor.on_selection()
        return super().itemChange(change, value)


class EdgeItem(QGraphicsPathItem):
    def __init__(self, source: NodeItem, target: NodeItem) -> None:
        super().__init__()
        self.source, self.target = source, target
        self.setFlags(QGraphicsItem.GraphicsItemFlag.ItemIsSelectable)
        self.setZValue(0)
        self.refresh()

    def refresh(self) -> None:
        a, b = self.source.out_port(), self.target.in_port()
        path = QPainterPath(a)
        dx = max(abs(b.x() - a.x()) * 0.5, 40)
        path.cubicTo(a + QPointF(dx, 0), b - QPointF(dx, 0), b)
        self.setPath(path)
        colour = TYPE_COLOURS.get(G.PORTS[self.source.node.kind][1] or "", QColor("#888"))
        self.setPen(QPen(QColor("#2f6fd6") if self.isSelected() else colour, 3.2 if self.isSelected() else 2.2))

    def itemChange(self, change, value):
        if change == QGraphicsItem.GraphicsItemChange.ItemSelectedHasChanged:
            self.refresh()
        return super().itemChange(change, value)


class GraphView(QGraphicsView):
    def __init__(self, editor: GraphEditor) -> None:
        super().__init__(editor.scene)
        self.editor = editor
        self.setRenderHint(QPainter.RenderHint.Antialiasing)
        self.setDragMode(QGraphicsView.DragMode.RubberBandDrag)
        self.setTransformationAnchor(QGraphicsView.ViewportAnchor.AnchorUnderMouse)
        self.apply_theme()
        self._drag: NodeItem | None = None
        self._temp: QGraphicsPathItem | None = None

    def apply_theme(self) -> None:
        self.setBackgroundBrush(QBrush(QColor(COLORS["canvas"])))

    def wheelEvent(self, event) -> None:
        factor = 1.15 if event.angleDelta().y() > 0 else 1 / 1.15
        self.scale(factor, factor)

    def mousePressEvent(self, event) -> None:
        pos = self.mapToScene(event.position().toPoint())
        for item in self.editor.items.values():
            if event.button() == Qt.MouseButton.LeftButton and item.on_out_port(pos):
                self._drag = item
                self._temp = QGraphicsPathItem()
                self._temp.setPen(QPen(QColor("#2f6fd6"), 2, Qt.PenStyle.DashLine))
                self.scene().addItem(self._temp)
                return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event) -> None:
        if self._drag is not None and self._temp is not None:
            a = self._drag.out_port()
            b = self.mapToScene(event.position().toPoint())
            path = QPainterPath(a)
            dx = max(abs(b.x() - a.x()) * 0.5, 40)
            path.cubicTo(a + QPointF(dx, 0), b - QPointF(dx, 0), b)
            self._temp.setPath(path)
            return
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event) -> None:
        if self._drag is not None:
            pos = self.mapToScene(event.position().toPoint())
            target = next((it for it in self.editor.items.values() if it is not self._drag
                           and it.sceneBoundingRect().contains(pos)), None)
            if self._temp is not None:
                self.scene().removeItem(self._temp)
            source, self._drag, self._temp = self._drag, None, None
            if target is not None:
                self.editor.link(source.node.id, target.node.id)
            return
        super().mouseReleaseEvent(event)


class GraphEditor(QWidget):
    """A tab of the bottom dock (as in Meshroom). `get_state()` -> (processing steps, photo count);
    `run(jobs, title)` runs jobs as a batch; `changed` carries the graph
    (as JSON) whenever it is edited, for the chunk to keep."""

    changed = Signal(dict)

    def __init__(self, parent: QWidget, graph: G.Graph, get_state: Callable[[], tuple[list, int]],
                 run: Callable[[list[batch.BatchJob], str], None]) -> None:
        super().__init__(parent)
        self.setWindowTitle("Processing Graph")
        self.resize(1320, 760)
        self.graph = graph
        self.get_state = get_state
        self.run_jobs = run
        self.photo_count = 0
        self.states: dict[str, dict[str, Any]] = {}
        self.scene = QGraphicsScene(self)
        self.items: dict[str, NodeItem] = {}
        self.edges: list[EdgeItem] = []
        self.running_kind: str | None = None
        self._building_inspector = False

        self.view = GraphView(self)
        toolbar = QToolBar(self)
        add_menu = QMenu("Add", self)
        for kind in G.PORTS:
            add_menu.addAction(kind, lambda k=kind: self.add_node(k))
        add = QPushButton("Add Node")
        add.setMenu(add_menu)
        toolbar.addWidget(add)
        template_menu = QMenu(self)
        template_menu.aboutToShow.connect(lambda: self._fill_templates(template_menu))
        templates = QPushButton("New Graph")
        templates.setMenu(template_menu)
        toolbar.addWidget(templates)
        toolbar.addSeparator()
        for text, slot in (("Layout", self.auto_layout), ("Fit", self.fit), ("Delete", self.delete_selected),
                           ("Save…", self.save), ("Load…", self.load), ("Save as Template…", self.save_template)):
            action = QAction(text, self)
            action.triggered.connect(slot)
            toolbar.addAction(action)
        delete = QAction(self)
        delete.setShortcut(QKeySequence.StandardKey.Delete)
        delete.triggered.connect(self.delete_selected)
        self.addAction(delete)
        toolbar.addSeparator()
        self.compute_button = QPushButton("Compute")
        self.compute_button.setToolTip("Run the selected node and whatever it needs that is not done")
        self.compute_button.clicked.connect(self.compute_selected)
        self.compute_all_button = QPushButton("Compute All")
        self.compute_all_button.setToolTip("Run every node that is not done, in order")
        self.compute_all_button.clicked.connect(self.compute_all)
        toolbar.addWidget(self.compute_button)
        toolbar.addWidget(self.compute_all_button)

        self.inspector = QWidget()
        self.inspector_layout = QVBoxLayout(self.inspector)
        self.inspector.setMinimumWidth(320)

        self.legend = QLabel(
            "<span style='color:#2e9d57'>■</span> done &nbsp; <span style='color:#d89a1d'>■</span> outdated &nbsp; "
            "<span style='color:#9aa3af'>■</span> not run &nbsp; <span style='color:#2f6fd6'>■</span> running"
            " &nbsp;·&nbsp; drag from a node's right dot to another node to link them; Del removes"
        )
        self.legend.setStyleSheet("color:#8a93a3; padding:2px 4px;")
        self.problems = QLabel("")
        self.problems.setStyleSheet("color:#b3261e; padding:2px 4px;")

        left = QWidget()
        left_layout = QVBoxLayout(left)
        left_layout.setContentsMargins(0, 0, 0, 0)
        left_layout.addWidget(self.view, 1)
        left_layout.addWidget(self.problems)
        left_layout.addWidget(self.legend)
        splitter = QSplitter(self)
        splitter.addWidget(left)
        splitter.addWidget(self.inspector)
        splitter.setStretchFactor(0, 1)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(6, 6, 6, 6)
        layout.addWidget(toolbar)
        layout.addWidget(splitter, 1)
        self.rebuild()

    # -- model -> scene ------------------------------------------------------

    def set_graph(self, graph: G.Graph) -> None:
        self.graph = graph
        self.rebuild()
        self._changed()

    def load_graph(self, graph: G.Graph) -> None:
        """Show another chunk's graph (not an edit: nothing is emitted)."""
        self.graph = graph
        self.rebuild()
        if self.isVisible():
            self.fit()

    def apply_theme(self) -> None:
        self.view.apply_theme()
        self.scene.update()

    def rebuild(self) -> None:
        self.scene.clear()
        self.items, self.edges = {}, []
        for node in self.graph.nodes.values():
            item = NodeItem(self, node)
            self.scene.addItem(item)
            self.items[node.id] = item
        self._rebuild_edges()
        self.refresh()
        self.view.setSceneRect(self.scene.itemsBoundingRect().adjusted(-200, -150, 400, 300))
        self.inspect(None)

    def _rebuild_edges(self) -> None:
        for edge in self.edges:
            self.scene.removeItem(edge)
        self.edges = []
        for node in self.graph.nodes.values():
            if node.input and node.input in self.items:
                edge = EdgeItem(self.items[node.input], self.items[node.id])
                self.scene.addItem(edge)
                self.edges.append(edge)

    def fit(self) -> None:
        """The whole graph in view, never enlarged past 1:1."""
        rect = self.scene.itemsBoundingRect().adjusted(-40, -40, 40, 40)
        if rect.isEmpty():
            return
        self.view.resetTransform()
        self.view.fitInView(rect, Qt.AspectRatioMode.KeepAspectRatio)
        if self.view.transform().m11() > 1.0:
            self.view.resetTransform()
            self.view.centerOn(rect.center())

    def showEvent(self, event) -> None:
        super().showEvent(event)
        self.fit()

    def update_edges(self) -> None:
        for edge in self.edges:
            edge.refresh()

    def refresh(self) -> None:
        """States from the processing record (after a run, undo, an edit)."""
        steps, self.photo_count = self.get_state()
        self.states = self.graph.states(steps, self.photo_count)
        for node_id, item in self.items.items():
            item.state = self.states.get(node_id, {"state": G.NOT_RUN})
            item.running = self.running_kind == item.node.kind
            item.update()
        problems = self.graph.problems()
        self.problems.setText("  ·  ".join(problems))
        self.problems.setVisible(bool(problems))
        self.compute_all_button.setEnabled(not problems)
        selected = self.selected()
        if selected is not None and not self._building_inspector:
            self._update_results(selected)

    def set_running(self, kind: str | None) -> None:
        self.running_kind = kind
        self.refresh()

    # -- editing -------------------------------------------------------------

    def _changed(self) -> None:
        self.changed.emit(self.graph.to_json())

    def add_node(self, kind: str) -> None:
        centre = self.view.mapToScene(self.view.viewport().rect().center())
        try:
            node = self.graph.add(kind, centre.x() - NODE_W / 2, centre.y() - NODE_H / 2)
        except ValueError as exc:
            QMessageBox.information(self, "Add Node", str(exc))
            return
        # Link it to the last node that can feed it, as a first guess.
        for candidate in reversed(self.graph.order()):
            if candidate.id != node.id and self.graph.can_link(candidate.id, node.id):
                self.graph.link(candidate.id, node.id)
                node.x, node.y = candidate.x + 250, candidate.y + 40
                break
        self.rebuild()
        self.items[node.id].setSelected(True)
        self._changed()

    def link(self, source_id: str, target_id: str) -> None:
        if not self.graph.can_link(source_id, target_id):
            source, target = self.graph.nodes[source_id], self.graph.nodes[target_id]
            out = G.PORTS[source.kind][1]
            accepted = " or ".join(G.TYPE_NAMES[t] for t in G.PORTS[target.kind][0]) or "nothing"
            QMessageBox.information(
                self, "Link", f"{target.kind} takes {accepted}; {source.kind} gives "
                f"{G.TYPE_NAMES.get(out, 'nothing') if out else 'nothing'}.")
            return
        self.graph.link(source_id, target_id)
        self._rebuild_edges()
        self.refresh()
        self._changed()

    def delete_selected(self) -> None:
        changed = False
        for item in self.scene.selectedItems():
            if isinstance(item, EdgeItem):
                item.target.node.input = None
                changed = True
            elif isinstance(item, NodeItem):
                self.graph.remove(item.node.id)
                changed = True
        if changed:
            self.rebuild()
            self._changed()

    def auto_layout(self) -> None:
        self.graph.layout()
        self.rebuild()
        self._changed()

    def from_record(self) -> None:
        steps, _count = self.get_state()
        self.set_graph(G.from_steps(steps))

    def _fill_templates(self, menu: QMenu) -> None:
        menu.clear()
        for name in G.TEMPLATES:
            menu.addAction(name, lambda n=name: self.set_graph(G.from_template(n)))
        mine = G.user_templates()
        if mine:
            menu.addSeparator()
            for name in mine:
                menu.addAction(f"{name} (mine)", lambda n=name: self.set_graph(G.from_template(n)))
        menu.addSeparator()
        menu.addAction("From what was done (the processing record)", self.from_record)

    def save_template(self) -> None:
        from PySide6.QtWidgets import QInputDialog

        name, ok = QInputDialog.getText(self, "Save as Template", "Template name:")
        if ok and name.strip():
            path = G.save_template(self.graph, name.strip())
            QMessageBox.information(self, "Save as Template", f"Saved to {path}: it is now under New Graph.")

    def save(self) -> None:
        path, _ = QFileDialog.getSaveFileName(self, "Save Graph", "graph.hylgraph", "Graph (*.hylgraph)")
        if path:
            self.graph.save(Path(path))

    def load(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "Load Graph", "", "Graph (*.hylgraph);;All files (*)")
        if not path:
            return
        try:
            self.set_graph(G.Graph.load(Path(path)))
        except (OSError, ValueError, TypeError) as exc:
            QMessageBox.warning(self, "Load Graph", f"Could not read the graph: {exc}")

    # -- running -------------------------------------------------------------

    def selected(self) -> NodeItem | None:
        items = [i for i in self.scene.selectedItems() if isinstance(i, NodeItem)]
        return items[0] if len(items) == 1 else None

    def _run(self, targets: list[str], title: str) -> None:
        problems = [p for p in self.graph.problems()
                    if any(p.startswith(self.graph.nodes[t].kind) for t in targets) or len(targets) > 1]
        if problems:
            QMessageBox.information(self, title, "\n".join(problems))
            return
        plan = self.graph.run_plan(targets, self.states)
        if not plan:
            QMessageBox.information(self, title, "Everything is done: nothing to compute.")
            return
        self.run_jobs(self.graph.jobs(plan), title)

    def compute_selected(self) -> None:
        item = self.selected()
        if item is None:
            QMessageBox.information(self, "Compute", "Select one node.")
            return
        self._run([item.node.id], f"Compute {item.node.kind}")

    def compute_all(self) -> None:
        self._run(list(self.graph.nodes), "Compute All")

    # -- inspector -----------------------------------------------------------

    def on_selection(self) -> None:
        self.inspect(self.selected())

    def _clear_inspector(self) -> None:
        while self.inspector_layout.count():
            child = self.inspector_layout.takeAt(0)
            if child.widget() is not None:
                child.widget().hide()
                child.widget().deleteLater()
            elif child.layout() is not None:
                QWidget().setLayout(child.layout())

    def inspect(self, item: NodeItem | None) -> None:
        self._building_inspector = True
        self._clear_inspector()
        self.results_table = None
        if item is None:
            note = QLabel("Select a node to see and change its engine and settings.\n\n"
                          f"{len(self.graph.nodes)} node(s).")
            note.setWordWrap(True)
            note.setStyleSheet("color:#8a93a3;")
            self.inspector_layout.addWidget(note)
            self.inspector_layout.addStretch(1)
            self._building_inspector = False
            return
        node = item.node
        title = QLabel(f"<b style='font-size:14px'>{node.kind}</b>")
        self.inspector_layout.addWidget(title)
        help_text = batch.JOB_TYPES[node.kind].help if node.kind in batch.JOB_TYPES else "The chunk's photos."
        inputs, output = G.PORTS[node.kind]
        ports = []
        if inputs:
            ports.append("takes " + " or ".join(G.TYPE_NAMES[t] for t in inputs))
        if output:
            ports.append("gives " + G.TYPE_NAMES[output])
        info = QLabel(help_text + ("<br><span style='color:#8a93a3'>" + "; ".join(ports) + "</span>"))
        info.setWordWrap(True)
        self.inspector_layout.addWidget(info)

        form = QFormLayout()
        engines = G.ENGINES.get(node.kind, {})
        if engines:
            box = QComboBox()
            for key, name in engines.items():
                box.addItem(name, key)
            box.setCurrentIndex(max(box.findData(node.engine), 0))
            box.setEnabled(len(engines) > 1)
            box.setToolTip("The software that runs this stage" + ("" if len(engines) > 1 else
                           " (only one available for this stage yet)"))
            box.currentIndexChanged.connect(lambda _i, b=box: self._set_engine(node, b.currentData()))
            form.addRow("Engine:", box)
        if node.kind in G.SOURCE:
            name, _by_type = G.SOURCE[node.kind]
            source = self.graph.settings(node).get(name, "— link an input —")
            form.addRow(f"{batch.label(name)}:", QLabel(f"{source} <span style='color:#8a93a3'>(from the link)</span>"))
        choices = batch.JOB_TYPES[node.kind].choices if node.kind in batch.JOB_TYPES else {}
        hidden = batch.JOB_TYPES[node.kind].hidden if node.kind in batch.JOB_TYPES else ()
        for key, value in node.values.items():
            if key in hidden:
                continue
            form.addRow(f"{batch.label(key)}:", self._editor(node, key, value, choices.get(key)))
        self.inspector_layout.addLayout(form)

        self.state_label = QLabel()
        self.state_label.setWordWrap(True)
        self.inspector_layout.addWidget(self.state_label)
        self.results_table = QTableWidget(0, 2)
        self.results_table.setHorizontalHeaderLabels(["Last run", ""])
        self.results_table.horizontalHeader().setStretchLastSection(True)
        self.results_table.verticalHeader().setVisible(False)
        self.results_table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.inspector_layout.addWidget(self.results_table, 1)
        compute = QPushButton(f"Compute {node.kind}")
        compute.clicked.connect(self.compute_selected)
        compute.setEnabled(node.kind != "Photos")
        self.inspector_layout.addWidget(compute)
        self._building_inspector = False
        self._update_results(item)

    def _update_results(self, item: NodeItem) -> None:
        if self.results_table is None:
            return
        state = self.states.get(item.node.id, {})
        step = state.get("step")
        words = {
            G.DONE: "Done with these settings: nothing to compute.",
            G.OUTDATED: "Outdated: its settings or something upstream changed since it ran.",
            G.NOT_RUN: "Not run yet.",
            G.ALWAYS: "Runs whenever it is computed.",
        }
        text = words.get(state.get("state"), "")
        if state.get("edited"):
            text += " Edited by hand after it ran (see the processing record)."
        if step:
            text += f"<br><span style='color:#8a93a3'>Last run {step.get('started', '')}" + (
                f", {step.get('seconds', 0):.0f} s" if step.get("seconds") else "") + "</span>"
        if item.node.kind != "Photos":
            node_id = self.graph.node_hash(item.node)
            text += f"<br><span style='color:#8a93a3'>Node id {node_id}</span>"
        self.state_label.setText(text)
        rows = list((step or {}).get("metrics", {}).items())
        self.results_table.setRowCount(len(rows))
        for r, (key, value) in enumerate(rows):
            self.results_table.setItem(r, 0, QTableWidgetItem(key.removeprefix("info.").replace("_", " ")))
            self.results_table.setItem(r, 1, QTableWidgetItem(_fmt(value)))
        self.results_table.resizeColumnToContents(0)

    def _set_engine(self, node: G.Node, key: str) -> None:
        node.engine = key
        self._value_changed()

    def _set_value(self, node: G.Node, key: str, value: Any) -> None:
        node.values[key] = value
        self._value_changed()

    def _value_changed(self) -> None:
        self.refresh()
        self._changed()

    def _editor(self, node: G.Node, key: str, value: Any, choices: tuple | None) -> QWidget:
        if choices:
            box = QComboBox()
            for choice in choices:
                box.addItem(str(choice), choice)
            box.setCurrentIndex(max(box.findData(value), 0))
            box.currentIndexChanged.connect(lambda _i, b=box: self._set_value(node, key, b.currentData()))
            return box
        if isinstance(value, bool):
            check = QCheckBox()
            check.setChecked(value)
            check.toggled.connect(lambda on: self._set_value(node, key, bool(on)))
            return check
        if isinstance(value, int):
            spin = QSpinBox()
            spin.setRange(-1, 1_000_000_000)
            spin.setValue(value)
            spin.valueChanged.connect(lambda v: self._set_value(node, key, int(v)))
            return spin
        if isinstance(value, float):
            dspin = QDoubleSpinBox()
            dspin.setDecimals(4)
            dspin.setRange(0.0, 1e6)
            dspin.setValue(value)
            if key in batch.AUTOMATIC_ZERO:
                dspin.setSpecialValueText("Automatic")
            dspin.valueChanged.connect(lambda v: self._set_value(node, key, float(v)))
            return dspin
        line = QLineEdit(str(value))
        line.editingFinished.connect(lambda: self._set_value(node, key, line.text()))
        row = QWidget()
        lay = QHBoxLayout(row)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.addWidget(line, 1)
        if key == "folder":
            from hylomorph.ui.file_dialogs import pick_folder

            browse = QPushButton("…")

            def choose() -> None:
                folder = pick_folder(self, "Export to folder")
                if folder is not None:
                    line.setText(str(folder))
                    self._set_value(node, key, str(folder))

            browse.clicked.connect(choose)
            lay.addWidget(browse)
        return row
