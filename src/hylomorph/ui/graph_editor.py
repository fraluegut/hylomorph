"""Graph Editor (bottom dock), with nodes drawn and handled the way
Meshroom and Blender do.

Each node has a coloured header (its category), a strip with its state
(green done, amber outdated, grey not run, blue running with its
progress), its output port and input port as labelled sockets, and its
settings as fields that can be changed on the node itself: a list opens a
menu, a tick box toggles, a number opens a spin box. The arrow in the
header folds a node to its header; the eye shows the node's result in the
3D view.

Links go from an output socket (right) to an input socket (left): drag
between them; dragging a linked input away unhooks it (as in Blender).
Tab or Shift+A, or a right click on the canvas, opens the Add Node menu
with a search field; F fits the graph; the middle button pans; Delete
removes the selection.

The node panel beside the graph has Meshroom's tabs: Attributes (engine
and settings), Log (of the last or current run), Statistics, Status and
Documentation. Compute runs the selected node and what it needs; Compute
All runs every node that is not done.
"""

from __future__ import annotations

import inspect
import math
from collections.abc import Callable
from pathlib import Path
from typing import Any

from PySide6.QtCore import QPointF, QRectF, Qt, QTimer, Signal
from PySide6.QtGui import (
    QAction,
    QBrush,
    QColor,
    QCursor,
    QFont,
    QFontDatabase,
    QKeySequence,
    QLinearGradient,
    QPainter,
    QPainterPath,
    QPen,
)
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
    QPlainTextEdit,
    QPushButton,
    QScrollArea,
    QSpinBox,
    QSplitter,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QTextBrowser,
    QToolBar,
    QVBoxLayout,
    QWidget,
    QWidgetAction,
)

from hylomorph.core import batch
from hylomorph.core import graph as G
from hylomorph.ui.theme import COLORS

NODE_W = 240.0
HEADER_H = 26.0
STRIP_H = 4.0
ROW_H = 22.0
PAD = 6.0
SOCKET_R = 6.0
SOCKET_HIT = 11.0
#: Settings shown on the node itself (the rest are in the Attributes tab).
MAX_ROWS = 8

STATE_COLOURS = {
    G.DONE: QColor("#3fae5e"),
    G.OUTDATED: QColor("#d89a1d"),
    G.NOT_RUN: QColor("#7d8591"),
    G.ALWAYS: QColor("#6b7f99"),
    "running": QColor("#2f80ed"),
    "failed": QColor("#c8402f"),
}
TYPE_COLOURS = {
    "photos": QColor("#a3acb9"),
    "sparse": QColor("#9b7be0"),
    "dense": QColor("#3d9be9"),
    "mesh": QColor("#ec8f3a"),
    "textured": QColor("#e0607e"),
    "dem": QColor("#45b07a"),
    "ortho": QColor("#4fc1c1"),
    "precision": QColor("#c7c74a"),
    "splats": QColor("#d46be0"),
}
#: Node categories: header colour and the Add Node submenu.
CATEGORIES: dict[str, tuple[QColor, tuple[str, ...]]] = {
    "Input": (QColor("#4f5d6e"), ("Photos", "Photo Copy", "Enhance Photos")),
    "Alignment": (QColor("#5e4596"), ("Align Photos", "Set Scale")),
    "Dense": (QColor("#25609a"), ("Build Dense Cloud", "Analyse Precision")),
    "Mesh": (QColor("#a2541b"), ("Build Model", "Clean Model", "Refine Mesh")),
    "Texture": (QColor("#963d54"), ("Build Texture",)),
    "Splats": (QColor("#7e3a8c"), ("Build Gaussian Splats", "Clean Gaussian Splats")),
    "Maps": (QColor("#2c7550"), ("Build DEM", "Build Orthomosaic")),
    "Export": (QColor("#474c55"), ("Export DEM", "Export Orthomosaic", "Export Cameras")),
}
CUSTOM_COLOUR = QColor("#6f6326")
#: What the eye on a node shows in the 3D view (display mode).
DISPLAY = {
    "Align Photos": "tie_points",
    "Set Scale": "tie_points",
    "Build Dense Cloud": "dense_cloud",
    "Build Model": "solid",
    "Clean Model": "solid",
    "Refine Mesh": "solid",
    "Build Texture": "textured",
    "Build Gaussian Splats": "splats",
    "Clean Gaussian Splats": "splats",
}
STATE_WORDS = {
    G.DONE: "Done with these settings: nothing to compute.",
    G.OUTDATED: "Outdated: its settings or something upstream changed since it ran.",
    G.NOT_RUN: "Not run yet.",
    G.ALWAYS: "Runs whenever it is computed.",
}


def category(kind: str) -> tuple[str, QColor]:
    for name, (colour, kinds) in CATEGORIES.items():
        if kind in kinds:
            return name, colour
    return "Custom", CUSTOM_COLOUR


def _fmt(value: Any) -> str:
    if isinstance(value, float):
        return f"{value:.3g}" if abs(value) < 1000 else f"{value:,.0f}"
    if isinstance(value, int) and not isinstance(value, bool):
        return f"{value:,}"
    return str(value)


def _type_name(kind: str) -> str:
    name = G.TYPE_NAMES.get(kind, kind)
    return name[:1].upper() + name[1:]


def _bezier(a: QPointF, b: QPointF) -> QPainterPath:
    path = QPainterPath(a)
    dx = max(abs(b.x() - a.x()) * 0.5, 50.0)
    path.cubicTo(a + QPointF(dx, 0), b - QPointF(dx, 0), b)
    return path


class NodeItem(QGraphicsObject):
    """One node: header, state strip, sockets and setting rows."""

    def __init__(self, editor: GraphEditor, node: G.Node) -> None:
        super().__init__()
        self.editor = editor
        self.node = node
        self.state: dict[str, Any] = {"state": G.NOT_RUN}
        self.running = False
        self.progress: float | None = None
        self.hover_row: int | None = None
        self.setFlags(
            QGraphicsItem.GraphicsItemFlag.ItemIsMovable
            | QGraphicsItem.GraphicsItemFlag.ItemIsSelectable
            | QGraphicsItem.GraphicsItemFlag.ItemSendsGeometryChanges
        )
        self.setAcceptHoverEvents(True)
        self.setPos(node.x, node.y)
        self.setZValue(1)
        self.rows = self._rows()

    # -- geometry --------------------------------------------------------

    def _rows(self) -> list[tuple[str, Any]]:
        """("output", type), ("input", types), ("source", text), ("attr", key)."""
        inputs, output = G.PORTS[self.node.kind]
        rows: list[tuple[str, Any]] = []
        if output:
            rows.append(("output", output))
        if inputs:
            rows.append(("input", inputs))
        if self.node.kind in G.SOURCE:
            rows.append(("source", G.SOURCE[self.node.kind][0]))
        hidden = batch.JOB_TYPES[self.node.kind].hidden if self.node.kind in batch.JOB_TYPES else ()
        keys = [k for k in self.node.values if k not in hidden]
        rows += [("attr", k) for k in keys[:MAX_ROWS]]
        if len(keys) > MAX_ROWS:
            rows.append(("more", len(keys) - MAX_ROWS))
        return rows

    def height(self) -> float:
        if self.node.collapsed:
            return HEADER_H + STRIP_H
        return HEADER_H + STRIP_H + PAD * 2 + ROW_H * len(self.rows)

    def boundingRect(self) -> QRectF:
        return QRectF(-SOCKET_R - 4, -4, NODE_W + 2 * SOCKET_R + 8, self.height() + 10)

    def _row_y(self, index: int) -> float:
        return HEADER_H + STRIP_H + PAD + ROW_H * index

    def _socket_y(self, kind: str) -> float | None:
        if self.node.collapsed:
            return HEADER_H / 2
        for k, (row, _v) in enumerate(self.rows):
            if row == kind:
                return self._row_y(k) + ROW_H / 2
        return None

    def in_port(self) -> QPointF:
        return self.mapToScene(QPointF(0, self._socket_y("input") or HEADER_H / 2))

    def out_port(self) -> QPointF:
        return self.mapToScene(QPointF(NODE_W, self._socket_y("output") or HEADER_H / 2))

    def has_input(self) -> bool:
        return bool(G.PORTS[self.node.kind][0])

    def has_output(self) -> bool:
        return G.PORTS[self.node.kind][1] is not None

    def on_out_port(self, scene_pos: QPointF) -> bool:
        return (
            self.has_output()
            and (scene_pos - self.out_port()).manhattanLength() <= SOCKET_HIT * 1.4
        )

    def on_in_port(self, scene_pos: QPointF) -> bool:
        return (
            self.has_input() and (scene_pos - self.in_port()).manhattanLength() <= SOCKET_HIT * 1.4
        )

    def row_at(self, pos: QPointF) -> int | None:
        if self.node.collapsed or not 8 <= pos.x() <= NODE_W - 8:
            return None
        k = math.floor((pos.y() - HEADER_H - STRIP_H - PAD) / ROW_H)
        return k if 0 <= k < len(self.rows) else None

    def _arrow_rect(self) -> QRectF:
        return QRectF(4, 4, 18, HEADER_H - 8)

    def _eye_rect(self) -> QRectF | None:
        return QRectF(NODE_W - 26, 4, 20, HEADER_H - 8) if self.node.kind in DISPLAY else None

    # -- drawing ---------------------------------------------------------

    def paint(self, painter: QPainter, _option, _widget=None) -> None:
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        h = self.height()
        body = QRectF(0, 0, NODE_W, h)
        dark = QColor(COLORS["canvas"]).lightness() < 128
        # shadow
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor(0, 0, 0, 70 if dark else 35))
        painter.drawRoundedRect(body.translated(2.5, 3.5), 6, 6)
        # body
        painter.setBrush(QColor(COLORS["node"]))
        painter.drawRoundedRect(body, 6, 6)
        # header
        _cat, colour = category(self.node.kind)
        header = QPainterPath()
        header.addRoundedRect(QRectF(0, 0, NODE_W, HEADER_H + 6), 6, 6)
        clip = QPainterPath()
        clip.addRect(QRectF(0, 0, NODE_W, HEADER_H))
        gradient = QLinearGradient(0, 0, 0, HEADER_H)
        gradient.setColorAt(0, colour.lighter(118))
        gradient.setColorAt(1, colour)
        painter.setBrush(QBrush(gradient))
        painter.drawPath(header.intersected(clip))
        # state strip (with the progress when running)
        state = "running" if self.running else self.state.get("state", G.NOT_RUN)
        strip = QRectF(0, HEADER_H, NODE_W, STRIP_H)
        painter.setBrush(
            STATE_COLOURS.get(state, STATE_COLOURS[G.NOT_RUN]).darker(170 if self.running else 100)
        )
        painter.drawRect(strip)
        if self.running:
            fraction = self.progress if self.progress is not None else (self.editor.pulse % 1.0)
            painter.setBrush(STATE_COLOURS["running"])
            if self.progress is None:  # unknown: a moving block
                painter.drawRect(QRectF(fraction * (NODE_W - 60), HEADER_H, 60, STRIP_H))
            else:
                painter.drawRect(
                    QRectF(0, HEADER_H, NODE_W * max(0.0, min(1.0, fraction)), STRIP_H)
                )
        # outline
        selected = self.isSelected()
        painter.setBrush(Qt.BrushStyle.NoBrush)
        if selected:
            painter.setPen(QPen(QColor("#f5a623"), 2.2))
        else:
            painter.setPen(QPen(QColor(COLORS["border"]).darker(110 if dark else 100), 1.0))
        painter.drawRoundedRect(body, 6, 6)
        # header text and icons
        white = QColor("#f3f4f6")
        painter.setPen(white)
        arrow = "▸" if self.node.collapsed else "▾"
        font = QFont()
        font.setPointSizeF(9)
        painter.setFont(font)
        painter.drawText(self._arrow_rect(), Qt.AlignmentFlag.AlignCenter, arrow)
        title = QFont()
        title.setBold(True)
        title.setPointSizeF(9.5)
        painter.setFont(title)
        right = 30 if self._eye_rect() else 8
        text = painter.fontMetrics().elidedText(
            self.node.kind, Qt.TextElideMode.ElideRight, int(NODE_W - 24 - right)
        )
        painter.drawText(
            QRectF(24, 0, NODE_W - 24 - right, HEADER_H),
            Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft,
            text,
        )
        eye = self._eye_rect()
        if eye is not None:
            self._paint_eye(painter, eye, self.editor.display_mode == DISPLAY[self.node.kind])
        if not self.node.collapsed:
            for k, row in enumerate(self.rows):
                self._paint_row(painter, k, row)
        self._paint_sockets(painter)

    def _paint_eye(self, painter: QPainter, rect: QRectF, open_: bool) -> None:
        c = rect.center()
        painter.setPen(QPen(QColor("#f3f4f6") if open_ else QColor(255, 255, 255, 110), 1.4))
        painter.setBrush(Qt.BrushStyle.NoBrush)
        eye = QPainterPath()
        eye.moveTo(c.x() - 8, c.y())
        eye.quadTo(c.x(), c.y() - 7, c.x() + 8, c.y())
        eye.quadTo(c.x(), c.y() + 7, c.x() - 8, c.y())
        painter.drawPath(eye)
        if open_:
            painter.setBrush(QColor("#f3f4f6"))
        painter.drawEllipse(c, 2.6, 2.6)

    def _paint_row(self, painter: QPainter, k: int, row: tuple[str, Any]) -> None:
        kind, value = row
        y = self._row_y(k)
        rect = QRectF(10, y + 2, NODE_W - 20, ROW_H - 4)
        small = QFont()
        small.setPointSizeF(8.5)
        painter.setFont(small)
        text = QColor(COLORS["node_text"])
        muted = QColor(COLORS["text_secondary"])
        if kind == "output":
            painter.setPen(text)
            painter.drawText(
                rect.adjusted(0, 0, -4, 0),
                Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignRight,
                _type_name(value),
            )
            return
        if kind == "input":
            linked = self.editor.graph.input_type(self.node)
            painter.setPen(text if linked else muted)
            label = _type_name(linked) if linked else " / ".join(G.TYPE_NAMES[t] for t in value)
            label = painter.fontMetrics().elidedText(
                label, Qt.TextElideMode.ElideRight, int(rect.width() - 6)
            )
            painter.drawText(
                rect.adjusted(4, 0, 0, 0),
                Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft,
                label,
            )
            return
        if kind == "more":
            painter.setPen(muted)
            painter.drawText(rect, Qt.AlignmentFlag.AlignCenter, f"+{value} more in Attributes")
            return
        dark = QColor(COLORS["canvas"]).lightness() < 128
        field = QColor(COLORS["node"]).darker(135) if dark else QColor(COLORS["node"]).darker(108)
        if self.hover_row == k and kind == "attr":
            field = field.lighter(125) if dark else field.darker(106)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(field)
        painter.drawRoundedRect(rect, 4, 4)
        inner = rect.adjusted(7, 0, -7, 0)
        if kind == "source":
            shown = self.editor.graph.settings(self.node).get(value, "—")
            painter.setPen(muted)
            painter.drawText(
                inner,
                Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft,
                batch.label(value),
            )
            painter.drawText(
                inner,
                Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignRight,
                f"{shown} (link)",
            )
            return
        current = self.node.values.get(value)
        label = batch.label(value)
        if isinstance(current, bool):
            box = QRectF(inner.left(), inner.center().y() - 5.5, 11, 11)
            painter.setPen(QPen(muted, 1))
            painter.setBrush(QColor("#2f80ed") if current else Qt.BrushStyle.NoBrush)
            painter.drawRoundedRect(box, 2, 2)
            if current:
                painter.setPen(QPen(QColor("white"), 1.6))
                painter.drawLine(
                    QPointF(box.left() + 2.5, box.center().y()),
                    QPointF(box.left() + 4.8, box.bottom() - 2.5),
                )
                painter.drawLine(
                    QPointF(box.left() + 4.8, box.bottom() - 2.5),
                    QPointF(box.right() - 2.2, box.top() + 2.5),
                )
            painter.setPen(text)
            painter.drawText(
                inner.adjusted(17, 0, 0, 0),
                Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft,
                label,
            )
            return
        choices = self.editor.choices(self.node.kind).get(value)
        if value in batch.AUTOMATIC_ZERO and current == 0:
            shown = "automatic"
        elif isinstance(current, str) and not current:
            shown = "—"
        else:
            shown = _fmt(current)
        if choices:
            shown += "  ▾"
        elif isinstance(current, (int, float)):
            shown = f"‹  {shown}  ›"
        metrics = painter.fontMetrics()
        value_w = min(metrics.horizontalAdvance(shown) + 2, inner.width() * 0.62)
        painter.setPen(muted)
        painter.drawText(
            QRectF(inner.left(), inner.top(), inner.width() - value_w - 6, inner.height()),
            Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft,
            metrics.elidedText(
                label, Qt.TextElideMode.ElideRight, int(inner.width() - value_w - 6)
            ),
        )
        painter.setPen(text)
        painter.drawText(
            inner,
            Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignRight,
            metrics.elidedText(shown, Qt.TextElideMode.ElideLeft, int(value_w)),
        )

    def _paint_sockets(self, painter: QPainter) -> None:
        inputs, output = G.PORTS[self.node.kind]
        drag = self.editor.drag
        if inputs:
            y = self._socket_y("input") or HEADER_H / 2
            linked = self.editor.graph.input_type(self.node)
            colour = TYPE_COLOURS.get(linked or inputs[0], QColor("#888"))
            ok = (
                drag is not None
                and drag[1] == "out"
                and self.editor.graph.can_link(drag[0], self.node.id)
            )
            self._socket(painter, QPointF(0, y), colour, filled=bool(linked), glow=ok)
        if output:
            y = self._socket_y("output") or HEADER_H / 2
            ok = (
                drag is not None
                and drag[1] == "in"
                and self.editor.graph.can_link(self.node.id, drag[0])
            )
            self._socket(
                painter,
                QPointF(NODE_W, y),
                TYPE_COLOURS.get(output, QColor("#888")),
                filled=True,
                glow=ok,
            )

    @staticmethod
    def _socket(painter: QPainter, at: QPointF, colour: QColor, filled: bool, glow: bool) -> None:
        if glow:
            painter.setPen(Qt.PenStyle.NoPen)
            halo = QColor(colour)
            halo.setAlpha(90)
            painter.setBrush(halo)
            painter.drawEllipse(at, SOCKET_R + 5, SOCKET_R + 5)
        painter.setPen(QPen(QColor("#15181c"), 1.6))
        painter.setBrush(colour if filled else QColor(COLORS["node"]))
        painter.drawEllipse(at, SOCKET_R, SOCKET_R)
        if not filled:
            painter.setPen(QPen(colour, 2))
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.drawEllipse(at, SOCKET_R - 1.8, SOCKET_R - 1.8)

    # -- interaction -----------------------------------------------------

    def hoverMoveEvent(self, event) -> None:
        row = self.row_at(event.pos())
        if row != self.hover_row:
            self.hover_row = row
            self.update()
        attr = row is not None and self.rows[row][0] == "attr"
        on_icon = self._arrow_rect().contains(event.pos()) or (
            self._eye_rect() is not None and self._eye_rect().contains(event.pos())
        )
        self.setCursor(
            Qt.CursorShape.PointingHandCursor if attr or on_icon else Qt.CursorShape.ArrowCursor
        )
        if attr:
            key = self.rows[row][1]
            self.setToolTip(
                f"{batch.label(key)}: {_fmt(self.node.values.get(key))} — click to change"
            )
        else:
            self.setToolTip("")
        super().hoverMoveEvent(event)

    def hoverLeaveEvent(self, event) -> None:
        self.hover_row = None
        self.update()
        super().hoverLeaveEvent(event)

    def mousePressEvent(self, event) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            pos = event.pos()
            if self._arrow_rect().contains(pos):
                self.editor.toggle_collapsed(self)
                event.accept()
                return
            eye = self._eye_rect()
            if eye is not None and eye.contains(pos):
                self.editor.show_result(self.node)
                event.accept()
                return
            row = self.row_at(pos)
            if row is not None and self.rows[row][0] in ("attr", "more"):
                if not self.isSelected():
                    self.scene().clearSelection()
                    self.setSelected(True)
                if self.rows[row][0] == "attr":
                    self.editor.edit_on_node(self, self.rows[row][1], event.screenPos())
                else:
                    self.editor.node_tabs.setCurrentIndex(0)
                event.accept()
                return
        super().mousePressEvent(event)

    def mouseDoubleClickEvent(self, event) -> None:
        if event.pos().y() <= HEADER_H:
            self.editor.toggle_collapsed(self)
            return
        super().mouseDoubleClickEvent(event)

    def contextMenuEvent(self, event) -> None:
        if not self.isSelected():
            self.scene().clearSelection()
            self.setSelected(True)
        self.editor.node_menu(self, event.screenPos())
        event.accept()

    def itemChange(self, change, value):
        if change == QGraphicsItem.GraphicsItemChange.ItemPositionHasChanged:
            self.node.x, self.node.y = self.pos().x(), self.pos().y()
            self.editor.update_edges()
        elif change == QGraphicsItem.GraphicsItemChange.ItemSelectedHasChanged:
            self.setZValue(2 if self.isSelected() else 1)
            self.editor.on_selection()
        return super().itemChange(change, value)

    def mouseReleaseEvent(self, event) -> None:
        super().mouseReleaseEvent(event)
        if self.editor.moved_since_press():
            self.editor.positions_changed()


class EdgeItem(QGraphicsPathItem):
    def __init__(self, source: NodeItem, target: NodeItem) -> None:
        super().__init__()
        self.source, self.target = source, target
        self.setFlags(QGraphicsItem.GraphicsItemFlag.ItemIsSelectable)
        self.setZValue(0)
        self.refresh()

    def refresh(self) -> None:
        self.setPath(_bezier(self.source.out_port(), self.target.in_port()))
        colour = TYPE_COLOURS.get(G.PORTS[self.source.node.kind][1] or "", QColor("#888"))
        if self.isSelected():
            pen = QPen(QColor("#f5a623"), 3.2)
        else:
            pen = QPen(colour, 2.4)
        if self.target.running:
            pen.setStyle(Qt.PenStyle.DashLine)
            pen.setDashOffset(-self.target.editor.pulse * 24)
        self.setPen(pen)

    def shape(self) -> QPainterPath:
        from PySide6.QtGui import QPainterPathStroker

        stroker = QPainterPathStroker()
        stroker.setWidth(12)
        return stroker.createStroke(self.path())

    def itemChange(self, change, value):
        if change == QGraphicsItem.GraphicsItemChange.ItemSelectedHasChanged:
            self.refresh()
        return super().itemChange(change, value)


class GraphView(QGraphicsView):
    def __init__(self, editor: GraphEditor) -> None:
        super().__init__(editor.scene)
        self.editor = editor
        self.setRenderHint(QPainter.RenderHint.Antialiasing)
        self.setRenderHint(QPainter.RenderHint.TextAntialiasing)
        self.setViewportUpdateMode(QGraphicsView.ViewportUpdateMode.FullViewportUpdate)
        self.setDragMode(QGraphicsView.DragMode.RubberBandDrag)
        self.setTransformationAnchor(QGraphicsView.ViewportAnchor.AnchorUnderMouse)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.setSceneRect(-20000, -20000, 40000, 40000)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self._temp: QGraphicsPathItem | None = None
        self._pan: QPointF | None = None
        self.apply_theme()

    def apply_theme(self) -> None:
        self.setBackgroundBrush(QBrush(QColor(COLORS["canvas"])))
        self.viewport().update()

    def drawBackground(self, painter: QPainter, rect: QRectF) -> None:
        super().drawBackground(painter, rect)
        base = QColor(COLORS["canvas"])
        dark = base.lightness() < 128
        minor = base.lighter(112) if dark else base.darker(104)
        major = base.lighter(130) if dark else base.darker(110)
        scale = self.transform().m11()
        for step, colour in ((20, minor), (100, major)):
            if step * scale < 6:
                continue
            painter.setPen(QPen(colour, 0))
            left = math.floor(rect.left() / step) * step
            top = math.floor(rect.top() / step) * step
            x = left
            while x < rect.right():
                painter.drawLine(QPointF(x, rect.top()), QPointF(x, rect.bottom()))
                x += step
            y = top
            while y < rect.bottom():
                painter.drawLine(QPointF(rect.left(), y), QPointF(rect.right(), y))
                y += step

    def wheelEvent(self, event) -> None:
        factor = 1.15 if event.angleDelta().y() > 0 else 1 / 1.15
        zoom = self.transform().m11() * factor
        if 0.15 <= zoom <= 3.0:
            self.scale(factor, factor)

    def _node_at_socket(self, pos: QPointF) -> tuple[NodeItem, str] | None:
        for item in self.editor.items.values():
            if item.on_out_port(pos):
                return item, "out"
            if item.on_in_port(pos):
                return item, "in"
        return None

    def mousePressEvent(self, event) -> None:
        if event.button() == Qt.MouseButton.MiddleButton:
            self._pan = event.position()
            self.setCursor(Qt.CursorShape.ClosedHandCursor)
            return
        pos = self.mapToScene(event.position().toPoint())
        if event.button() == Qt.MouseButton.LeftButton:
            hit = self._node_at_socket(pos)
            if hit is not None:
                item, side = hit
                if side == "in" and item.node.input:
                    # Blender: dragging a linked input unhooks it; carry the link on.
                    source = self.editor.items.get(item.node.input)
                    self.editor.unlink(item.node.id)
                    if source is not None:
                        self._start_drag(source, "out")
                        return
                self._start_drag(item, side)
                return
        self.editor.mark_press()
        super().mousePressEvent(event)

    def _start_drag(self, item: NodeItem, side: str) -> None:
        self.editor.drag = (item.node.id, side)
        self._temp = QGraphicsPathItem()
        self._temp.setZValue(3)
        out = G.PORTS[item.node.kind][1]
        colour = (
            TYPE_COLOURS.get(out or "", QColor("#2f80ed")) if side == "out" else QColor("#cfd5dd")
        )
        self._temp.setPen(QPen(colour, 2.2, Qt.PenStyle.DashLine))
        self.scene().addItem(self._temp)
        self.editor.scene.update()

    def mouseMoveEvent(self, event) -> None:
        if self._pan is not None:
            delta = event.position() - self._pan
            self._pan = event.position()
            scale = self.transform().m11()
            self.translate_view(-delta.x() / scale, -delta.y() / scale)
            return
        if self.editor.drag is not None and self._temp is not None:
            node_id, side = self.editor.drag
            item = self.editor.items[node_id]
            here = self.mapToScene(event.position().toPoint())
            self._temp.setPath(
                _bezier(item.out_port(), here) if side == "out" else _bezier(here, item.in_port())
            )
            return
        super().mouseMoveEvent(event)

    def translate_view(self, dx: float, dy: float) -> None:
        centre = self.mapToScene(self.viewport().rect().center())
        self.centerOn(centre + QPointF(dx, dy))

    def mouseReleaseEvent(self, event) -> None:
        if event.button() == Qt.MouseButton.MiddleButton and self._pan is not None:
            self._pan = None
            self.unsetCursor()
            return
        if self.editor.drag is not None:
            pos = self.mapToScene(event.position().toPoint())
            node_id, side = self.editor.drag
            self.editor.drag = None
            if self._temp is not None:
                self.scene().removeItem(self._temp)
                self._temp = None
            target = next(
                (
                    it
                    for it in self.editor.items.values()
                    if it.node.id != node_id
                    and (
                        it.sceneBoundingRect().contains(pos)
                        or it.on_in_port(pos)
                        or it.on_out_port(pos)
                    )
                ),
                None,
            )
            if target is not None:
                if side == "out":
                    self.editor.link(node_id, target.node.id)
                else:
                    self.editor.link(target.node.id, node_id)
            self.editor.scene.update()
            return
        super().mouseReleaseEvent(event)

    def keyPressEvent(self, event) -> None:
        key, mods = event.key(), event.modifiers()
        if key == Qt.Key.Key_Tab or (
            key == Qt.Key.Key_A and mods & Qt.KeyboardModifier.ShiftModifier
        ):
            self.editor.add_menu_at(QCursor.pos())
            return
        if key in (Qt.Key.Key_F, Qt.Key.Key_Home):
            self.editor.fit()
            return
        if key == Qt.Key.Key_H:
            for item in self.editor.selected_items():
                self.editor.toggle_collapsed(item)
            return
        super().keyPressEvent(event)

    def focusNextPrevChild(self, _next: bool) -> bool:
        return False  # Tab opens Add Node here

    def contextMenuEvent(self, event) -> None:
        pos = self.mapToScene(event.pos())
        if any(isinstance(i, (NodeItem, EdgeItem)) for i in self.scene().items(pos)):
            super().contextMenuEvent(event)
            return
        self.editor.add_menu_at(event.globalPos(), pos)


class AddNodeMenu(QMenu):
    """Add Node, by category, with a search field (Tab / Shift+A)."""

    def __init__(self, editor: GraphEditor, scene_pos: QPointF | None) -> None:
        super().__init__(editor)
        self.editor = editor
        self.scene_pos = scene_pos
        self.search = QLineEdit(self)
        self.search.setPlaceholderText("Search nodes…")
        self.search.setClearButtonEnabled(True)
        holder = QWidgetAction(self)
        holder.setDefaultWidget(self.search)
        self.addAction(holder)
        self.search.textChanged.connect(self._fill)
        self.search.returnPressed.connect(self._first)
        self._actions: list[QAction] = []
        self._menus: list[QMenu] = []
        self._fill("")
        self.aboutToShow.connect(lambda: QTimer.singleShot(0, self.search.setFocus))

    def _kinds(self) -> list[str]:
        return [k for k in G.PORTS]

    def _action(self, menu: QMenu, kind: str) -> QAction:
        taken = any(n.kind == kind for n in self.editor.graph.nodes.values())  # one of each stage
        action = menu.addAction(kind + ("   (in the graph)" if taken else ""))
        action.setEnabled(not taken)
        action.setData(kind)
        help_text = batch.JOB_TYPES[kind].help if kind in batch.JOB_TYPES else "The chunk's photos"
        action.setToolTip(help_text)
        action.triggered.connect(lambda _c=False, k=kind: self.editor.add_node(k, self.scene_pos))
        return action

    def _fill(self, text: str) -> None:
        for action in self._actions:
            self.removeAction(action)
        for menu in self._menus:
            self.removeAction(menu.menuAction())
            menu.deleteLater()
        self._actions, self._menus = [], []
        words = text.lower().split()
        if words:
            for kind in self._kinds():
                if all(w in kind.lower() for w in words):
                    self._actions.append(self._action(self, kind))
            if not self._actions:
                none = self.addAction("No node matches")
                none.setEnabled(False)
                self._actions.append(none)
            return
        by_category: dict[str, list[str]] = {}
        for kind in self._kinds():
            by_category.setdefault(category(kind)[0], []).append(kind)
        for name, kinds in by_category.items():
            sub = QMenu(name, self)
            sub.setToolTipsVisible(True)
            for kind in kinds:
                self._action(sub, kind)
            self.addMenu(sub)
            self._menus.append(sub)

    def _first(self) -> None:
        for action in self._actions:
            if action.isEnabled() and action.data():
                action.trigger()
                self.close()
                return


class GraphEditor(QWidget):
    """The Graph Editor tab. `get_state()` -> (processing steps, photo
    count); `run(jobs, title)` runs jobs as a batch; `get_log(node, state)`
    -> the log file of the node's current or last run; `changed` carries
    the graph (as JSON) whenever it is edited, for the chunk to keep;
    `show_requested` asks the 3D view to show a display mode."""

    changed = Signal(dict)
    show_requested = Signal(str)

    def __init__(
        self,
        parent: QWidget | None,
        graph: G.Graph,
        get_state: Callable[[], tuple[list, int]],
        run: Callable[[list[batch.BatchJob], str], None],
        get_log: Callable[[G.Node, dict], Path | None] | None = None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("Graph Editor")
        self.graph = graph
        self.get_state = get_state
        self.run_jobs = run
        self.get_log = get_log
        self.photo_count = 0
        self.states: dict[str, dict[str, Any]] = {}
        self.scene = QGraphicsScene(self)
        self.items: dict[str, NodeItem] = {}
        self.edges: list[EdgeItem] = []
        self.running_kind: str | None = None
        self.running_progress: float | None = None
        self._display_mode = ""
        #: () -> the 3D view's display mode, for the eyes (set by the window)
        self.display_source: Callable[[], str] | None = None
        #: () -> the running node's progress 0–1 or None (set by the window)
        self.progress_source: Callable[[], float | None] | None = None
        self.drag: tuple[str, str] | None = None  # (node id, "out" | "in") while linking
        self.pulse = 0.0
        self._press_positions: dict[str, tuple[float, float]] = {}
        self._building_inspector = False
        self._log_size = -1
        self._timer = QTimer(self)
        self._timer.setInterval(60)
        self._timer.timeout.connect(self._tick)
        self._log_timer = QTimer(self)
        self._log_timer.setInterval(1000)
        self._log_timer.timeout.connect(self._refresh_log)

        self.view = GraphView(self)
        toolbar = QToolBar(self)
        add = QPushButton("Add Node")
        add.setToolTip("Tab or Shift+A in the graph; or right-click the canvas")
        add.clicked.connect(lambda: self.add_menu_at(add.mapToGlobal(add.rect().bottomLeft())))
        toolbar.addWidget(add)
        template_menu = QMenu(self)
        template_menu.aboutToShow.connect(lambda: self._fill_templates(template_menu))
        templates = QPushButton("New Graph")
        templates.setMenu(template_menu)
        toolbar.addWidget(templates)
        toolbar.addSeparator()
        for text, slot, tip in (
            ("Layout", self.auto_layout, "Arrange the nodes in columns"),
            ("Fit", self.fit, "The whole graph in view (F)"),
            ("Delete", self.delete_selected, "Delete the selected nodes and links (Del)"),
            ("Save…", self.save, ""),
            ("Load…", self.load, ""),
            ("Save as Template…", self.save_template, ""),
        ):
            action = QAction(text, self)
            action.setToolTip(tip or text)
            action.triggered.connect(slot)
            toolbar.addAction(action)
        delete = QAction(self)
        delete.setShortcuts([QKeySequence.StandardKey.Delete, QKeySequence(Qt.Key.Key_Backspace)])
        delete.setShortcutContext(Qt.ShortcutContext.WidgetWithChildrenShortcut)
        delete.triggered.connect(self.delete_selected)
        self.view.addAction(delete)
        toolbar.addSeparator()
        self.compute_button = QPushButton("Compute")
        self.compute_button.setToolTip(
            "Run the selected node and whatever it needs that is not done"
        )
        self.compute_button.clicked.connect(self.compute_selected)
        self.compute_all_button = QPushButton("Compute All")
        self.compute_all_button.setToolTip("Run every node that is not done, in order")
        self.compute_all_button.clicked.connect(self.compute_all)
        toolbar.addWidget(self.compute_button)
        toolbar.addWidget(self.compute_all_button)

        self.problems = QLabel("")
        self.problems.setStyleSheet("color:#e06464; padding:2px 4px;")
        hint = QLabel(
            "Drag between sockets to link · Tab / Shift+A add · F fit · H fold · middle button pans"
        )
        hint.setStyleSheet("color:#8a93a3; padding:2px 4px;")

        left = QWidget()
        left_layout = QVBoxLayout(left)
        left_layout.setContentsMargins(0, 0, 0, 0)
        left_layout.setSpacing(2)
        left_layout.addWidget(toolbar)
        left_layout.addWidget(self.view, 1)
        left_layout.addWidget(self.problems)
        left_layout.addWidget(hint)

        self.node_panel = self._build_node_panel()
        splitter = QSplitter(self)
        splitter.addWidget(left)
        splitter.addWidget(self.node_panel)
        splitter.setStretchFactor(0, 3)
        splitter.setStretchFactor(1, 1)
        splitter.setSizes([900, 380])
        layout = QVBoxLayout(self)
        layout.setContentsMargins(4, 4, 4, 4)
        layout.addWidget(splitter, 1)
        self.rebuild()

    # -- node panel (Attributes, Log, Statistics, Status, Documentation) ----

    def _build_node_panel(self) -> QWidget:
        panel = QWidget()
        panel.setMinimumWidth(320)
        layout = QVBoxLayout(panel)
        layout.setContentsMargins(4, 0, 0, 0)
        head = QHBoxLayout()
        self.node_title = QLabel("Node")
        self.node_title.setStyleSheet("font-weight:600; font-size:13px; padding:4px 2px;")
        self.node_time = QLabel("")
        self.node_time.setStyleSheet("color:#3fae5e; padding:4px 2px;")
        head.addWidget(self.node_title, 1)
        head.addWidget(self.node_time)
        layout.addLayout(head)
        self.node_tabs = QTabWidget()
        self.node_tabs.setTabPosition(QTabWidget.TabPosition.South)
        self.node_tabs.setDocumentMode(True)

        self.inspector = QWidget()
        self.inspector_layout = QVBoxLayout(self.inspector)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setWidget(self.inspector)
        self.node_tabs.addTab(scroll, "Attributes")

        log = QWidget()
        log_layout = QVBoxLayout(log)
        log_layout.setContentsMargins(0, 0, 0, 0)
        self.log_view = QPlainTextEdit()
        self.log_view.setReadOnly(True)
        self.log_view.setFont(QFontDatabase.systemFont(QFontDatabase.SystemFont.FixedFont))
        self.log_view.setLineWrapMode(QPlainTextEdit.LineWrapMode.NoWrap)
        self.log_path = QLabel("")
        self.log_path.setStyleSheet("color:#8a93a3;")
        self.log_path.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        log_layout.addWidget(self.log_view, 1)
        log_layout.addWidget(self.log_path)
        self.node_tabs.addTab(log, "Log")

        self.stats_table = QTableWidget(0, 2)
        self.stats_table.setHorizontalHeaderLabels(["Result", "Value"])
        self.stats_table.horizontalHeader().setStretchLastSection(True)
        self.stats_table.verticalHeader().setVisible(False)
        self.stats_table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.node_tabs.addTab(self.stats_table, "Statistics")

        self.status_table = QTableWidget(0, 2)
        self.status_table.setHorizontalHeaderLabels(["", ""])
        self.status_table.horizontalHeader().setVisible(False)
        self.status_table.horizontalHeader().setStretchLastSection(True)
        self.status_table.verticalHeader().setVisible(False)
        self.status_table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.node_tabs.addTab(self.status_table, "Status")

        self.docs = QTextBrowser()
        self.docs.setOpenExternalLinks(True)
        self.node_tabs.addTab(self.docs, "Documentation")
        self.node_tabs.currentChanged.connect(lambda _i: self._tab_changed())
        layout.addWidget(self.node_tabs, 1)
        # kept for callers of the older inspector
        self.results_table = self.stats_table
        return panel

    # -- model -> scene ------------------------------------------------------

    def set_graph(self, graph: G.Graph) -> None:
        self.graph = graph
        self.rebuild()
        self._spread_if_overlapping()
        self.fit()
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
        selected = {i.node.id for i in self.selected_items()}
        self.scene.clear()
        self.items, self.edges = {}, []
        for node in self.graph.nodes.values():
            item = NodeItem(self, node)
            self.scene.addItem(item)
            self.items[node.id] = item
        self._rebuild_edges()
        self.refresh()
        for node_id in selected:
            if node_id in self.items:
                self.items[node_id].setSelected(True)
        if not selected:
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

    def heights(self) -> dict[str, float]:
        return {node_id: item.height() for node_id, item in self.items.items()}

    def _spread_if_overlapping(self) -> None:
        rects = [it.sceneBoundingRect() for it in self.items.values()]
        if any(a.intersects(b) for k, a in enumerate(rects) for b in rects[k + 1 :]):
            self.graph.layout(self.heights())
            for item in self.items.values():
                item.setPos(item.node.x, item.node.y)
            self.update_edges()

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
            item.progress = self.running_progress if item.running else None
            item.update()
        self.update_edges()
        problems = self.graph.problems()
        self.problems.setText("  ·  ".join(problems))
        self.problems.setVisible(bool(problems))
        self.compute_all_button.setEnabled(not problems)
        selected = self.selected()
        if selected is not None and not self._building_inspector:
            self._update_results(selected)

    def set_running(self, kind: str | None) -> None:
        self.running_kind = kind
        self.running_progress = None
        if kind is None:
            self._timer.stop()
        else:
            self._timer.start()
        self.refresh()

    def set_progress(self, fraction: float | None) -> None:
        """The running node's progress (0–1, or None when unknown)."""
        self.running_progress = fraction
        for item in self.items.values():
            if item.running:
                item.progress = fraction
                item.update()

    @property
    def display_mode(self) -> str:
        return self.display_source() if self.display_source is not None else self._display_mode

    def set_display_mode(self, mode: str) -> None:
        self._display_mode = mode
        for item in self.items.values():
            item.update()

    def _tick(self) -> None:
        self.pulse = (self.pulse + 0.02) % 1000
        if self.progress_source is not None:
            self.running_progress = self.progress_source()
            for item in self.items.values():
                if item.running:
                    item.progress = self.running_progress
        for item in self.items.values():
            if item.running:
                item.update()
        for edge in self.edges:
            if edge.target.running:
                edge.refresh()

    # -- editing -------------------------------------------------------------

    def _changed(self) -> None:
        self.changed.emit(self.graph.to_json())

    def mark_press(self) -> None:
        self._press_positions = {
            nid: (it.pos().x(), it.pos().y()) for nid, it in self.items.items()
        }

    def moved_since_press(self) -> bool:
        return any(
            self._press_positions.get(nid) != (it.pos().x(), it.pos().y())
            for nid, it in self.items.items()
            if nid in self._press_positions
        )

    def positions_changed(self) -> None:
        self._press_positions = {}
        self._changed()

    def choices(self, kind: str) -> dict[str, tuple]:
        return batch.JOB_TYPES[kind].choices if kind in batch.JOB_TYPES else {}

    def add_menu_at(self, global_pos, scene_pos: QPointF | None = None) -> None:
        if scene_pos is None:
            local = self.view.mapFromGlobal(global_pos)
            scene_pos = self.view.mapToScene(local) if self.view.rect().contains(local) else None
        AddNodeMenu(self, scene_pos).exec(global_pos)

    def add_node(self, kind: str, scene_pos: QPointF | None = None) -> None:
        if scene_pos is None:
            scene_pos = self.view.mapToScene(self.view.viewport().rect().center()) - QPointF(
                NODE_W / 2, 40
            )
        try:
            node = self.graph.add(kind, scene_pos.x(), scene_pos.y())
        except ValueError as exc:
            QMessageBox.information(self, "Add Node", str(exc))
            return
        # Link it to the last node that can feed it, as a first guess.
        for candidate in reversed(self.graph.order()):
            if candidate.id != node.id and self.graph.can_link(candidate.id, node.id):
                self.graph.link(candidate.id, node.id)
                break
        self.scene.clearSelection()
        self.rebuild()
        self.items[node.id].setSelected(True)
        self._changed()

    def link(self, source_id: str, target_id: str) -> None:
        if not self.graph.can_link(source_id, target_id):
            source, target = self.graph.nodes[source_id], self.graph.nodes[target_id]
            out = G.PORTS[source.kind][1]
            accepted = " or ".join(G.TYPE_NAMES[t] for t in G.PORTS[target.kind][0]) or "nothing"
            QMessageBox.information(
                self,
                "Link",
                f"{target.kind} takes {accepted}; {source.kind} gives "
                f"{G.TYPE_NAMES.get(out, 'nothing') if out else 'nothing'}.",
            )
            return
        self.graph.link(source_id, target_id)
        self._rebuild_edges()
        self.refresh()
        self.scene.update()
        self._changed()

    def unlink(self, target_id: str) -> None:
        node = self.graph.nodes.get(target_id)
        if node is None or not node.input:
            return
        node.input = None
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
            self.scene.clearSelection()
            self.rebuild()
            self._changed()

    def toggle_collapsed(self, item: NodeItem) -> None:
        item.prepareGeometryChange()
        item.node.collapsed = not item.node.collapsed
        item.update()
        self.update_edges()
        self._changed()

    def show_result(self, node: G.Node) -> None:
        mode = DISPLAY.get(node.kind)
        if mode:
            self.show_requested.emit(mode)
            self.set_display_mode(mode)

    def edit_on_node(self, item: NodeItem, key: str, screen_pos) -> None:
        """Change a setting on the node itself (Blender's node fields)."""
        node = item.node
        value = node.values.get(key)
        choices = self.choices(node.kind).get(key)
        menu = QMenu(self)
        if choices:
            for choice in choices:
                action = menu.addAction(str(choice))
                action.setCheckable(True)
                action.setChecked(choice == value)
                action.triggered.connect(lambda _c=False, v=choice: self.set_value(node, key, v))
            menu.exec(screen_pos)
            return
        if isinstance(value, bool):
            self.set_value(node, key, not value)
            return
        if key == "folder":
            from hylomorph.ui.file_dialogs import pick_folder

            folder = pick_folder(self, "Export to folder")
            if folder is not None:
                self.set_value(node, key, str(folder))
            return
        field = self._editor(node, key, value, None, live=False)
        holder = QWidgetAction(menu)
        box = QWidget()
        lay = QHBoxLayout(box)
        lay.setContentsMargins(8, 4, 8, 4)
        lay.addWidget(QLabel(batch.label(key)))
        lay.addWidget(field, 1)
        holder.setDefaultWidget(box)
        menu.addAction(holder)

        def commit() -> None:
            new = _read_editor(field, value)
            if new is not None and new != value:
                self.set_value(node, key, new)

        menu.aboutToHide.connect(commit)
        target = field.findChild(QLineEdit) or field
        if isinstance(target, QLineEdit):
            target.returnPressed.connect(menu.close)
        QTimer.singleShot(
            0,
            lambda: (
                target.setFocus(),
                target.selectAll() if hasattr(target, "selectAll") else None,
            ),
        )
        menu.exec(screen_pos)

    def set_value(self, node: G.Node, key: str, value: Any) -> None:
        """A setting changed on the node: the Attributes tab follows."""
        node.values[key] = value
        self._value_changed()
        item = self.items.get(node.id)
        if item is not None:
            item.update()
            if item is self.selected():
                self.inspect(item)

    def node_menu(self, item: NodeItem, screen_pos) -> None:
        menu = QMenu(self)
        compute = menu.addAction(f"Compute {item.node.kind}", self.compute_selected)
        compute.setEnabled(item.node.kind != "Photos")
        if item.node.kind in DISPLAY:
            menu.addAction("Show in 3D View", lambda: self.show_result(item.node))
        menu.addSeparator()
        menu.addAction(
            "Expand" if item.node.collapsed else "Fold to Header",
            lambda: self.toggle_collapsed(item),
        )
        if item.node.input:
            menu.addAction("Unlink Input", lambda: self.unlink(item.node.id))
        menu.addAction("Log", lambda: self.node_tabs.setCurrentIndex(1))
        menu.addAction("Documentation", lambda: self.node_tabs.setCurrentIndex(4))
        menu.addSeparator()
        menu.addAction("Delete", self.delete_selected)
        menu.exec(screen_pos)

    def auto_layout(self) -> None:
        self.graph.layout(self.heights())
        self.rebuild()
        self.fit()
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
            QMessageBox.information(
                self, "Save as Template", f"Saved to {path}: it is now under New Graph."
            )

    def save(self) -> None:
        path, _ = QFileDialog.getSaveFileName(
            self, "Save Graph", "graph.hylgraph", "Graph (*.hylgraph)"
        )
        if path:
            self.graph.save(Path(path))

    def load(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self, "Load Graph", "", "Graph (*.hylgraph);;All files (*)"
        )
        if not path:
            return
        try:
            self.set_graph(G.Graph.load(Path(path)))
        except (OSError, ValueError, TypeError) as exc:
            QMessageBox.warning(self, "Load Graph", f"Could not read the graph: {exc}")

    # -- running -------------------------------------------------------------

    def selected_items(self) -> list[NodeItem]:
        return [i for i in self.scene.selectedItems() if isinstance(i, NodeItem)]

    def selected(self) -> NodeItem | None:
        items = self.selected_items()
        return items[0] if len(items) == 1 else None

    def select_kind(self, kind: str) -> None:
        """Select the node of a stage (from the Task Manager)."""
        for item in self.items.values():
            if item.node.kind == kind:
                self.scene.clearSelection()
                item.setSelected(True)
                self.view.centerOn(item)
                return

    def _run(self, targets: list[str], title: str) -> None:
        problems = [
            p
            for p in self.graph.problems()
            if any(p.startswith(self.graph.nodes[t].kind) for t in targets) or len(targets) > 1
        ]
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

    def compute_kinds(self, *kinds: str) -> None:
        """Compute the nodes of these stages (scripts)."""
        ids = [n.id for n in self.graph.nodes.values() if n.kind in kinds]
        missing = set(kinds) - {self.graph.nodes[i].kind for i in ids}
        if missing:
            raise ValueError(f"Not in the graph: {', '.join(sorted(missing))}")
        self._run(ids, "Compute " + ", ".join(kinds))

    # -- node panel ----------------------------------------------------------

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
        if item is None:
            self.node_title.setText("Node")
            self.node_time.setText("")
            note = QLabel(
                "Select a node to see and change its engine and settings, its log, results and "
                f"documentation.\n\n{len(self.graph.nodes)} node(s)."
            )
            note.setWordWrap(True)
            note.setStyleSheet("color:#8a93a3;")
            self.inspector_layout.addWidget(note)
            self.inspector_layout.addStretch(1)
            for table in (self.stats_table, self.status_table):
                table.setRowCount(0)
            self.log_view.setPlainText("")
            self.log_path.setText("")
            self.docs.setHtml("")
            self._building_inspector = False
            return
        node = item.node
        self.node_title.setText(f"Node — {node.kind}")
        help_text = (
            batch.JOB_TYPES[node.kind].help
            if node.kind in batch.JOB_TYPES
            else "The chunk's photos."
        )
        inputs, output = G.PORTS[node.kind]
        ports = []
        if inputs:
            ports.append("takes " + " or ".join(G.TYPE_NAMES[t] for t in inputs))
        if output:
            ports.append("gives " + G.TYPE_NAMES[output])
        info = QLabel(
            help_text + ("<br><span style='color:#8a93a3'>" + "; ".join(ports) + "</span>")
        )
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
            box.setToolTip(
                "The software that runs this stage"
                + ("" if len(engines) > 1 else " (only one available for this stage yet)")
            )
            box.currentIndexChanged.connect(
                lambda _i, b=box: self._set_engine(node, b.currentData())
            )
            form.addRow("Engine:", box)
        if node.kind in G.SOURCE:
            name, _by_type = G.SOURCE[node.kind]
            source = self.graph.settings(node).get(name, "— link an input —")
            form.addRow(
                f"{batch.label(name)}:",
                QLabel(f"{source} <span style='color:#8a93a3'>(from the link)</span>"),
            )
        choices = self.choices(node.kind)
        hidden = batch.JOB_TYPES[node.kind].hidden if node.kind in batch.JOB_TYPES else ()
        for key, value in node.values.items():
            if key in hidden:
                continue
            form.addRow(f"{batch.label(key)}:", self._editor(node, key, value, choices.get(key)))
        self.inspector_layout.addLayout(form)
        self.state_label = QLabel()
        self.state_label.setWordWrap(True)
        self.inspector_layout.addWidget(self.state_label)
        self.inspector_layout.addStretch(1)
        compute = QPushButton(f"Compute {node.kind}")
        compute.clicked.connect(self.compute_selected)
        compute.setEnabled(node.kind != "Photos")
        self.inspector_layout.addWidget(compute)
        self.docs.setHtml(self._documentation(node))
        self._building_inspector = False
        self._update_results(item)

    def _documentation(self, node: G.Node) -> str:
        job = batch.JOB_TYPES.get(node.kind)
        parts = [f"<h3>{node.kind}</h3>"]
        if job is not None:
            parts.append(f"<p>{job.help}</p>")
        inputs, output = G.PORTS[node.kind]
        if inputs:
            parts.append(
                "<p><b>Input:</b> " + " or ".join(G.TYPE_NAMES[t] for t in inputs) + "</p>"
            )
        if output:
            parts.append(f"<p><b>Output:</b> {G.TYPE_NAMES[output]}</p>")
        engine = G.ENGINES.get(node.kind, {}).get(node.engine)
        if engine:
            parts.append(f"<p><b>Engine:</b> {engine}</p>")
        source = None
        if job is not None and job.settings is not None:
            source = inspect.getmodule(job.settings)
        else:
            from hylomorph.core import plugins

            source = plugins.PLUGINS.get(node.kind)
        doc = inspect.getdoc(source) if source is not None else None
        if doc:
            import html

            parts.append(
                "<hr><pre style='white-space:pre-wrap; font-family:inherit'>"
                + html.escape(doc)
                + "</pre>"
            )
        return "\n".join(parts)

    def _tab_changed(self) -> None:
        if self.node_tabs.currentIndex() == 1:
            self._log_size = -1
            self._refresh_log()
            self._log_timer.start()
        else:
            self._log_timer.stop()

    def _refresh_log(self) -> None:
        item = self.selected()
        if item is None or self.get_log is None:
            self.log_view.setPlainText("" if item is None else "No log.")
            return
        path = self.get_log(item.node, self.states.get(item.node.id, {}))
        if path is None or not Path(path).is_file():
            self.log_path.setText("")
            self.log_view.setPlainText("No log for this node yet: compute it.")
            self._log_size = -1
            return
        size = Path(path).stat().st_size
        if size == self._log_size:
            return
        self._log_size = size
        at_end = (
            self.log_view.verticalScrollBar().value()
            >= self.log_view.verticalScrollBar().maximum() - 4
        )
        text = Path(path).read_text(encoding="utf-8", errors="replace")
        if len(text) > 400_000:
            text = "…\n" + text[-400_000:]
        self.log_view.setPlainText(text)
        self.log_path.setText(str(path))
        if at_end:
            self.log_view.verticalScrollBar().setValue(self.log_view.verticalScrollBar().maximum())

    def _update_results(self, item: NodeItem) -> None:
        state = self.states.get(item.node.id, {})
        step = state.get("step")
        running = item.running
        text = "Running…" if running else STATE_WORDS.get(state.get("state"), "")
        if state.get("edited"):
            text += " Edited by hand after it ran (see the processing record)."
        if hasattr(self, "state_label"):
            try:
                self.state_label.setText(text)
            except RuntimeError:  # deleted with the old inspector
                pass
        seconds = (step or {}).get("seconds")
        self.node_time.setText(_duration(seconds) if seconds else "")
        rows = list((step or {}).get("metrics", {}).items())
        if seconds:
            rows.insert(0, ("time", _duration(seconds)))
        self.stats_table.setRowCount(len(rows))
        for r, (key, value) in enumerate(rows):
            self.stats_table.setItem(
                r, 0, QTableWidgetItem(key.removeprefix("info.").replace("_", " "))
            )
            self.stats_table.setItem(
                r, 1, QTableWidgetItem(value if isinstance(value, str) else _fmt(value))
            )
        self.stats_table.resizeColumnToContents(0)
        engine = (step or {}).get("engine") or {}
        status = [("State", "running" if running else state.get("state", G.NOT_RUN))]
        if item.node.kind != "Photos":
            status.append(("Node id", self.graph.node_hash(item.node)))
        status += [
            (
                "Engine",
                engine.get("name") or G.ENGINES.get(item.node.kind, {}).get(item.node.engine, ""),
            ),
            ("Engine version", engine.get("version", "")),
            ("Last run", (step or {}).get("started", "")),
            ("Duration", _duration(seconds) if seconds else ""),
            ("Seed", str((step or {}).get("seed", "") or "")),
            ("Exec mode", "LOCAL"),
        ]
        for key, value in ((step or {}).get("outputs") or {}).items():
            status.append((f"Output: {key}", str(value)))
        status = [(k, v) for k, v in status if v]
        self.status_table.setRowCount(len(status))
        for r, (key, value) in enumerate(status):
            self.status_table.setItem(r, 0, QTableWidgetItem(key))
            self.status_table.setItem(r, 1, QTableWidgetItem(str(value)))
        self.status_table.resizeColumnToContents(0)
        if self.node_tabs.currentIndex() == 1:
            self._refresh_log()

    def _set_engine(self, node: G.Node, key: str) -> None:
        node.engine = key
        self._value_changed()

    def _set_value(self, node: G.Node, key: str, value: Any) -> None:
        node.values[key] = value
        self._value_changed()
        item = self.items.get(node.id)
        if item is not None:
            item.update()

    def _value_changed(self) -> None:
        self.refresh()
        self._changed()

    def _editor(
        self, node: G.Node, key: str, value: Any, choices: tuple | None, live: bool = True
    ) -> QWidget:
        """A field for a setting; `live`: each change is applied at once
        (the Attributes tab), else read back by _read_editor."""

        def apply(v: Any) -> None:
            if live:
                self._set_value(node, key, v)

        if choices:
            box = QComboBox()
            for choice in choices:
                box.addItem(str(choice), choice)
            box.setCurrentIndex(max(box.findData(value), 0))
            box.currentIndexChanged.connect(lambda _i, b=box: apply(b.currentData()))
            return box
        if isinstance(value, bool):
            check = QCheckBox()
            check.setChecked(value)
            check.toggled.connect(lambda on: apply(bool(on)))
            return check
        if isinstance(value, int):
            spin = QSpinBox()
            spin.setRange(-1, 1_000_000_000)
            spin.setValue(value)
            spin.valueChanged.connect(lambda v: apply(int(v)))
            return spin
        if isinstance(value, float):
            dspin = QDoubleSpinBox()
            dspin.setDecimals(4)
            dspin.setRange(0.0, 1e6)
            dspin.setValue(value)
            if key in batch.AUTOMATIC_ZERO:
                dspin.setSpecialValueText("Automatic")
            dspin.valueChanged.connect(lambda v: apply(float(v)))
            return dspin
        line = QLineEdit(str(value))
        line.editingFinished.connect(lambda: apply(line.text()))
        row = QWidget()
        lay = QHBoxLayout(row)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.addWidget(line, 1)
        if key == "folder" and live:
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


def _read_editor(field: QWidget, old: Any) -> Any:
    if isinstance(field, QSpinBox):
        return int(field.value())
    if isinstance(field, QDoubleSpinBox):
        return float(field.value())
    line = field.findChild(QLineEdit)
    if line is not None:
        return line.text()
    return None


def _duration(seconds: float | None) -> str:
    if not seconds:
        return ""
    seconds = float(seconds)
    if seconds < 60:
        return f"{seconds:.0f}s"
    minutes, s = divmod(round(seconds), 60)
    if minutes < 60:
        return f"{minutes}m{s:02d}s"
    hours, m = divmod(minutes, 60)
    return f"{hours}h{m:02d}m"
