"""The Drawing Studio's stratigraphy: the units proposed from the shapes,
listed to correct (phase, description, merge, delete, relations), and the
Harris matrix, linked both ways to the drawing (picking a unit in one
picks it in the others)."""

from __future__ import annotations

from collections.abc import Callable

from PySide6.QtCore import QRectF, Qt
from PySide6.QtGui import QBrush, QColor, QFont, QIcon, QPainter, QPen, QPixmap
from PySide6.QtWidgets import (
    QComboBox,
    QDialog,
    QFileDialog,
    QGraphicsRectItem,
    QGraphicsScene,
    QGraphicsView,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QPushButton,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from hylomorph.reconstruction import stratigraphy as su

VERBS = tuple(su.RELATIONS) + su.SAME_TIME


def _swatch(phase: int, positive: bool = True) -> QIcon:
    pix = QPixmap(14, 14)
    pix.fill(QColor(*su.phase_colour(phase)) if positive else QColor(255, 255, 255))
    if not positive:
        p = QPainter(pix)
        p.setPen(QPen(QColor(*su.CUT_INK), 2, Qt.PenStyle.DashLine))
        p.drawRect(1, 1, 12, 12)
        p.end()
    return QIcon(pix)


class StratigraphyPanel(QGroupBox):
    """`changed()` after an edit that changes the drawing; `picked(n)` when
    a unit is picked (None: none)."""

    def __init__(
        self,
        group: Callable[[], None],
        changed: Callable[[], None],
        picked: Callable[[int | None], None],
        open_tab: Callable | None = None,
    ) -> None:
        """`open_tab(key, widget, title)`: show the Harris matrix in a
        tab of the main window (else in a window of its own)."""
        super().__init__("Stratigraphy (standing walls)")
        self.group, self.changed, self.picked = group, changed, picked
        self.open_tab = open_tab
        self.strat: su.Stratigraphy | None = None
        self.matrix_window: HarrisMatrix | None = None
        self._busy = False
        layout = QVBoxLayout(self)
        self.group_button = QPushButton("Group the shapes into units")
        self.group_button.setToolTip(
            "Stratigraphic units (UE) proposed from the shapes: masonry fabrics (stones alike in colour and size, "
            "laid together), wall faces with no stones, each door or window with the cut made for it, each "
            "fixture, the ground; and their relations (cuts, fills, leans on, abuts), the phases and the "
            "Harris matrix. A proposal to correct: relations marked ? are guesses."
        )
        self.group_button.clicked.connect(self.group)
        layout.addWidget(self.group_button)
        self.hint = QLabel()
        self.hint.setWordWrap(True)
        layout.addWidget(self.hint)

        self.body = QWidget()
        body = QVBoxLayout(self.body)
        body.setContentsMargins(0, 0, 0, 0)
        self.units = QListWidget()
        self.units.setMinimumHeight(180)
        self.units.currentItemChanged.connect(self._unit_picked)
        body.addWidget(self.units)

        row = QHBoxLayout()
        self.phase = QSpinBox()
        self.phase.setRange(1, 99)
        self.phase.setPrefix("Phase ")
        self.phase.valueChanged.connect(self._phase_set)
        self.description = QLineEdit()
        self.description.setPlaceholderText("Description")
        self.description.editingFinished.connect(self._description_set)
        row.addWidget(self.phase)
        row.addWidget(self.description, 1)
        body.addLayout(row)

        row = QHBoxLayout()
        self.merge_into = QComboBox()
        self.merge_into.setToolTip("Make this unit part of another (one building action, not two)")
        merge = QPushButton("Merge")
        merge.clicked.connect(self._merge)
        delete = QPushButton("Delete")
        delete.setToolTip("Not a unit: drop it and its relations")
        delete.clicked.connect(self._delete)
        row.addWidget(QLabel("Into:"))
        row.addWidget(self.merge_into, 1)
        row.addWidget(merge)
        row.addWidget(delete)
        body.addLayout(row)

        body.addWidget(QLabel("<small>Its relations (the later first; ? a guess):</small>"))
        self.relations = QListWidget()
        self.relations.setMaximumHeight(110)
        body.addWidget(self.relations)
        row = QHBoxLayout()
        flip = QPushButton("Flip")
        flip.setToolTip("The other way round: which one is later (and the guess confirmed)")
        flip.clicked.connect(self._flip)
        sure = QPushButton("Confirm")
        sure.clicked.connect(self._confirm)
        remove = QPushButton("Remove")
        remove.clicked.connect(self._remove_relation)
        row.addWidget(flip)
        row.addWidget(sure)
        row.addWidget(remove)
        body.addLayout(row)
        row = QHBoxLayout()
        self.verb = QComboBox()
        self.verb.addItems(VERBS)
        self.other = QComboBox()
        add = QPushButton("Add")
        add.setToolTip("This unit <relation> the other (replaces what was said of the two)")
        add.clicked.connect(self._add_relation)
        row.addWidget(QLabel("This"))
        row.addWidget(self.verb)
        row.addWidget(self.other, 1)
        row.addWidget(add)
        body.addLayout(row)

        row = QHBoxLayout()
        phases = QPushButton("Phases from the matrix")
        phases.setToolTip(
            "Each unit's phase from its place in the Harris matrix (overwrites the phases set)"
        )
        phases.clicked.connect(self._phases)
        renumber = QPushButton("Renumber")
        renumber.setToolTip("Number the units again: by phase, then from the top left")
        renumber.clicked.connect(self._renumber)
        matrix = QPushButton("Harris matrix…")
        matrix.clicked.connect(self.show_matrix)
        row.addWidget(phases)
        row.addWidget(renumber)
        row.addWidget(matrix)
        body.addLayout(row)
        layout.addWidget(self.body)
        self.set_strat(None, False)

    # ------------------------------------------------------------ state

    def set_strat(self, strat: su.Stratigraphy | None, have_shapes: bool) -> None:
        self.strat = strat
        self.group_button.setEnabled(have_shapes)
        self.group_button.setText(
            "Group into units again" if strat is not None else "Group the shapes into units"
        )
        if strat is None:
            self.hint.setText(
                "<small>Find the shapes first (Parts, above): the units are made of them.</small>"
                if not have_shapes
                else ""
            )
        self.body.setVisible(strat is not None)
        self._fill()
        if self.matrix_window is not None:
            self.matrix_window.set_strat(strat)

    def current(self) -> int | None:
        item = self.units.currentItem()
        return item.data(Qt.ItemDataRole.UserRole) if item is not None else None

    def pick(self, number: int | None) -> None:
        """Pick a unit from outside (the matrix, the drawing)."""
        for i in range(self.units.count()):
            if self.units.item(i).data(Qt.ItemDataRole.UserRole) == number:
                self.units.setCurrentRow(i)
                return
        self.units.setCurrentRow(-1)

    def _fill(self) -> None:
        keep = self.current()
        self._busy = True
        self.units.clear()
        if self.strat is not None:
            m = self.strat.matrix()
            self.hint.setText(
                f"<small>{len(self.strat.units)} units in "
                f"{len({u.phase for u in self.strat.units})} phases, {len(self.strat.relations)} "
                "relations"
                + (
                    f"; <b>{len(m.cycles)} contradiction(s)</b> (see the matrix)"
                    if m.cycles
                    else ""
                )
                + ".</small>"
            )
            for u in self.strat.units:
                item = QListWidgetItem(
                    _swatch(u.phase, u.positive), f"{u.number} · {u.description}"
                )
                item.setToolTip(f"SU {u.number}, phase {u.phase}, {u.kind}")
                item.setData(Qt.ItemDataRole.UserRole, u.number)
                self.units.addItem(item)
        self._busy = False
        self.pick(keep)
        self._fill_unit()

    def _fill_unit(self) -> None:
        n = self.current()
        self._busy = True
        self.relations.clear()
        self.merge_into.clear()
        self.other.clear()
        u = self.strat.unit(n) if self.strat is not None and n is not None else None
        for w in (self.phase, self.description, self.merge_into, self.other):
            w.setEnabled(u is not None)
        if u is not None:
            self.phase.setValue(u.phase)
            self.description.setText(u.description)
            for o in self.strat.units:
                if o.number != n:
                    self.merge_into.addItem(f"{o.number} · {o.description[:40]}", o.number)
                    self.other.addItem(f"SU {o.number}", o.number)
            for r in self.strat.relations:
                if n in (r.later, r.earlier):
                    item = QListWidgetItem(r.text() + ("" if r.sure else "  ?"))
                    item.setData(Qt.ItemDataRole.UserRole, r)
                    self.relations.addItem(item)
        self._busy = False

    # ------------------------------------------------------------ edits

    def _edited(self, refill: bool = True) -> None:
        if refill:
            self._fill()
        if self.matrix_window is not None:
            self.matrix_window.set_strat(self.strat, self.current())
        self.changed()

    def _unit_picked(self, *_a) -> None:
        if self._busy:
            return
        self._fill_unit()
        n = self.current()
        if self.matrix_window is not None:
            self.matrix_window.highlight(n)
        self.picked(n)

    def _phase_set(self, value: int) -> None:
        n = self.current()
        if self._busy or n is None:
            return
        self.strat.unit(n).phase = value
        self.strat.labels = None
        item = self.units.currentItem()
        item.setIcon(_swatch(value, self.strat.unit(n).positive))
        self._edited(refill=False)

    def _description_set(self) -> None:
        n = self.current()
        if self._busy or n is None:
            return
        self.strat.unit(n).description = (
            self.description.text().strip() or self.strat.unit(n).description
        )
        self.units.currentItem().setText(f"{n} · {self.strat.unit(n).description}")
        self.changed()  # kept with the studio

    def _merge(self) -> None:
        n, into = self.current(), self.merge_into.currentData()
        if n is None or into is None:
            return
        self.strat.merge(into, n)
        self._fill()
        self.pick(into)
        self._edited(refill=False)

    def _delete(self) -> None:
        n = self.current()
        if n is None:
            return
        self.strat.delete(n)
        self._edited()

    def _relation(self) -> su.Relation | None:
        item = self.relations.currentItem()
        return item.data(Qt.ItemDataRole.UserRole) if item is not None else None

    def _flip(self) -> None:
        r = self._relation()
        if r is not None:
            self.strat.flip(r)
            self._edited()

    def _confirm(self) -> None:
        r = self._relation()
        if r is not None:
            r.sure = True
            self._edited()

    def _remove_relation(self) -> None:
        r = self._relation()
        if r is not None:
            self.strat.relations.remove(r)
            self._edited()

    def _add_relation(self) -> None:
        n, other = self.current(), self.other.currentData()
        if n is None or other is None:
            return
        self.strat.relate(n, self.verb.currentText(), other)
        self._edited()

    def _phases(self) -> None:
        self.strat.phases_from_matrix()
        self.strat.labels = None
        self._edited()

    def _renumber(self) -> None:
        n = self.current()
        u = self.strat.unit(n) if n is not None else None
        self.strat.renumber()
        self._fill()
        self.pick(u.number if u is not None else None)
        self._edited(refill=False)

    def show_matrix(self) -> None:
        if self.matrix_window is None:
            self.matrix_window = HarrisMatrix(self.window(), self.pick)
            self.matrix_window.destroyed.connect(lambda: setattr(self, "matrix_window", None))
        self.matrix_window.set_strat(self.strat, self.current())
        if self.open_tab is not None:
            self.open_tab(f"harris:{id(self)}", self.matrix_window, "Harris matrix")
        else:
            self.matrix_window.show()
            self.matrix_window.raise_()


class _Box(QGraphicsRectItem):
    def __init__(self, rect: QRectF, number: int, on_click: Callable[[int], None]) -> None:
        super().__init__(rect)
        self.number, self.on_click = number, on_click
        self.setCursor(Qt.CursorShape.PointingHandCursor)

    def mousePressEvent(self, event) -> None:
        self.on_click(self.number)
        event.accept()


class HarrisMatrix(QDialog):
    """The Harris matrix drawn from the units: the latest at the top, a
    line from each unit to those just before it; click a unit to pick it
    in the drawing."""

    BW, BH, GX, GY = 70, 30, 30, 50

    def __init__(self, parent: QWidget, pick: Callable[[int | None], None]) -> None:
        super().__init__(parent)
        self.setWindowTitle("Harris matrix")
        self.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        self.resize(1000, 600)
        self.pick = pick
        self.strat: su.Stratigraphy | None = None
        self.boxes: dict[int, _Box] = {}
        self.scene = QGraphicsScene(self)
        self.view = QGraphicsView(self.scene)
        self.view.setRenderHint(QPainter.RenderHint.Antialiasing)
        self.view.setDragMode(QGraphicsView.DragMode.ScrollHandDrag)
        self.view.setBackgroundBrush(QBrush(QColor(255, 255, 255)))
        self.note = QLabel()
        self.note.setWordWrap(True)
        save = QPushButton("Save as SVG…")
        save.clicked.connect(self._save)
        layout = QVBoxLayout(self)
        layout.addWidget(self.view, 1)
        row = QHBoxLayout()
        row.addWidget(self.note, 1)
        row.addWidget(save)
        layout.addLayout(row)

    def set_strat(self, strat: su.Stratigraphy | None, selected: int | None = None) -> None:
        self.strat = strat
        self.scene.clear()
        self.boxes = {}
        if strat is None:
            self.note.setText("No units yet.")
            return
        m = strat.matrix()
        bw, bh, gx, gy = self.BW, self.BH, self.GX, self.GY
        xs = {n: m.order[n] * (bw + gx) for n in m.level}
        ys = {n: m.level[n] * (bh + gy) for n in m.level}
        pen = QPen(QColor(0, 0, 0), 1.2)
        for a, b in m.edges:
            self.scene.addLine(xs[a] + bw / 2, ys[a] + bh, xs[b] + bw / 2, ys[b], pen)
        for a, b in m.same:
            left, right = sorted((a, b), key=lambda n: xs[n])
            y = ys[left] + bh / 2
            for dy in (-3, 3):
                self.scene.addLine(xs[left] + bw, y + dy, xs[right], y + dy, pen)
        font = QFont()
        font.setPointSize(10)
        for u in strat.units:
            if u.number not in xs:
                continue
            box = _Box(QRectF(xs[u.number], ys[u.number], bw, bh), u.number, self._clicked)
            box.setBrush(
                QBrush(QColor(*su.phase_colour(u.phase)) if u.positive else QColor(255, 255, 255))
            )
            box.setToolTip(f"SU {u.number}: {u.description} (phase {u.phase})")
            self.scene.addItem(box)
            text = self.scene.addSimpleText(str(u.number), font)
            text.setBrush(QBrush(QColor(*su.CUT_INK) if not u.positive else QColor(0, 0, 0)))
            r = text.boundingRect()
            text.setPos(xs[u.number] + (bw - r.width()) / 2, ys[u.number] + (bh - r.height()) / 2)
            text.setAcceptedMouseButtons(Qt.MouseButton.NoButton)
            self.boxes[u.number] = box
        self.note.setText(
            "<small>Latest at the top; a line joins a unit to those just before it (what the others imply is "
            "left out); a double line joins units of one moment. Click a unit to pick it in the drawing."
            + "".join(
                f"<br><b>Contradiction</b>: {' → '.join(str(n) for n in c)} (one of these relations is "
                "wrong; it is left out)"
                for c in m.cycles
            )
            + "</small>"
        )
        self.highlight(selected)
        self.scene.setSceneRect(self.scene.itemsBoundingRect().adjusted(-20, -20, 20, 20))

    def highlight(self, number: int | None) -> None:
        units = {u.number: u for u in self.strat.units} if self.strat is not None else {}
        for n, box in self.boxes.items():
            u = units.get(n)
            if u is None:  # gone since drawn: the matrix is redrawn next
                continue
            style = Qt.PenStyle.DashLine if not u.positive else Qt.PenStyle.SolidLine
            colour = QColor(*su.CUT_INK) if not u.positive else QColor(0, 0, 0)
            box.setPen(QPen(colour, 3.5 if n == number else 1.2, style))
        if number in self.boxes:
            self.view.ensureVisible(self.boxes[number])

    def _clicked(self, number: int) -> None:
        self.highlight(number)
        self.pick(number)

    def _save(self) -> None:
        path, _f = QFileDialog.getSaveFileName(
            self, "Save the Harris matrix", "harris_matrix.svg", "SVG (*.svg)"
        )
        if path:
            su.matrix_svg(self.strat, path)
