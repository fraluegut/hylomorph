"""Bottom dock: how good each zone of the reconstruction is.

Shows the precision map's legend (share of the cloud or model in each
quality band) for the chosen measure, and lets the user colour the view by
it and select the worst zones. The main window owns the data and does the
work; this panel only shows state and emits requests.
"""

from __future__ import annotations

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QColor
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from hylomorph.reconstruction import precision
from hylomorph.ui.theme import COLORS


class PrecisionPanel(QWidget):
    analyse_requested = Signal()
    measure_changed = Signal(str)
    colour_toggled = Signal(bool)
    select_requested = Signal(float)  # threshold, in the measure's display unit

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.summary = QLabel(
            "Analyse Precision shows which zones are measured well and which poorly."
        )
        self.summary.setWordWrap(True)
        self.summary.setStyleSheet(f"color: {COLORS['text_secondary']}; padding: 4px 2px;")

        self.analyse_button = QPushButton("Analyse Precision")
        self.analyse_button.clicked.connect(self.analyse_requested)
        self.measure = QComboBox()
        for key, (label, _unit, _better) in precision.MEASURES.items():
            self.measure.addItem(label, key)
        self.measure.currentIndexChanged.connect(
            lambda _i: self.measure_changed.emit(self.measure.currentData())
        )
        self.colour = QCheckBox("Colour the view")
        self.colour.toggled.connect(self.colour_toggled)

        self.threshold = QDoubleSpinBox()
        self.threshold.setDecimals(1)
        self.threshold.setRange(0.0, 1e6)
        self.threshold.setValue(20.0)
        self.select_button = QPushButton("Select Worse")
        self.select_button.setToolTip(
            "Highlight the points worse than this value (then Refine Picked Surface, mask the photos, "
            "or Delete)"
        )
        self.select_button.clicked.connect(
            lambda: self.select_requested.emit(self.threshold.value())
        )

        top = QHBoxLayout()
        top.addWidget(self.analyse_button)
        top.addWidget(QLabel("Show:"))
        top.addWidget(self.measure, 1)
        top.addWidget(self.colour)
        top.addSpacing(16)
        top.addWidget(QLabel("Worse than"))
        top.addWidget(self.threshold)
        top.addWidget(self.select_button)

        self.table = QTableWidget(0, 3)
        self.table.setHorizontalHeaderLabels(["Band", "Share", ""])
        header = self.table.horizontalHeader()
        header.setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents)
        header.setSectionResizeMode(1, QHeaderView.ResizeMode.ResizeToContents)
        header.setSectionResizeMode(2, QHeaderView.ResizeMode.Stretch)
        self.table.verticalHeader().setVisible(False)
        self.table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.table.setSelectionMode(QTableWidget.SelectionMode.NoSelection)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(8, 4, 8, 4)
        layout.addWidget(self.summary)
        layout.addLayout(top)
        layout.addWidget(self.table, 1)
        self.set_data(None)

    def current_measure(self) -> str:
        return self.measure.currentData()

    def set_threshold_unit(self, unit: str, value: float) -> None:
        self.threshold.blockSignals(True)
        self.threshold.setSuffix(f" {unit}" if unit else "")
        self.threshold.setValue(value)
        self.threshold.blockSignals(False)

    def set_data(
        self, summary: str | None, rows: list[tuple[str, float, tuple]] | None = None
    ) -> None:
        has = summary is not None
        for widget in (self.measure, self.colour, self.threshold, self.select_button):
            widget.setEnabled(has)
        self.table.setRowCount(0)
        if summary is None:
            self.summary.setText(
                "Analyse Precision shows which zones are measured well and which poorly "
                "(needs the dense cloud)."
            )
            return
        self.summary.setText(summary)
        rows = rows or []
        self.table.setRowCount(len(rows))
        for r, (label, share, colour) in enumerate(rows):
            band = QTableWidgetItem(label)
            band.setForeground(QColor.fromRgbF(*colour[:3]))
            self.table.setItem(r, 0, band)
            item = QTableWidgetItem(f"{100 * share:.1f}%")
            item.setTextAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
            self.table.setItem(r, 1, item)
            bar = QLabel()
            width = max(int(share * 300), 1 if share > 0 else 0)
            rgb = ",".join(str(int(255 * c)) for c in colour[:3])
            bar.setStyleSheet(
                f"background: rgb({rgb}); margin: 3px 0; max-width: {width}px; min-width: {width}px;"
            )
            self.table.setCellWidget(r, 2, bar)
