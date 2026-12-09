"""How long a dialog's choices will take, shown while choosing.

`LiveEstimate` keeps an "Estimated time" line up to date as the settings
change, and writes beside every item of the choice boxes it is given
what picking that item would take, the other settings as they are:

    Quality:  Draft (5,000 steps)       · ~4 min
              Standard (15,000 steps)   · ~11 min
              High (30,000 steps)       · ~22 min

The time model is the dialog's (seconds, or named parts in seconds);
the stage's correction learned on this PC (ui.dialogs.stage_factor) is
applied, and the line says whether it has been.
"""

from __future__ import annotations

from collections.abc import Callable

from PySide6.QtCore import QSettings, Qt
from PySide6.QtWidgets import (
    QAbstractButton,
    QAbstractSpinBox,
    QComboBox,
    QFormLayout,
    QLabel,
    QLineEdit,
    QWidget,
)

#: Item text without the time, kept in the item's data.
BASE_ROLE = Qt.ItemDataRole.UserRole + 41
SEPARATOR = "   ·   "

Model = Callable[[], "float | dict[str, float] | None"]


def calibrated(key: str) -> bool:
    """Has this stage's time model been corrected by a run on this PC?"""
    return (
        QSettings("Hylomorph", "Hylomorph Studio").value(f"calibration/factor/{key}", None)
        is not None
    )


class LiveEstimate:
    """An "Estimated time" line in a dialog and the time of each choice."""

    def __init__(
        self,
        key: str,
        model: Model,
        form: QFormLayout | None = None,
        label: QLabel | None = None,
        note: Callable[[], str] | None = None,
    ) -> None:
        """`key`: the stage's calibration key (as given to _run_stage);
        `model`: seconds (or {part: seconds}) for the dialog's current
        settings, None when it cannot say; `note`: extra text after the
        time (what it is for, how many items…)."""
        from hylomorph.ui.dialogs import stage_factor

        self.key = key
        self.model = model
        self.note = note
        self.factor = stage_factor(key)
        self.combos: list[QComboBox] = []
        self.label = label or QLabel()
        self.label.setWordWrap(True)
        self.label.setTextFormat(Qt.TextFormat.RichText)
        self._busy = False
        if form is not None:
            form.addRow("Estimated time:", self.label)

    # -- wiring

    def watch(self, *widgets: QWidget) -> LiveEstimate:
        """Update when any of these change (choice boxes, spin boxes,
        check boxes, line edits)."""
        for w in widgets:
            if isinstance(w, QComboBox):
                w.currentIndexChanged.connect(self.update)
            elif isinstance(w, QAbstractSpinBox):
                w.valueChanged.connect(self.update)  # type: ignore[attr-defined]
            elif isinstance(w, QAbstractButton):
                w.toggled.connect(self.update)
            elif isinstance(w, QLineEdit):
                w.textChanged.connect(self.update)
        return self

    def per_item(self, *combos: QComboBox) -> LiveEstimate:
        """Show beside each item of these boxes what choosing it takes."""
        for combo in combos:
            if combo not in self.combos:
                self.combos.append(combo)
                combo.currentIndexChanged.connect(self.update)
                combo.model().rowsInserted.connect(self.update)  # items rebuilt by the dialog
        return self

    # -- computing

    def seconds(self) -> float | None:
        """The current settings' time on this PC."""
        value = self.model()
        if value is None:
            return None
        from hylomorph.ui.dialogs import calibrated_seconds

        return calibrated_seconds(self.key, value)

    def update(self, *_args) -> None:
        if self._busy:
            return
        self._busy = True
        try:
            for combo in self.combos:
                self._annotate(combo)
            self._write_line()
        finally:
            self._busy = False

    def _annotate(self, combo: QComboBox) -> None:
        from hylomorph.ui.dialogs import format_duration

        current = combo.currentIndex()
        blocked = combo.blockSignals(True)
        try:
            times: list[float | None] = []
            for i in range(combo.count()):
                if combo.itemData(i, BASE_ROLE) is None:
                    combo.setItemData(i, combo.itemText(i), BASE_ROLE)
                enabled = combo.model().flags(combo.model().index(i, 0)) & Qt.ItemFlag.ItemIsEnabled
                if not enabled:
                    times.append(None)
                    continue
                combo.setCurrentIndex(i)
                try:
                    times.append(self.seconds())
                except Exception:  # noqa: BLE001 - a model that cannot price this item says nothing
                    times.append(None)
            combo.setCurrentIndex(current)
            for i, seconds in enumerate(times):
                base = combo.itemData(i, BASE_ROLE)
                text = base if seconds is None else f"{base}{SEPARATOR}{format_duration(seconds)}"
                if combo.itemText(i) != text:
                    combo.setItemText(i, text)
        finally:
            combo.blockSignals(blocked)

    def _write_line(self) -> None:
        from hylomorph.ui.dialogs import format_duration, part_factors

        try:
            value = self.model()
        except Exception as exc:  # noqa: BLE001
            self.label.setText(f"<i>cannot estimate ({exc})</i>")
            return
        if value is None:
            self.label.setText("<i>cannot estimate for these settings</i>")
            return
        if isinstance(value, dict):
            factors = part_factors(self.key, value)
            parts = {name: sec * factors[name] for name, sec in value.items()}
            total = sum(parts.values())
        else:
            parts, total = {}, float(value) * self.factor
        text = f"<b>{format_duration(total)}</b>"
        if self.note is not None:
            extra = self.note()
            if extra:
                text += f" &nbsp;{extra}"
        if len(parts) > 1:
            text += (
                "<br><small>"
                + ", ".join(
                    f"{name} {format_duration(sec)}" for name, sec in parts.items() if sec > 0
                )
                + "</small>"
            )
        source = (
            "learned from your runs on this PC"
            if calibrated(self.key)
            else "from a reference PC; it learns from your runs"
        )
        text += f"<br><small style='color: gray'>{source}</small>"
        self.label.setText(text)


def base_text(combo: QComboBox, index: int | None = None) -> str:
    """An item's text without the time written beside it."""
    i = combo.currentIndex() if index is None else index
    base = combo.itemData(i, BASE_ROLE)
    return base if base is not None else combo.itemText(i)
