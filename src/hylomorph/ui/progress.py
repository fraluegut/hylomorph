"""Progress display: a brick bar and the stage progress dialog.

BrickProgressBar draws progress as a row of vertical bricks. Each new
brick drops into place with a little bounce, and the gaps between bricks
close as progress grows, so at 100% they have merged into one solid bar.
With no known total it shows a small block of bricks sliding back and
forth.

StageProgressDialog shows two of them: the overall stage, from the time
estimate (labelled as an estimate), and the current step, from real
counts reported by the engine (photo 12/148…) when there are any.
"""

from __future__ import annotations

import math
import time

from PySide6.QtCore import QRectF, Qt, QTimer, Signal
from PySide6.QtGui import QColor, QLinearGradient, QPainter, QPainterPath
from PySide6.QtWidgets import (
    QDialog,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

BRICKS = 28
DROP_SECONDS = 0.35
LOW_COLOR = QColor("#2F8F86")
HIGH_COLOR = QColor("#7BD389")
EMPTY_COLOR = QColor("#2A2F36")


def _mix(a: QColor, b: QColor, t: float) -> QColor:
    return QColor(
        round(a.red() + (b.red() - a.red()) * t),
        round(a.green() + (b.green() - a.green()) * t),
        round(a.blue() + (b.blue() - a.blue()) * t),
    )


class BrickProgressBar(QWidget):
    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setMinimumHeight(34)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self._value: float | None = 0.0  # 0..1, None = unknown
        self._shown = 0.0  # eased towards _value
        self._landed: dict[int, float] = {}  # brick index -> time it was filled
        self._timer = QTimer(self)
        self._timer.timeout.connect(self._tick)
        self._timer.start(33)

    def set_fraction(self, value: float | None) -> None:
        self._value = None if value is None else min(max(value, 0.0), 1.0)

    def _tick(self) -> None:
        if self._value is not None:
            self._shown += (self._value - self._shown) * 0.18
            if abs(self._value - self._shown) < 1e-3:
                self._shown = self._value
            now = time.monotonic()
            full = int(self._shown * BRICKS + 1e-6)
            for i in range(full):
                self._landed.setdefault(i, now)
            for i in [k for k in self._landed if k >= full]:
                del self._landed[i]
        self.update()

    def paintEvent(self, _event) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        rect = QRectF(self.rect()).adjusted(1, 1, -1, -1)
        if self._value is None:
            self._paint_unknown(painter, rect)
            return
        progress = self._shown
        # Gaps shrink to nothing as the bar fills: the bricks merge.
        gap = 5.0 * (1.0 - progress) ** 1.5
        brick_w = (rect.width() - gap * (BRICKS - 1)) / BRICKS
        now = time.monotonic()
        full = progress * BRICKS
        for i in range(BRICKS):
            x = rect.left() + i * (brick_w + gap)
            slot = QRectF(x, rect.top(), brick_w, rect.height())
            radius = 3.0 * (1.0 - progress) + 0.5
            self._brick(painter, slot, EMPTY_COLOR, radius)
            if i < int(full):
                landed = self._landed.get(i, now)
                t = min((now - landed) / DROP_SECONDS, 1.0)
                # Drop in from above with a small bounce.
                offset = -rect.height() * (1 - t) ** 2 + math.sin(t * math.pi) * 3.0 * (1 - t)
                color = _mix(LOW_COLOR, HIGH_COLOR, i / max(BRICKS - 1, 1))
                self._brick(painter, slot.translated(0, offset), color, radius, gradient=True)
            elif i == int(full) and full % 1 > 0:
                # The brick being built fills from the bottom.
                height = rect.height() * (full % 1)
                part = QRectF(x, rect.bottom() - height, brick_w, height)
                color = _mix(LOW_COLOR, HIGH_COLOR, i / max(BRICKS - 1, 1))
                color.setAlpha(170)
                self._brick(painter, part, color, radius)
        if progress >= 0.999:
            painter.setPen(QColor("#0E1A17"))
            painter.drawText(rect, Qt.AlignmentFlag.AlignCenter, "100%")

    def _paint_unknown(self, painter: QPainter, rect: QRectF) -> None:
        gap = 4.0
        brick_w = (rect.width() - gap * (BRICKS - 1)) / BRICKS
        span = 5
        phase = (math.sin(time.monotonic() * 2.2) + 1) / 2  # 0..1..0
        start = phase * (BRICKS - span)
        for i in range(BRICKS):
            slot = QRectF(rect.left() + i * (brick_w + gap), rect.top(), brick_w, rect.height())
            self._brick(painter, slot, EMPTY_COLOR, 3.0)
            weight = max(0.0, 1.0 - abs(i - start - span / 2) / (span / 2 + 0.5))
            if weight > 0:
                color = _mix(LOW_COLOR, HIGH_COLOR, weight)
                color.setAlphaF(0.35 + 0.65 * weight)
                lift = -4.0 * weight
                self._brick(painter, slot.translated(0, lift), color, 3.0, gradient=True)

    @staticmethod
    def _brick(
        painter: QPainter, rect: QRectF, color: QColor, radius: float, gradient: bool = False
    ) -> None:
        path = QPainterPath()
        path.addRoundedRect(rect, radius, radius)
        if gradient:
            fill = QLinearGradient(rect.topLeft(), rect.bottomLeft())
            fill.setColorAt(0.0, color.lighter(130))
            fill.setColorAt(1.0, color.darker(115))
            painter.fillPath(path, fill)
        else:
            painter.fillPath(path, color)


def format_clock(seconds: float) -> str:
    seconds = max(int(seconds), 0)
    hours, rest = divmod(seconds, 3600)
    minutes, secs = divmod(rest, 60)
    return f"{hours}:{minutes:02d}:{secs:02d}" if hours else f"{minutes}:{secs:02d}"


class StageProgressDialog(QDialog):
    cancel_requested = Signal()

    def __init__(
        self,
        title: str,
        estimate_seconds: float | None,
        cancellable: bool,
        parent: QWidget | None = None,
    ):
        super().__init__(parent)
        self.setWindowTitle(title)
        self.setWindowModality(Qt.WindowModality.WindowModal)
        self.setMinimumWidth(620)
        self.setWindowFlag(Qt.WindowType.WindowCloseButtonHint, False)
        self._estimate = estimate_seconds
        self._started = time.monotonic()

        layout = QVBoxLayout(self)
        heading = QLabel(f"<b>{title}</b>")
        layout.addWidget(heading)

        self.overall_label = QLabel()
        layout.addWidget(self.overall_label)
        self.overall = BrickProgressBar(self)
        layout.addWidget(self.overall)

        self.step_label = QLabel("Starting…")
        self.step_label.setWordWrap(True)
        layout.addWidget(self.step_label)
        self.step = BrickProgressBar(self)
        self.step.set_fraction(None)
        layout.addWidget(self.step)

        row = QHBoxLayout()
        row.addStretch(1)
        self.cancel_button = QPushButton("Cancel")
        self.cancel_button.setVisible(cancellable)
        self.cancel_button.clicked.connect(self._on_cancel)
        row.addWidget(self.cancel_button)
        layout.addLayout(row)

        self._timer = QTimer(self)
        self._timer.timeout.connect(self._update_overall)
        self._timer.start(500)
        self._update_overall()

    def set_step(self, text: str, done: int | None = None, total: int | None = None) -> None:
        self.step_label.setText(text)
        self.step.set_fraction(done / total if done is not None and total else None)

    def set_cancelling(self) -> None:
        self.cancel_button.setEnabled(False)
        self.cancel_button.setText("Cancelling…")
        self.step_label.setText("Cancelling — waiting for the current step to stop…")

    def _on_cancel(self) -> None:
        self.cancel_requested.emit()

    def _update_overall(self) -> None:
        elapsed = time.monotonic() - self._started
        if not self._estimate:
            self.overall.set_fraction(None)
            self.overall_label.setText(f"Elapsed {format_clock(elapsed)}")
            return
        fraction = elapsed / self._estimate
        if fraction < 0.97:
            remaining = self._estimate - elapsed
            self.overall_label.setText(
                f"Elapsed {format_clock(elapsed)}  ·  about {format_clock(remaining)} left "
                f"(estimated total {format_clock(self._estimate)})"
            )
        else:
            # Over the estimate: never fake completion — creep towards the end.
            fraction = 0.97 + 0.02 * (
                1 - math.exp(-(elapsed - 0.97 * self._estimate) / max(self._estimate, 1))
            )
            self.overall_label.setText(
                f"Elapsed {format_clock(elapsed)}  ·  taking longer than the estimate "
                f"({format_clock(self._estimate)})…"
            )
        self.overall.set_fraction(fraction)

    def finish(self) -> None:
        self.overall.set_fraction(1.0)
        self._timer.stop()

    def keyPressEvent(self, event) -> None:
        if event.key() == Qt.Key.Key_Escape:
            return  # Esc must not hide a running stage
        super().keyPressEvent(event)
