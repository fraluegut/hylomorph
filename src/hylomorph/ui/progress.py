"""Progress display: a brick bar and the stage progress dialog.

BrickProgressBar draws progress as a row of vertical bricks. Each new
brick drops into place with a little bounce, and the gaps between bricks
close as progress grows, so at 100% they have merged into one solid bar.
With no known total it shows a small block of bricks sliding back and
forth.

StageProgressDialog shows two of them: the overall stage, from the time
estimate (labelled as an estimate), and the current step, from real
counts reported by the engine (photo 12/148…) when there are any. When
the estimate comes in parts (features, matching, structure-from-motion…)
a PhaseClock follows the stage through them and keeps revising what is
left: the part running from its own pace, the parts to come as planned.
"""

from __future__ import annotations

import math
import re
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

    def fraction(self) -> float | None:
        return self._value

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


def _stem(part: str) -> str:
    """What a part's messages say: its first word, to four letters
    ("copy from Windows" -> "copy", matching "Copying photos…")."""
    return re.split(r"[\s(]", part.lower(), maxsplit=1)[0][:4]


class PhaseClock:
    """Where a stage estimated in parts is, and what is left.

    `parts` is {name: seconds}, in the order they run. A step message
    whose words start like a part's name ("Extracting SIFT features",
    "Matching…", "Structure-from-Motion: 434/898…") starts that part;
    parts only go forward. The part running is projected from its own
    counts once it has some (elapsed / fraction done), otherwise from its
    plan; the parts still to come count as planned."""

    MIN_FRACTION = 0.02
    MIN_SECONDS = 10.0

    def __init__(self, parts: dict[str, float]) -> None:
        self.planned = dict(parts)
        self.order = list(parts)
        self._stems = [_stem(p) for p in self.order]
        self.starts: dict[str, float] = {}
        self.current = -1
        self.fraction: float | None = None

    def _part_of(self, text: str) -> int | None:
        words = re.findall(r"[a-z][a-z-]*", text.lower())
        for i in range(max(self.current, 0), len(self.order)):
            if any(w.startswith(self._stems[i]) for w in words):
                return i
        return None

    def step(self, now: float, text: str, done: int | None = None, total: int | None = None):
        index = self._part_of(text)
        if index is None:
            return
        if index > self.current:
            self.current = index
            self.starts[self.order[index]] = now
            self.fraction = None
        if done is not None and total:
            self.fraction = min(done / total, 1.0)

    def remaining(self, now: float) -> float:
        if self.current < 0:
            return sum(self.planned.values())
        part = self.order[self.current]
        ran = now - self.starts[part]
        if self.fraction and self.fraction >= self.MIN_FRACTION and ran >= self.MIN_SECONDS:
            left = ran / self.fraction - ran
        else:
            left = max(self.planned[part] - ran, 0.0)
        return left + sum(self.planned[p] for p in self.order[self.current + 1 :])

    def durations(self, end: float) -> dict[str, float]:
        """How long each part that ran took (the last one until `end`)."""
        started = [p for p in self.order if p in self.starts]
        out = {}
        for i, part in enumerate(started):
            stop = self.starts[started[i + 1]] if i + 1 < len(started) else end
            out[part] = stop - self.starts[part]
        return out


class StageProgressDialog(QDialog):
    """Not modal: the window stays usable behind it, and *Keep Working*
    hides it (the stage goes on; `summary` feeds a status-bar button
    that brings it back)."""

    cancel_requested = Signal()
    #: One line for the status bar: "Aligning… · 42% · about 18:12 left".
    summary = Signal(str)

    def __init__(
        self,
        title: str,
        estimate_seconds: float | None,
        cancellable: bool,
        parent: QWidget | None = None,
        parts: dict[str, float] | None = None,
    ):
        """`parts`: the estimate by part, this PC's correction applied, to
        revise the time left as the stage goes (see PhaseClock)."""
        super().__init__(parent)
        self.setWindowTitle(title)
        self.setWindowModality(Qt.WindowModality.NonModal)
        self._title = title
        self.setMinimumWidth(620)
        self.setWindowFlag(Qt.WindowType.WindowCloseButtonHint, False)
        self._estimate = estimate_seconds
        self._started = time.monotonic()
        self.clock = PhaseClock(parts) if parts and len(parts) > 1 else None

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
        self.hide_button = QPushButton("Keep Working")
        self.hide_button.setToolTip(
            "Hide this window: the stage goes on, and the button in the status bar brings it back"
        )
        self.hide_button.clicked.connect(self.hide)
        row.addWidget(self.hide_button)
        self.cancel_button = QPushButton("Cancel")
        self.cancel_button.setVisible(cancellable)
        self.cancel_button.clicked.connect(self._on_cancel)
        row.addWidget(self.cancel_button)
        layout.addLayout(row)

        self._timer = QTimer(self)
        self._timer.timeout.connect(self._update_overall)
        self._timer.timeout.connect(self._emit_summary)
        self._timer.start(500)
        self._update_overall()

    def set_step(self, text: str, done: int | None = None, total: int | None = None) -> None:
        self.step_label.setText(text)
        self.step.set_fraction(done / total if done is not None and total else None)
        if self.clock is not None:
            self.clock.step(time.monotonic() - self._started, text, done, total)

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
        if self.clock is not None and self.clock.current >= 0:
            self._update_revised(elapsed)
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

    def _update_revised(self, elapsed: float) -> None:
        """The estimate revised from how the stage is going: what is left,
        the total it makes now, and the first estimate beside it."""
        assert self.clock is not None and self._estimate
        left = self.clock.remaining(elapsed)
        total = elapsed + left
        first = format_clock(self._estimate)
        if abs(total - self._estimate) < 0.1 * self._estimate:
            tail = f"(estimated total {first})"
        else:
            tail = f"(total now ~{format_clock(total)}; first estimate {first})"
        self.overall_label.setText(
            f"Elapsed {format_clock(elapsed)}  ·  about {format_clock(left)} left {tail}"
        )
        self.overall.set_fraction(min(elapsed / max(total, 1.0), 0.99))

    def _emit_summary(self) -> None:
        text = self.overall_label.text().split("  ·  ")
        left = next((t for t in text if "left" in t), "")
        left = left.split(" (")[0]
        fraction = self.overall.fraction()
        parts = [self._title]
        if fraction is not None and self._estimate:
            parts.append(f"{100 * fraction:.0f}%")
        parts.append(left or text[0])
        self.summary.emit("  ·  ".join(p for p in parts if p))

    def finish(self) -> None:
        self.overall.set_fraction(1.0)
        self._timer.stop()

    def keyPressEvent(self, event) -> None:
        if event.key() == Qt.Key.Key_Escape:
            return  # Esc must not hide a running stage
        super().keyPressEvent(event)
