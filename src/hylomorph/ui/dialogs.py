"""Table-style processing dialogs: dense cloud quality and photo copies."""

from __future__ import annotations

import functools
import shutil
import subprocess
from collections import Counter
from dataclasses import dataclass

from PySide6.QtCore import QSettings, Qt, QTimer
from PySide6.QtGui import QFont
from PySide6.QtWidgets import (
    QAbstractItemView,
    QCheckBox,
    QDialog,
    QDialogButtonBox,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from hylomorph.core import photo_sets
from hylomorph.core.chunk import ORIGINAL_PHOTO_SET, Chunk
from hylomorph.engines import estimates
from hylomorph.engines.colmap import mvs

_CALIBRATION_KEY = "calibration/patch_match_seconds_per_unit"
_CALIBRATED_FLAG = "calibration/patch_match_calibrated"


def _settings() -> QSettings:
    return QSettings("Hylomorph", "Hylomorph Studio")


def seconds_per_unit() -> tuple[float, bool]:
    """(seconds per work unit, measured on this PC?)"""
    settings = _settings()
    value = settings.value(_CALIBRATION_KEY, mvs.DEFAULT_SECONDS_PER_UNIT, type=float)
    return float(value), bool(settings.value(_CALIBRATED_FLAG, False, type=bool))


def record_patch_match_timing(seconds: float, units: float) -> None:
    """Blend a measured run into the estimate (recent runs weigh most)."""
    if seconds <= 1 or units <= 0:
        return
    measured = seconds / units
    current, calibrated = seconds_per_unit()
    value = measured if not calibrated else 0.5 * current + 0.5 * measured
    settings = _settings()
    settings.setValue(_CALIBRATION_KEY, value)
    settings.setValue(_CALIBRATED_FLAG, True)


def stage_factor(key: str) -> float:
    """Learned correction for a stage's time model on this PC (1 = model as is)."""
    return float(_settings().value(f"calibration/factor/{key}", 1.0, type=float))


def record_stage_time(key: str, measured_seconds: float, model_seconds: float) -> None:
    """After a run: measured / model becomes (half of) the new correction."""
    if measured_seconds < 2 or model_seconds <= 0:
        return
    ratio = min(max(measured_seconds / model_seconds, 0.05), 20.0)
    settings = _settings()
    old = settings.value(f"calibration/factor/{key}", None)
    value = ratio if old is None else 0.5 * float(old) + 0.5 * ratio
    settings.setValue(f"calibration/factor/{key}", value)


def _part_key(key: str, part: str) -> str:
    slug = "".join(c if c.isalnum() else "_" for c in part.lower()).strip("_")
    return f"calibration/factor/{key}/{slug}"


def part_factors(key: str, parts: dict[str, float]) -> dict[str, float]:
    """Each part's learned correction. A stage measured part by part has
    one per part (1 for a part never measured): one number for a whole
    alignment, learned on small sets where structure-from-motion is
    nothing, made a 907-photo one look four times shorter. A stage never
    measured by parts keeps its single correction."""
    settings = _settings()
    learned = {p: settings.value(_part_key(key, p), None) for p in parts}
    if all(v is None for v in learned.values()):
        return dict.fromkeys(parts, stage_factor(key))
    return {p: 1.0 if v is None else float(v) for p, v in learned.items()}


def calibrated_seconds(key: str, model: float | dict[str, float]) -> float:
    """A time model (seconds, or {part: seconds}) corrected for this PC."""
    if isinstance(model, dict):
        factors = part_factors(key, model)
        return sum(seconds * factors[p] for p, seconds in model.items())
    return float(model) * stage_factor(key)


def record_part_time(key: str, part: str, measured_seconds: float, model_seconds: float) -> None:
    """After a run: one part's measured / model, as record_stage_time."""
    record_stage_time(
        _part_key(key, part).removeprefix("calibration/factor/"), measured_seconds, model_seconds
    )


def format_duration(seconds: float) -> str:
    if seconds < 90:
        return f"~{max(seconds, 1):.0f} s"
    minutes = seconds / 60
    if minutes < 90:
        return f"~{minutes:.0f} min"
    return f"~{minutes / 60:.1f} h"


def format_bytes(count: float) -> str:
    if count >= 1e9:
        return f"{count / 1e9:.2f} GB"
    return f"{count / 1e6:.0f} MB"


@functools.cache
def gpu_name() -> str | None:
    exe = shutil.which("nvidia-smi") or (
        "/usr/lib/wsl/lib/nvidia-smi"
        if shutil.os.path.exists("/usr/lib/wsl/lib/nvidia-smi")
        else None
    )
    if exe is None:
        return None
    try:
        out = subprocess.run(
            [exe, "--query-gpu=name", "--format=csv,noheader"],
            capture_output=True,
            timeout=5,
            check=False,
        ).stdout.decode("utf-8", "replace")
    except (OSError, subprocess.SubprocessError):
        return None
    return out.strip().splitlines()[0] if out.strip() else None


@dataclass
class PhotoInfo:
    total: int
    aligned: int
    width: int
    height: int
    bytes: int
    set_label: str


def photo_info(chunk: Chunk, photo_set_id: str) -> PhotoInfo:
    sizes = Counter(
        (img.width, img.height) for img in chunk.images.values() if img.width and img.height
    )
    width, height = sizes.most_common(1)[0][0] if sizes else (0, 0)
    photo_set = chunk.photo_sets.get(photo_set_id)
    if photo_set is not None and photo_set.max_size > 0 and max(width, height) > photo_set.max_size:
        scale = photo_set.max_size / max(width, height)
        width, height = round(width * scale), round(height * scale)
    return PhotoInfo(
        total=chunk.photo_count,
        aligned=chunk.camera_count_aligned,
        width=width,
        height=height,
        bytes=photo_set.total_bytes if photo_set is not None else photo_sets.original_bytes(chunk),
        set_label="original files" if photo_set is None else f"reduced copy ({photo_set.label})",
    )


def _table(headers: list[str], rows: int, parent: QWidget) -> QTableWidget:
    table = QTableWidget(rows, len(headers), parent)
    table.setHorizontalHeaderLabels(headers)
    table.verticalHeader().setVisible(False)
    table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
    table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
    table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
    header = table.horizontalHeader()
    header.setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
    header.setStretchLastSection(False)
    return table


def _item(text: str, bold: bool = False, align_right: bool = False) -> QTableWidgetItem:
    item = QTableWidgetItem(text)
    if bold:
        font = QFont()
        font.setBold(True)
        item.setFont(font)
    if align_right:
        item.setTextAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
    return item


# ------------------------------------------------------------- dense cloud


class DenseCloudDialog(QDialog):
    """Pick the dense cloud quality from a table with an estimated time
    per level; shows the photos (count, resolution, size on disk) and a
    suggestion about reduced photo copies.

    After exec(): `chosen_quality` (str) or `open_photo_copies` (True),
    and the extra options `fill_holes` and `remove_highlights` (off unless
    ticked).
    """

    def __init__(self, chunk: Chunk, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Build Dense Cloud")
        self.resize(900, 560)
        self.chosen_quality: str | None = None
        #: Model seconds per quality (before this PC's stage factor).
        self.model_seconds: dict[str, float] = {}
        self.open_photo_copies = False
        self.fill_holes = False
        self.remove_highlights = False
        self._chunk = chunk

        info = photo_info(chunk, chunk.alignment_photo_set)
        layout = QVBoxLayout(self)

        # -- photos
        photos_box = QGroupBox("Photos", self)
        photos_layout = QVBoxLayout(photos_box)
        megapixels = info.width * info.height / 1e6
        gpu = gpu_name()
        photos_layout.addWidget(
            QLabel(
                f"<b>{info.aligned}</b> aligned of {info.total} photos &nbsp;·&nbsp; "
                f"<b>{info.width} × {info.height}</b> px ({megapixels:.1f} MP) &nbsp;·&nbsp; "
                f"<b>{format_bytes(info.bytes)}</b> on disk ({info.set_label})"
                + (f" &nbsp;·&nbsp; GPU: {gpu}" if gpu else "")
            )
        )
        layout.addWidget(photos_box)

        # -- quality table
        per_unit, calibrated = seconds_per_unit()
        headers = [
            "Quality",
            "Works at",
            "Neighbour photos",
            "Iterations",
            "Geometric refinement",
            "Estimated time",
            "",
            "Description",
        ]
        presets = list(mvs.QUALITY_PRESETS.values())
        table = _table(headers, len(presets), self)
        for row, preset in enumerate(presets):
            recommended = preset.name == mvs.DEFAULT_QUALITY
            self.model_seconds[preset.name] = mvs.estimate_seconds(
                preset, info.aligned, info.width, info.height, per_unit
            )
            seconds = self.model_seconds[preset.name] * stage_factor("dense")
            works_at = (
                "original"
                if preset.max_image_size < 0
                else f"{min(preset.max_image_size, max(info.width, info.height))} px"
            )
            table.setItem(
                row,
                0,
                _item(preset.name + ("  (recommended)" if recommended else ""), bold=recommended),
            )
            table.setItem(row, 1, _item(works_at, align_right=True))
            table.setItem(row, 2, _item(str(preset.neighbours), align_right=True))
            table.setItem(row, 3, _item(str(preset.iterations), align_right=True))
            table.setItem(row, 4, _item("yes" if preset.geom_consistency else "no"))
            table.setItem(row, 5, _item(format_duration(seconds), bold=True, align_right=True))
            button = QPushButton("Build", table)
            button.setDefault(recommended)
            button.clicked.connect(lambda checked=False, q=preset.name: self._choose(q))
            table.setCellWidget(row, 6, button)
            table.setItem(row, 7, _item(preset.description))
        table.horizontalHeader().setSectionResizeMode(7, QHeaderView.ResizeMode.Stretch)
        table.cellDoubleClicked.connect(lambda row, _col: self._choose(presets[row].name))
        table.selectRow(presets.index(mvs.QUALITY_PRESETS[mvs.DEFAULT_QUALITY]))
        layout.addWidget(table, 1)
        layout.addWidget(
            QLabel(
                "<small>Times are estimates "
                + (
                    "calibrated on this PC from your last runs."
                    if calibrated
                    else "from a measured RTX 4080 run; they are recalibrated after each dense cloud you build."
                )
                + " Results are kept: building again at another quality never overwrites this one "
                "(Edit &gt; Undo goes back).</small>"
            )
        )

        # -- extra options (off by default)
        extras = QGroupBox("Extra", self)
        extras_layout = QVBoxLayout(extras)
        self._fill_box = QCheckBox("Fill holes in smooth surfaces", extras)
        self._fill_box.setToolTip(
            "Plain surfaces (painted metal, plaster, glass) give dense stereo nothing to match and leave holes. "
            "Closes the holes that are surrounded by measured points, from a smooth surface through them, "
            "coloured from the photos; open edges and what the photos see through are left alone. "
            "Adds surface that was not measured: the added points are also saved apart (filled.ply). "
            "A few minutes more."
        )
        extras_layout.addWidget(self._fill_box)
        self._highlights_box = QCheckBox("Remove reflections from the photos", extras)
        self._highlights_box.setToolTip(
            "Shiny surfaces (varnish, metal, glass, wet stone) show reflections that slide over them as the "
            "camera moves: dense stereo finds no match there and the texture keeps them. A quick first pass "
            "finds the surface; each photo is then compared with the others that see the same spot, and what "
            "it shows clearly brighter is taken out. Dense stereo and the texture then use the cleaned photos "
            "(kept in the dense folder, under highlights, with masks of what was taken). Mirror-like objects "
            "that shine from every side, such as a chrome knob, stay. A few minutes more."
        )
        extras_layout.addWidget(self._highlights_box)
        layout.addWidget(extras)

        # -- suggestion
        self._suggestion_box = QGroupBox("Suggestion: lighter photo files", self)
        suggestion_layout = QHBoxLayout(self._suggestion_box)
        self._suggestion = QLabel("Estimating how much smaller the photos could be…")
        self._suggestion.setWordWrap(True)
        suggestion_layout.addWidget(self._suggestion, 1)
        copies_button = QPushButton("Photo copies…")
        copies_button.clicked.connect(self._photo_copies)
        suggestion_layout.addWidget(copies_button)
        layout.addWidget(self._suggestion_box)

        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Cancel, self)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

        if chunk.alignment_photo_set == ORIGINAL_PHOTO_SET:
            QTimer.singleShot(50, lambda: self._estimate_savings(info))
        else:
            self._suggestion.setText(
                f"This alignment already uses a reduced copy ({info.set_label}, {format_bytes(info.bytes)}). "
                "The original files are untouched."
            )

    def _estimate_savings(self, info: PhotoInfo) -> None:
        same = photo_sets.estimate_bytes(self._chunk, -1)
        small = photo_sets.estimate_bytes(self._chunk, 3200)
        if not same or not small or not info.bytes:
            self._suggestion.setText("Could not read the photos to estimate a reduced copy.")
            return
        if same > 0.85 * info.bytes and small > 0.85 * info.bytes:
            self._suggestion.setText(
                "The photos are already compact; a reduced copy would save little."
            )
            return
        self._suggestion.setText(
            f"Your photos take <b>{format_bytes(info.bytes)}</b>. Saved again as JPEG 95 at the same resolution "
            f"they would take <b>~{format_bytes(same)}</b> ({100 * (1 - same / info.bytes):.0f}% less, visually "
            f"identical); at 3200 px, <b>~{format_bytes(small)}</b> ({100 * (1 - small / info.bytes):.0f}% less) "
            "with exactly the same result up to High quality. Lighter files speed up copying, feature "
            "extraction and undistortion — not the GPU patch-match, whose time depends on the quality row above. "
            "A copy never replaces the originals, and is used from the next Align Photos."
        )

    def _choose(self, quality: str) -> None:
        self.chosen_quality = quality
        self.fill_holes = self._fill_box.isChecked()
        self.remove_highlights = self._highlights_box.isChecked()
        self.accept()

    def _photo_copies(self) -> None:
        self.open_photo_copies = True
        self.accept()


# ------------------------------------------------------------ photo copies

_SAME_RESULT = {
    -1: "Everything (visually identical to the originals)",
    4800: "Everything except Ultra / Highest on larger photos",
    3200: "Alignment up to High, dense cloud up to High, texture",
    2400: "Alignment and dense cloud up to Medium; slightly softer texture",
    1600: "Alignment and dense cloud up to Medium; softer texture",
}


class PhotoCopiesDialog(QDialog):
    """Original photos and their reduced copies, side by side.

    After exec(), `action` is one of ("use", set_id), ("create", max_size),
    ("delete", set_id) or None.
    """

    def __init__(self, chunk: Chunk, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Photo Copies")
        self.resize(940, 420)
        self.action: tuple[str, object] | None = None
        self._chunk = chunk

        layout = QVBoxLayout(self)
        layout.addWidget(
            QLabel(
                "The original photos are <b>never modified or deleted</b>. A copy is a separate folder of "
                "re-saved JPEGs (EXIF, focal length and GPS kept) that Align Photos can use instead. "
                "Switch back to the originals at any time."
            )
        )

        original = photo_sets.original_bytes(chunk)
        existing = list(chunk.photo_sets.values())
        existing_sizes = {s.max_size for s in existing if s.jpeg_quality == photo_sets.JPEG_QUALITY}
        candidates = [size for size in photo_sets.SIZE_OPTIONS if size not in existing_sizes]
        rows = 1 + len(existing) + len(candidates)
        headers = ["Photos", "Size on disk", "Saving", "Same result for", "", ""]
        self._table = table = _table(headers, rows, self)

        def add_row(
            row: int, name: str, size_text: str, saving: str, same: str, bold: bool = False
        ) -> None:
            table.setItem(row, 0, _item(name, bold=bold))
            table.setItem(row, 1, _item(size_text, align_right=True))
            table.setItem(row, 2, _item(saving, align_right=True))
            table.setItem(row, 3, _item(same))

        def use_button(row: int, set_id: str) -> None:
            in_use = chunk.active_photo_set == set_id
            button = QPushButton("In use" if in_use else "Use", table)
            button.setEnabled(not in_use)
            button.clicked.connect(lambda checked=False: self._finish("use", set_id))
            table.setCellWidget(row, 4, button)

        add_row(0, "Original files", format_bytes(original), "—", "Everything", bold=True)
        use_button(0, ORIGINAL_PHOTO_SET)

        for row, photo_set in enumerate(existing, start=1):
            saving = f"{100 * (1 - photo_set.total_bytes / original):.0f}%" if original else "—"
            add_row(
                row,
                f"Copy: {photo_set.label}",
                format_bytes(photo_set.total_bytes),
                saving,
                _SAME_RESULT.get(photo_set.max_size, ""),
            )
            use_button(row, photo_set.id)
            delete = QPushButton("Delete copy", table)
            delete.clicked.connect(
                lambda checked=False, sid=photo_set.id: self._finish("delete", sid)
            )
            table.setCellWidget(row, 5, delete)

        self._pending: list[tuple[int, int]] = []
        for row, size in enumerate(candidates, start=1 + len(existing)):
            add_row(
                row,
                f"New copy: {photo_sets.set_label(size)}",
                "estimating…",
                "",
                _SAME_RESULT.get(size, ""),
            )
            create = QPushButton("Create", table)
            create.clicked.connect(lambda checked=False, s=size: self._finish("create", s))
            table.setCellWidget(row, 4, create)
            self._pending.append((row, size))
        table.horizontalHeader().setSectionResizeMode(3, QHeaderView.ResizeMode.Stretch)
        layout.addWidget(table, 1)

        layout.addWidget(
            QLabel(
                f"<small>Creating a copy takes about <b>{format_duration(estimates.photo_copy_seconds(chunk) * stage_factor('photo_copy'))}</b> "
                "for these photos (all CPU cores). "
                "Lighter files speed up copying, feature extraction and undistortion and save disk; "
                "dense-cloud GPU time depends on the quality chosen, not on file size.</small>"
            )
        )
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Close, self)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)
        QTimer.singleShot(50, self._estimate_next)

    def _estimate_next(self) -> None:
        if not self._pending or not self.isVisible():
            return
        row, size = self._pending.pop(0)
        original = photo_sets.original_bytes(self._chunk)
        estimate = photo_sets.estimate_bytes(self._chunk, size)
        if estimate is not None:
            self._table.setItem(row, 1, _item(f"~{format_bytes(estimate)}", align_right=True))
            if original:
                self._table.setItem(
                    row, 2, _item(f"~{100 * (1 - estimate / original):.0f}%", align_right=True)
                )
        QTimer.singleShot(10, self._estimate_next)

    def _finish(self, kind: str, value: object) -> None:
        self.action = (kind, value)
        self.accept()
