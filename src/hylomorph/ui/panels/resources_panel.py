"""Side dock: what the work costs the computer.

Live (each second, only while the panel is on screen): processor and
memory, for the whole computer and for Hylomorph (with the processes it
started), and the NVIDIA GPU's load, memory, temperature and power (from
nvidia-smi), each with the last two minutes as a small graph.

On disk (measured in the background when the project changes or a stage
ends): what the project takes, by kind (photos, alignments, dense
clouds, models, textures…), split into what the current state uses and
earlier versions kept for undo; and the free space left.

In memory: the clouds and models this session holds.
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import threading
import time
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass, field
from itertools import pairwise
from pathlib import Path

from PySide6.QtCore import QPointF, QRectF, Qt, QTimer, Signal
from PySide6.QtGui import QColor, QPainter, QPainterPath, QPen
from PySide6.QtWidgets import (
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QPushButton,
    QScrollArea,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from hylomorph.ui.theme import COLORS

HISTORY = 120  # samples (seconds) in the graphs
GPU_EVERY_S = 2.0
#: A version folder made by the app: name_YYYYMMDD_HHMMSS.
VERSION = re.compile(r"_\d{8}_\d{6}$")


def format_bytes(count: float) -> str:
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if abs(count) < 1024 or unit == "TB":
            return f"{count:.0f} {unit}" if unit in ("B", "KB") else f"{count:.1f} {unit}"
        count /= 1024
    return f"{count:.1f} TB"


# ------------------------------------------------------------------ disk


#: Kind of each top-level folder of the project's data folder.
KINDS = {
    "photo_sets": "Photo copies",
    "images": "Photos staged for COLMAP",
    "dense": "Dense clouds",
    "depth_maps": "Dense clouds",
    "meshes": "Models",
    "textures": "Textures",
    "splats": "Gaussian splats",
    "maps": "DEM and orthomosaic",
    "masks": "Masks",
    "materials": "Materials and elements",
    "elements": "Materials and elements",
    "benchmarks": "Enhancement comparisons",
    "exports": "Exports",
    "panoramas": "Other products",
    "photometric": "Other products",
    "video": "Other products",
    "hdr": "Other products",
}
#: Kinds always counted as in use (listed in the project, or caches it needs).
ALWAYS_IN_USE = {"Photos (originals)", "Photo copies", "Photos staged for COLMAP", "Project files"}
ORDER = (
    "Photos (originals)",
    "Photo copies",
    "Photos staged for COLMAP",
    "Alignments",
    "Dense clouds",
    "Models",
    "Textures",
    "Gaussian splats",
    "DEM and orthomosaic",
    "Masks",
    "Materials and elements",
    "Enhancement comparisons",
    "Exports",
    "Other products",
    "Project files",
)


def kind_of(relative: Path) -> str:
    parts = relative.parts
    if not parts:
        return "Project files"
    if parts[0] == "sparse":
        return "Dense clouds" if any(p.startswith("dense") for p in parts[1:-1]) else "Alignments"
    return KINDS.get(
        parts[0],
        "Project files"
        if len(parts) == 1 or parts[0] in ("logs", "cache", "database", "cameras", "simulations")
        else "Other products",
    )


def _version_of(path: Path, root: Path) -> Path | None:
    """The nearest enclosing version folder (…_YYYYMMDD_HHMMSS) under root."""
    for parent in [path, *path.parents]:
        if parent == root or root not in parent.parents:
            break
        if VERSION.search(parent.name.split(".")[0]):
            return parent
    return None


def referenced_paths(project) -> list[Path]:
    """Every path the project's chunks name (their current state)."""
    found: list[Path] = []

    def visit(value) -> None:
        if isinstance(value, str) and ("/" in value or "\\" in value) and len(value) < 1024:
            found.append(Path(value))
        elif isinstance(value, Path):
            found.append(value)
        elif isinstance(value, dict):
            for v in value.values():
                visit(v)
        elif isinstance(value, (list, tuple)):
            for v in value:
                visit(v)
        elif hasattr(value, "__dict__") and not isinstance(value, type):
            for v in vars(value).values():
                visit(v)

    for chunk in (
        getattr(project, "chunks", {}).values()
        if isinstance(getattr(project, "chunks", None), dict)
        else getattr(project, "chunks", [])
    ):
        visit(chunk)
    return found


@dataclass
class DiskUsage:
    kinds: dict[str, list[int]] = field(default_factory=dict)  # kind: [in use, earlier]
    total: int = 0
    free: int | None = None
    root: str = ""
    seconds: float = 0.0

    def add(self, kind: str, size: int, in_use: bool) -> None:
        row = self.kinds.setdefault(kind, [0, 0])
        row[0 if in_use else 1] += size
        self.total += size


def measure_disk(
    data_dir: Path | None,
    photos: list[Path],
    referenced: list[Path],
    cancelled: Callable[[], bool] = lambda: False,
) -> DiskUsage:
    """What a project takes on disk, by kind, in use or earlier versions."""
    started = time.monotonic()
    usage = DiskUsage(root=str(data_dir or ""))
    for photo in photos:
        try:
            usage.add("Photos (originals)", photo.stat().st_size, True)
        except OSError:
            pass
    if data_dir is None or not data_dir.is_dir():
        return usage
    root = data_dir.resolve()
    ref_files: set[Path] = set()
    ref_dirs: list[Path] = []
    ref_versions: set[Path] = set()
    for p in referenced:
        try:
            r = p.resolve()
        except OSError:
            continue
        if root not in r.parents:
            continue
        version = _version_of(r, root)
        if version is not None:
            ref_versions.add(version)
        if r.is_dir():
            ref_dirs.append(r)
        else:
            ref_files.add(r)
    ref_dirs_t = tuple(str(d) + os.sep for d in ref_dirs)
    stack = [root]
    while stack:
        if cancelled():
            break
        folder = stack.pop()
        try:
            entries = list(os.scandir(folder))
        except OSError:
            continue
        for entry in entries:
            try:
                if entry.is_dir(follow_symlinks=False):
                    stack.append(Path(entry.path))
                    continue
                size = entry.stat(follow_symlinks=False).st_size
            except OSError:
                continue
            path = Path(entry.path)
            kind = kind_of(path.relative_to(root))
            in_use = kind in ALWAYS_IN_USE or path in ref_files or entry.path.startswith(ref_dirs_t)
            if not in_use:
                version = _version_of(path, root)
                in_use = version is not None and version in ref_versions
            usage.add(kind, size, in_use)
    try:
        usage.free = shutil.disk_usage(root).free
    except OSError:
        usage.free = None
    usage.seconds = time.monotonic() - started
    return usage


# ------------------------------------------------------------------ live


def _nvidia_smi() -> str | None:
    exe = shutil.which("nvidia-smi")
    if exe is None and os.path.exists("/usr/lib/wsl/lib/nvidia-smi"):
        exe = "/usr/lib/wsl/lib/nvidia-smi"
    return exe


@dataclass
class GpuSample:
    name: str
    load: float  # %
    used_mb: float
    total_mb: float
    temperature: float | None
    power_w: float | None


def read_gpu() -> GpuSample | None:
    exe = _nvidia_smi()
    if exe is None:
        return None
    try:
        out = (
            subprocess.run(
                [
                    exe,
                    "--query-gpu=name,utilization.gpu,memory.used,memory.total,temperature.gpu,power.draw",
                    "--format=csv,noheader,nounits",
                ],
                capture_output=True,
                timeout=4,
                check=False,
            )
            .stdout.decode("utf-8", "replace")
            .strip()
            .splitlines()
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if not out:
        return None
    fields = [f.strip() for f in out[0].split(",")]

    def num(text: str) -> float | None:
        try:
            return float(text)
        except ValueError:
            return None

    if len(fields) < 4:
        return None
    return GpuSample(
        fields[0],
        num(fields[1]) or 0.0,
        num(fields[2]) or 0.0,
        num(fields[3]) or 0.0,
        num(fields[4]) if len(fields) > 4 else None,
        num(fields[5]) if len(fields) > 5 else None,
    )


class Sparkline(QWidget):
    """The last samples of a 0–100 value as a filled line."""

    def __init__(self, colour: str, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.values: deque[float] = deque(maxlen=HISTORY)
        self.colour = QColor(colour)
        self.setMinimumSize(80, 26)

    def push(self, value: float) -> None:
        self.values.append(max(0.0, min(100.0, value)))
        self.update()

    def paintEvent(self, _event) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        rect = QRectF(self.rect()).adjusted(0.5, 0.5, -0.5, -0.5)
        painter.setPen(QPen(QColor(COLORS["border"]), 1))
        painter.drawRect(rect)
        if len(self.values) < 2:
            return
        step = rect.width() / (HISTORY - 1)
        x0 = rect.right() - step * (len(self.values) - 1)
        points = [
            QPointF(x0 + i * step, rect.bottom() - v / 100 * rect.height())
            for i, v in enumerate(self.values)
        ]
        path = QPainterPath(QPointF(points[0].x(), rect.bottom()))
        for p in points:
            path.lineTo(p)
        path.lineTo(QPointF(points[-1].x(), rect.bottom()))
        fill = QColor(self.colour)
        fill.setAlpha(60)
        painter.fillPath(path, fill)
        painter.setPen(QPen(self.colour, 1.4))
        for a, b in pairwise(points):
            painter.drawLine(a, b)


class ResourcesPanel(QWidget):
    """Computer load now, and what the project takes on disk and in memory."""

    disk_measured = Signal(object)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        import psutil

        self._psutil = psutil
        self._process = psutil.Process()
        self._children_seen: dict[int, object] = {}
        self._gpu: GpuSample | None = None
        self._gpu_thread: threading.Thread | None = None
        self._gpu_stop = threading.Event()
        self._disk_job = 0
        #: () -> (data folder, photo paths, referenced paths); set by the main window.
        self.project_source: Callable[[], tuple[Path | None, list[Path], list[Path]]] | None = None
        #: () -> [(what, bytes)] held in memory; set by the main window.
        self.memory_source: Callable[[], list[tuple[str, int]]] | None = None

        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        scroll = QScrollArea(self)
        scroll.setWidgetResizable(True)
        outer.addWidget(scroll)
        body = QWidget()
        scroll.setWidget(body)
        layout = QVBoxLayout(body)
        layout.setContentsMargins(8, 6, 8, 6)

        now = QGroupBox("Now", body)
        grid = QGridLayout(now)
        grid.setColumnStretch(1, 1)
        self.rows: dict[str, tuple[QLabel, Sparkline]] = {}
        for r, (key, title, colour) in enumerate(
            (
                ("cpu", "Processor", COLORS["accent"]),
                ("ram", "Memory", "#7FA7E0"),
                ("gpu", "GPU", "#76B947"),
                ("vram", "GPU memory", "#C9A227"),
            )
        ):
            name = QLabel(f"<b>{title}</b>")
            text = QLabel("…")
            text.setWordWrap(True)
            text.setStyleSheet(f"color: {COLORS['text_secondary']};")
            line = Sparkline(colour, now)
            line.setMinimumHeight(30)
            grid.addWidget(name, 3 * r, 0)
            grid.addWidget(text, 3 * r + 1, 0, 1, 2)
            grid.addWidget(line, 3 * r + 2, 0, 1, 2)
            self.rows[key] = (text, line)
        layout.addWidget(now)

        disk = QGroupBox("Project on disk", body)
        disk_layout = QVBoxLayout(disk)
        self.disk_summary = QLabel("Open a project to see what it takes.")
        self.disk_summary.setWordWrap(True)
        disk_layout.addWidget(self.disk_summary)
        self.disk_table = QTableWidget(0, 3, disk)
        self.disk_table.setHorizontalHeaderLabels(["", "In use", "Earlier versions"])
        header = self.disk_table.horizontalHeader()
        header.setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        header.setSectionResizeMode(1, QHeaderView.ResizeMode.ResizeToContents)
        header.setSectionResizeMode(2, QHeaderView.ResizeMode.ResizeToContents)
        self.disk_table.verticalHeader().setVisible(False)
        self.disk_table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.disk_table.setSelectionMode(QTableWidget.SelectionMode.NoSelection)
        disk_layout.addWidget(self.disk_table)
        buttons = QHBoxLayout()
        self.refresh_button = QPushButton("Measure Again", disk)
        self.refresh_button.clicked.connect(self.measure_disk)
        self.open_button = QPushButton("Open Folder", disk)
        self.open_button.clicked.connect(self._open_folder)
        buttons.addWidget(self.refresh_button)
        buttons.addWidget(self.open_button)
        buttons.addStretch(1)
        disk_layout.addLayout(buttons)
        layout.addWidget(disk)

        memory = QGroupBox("In memory", body)
        memory_layout = QVBoxLayout(memory)
        self.memory_label = QLabel("…")
        self.memory_label.setWordWrap(True)
        memory_layout.addWidget(self.memory_label)
        layout.addWidget(memory)
        layout.addStretch(1)

        self.disk_measured.connect(self._show_disk)
        self._timer = QTimer(self)
        self._timer.setInterval(1000)
        self._timer.timeout.connect(self.sample)
        self._last_disk: DiskUsage | None = None
        self._process.cpu_percent(None)
        psutil.cpu_percent(None)

    # -- visibility: work only while shown

    def showEvent(self, event) -> None:
        super().showEvent(event)
        self._timer.start()
        self._start_gpu()
        self.sample()
        if self._last_disk is None:
            self.measure_disk()

    def hideEvent(self, event) -> None:
        super().hideEvent(event)
        self._timer.stop()
        self._gpu_stop.set()

    def _start_gpu(self) -> None:
        if _nvidia_smi() is None or (self._gpu_thread is not None and self._gpu_thread.is_alive()):
            return
        self._gpu_stop = threading.Event()
        stop = self._gpu_stop

        def loop() -> None:
            while not stop.is_set():
                self._gpu = read_gpu()
                stop.wait(GPU_EVERY_S)

        self._gpu_thread = threading.Thread(target=loop, name="gpu-monitor", daemon=True)
        self._gpu_thread.start()

    # -- live

    def _family(self) -> list:
        """This process and every process it started (COLMAP, workers)."""
        try:
            children = self._process.children(recursive=True)
        except self._psutil.Error:
            children = []
        family = [self._process]
        for child in children:
            known = self._children_seen.get(child.pid)
            if known is None:
                child.cpu_percent(None)  # the first reading is a baseline
                self._children_seen[child.pid] = child
            else:
                family.append(known)
        alive = {c.pid for c in children}
        self._children_seen = {pid: p for pid, p in self._children_seen.items() if pid in alive}
        return family

    def sample(self) -> None:
        ps = self._psutil
        cores = ps.cpu_count() or 1
        system = ps.cpu_percent(None)
        mine = rss = 0.0
        for p in self._family():
            try:
                mine += p.cpu_percent(None)
                rss += p.memory_info().rss
            except ps.Error:
                continue
        mine /= cores
        text, line = self.rows["cpu"]
        text.setText(f"{system:.0f}% of {cores} threads · Hylomorph {mine:.0f}%")
        line.push(system)
        vm = ps.virtual_memory()
        text, line = self.rows["ram"]
        text.setText(
            f"{format_bytes(vm.total - vm.available)} of {format_bytes(vm.total)} · "
            f"Hylomorph {format_bytes(rss)}"
        )
        line.push(vm.percent)
        gpu = self._gpu
        if gpu is None:
            for key in ("gpu", "vram"):
                self.rows[key][0].setText(
                    "no NVIDIA GPU found (nvidia-smi)" if _nvidia_smi() is None else "…"
                )
        else:
            extra = "".join(
                f" · {v}"
                for v in (
                    f"{gpu.temperature:.0f} °C" if gpu.temperature is not None else "",
                    f"{gpu.power_w:.0f} W" if gpu.power_w is not None else "",
                )
                if v
            )
            text, line = self.rows["gpu"]
            text.setText(f"{gpu.load:.0f}% · {gpu.name}{extra}")
            line.push(gpu.load)
            text, line = self.rows["vram"]
            text.setText(
                f"{format_bytes(gpu.used_mb * 2**20)} of {format_bytes(gpu.total_mb * 2**20)}"
            )
            line.push(100 * gpu.used_mb / gpu.total_mb if gpu.total_mb else 0)
        self._show_memory()

    def _show_memory(self) -> None:
        items = self.memory_source() if self.memory_source is not None else []
        items = [(name, size) for name, size in items if size > 0]
        if not items:
            self.memory_label.setText("Nothing loaded.")
            return
        total = sum(size for _n, size in items)
        self.memory_label.setText(
            "<br>".join(f"{name}: <b>{format_bytes(size)}</b>" for name, size in items)
            + (f"<br><small>{format_bytes(total)} in all</small>" if len(items) > 1 else "")
        )

    # -- disk

    def measure_disk(self) -> None:
        """Measure the project's folders in the background."""
        if self.project_source is None:
            return
        data_dir, photos, referenced = self.project_source()
        self._disk_job += 1
        job = self._disk_job
        self.disk_summary.setText("Measuring…")

        def work() -> None:
            usage = measure_disk(
                data_dir, photos, referenced, cancelled=lambda: job != self._disk_job
            )
            if job == self._disk_job:
                self.disk_measured.emit(usage)

        threading.Thread(target=work, name="disk-usage", daemon=True).start()

    def project_changed(self) -> None:
        """A project opened or a stage finished: measure again if shown."""
        self._last_disk = None
        if self.isVisible():
            self.measure_disk()

    def _show_disk(self, usage: DiskUsage) -> None:
        self._last_disk = usage
        rows = [(k, usage.kinds[k]) for k in ORDER if k in usage.kinds and sum(usage.kinds[k]) > 0]
        rows += [(k, v) for k, v in usage.kinds.items() if k not in ORDER and sum(v) > 0]
        self.disk_table.setRowCount(len(rows) + 1)
        earlier_total = sum(v[1] for _k, v in rows)
        for r, (kind, (in_use, earlier)) in enumerate(rows):
            self.disk_table.setItem(r, 0, QTableWidgetItem(kind))
            for c, value in ((1, in_use), (2, earlier)):
                item = QTableWidgetItem(format_bytes(value) if value else "–")
                item.setTextAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
                if c == 2 and value > 0.2 * max(usage.total, 1):
                    item.setForeground(QColor(COLORS["warning"]))
                self.disk_table.setItem(r, c, item)
        last = len(rows)
        total = QTableWidgetItem("Total")
        font = total.font()
        font.setBold(True)
        total.setFont(font)
        self.disk_table.setItem(last, 0, total)
        for c, value in ((1, usage.total - earlier_total), (2, earlier_total)):
            item = QTableWidgetItem(format_bytes(value))
            item.setFont(font)
            item.setTextAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
            self.disk_table.setItem(last, c, item)
        height = self.disk_table.horizontalHeader().height() + 4
        height += sum(self.disk_table.rowHeight(r) for r in range(self.disk_table.rowCount()))
        self.disk_table.setFixedHeight(height)
        free = f" · {format_bytes(usage.free)} free on the drive" if usage.free is not None else ""
        note = ""
        if earlier_total > 0.2 * max(usage.total, 1):
            note = (
                f"<br><small>{format_bytes(earlier_total)} are earlier versions (kept so Edit &gt; Undo can "
                "go back to them).</small>"
            )
        self.disk_summary.setText(f"<b>{format_bytes(usage.total)}</b> in all{free}{note}")

    def _open_folder(self) -> None:
        if self.project_source is None:
            return
        data_dir, _photos, _ref = self.project_source()
        if data_dir is not None and data_dir.is_dir():
            from PySide6.QtCore import QUrl
            from PySide6.QtGui import QDesktopServices

            QDesktopServices.openUrl(QUrl.fromLocalFile(str(data_dir)))
