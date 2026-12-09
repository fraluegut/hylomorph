"""Capture what native libraries (COLMAP, Open3D) print, line by line.

COLMAP logs through glog straight to the process's stderr file
descriptor and Open3D prints to stdout — neither goes through Python's
`sys.stderr`, so the only way to show it in the app is to redirect file
descriptors 1 and 2 to a pipe while a stage runs. Everything is still
echoed to the original terminal.

Some COLMAP lines carry real progress (photo i of n); `progress_hint`
turns those into "…: i/n photos" messages for the progress dialog.
"""

from __future__ import annotations

import os
import re
import sys
import threading
import time
from collections.abc import Callable
from typing import Self

#: glog prefix: I20261203 11:22:18.681730 140622514083520 patch_match.cc:210] message
_GLOG_RE = re.compile(r"^([IWEF])\d{8} (\d\d:\d\d:\d\d)\.\d+\s+\d+\s+([\w.]+):\d+\]\s?(.*)$")
_LEVELS = {"I": "INFO", "W": "WARNING", "E": "ERROR", "F": "ERROR"}

_PROGRESS_PATTERNS: list[
    tuple[re.Pattern[str], Callable[[re.Match[str]], tuple[str, int, int]]]
] = [
    (
        re.compile(r"Processed file \[(\d+)/(\d+)\]"),
        lambda m: ("Extracting features", int(m[1]), int(m[2])),
    ),
    (
        re.compile(r"Processing block \[(\d+)/(\d+), (\d+)/(\d+)\]"),
        lambda m: (
            "Matching (exhaustive)",
            (int(m[1]) - 1) * int(m[4]) + int(m[3]),
            int(m[2]) * int(m[4]),
        ),
    ),
    (re.compile(r"Processing block \[(\d+)/(\d+)\]"), lambda m: ("Matching", int(m[1]), int(m[2]))),
    (
        re.compile(r"Undistorting image \[(\d+)/(\d+)\]"),
        lambda m: ("Undistorting", int(m[1]), int(m[2])),
    ),
    (
        re.compile(r"Processing view (\d+) / (\d+)"),
        lambda m: ("Patch-match stereo", int(m[1]), int(m[2])),
    ),
    (
        re.compile(r"Fusing image \[(\d+)/(\d+)\]"),
        lambda m: ("Fusing depth maps", int(m[1]), int(m[2])),
    ),
]
_REGISTER_RE = re.compile(r"Registering image #\d+ \(num_reg_frames=(\d+)\)")


class _ProgressTranslator:
    def __init__(self) -> None:
        self.photo_total = 0
        self.started: dict[str, float] = {}

    def __call__(self, message: str) -> str | None:
        for pattern, convert in _PROGRESS_PATTERNS:
            match = pattern.search(message)
            if match:
                label, done, total = convert(match)
                if label in ("Extracting features", "Undistorting"):
                    self.photo_total = max(self.photo_total, total)
                unit = "blocks" if label.startswith("Matching") else "photos"
                return self._with_time(label, done, total, unit)
        match = _REGISTER_RE.search(message)
        if match:
            done = int(match[1])
            if self.photo_total:
                return self._with_time(
                    "Structure-from-Motion", done, self.photo_total, "photos registered"
                )
            return f"Structure-from-Motion: {done} photos registered…"
        return None

    def _with_time(self, label: str, done: int, total: int, unit: str) -> str:
        now = time.monotonic()
        start = self.started.setdefault(label, now)
        elapsed = now - start
        eta = (
            f", ~{elapsed / done * (total - done):.0f}s remaining"
            if 1 < done < total and elapsed > 0
            else ""
        )
        return f"{label}: {done}/{total} {unit} ({elapsed:.0f}s elapsed{eta})…"


def format_native_line(line: str) -> str:
    """Strip glog's thread id / source-line clutter: '11:22:18  COLMAP   patch_match.cc: …'."""
    match = _GLOG_RE.match(line)
    if match:
        level, clock, source, message = match.groups()
        tag = "COLMAP" if level == "I" else _LEVELS[level]
        return f"{clock}  {tag:<7}  {source}: {message}"
    return f"{time.strftime('%H:%M:%S')}  NATIVE   {line}"


class NativeOutputCapture:
    """Context manager: while active, every line written to fd 1/2 by
    any code in this process is passed to `on_line` (raw text) and
    `on_progress` (when it carries progress), and echoed to the terminal."""

    def __init__(
        self, on_line: Callable[[str], None], on_progress: Callable[[str], None] | None = None
    ) -> None:
        self._on_line = on_line
        self._on_progress = on_progress
        self._translate = _ProgressTranslator()
        self._saved: dict[int, int] = {}
        self._reader: threading.Thread | None = None
        self._read_fd = -1

    def __enter__(self) -> Self:
        for stream in (sys.stdout, sys.stderr):
            try:
                stream.flush()
            except (AttributeError, ValueError, OSError):
                pass
        try:
            self._saved = {fd: os.dup(fd) for fd in (1, 2)}
        except OSError:
            self._saved = {}
            return self  # no usable fds (e.g. pythonw): capture nothing
        self._read_fd, write_fd = os.pipe()
        os.dup2(write_fd, 1)
        os.dup2(write_fd, 2)
        os.close(write_fd)
        self._reader = threading.Thread(target=self._read, name="native-log", daemon=True)
        self._reader.start()
        return self

    def __exit__(self, *exc) -> None:
        if not self._saved:
            return
        for stream in (sys.stdout, sys.stderr):
            try:
                stream.flush()
            except (AttributeError, ValueError, OSError):
                pass
        # Restoring both fds drops the last references to the pipe's write
        # end, so the reader sees end-of-file and finishes.
        os.dup2(self._saved[1], 1)
        os.dup2(self._saved[2], 2)
        if self._reader is not None:
            self._reader.join(timeout=5)
        for fd in self._saved.values():
            os.close(fd)
        self._saved = {}

    def _read(self) -> None:
        echo_fd = self._saved[2]
        pending = b""
        with os.fdopen(self._read_fd, "rb", buffering=0) as pipe:
            while True:
                chunk = pipe.read(65536)
                if not chunk:
                    break
                try:
                    os.write(echo_fd, chunk)
                except OSError:
                    pass
                pending += chunk
                *lines, pending = re.split(rb"\r\n|\n|\r", pending)
                for raw in lines:
                    self._dispatch(raw)
        if pending:
            self._dispatch(pending)

    def _dispatch(self, raw: bytes) -> None:
        text = raw.decode("utf-8", "replace").rstrip()
        if not text.strip():
            return
        try:
            self._on_line(format_native_line(text))
            if self._on_progress is not None:
                hint = self._translate(text)
                if hint:
                    self._on_progress(hint)
        except Exception:  # noqa: BLE001, S110 — a display callback must never kill the reader
            pass
