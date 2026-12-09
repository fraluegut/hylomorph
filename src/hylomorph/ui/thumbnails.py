"""Photo thumbnails, shared by the Photos panel and the camera frustums.

Decoding a 20 MP JPEG just to show 100 px took ~60-90 ms per photo, and
both the panel and the viewport did it on every refresh — opening a
150-photo project spent ~36 s there. Now:

- JPEGs are decoded with Pillow's draft mode (the decoder scales by
  1/2-1/8 in the DCT, ~10x faster than a full decode);
- each thumbnail is decoded once and kept in memory;
- and saved to a disk cache (~/.cache/hylomorph/thumbnails), keyed by
  path, size and modification time, so reopening a project is instant.

`prefetch` fills the cache from worker threads (used while a project
opens, behind a progress bar). Only numpy arrays cross threads; Qt
objects are made on the GUI thread.
"""

from __future__ import annotations

import hashlib
import os
import threading
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

THUMB_PX = 256

_memory: dict[str, np.ndarray] = {}
_lock = threading.Lock()


def _cache_dir() -> Path:
    base = Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache")
    return base / "hylomorph" / "thumbnails"


def _key(path: Path) -> str | None:
    try:
        stat = path.stat()
    except OSError:
        return None
    raw = f"{path.resolve()}|{stat.st_size}|{stat.st_mtime_ns}|{THUMB_PX}"
    return hashlib.sha1(raw.encode("utf-8")).hexdigest()


def _decode(path: Path) -> np.ndarray | None:
    from PIL import Image, ImageOps

    try:
        with Image.open(path) as image:
            image.draft("RGB", (THUMB_PX, THUMB_PX))  # JPEG: scale while decoding
            image = ImageOps.exif_transpose(image)
            image = image.convert("RGB")
            image.thumbnail((THUMB_PX, THUMB_PX), Image.Resampling.BILINEAR)
            return np.asarray(image, dtype=np.uint8).copy()
    except Exception:  # noqa: BLE001 — unreadable photo: no thumbnail, never a crash
        return None


def thumbnail(path: Path) -> np.ndarray | None:
    """(h, w, 3) uint8 RGB, longest side THUMB_PX. Thread-safe."""
    text = str(path)
    with _lock:
        cached = _memory.get(text)
    if cached is not None:
        return cached
    key = _key(path)
    if key is None:
        return None
    disk = _cache_dir() / key[:2] / f"{key}.npy"
    data = None
    if disk.is_file():
        try:
            data = np.load(disk)
        except (OSError, ValueError):
            data = None
    if data is None:
        data = _decode(path)
        if data is None:
            return None
        try:
            disk.parent.mkdir(parents=True, exist_ok=True)
            tmp = disk.with_name(f"{disk.stem}.{threading.get_ident()}.tmp.npy")
            np.save(tmp, data)
            tmp.replace(disk)
        except OSError:
            pass
    with _lock:
        _memory[text] = data
    return data


def on_disk(path: Path) -> bool:
    """Already decoded on an earlier run (cheap to load)."""
    key = _key(path)
    return key is not None and (_cache_dir() / key[:2] / f"{key}.npy").is_file()


def is_cached(path: Path) -> bool:
    with _lock:
        return str(path) in _memory


def prefetch(
    paths: list[Path],
    progress: Callable[[str], None] | None = None,
    cancel: Callable[[], bool] | None = None,
) -> None:
    todo = [p for p in paths if not is_cached(p)]
    if not todo:
        return
    started = time.monotonic()
    with ThreadPoolExecutor() as pool:
        for i, _ in enumerate(pool.map(thumbnail, todo), start=1):
            if cancel is not None and cancel():
                break
            if progress is not None and (i % 4 == 0 or i == len(todo)):
                elapsed = time.monotonic() - started
                eta = f", ~{elapsed / i * (len(todo) - i):.0f}s remaining" if i < len(todo) else ""
                progress(
                    f"Loading photo previews: {i}/{len(todo)} photos ({elapsed:.0f}s elapsed{eta})…"
                )


# ------------------------------------------------------------ background

from PySide6.QtCore import QObject, Signal


class ThumbnailLoader(QObject):
    """Decodes missing thumbnails on a background thread and announces
    when they are ready, so no refresh ever blocks on photo decoding."""

    ready = Signal()

    def __init__(self) -> None:
        super().__init__()
        self._pending: set[str] = set()
        self._lock = threading.Lock()
        self._running = False

    def request(self, paths: list[Path]) -> None:
        missing = [p for p in paths if not is_cached(p)]
        if not missing:
            return
        with self._lock:
            self._pending.update(str(p) for p in missing)
            if self._running:
                return
            self._running = True
        threading.Thread(target=self._run, name="thumbnails", daemon=True).start()

    def _run(self) -> None:
        while True:
            with self._lock:
                batch = [Path(p) for p in self._pending]
                self._pending.clear()
                if not batch:
                    self._running = False
                    return
            prefetch(batch)
            self.ready.emit()


loader = ThumbnailLoader()
