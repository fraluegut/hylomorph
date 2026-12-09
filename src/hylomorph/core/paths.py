"""Filesystem helpers for running under WSL (Linux inside Windows).

Under WSL the Windows drives appear as /mnt/c, /mnt/d, … on a 9P/drvfs
mount that is many times slower to read than the Linux disk. These
helpers detect that, and translate Windows paths (C:\\Users\\…) coming
from native Windows dialogs into the Linux paths the app can open.
"""

from __future__ import annotations

import functools
import os
import re
import shutil
from pathlib import Path, PureWindowsPath

#: Filesystem types of Windows drives mounted inside WSL.
SLOW_FS_TYPES = {"9p", "drvfs", "v9fs"}

_DRIVE_RE = re.compile(r"^([A-Za-z]):[\\/]?(.*)$", re.DOTALL)
_WSL_UNC_RE = re.compile(r"^\\\\(?:wsl\$|wsl\.localhost)\\[^\\]+(\\.*)?$", re.IGNORECASE)


@functools.cache
def is_wsl() -> bool:
    if os.environ.get("WSL_DISTRO_NAME"):
        return True
    try:
        return "microsoft" in Path("/proc/version").read_text(encoding="utf-8").lower()
    except OSError:
        return False


@functools.cache
def _mounts() -> tuple[tuple[str, str], ...]:
    """(mount point, fs type), longest mount point first."""
    try:
        lines = Path("/proc/mounts").read_text(encoding="utf-8").splitlines()
    except OSError:
        return ()
    entries = []
    for line in lines:
        parts = line.split()
        if len(parts) >= 3:
            entries.append((parts[1].replace("\\040", " "), parts[2]))
    return tuple(sorted(entries, key=lambda e: len(e[0]), reverse=True))


def is_slow_mount(path: Path) -> bool:
    """True if `path` lives on a Windows drive mounted into WSL."""
    text = str(path)
    for mount_point, fs_type in _mounts():
        if text == mount_point or text.startswith(mount_point.rstrip("/") + "/"):
            return fs_type in SLOW_FS_TYPES
    return False


@functools.cache
def drive_mount_root() -> str:
    """Where WSL mounts Windows drives (/mnt by default; /etc/wsl.conf can change it)."""
    for mount_point, fs_type in _mounts():
        if fs_type in SLOW_FS_TYPES and re.fullmatch(r".*/[a-z]", mount_point):
            return mount_point.rsplit("/", 1)[0] or "/"
    return "/mnt"


def windows_to_wsl(path: str) -> Path:
    """C:\\Users\\Ana\\Fotos\\a.jpg -> /mnt/c/Users/Ana/Fotos/a.jpg;
    \\\\wsl.localhost\\Ubuntu\\home\\ana -> /home/ana. Linux paths pass through."""
    path = path.strip().strip('"')
    unc = _WSL_UNC_RE.match(path)
    if unc:
        rest = unc.group(1) or "\\"
        return Path(rest.replace("\\", "/"))
    drive = _DRIVE_RE.match(path)
    if drive:
        letter, rest = drive.group(1).lower(), drive.group(2)
        parts = PureWindowsPath(rest).parts if rest else ()
        return Path(drive_mount_root(), letter, *parts)
    return Path(path)


def wsl_to_windows(path: Path) -> str | None:
    """/mnt/c/Users/x -> C:\\Users\\x; None for paths not on a Windows drive."""
    root = drive_mount_root().rstrip("/")
    match = re.match(rf"^{re.escape(root)}/([a-z])(/.*)?$", str(path))
    if not match:
        return None
    rest = (match.group(2) or "/").replace("/", "\\")
    return f"{match.group(1).upper()}:{rest}"


def link_or_copy(target: Path, source: Path) -> str:
    """Put `source` at `target` the cheapest way the system allows: a
    symbolic link; else (Windows without Developer Mode or administrator
    rights refuses those) a hard link, on the same drive; else a copy.
    Returns which: "symlink", "hardlink" or "copy"."""
    try:
        target.symlink_to(source)
        return "symlink"
    except OSError:
        pass
    try:
        os.link(source, target)
        return "hardlink"
    except OSError:
        shutil.copyfile(source, target)
        return "copy"
