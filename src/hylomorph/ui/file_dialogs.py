"""Photo / folder pickers that work well under WSL.

Run inside WSL, a Qt file dialog shows the Linux filesystem, where the
user's Windows photos are buried under /mnt/c/Users/…. So under WSL the
real Windows Explorer dialog is opened through powershell.exe (WSL can
run Windows programs) and the chosen Windows paths are translated to
/mnt/… paths. If that fails, the Qt dialog is used, with the Windows
drives and the user's Pictures/Desktop/Downloads folders in its sidebar.
Outside WSL these are plain Qt dialogs.
"""

from __future__ import annotations

import base64
import functools
import logging
import shutil
import subprocess
from pathlib import Path

from PySide6.QtCore import QEventLoop, QProcess, QSettings, QUrl
from PySide6.QtWidgets import QFileDialog, QWidget

from hylomorph.core.paths import drive_mount_root, is_wsl, windows_to_wsl, wsl_to_windows
from hylomorph.reconstruction.video import VIDEO_SUFFIXES

logger = logging.getLogger(__name__)

IMAGE_PATTERNS = ("*.jpg", "*.jpeg", "*.png", "*.tif", "*.tiff", "*.bmp", "*.webp")
#: Add Photos takes videos too (their keyframes become photos).
PHOTO_AND_VIDEO_PATTERNS = IMAGE_PATTERNS + tuple(f"*{x}" for x in sorted(VIDEO_SUFFIXES))
_SETTINGS_KEY = "dialogs/last_photo_dir"


def _settings() -> QSettings:
    return QSettings("Hylomorph", "Hylomorph Studio")


def _last_dir() -> str:
    return str(_settings().value(_SETTINGS_KEY, "", type=str))


def _remember_dir(path: Path) -> None:
    _settings().setValue(_SETTINGS_KEY, str(path))


# --------------------------------------------------------------- Windows


@functools.cache
def _powershell() -> str | None:
    if not is_wsl():
        return None
    found = shutil.which("powershell.exe")
    if found:
        return found
    fallback = Path(drive_mount_root(), "c/Windows/System32/WindowsPowerShell/v1.0/powershell.exe")
    return str(fallback) if fallback.exists() else None


def _ps_quote(text: str) -> str:
    return "'" + text.replace("'", "''") + "'"


_picker_open = False


def _run_powershell(script: str) -> list[str] | None:
    """Run a PowerShell script on the Windows side and return its output
    lines, or None if PowerShell could not run. Waits in a local event
    loop so the app keeps repainting while the Windows dialog is open.

    The script's dialog is shown with `$owner`: an invisible top-most
    window where the mouse is (the user has just clicked in the app), so
    the dialog opens in front, on the app's screen. (The app's own WSLg
    window is not used as owner: Windows would disable it while the
    dialog is open, and leave it disabled if PowerShell were killed.)
    """
    global _picker_open
    exe = _powershell()
    if exe is None:
        return None
    if _picker_open:
        # one Windows dialog at a time: a second click while the first is
        # open (perhaps behind another window) would only stack another
        logger.info("A Windows file dialog is already open")
        return []
    _picker_open = True
    try:
        return _run_powershell_dialog(exe, script)
    finally:
        _picker_open = False


def _run_powershell_dialog(exe: str, script: str) -> list[str] | None:
    prelude = (
        "$ProgressPreference = 'SilentlyContinue'\n"
        "[Console]::OutputEncoding = [System.Text.Encoding]::UTF8\n"
        "Add-Type -AssemblyName System.Windows.Forms,System.Drawing\n"
        "[System.Windows.Forms.Application]::EnableVisualStyles()\n"
        "$owner = New-Object System.Windows.Forms.Form -Property @{TopMost=$true; ShowInTaskbar=$false; "
        "FormBorderStyle='None'; Opacity=0; StartPosition='Manual'; "
        "Size=(New-Object System.Drawing.Size 1,1); Location=[System.Windows.Forms.Cursor]::Position}\n"
        "$owner.Show()\n"
        # Windows refuses the foreground to a process started from WSL, so
        # the dialog opened behind the other windows. A synthetic Alt press
        # lifts that lock for the SetForegroundWindow that follows.
        "Add-Type -Name Foreground -Namespace Hylomorph -MemberDefinition "
        '\'[DllImport("user32.dll")] public static extern bool SetForegroundWindow(IntPtr h); '
        '[DllImport("user32.dll")] public static extern void keybd_event(byte k, byte s, uint f, UIntPtr e);\'\n'
        "[Hylomorph.Foreground]::keybd_event(0x12, 0, 0, [UIntPtr]::Zero)\n"
        "[Hylomorph.Foreground]::keybd_event(0x12, 0, 2, [UIntPtr]::Zero)\n"
        "[void][Hylomorph.Foreground]::SetForegroundWindow($owner.Handle)\n"
        "$owner.Activate()\n"
    )
    encoded = base64.b64encode((prelude + script).encode("utf-16-le")).decode("ascii")

    process = QProcess()
    loop = QEventLoop()
    process.finished.connect(loop.quit)
    process.errorOccurred.connect(lambda _err: loop.quit())
    # Windows programs started from WSL must have a Windows-reachable cwd.
    process.setWorkingDirectory(str(Path(drive_mount_root(), "c")))
    process.start(exe, ["-NoProfile", "-NonInteractive", "-STA", "-EncodedCommand", encoded])
    if not process.waitForStarted(5000):
        logger.warning("Could not start powershell.exe for the Windows file dialog")
        return None
    loop.exec()
    if process.state() != QProcess.ProcessState.NotRunning:
        # the app is quitting: do not leave the Windows dialog behind
        process.kill()
        process.waitForFinished(2000)
        return None
    if process.exitStatus() != QProcess.ExitStatus.NormalExit or process.exitCode() != 0:
        error = bytes(process.readAllStandardError().data()).decode("utf-8", "replace").strip()
        logger.warning("Windows file dialog failed: %s", error[:300])
        return None
    output = bytes(process.readAllStandardOutput().data()).decode("utf-8-sig", "replace")
    return [line.strip() for line in output.splitlines() if line.strip()]


def _windows_initial_dir() -> str:
    last = _last_dir()
    if last:
        win = wsl_to_windows(Path(last))
        if win:
            return win
    return ""


def _windows_pick_files(
    title: str, label: str, patterns: tuple[str, ...], multiple: bool
) -> list[Path] | None:
    joined = ";".join(patterns)
    initial = _windows_initial_dir()
    script = (
        "$d = New-Object System.Windows.Forms.OpenFileDialog\n"
        f"$d.Title = {_ps_quote(title)}\n"
        f"$d.Multiselect = ${'true' if multiple else 'false'}\n"
        f"$d.Filter = {_ps_quote(f'{label} ({joined})|{joined}|All files (*.*)|*.*')}\n"
        + (f"$d.InitialDirectory = {_ps_quote(initial)}\n" if initial else "")
        + "if ($d.ShowDialog($owner) -eq [System.Windows.Forms.DialogResult]::OK) { $d.FileNames }\n"
    )
    lines = _run_powershell(script)
    if lines is None:
        return None
    return [windows_to_wsl(line) for line in lines]


def _windows_pick_photos(title: str) -> list[Path] | None:
    return _windows_pick_files(title, "Photos and videos", PHOTO_AND_VIDEO_PATTERNS, True)


def _windows_pick_folder(title: str) -> list[Path] | None:
    initial = _windows_initial_dir()
    script = (
        "$d = New-Object System.Windows.Forms.FolderBrowserDialog\n"
        f"$d.Description = {_ps_quote(title)}\n"
        "$d.ShowNewFolderButton = $false\n"
        + (f"$d.SelectedPath = {_ps_quote(initial)}\n" if initial else "")
        + "if ($d.ShowDialog($owner) -eq [System.Windows.Forms.DialogResult]::OK) { $d.SelectedPath }\n"
    )
    lines = _run_powershell(script)
    if lines is None:
        return None
    return [windows_to_wsl(line) for line in lines[:1]]


@functools.cache
def _windows_user_profile() -> Path | None:
    exe = shutil.which("cmd.exe") or str(Path(drive_mount_root(), "c/Windows/System32/cmd.exe"))
    try:
        out = (
            subprocess.run(
                [exe, "/d", "/c", "echo %USERPROFILE%"],
                capture_output=True,
                timeout=5,
                cwd=str(Path(drive_mount_root(), "c")),
                check=False,
            )
            .stdout.decode("utf-8", "replace")
            .strip()
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if not out or "%" in out:
        return None
    path = windows_to_wsl(out)
    return path if path.is_dir() else None


def _windows_sidebar_urls() -> list[QUrl]:
    urls = [QUrl.fromLocalFile(str(Path.home()))]
    profile = _windows_user_profile()
    if profile is not None:
        for sub in ("Pictures", "Desktop", "Downloads", "Documents", "OneDrive"):
            if (profile / sub).is_dir():
                urls.append(QUrl.fromLocalFile(str(profile / sub)))
    root = Path(drive_mount_root())
    if root.is_dir():
        urls += [
            QUrl.fromLocalFile(str(d))
            for d in sorted(root.iterdir())
            if len(d.name) == 1 and d.is_dir()
        ]
    return urls


# ----------------------------------------------------------------- Qt


def _qt_dialog(
    parent: QWidget | None,
    title: str,
    folder: bool,
    label: str = "Images",
    patterns: tuple[str, ...] | None = None,
    multiple: bool = True,
) -> list[Path] | None:
    dialog = QFileDialog(parent, title, _last_dir())
    if folder:
        dialog.setFileMode(QFileDialog.FileMode.Directory)
        dialog.setOption(QFileDialog.Option.ShowDirsOnly, True)
    else:
        dialog.setFileMode(
            QFileDialog.FileMode.ExistingFiles if multiple else QFileDialog.FileMode.ExistingFile
        )
        dialog.setNameFilters(
            [f"{label} ({' '.join(patterns or IMAGE_PATTERNS)})", "All files (*)"]
        )
    if is_wsl():
        # The Qt-drawn dialog (not the platform one) is the only kind that
        # takes custom sidebar entries; put the Windows folders there.
        dialog.setOption(QFileDialog.Option.DontUseNativeDialog, True)
        dialog.setSidebarUrls(_windows_sidebar_urls())
    if not dialog.exec():
        return None
    return [Path(p) for p in dialog.selectedFiles()]


# ------------------------------------------------------------------ API


def pick_photos(parent: QWidget | None, title: str = "Add Photos") -> list[Path]:
    """Ask for photo (or video) files; [] if cancelled."""
    paths = _windows_pick_photos(title) if _powershell() else None
    if paths is None:
        paths = _qt_dialog(
            parent,
            title,
            folder=False,
            label="Photos and videos",
            patterns=PHOTO_AND_VIDEO_PATTERNS,
        )
    if paths:
        _remember_dir(paths[0].parent)
    return paths or []


def pick_file(
    parent: QWidget | None, title: str, label: str, patterns: tuple[str, ...]
) -> Path | None:
    """Ask for one file of the given kind ("*.csv", …); None if cancelled."""
    paths = _windows_pick_files(title, label, patterns, False) if _powershell() else None
    if paths is None:
        paths = _qt_dialog(
            parent, title, folder=False, label=label, patterns=patterns, multiple=False
        )
    if not paths:
        return None
    _remember_dir(paths[0].parent)
    return paths[0]


def pick_folder(parent: QWidget | None, title: str = "Add Folder") -> Path | None:
    """Ask for a folder; None if cancelled."""
    paths = _windows_pick_folder(title) if _powershell() else None
    if paths is None:
        paths = _qt_dialog(parent, title, folder=True)
    if not paths:
        return None
    _remember_dir(paths[0])
    return paths[0]
