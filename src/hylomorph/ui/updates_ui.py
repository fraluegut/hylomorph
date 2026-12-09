"""Looking for a newer version from the window, and installing it.

At start (if the user said yes at the first start) the check runs in the
background and says nothing unless there is a newer version, not skipped.
Help > Check for Updates… asks the same and always answers.

Installing, when the application was started by the launcher (it says
where it is in HYLOMORPH_LAUNCHER):
- Windows: the release's Hylomorph-Setup-<version>.exe is downloaded and
  run quietly once the window has closed; it replaces the launcher and
  opens Hylomorph again, and the launcher installs the new version (from
  uv's cache, so only what changed is downloaded).
- Linux: the release's launcher replaces the one that started us, and the
  application restarts through it.
Run from the source, it only opens the release page.
"""

from __future__ import annotations

import logging
import subprocess
import sys
import tempfile
import threading
from pathlib import Path

from PySide6.QtCore import QObject, QProcess, QSettings, Qt, QUrl, Signal
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import QApplication, QLabel, QMessageBox, QProgressDialog, QWidget

from hylomorph import __version__, updates
from hylomorph.ui.i18n import tr

logger = logging.getLogger(__name__)
SKIPPED = "updates/skipped_version"


def _settings() -> QSettings:
    return QSettings("Hylomorph", "Hylomorph Studio")


class _Signals(QObject):
    checked = Signal(object, str)  # Release or None, error text
    progress = Signal(int, int)
    downloaded = Signal(str, str)  # path, error text


class UpdateChecker(QObject):
    """One per main window: check(quiet) looks for a newer version."""

    def __init__(self, window: QWidget) -> None:
        super().__init__(window)
        self.window = window
        self.signals = _Signals(self)
        self.signals.checked.connect(self._checked)
        self._quiet = True
        self._busy = False

    # -- checking -----------------------------------------------------------

    def check(self, quiet: bool) -> None:
        if self._busy:
            return
        self._busy, self._quiet = True, quiet

        def work():
            try:
                release, error = updates.newest_release(__version__), ""
            except Exception as e:  # noqa: BLE001  no network, GitHub refusing, rate limit
                release, error = None, str(e) or type(e).__name__
            self.signals.checked.emit(release, error)

        threading.Thread(target=work, name="update-check", daemon=True).start()

    def _checked(self, release, error: str) -> None:
        self._busy = False
        if error:
            logger.info("Update check failed: %s", error)
            if not self._quiet:
                QMessageBox.warning(
                    self.window,
                    tr("Updates"),
                    tr("Could not check for updates: {error}").format(error=error),
                )
            return
        newer = release is not None and updates.is_newer(release.version, __version__)
        if not newer:
            logger.info("Up to date (%s)", __version__)
            if not self._quiet:
                QMessageBox.information(
                    self.window,
                    tr("Updates"),
                    tr("You have the latest version ({current}).").format(current=__version__),
                )
            return
        if self._quiet and _settings().value(SKIPPED, "") == release.version:
            logger.info("Version %s available, skipped", release.version)
            return
        self._offer(release)

    def _offer(self, release: updates.Release) -> None:
        box = QMessageBox(self.window)
        box.setWindowTitle(tr("Updates"))
        box.setIcon(QMessageBox.Icon.Information)
        box.setText(
            tr("Hylomorph Studio {version} is available (you have {current}).").format(
                version=release.version, current=__version__
            )
        )
        if release.notes.strip():
            box.setDetailedText(release.notes.strip())
        box.setTextFormat(Qt.TextFormat.RichText)
        box.setInformativeText(f'<a href="{release.page}">{tr("What's new")}</a>')
        for label in box.findChildren(QLabel):
            label.setOpenExternalLinks(True)
        update = box.addButton(tr("Update now"), QMessageBox.ButtonRole.AcceptRole)
        skip = (
            box.addButton(tr("Skip this version"), QMessageBox.ButtonRole.DestructiveRole)
            if self._quiet
            else None
        )
        box.addButton(tr("Not now"), QMessageBox.ButtonRole.RejectRole)
        box.setDefaultButton(update)
        box.exec()
        clicked = box.clickedButton()
        if clicked is update:
            self.install(release)
        elif skip is not None and clicked is skip:
            _settings().setValue(SKIPPED, release.version)

    # -- installing ---------------------------------------------------------

    def install(self, release: updates.Release) -> None:
        launcher = updates.launcher_path()
        asset = release.installer()
        if launcher is None or asset is None:
            QMessageBox.information(
                self.window,
                tr("Updates"),
                tr(
                    "This copy runs from the source code, not from the installer: update it with git pull. "
                    "The release page opens in the browser."
                ),
            )
            QDesktopServices.openUrl(QUrl(release.page))
            return
        name, url = asset
        if sys.platform == "win32":
            target = Path(tempfile.gettempdir()) / name
        else:
            target = launcher.with_name(launcher.name + ".new")
        path = self._download(url, target, name)
        if path is None:
            return
        if sys.platform == "win32":
            QMessageBox.information(
                self.window,
                tr("Updates"),
                tr(
                    "Hylomorph will close to install the new version and open again when it is done."
                ),
            )
            if self._close_window():
                # /SILENT: progress only; the setup opens Hylomorph again at its end
                subprocess.Popen(
                    [str(path), "/SILENT", "/SUPPRESSMSGBOXES", "/NORESTART"],
                    creationflags=getattr(subprocess, "DETACHED_PROCESS", 0),
                    close_fds=True,
                )
                QApplication.quit()
            return
        try:
            updates.replace_launcher(path, launcher)
        except OSError as e:
            QMessageBox.warning(
                self.window, tr("Updates"), tr("The download failed: {error}").format(error=e)
            )
            return
        QMessageBox.information(
            self.window,
            tr("Updates"),
            tr(
                "Installed. Hylomorph will restart now to finish the update (the first start after an update "
                "takes a minute)."
            ),
        )
        if self._close_window():
            QProcess.startDetached(str(launcher), [])
            QApplication.quit()

    def _close_window(self) -> bool:
        """Close the window as the user would (it asks to save the
        project); False if they cancelled."""
        return bool(self.window.close())

    def _download(self, url: str, target: Path, name: str) -> Path | None:
        dialog = QProgressDialog(
            tr("Downloading {name}…").format(name=name), tr("Cancel"), 0, 0, self.window
        )
        dialog.setWindowTitle(tr("Updates"))
        dialog.setWindowModality(Qt.WindowModality.WindowModal)
        dialog.setMinimumDuration(0)
        dialog.setAutoClose(False)
        dialog.setAutoReset(False)
        cancelled = threading.Event()

        def cancel() -> None:
            cancelled.set()
            dialog.done(0)

        dialog.canceled.connect(cancel)
        result: dict[str, str] = {}

        def progress(done: int, total: int) -> None:
            if total:
                dialog.setMaximum(1000)
                dialog.setValue(int(1000 * done / total))

        def finished(path: str, error: str) -> None:
            result.update(path=path, error=error)
            dialog.done(0)

        signals = _Signals(self)
        signals.progress.connect(progress)
        signals.downloaded.connect(finished)

        def work():
            try:
                updates.download(
                    url,
                    target,
                    lambda d, t: (signals.progress.emit(d, t), not cancelled.is_set())[1],
                )
                signals.downloaded.emit(str(target), "")
            except Exception as e:  # noqa: BLE001
                signals.downloaded.emit("", str(e) or type(e).__name__)

        threading.Thread(target=work, name="update-download", daemon=True).start()
        dialog.exec()
        if "path" not in result:  # closed by Cancel before the thread ended
            cancelled.set()
            return None
        if result["error"]:
            if not cancelled.is_set():
                QMessageBox.warning(
                    self.window,
                    tr("Updates"),
                    tr("The download failed: {error}").format(error=result["error"]),
                )
            return None
        return Path(result["path"])
