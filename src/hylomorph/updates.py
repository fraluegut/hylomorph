"""Finding a newer version: the releases of the public repository
RELEASES_REPO on GitHub, where the release workflow publishes the
installers (the code's own repository is private).

    latest = newest_release()           # None without network
    if latest and is_newer(latest.version, __version__): ...

A beta (0.1.0b1) is offered betas and finals; a final only finals.
No Qt here: the window's side is ui/updates_ui.py.
"""

from __future__ import annotations

import json
import os
import re
import sys
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path

RELEASES_REPO = "fraluegut/hylomorph-releases"
API = f"https://api.github.com/repos/{RELEASES_REPO}/releases?per_page=20"
RELEASES_PAGE = f"https://github.com/{RELEASES_REPO}/releases"
TIMEOUT = 8.0

#: Set by the launcher (packaging/launcher) to its own path when it starts
#: the application: without it the application runs from source and
#: updates itself no other way than with git.
LAUNCHER_ENV = "HYLOMORPH_LAUNCHER"

_VERSION = re.compile(r"^v?(\d+(?:\.\d+)*)(?:(a|b|rc)(\d+))?(?:\.post(\d+))?$")
_STAGES = {"a": 0, "b": 1, "rc": 2, None: 3}


def parse_version(text: str) -> tuple | None:
    """A key that orders versions as PEP 440 does for the forms used here
    (1.2, 1.2.3, 1.2.3b1, 1.2.3rc2, 1.2.3.post1); None if not one."""
    m = _VERSION.match(text.strip())
    if not m:
        return None
    release = [int(n) for n in m.group(1).split(".")]
    while len(release) > 1 and release[-1] == 0:
        release.pop()
    stage = _STAGES[m.group(2)]
    return (tuple(release), stage, int(m.group(3) or 0), int(m.group(4) or 0))


def is_prerelease(text: str) -> bool:
    key = parse_version(text)
    return key is not None and key[1] < _STAGES[None]


def is_newer(candidate: str, current: str) -> bool:
    a, b = parse_version(candidate), parse_version(current)
    return a is not None and b is not None and a > b


@dataclass
class Release:
    version: str
    page: str
    notes: str = ""
    assets: dict[str, str] = field(default_factory=dict)  # file name -> download URL

    def installer(self, platform: str | None = None) -> tuple[str, str] | None:
        """(name, URL) of what updates this platform: the Windows setup or
        the Linux launcher; None if the release has none."""
        platform = platform or sys.platform
        if platform == "win32":
            pattern = re.compile(r"^Hylomorph-Setup-.*\.exe$", re.IGNORECASE)
        elif platform.startswith("linux"):
            pattern = re.compile(r"^hylomorph-launcher-linux$")
        else:
            return None
        return next(((name, url) for name, url in self.assets.items() if pattern.match(name)), None)


def pick(releases: list[dict], current: str) -> Release | None:
    """The newest of GitHub's release records worth offering to `current`:
    no drafts, and pre-releases only to a pre-release."""
    betas = is_prerelease(current)
    best: tuple | None = None
    chosen = None
    for r in releases:
        if r.get("draft"):
            continue
        version = str(r.get("tag_name") or "").lstrip("v")
        key = parse_version(version)
        if key is None or (is_prerelease(version) and not betas):
            continue
        if best is None or key > best:
            best, chosen = key, r
    if chosen is None:
        return None
    return Release(
        version=str(chosen["tag_name"]).lstrip("v"),
        page=str(chosen.get("html_url") or RELEASES_PAGE),
        notes=str(chosen.get("body") or ""),
        assets={a["name"]: a["browser_download_url"] for a in chosen.get("assets", [])
                if "name" in a and "browser_download_url" in a},
    )


def newest_release(current: str, url: str = API, timeout: float = TIMEOUT) -> Release | None:
    """The newest release for `current` (newer or not: compare with
    is_newer). Raises OSError (no network, GitHub refusing) or ValueError."""
    request = urllib.request.Request(url, headers={
        "Accept": "application/vnd.github+json",
        "User-Agent": "hylomorph-update-check",
    })
    with urllib.request.urlopen(request, timeout=timeout) as response:
        data = json.load(response)
    if not isinstance(data, list):
        raise ValueError("unexpected answer from GitHub")  # noqa: TRY004  the answer, not an argument
    return pick(data, current)


def launcher_path() -> Path | None:
    """The launcher that started this application, if it did."""
    value = os.environ.get(LAUNCHER_ENV)
    if not value:
        return None
    path = Path(value)
    return path if path.is_file() else None


def download(url: str, target: Path, progress=None, timeout: float = 60.0) -> Path:
    """Download `url` to `target` (written beside it, then moved in);
    progress(done, total) after each piece, total 0 if unknown, and it may
    return False to stop (raises InterruptedError)."""
    partial = target.with_name(target.name + ".part")
    request = urllib.request.Request(url, headers={"User-Agent": "hylomorph-update-check"})
    with urllib.request.urlopen(request, timeout=timeout) as response, partial.open("wb") as out:
        total = int(response.headers.get("Content-Length") or 0)
        done = 0
        while chunk := response.read(1 << 16):
            out.write(chunk)
            done += len(chunk)
            if progress is not None and progress(done, total) is False:
                out.close()
                partial.unlink(missing_ok=True)
                raise InterruptedError("download cancelled")
    os.replace(partial, target)
    return target


def replace_launcher(new: Path, launcher: Path) -> None:
    """Put a downloaded Linux launcher in place of the running one (the
    old file stays open for whoever has it; the next start is the new)."""
    new.chmod(0o755)
    os.replace(new, launcher)
