"""Build the launcher of this platform: dist/hylomorph-launcher-linux or
dist/hylomorph-launcher-windows.exe, one file carrying the app's wheel
and uv (see hylomorph_launcher.py).

    uv run --no-project --with pyinstaller python packaging/launcher/build.py
        [--wheel dist/hylomorph-….whl]   (else built here with uv build)
        [--uv path/to/uv]                (else the uv on the PATH)
        [--out dist]

PyInstaller builds only for the system it runs on: build the Windows
launcher on Windows (from WSL: packaging/launcher/build_windows.sh).
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
WINDOWS = sys.platform == "win32"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--wheel", type=Path)
    ap.add_argument("--uv", type=Path)
    ap.add_argument("--out", type=Path, default=REPO / "dist")
    args = ap.parse_args()
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    work = Path(tempfile.mkdtemp(prefix="hylomorph-launcher-"))
    wheel = args.wheel
    if wheel is None:
        subprocess.run(
            ["uv", "build", "--wheel", "--out-dir", str(work / "wheel"), str(REPO)], check=True
        )
        wheel = next((work / "wheel").glob("hylomorph-*.whl"))
    wheel = wheel.resolve()  # PyInstaller reads paths from its spec's folder
    uv = (args.uv or Path(shutil.which("uv") or "")).resolve()
    if not uv.is_file():
        raise SystemExit("uv not found: give --uv")
    branding = REPO / "src" / "hylomorph" / "resources" / "branding"
    if not branding.is_dir():  # built from a copy of packaging/ alone
        branding = HERE
    sep = ";" if WINDOWS else ":"
    name = "hylomorph-launcher-windows" if WINDOWS else "hylomorph-launcher-linux"
    import PyInstaller.__main__

    PyInstaller.__main__.run(
        [
            str(HERE / "hylomorph_launcher.py"),
            "--onefile",
            "--noconfirm",
            "--clean",
            "--name",
            name,
            "--distpath",
            str(out),
            "--workpath",
            str(work / "build"),
            "--specpath",
            str(work),
            "--add-data",
            f"{wheel}{sep}.",
            "--add-binary",
            f"{uv}{sep}.",
            "--add-data",
            f"{branding / 'icon-64.png'}{sep}.",
            *(["--windowed", "--icon", str(branding / "hylomorph.ico")] if WINDOWS else []),
        ]
    )
    shutil.rmtree(work, ignore_errors=True)
    built = out / (name + (".exe" if WINDOWS else ""))
    print(f"Built {built} ({built.stat().st_size / 1e6:.0f} MB) with {wheel.name}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
