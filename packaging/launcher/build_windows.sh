#!/bin/sh
# Build dist/hylomorph-launcher-windows.exe from WSL, with the Windows
# host's uv (PyInstaller builds only for the system it runs on):
#   sh packaging/launcher/build_windows.sh
# The wheel is built here (it is the same on every system); the launcher
# is frozen in a temporary folder on the Windows side.
set -e
here=$(cd "$(dirname "$0")" && pwd)
repo=$(cd "$here/../.." && pwd)
command -v powershell.exe >/dev/null || { echo "powershell.exe not found: run this under WSL"; exit 1; }
wintemp=$(powershell.exe -NoProfile -Command '[IO.Path]::GetTempPath()' | tr -d '\r')
wsltemp=$(wslpath "$wintemp")
work="$wsltemp/hylomorph-launcher-build"
rm -rf "$work"
mkdir -p "$work/wheel"
uv build --wheel --out-dir "$work/wheel" "$repo"
cp "$here/hylomorph_launcher.py" "$here/build.py" "$work/"
cp "$repo/src/hylomorph/resources/branding/hylomorph.ico" "$repo/src/hylomorph/resources/branding/icon-64.png" "$work/"
wheel=$(cd "$work/wheel" && ls hylomorph-*.whl | tail -1)
winwork=$(wslpath -w "$work")
powershell.exe -NoProfile -Command "Set-Location '$winwork'; uv run --no-project --python 3.12 --with pyinstaller python build.py --wheel 'wheel\\$wheel' --out dist; exit \$LASTEXITCODE"
mkdir -p "$repo/dist"
cp "$work/dist/hylomorph-launcher-windows.exe" "$repo/dist/"
rm -rf "$work"
echo "Built $repo/dist/hylomorph-launcher-windows.exe"
