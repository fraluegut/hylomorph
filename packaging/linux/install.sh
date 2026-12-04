#!/bin/sh
# Add Hylomorph Studio to the applications menu with its icon:
#   sh packaging/linux/install.sh            for the current user
#   sudo sh packaging/linux/install.sh       for everyone (/usr/local/share)
# Under WSL the Windows taskbar and Start menu (WSLg) watch only
# /usr/share/applications, so there run it as root: it installs there.
set -e
here=$(cd "$(dirname "$0")" && pwd)
repo=$(cd "$here/../.." && pwd)
branding="$repo/src/hylomorph/resources/branding"
if [ "$(id -u)" = 0 ] && [ -d /mnt/wslg ]; then
  data=/usr/share
elif [ "$(id -u)" = 0 ]; then
  data=/usr/local/share
else
  data="${XDG_DATA_HOME:-$HOME/.local/share}"
  [ -d /mnt/wslg ] && echo "WSL: the Windows taskbar only sees entries installed as root (sudo)."
fi
# what to run: hylomorph on the PATH, else this checkout's environment
if [ -x "$repo/.venv/bin/hylomorph" ]; then
  exec_line="$repo/.venv/bin/hylomorph"
elif command -v hylomorph >/dev/null; then
  exec_line=$(command -v hylomorph)
else
  exec_line="uv run --project $repo hylomorph"
fi
for n in 16 24 32 48 64 128 256 512; do
  mkdir -p "$data/icons/hicolor/${n}x${n}/apps"
  cp "$branding/icon-$n.png" "$data/icons/hicolor/${n}x${n}/apps/hylomorph.png"
done
mkdir -p "$data/icons/hicolor/scalable/apps" "$data/applications"
cp "$branding/mark.svg" "$data/icons/hicolor/scalable/apps/hylomorph.svg"
sed -e "s|^Exec=.*|Exec=$exec_line %F|" \
    -e "s|^Icon=.*|Icon=$data/icons/hicolor/256x256/apps/hylomorph.png|" \
    "$here/hylomorph.desktop" > "$data/applications/hylomorph.desktop"
command -v update-desktop-database >/dev/null && update-desktop-database "$data/applications" || true
command -v gtk-update-icon-cache >/dev/null && gtk-update-icon-cache -q -t "$data/icons/hicolor" || true
echo "Installed Hylomorph Studio's launcher and icon in $data ($exec_line)"
