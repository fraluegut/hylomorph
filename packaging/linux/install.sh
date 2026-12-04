#!/bin/sh
# Install the launcher entry and the icon for the current user (Linux):
#   sh packaging/linux/install.sh
set -e
here=$(cd "$(dirname "$0")" && pwd)
branding="$here/../../src/hylomorph/resources/branding"
data="${XDG_DATA_HOME:-$HOME/.local/share}"
for n in 16 24 32 48 64 128 256 512; do
  mkdir -p "$data/icons/hicolor/${n}x${n}/apps"
  cp "$branding/icon-$n.png" "$data/icons/hicolor/${n}x${n}/apps/hylomorph.png"
done
mkdir -p "$data/icons/hicolor/scalable/apps" "$data/applications"
cp "$branding/mark.svg" "$data/icons/hicolor/scalable/apps/hylomorph.svg"
cp "$here/hylomorph.desktop" "$data/applications/hylomorph.desktop"
command -v update-desktop-database >/dev/null && update-desktop-database "$data/applications" || true
command -v gtk-update-icon-cache >/dev/null && gtk-update-icon-cache -q "$data/icons/hicolor" || true
echo "Installed Hylomorph Studio's launcher and icon in $data"
