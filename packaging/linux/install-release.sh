#!/bin/sh
# Install Hylomorph Studio from the release archive, for the current user
# (no root): the launcher in ~/.local/lib/hylomorph (where the application
# can replace it with a newer one), `hylomorph` in ~/.local/bin, the
# applications menu entry and its icon.
#   tar xzf hylomorph-<version>-linux.tar.gz && sh hylomorph-<version>-linux/install.sh
#   sh install.sh --uninstall      remove it, and what the launcher installed
# The first start installs the application itself (a few GB, once).
set -e
here=$(cd "$(dirname "$0")" && pwd)
data="${XDG_DATA_HOME:-$HOME/.local/share}"
lib="$HOME/.local/lib/hylomorph"
bin="$HOME/.local/bin"

if [ "$1" = "--uninstall" ]; then
  rm -f "$bin/hylomorph" "$data/applications/hylomorph.desktop"
  for n in 16 24 32 48 64 128 256 512; do rm -f "$data/icons/hicolor/${n}x${n}/apps/hylomorph.png"; done
  rm -rf "$lib" "$data/hylomorph"
  command -v update-desktop-database >/dev/null && update-desktop-database "$data/applications" || true
  echo "Hylomorph Studio removed (your projects are untouched)."
  exit 0
fi

mkdir -p "$lib" "$bin" "$data/applications"
install -m 755 "$here/hylomorph-launcher-linux" "$lib/hylomorph"
ln -sf "$lib/hylomorph" "$bin/hylomorph"
for n in 16 24 32 48 64 128 256 512; do
  mkdir -p "$data/icons/hicolor/${n}x${n}/apps"
  cp "$here/icons/icon-$n.png" "$data/icons/hicolor/${n}x${n}/apps/hylomorph.png"
done
sed -e "s|^Exec=.*|Exec=$lib/hylomorph %F|" -e "s|^Icon=.*|Icon=hylomorph|" \
    "$here/hylomorph.desktop" > "$data/applications/hylomorph.desktop"
command -v update-desktop-database >/dev/null && update-desktop-database "$data/applications" || true
command -v gtk-update-icon-cache >/dev/null && gtk-update-icon-cache -q -t "$data/icons/hicolor" || true
echo "Hylomorph Studio installed: in the applications menu, or 'hylomorph' in a terminal."
case ":$PATH:" in *":$bin:"*) ;; *) echo "(add $bin to your PATH to run 'hylomorph' from a terminal)" ;; esac
