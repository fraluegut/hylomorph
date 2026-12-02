# Hylomorph Studio

**Beyond Geometry.** Open-source photogrammetry, 3D reconstruction, semantic
segmentation, material identification and physics-ready model preparation.

## Status

Early MVP: project management, photo import with EXIF, a dockable PySide6
UI, and an optional COLMAP-backed alignment step (requires the `colmap`
extra and a working PyCOLMAP install). Dense reconstruction, meshing,
texturing and material intelligence are not implemented yet — their menu
entries are visible but disabled rather than faked.

On first launch the app opens with a small bundled demo project (14 photos
from COLMAP's public "South Building" sample set, see
`src/hylomorph/resources/sample_photos/SOURCE.md`) so you can see import,
EXIF reading and the workspace/photos panels working without supplying
your own photos.

## Requirements

- Python 3.12+
- [uv](https://docs.astral.sh/uv/) for dependency management
- A display (X11/Wayland on Linux, or just run it on your desktop — this
  is a desktop GUI app, not a web app)

## Running it

```bash
git clone https://github.com/fraluegut/hylomorph.git
cd hylomorph
uv sync          # creates .venv and installs locked dependencies
uv run hylomorph  # launches the GUI
```

`uv sync` reads `pyproject.toml` + `uv.lock` and reproduces the exact
dependency set. `uv run` executes inside that environment without needing
to manually activate it (equivalent to `source .venv/bin/activate && hylomorph`).

To also enable real COLMAP-backed photo alignment (Workflow > Align Photos):

```bash
uv sync --extra colmap
```

This needs `pycolmap`'s native dependencies to be installable on your
platform; without it the menu entry stays visible but disabled, with a
tooltip explaining why.

## Development

```bash
uv sync --extra dev
uv run pytest       # test suite (runs headless via QT_QPA_PLATFORM=offscreen)
uv run ruff check .
uv run mypy src
```
