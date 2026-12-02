# Hylomorph Studio

**Beyond Geometry.** Open-source photogrammetry, 3D reconstruction, semantic
segmentation, material identification and physics-ready model preparation.

## Status

Early MVP: project management, photo import with EXIF, dockable PySide6
UI, and an optional COLMAP-backed alignment step (requires the `colmap`
extra and a working PyCOLMAP install). Dense reconstruction, meshing,
texturing and material intelligence are not implemented yet.

## Development

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
hylomorph                 # launch the GUI
pytest                     # run tests
```

Optional COLMAP-backed alignment:

```bash
pip install -e ".[colmap]"
```
