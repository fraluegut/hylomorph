# Hylomorph Studio

**Beyond Geometry.** Open-source photogrammetry, 3D reconstruction, semantic
segmentation, material identification and physics-ready model preparation.


cd /root/dev/hylomorph
uv run hylomorph

## Status

Early MVP. Working end to end on real photos:

- Project management (`.hyl` format), photo import with EXIF, a dockable
  PySide6 UI.
- **Align Photos** — COLMAP feature extraction, matching and SfM (sparse
  cloud). Photos from the same camera and lens share one calibration.
  Pair preselection is Auto (GPS neighbours for drone sets, every pair up
  to 250 photos, otherwise sequential), Exhaustive, Sequential or
  Reference (GPS). The method is Incremental (most robust) or Global
  (GLOMAP, faster on big sets). Each run starts from a clean database.
  Needs the `colmap` extra.
- **Build Point Cloud** — COLMAP patch-match stereo + fusion on the GPU.
  Needs a CUDA-enabled PyCOLMAP build (the `colmap-cuda` extra) and an
  NVIDIA GPU — the plain `pycolmap` wheel has no dense-stereo support at
  all, not just a slower one.
- **Build Model** — screened Poisson surface reconstruction via Open3D,
  with Metashape-style options: source (dense or sparse cloud), face count
  (High/Medium/Low = points/5, /15, /45, or Custom), interpolation
  (Disabled / Enabled / Extrapolated), vertex colours, and building only
  inside the region box. Needs the `mesh` extra.
- **Build Texture** — Metashape-style mosaic texturing: per face, the
  photo that sees it best (occlusion-tested by ray casting), smoothed into
  larger patches and packed into a 2048–8192 px atlas. Exports
  `model.obj` + `model.mtl` + `texture.png` (Blender-ready) and shows the
  textured model in the viewport (X toggles textured/solid). No colour
  levelling between photos yet, so exposure seams can show; faces no photo
  sees stay flat grey.

Not implemented yet, and their menu entries say so (visible, disabled,
never faked): camera optimization, mesh refinement, texture colour levelling, semantic
segmentation, material intelligence, simulation.

On first launch the app opens with a bundled demo project (110 photos of a
handled object, see `src/hylomorph/resources/sample_photos/SOURCE.md`) so
you can run the whole pipeline — align, point cloud, model — without
supplying your own photos.

## Undo, versions and photo copies

- **Undo / Redo** (Ctrl+Z / Ctrl+Y, Edit > History…) covers every step:
  adding photos, each processing stage, deleting points, moving the
  region, rotating the object. Results are never overwritten: each run
  writes a new versioned folder (`align_*`, `dense_<quality>_*`,
  `model_*.ply`, `texture_*`) and undo just points back at the older one.
  The history is saved with the project.
- **Build Dense Cloud** shows a table of quality levels with an estimated
  time each (calibrated on your PC after every run), the photo count,
  resolution and size on disk. Intermediate depth maps (tens of GB) are
  deleted after fusion; the fused cloud is kept. Long stages can be
  cancelled.
- **Tools > Photo Copies** makes lighter copies of the photos (JPEG 95 at
  the same resolution: ~50% smaller and visually identical; at 3200 px:
  ~75% smaller with the same results up to High quality). EXIF is kept;
  the originals are never modified. Align Photos lets you pick originals
  or a copy. Lighter files speed up copying, features and undistortion,
  not GPU patch-match.
- **Tools > Free Disk Space** deletes result folders no undo step uses
  (or, if you choose, keeps only the current state).

## Cleaning and refining the point cloud

- **Model > Clean Floating Points…** finds stray points and small blobs
  floating in the air, shows them in red, and deletes them if you agree.
- **Model > Detect Surfaces & Vegetation** finds walls, the ground, roofs
  and slopes (region growing on the point normals) and vegetation (green
  points not on a surface). *Colour by Surface* shows them; *Pick
  Surface* (S) highlights the one you click; Delete removes what is
  highlighted (e.g. *Select Vegetation* then Delete).
- **Model > Refine Picked Surface…** rebuilds the picked surface at full
  detail: the photos that see it best are undistorted at full
  resolution — the originals even if the alignment used a reduced copy —
  each cropped to the surface, and patch-match runs on just those crops.
  The points in the area are replaced (typically 5–10× denser); Undo
  brings the old ones back.

## Texture

Build Texture picks one photo per face (quality vs. a penalty for every
seam with its neighbours, so patches are large), then evens out the
photos' exposure and white balance (one gain per photo and channel,
robust least squares where photos overlap) and levels what is left at
each seam with a smooth per-vertex correction (Waechter et al. 2014).
*Texture count: Automatic* uses as many texture pages (up to 8) as it
takes to keep the photos' full resolution; the OBJ gets one material per
page. Faces no photo sees take the mesh's vertex colour.

## Running under WSL (Windows)

Add Photos / Add Folder open the normal Windows Explorer dialog (through
`powershell.exe`), so you can pick photos from `C:\Users\…` directly. If
PowerShell can't be reached, the Qt dialog opens instead, with your
Windows drives, Pictures, Desktop and Downloads in its sidebar. Photos
on a Windows drive are copied once into the project workspace when you
align, because COLMAP reads each photo several times and `/mnt/c` is
much slower to read than the Linux disk. For best speed, save the
project itself on the Linux side (e.g. under `~/`), not on `/mnt/c`.

## Viewport controls

| Action | Control |
| --- | --- |
| Orbit / pan / zoom | Left-drag / right- or middle-drag (moves in the screen plane) / wheel |
| Front, Right, Top view | Numpad 1, 3, 7 (Ctrl for Back, Left, Bottom) |
| Default perspective | Numpad 0 |
| Resize region | Drag a white corner (the opposite corner stays put; always a box) |
| Move region | Drag the orange center handle, or Move Region tool (G) and drag anywhere |
| Rotate the object | Drag a gimbal ring (red X, green Y, blue Z) |
| Box-select points | Ctrl + left-drag, or Rectangle Selection tool (M) |
| Delete selected points | Delete |
| Toggle cameras / gimbal / region | C / T / R (toolbar or View menu) |
| Navigation tool | V |
| Move the ground grid up/down | Drag an orange handle on its frame (Tools > Ground to Lowest Points snaps it under the model) |
| Pick a surface (wall, ground, roof, trees) | Pick Surface tool (S) and click |

Click the viewport first so it has keyboard focus. The gimbal turns the
object itself, not the view — use it to stand the model upright on the
grid inside the region box, which stays upright; cameras turn with the object. Cameras appear once
photos are aligned, drawn as frustums with the photo's thumbnail.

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

To enable the reconstruction stages (each menu entry is disabled with a
tooltip explaining what it needs until its extra is installed):

```bash
uv sync --extra colmap        # Align Photos (CPU, any platform)
uv sync --extra colmap-cuda   # also Build Point Cloud (needs an NVIDIA GPU;
                               # conflicts with the colmap extra — pick one)
uv sync --extra mesh          # also Build Model (Open3D, CPU, any platform)
```

`colmap` and `colmap-cuda` both provide the `pycolmap` import but are
different PyPI distributions — install one or the other, not both.

## Development

```bash
uv sync --extra dev
uv run pytest       # test suite (runs headless via QT_QPA_PLATFORM=offscreen)
uv run ruff check .
uv run mypy src
```
