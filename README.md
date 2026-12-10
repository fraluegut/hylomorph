<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="src/hylomorph/resources/branding/logo-dark.svg">
    <img src="src/hylomorph/resources/branding/logo.svg" alt="Hylomorph" width="520">
  </picture>
</p>

# Hylomorph Studio

<p>
  <a href="https://github.com/fraluegut/hylomorph/actions/workflows/ci.yml"><img alt="CI" src="https://github.com/fraluegut/hylomorph/actions/workflows/ci.yml/badge.svg"></a>
  <a href="https://github.com/fraluegut/hylomorph/actions/workflows/ci.yml"><img alt="Coverage" src="https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/fraluegut/hylomorph/badges/coverage.json"></a>
  <a href="https://github.com/fraluegut/hylomorph/releases"><img alt="Release" src="https://img.shields.io/github/v/release/fraluegut/hylomorph?include_prereleases&amp;label=release"></a>
  <a href="LICENSE"><img alt="License: GPL-3.0-or-later" src="https://img.shields.io/badge/license-GPL--3.0--or--later-blue"></a>
  <br>
  <img alt="Platforms: Windows, Linux" src="https://img.shields.io/badge/platforms-Windows%20%7C%20Linux-informational">
  <img alt="Python 3.12+" src="https://img.shields.io/badge/python-3.12%2B-3776AB?logo=python&amp;logoColor=white">
  <img alt="Qt: PySide6" src="https://img.shields.io/badge/Qt-PySide6-41CD52?logo=qt&amp;logoColor=white">
  <img alt="GPU: CUDA optional" src="https://img.shields.io/badge/GPU-CUDA%20optional-76B900?logo=nvidia&amp;logoColor=white">
  <img alt="Languages: English, Español" src="https://img.shields.io/badge/languages-English%20%7C%20Espa%C3%B1ol-blueviolet">
  <br>
  <a href="https://github.com/astral-sh/ruff"><img alt="Ruff" src="https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json"></a>
  <a href="https://mypy-lang.org/"><img alt="Checked with mypy" src="https://img.shields.io/badge/types-mypy-2A6DB2"></a>
  <a href="https://github.com/astral-sh/uv"><img alt="uv" src="https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/uv/main/assets/badge/v0.json"></a>
</p>

**Beyond Geometry.** Open-source photogrammetry, 3D reconstruction, semantic
segmentation, material identification and physics-ready model preparation.

![A doorway reconstructed from a phone video: the textured model in the viewport, the frames below](docs/screenshots/model.jpg)

<table>
  <tr>
    <td width="50%"><img src="docs/screenshots/cloud.jpg" alt="The dense cloud and the cameras of the video, aligned"></td>
    <td width="50%"><img src="docs/screenshots/studio.jpg" alt="Drawing Studio: the doorway drawn as an elevation, with shadows and the parts recognised"></td>
  </tr>
  <tr>
    <td>Dense cloud and the 113 aligned cameras</td>
    <td>Drawing Studio: an elevation with shadows, layers and the parts the AI recognised</td>
  </tr>
  <tr>
    <td colspan="2"><img src="docs/screenshots/graph.jpg" alt="The processing graph: photos, alignment, dense cloud, model and texture as nodes"></td>
  </tr>
  <tr>
    <td colspan="2">Processing graph: every step a node, with its settings, log and results</td>
  </tr>
</table>

```bash
git clone https://github.com/fraluegut/hylomorph.git
cd hylomorph
uv run hylomorph
```

## Status

**Beta — version 0.1.0b1.** Working end to end on real photos. The
project format is versioned and every older project opens in later
releases ([docs/project-format.md](docs/project-format.md)). See
[CHANGELOG.md](CHANGELOG.md) for what each version brings.

Releases are tagged `vX.Y.Z` (betas `vX.Y.ZbN`); the version lives in
`pyproject.toml` and `src/hylomorph/__init__.py`, kept equal by a test,
and shows in the window title and *Help > About*.

Main features:

- Project management (`.hyl` format), photo import with EXIF, a dockable
  PySide6 UI.
- **Align Photos** — COLMAP feature extraction, matching and SfM (sparse
  cloud). Photos from the same camera and lens share one calibration.
  Pair preselection is Auto (GPS neighbours for drone sets, every pair up
  to 250 photos, otherwise the vocabulary tree), Exhaustive, Sequential,
  Reference (GPS) or Vocabulary tree (each photo with the 50 that look
  most like it; COLMAP's tree, about 10 MB, is downloaded once into
  `~/.cache/hylomorph`). The method is Incremental (most robust) or
  Global (GLOMAP, faster on big sets). The lens model is Auto (fisheye
  under 13 mm in 35 mm terms, spherical for 2:1 360° photos, otherwise
  standard), or forced. Each run starts from a clean database.
  Needs the `colmap` extra.
- **Add Photos to Alignment** — photos imported after aligning are
  aligned into the existing alignment: features and matches only for
  what is new, the mapper starts from the old model, and the cameras
  already aligned are held fixed, so the region, scale, markers and
  everything built stay valid.
- **Build Point Cloud** — COLMAP patch-match stereo + fusion on the GPU.
  Needs a CUDA-enabled PyCOLMAP build (the `colmap-cuda` extra) and an
  NVIDIA GPU — the plain `pycolmap` wheel has no dense-stereo support at
  all, not just a slower one.
- **Build Model** — two methods. *Delaunay (visibility)*, as in Meshroom
  and OpenMVS (Labatut et al. 2009): the dense points are
  tetrahedralized, the space each photo saw through (from fused.ply.vis)
  is empty, a graph cut puts the surface where the lines of sight stop:
  sharp edges and flat faces, open where nothing was seen (buildings,
  terrain, rooms), large triangles over unseen space dropped. Or
  screened Poisson surface reconstruction via Open3D,
  with Metashape-style options: source (dense or sparse cloud), face count
  (High/Medium/Low = points/5, /15, /45, or Custom), interpolation
  (Disabled / Enabled / Extrapolated), vertex colours, and building only
  inside the region box. Needs the `mesh` extra.
- **Build Texture** — Metashape-style mosaic texturing: per face, the
  photo that sees it best (occlusion-tested by ray casting), smoothed into
  larger patches and packed into a 2048–8192 px atlas. Exports
  `model.obj` + `model.mtl` + `texture.png` (Blender-ready) and shows the
  textured model in the viewport (X toggles textured/solid). Exposure and
  white balance are evened out between photos (see *Texture* below).

- **Refine Mesh** (Tools) — each vertex moves along its normal to where
  the photos agree best: a patch on its tangent plane, sampled every 1.5
  pixels of the best photo, compared with up to three neighbouring
  photos by normalised cross correlation at steps along the normal (the
  best step refined by a parabola). Poor or ambiguous matches are not
  trusted, the displacements are smoothed over the mesh, two rounds
  (wide, then narrow). Edges that cover many pixels are subdivided
  first. On the demo object the photos' agreement rises from 0.33 to
  0.49.

- **Video and VFX** (needs the `vision` extra):
  - *Import Video* — the sharpest frame of each stretch of the video
    (variance of the Laplacian), skipping stretches where the camera
    stands still; frames get the focal length (35 mm) in their EXIF.
    The command line takes videos too: `hylomorph process clip.mp4 -o p.hyl`.
  - *Export Cameras* — the aligned cameras as USD (`cameras.usda`: one
    camera per photo, an animated camera through them, the tie points),
    a Blender script (cameras, animated camera, photos as backgrounds)
    and a Nuke `.chan`; optionally the photos undistorted with pinhole
    cameras to match. Alembic is not written (no library for it here):
    USD carries the same and every program named reads it.
  - *Merge Exposure Brackets* (Tools) — brackets found from the EXIF
    (consecutive photos with different exposure times, seconds apart),
    aligned (median threshold bitmaps) and fused (Mertens exposure
    fusion) into one photo each, in a new chunk.
  - *Build Panorama* — photos taken turning on the spot stitched
    (OpenCV: features, rotation model with bundle adjustment, spherical /
    cylindrical / plane projection, seams, multi-band blending); needs
    no alignment.

- **Calibration and targets** (Tools, `vision` extra):
  - *Calibrate Lens (Chessboard)* — inner corners found to sub-pixel in
    photos of a printed chessboard, focal length, principal point and
    distortion fitted (OpenCV, COLMAP's OPENCV model). Align Photos uses
    it for photos of the same camera (scaled to reduced copies), held
    fixed or as a start.
  - *Detect Coded Targets* — AprilTag / ArUco targets read in every
    photo become markers ("target 3"…) of Ground Control: give them
    coordinates and they are control points; with their printed size the
    triangulated corners give the model's real size. *Save Printable
    Targets* writes twelve AprilTag 36h11 targets to print.

Not implemented yet, and their menu entries say so (visible, disabled,
never faked): simulation.

On first launch the app opens with a bundled demo project (110 photos of a
handled object, see `src/hylomorph/resources/sample_photos/SOURCE.md`) so
you can run the whole pipeline — align, point cloud, model — without
supplying your own photos.

## Time estimates and resources

Every processing dialog says how long it will take, **beside each
choice**: the quality, method, accuracy or model boxes list what picking
each item would take with the other settings as they are (*Standard
(15,000 steps) · ~10 min*), and an *Estimated time* line gives the total
(with its parts where there are several). The times come from each
stage's model, measured on a reference PC (RTX 4080, 16 threads) and
corrected by your own runs: after each run the stage's correction moves
halfway to what it really took, and the line says whether it has learned
yet.

The **Resources** tab, beside *Properties*, shows what the work costs:

- **Now**: processor and memory for the whole computer and for
  Hylomorph (with the processes it started), the GPU's load, memory,
  temperature and power, each with the last two minutes as a graph.
  It measures only while the tab is on screen.
- **Project on disk**: what the project takes by kind (original photos,
  photo copies, alignments, dense clouds, models, textures, splats, maps,
  masks…), split into what the current state uses and *earlier
  versions*, kept so *Edit > Undo* can go back to them, and the free
  space on the drive. Measured again when a project opens or a stage
  ends. On the test drone set: 24.5 GB, of which 22.3 GB are earlier
  dense clouds.
- **In memory**: the clouds and results this session holds.

## Photos panel

The **Photos** tab of the bottom dock shows the chunk's photos:

- *Thumbnails*: as many rows as fit; the *Size* slider sets their size.
- *Details*: a table, one row per photo: name, alignment status, mask,
  tie points, reprojection error, track length (in how many photos its
  points were found), pixel size and distance on what it sees, resolution,
  file size, camera, focal length, f-number, exposure, ISO, date, GPS,
  altitude and folder. The quality columns come from the alignment
  (computed once, kept as `photo_stats.json` next to it). Click a header to
  sort. Each column has a filter box: text matches anywhere; number columns
  also take `>0.5`, `<=2`, `1..3` or `=40`. *Find by name* filters both
  views.
- *Masks* draws each photo's mask over its thumbnail (masked-out parts
  darkened red).
- One selection for both views and the 3D view: selected photos show as
  orange cameras; clicking a camera in the 3D view selects its photo
  (Shift+click adds or removes it). Double-click opens a photo with its mask.

*View > Theme* switches between the dark and a light theme (remembered).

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

## Clean Model (adaptive retopology)

*Workflow > Clean Model…* (after Build Point Cloud) makes a light model,
the way a modeller would. Flat walls, ground and roofs become a few
large flat triangles with straight, sharp edges. Relief keeps its
triangles: a chip in a wall, a crack, a step, a beam end.

1. **Full-detail surface.** A Poisson surface is built at the cloud's
   full resolution. You can also start from the current model, but an
   already-decimated model has lost small relief.
2. **What is flat.** The surfaces of *Detect Surfaces* each get a robust
   plane fit and a measured noise level. Every vertex is checked
   against the cloud points around it, not against the mesh, so relief
   must be in the measurements to count:
   - **flat**: within the noise of a plane. Snapped onto the plane.
   - **edge** or **corner**: on two or three planes. Snapped onto their
     intersection.
   - **relief**: clearly off the plane, over a patch of several
     vertices. Kept as measured.
   - **free**: not near any plane (rolling ground, rocks).
   - **vegetation**.
3. **Simplify with a tolerance per vertex.** Quadric edge collapses run
   in parallel rounds, with edge flips to untangle needles. Snapped
   flat areas cost nothing, so they shrink to a few triangles. Around
   relief and planes, the error bound is the worst case, so a chip is
   never averaged away into the wall around it. Free shapes use the
   RMS error, and vegetation gets a looser tolerance. *Detail*
   High / Medium / Low sets the tolerance to 1× / 2× / 4× the measured
   noise.

*Colour by Detail* and *View > Wireframe* (W) show what was kept. The
result replaces the model (Undo brings the old one back), and Build
Texture and Export for Blender use it.

## Masks

*Tools > Masks > Import Masks…* masks parts of the photos, as in
Metashape: the background, the sky, people walking by, a turntable.
Masked parts give no tie points (Align Photos), no dense points (Build
Point Cloud, at fusion) and no texture (Build Texture). Masks can come:

- **From Model**: the current model rendered from each aligned camera,
  with a margin. A typical use is to build a rough model, clip it to
  the object (region, Delete), make masks from it, then align and build
  again with only the object.
- **From Region**: what lies inside the region box.
- **From File**: mask images made elsewhere, named by a template such as
  `{filename}_mask.png`. Dark pixels are masked, or light ones with
  *Invert*. Alpha channels are read too.
- **From Alpha**: the photos' own transparency.

The operation can be *Replacement*, *Union*, *Intersection* or
*Difference* with the existing masks. You can apply it to all photos or
to the ones selected in the Photos panel.

*Show Masks…* previews the masked photos (masked parts shaded). Photos
with a mask show ◩ in the Photos panel; double-click one to see it
large. *Apply Masks in Processing* switches masks off without losing
them. Masks are stored as one PNG per photo at full resolution, in a
versioned folder, so Undo restores the previous set.

## Precision map

*Model > Analyse Precision* (or the *Precision* tab) shows which zones
are measured well and which poorly. It is computed per point of the
dense cloud, and on a model each vertex takes the values of the cloud
around it:

- **Photos seeing it**: photos that see the point without it being
  hidden (a z-buffer per photo). This is like Metashape's confidence.
- **Resolution**: the size of one dense-matching pixel on the surface
  (GSD).
- **View angle spread**: depth comes from the angle between viewing
  rays, so a small spread means poor depth.
- **Estimated precision** (1σ): the triangulation error budget from the
  three above. The lateral error is GSD × σ_px and the depth error is
  GSD × σ_px / (2 tan(angle/2)), where σ_px is the alignment's
  reprojection error (at least 0.5 px). Averaging counts at most 4
  views, because overlapping views make correlated errors.
- **Local noise**: the scatter of the points about their local plane.
  On smooth surfaces this is the real noise; on gravel or foliage it
  also includes genuine roughness.
- **Distance to the cloud** (on a model): model surface far from any
  measured point was invented by the reconstruction (filled holes,
  extrapolation).

- **Zones: what to do (architecture)**: the cloud in half-metre cubes,
  each judged against a target (default ±2 cm, a 1:100 drawing; set it
  in the box beside). Vegetation and open ground are left out: walls,
  roofs, openings and floors next to walls count, classed by shape, or by
  *Recognise elements* where it has run. A zone over the target is
  *refine* when enough photos see it from well-spread directions and
  matching at full resolution should bring it within the target (more
  computing helps), and *needs more photos* when not (too few views, too
  narrow an angle, or already matched at full detail). *Select To
  Refine* highlights the refine zones that gain most. This is the map a
  progressive reconstruction will spend its computing by.

*Colour the view* paints the cloud or the model from green (good) to
red (poor). The table gives the share of the cloud in each band, in mm
once the scale is known. *Select Worse* highlights the points past a
threshold. From there, *Delete* removes them, *Refine Picked Surface*
rebuilds a zone at full detail, or you can mask the photos.

On the test drone set (148 photos, *Low* dense cloud), the analysis
takes 10 s. The estimated precision has a median of 1.5 cm, which
matches the measured noise on flat surfaces (1.9 cm). The centre of the
flight is the best zone and the edges are the worst.

## DEM and orthomosaic

*Workflow > Build DEM* and *Workflow > Build Orthomosaic* work as in Metashape.

**Coordinates.** If the photos have GPS, both maps are in **WGS 84 / UTM**
(the site's zone, for example EPSG:32630):

- X is easting and Y is northing, in metres.
- Heights are above the ellipsoid.

The reconstruction goes through the GPS fit, then an affine fit from local
east/north to UTM. Over a site, that affine fit is exact to the millimetre.

Without GPS, the maps use the view's upright frame (the ground grid). They
are in metres if the scale is set, otherwise in model units, and carry no
coordinate system.

**Build DEM** makes a surface model: ground, roofs and trees, seen from
above.

- Source: the dense cloud (mean height per cell) or the model (vertical
  rays onto its top surface).
- Resolution: automatic by default, from the cloud's mean point spacing.
- Interpolation:
  - *Disabled*: holes stay empty.
  - *Enabled*: small holes are filled from their surroundings.
  - *Extrapolated*: every hole inside the bounds is filled.
- Bounds: stray points far from the rest do not stretch the map. You can
  also limit the DEM to the region box.

**Build Orthomosaic** gives one top-down image with no perspective. Each
pixel is projected onto a surface, which you choose:

- *DEM*: the last DEM built.
- *Mesh*: the model's top surface. No DEM is needed.
- *Dense cloud*: a surface made from the dense cloud on the spot.
- *Plane*: flat ground at the height of the tie points. It works right
  after Align Photos, with no dense cloud. It is exact only where the
  ground is flat: buildings and trees lean, and can show twice at seams.
  The plane covers the area under the cameras plus about two flying
  heights around it, so oblique photos do not stretch it to the horizon.

- Each area is coloured from the photo that sees it best: most from above,
  closest, and nearest the photo's centre. Areas that higher ground hides
  from a photo are not taken from it (z-buffer on the surface). Views more
  than about 75° from the vertical are not used.
- The choice of photo is smoothed into larger patches, and the seams are
  feathered.
- *Colour correction* matches the photos to each other: one gain per photo
  and channel, fitted on the areas where photos overlap.
- Blending modes:
  - *Mosaic* (default): sharp.
  - *Average*: softer.
  - *Disabled*: hard seams.
- Masked parts of the photos are not used.
- The pixel size defaults to the photos' ground pixel size where they are
  used.

**Output.** Both maps are saved as GeoTIFFs, tiled and compressed, and
readable by QGIS and ArcGIS. Each has a world file (`.tfw`) and, in UTM, a
`.prj`. *File > Export DEM / Export Orthomosaic* copies them out.

**Views.** An orthomosaic can be seen from any side, not only from above:

- *Top* (the map), *Front*, *Back*, *Left*, *Right*, *Bottom* (the
  viewport's numpad views: Front looks along +Y), or the *Current view*:
  the viewport camera as it is on screen.
- Any view but Top is projected onto the model or the dense cloud: the
  surface that faces the viewer (for the dense cloud, the points nearest
  the viewer in each cell, so the back wall does not mix in). Only photos
  that face that side are used.
- With GPS, a side view's axes come from UTM: a Front view's X is the
  easting and its Y the height, in metres. Without GPS, from the upright
  view frame.
- *Only inside the region box* builds the surface from what is inside the
  region.

**Kept, not overwritten.** Every build is a new folder in the chunk,
`maps/<chunk>/orthomosaics/<name>` (for example *Orthomosaic Front view*,
then *Orthomosaic Front view (2)*). *Workflow > Orthomosaics…* lists them
with their view, surface, pixel, size and format, and opens, exports,
renames or deletes them. Deleting drops one from the chunk and Undo brings
it back; *File > Free Disk Space* removes the files of deleted ones.

**Before building**, the dialog shows an estimate that follows the
settings: image size in pixels and in metres, the pixel and the photos'
own pixel on that surface, the resulting quality (full detail, high,
medium, low), the photos that face the view, the time and the file size
for the chosen format.

**Formats and layers.**

- *TIFF*: any size, lossless, with transparency. With georeferencing it
  is a GeoTIFF (tags, `.tfw`, `.prj` in UTM).
- *PNG*: lossless, with transparency, up to 400 Mpx; world file `.pgw`.
- *JPEG*: small and lossy, with a quality setting; no transparency (empty
  areas are white); world file `.jgw`.
- *Georeference* (on by default): the tags or world file above, plus
  `georef.json`, which places every pixel in 3D for any view (pixel and
  depth to the coordinate system, and the reconstruction to it). Off: a
  plain image.
- *Materials layer* (once materials are detected): `materials.tif`, the
  material of each pixel (255 = unknown), with a legend and the share of
  each material in `materials.json`, and a layer in the map view.

**Map view.** *View > Show Map* shows the orthomosaic and the DEM in 2D.
The DEM is drawn as colour by height with hillshade, and its opacity can
be adjusted. The view zooms and pans. Under the cursor it shows the
coordinates and the DEM height. It is built from 4096 px previews, so open
the GeoTIFF in a GIS to see it at full resolution.

**Tested on** the drone set (148 photos, *Low* dense cloud, 335 × 435 m):

- DEM at 0.5 m: 0.5 s.
- Orthomosaic at 5 cm (6700 × 8720 px): about 1 minute.
- Orthomosaic at 10 cm on the model: 25 s.
- Orthomosaic at 10 cm on a plane, right after aligning: 24 s.
- Front view on the dense cloud, 5 cm (11108 × 872 px, TIFF): 19 s. The
  estimate said 11105 × 866 px, 5 cm, 1.5 MB; the file is 1.4 MB.
- Current view (oblique), JPEG: 35 s, 2.2 MB (estimate 2.7 MB).
- Top view, PNG, 5 cm: 69 s, 15.6 MB (estimate 16.7 MB).

## Gaussian splats

*Workflow > Build Gaussian Splats…* fits millions of small coloured,
see-through ellipsoids (3D Gaussian Splatting) to the aligned photos on
the GPU, with [gsplat](https://github.com/nerfstudio-project/gsplat). It
starts from the dense cloud when there is one (else the tie points) and
grows where the photos need more detail, up to the number you set.
Quality: Draft (7,000 steps, a few minutes), Standard (15,000) or High
(30,000). It is a node of the graph, a batch job and the `splats` step of
the command line.

The result shows in the 3D view (*View > Gaussian Splats*), drawn by the
GPU from the view's own camera every time it moves, with cameras, region
and markers on top. **Fly Mode** (*View*, F) moves through it: W/S
forward and back, A/D sideways, Q/E down and up, Shift faster, the wheel
sets the speed, left-drag looks around, Esc leaves.

With **Show while building** (on by default) the 3D view draws the
splats as they train, about once a second: a blur at first, then
sharper as Gaussians grow and settle. The view can be turned and flown
meanwhile; when training ends the finished splats replace the picture
(on failure or cancel, the view goes back to what it showed).

Splats give photographic views (thin parts, foliage, reflections) but no
surface: measure on the dense cloud or the model. *File > Export Gaussian
Splats…* writes the standard `.ply` (SuperSplat, Postshot, Blender
add-ons) or `.splat` (web viewers).

Needs an NVIDIA GPU, `uv sync --extra splats` and the CUDA toolkit
(`nvcc`) the first time, when gsplat builds its GPU code (a few minutes,
then cached). On WSL: `sudo apt install cuda-toolkit-12-8` from NVIDIA's
`wsl-ubuntu` repository.

## Enhance Photos (AI)

*Workflow > Enhance Photos (AI)…* makes a new set of the photos (the
originals are never changed, the EXIF is kept), in one of two branches:

- **Geometric**, used by the next Align Photos and the dense cloud: only
  steps that do not invent detail are offered: evening out exposure and
  colour across the photos (a gain per photo, in linear light, to the
  set's median), lifting dark photos (CLAHE on lightness) and denoising.
- **Visual**, used only by Build Texture: anything, including deblurring
  and super-resolution ×2 / ×4. Build Texture scales the cameras to the
  bigger photos; its dialog chooses which photos to use.

A network that invents detail invents it differently in each photo, and
those differences become false matches and false geometry; hence the two
branches. The geometric branch can be forced to use the risky steps, to
test them.

Networks (weights downloaded once from their authors' GitHub releases
into `~/.cache/hylomorph/models`, each under its own licence): SCUNet
(Apache-2.0) and Restormer (MIT) for real noise, Restormer for motion or
defocus blur, Real-ESRGAN ×2 / ×4 (BSD-3-Clause) and SwinIR ×4
(Apache-2.0). Big photos are processed in overlapping tiles, so any size
fits the GPU. The dialog previews the steps on a crop of one photo.

When the chunk is aligned, the result is **checked against the
alignment**: for pairs of photos that see the same points, SIFT matches
on the originals and on the enhanced photos are compared with the
epipolar geometry of the known cameras. Fewer matches that agree means
the enhancement made the photos disagree (`enhancement.json` in the set's
folder keeps the numbers, models and licences).

*Tools > Compare Enhancements…* is the experiment: the same photos
reconstructed once per variant (A control, B denoise, C deblur,
D super-resolution ×2, E ×4, F illumination, G a combination), all from
the same work size and with the same alignment (and dense) settings. Per
variant: features, verified matches, cameras aligned, reprojection
error, tie points, track length, dense points, times and GPU memory of
the enhancement; and against the control's cloud, or an independent
reference in the same coordinates, the Chamfer distance, RMSE,
completeness and accuracy (each variant brought onto the control by a
similarity on the camera centres). Each variant is aligned several times
and the median run shown with the range: COLMAP can align half the
photos on one run and all of them on the next, with the same photos, so
one run says nothing about an enhancement; the verified matches do not
vary and are the steadiest measure. Written as CSV and JSON. More points
is not more accuracy: only the distances to an independent reference say
that.

Needs `uv sync --extra ai` (PyTorch, spandrel) and, for the check,
`--extra vision` (OpenCV). It is a node of the graph, a batch job and
the `enhance` step of the command line.

## Photometric stereo

*Workflow > Photometric Stereo…* gives the fine shape of a surface (a
coin, a carving, an inscription, a fabric) from photos taken with the
camera still and the light moved around: a normal map, the albedo (the
colour without shading) and a height map. Each photo's light direction
comes from a light file (`.lp`, as RTI and Meshroom use: `photo x y z` a
line; or JSON) or from a chrome sphere placed in the shot (its centre
and radius in pixels). The surface should be matte: shadows and
highlights are left out per pixel, but shiny materials break it.

## Measurements: profiles, areas, volumes, contour lines

In the map view (*Show Map…*, or opening an orthomosaic), the *Measure*
row draws on the map: click adds a point, double-click or Enter
finishes, right-click takes the last point back, Esc cancels; drag still
pans.

- *Distance / Profile*: a polyline's length, and with a DEM the profile
  under it (chart with a hover readout, length over the ground, climb and
  descent, slope), exported as CSV.
- *Area / Volume*: a polygon's area and perimeter; with a DEM its area
  over the ground and the volume above (cut) and below (fill) a base: a
  plane fitted to the heights along the outline (a stockpile on sloping
  ground), their mean, the lowest of them or a typed level. It warns when
  part of the polygon has no heights. Exported as CSV.
- *Contour Lines…*: every interval (a round value is proposed), every
  n-th line major, after smoothing the DEM a few cells; drawn on the map
  and exported as DXF (3D polylines at their heights, layers
  CONTOUR_MAJOR / CONTOUR_MINOR) or GeoJSON (with the EPSG). Marching
  squares on the DEM (averaged to at most 2 M cells), lines simplified.

Checked against shapes with known answers (a 78.5 m³ cone on a tilted
ground: within 1 %); on the test site's DEM (4221 × 2761 cells) a volume
takes 0.7 s and contours 0.4 s.

## Sections (plans and vertical sections)

*Tools > Sections…* opens a panel, docked at the side of the window or
floating as a window of its own (drag its title bar out). A cutting plane
moves through the model, and the section it makes is drawn beside it as
it moves:

- **Nothing is invented.** The cut is the exact intersection of the plane
  with the model's triangles (closed outlines, a wall cut through both
  faces, are filled: poché), or without a model the dense-cloud points in
  a thin band of the plane. Beyond the cut the model is drawn as seen from
  far away, paler with distance, in grey or the photos' colours.
- **Horizontal** sections (plans) at any height (shown over the ground)
  and **vertical** ones along any line: its direction (*Along walls* turns
  it along the main walls, again across them), its position, and the side
  it is looked at from. In a plan, *Draw on plan* makes a vertical section
  by clicking its two ends; each section is marked on the others.
- In the 3D view the plane shows where it is, with the cut line on the
  model, and the near side of the model can be hidden.
- **Building elements.** *Recognise elements (AI)…* labels walls, doors,
  windows, floor and ground, roofs and vegetation, from the photos
  (DINOv2 features fused from every photo that sees a point, named by
  SigLIP) and the shape (normals, height over the ground, colour for
  vegetation). Doors and windows are also found as holes in the flat
  walls: down to the ground a door, over a sill a window; a gap open at
  the top is a ruin, not an opening. The section is then coloured by
  element, and doors (leaf and swing) and windows (panes) that the plane
  crosses are drawn with their symbols; in a vertical section openings
  cut show head and sill, openings beyond show in elevation.
- **Coloured by what is cut** even before the AI: from the shape alone
  an upright face is wall, flat and low floor, flat and high roof,
  green vegetation. *Hide vegetation* (on by default) leaves trees and
  bushes out of the cut and the beyond. After *Recognise elements* the
  photos' labels replace the shape's where they are known.
- **Stacked plan.** Many parallel plans (by default every 0.10 m from
  0.30 m to 2.40 m over the ground; for a vertical section, as many
  slices along its looking direction) are laid on one drawing: grey shows
  how many of the cuts pass each place, and what at least *keep* of them
  cross (walls, which go all the way up) is drawn as straightened, filled
  outlines, a simplified architectural plan. Furniture, clutter, slopes
  and noise cross few cuts and drop out. Exported as SVG and DXF too.
- Export: SVG to a paper scale (1:20 to 1:1000), with the beyond as a
  picture, and DXF (R12, a layer per element: CUT_WALL, CUT_DOOR…,
  SYMBOL_DOOR…), in metres when the scale is known.

Sections are kept with the chunk. Recognising elements needs `uv sync
--extra ai` and the dense cloud; it reuses the photo features of Detect
Materials (and they serve it later).

## Batch Process

*Workflow > Batch Process* runs a list of jobs unattended, as in
Metashape.

**Jobs:**

- Align Photos
- Build Dense Cloud
- Build Model
- Clean Model
- Build Texture
- Build DEM
- Build Orthomosaic
- Analyse Precision
- Export DEM / Orthomosaic (to a folder)
- Save Project

**Settings.** Each job has its own settings in a property list, with the
same options as the stage's dialog. A job applies to all chunks or only
the active one. You can untick a job to skip it, reorder jobs, and save or
load the list as JSON.

**Running.**

- Jobs run in order: each job runs over its chunks before the next job
  starts.
- The batch never opens a dialog.
- If a job cannot run on a chunk (for example Build Texture with no model),
  or it fails, the batch skips that chunk's later jobs and carries on with
  the other chunks.
- At the end, a report lists every step as done, failed (with the reason)
  or skipped.
- Cancelling a step stops the batch.

## AI models (MCP)

`hylomorph mcp` is an [MCP](https://modelcontextprotocol.io) server: an AI
model such as Claude can open projects, add photos, run steps, follow
them and read their logs. Install it with `pip install 'hylomorph[mcp]'`,
then add it to the client. *AI > Connect an AI Model* shows the exact
lines for this installation, for example:

```
claude mcp add hylomorph -- hylomorph mcp
```

**Where the work happens.**

- With the window open, turn on *AI > Allow AI Control*: the model works
  in that window, in front of you, and the status bar shows when it is
  connected. It is off at every start. Replacing a project with unsaved
  changes asks you first.
- With no window open, the server starts a Hylomorph without a window and
  ends it when it ends.
- With the window open but control not allowed, the model is told to ask
  you; no second Hylomorph is started behind your back.

**Tools:** `status`, `new_project`, `open_project`, `save_project`,
`add_photos`, `list_steps`, `run_steps`, `wait`, `cancel`, `log`, and
`screenshot` (the 3D view, window only). Steps are the batch's jobs, with
the same settings (`list_steps`), and run the same way: in the background,
with progress, Cancel and the memory checks of any stage.

The link is a socket on 127.0.0.1 with a token kept in a file only you can
read (`~/.local/state/hylomorph/automation.json`).

## Processing graph

The **Graph Editor** tab of the bottom dock (*Workflow > Processing
Graph*, Ctrl+G) shows the active chunk's processing as linked nodes, as in
Meshroom and Blender.

**Nodes and links.** Each stage is a node: a header coloured by category
(input, alignment, dense, mesh, texture, maps, export, custom), a strip
with its state (and its progress while it runs), its output socket on the
right and its input socket on the left, and its settings as fields you
change on the node itself (a list opens a menu, a tick box toggles, a
number opens a spin box). The arrow in the header (or H, or a double
click) folds a node to its header; the eye shows its result in the 3D
view. To link, drag from an output socket to an input socket; dragging a
linked input away unhooks it. Tab or Shift+A (or a right click on the
canvas) opens *Add Node*, with a search field; F fits the graph; the
middle button pans. Only matching data can be linked: photos, tie points,
dense cloud, model, DEM, orthomosaic. The link also decides
where a node takes its data from:

- *Build Model*: from the dense cloud or the tie points.
- *Build DEM*: from the dense cloud or the model.
- *Build Orthomosaic*: onto the DEM, the model, or a plane from the tie
  points.

**Inspector.** Selecting a node shows:

- its engine (one per stage for now; the slot is there for other
  engines);
- its settings, which you can edit;
- its last results, and its *node id*: a hash of the node's engine and
  settings and everything upstream.

**States.** Each node has a coloured strip:

- green: done;
- amber: outdated, because its settings changed, something upstream
  changed, or a stage upstream ran again;
- grey: not run;
- blue: running.

The state comes from the processing record. It therefore also covers work
done from the usual dialogs, and it follows undo. A node edited by hand
after it ran is flagged.

**Computing.** *Compute* runs the selected node, plus whatever upstream of
it is not done. *Compute All* runs every node that is not done. Both skip
what is already done, which plays the role of Meshroom's cache, and run as
a batch.

**Starting a graph.**

- *New Graph* offers four templates:
  - 3D model;
  - light model (Clean Model);
  - drone map (DEM, orthomosaic and precision);
  - quick orthomosaic (onto a plane, right after aligning).
- *From what was done* builds the graph from the processing record.
- *Save as Template…* adds the current graph to *New Graph* (kept in
  `~/.config/hylomorph/templates`).

Graphs are kept with the chunk, and can be saved and loaded as
`.hylgraph` files.

**Custom nodes.** A Python file in `~/.config/hylomorph/plugins`
(`%APPDATA%\hylomorph\plugins` on Windows, or a folder in
`HYLOMORPH_PLUGINS`) adds a step to the graph, *Batch Process* and the
command line. It defines a `NODE` dict (name, input and output types,
settings with their defaults) and `run(context, settings, progress)`,
which reads the chunk's files from `context` and returns the dense cloud
or model it wrote. *Workflow > Custom Nodes* opens the folder and writes
an example (*Thin Dense Cloud*). A plugin is ordinary Python running with
your rights: only install files you trust.

A chunk keeps one result per stage, so each stage appears once in a graph:
no parallel branches such as two dense clouds.

## Processing flow: record, report, replay, compare

Every stage that changes a chunk is recorded with the chunk, step by step.
For each step the record keeps:

- the stage, and the engine and version that ran it (for example COLMAP
  through pycolmap 4.x);
- the exact settings and the random seed (fixed, also passed to COLMAP);
- when it ran and how long it took;
- the result's metrics: cameras aligned, reprojection error, points,
  faces, resolution, coverage…

Other edits are recorded too, as manual steps. Examples: deleting points,
moving the region or the ground, or importing masks. Setting the scale and
choosing photo copies can be replayed. Because the record lives in the
chunk, undo and redo keep it in step with the current result.

**File > Export Processing Report** writes two files into a folder:

- `*.hylflow`: a JSON flow file with every original photo (name, size,
  pixels, camera, SHA-256), every step, the software environment
  (versions, GPU, driver, git commit) and the final numbers. It also holds
  a *flow id*: a hash of the photos plus the steps and their settings.
- `*_report.html`: one self-contained page, with the 3D view, the
  orthomosaic and DEM previews, the photos and their fingerprints, each
  step's settings and results, the software used, and how to reproduce
  the result.

**File > Replay Processing Flow** runs the flow again on the same photos.

1. Start a new project and choose the flow file.
2. Choose the folder with the original photos. They are matched by
   fingerprint, so names may differ.
3. The replayable steps run as a batch, with the recorded settings and
   seeds.

Manual steps are listed but not repeated.

**Tools > Compare Flows** puts two flows side by side and writes an HTML
page. It shows whether both used the same photos and the same flow, which
settings differ step by step, and every result with its relative change
and time. Use it to check that a replay matches, or that a new setting or
engine gives a better result.

A replay matches closely, but not bit for bit. Matching samples at random
(the seed is fixed), and GPU and multi-threaded work varies slightly
between runs and machines.

On the sample set (110 photos), the flow ran Align, Dense (Low), Model,
DEM and Orthomosaic in 6 min. Replayed in a new project, it gave the same
flow id. The results differed by:

| Result | Difference |
| --- | --- |
| Reprojection error | 0.04 % |
| Tie points | 0.4 % |
| Dense points | 0.2 % |
| Model faces | 0.2 % |

## Ground control points and checkpoints

The *Control* tab (bottom dock) ties the model to surveyed points, as
Metashape's Reference pane: a drone's GPS puts it within metres, ground
control within centimetres.

- *Import…* reads a CSV (or text) of label, X, Y, Z[, accuracy]: comma,
  semicolon, tab or spaces; headers and `#` comments skipped; decimal
  commas with `;`. Coordinates are projected (an EPSG code: UTM, ETRS89…),
  WGS 84 latitude/longitude/height (converted to UTM) or local metres.
- *Place on Photos…* opens the photos that see the marker. Placement is
  guided: when the photos have GPS, the surveyed coordinates already show
  where the marker should be (a dashed ring; ~3 px off on the test site),
  and after two placements the model itself predicts it on the rest.
  Click places, right-click removes, wheel zooms.
- Each marker is a *control* marker (fixes the model) or a *checkpoint*
  (only measured: the honest accuracy). Double-click the type to switch;
  untick to leave a marker out.
- *Update* triangulates every marker from its placements, fits the model
  to the control markers (scale, rotation, position) and fills the table:
  error in X, Y, Z and total (m) and in photo pixels, with the control and
  checkpoint RMSE under it. The fit then gives the model its real size
  and the map system: DEMs and orthomosaics come out in the markers'
  coordinates (EPSG) instead of the GPS.
- *Optimize Cameras* adjusts the camera poses and calibration (focal,
  principal point, distortion) with the control markers held at their
  surveyed positions, weighted as Metashape's defaults (placement 0.5 px
  against tie points 1 px). It removes the bending ("doming") a GPS-only
  alignment can keep. It writes a new alignment version (undo goes back);
  rebuild the dense cloud on it for the best accuracy.
- *Export Errors…* writes the table as CSV. Markers are drawn in the 3D
  view (green control, blue checkpoints).

Tested on the 154-photo drone site with eight simulated markers (tie
points with 1 cm survey noise and 0.4 px placement noise): control RMSE
2.4 cm, checkpoints 3.2 cm. With sixteen markers and the camera distortion deliberately
spoiled (k1 + 0.05, cameras re-adjusted to it) the checkpoints went from
2.5 cm to 0.9 cm after *Optimize Cameras*, the same as the unspoiled
model; it takes ~5 s.

## Several chunks: align and merge

A project holds several chunks (two flights, two days, inside and
outside). In the Workspace tree the active chunk is in bold; double-click
a chunk to make it active, right-click to add, rename, duplicate or
remove one (all undoable). *Workflow > Add Chunk* adds an empty one.

- *Align Chunks…* puts chunks in a reference chunk's frame (scale,
  rotation, shift) from photos both aligned (the same files), markers
  with the same label placed in both, or their georeference when both
  are in one map system. Pairs far off are left out of the fit; the RMS
  of the rest is shown.
- *Merge Chunks…* makes a new chunk: every photo once, one alignment (the
  cameras and tie points of all in the reference frame, a photo aligned
  in several chunks kept from the first), the dense clouds together and
  the markers joined by label. DEM, orthomosaic, model and texture are
  then built on it as on any chunk.

Tested by splitting the 154-photo site into two overlapping chunks
(photos 1–100 and 61–154) aligned separately: aligned by cameras, the 34
photos both aligned fit with 2.7 mm RMS (by georeference the scale
differs 0.5 %, the GPS's own error); the merged chunk has 121 cameras and
42,701 tie points at 0.32 px.

## Export: LAS / LAZ, PLY, XYZ, 3D Tiles

- *File > Export Points…*: the dense cloud or the tie points in map
  coordinates (ground control or GPS map system, else the upright local
  frame) as LAS 1.2 (millimetre steps, RGB, the EPSG as GeoKeys and a
  `.prj`), LAZ (compressed: 660 k points in 0.5 s, 4.9 MB), PLY (double
  precision, normals) or XYZ text.
- *File > Export Tiled Model…*: the textured model as Cesium 3D Tiles 1.1:
  a quadtree of glTF tiles, leaves with the full mesh and the texture
  (one JPEG shared by all tiles), parents simplified with the colours
  baked; `tileset.json` placed on the globe (ECEF) when the model is in
  UTM, local otherwise. Opens in CesiumJS, Cesium ion, QGIS 3.34+ and the
  Unreal / Unity Cesium plug-ins.
- Contour lines as DXF / GeoJSON, from the map view (see Measurements);
  DEM and orthomosaic as GeoTIFF as before.

## Accuracy report (PDF)

*File > Accuracy Report…* writes `<chunk>_report.pdf`, as Metashape's
processing report, with Qt alone (no extra packages):

- Survey data: photos and aligned cameras, flying altitude (camera height
  over what each photo sees), ground resolution, coverage area, tie
  points, projections, track length, reprojection error, the map system;
  an image-overlap map (each photo's footprint cast on the ground it
  sees, counted per cell, 1 … 9+) with the camera stations.
- Camera calibration per camera model: the parameters in original photo
  pixels and a lens-distortion plot.
- Camera locations against the photos' GPS (X, Y, Z, XY, total RMSE) and
  a map of the errors (arrows XY, colour Z), when the model is in UTM.
- Ground control and checkpoints (from the *Control* tab): per-marker
  errors in cm, RMSE per kind and a map.
- Products (dense cloud, model, DEM, orthomosaic, with previews) and the
  processing steps with their settings.

On the 154-photo test site it takes about a second (5 A4 pages).

## Real size (scale)

After Align Photos, if the photos carry GPS (drones, phones), the scale
is set automatically from a robust fit between the aligned camera
positions and their GPS — the Quality tab shows it, with its accuracy.
*Tools > Scale & Orient from GPS…* also levels the model (up vertical,
north +Y) and drops the ground grid under it. Without GPS, use *Measure
Distance* (D): click two points, then *Tools > Set Scale from
Measurement…* and type the real length. Distances, surface sizes and
areas are then shown in metres.

## Texture

Build Texture picks one photo per face (quality vs. a penalty for every
seam with its neighbours, so patches are large), then evens out the
photos' exposure and white balance (one gain per photo and channel,
robust least squares where photos overlap) and levels what is left at
each seam with a smooth per-vertex correction (Waechter et al. 2014).
*Texture count: Automatic* uses as many texture pages (up to 8) as it
takes to keep the photos' full resolution; the OBJ gets one material per
page. Faces no photo sees take the mesh's vertex colour.

## Materials (AI)

*AI > Detect Materials* (needs the `ai` extra and the dense cloud) labels
the model with materials such as metal, wood, sand, soil, gravel, stone,
brick, plaster, concrete, roof tiles, glass and vegetation:

1. Every aligned photo goes through DINOv2, which describes each small
   patch's texture. The dense cloud is grouped into sites (a few cm), and
   each site gets the weighted mean of what the photos that really see it
   say (depth-tested, favouring close, frontal views).
2. The sites are grouped into textures, and SigLIP 2 names each one by
   comparing crops of it with text ("rusty metal", "weathered wood
   planks", "sand"…). It assumes a drone photo when the cameras fly above
   the model.
3. Corrections take a few clicks. In the *Materials* panel, pick the
   right material, then *Paint Material* (P) over a few spots of it, or
   select points and *Assign Selection*. Then click *Reclassify*: a small
   classifier learns from your examples and labels everything again. A
   texture you correct follows your examples everywhere it appears.

*Colour by Material* shows the result; darker means less sure. Materials
can be added, renamed or re-typed. Every edit is an undo step. Labels
stay valid after cleaning or refining the cloud, since each point takes
the label of the nearest site.

On the test drone set (148 photos, 660k points) detection takes about
a minute on an RTX 4080. Reclassifying takes about 3 s. The first run
downloads the models once (~5 GB) into `~/.cache/huggingface`.

### PBR textures

*Build PBR Textures…* (Materials panel or AI menu) makes one tileable
texture set per material, at real-world scale, for Blender's Principled
BSDF. The set has `basecolor.png`, `normal.png` (OpenGL, as Blender
expects), `roughness.png` and a 16-bit `height.png`, plus `metallic.png`
for metals and a `material.json` with the size of one repeat in metres:

- **Samples.** The program picks flat, confidently labelled areas seen
  closely and frontally. Each is sampled from the photo onto a square of
  the surface plane, giving an undistorted, fronto-parallel patch of
  known size. When the alignment used reduced copies, the original
  photos are used.
- **Delighting.** Broad shading (sun gradients, soft shadows) is divided
  out, and the samples are matched to the material's median colour.
- **Tiling.** Image quilting joins the samples along minimum-error seams
  and wraps around the edges, so the texture repeats without a border.
  The detail of the photos is kept: on the test drone set (low flight,
  original photos), 2–4 mm per texel and a 2–4 m repeat.
- **Maps.** Height and normal come from the fine detail (dark is
  recessed). Roughness and metallic come from the material's kind, which
  you can change in the panel.

**Limits.** Photos cannot give true albedo or measured gloss. The colour
keeps the day's light and any haze, and roughness is a typical value for
the kind. Materials without a clean flat area seen closely are skipped,
with the reason given. *Show PBR Textures* previews the last set and
opens its folder.

### Export to Blender

*File > Export Model for Blender…* (after Build Model) writes a folder
with:

- `model.glb`: the mesh in metres (when the scale is known), upright,
  with the ground at height 0. There is one glTF PBR material per
  material found (base colour, normal, roughness/metallic), with
  textures at their real repeat size.
- `blender_setup.py`: open it in Blender's Scripting tab and run it, or
  start Blender with `blender --python blender_setup.py`. It imports the
  model and rebuilds each material as a Principled BSDF. The textures
  are box-projected in object space, so there are no UV seams and no
  stretching on slanted walls, and height drives a Bump node. Keep the
  object's scale at 1, because the textures are sized in metres.
- `textures/` and `export.json`: the images, and what was exported.

Each face takes the material of the nearest site, smoothed over
neighbouring faces. Without detected materials, the model is exported
with its vertex colours. Tested with Blender 5.2.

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
| Perspective / orthographic projection | 5 (View > Orthographic) |
| Center view on a point | Right-click (no drag) > Center View Here; Center View, Reset View and the predefined views are in the same menu |
| Resize region | Drag a white corner (the opposite corner stays put; always a box) |
| Move region | Drag the orange center handle, or Move Region tool (G) and drag anywhere |
| Rotate the object | Drag a gimbal ring (red X, green Y, blue Z) |
| Box-select points | Ctrl + left-drag, or Rectangle Selection tool (M) |
| Delete selected points | Delete |
| Toggle cameras / gimbal / region | C / T / R (toolbar or View menu) |
| Navigation tool | V |
| Move the ground grid up/down | Drag an orange handle on its frame (Tools > Ground to Lowest Points snaps it under the model) |
| Pick a surface (wall, ground, roof, trees) | Pick Surface tool (S) and click |
| Mark examples of a material | Paint Material tool (P) and drag (brush size in the Materials panel) |
| Show the model's triangles | W (View > Wireframe) |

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

On Linux, `sh packaging/linux/install.sh` adds Hylomorph Studio to the
applications menu with its icon; it runs this checkout's environment
(or `hylomorph` on the PATH). **Under WSL** run it as root
(`sudo sh packaging/linux/install.sh`): WSLg reads only
`/usr/share/applications`, and then the Windows taskbar shows the
Hylomorph icon instead of the penguin, and the Start menu gets a
*Hylomorph Studio* entry. Restart the application to see the icon. On
Windows the icon is `src/hylomorph/resources/branding/hylomorph.ico`.

### Executables for Windows and Linux

`dist/hylomorph-launcher-windows.exe` and `dist/hylomorph-launcher-linux`
are small (~75 MB) single-file launchers: each carries the application
(its wheel) and [uv](https://docs.astral.sh/uv/). The first run opens a
window and installs, once, the heavy part into the user's folder
(`%LOCALAPPDATA%\Hylomorph` on Windows, `~/.local/share/hylomorph` on
Linux): Python 3.12, PyTorch built for the CUDA of the machine's NVIDIA
driver (or for the CPU without one), COLMAP, Open3D and OpenCV, a few GB
downloaded into uv's cache. Later runs start the application at once; a
launcher carrying a new version installs it again (quick: from the
cache). The AI models (SAM 2, SigLIP 2…) download on first use, as
always.

```bash
uv run --no-project --python 3.12 --with pyinstaller python packaging/launcher/build.py   # Linux launcher
sh packaging/launcher/build_windows.sh   # Windows launcher, from WSL with uv installed on Windows
```

`hylomorph-launcher --reinstall` installs again from scratch, `--where`
prints the install folder, other arguments go to `hylomorph` (e.g.
`hylomorph-launcher-linux process photos/ -o out.hyl`);
`HYLOMORPH_LAUNCHER_CONSOLE=1` installs in the console, without a window.
On Windows PyPI has COLMAP only without CUDA: everything works except
Build Dense Cloud with COLMAP.

To enable the reconstruction stages (each menu entry is disabled with a
tooltip explaining what it needs until its extra is installed):

```bash
uv sync --extra colmap        # Align Photos (CPU, any platform)
uv sync --extra colmap-cuda   # also Build Point Cloud (needs an NVIDIA GPU;
                               # conflicts with the colmap extra — pick one)
uv sync --extra mesh          # also Build Model (Open3D, CPU, any platform)
uv sync --extra ai            # also Detect Materials and Enhance Photos (PyTorch CUDA, ~3 GB)
uv sync --extra vision        # video import, exposure brackets, panoramas, calibration,
                              # markers (OpenCV + its own ffmpeg)
```

`colmap` and `colmap-cuda` both provide the `pycolmap` import but are
different PyPI distributions — install one or the other, not both.

**Node panel.** Beside the graph, the selected node's tabs: *Attributes*
(engine and every setting), *Log* (of its run now, or its last run, kept
up to date), *Statistics* (its results), *Status* (state, node id, engine
version, time, outputs) and *Documentation*.

## Task Manager and Script Editor

**Task Manager** (bottom dock) lists every stage run: queued, running,
done, failed, stopped or skipped, with its node, chunk, time, where it ran
(LOCAL, or FARM for jobs sent to a render farm) and a progress bar. Stop
cancels the running stage and the rest of its batch; a double click shows
the node in the Graph Editor; *Open Log* opens its log file.

**Script Editor** (bottom dock) runs Python inside the application, with
`window`, `project`, `chunk`, `graph`, `editor`, `compute("Build Model",
…)`, `np` and `hylomorph` at hand. Ctrl+Enter runs the script or the
selected lines; *Examples* has a few to start from; the script is kept
between sessions. It is ordinary Python running with your rights.

## Command line (no window)

The same stages as *Batch Process*, run without a window — on a server,
in a script, on a render farm:

```bash
# a new project from photos (files or folders), aligned, dense cloud, model, texture
uv run hylomorph process photos/ -o site.hyl
# chosen steps and settings
uv run hylomorph process photos/ -o site.hyl --steps align,dense,dem,ortho \
    --set align.accuracy=Medium --set dense.quality=Low
# a batch saved from Workflow > Batch Process, on a saved project
uv run hylomorph run site.hyl --batch jobs.json --json results.json
uv run hylomorph jobs        # every job kind and setting, with the allowed values
```

Steps: `align`, `dense`, `model`, `clean`, `refine`, `texture`, `dem`,
`ortho`, `precision`, `cameras`, and custom nodes by name
(`thin-dense-cloud`). The project is saved at the end and opens in the
application with everything in it. `-q` prints only the summary,
`--native-log` adds COLMAP's own log. Exit status 0 when every step was
done, 1 when one failed.

**Render farm.** *Workflow > Submit Batch to Render Farm…* writes the batch
and the farm's files next to the project: Deadline (CommandLine job,
submitted with `deadlinecommand`), SLURM (`submit.sbatch`, submitted with
`sbatch`) or a plain `run.sh` / `run.bat`. The farm machines need
Hylomorph installed and the project at the same path.

## Development

The logo is vector (`src/hylomorph/resources/branding`: `logo.svg`,
`logo-dark.svg`, the symbol `mark.svg`, and the icon as PNGs and `.ico`),
traced from `docs/branding/logo-source.png` by
`uv run --with potracer python tools/vectorize_logo.py`.

```bash
uv sync --extra dev
uv run pytest       # test suite (runs headless via QT_QPA_PLATFORM=offscreen)
uv run ruff check .
uv run mypy src
```

## License

Hylomorph Studio is free software under the [GNU General Public License v3.0 or later](LICENSE): you may use, study, share and change it; versions you distribute must stay under the same licence, with their source.
