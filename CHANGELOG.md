# Changelog

All notable changes to Hylomorph Studio. Versions follow
[Semantic Versioning](https://semver.org/) written the Python way
([PEP 440](https://peps.python.org/pep-0440/)): `0.1.0b1` is the first beta
of 0.1.0, then `0.1.0b2`…, `0.1.0rc1` and `0.1.0`. While the version starts
with 0, anything may still change between releases, including the `.hyl`
project format.

Each release is a git tag `vX.Y.Z…` on the commit it was made from.

## [Unreleased]

## [0.1.0b2] - 2026-12-09

### Added

- Installers: a light launcher for Windows (setup with Inno Setup) and
  Linux (`.tar.gz`) that installs the application once and starts it;
  built and published by the release workflow on every version tag.
- First start: language (English or Spanish), theme and update checks,
  asked once and kept in Preferences.
- Spanish interface: menus, panels and dialogs translated; the language
  changes without restarting.
- Update checks: a newer release offered at start (betas to betas,
  finals only to finals), with its notes and download.
- Drawing Studio: the model drawn from any view in layers, every object
  as a closed shape, nested and named; every stone of the masonry from
  SAM 2 on zoomed tiles; stratigraphic units by phase and the Harris
  matrix.
- Technical Drawing: an elevation's lines and 45° shadows from an
  orthomosaic, and the lines of the surface from the photo.
- Parametric model: planes and relief maps fitted to a point cloud.
- Documents in tabs (photos, maps, drawings, studios), kept under the
  chunk.
- Material Shading: the textured model lit as metallic/roughness
  materials, with roughness and metallic from the detected materials and
  the PBR textures' normal maps.
- Build Dense Cloud extras, off by default: *Remove reflections* and
  *Fill holes in smooth surfaces* (colours at the average exposure).
- Adaptive point size: points as wide as the gaps between them.
- Region: remove it, or fit it to everything.
- Alignment drawn live while the mapper adds photos.
- Add Photos takes videos (they go to Import Video); the Windows picker
  opens where the application is.
- Session log with crash tracebacks.
- Field capture guide (`docs/guia-de-captura.md`).
- Project files: the GPL-3.0 licence text, contributing guide, security
  policy, issue and pull request templates, README screenshots.
- Watch Gaussian splats form: with *Show while building* (on by default)
  the 3D view draws the splats while they train, once a second, from any
  angle.
- Time estimates while choosing, in every processing dialog: each item of
  the quality, method and model boxes shows what picking it would take,
  and a live total with its parts. New time models for Gaussian splats,
  Enhance Photos (measured per network), Compare Enhancements, Refine
  Mesh, masks, video, panorama, photometric stereo, lens calibration and
  coded targets; Build Model now tells Poisson's face-count levels and
  Delaunay apart. All learn from each run on the PC.
- Resources panel (beside Properties): processor, memory and GPU now and
  over the last two minutes, the project's size on disk by kind (in use
  and earlier versions) with the free space, and what is held in memory.
- The Hylomorph logo, vectorised (SVG for light and dark backgrounds, the
  symbol alone), as the application and window icon, in About and the
  README; icon PNGs and `.ico`; a Linux launcher entry
  (`packaging/linux/install.sh`). The interface's accent is now the
  logo's orange.
- Precision: *Zones: what to do (architecture)*. Half-metre zones of
  walls, roofs and floors by walls judged against a target: within it,
  refine (full-resolution matching would reach it) or needs more photos.
- Sections: cut coloured by element from the shape alone (wall, floor,
  roof, vegetation), *Hide vegetation*, and the *Stacked plan*: many
  parallel cuts laid on one drawing, keeping what most of them cross as a
  simplified plan (SVG and DXF export).
- Vocabulary tree pair preselection (image retrieval) for big unordered
  photo sets; Auto uses it above 250 photos without GPS.
- Lens models: fisheye and spherical (360°), detected from the photos or
  forced.
- Add Photos to Alignment: new photos aligned into an existing alignment,
  the cameras already aligned held fixed.
- Build Model: Delaunay meshing with a graph cut on the cameras' lines of
  sight (as in Meshroom / OpenMVS), next to Poisson.
- Refine Mesh: photo-consistency refinement of the model (normalised
  cross correlation along each vertex's normal), with subdivision.
- Import Video (keyframes: sharpest per stretch, standing still skipped),
  also from the command line.
- Export Cameras: USD, Blender script, Nuke .chan, optionally undistorted
  photos (matchmoving); batch job "Export Cameras".
- Merge Exposure Brackets (exposure fusion) and Build Panorama (stitching).
- Lens calibration from chessboard photos, used by Align Photos.
- Coded targets (AprilTag / ArUco): markers placed automatically, scale
  from their printed size; printable targets.
- Optional `vision` extra: OpenCV and ffmpeg.
- Command line without a window: `hylomorph process` (a new project from
  photos), `hylomorph run` (a batch on a saved project), `hylomorph jobs`.
- Custom nodes: Python plugins add steps to the graph, the batch and the
  command line.
- Graph templates of your own (Save as Template…).
- Submit a batch to a render farm: Deadline, SLURM or a shell script.
- Graph Editor redrawn as in Meshroom and Blender: category headers, typed
  sockets with labels, settings edited on the nodes, folding, eye to show
  a result, Add Node search (Tab / Shift+A), grid, panning; node panel
  with Attributes, Log, Statistics, Status and Documentation.
- Task Manager: every stage run with its state, time, exec mode and
  progress; Stop; jobs sent to a farm listed.
- Script Editor: Python inside the application.
- Gaussian splats: Build Gaussian Splats (gsplat, on the GPU) as a stage,
  graph node, batch job and `splats` command-line step; shown in the 3D
  view rendered from the view's camera; Fly Mode (WASD); export to .ply
  and .splat.
- Enhance Photos (AI): a new photo set in a geometric branch (exposure and
  colour evened out, low light, denoise: SCUNet / Restormer) used by the
  alignment, or a visual branch (also deblur: Restormer; super-resolution:
  Real-ESRGAN ×2 / ×4, SwinIR ×4) used only by the texture, with cameras
  scaled to upscaled photos. Tiled, any photo size; preview; checked
  against the alignment (SIFT matches vs. the known epipolar geometry).
  Graph node, batch job, `enhance` command-line step.
- Sections panel (replaces Floor Plan): horizontal and vertical sections
  through the model drawn live as the plane moves (exact cut of the
  model, closed outlines filled, what is beyond fading with distance);
  plane and cut line in the 3D view; vertical sections drawn on a plan;
  docked or floating; SVG / DXF export.
- Recognise Elements (AI): walls, doors, windows, floor, roofs and
  vegetation from DINOv2 + SigLIP and the shape; doors and windows as
  holes in the walls; sections coloured by element with door and window
  symbols.
- Compare Enhancements: variants A–G reconstructed with the same settings;
  cameras aligned, reprojection error, matches, points, Chamfer / RMSE /
  completeness against the control or an independent reference; each
  variant aligned several times (median and range); CSV/JSON.
- Photometric stereo: normal map, albedo and height map from photos under
  known lights (light file or chrome sphere).

### Changed

- The main window split by area into 17 modules (no change in use).
- Continuous integration on Linux and Windows: ruff (lint and format),
  mypy, the tests with coverage, the package build; a release is
  published only after all of it passes, with notes from this file.
  Dependabot keeps the actions and `uv.lock` up to date.

### Removed

- Floor Plan (walls fitted to the cloud): replaced by Sections.

### Fixed

- Windows: *Free Disk Space* read project paths written with `\` as
  outside the project; links to results fall back to hard links or
  copies when symbolic links need privileges; text files read and
  written as UTF-8.
- Import Video and other menu actions no longer receive the menu's
  checked flag as their first argument (Import Video took it for a
  path).
- Links follow results into a saved project; Build Dense Cloud fails
  loudly when there is nothing to build.
- Ground under sloping or terraced sites (sections, elements): a
  progressive morphological filter instead of one wide opening, which
  sank the ground on slopes and called flat ground "roof".

## [0.1.0b1] - 2026-12-04

First beta. The whole pipeline works end to end on real photos; expect
rough edges and changes.

### Photogrammetry
- Align Photos with COLMAP (incremental) or GLOMAP (global); pair
  preselection Auto / Exhaustive / Sequential / Reference (GPS); shared
  calibration per camera and lens; camera optimization.
- Dense cloud with COLMAP patch-match stereo on the GPU (CUDA), with
  quality presets, progress and time estimates.
- Model by screened Poisson (Open3D) with Metashape-style options; Clean
  Model (adaptive retopology: flat walls, roofs and ground as few
  triangles).
- Mosaic texturing with occlusion tests and colour levelling; PBR
  textures and export to Blender.
- Point cloud cleaning, surface detection (ground, walls, roofs,
  vegetation) and refinement.

### Survey and mapping
- Ground control points and checkpoints (CSV, EPSG / WGS 84 / local),
  georeferencing, accuracy report as PDF, precision map.
- DEM and orthomosaics (from above or any side) as GeoTIFF; map view;
  profiles, areas, volumes and contour lines.
- Floor plans: walls cut at a height above the ground (follows the
  terrain), measured thickness, openings, squared corners; drawn over the
  3D model; SVG and DXF export.
- Several chunks: align and merge.
- Export LAS / LAZ, PLY, XYZ and Cesium 3D Tiles.

### Workflow
- Projects (`.hyl`), undo history with versions, photo sets and copies,
  masks.
- Processing graph (nodes, as in Meshroom), batch processing, processing
  flows that can be recorded, replayed and compared.
- AI material detection.
- Themes, photos panel, native Windows file pickers under WSL.

[Unreleased]: https://github.com/fraluegut/hylomorph/compare/v0.1.0b2...HEAD
[0.1.0b2]: https://github.com/fraluegut/hylomorph/compare/v0.1.0b1...v0.1.0b2
[0.1.0b1]: https://github.com/fraluegut/hylomorph/releases/tag/v0.1.0b1
