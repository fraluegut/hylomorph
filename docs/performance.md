# Performance: measurements and plan

How long processing takes, what was measured, what changed because of
it, and what comes next. The aim: processing as fluid as possible, a
window that never blocks, and something to look at within minutes.

All measurements: the Abrevadero set (907 photos, 24 MP, 5 cameras),
RTX 4080 (16 GB), 16 threads, pycolmap 4.2.1.

## Alignment

| Variant | Features + matching | Structure-from-motion | Total | Cameras | Reproj. | Cameras moved* |
|---|---|---|---|---|---|---|
| Incremental, 8192 key points, live preview | 6.5 min | 47 min | 54 min | 897 | 1.13 px | reference |
| Global (GLOMAP), 8192 | 6.5 min | 17 min | 24 min | 906 | 1.48 px | 0.43 % |
| Global (GLOMAP), 4096 | 3.7 min | 9.7 min | 13.4 min | 903 | 1.61 px | 0.15 % |

\* Median distance of each camera from the reference after a similarity
fit, as a share of the scene's size (95th percentile: 0.86 % and 0.38 %).

- GPU bundle adjustment: not available in the pycolmap wheel (Ceres is
  built without CUDA); COLMAP falls back to the CPU.
- Where the time goes: structure-from-motion runs on the CPU and is
  85 % of an incremental alignment; features and matching already run
  on the GPU. The incremental mapper grows almost with the square of
  the photos (fitted exponent 1.8), the global one far less (1.45).
- Photo order: in this set 89 % of consecutive photos overlap strongly
  (median 2,129 shared points), but 33 % of the well-overlapping pairs
  are more than 50 photos apart (coming back to a place). Order is
  meaningful, but loops must be found too.

## Dense cloud (Lowest: 400 px, 6 neighbours, 2 iterations)

| Variant | Time | Points | Covers the reference |
|---|---|---|---|
| As the app does it | 10.6 min | 1.58 M | 100 % |
| 2 patch-match workers on one GPU | 9.7 min | 1.54 M | 81 % (+14 % elsewhere) |
| 3 workers | 9.4 min | 1.49 M | 78 % (+17 %) |
| 800 px undistorted copies, 2 workers | 10.3 min | 1.45 M | 77 % |
| Every second photo as reference | 5.6 min | 0.83 M | 63 % |

The time is the GPU's work per photo (~0.6 s), not reading images:
little to gain inside COLMAP. The GPU draws 63 W of 320 W at this size.

## Memory: the orthomosaic that failed

Build Orthomosaic (26,040 × 8,880 px, 329 photos) failed in the window
with `[Errno 12] Cannot allocate memory` during band 2 of 5. Run alone,
the same map finishes; measured (resident memory of the process):

| Run | Bands × block | Photos decoded | Peak | Time |
| --- | --- | --- | --- | --- |
| As before, alone | 5 × 2048² | 10 | 2.9 GB | 22 min |
| 400 MB budget, 3 allocation failures injected | 18 × 768² | 4 (1 after a failure) | 1.2 GB | 12.6 min |

Both TIFFs are identical, pixel for pixel. (The machine was busier
during the first run: the times do not compare.) The stage never needed
much; it ran inside the window, on top of all the window holds, on a
machine already full (24 GB, other heavy programs). Changes:

- DEM and orthomosaic run in their own process (`engines/isolated.py`):
  their memory is not added to the window's and goes back when they end;
  if the system stops them, the window stays and says why.
- Bands, blocks and photos kept decoded are sized from the memory free
  at the start (`engines/memory.py`); before each block the stage waits
  for the memory it needs, and a block whose allocation fails is redone
  in four smaller ones (down to 256²), keeping fewer photos for a while.
- tifffile kept up to 512 MB of raw tiles before writing: now 32 MB, so
  the file grows as the bands are done.
- A failed stage writes its whole traceback to the Console, its log and
  the session log.
- A watcher warns when the RAM is saturated (save; *Check and Wait*
  goes on once it eases), and a main stage asks before starting on a
  saturated machine. A reference save is kept before each main stage.

## Where our own code stands

From the stage logs: the long stages are COLMAP, GLOMAP, patch-match,
gsplat and PyTorch models (C++/CUDA). Our own Python (Clean Model about
4 min, texture up to 3 min) is already vectorised NumPy. Rewriting it in
Rust or C would save minutes at most, at the cost of native builds on
Windows and Linux and a harder entry for contributors: not now. Numba
for a hot loop, if profiling finds one. Native code may matter later
for interaction (picking and selecting on millions of points), where a
frame must take 16 ms.

## Done

- [x] The window never blocks behind a stage (progress window not modal,
  *Keep Working*, status-bar button).
- [x] Estimates by part, revised while the stage runs; each part learns
  its own correction.
- [x] Guided alignment: Quick (global, 4096) or Precise (incremental,
  8192) with time and reasons; Quick above 250 photos.
- [x] Quick look after import (layer 0): unaligned photos aligned the
  recommended way in the background.
- [x] 3D view: camera photos only on the selected cameras above 150
  (1000 cameras: 90 ms a frame before, 3 ms after).

## Next

1. [x] Reuse features and matches: an alignment with the same photos
   and key-point settings starts from the previous database instead of
   an empty one (saves 3.5–6.5 min per repeat on this set). Same photos,
   size, key points, camera model, masks and lens calibrations reuse the
   features; same pairing as well reuses the matches. A `reuse.json` in
   each alignment folder holds the two keys.
2. [ ] Layer 0 on a subset: every Nth photo in order aligned first, the
   rest added into it (cameras held). Measured: the subset of 303
   photos aligns in 35 s (264 cameras, 1.18 px), but its shape is off
   from the reference by 41 % of the scene (median), and adding the rest
   incrementally with those cameras held took 23 min (885 cameras,
   1.18 px, still 29 % off) — slower and worse than the whole set with
   the global mapper at 4096 (13.4 min, 0.15 %). Not worth it as
   measured; the subset alone may still serve as a rough first look.
3. [ ] Sequential matching with loop detection, chosen automatically
   when consecutive photos overlap (measure against the vocabulary
   tree).
4. [ ] Precise starting from the Quick cameras instead of from scratch
   (measure).
5. [ ] ALIKED + LightGlue (built into pycolmap 4.2.1) with fewer, better
   key points, to shrink the bundle adjustment (measure).
6. [ ] Overlap CPU and GPU stages: prepare the next layer on the CPU
   while the GPU builds the dense cloud.
7. [ ] Keep the undistorted photos between dense runs at the same size.
8. [ ] Later layers reuse earlier ones (dense Lowest after the quick
   look, Precise only when needed); guided mode recommends the next one.
9. [ ] Later, if worth it: VGGT (commercial checkpoint) for an instant
   first look on ~60 photos; OpenMVS for dense (AGPL, external).
