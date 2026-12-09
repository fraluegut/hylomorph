"""Structure-from-Motion via PyCOLMAP: feature extraction, matching, mapping.

Requires the optional `colmap` extra (`pip install hylomorph[colmap]`), which
in turn needs a working COLMAP/PyCOLMAP installation with its native
dependencies. `is_available()` must be checked before calling `align_photos`.
"""

from __future__ import annotations

import hashlib
import json
import shutil
import sqlite3
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Self

import numpy as np

from hylomorph.core.chunk import Chunk, PhotoSet, ReconstructionStatus, staged_names
from hylomorph.core.exceptions import EngineNotAvailableError
from hylomorph.core.image import AlignmentStatus, Image
from hylomorph.core.paths import is_slow_mount, link_or_copy
from hylomorph.engines.cancel import CancelToken, check, colmap_token

ProgressCallback = Callable[[str], None]

#: Longest-edge pixel size images are downscaled to before feature extraction,
#: mirroring Metashape's Highest/High/Medium/Low/Lowest accuracy presets.
#: -1 means no downscale (original resolution).
ACCURACY_PRESETS: dict[str, int] = {
    "Highest": -1,
    "High": 3200,
    "Medium": 1600,
    "Low": 800,
    "Lowest": 400,
}

#: Pair preselection (Metashape's term): which image pairs get matched.
#: Exhaustive is O(n²) — every pair; fine up to a couple of hundred photos.
#: Vocabulary tree: each photo is matched with the photos that look most
#: like it (image retrieval, as Meshroom does), for big unordered sets.
PAIR_PRESELECTION = ("Auto", "Exhaustive", "Sequential", "Reference (GPS)", "Vocabulary tree")
#: Auto picks exhaustive below this many photos (when there is no GPS),
#: the vocabulary tree above it.
AUTO_EXHAUSTIVE_LIMIT = 250
#: Photos each photo is matched with by the vocabulary tree.
VOCAB_TREE_NEIGHBOURS = 50
#: COLMAP's vocabulary tree (Flickr 100K images, 32K words: up to ~10 000 photos),
#: downloaded once into the user's cache.
VOCAB_TREE_URL = "https://github.com/colmap/colmap/releases/download/3.11.1/vocab_tree_faiss_flickr100K_words32K.bin"

#: Lens model per camera group. Auto reads it from the photos (EXIF focal
#: length in 35 mm terms, image shape); the others force it.
CAMERA_MODELS = ("Auto", "Standard", "Fisheye", "Spherical (360°)")
#: A 35 mm-equivalent focal length under this is a fisheye (an ultra-wide
#: rectilinear lens is rarely under 14 mm).
FISHEYE_35MM = 13.0
#: Auto uses GPS-based (spatial) matching when at least this share of
#: photos carry GPS coordinates.
AUTO_GPS_FRACTION = 0.8
SEQUENTIAL_OVERLAP = 25

MAPPERS = ("Incremental", "Global")

#: Photo groups smaller than this get a simpler lens model: with few
#: photos, extra distortion terms overfit instead of helping.
MIN_PHOTOS_FOR_FULL_LENS_MODEL = 20


def is_available() -> bool:
    try:
        import pycolmap  # noqa: F401
    except ImportError:
        return False
    return True


@dataclass
class AlignmentSettings:
    """User-facing knobs for feature extraction, matching and mapping,
    mirroring Metashape's Align Photos dialog."""

    accuracy: str = "High"
    max_num_features: int = 8192
    pair_preselection: str = "Auto"
    mapper: str = "Incremental"
    camera_model: str = "Auto"


@dataclass
class SparsePointCloud:
    """XYZ + RGB points (and optional normals), as numpy arrays — not
    persisted on the Chunk. Used for both the sparse and the dense cloud;
    a dense cloud has millions of points, so never hold it as Python
    lists of tuples."""

    xyz: np.ndarray = field(default_factory=lambda: np.zeros((0, 3), dtype=np.float64))
    rgb: np.ndarray = field(default_factory=lambda: np.zeros((0, 3), dtype=np.uint8))
    normals: np.ndarray | None = None
    #: COLMAP point3D ids (tie points only), to delete points from the model.
    ids: np.ndarray | None = None

    def __post_init__(self) -> None:
        self.xyz = np.asarray(self.xyz, dtype=np.float64).reshape(-1, 3)
        self.rgb = np.asarray(self.rgb, dtype=np.uint8).reshape(-1, 3)
        if self.normals is not None:
            self.normals = np.asarray(self.normals, dtype=np.float64).reshape(-1, 3)
            if self.normals.shape[0] != self.xyz.shape[0]:
                self.normals = None
        if self.ids is not None:
            self.ids = np.asarray(self.ids, dtype=np.int64).reshape(-1)
            if self.ids.shape[0] != self.xyz.shape[0]:
                self.ids = None

    def __len__(self) -> int:
        return int(self.xyz.shape[0])

    def subset(self, selector: np.ndarray) -> SparsePointCloud:
        """Points picked by a boolean mask or an index array."""
        return SparsePointCloud(
            xyz=self.xyz[selector],
            rgb=self.rgb[selector],
            normals=self.normals[selector] if self.normals is not None else None,
            ids=self.ids[selector] if self.ids is not None else None,
        )


@dataclass
class CameraPose:
    """One aligned photo's pose, in COLMAP world coordinates (camera axes:
    x right, y down, z forward), for drawing camera frustums."""

    image_name: str
    center: tuple[float, float, float]
    world_from_cam: list[list[float]]  # 3x3 rotation
    width: int
    height: int
    focal: float


@dataclass
class AlignmentResult:
    cameras_aligned: int
    cameras_total: int
    sparse_point_count: int
    database_path: Path
    sparse_path: Path
    #: The model in use (sparse_path/0) and the photo folder it was computed from.
    model_dir: Path | None = None
    image_dir: Path | None = None
    mean_reprojection_error: float = 0.0
    mean_track_length: float = 0.0
    points_per_image: dict[str, int] = field(default_factory=dict)
    point_cloud: SparsePointCloud = field(default_factory=SparsePointCloud)
    camera_poses: list[CameraPose] = field(default_factory=list)


#: Seconds between the pictures of an alignment in progress.
PREVIEW_EVERY = 1.0
#: About this many snapshots of the model over a whole alignment.
PREVIEW_SNAPSHOTS = 60


@dataclass
class LiveAlignment:
    """The model so far, while the mapper adds photos."""

    cloud: SparsePointCloud
    poses: list[CameraPose]
    registered: int
    total: int


class _LiveMapping:
    """The mapper writes a snapshot of its model every `every` photos
    it adds (the model itself is out of reach from Python while it runs:
    the binding that would expose it keeps the interpreter locked);
    after each photo, the newest snapshot not yet sent is read and sent,
    at most every PREVIEW_EVERY seconds. Once the main model is done the
    mapper tries the photos left over, in small models it mostly throws
    away: a snapshot far smaller than the biggest one sent is not shown."""

    def __init__(self, folder: Path, total: int, send: Callable[[LiveAlignment], None]) -> None:
        self.folder = Path(folder)
        self.folder.mkdir(parents=True, exist_ok=True)
        self.total = total
        self.every = max(1, total // PREVIEW_SNAPSHOTS)
        self.send = send
        self.last = 0.0
        self.sent: str | None = None
        self.biggest = 0

    def __call__(self) -> None:
        if time.monotonic() - self.last < PREVIEW_EVERY:
            return
        snapshots = sorted(p for p in self.folder.iterdir() if p.is_dir())
        if not snapshots or snapshots[-1].name == self.sent:
            return
        import pycolmap

        newest = snapshots[-1]
        try:
            model = pycolmap.Reconstruction(str(newest))
        except Exception:  # noqa: BLE001 - a snapshot that cannot be read is skipped
            return
        self.sent, self.last = newest.name, time.monotonic()
        for old in snapshots[:-1]:
            shutil.rmtree(old, ignore_errors=True)
        registered = model.num_reg_images()
        if registered < 0.8 * self.biggest:
            return
        self.biggest = max(self.biggest, registered)
        self.send(LiveAlignment(_points_of(model), _camera_poses(model), registered, self.total))


def _points_of(reconstruction) -> SparsePointCloud:
    items = list(reconstruction.points3D.items())
    return SparsePointCloud(
        xyz=np.array([pt.xyz for _, pt in items], dtype=np.float64).reshape(-1, 3),
        rgb=np.array([pt.color for _, pt in items], dtype=np.uint8).reshape(-1, 3),
        ids=np.array([pid for pid, _ in items], dtype=np.int64),
    )


def load_alignment(model_dir: Path) -> tuple[SparsePointCloud, list[CameraPose]] | None:
    """Tie points and camera poses of a saved COLMAP model (when a project
    is reopened or an undo goes back to it), or None if it's not on disk."""
    if not model_dir.is_dir() or not is_available():
        return None
    import pycolmap

    try:
        reconstruction = pycolmap.Reconstruction(model_dir)
    except Exception:  # noqa: BLE001 — a damaged model just means "not available"
        return None
    return _points_of(reconstruction), _camera_poses(reconstruction)


def write_without_points(model_dir: Path, point_ids: np.ndarray, output_dir: Path) -> int:
    """Copy of the model in `model_dir` minus the given tie points, written
    to `output_dir` (the original model stays as it was, for undo)."""
    import pycolmap

    reconstruction = pycolmap.Reconstruction(model_dir)
    removed = 0
    for pid in np.asarray(point_ids, dtype=np.int64).tolist():
        if reconstruction.exists_point3D(pid):
            reconstruction.delete_point3D(pid)
            removed += 1
    output_dir.mkdir(parents=True, exist_ok=True)
    reconstruction.write(output_dir)
    return removed


def _camera_poses(reconstruction) -> list[CameraPose]:
    poses = []
    for img in reconstruction.images.values():
        cam_from_world = img.cam_from_world()
        world_from_cam = cam_from_world.rotation.matrix().T
        cam = img.camera
        poses.append(
            CameraPose(
                image_name=img.name,
                center=tuple(float(v) for v in img.projection_center()),
                world_from_cam=world_from_cam.tolist(),
                width=int(cam.width),
                height=int(cam.height),
                focal=float(cam.mean_focal_length()),
            )
        )
    return poses


def lens_model(images: list[Image], choice: str = "Auto") -> str:
    """COLMAP camera model for one camera group.

    Fisheye lenses get a fisheye model (equidistant projection with
    distortion); spherical 360° photos (2:1 equirectangular images) the
    spherical model; other lenses the standard pinhole with radial and
    tangential distortion, simplified for small groups (extra terms
    overfit with few photos).
    """
    first = images[0]
    w, h = first.width or (first.exif.width or 0), first.height or (first.exif.height or 0)
    if choice == "Spherical (360°)" or (
        choice == "Auto" and w and h and abs(w / h - 2.0) < 0.01 and w >= 2000
    ):
        return "EQUIRECTANGULAR"
    f35 = first.exif.focal_length_35mm
    if choice == "Fisheye" or (choice == "Auto" and f35 and f35 < FISHEYE_35MM):
        return (
            "OPENCV_FISHEYE"
            if len(images) >= MIN_PHOTOS_FOR_FULL_LENS_MODEL
            else "SIMPLE_RADIAL_FISHEYE"
        )
    return "OPENCV" if len(images) >= MIN_PHOTOS_FOR_FULL_LENS_MODEL else "SIMPLE_RADIAL"


def vocab_tree(report: ProgressCallback, cache_dir: Path | None = None) -> Path:
    """COLMAP's vocabulary tree file, downloaded once into the cache."""
    import urllib.request

    folder = cache_dir or Path.home() / ".cache" / "hylomorph"
    path = folder / VOCAB_TREE_URL.rsplit("/", 1)[1]
    if path.exists() and path.stat().st_size > 0:
        return path
    folder.mkdir(parents=True, exist_ok=True)
    report("Downloading COLMAP's vocabulary tree (once, about 10 MB)…")
    partial = path.with_suffix(".part")
    with urllib.request.urlopen(VOCAB_TREE_URL, timeout=60) as response, partial.open("wb") as out:
        shutil.copyfileobj(response, out, length=1 << 20)
    partial.replace(path)
    return path


def _camera_groups(chunk: Chunk, names: dict[str, str]) -> list[list[str]]:
    """Staged names grouped by physical camera + lens setting, so each
    group shares one set of intrinsics (focal, distortion). Estimating
    them separately per photo — what one COLMAP camera per image means —
    is much less stable and was the main cause of poor alignments."""
    groups: dict[tuple, list[str]] = {}
    for image in chunk.images.values():
        exif = image.exif
        key = (
            exif.camera_make,
            exif.camera_model,
            round(exif.focal_length_mm, 2) if exif.focal_length_mm else None,
            image.width,
            image.height,
        )
        groups.setdefault(key, []).append(names[image.id])
    return [sorted(g) for g in groups.values()]


class _DatabaseProgress:
    """Reports how many photos COLMAP has finished, by polling its
    database from a side thread: extracting all photos in one call is far
    faster than one call per photo, but gives no callback of its own."""

    def __init__(
        self, database_path: Path, table: str, total: int, label: str, report: ProgressCallback
    ):
        self._path, self._table, self._total, self._label = database_path, table, total, label
        self._report = report
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._start = time.monotonic()

    def __enter__(self) -> Self:
        self._thread.start()
        return self

    def __exit__(self, *exc) -> None:
        self._stop.set()
        self._thread.join()

    def _count(self) -> int | None:
        if not self._path.exists():
            return None
        try:
            with sqlite3.connect(f"file:{self._path}?mode=ro", uri=True, timeout=0.2) as db:
                return int(db.execute(f"SELECT COUNT(*) FROM {self._table}").fetchone()[0])
        except sqlite3.Error:
            return None

    def _run(self) -> None:
        last = -1
        while not self._stop.wait(1.0):
            done = self._count()
            if done is None or done == last:
                continue
            last = done
            done = min(done, self._total)
            elapsed = time.monotonic() - self._start
            eta = (
                f", ~{elapsed / done * (self._total - done):.0f}s remaining"
                if 0 < done < self._total
                else ""
            )
            self._report(
                f"{self._label}: {done}/{self._total} photos ({elapsed:.0f}s elapsed{eta})…"
            )


def _pose_prior_count(database_path: Path) -> int:
    try:
        with sqlite3.connect(f"file:{database_path}?mode=ro", uri=True) as db:
            return int(db.execute("SELECT COUNT(*) FROM pose_priors").fetchone()[0])
    except sqlite3.Error:
        return 0


def _choose_pairing(chunk: Chunk, settings: AlignmentSettings, database_path: Path) -> str:
    choice = settings.pair_preselection
    gps_photos = sum(1 for img in chunk.images.values() if img.exif.gps_latitude is not None)
    if choice == "Auto":
        if chunk.photo_count > 30 and gps_photos >= AUTO_GPS_FRACTION * chunk.photo_count:
            choice = "Reference (GPS)"
        elif chunk.photo_count > AUTO_EXHAUSTIVE_LIMIT:
            choice = "Vocabulary tree"
        else:
            choice = "Exhaustive"
    if choice == "Reference (GPS)" and _pose_prior_count(database_path) == 0:
        choice = "Exhaustive"
    return choice


#: Written beside an alignment's database: what its features and matches
#: were made from, so a later alignment of the same photos can start
#: from them instead of from an empty database.
REUSE_FILE = "reuse.json"


def _reuse_keys(
    chunk: Chunk,
    settings: AlignmentSettings,
    names: dict[str, str],
    image_dir: Path,
    mask_dir: Path | None,
) -> dict[str, str]:
    """Fingerprints of what decides the features (the photo files, their
    size, the key points, the lens model, masks, chessboard calibrations)
    and, on top of those, the matches (the pair preselection and what
    Auto picks it from). Equal fingerprints, equal database."""

    def digest(value: object) -> str:
        return hashlib.sha256(json.dumps(value, sort_keys=True, default=str).encode()).hexdigest()

    photos = []
    for name in sorted(names.values()):
        try:
            stat = (image_dir / name).stat()
            photos.append((name, stat.st_size, int(stat.st_mtime)))
        except OSError:
            photos.append((name, -1, -1))
    masks = []
    if mask_dir is not None and mask_dir.is_dir():
        masks = sorted(
            (p.name, p.stat().st_size, hashlib.sha256(p.read_bytes()).hexdigest()[:16])
            for p in mask_dir.iterdir()
        )
    features = digest(
        {
            "version": 1,
            "image_dir": str(image_dir),
            "photos": photos,
            "max_image_size": ACCURACY_PRESETS.get(settings.accuracy, -1),
            "max_num_features": settings.max_num_features,
            "camera_model": settings.camera_model,
            "masks": masks,
            "calibrations": chunk.lens_calibrations,
        }
    )
    gps = sum(1 for img in chunk.images.values() if img.exif.gps_latitude is not None)
    matches = digest(
        {
            "features": features,
            "pairing": settings.pair_preselection,
            "photos": chunk.photo_count,
            "gps": gps,
            "vocab": VOCAB_TREE_NEIGHBOURS,
            "sequential": SEQUENTIAL_OVERLAP,
        }
    )
    return {"features": features, "matches": matches}


def _reusable_database(workspace_dir: Path, keys: dict[str, str]) -> tuple[Path, str] | None:
    """The newest earlier alignment beside this one whose database can be
    reused: (its folder, "matches" or "features")."""
    best: tuple[Path, str] | None = None
    candidates = sorted(
        (d for d in workspace_dir.parent.iterdir() if d.is_dir() and d != workspace_dir),
        key=lambda d: d.name,
        reverse=True,
    )
    for folder in candidates:
        try:
            saved = json.loads((folder / REUSE_FILE).read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if not (folder / "database.db").is_file():
            continue
        if saved.get("matches") == keys["matches"]:
            return folder, "matches"
        if best is None and saved.get("features") == keys["features"]:
            best = (folder, "features")
    return best


def _drop_matches(database_path: Path) -> None:
    with sqlite3.connect(database_path) as db:
        db.execute("DELETE FROM matches")
        db.execute("DELETE FROM two_view_geometries")


def align_photos(
    chunk: Chunk,
    workspace_dir: Path,
    staging_dir: Path,
    progress: ProgressCallback | None = None,
    settings: AlignmentSettings | None = None,
    photo_set: PhotoSet | None = None,
    cancel_token: CancelToken | None = None,
    extend: Path | None = None,
    preview: Callable[[LiveAlignment], None] | None = None,
) -> AlignmentResult:
    """Run COLMAP feature extraction, matching and SfM.

    With `extend` (an earlier alignment's workspace), photos are added to
    that alignment instead of starting again: its database is copied, so
    features are extracted and pairs matched only for what is new, and
    the mapper starts from its model, registering the new photos into it
    (Meshroom's "augment reconstruction"). The cameras already aligned
    are held fixed, so the frame, region, scale and markers stay valid.

    `workspace_dir` is a new, versioned folder for this alignment (database
    and model); earlier alignments stay untouched for undo. The photos come
    from `photo_set` (a reduced copy) if given, else the originals, linked
    or copied into `staging_dir`, which is shared between alignments.
    Mutates `chunk.images[*].alignment_status` and `chunk.camera_count_aligned`
    in place. If given, `progress` is called with a short human-readable
    message before each stage — this function does not log on its own so
    it stays usable from both the GUI and a future CLI.

    `preview`: called about every PREVIEW_EVERY seconds while the
    incremental mapper adds photos, with the model so far (LiveAlignment).
    """
    report = progress or (lambda _msg: None)
    settings = settings or AlignmentSettings()

    if not is_available():
        raise EngineNotAvailableError(
            "pycolmap is not installed. Install it with: pip install hylomorph[colmap]"
        )
    import pycolmap

    if chunk.photo_count == 0:
        raise ValueError("Chunk has no photos to align")

    report(f"Preparing workspace for {chunk.photo_count} photo(s)…")
    workspace_dir.mkdir(parents=True, exist_ok=True)
    database_path = workspace_dir / "database.db"
    sparse_path = workspace_dir / "sparse"
    # Stale outputs from an earlier alignment: a new database means new
    # features with the current settings; dense results belong to the old
    # model's coordinate frame.
    for stale in (
        database_path,
        workspace_dir / "database.db-wal",
        workspace_dir / "database.db-shm",
    ):
        stale.unlink(missing_ok=True)
    for stale_dir in (sparse_path, workspace_dir / "dense"):
        shutil.rmtree(stale_dir, ignore_errors=True)
    sparse_path.mkdir()
    previous_model = None
    if extend is not None:
        previous_model = Path(extend) / "sparse" / "0"
        if not (Path(extend) / "database.db").exists() or not previous_model.is_dir():
            raise ValueError(f"No alignment to add photos to in {extend}")
        shutil.copyfile(Path(extend) / "database.db", database_path)
        if settings.mapper == "Global":
            report(
                "Adding photos uses the incremental method (the global one always starts from scratch)."
            )

    if photo_set is not None:
        names = dict(photo_set.files)
        missing = [img.path.name for img in chunk.images.values() if img.id not in names]
        if missing:
            raise ValueError(
                f"The photo set '{photo_set.label}' has no copy of {len(missing)} photo(s) added after it "
                f"was made (e.g. {missing[0]}). Create it again, or align with the original photos."
            )
        image_dir = Path(photo_set.directory)
        report(f"Using the photo set '{photo_set.label}' ({image_dir}).")
    else:
        names = staged_names(chunk)
        image_dir = _stage_images(chunk, names, staging_dir, report, cancel_token)
    total = chunk.photo_count
    check(cancel_token)

    mask_dir = None
    if chunk.masks_dir and chunk.masks_enabled:
        from hylomorph.reconstruction import masks as photo_masks

        mask_dir = workspace_dir / "masks"
        count = photo_masks.write_colmap_masks(
            chunk,
            chunk.masks_dir,
            mask_dir,
            {name: image_id for image_id, name in names.items()},
            image_dir,
        )
        if count:
            report(f"Applying masks to {count} photo(s): no tie points in masked areas.")
        else:
            mask_dir = None

    # -- an earlier alignment of the same photos: start from its database
    keys = _reuse_keys(chunk, settings, names, image_dir, mask_dir)
    reused = _reusable_database(workspace_dir, keys) if extend is None else None
    if reused is not None:
        source, level = reused
        shutil.copyfile(source / "database.db", database_path)
        if level == "features":
            _drop_matches(database_path)
            report(f"Reusing the features of {source.name} (same photos and key points).")
        else:
            report(
                f"Reusing the features and matches of {source.name} "
                "(same photos, key points and pairs): straight to structure-from-motion."
            )

    # -- features: one call per camera group (all photos at once is far
    # faster than one call per photo, and each group gets ONE shared camera)
    extraction_options = pycolmap.FeatureExtractionOptions()
    extraction_options.max_image_size = ACCURACY_PRESETS.get(settings.accuracy, -1)
    extraction_options.sift.max_num_features = settings.max_num_features

    groups = _camera_groups(chunk, names)
    by_name = {names[img.id]: img for img in chunk.images.values()}
    existing = _existing_images(database_path)
    todo = [[n for n in group if n not in existing] for group in groups]
    new_count = sum(len(g) for g in todo)
    if extend is not None:
        if new_count == 0:
            raise ValueError(
                "No new photos to add: every photo of the chunk is already in the alignment."
            )
        report(f"Adding {new_count} photo(s) to the alignment of {total - new_count}.")
    if new_count:
        report(
            f"Extracting SIFT features from {new_count} photos "
            f"({len(groups)} camera group(s), shared lens calibration per group)…"
        )
    start = time.monotonic()
    calibrated_groups = fixed_groups = 0
    with _DatabaseProgress(database_path, "keypoints", total, "Extracting SIFT features", report):
        for group, new in zip(groups, todo, strict=True):
            if not new and extend is not None:
                continue
            reader_options = pycolmap.ImageReaderOptions()
            model = lens_model([by_name[n] for n in group], settings.camera_model)
            reader_options.camera_model = model
            calibration = _calibration_for(chunk, by_name[group[0]], image_dir / group[0])
            if calibration is not None:
                cal, params = calibration
                model = reader_options.camera_model = "OPENCV"
                reader_options.camera_params = ",".join(f"{v:.10g}" for v in params)
                calibrated_groups += 1
                fixed_groups += int(cal.fixed)
                report(
                    f"{len(group)} photo(s) use the chessboard calibration ({cal.photos} photos, "
                    f"{cal.rms:.2f} px){', held fixed' if cal.fixed else ', refined by the alignment'}."
                )
            camera_mode = pycolmap.CameraMode.SINGLE
            known = [existing[n] for n in group if n in existing]
            if known:  # photos of a camera already calibrated in the alignment: the same camera
                reader_options.existing_camera_id = known[0]
                camera_mode = pycolmap.CameraMode.AUTO
            if model != "OPENCV" and model != "SIMPLE_RADIAL":
                report(
                    f"{len(group)} photo(s) with a {model.replace('_', ' ').lower()} lens model."
                )
            if not new:
                continue  # reused: only the calibrations above were needed
            if mask_dir is not None:
                reader_options.mask_path = str(mask_dir)
            pycolmap.extract_features(
                database_path,
                image_dir,
                image_names=new,
                camera_mode=camera_mode,
                reader_options=reader_options,
                extraction_options=extraction_options,
                cancellation_token=colmap_token(cancel_token),
            )
            check(cancel_token)
    if new_count:
        report(f"Feature extraction done ({time.monotonic() - start:.0f}s elapsed).")

    # -- matching
    pairing = _choose_pairing(chunk, settings, database_path)
    match_start = time.monotonic()
    if reused is not None and reused[1] == "matches":
        pairing = "reused"
    elif pairing == "Reference (GPS)":
        report("Matching each photo with its GPS neighbours (reference preselection)…")
        pairing_options = pycolmap.SpatialPairingOptions()
        pairing_options.min_num_neighbors = 20
        pycolmap.match_spatial(
            database_path,
            pairing_options=pairing_options,
            cancellation_token=colmap_token(cancel_token),
        )
    elif pairing == "Vocabulary tree":
        try:
            tree = vocab_tree(report)
        except OSError as exc:
            report(
                f"The vocabulary tree could not be downloaded ({exc}); matching sequentially instead."
            )
            pairing = "Sequential"
        else:
            report(
                f"Matching each photo with the {VOCAB_TREE_NEIGHBOURS} that look most like it (vocabulary tree)…"
            )
            pairing_options = pycolmap.VocabTreePairingOptions()
            pairing_options.vocab_tree_path = str(tree)
            pairing_options.num_images = min(VOCAB_TREE_NEIGHBOURS, max(total - 1, 1))
            pycolmap.match_vocabtree(
                database_path,
                pairing_options=pairing_options,
                cancellation_token=colmap_token(cancel_token),
            )
    if pairing == "Sequential":
        report(
            f"Matching each photo with the next {SEQUENTIAL_OVERLAP} in file-name order (sequential)…"
        )
        pairing_options = pycolmap.SequentialPairingOptions()
        pairing_options.overlap = SEQUENTIAL_OVERLAP
        pycolmap.match_sequential(
            database_path,
            pairing_options=pairing_options,
            cancellation_token=colmap_token(cancel_token),
        )
    elif pairing not in ("Reference (GPS)", "Vocabulary tree", "reused"):
        report(
            f"Matching all {total * (total - 1) // 2:,} photo pairs (exhaustive) — no per-pair progress…"
        )
        pycolmap.match_exhaustive(database_path, cancellation_token=colmap_token(cancel_token))
    check(cancel_token)
    if pairing != "reused":
        report(f"Matching done ({time.monotonic() - match_start:.0f}s elapsed).")
    if extend is None:
        (workspace_dir / REUSE_FILE).write_text(json.dumps(keys), encoding="utf-8")

    # -- mapping
    map_start = time.monotonic()
    if settings.mapper == "Global" and previous_model is None:
        report("Running global Structure-from-Motion (GLOMAP) — no percentage available…")
        reconstructions = pycolmap.global_mapping(database_path, image_dir, sparse_path)
    else:
        report(
            "Running incremental Structure-from-Motion — the slow step; COLMAP gives no "
            "percentage here…"
        )
        mapper_options = pycolmap.IncrementalPipelineOptions()
        if fixed_groups and fixed_groups == len(groups):
            mapper_options.ba_refine_focal_length = False
            mapper_options.ba_refine_principal_point = False
            mapper_options.ba_refine_extra_params = False
        elif fixed_groups:
            report("Some cameras have no calibration: every lens is refined by the alignment.")
        if previous_model is not None:
            # the cameras already aligned stay where they are: the frame,
            # region, scale and markers of the alignment stay valid
            mapper_options.fix_existing_frames = True
        watch = (
            _LiveMapping(workspace_dir / "snapshots", total, preview)
            if preview is not None
            else None
        )
        if watch is not None:
            mapper_options.snapshot_path = str(watch.folder)
            mapper_options.snapshot_frames_freq = watch.every
        try:
            reconstructions = pycolmap.incremental_mapping(
                database_path,
                image_dir,
                sparse_path,
                options=mapper_options,
                input_path=previous_model or "",
                next_image_callback=watch,
                cancellation_token=colmap_token(cancel_token),
            )
        finally:
            if watch is not None:
                shutil.rmtree(watch.folder, ignore_errors=True)
    check(cancel_token)
    report(f"Structure-from-Motion done ({time.monotonic() - map_start:.0f}s elapsed).")

    if not reconstructions:
        report("No reconstruction produced — alignment failed for all cameras.")
        for image in chunk.images.values():
            image.alignment_status = AlignmentStatus.FAILED
        chunk.sparse_cloud_status = ReconstructionStatus.FAILED
        return AlignmentResult(
            0, chunk.photo_count, 0, database_path, sparse_path, image_dir=image_dir
        )

    best = max(reconstructions.values(), key=lambda rec: rec.num_reg_images())
    if len(reconstructions) > 1:
        sizes = sorted((rec.num_reg_images() for rec in reconstructions.values()), reverse=True)
        report(
            f"COLMAP split the photos into {len(reconstructions)} separate models "
            f"({', '.join(map(str, sizes))} cameras); keeping the largest. "
            "More overlap between photos would join them."
        )
    # Keep only the best model, as sparse/0, so later stages never pick a
    # smaller partial model by directory order.
    shutil.rmtree(sparse_path)
    (sparse_path / "0").mkdir(parents=True)
    best.write(sparse_path / "0")

    name_to_image = {names[img.id]: img for img in chunk.images.values()}
    aligned_names = {img.name for img in best.images.values()}
    for name, image in name_to_image.items():
        image.alignment_status = (
            AlignmentStatus.ALIGNED if name in aligned_names else AlignmentStatus.FAILED
        )

    points_per_image = {img.name: img.num_points3D for img in best.images.values()}
    for name, image in name_to_image.items():
        image.feature_count = points_per_image.get(name, 0)

    points = list(best.points3D.values())
    errors = np.fromiter((pt.error for pt in points), dtype=np.float64, count=len(points))
    track_lengths = np.fromiter(
        (pt.track.length() for pt in points), dtype=np.float64, count=len(points)
    )
    point_cloud = _points_of(best)
    mean_error = float(errors.mean()) if errors.size else 0.0
    mean_track = float(track_lengths.mean()) if track_lengths.size else 0.0

    chunk.camera_count_aligned = len(aligned_names)
    chunk.sparse_point_count = best.num_points3D()
    chunk.mean_reprojection_error = mean_error
    chunk.mean_track_length = mean_track
    chunk.sparse_cloud_status = ReconstructionStatus.BUILT

    report(
        f"Done: {len(aligned_names)}/{chunk.photo_count} cameras aligned, "
        f"{best.num_points3D():,} sparse points, mean reprojection error {mean_error:.2f}px, "
        f"{best.num_cameras()} lens calibration(s)."
    )

    return AlignmentResult(
        cameras_aligned=len(aligned_names),
        cameras_total=chunk.photo_count,
        sparse_point_count=best.num_points3D(),
        database_path=database_path,
        sparse_path=sparse_path,
        model_dir=sparse_path / "0",
        image_dir=image_dir,
        mean_reprojection_error=mean_error,
        mean_track_length=mean_track,
        points_per_image=points_per_image,
        point_cloud=point_cloud,
        camera_poses=_camera_poses(best),
    )


def _calibration_for(chunk: Chunk, image: Image, staged: Path):
    """(calibration, OPENCV parameters at the staged photo's size) for a
    photo, when the chunk has a chessboard calibration of its camera."""
    if not chunk.lens_calibrations:
        return None
    from hylomorph.reconstruction.lens_calibration import LensCalibration

    try:
        from PIL import Image as PILImage

        with PILImage.open(staged) as pil:
            width, height = pil.size
    except OSError:
        width, height = image.width, image.height
    for entry in chunk.lens_calibrations:
        cal = LensCalibration.from_json(entry)
        full = cal.matches(
            image.exif.camera_make,
            image.exif.camera_model,
            image.width or width,
            image.height or height,
        )
        params = cal.scaled_to(width, height) if full else None
        if params is not None:
            return cal, params
    return None


def _existing_images(database_path: Path) -> dict[str, int]:
    """Photo name -> camera id of the photos already in a database (with
    features), for adding photos to an alignment."""
    if not database_path.exists():
        return {}
    try:
        with sqlite3.connect(f"file:{database_path}?mode=ro", uri=True) as db:
            rows = db.execute(
                "SELECT images.name, images.camera_id FROM images JOIN keypoints ON keypoints.image_id = images.image_id"
            ).fetchall()
    except sqlite3.Error:
        return {}
    return {name: int(camera) for name, camera in rows}


def _stage_images(
    chunk: Chunk,
    names: dict[str, str],
    image_dir: Path,
    report: ProgressCallback,
    cancel_token: CancelToken | None,
) -> Path:
    """Put every photo into one folder, as COLMAP needs.

    Local photos are symlinked. Photos on a Windows drive seen from WSL
    (/mnt/c/…) are copied once instead: that mount is many times slower
    to read than the Linux disk, and COLMAP reads every photo several
    times (features, undistortion, texturing).
    """
    image_dir.mkdir(parents=True, exist_ok=True)
    wanted = set(names.values())
    for entry in image_dir.iterdir():
        if entry.name not in wanted:  # photos removed from the chunk since last run
            entry.unlink()

    to_copy: list[tuple[Image, Path]] = []
    for image in chunk.images.values():
        target = image_dir / names[image.id]
        source = image.path.resolve()
        if target.is_symlink() and target.resolve() != source:
            target.unlink()
        if target.exists() or target.is_symlink():
            continue
        if is_slow_mount(source):
            to_copy.append((image, target))
        else:
            link_or_copy(target, source)

    started = time.monotonic()
    for i, (image, target) in enumerate(to_copy, start=1):
        check(cancel_token)
        report(
            f"Copying photos from the Windows drive: {i}/{len(to_copy)} photos ({time.monotonic() - started:.0f}s elapsed)…"
        )
        partial = target.with_name(target.name + ".part")
        shutil.copyfile(image.path, partial)
        partial.replace(target)
    return image_dir
