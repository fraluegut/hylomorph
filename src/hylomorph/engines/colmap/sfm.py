"""Structure-from-Motion via PyCOLMAP: feature extraction, matching, mapping.

Requires the optional `colmap` extra (`pip install hylomorph[colmap]`), which
in turn needs a working COLMAP/PyCOLMAP installation with its native
dependencies. `is_available()` must be checked before calling `align_photos`.
"""

from __future__ import annotations

import shutil
import sqlite3
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Self

import numpy as np

from hylomorph.core.chunk import Chunk, ReconstructionStatus
from hylomorph.core.exceptions import EngineNotAvailableError
from hylomorph.core.image import AlignmentStatus, Image
from hylomorph.core.paths import is_slow_mount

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
PAIR_PRESELECTION = ("Auto", "Exhaustive", "Sequential", "Reference (GPS)")
#: Auto picks exhaustive below this many photos (when there is no GPS).
AUTO_EXHAUSTIVE_LIMIT = 250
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


@dataclass
class SparsePointCloud:
    """XYZ + RGB points (and optional normals), as numpy arrays — not
    persisted on the Chunk. Used for both the sparse and the dense cloud;
    a dense cloud has millions of points, so never hold it as Python
    lists of tuples."""

    xyz: np.ndarray = field(default_factory=lambda: np.zeros((0, 3), dtype=np.float64))
    rgb: np.ndarray = field(default_factory=lambda: np.zeros((0, 3), dtype=np.uint8))
    normals: np.ndarray | None = None

    def __post_init__(self) -> None:
        self.xyz = np.asarray(self.xyz, dtype=np.float64).reshape(-1, 3)
        self.rgb = np.asarray(self.rgb, dtype=np.uint8).reshape(-1, 3)
        if self.normals is not None:
            self.normals = np.asarray(self.normals, dtype=np.float64).reshape(-1, 3)
            if self.normals.shape[0] != self.xyz.shape[0]:
                self.normals = None

    def __len__(self) -> int:
        return int(self.xyz.shape[0])

    def subset(self, selector: np.ndarray) -> SparsePointCloud:
        """Points picked by a boolean mask or an index array."""
        return SparsePointCloud(
            xyz=self.xyz[selector],
            rgb=self.rgb[selector],
            normals=self.normals[selector] if self.normals is not None else None,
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
    mean_reprojection_error: float = 0.0
    mean_track_length: float = 0.0
    points_per_image: dict[str, int] = field(default_factory=dict)
    point_cloud: SparsePointCloud = field(default_factory=SparsePointCloud)
    camera_poses: list[CameraPose] = field(default_factory=list)


def staged_names(chunk: Chunk) -> dict[str, str]:
    """Image id -> file name used inside the COLMAP workspace.

    COLMAP needs every photo in one folder, so two photos with the same
    file name from different folders (DSC_0001.JPG from two cameras or
    two days) would collide; those get their image id as a prefix.
    """
    counts: dict[str, int] = {}
    for image in chunk.images.values():
        counts[image.path.name] = counts.get(image.path.name, 0) + 1
    return {
        image.id: image.path.name if counts[image.path.name] == 1 else f"{image.id}_{image.path.name}"
        for image in chunk.images.values()
    }


def best_model_dir(workspace_dir: Path) -> Path | None:
    """The sparse model dense stereo and texturing should use.
    `align_photos` keeps only the best model, written to sparse/0."""
    model = workspace_dir / "sparse" / "0"
    return model if model.is_dir() else None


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

    def __init__(self, database_path: Path, table: str, total: int, label: str, report: ProgressCallback):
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
            eta = f", ~{elapsed / done * (self._total - done):.0f}s remaining" if 0 < done < self._total else ""
            self._report(f"{self._label}: {done}/{self._total} photos ({elapsed:.0f}s elapsed{eta})…")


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
            choice = "Sequential"
        else:
            choice = "Exhaustive"
    if choice == "Reference (GPS)" and _pose_prior_count(database_path) == 0:
        choice = "Exhaustive"
    return choice


def align_photos(
    chunk: Chunk,
    workspace_dir: Path,
    progress: ProgressCallback | None = None,
    settings: AlignmentSettings | None = None,
) -> AlignmentResult:
    """Run COLMAP feature extraction, matching and SfM.

    `workspace_dir` is the chunk's data directory (project_data/sparse/<chunk_id>).
    Every run starts from a clean database and model (features from an
    earlier run with other settings would otherwise be silently reused).
    Mutates `chunk.images[*].alignment_status` and `chunk.camera_count_aligned`
    in place. If given, `progress` is called with a short human-readable
    message before each stage — this function does not log on its own so
    it stays usable from both the GUI and a future CLI.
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
    for stale in (database_path, workspace_dir / "database.db-wal", workspace_dir / "database.db-shm"):
        stale.unlink(missing_ok=True)
    for stale_dir in (sparse_path, workspace_dir / "dense"):
        shutil.rmtree(stale_dir, ignore_errors=True)
    sparse_path.mkdir()

    names = staged_names(chunk)
    image_dir = _stage_images(chunk, names, workspace_dir / "images", report)
    total = chunk.photo_count

    # -- features: one call per camera group (all photos at once is far
    # faster than one call per photo, and each group gets ONE shared camera)
    extraction_options = pycolmap.FeatureExtractionOptions()
    extraction_options.max_image_size = ACCURACY_PRESETS.get(settings.accuracy, -1)
    extraction_options.sift.max_num_features = settings.max_num_features

    groups = _camera_groups(chunk, names)
    report(
        f"Extracting SIFT features from {total} photos "
        f"({len(groups)} camera group(s), shared lens calibration per group)…"
    )
    start = time.monotonic()
    with _DatabaseProgress(database_path, "keypoints", total, "Extracting SIFT features", report):
        for group in groups:
            reader_options = pycolmap.ImageReaderOptions()
            reader_options.camera_model = (
                "OPENCV" if len(group) >= MIN_PHOTOS_FOR_FULL_LENS_MODEL else "SIMPLE_RADIAL"
            )
            pycolmap.extract_features(
                database_path,
                image_dir,
                image_names=group,
                camera_mode=pycolmap.CameraMode.SINGLE,
                reader_options=reader_options,
                extraction_options=extraction_options,
            )
    report(f"Feature extraction done ({time.monotonic() - start:.0f}s elapsed).")

    # -- matching
    pairing = _choose_pairing(chunk, settings, database_path)
    match_start = time.monotonic()
    if pairing == "Reference (GPS)":
        report("Matching each photo with its GPS neighbours (reference preselection)…")
        pairing_options = pycolmap.SpatialPairingOptions()
        pairing_options.min_num_neighbors = 20
        pycolmap.match_spatial(database_path, pairing_options=pairing_options)
    elif pairing == "Sequential":
        report(f"Matching each photo with the next {SEQUENTIAL_OVERLAP} in file-name order (sequential)…")
        pairing_options = pycolmap.SequentialPairingOptions()
        pairing_options.overlap = SEQUENTIAL_OVERLAP
        pycolmap.match_sequential(database_path, pairing_options=pairing_options)
    else:
        report(f"Matching all {total * (total - 1) // 2:,} photo pairs (exhaustive) — no per-pair progress…")
        pycolmap.match_exhaustive(database_path)
    report(f"Matching done ({time.monotonic() - match_start:.0f}s elapsed).")

    # -- mapping
    map_start = time.monotonic()
    if settings.mapper == "Global":
        report("Running global Structure-from-Motion (GLOMAP) — no percentage available…")
        reconstructions = pycolmap.global_mapping(database_path, image_dir, sparse_path)
    else:
        report(
            "Running incremental Structure-from-Motion — the slow step; COLMAP gives no "
            "percentage here…"
        )
        reconstructions = pycolmap.incremental_mapping(database_path, image_dir, sparse_path)
    report(f"Structure-from-Motion done ({time.monotonic() - map_start:.0f}s elapsed).")

    if not reconstructions:
        report("No reconstruction produced — alignment failed for all cameras.")
        for image in chunk.images.values():
            image.alignment_status = AlignmentStatus.FAILED
        chunk.sparse_cloud_status = ReconstructionStatus.FAILED
        return AlignmentResult(0, chunk.photo_count, 0, database_path, sparse_path)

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
        image.alignment_status = AlignmentStatus.ALIGNED if name in aligned_names else AlignmentStatus.FAILED

    points_per_image = {img.name: img.num_points3D for img in best.images.values()}
    for name, image in name_to_image.items():
        image.feature_count = points_per_image.get(name, 0)

    points = list(best.points3D.values())
    errors = np.fromiter((pt.error for pt in points), dtype=np.float64, count=len(points))
    track_lengths = np.fromiter((pt.track.length() for pt in points), dtype=np.float64, count=len(points))
    point_cloud = SparsePointCloud(
        xyz=np.array([pt.xyz for pt in points], dtype=np.float64).reshape(-1, 3),
        rgb=np.array([pt.color for pt in points], dtype=np.uint8).reshape(-1, 3),
    )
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
        mean_reprojection_error=mean_error,
        mean_track_length=mean_track,
        points_per_image=points_per_image,
        point_cloud=point_cloud,
        camera_poses=_camera_poses(best),
    )


def _stage_images(chunk: Chunk, names: dict[str, str], image_dir: Path, report: ProgressCallback) -> Path:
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
            target.symlink_to(source)

    started = time.monotonic()
    for i, (image, target) in enumerate(to_copy, start=1):
        report(f"Copying photos from the Windows drive: {i}/{len(to_copy)} photos ({time.monotonic() - started:.0f}s elapsed)…")
        partial = target.with_name(target.name + ".part")
        shutil.copyfile(image.path, partial)
        partial.replace(target)
    return image_dir
