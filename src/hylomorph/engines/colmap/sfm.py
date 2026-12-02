"""Structure-from-Motion via PyCOLMAP: feature extraction, matching, mapping.

Requires the optional `colmap` extra (`pip install hylomorph[colmap]`), which
in turn needs a working COLMAP/PyCOLMAP installation with its native
dependencies. `is_available()` must be checked before calling `align_photos`.
"""

from __future__ import annotations

import statistics
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

from hylomorph.core.chunk import Chunk, ReconstructionStatus
from hylomorph.core.exceptions import EngineNotAvailableError
from hylomorph.core.image import AlignmentStatus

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


def is_available() -> bool:
    try:
        import pycolmap  # noqa: F401
    except ImportError:
        return False
    return True


@dataclass
class AlignmentSettings:
    """User-facing knobs for feature extraction, mirroring Metashape's
    Accuracy and Key point limit controls — sparse photo sets with a flat,
    low-texture subject need more features per image than COLMAP's defaults
    give them, or alignment silently produces a near-empty point cloud."""

    accuracy: str = "High"
    max_num_features: int = 8192


@dataclass
class SparsePointCloud:
    """XYZ + RGB sparse points, for display only — not persisted on the Chunk."""

    xyz: list[tuple[float, float, float]] = field(default_factory=list)
    rgb: list[tuple[int, int, int]] = field(default_factory=list)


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


def align_photos(
    chunk: Chunk,
    workspace_dir: Path,
    progress: ProgressCallback | None = None,
    settings: AlignmentSettings | None = None,
) -> AlignmentResult:
    """Run COLMAP feature extraction, matching and incremental SfM.

    `workspace_dir` is the chunk's data directory (project_data/sparse/<chunk_id>).
    Mutates `chunk.images[*].alignment_status` and `chunk.camera_count_aligned`
    in place based on the reconstructed cameras. If given, `progress` is called
    with a short human-readable message before each stage — this function does
    not log on its own so it stays usable from both the GUI and a future CLI.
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
    image_dir = _stage_images(chunk, workspace_dir / "images")
    sparse_path = workspace_dir / "sparse"
    sparse_path.mkdir(exist_ok=True)

    extraction_options = pycolmap.FeatureExtractionOptions()
    extraction_options.max_image_size = ACCURACY_PRESETS.get(settings.accuracy, -1)
    extraction_options.sift.max_num_features = settings.max_num_features

    image_names = sorted(p.name for p in image_dir.iterdir())
    total = len(image_names)
    start = time.monotonic()
    for i, name in enumerate(image_names, start=1):
        pycolmap.extract_features(
            database_path, image_dir, image_names=[name], extraction_options=extraction_options
        )
        elapsed = time.monotonic() - start
        remaining = (elapsed / i) * (total - i) if i < total else 0.0
        report(
            f"Extracting SIFT features: {i}/{total} photos "
            f"({elapsed:.0f}s elapsed, ~{remaining:.0f}s remaining)…"
        )

    report("Matching features across all image pairs (exhaustive) — no per-pair progress…")
    match_start = time.monotonic()
    pycolmap.match_exhaustive(database_path)
    report(f"Matching done ({time.monotonic() - match_start:.0f}s elapsed).")

    report(
        "Running incremental Structure-from-Motion — the slow step; COLMAP gives no "
        "percentage here, only a running camera count in the log below…"
    )
    map_start = time.monotonic()
    reconstructions = pycolmap.incremental_mapping(database_path, image_dir, sparse_path)
    report(f"Structure-from-Motion done ({time.monotonic() - map_start:.0f}s elapsed).")

    if not reconstructions:
        report("No reconstruction produced — alignment failed for all cameras.")
        for image in chunk.images.values():
            image.alignment_status = AlignmentStatus.FAILED
        chunk.sparse_cloud_status = ReconstructionStatus.FAILED
        return AlignmentResult(0, chunk.photo_count, 0, database_path, sparse_path)

    best = max(reconstructions.values(), key=lambda rec: rec.num_reg_images())
    aligned_names = {img.name for img in best.images.values()}

    for image in chunk.images.values():
        image.alignment_status = (
            AlignmentStatus.ALIGNED if image.path.name in aligned_names else AlignmentStatus.FAILED
        )

    points_per_image = {img.name: img.num_points3D for img in best.images.values()}
    for image in chunk.images.values():
        image.feature_count = points_per_image.get(image.path.name, 0)

    errors = [pt.error for pt in best.points3D.values()]
    track_lengths = [pt.track.length() for pt in best.points3D.values()]
    point_cloud = SparsePointCloud(
        xyz=[tuple(float(v) for v in pt.xyz) for pt in best.points3D.values()],
        rgb=[tuple(int(c) for c in pt.color) for pt in best.points3D.values()],
    )

    chunk.camera_count_aligned = len(aligned_names)
    chunk.sparse_point_count = best.num_points3D()
    chunk.mean_reprojection_error = statistics.fmean(errors) if errors else 0.0
    chunk.mean_track_length = statistics.fmean(track_lengths) if track_lengths else 0.0
    chunk.sparse_cloud_status = ReconstructionStatus.BUILT

    report(
        f"Done: {len(aligned_names)}/{chunk.photo_count} cameras aligned, "
        f"{best.num_points3D():,} sparse points, "
        f"mean reprojection error {statistics.fmean(errors):.2f}px."
        if errors
        else f"Done: {len(aligned_names)}/{chunk.photo_count} cameras aligned, 0 points."
    )

    return AlignmentResult(
        cameras_aligned=len(aligned_names),
        cameras_total=chunk.photo_count,
        sparse_point_count=best.num_points3D(),
        database_path=database_path,
        sparse_path=sparse_path,
        mean_reprojection_error=statistics.fmean(errors) if errors else 0.0,
        mean_track_length=statistics.fmean(track_lengths) if track_lengths else 0.0,
        points_per_image=points_per_image,
        point_cloud=point_cloud,
        camera_poses=_camera_poses(best),
    )


def _stage_images(chunk: Chunk, image_dir: Path) -> Path:
    """COLMAP needs all images in one directory; symlink them there."""
    image_dir.mkdir(parents=True, exist_ok=True)
    for image in chunk.images.values():
        link = image_dir / image.path.name
        if not link.exists():
            link.symlink_to(image.path.resolve())
    return image_dir
