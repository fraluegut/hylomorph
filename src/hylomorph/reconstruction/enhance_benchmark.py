"""Compare Enhancements: the same photos reconstructed with each
enhancement, with the same alignment (and dense) settings, measured
against a control.

Variants (all in the geometric branch with risky steps allowed: the point
is to measure what they do to the geometry):

==  ======================  =============================================
A   control                 the original photos, brought to the work size
B   denoise                 SCUNet (real noise)
C   deblur                  Restormer (motion blur)
D   super-resolution ×2     Real-ESRGAN ×2
E   super-resolution ×4     Real-ESRGAN ×4
F   illumination            per-photo gain to the set's median colour
G   combination             illumination + SCUNet + Restormer (motion)
==  ======================  =============================================

Per variant: features extracted, verified matches, cameras aligned,
reprojection error, tie points, track length; with the dense cloud, its
points, and against the reference (the control's cloud, or an
independent one in the same coordinates) the Chamfer distance, RMSE,
completeness and accuracy. A variant's cloud is brought onto the
control's by a similarity fitted to the camera centres (each
reconstruction has its own scale and placement); an independent
reference must already share the control's coordinates (markers or
georeferencing).

Each variant is aligned several times (`repeats`) and the median run is
reported with the range: COLMAP's incremental mapper can register half
the photos on one run and all of them on the next, with the same photos,
so a single run says nothing about an enhancement. The verified matches
do not vary between runs: the steadiest measure of what the photos give.

More points is not more accuracy: only the distances to an independent
reference say that.
"""

from __future__ import annotations

import csv
import gc
import json
import sqlite3
import time
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path

import numpy as np

from hylomorph.engines.cancel import CancelToken, check
from hylomorph.reconstruction import enhance

VARIANTS: dict[str, tuple[str, enhance.EnhanceSettings | None]] = {
    "A": ("Control (originals)", None),
    "B": (
        "Denoise (SCUNet)",
        enhance.EnhanceSettings(illumination=False, denoise="SCUNet (real noise)"),
    ),
    "C": (
        "Deblur (Restormer motion)",
        enhance.EnhanceSettings(
            illumination=False, deblur="Restormer (motion blur)", allow_risky=True
        ),
    ),
    "D": (
        "Super-resolution ×2",
        enhance.EnhanceSettings(
            illumination=False, super_resolution="Real-ESRGAN ×2", allow_risky=True
        ),
    ),
    "E": (
        "Super-resolution ×4",
        enhance.EnhanceSettings(
            illumination=False, super_resolution="Real-ESRGAN ×4", allow_risky=True
        ),
    ),
    "F": ("Illumination", enhance.EnhanceSettings(illumination=True)),
    "G": (
        "Combination",
        enhance.EnhanceSettings(
            illumination=True,
            denoise="SCUNet (real noise)",
            deblur="Restormer (motion blur)",
            allow_risky=True,
        ),
    ),
}
#: Points kept per cloud for the distances.
SAMPLE = 200_000


@dataclass
class BenchmarkSettings:
    variants: tuple[str, ...] = ("A", "B", "F")
    #: Longest side the photos are enhanced at (super-resolution multiplies it).
    work_size: int = 1600
    accuracy: str = "Medium"
    max_num_features: int = 8192
    #: "" for no dense cloud (alignment only), else a dense quality.
    dense_quality: str = ""
    #: Optional independent reference cloud (.ply) in the control's coordinates.
    reference: str = ""
    #: Completeness / accuracy threshold, as a share of the reference's size.
    threshold: float = 0.005
    #: Alignments per variant: COLMAP's incremental mapper can register
    #: very different numbers of photos from one run to the next on the
    #: same photos (its starting pair), so one run proves nothing.
    repeats: int = 3


@dataclass
class VariantResult:
    key: str
    label: str
    steps: str = ""
    enhance_seconds: float = 0.0
    enhance_vram_mb: float = 0.0
    align_seconds: float = 0.0
    features: int = 0
    verified_matches: int = 0
    #: Median over the repeated alignments; the other numbers below are
    #: from the median run (features and matches do not vary).
    cameras_aligned: int = 0
    cameras_total: int = 0
    aligned_min: int = 0
    aligned_max: int = 0
    #: Cameras aligned in each run, e.g. "32 15 32".
    aligned_runs: str = ""
    aligned_share: float = 0.0
    reprojection_error: float = 0.0
    tie_points: int = 0
    track_length: float = 0.0
    dense_seconds: float = 0.0
    dense_points: int = 0
    #: Against the reference (model units of the reference; NaN without it).
    chamfer: float = float("nan")
    rmse: float = float("nan")
    completeness: float = float("nan")
    accuracy: float = float("nan")
    #: Camera-centre fit to the control (RMS, as a share of the camera spread).
    camera_fit: float = float("nan")
    error: str = ""


@dataclass
class BenchmarkResult:
    directory: Path
    csv_path: Path
    json_path: Path
    variants: list[VariantResult] = field(default_factory=list)
    reference: str = ""


def database_counts(database: Path) -> tuple[int, int]:
    """(keypoints, inlier matches of verified pairs) in a COLMAP database."""
    import gc

    # COLMAP's own connection can still be open (its WAL not yet merged),
    # which another reader may see as a malformed database: close it first.
    gc.collect()
    with sqlite3.connect(str(database)) as db:
        features = db.execute("SELECT COALESCE(SUM(rows), 0) FROM keypoints").fetchone()[0]
        matches = db.execute(
            "SELECT COALESCE(SUM(rows), 0) FROM two_view_geometries WHERE config >= 2"
        ).fetchone()[0]
    return int(features), int(matches)


def camera_centres(model_dir: Path, name_to_id: dict[str, str]) -> dict[str, np.ndarray]:
    """Image id -> camera centre, for the registered photos."""
    import pycolmap

    model = pycolmap.Reconstruction(str(model_dir))
    out = {}
    for image in model.images.values():
        if image.has_pose and image.name in name_to_id:
            out[name_to_id[image.name]] = np.asarray(image.projection_center(), np.float64)
    return out


def fit_to(source: dict[str, np.ndarray], target: dict[str, np.ndarray]):
    """Similarity from `source`'s frame to `target`'s over the shared
    cameras, and its RMS as a share of the target cameras' spread."""
    from hylomorph.core.georef import umeyama

    shared = sorted(set(source) & set(target))
    if len(shared) < 3:
        raise ValueError(f"only {len(shared)} cameras in common with the control")
    src = np.array([source[k] for k in shared])
    dst = np.array([target[k] for k in shared])
    s, r, t = umeyama(src, dst)
    moved = s * src @ r.T + t
    spread = float(np.sqrt(((dst - dst.mean(0)) ** 2).sum(1).mean())) or 1.0
    rms = float(np.sqrt(((moved - dst) ** 2).sum(1).mean()))
    return (s, r, t), rms / spread


def _sample(points: np.ndarray, count: int = SAMPLE) -> np.ndarray:
    if len(points) <= count:
        return points
    return points[np.random.default_rng(0).choice(len(points), count, replace=False)]


def cloud_distances(test: np.ndarray, reference: np.ndarray, threshold: float) -> dict[str, float]:
    """Chamfer (mean of both directions), RMSE (test to reference),
    completeness (reference within `threshold` of the test) and accuracy
    (test within `threshold` of the reference); `threshold` is a share of
    the reference's bounding-box diagonal."""
    from scipy.spatial import cKDTree

    test, reference = _sample(test), _sample(reference)
    if len(test) == 0 or len(reference) == 0:
        return {"chamfer": float("nan"), "rmse": float("nan"), "completeness": 0.0, "accuracy": 0.0}
    tau = threshold * float(np.linalg.norm(reference.max(0) - reference.min(0)))
    to_ref, _ = cKDTree(reference).query(test, workers=-1)
    to_test, _ = cKDTree(test).query(reference, workers=-1)
    return {
        "chamfer": float((to_ref.mean() + to_test.mean()) / 2),
        "rmse": float(np.sqrt((to_ref**2).mean())),
        "completeness": float((to_test <= tau).mean()),
        "accuracy": float((to_ref <= tau).mean()),
    }


def _plain_chunk(chunk):
    """A copy of the chunk with no alignment or photo sets, so every
    variant starts from the same place."""
    from hylomorph.core.chunk import ORIGINAL_PHOTO_SET

    copy = chunk.model_copy(deep=True)
    copy.photo_sets = {}
    copy.active_photo_set = copy.alignment_photo_set = ORIGINAL_PHOTO_SET
    copy.alignment_dir = copy.sparse_model_dir = copy.alignment_image_dir = None
    copy.texture_photo_set = None
    copy.dense_dir = copy.dense_cloud_path = None
    return copy


def run(
    chunk,
    work_dir: Path,
    settings: BenchmarkSettings | None = None,
    progress=None,
    cancel_token: CancelToken | None = None,
) -> BenchmarkResult:
    from hylomorph.core.chunk import staged_names
    from hylomorph.engines.colmap import mvs, sfm

    say = progress or (lambda _m: None)
    s = settings or BenchmarkSettings()
    keys = [k for k in VARIANTS if k in s.variants]
    if "A" not in keys:
        keys.insert(0, "A")  # the control is always needed
    directory = work_dir / time.strftime("%Y%m%d-%H%M%S")
    directory.mkdir(parents=True, exist_ok=True)
    staging = work_dir / "staging"
    align = sfm.AlignmentSettings(accuracy=s.accuracy, max_num_features=s.max_num_features)
    control_centres: dict[str, np.ndarray] = {}
    control_cloud: np.ndarray | None = None
    reference = None
    if s.reference:
        reference = mvs.read_ply_points(Path(s.reference)).xyz
    results: list[VariantResult] = []
    for n, key in enumerate(keys, 1):
        check(cancel_token)
        label, variant = VARIANTS[key]
        out = VariantResult(key, label)
        results.append(out)
        say(f"Variant {key} ({n}/{len(keys)}): {label}…")
        base = _plain_chunk(chunk)
        photo_set = None
        try:
            if variant is None and s.work_size > 0:
                # Same size as the variants' input, so only the enhancement differs.
                from hylomorph.core.photo_sets import create_photo_set

                photo_set = create_photo_set(
                    base, directory / key / "photos", s.work_size, cancel_token=cancel_token
                )
                out.steps = f"resized to {s.work_size} px"
            elif variant is not None:
                variant = enhance.EnhanceSettings(**{**asdict(variant), "work_size": s.work_size})
                done = enhance.enhance_chunk(
                    base, directory / key / "photos", variant, say, cancel_token
                )
                photo_set = done.photo_set
                out.steps, out.enhance_seconds = done.steps, round(done.seconds, 1)
                out.enhance_vram_mb = round(done.peak_vram_mb, 1)
            names = dict(photo_set.files) if photo_set is not None else staged_names(base)
            name_to_id = {name: image_id for image_id, name in names.items()}
            started = time.monotonic()
            runs = []
            for r in range(max(1, s.repeats)):
                say(f"Variant {key}: alignment {r + 1}/{max(1, s.repeats)}…")
                gc.collect()  # close the last run's database before the next one opens its own
                runs.append(
                    sfm.align_photos(
                        base,
                        directory / key / f"alignment_{r + 1}",
                        staging,
                        say,
                        align,
                        photo_set,
                        cancel_token,
                    )
                )
            out.align_seconds = round((time.monotonic() - started) / len(runs), 1)
            counts = [run.cameras_aligned for run in runs]
            aligned = sorted(runs, key=lambda run: run.cameras_aligned)[(len(runs) - 1) // 2]
            out.aligned_runs = " ".join(str(c) for c in counts)
            out.aligned_min, out.aligned_max = min(counts), max(counts)
            out.cameras_aligned, out.cameras_total = aligned.cameras_aligned, aligned.cameras_total
            out.aligned_share = aligned.cameras_aligned / max(aligned.cameras_total, 1)
            out.reprojection_error = aligned.mean_reprojection_error
            out.tie_points, out.track_length = aligned.sparse_point_count, aligned.mean_track_length
            out.features, out.verified_matches = database_counts(aligned.database_path)
            if aligned.model_dir is None or aligned.image_dir is None:
                out.error = "alignment failed"
                continue
            centres = camera_centres(aligned.model_dir, name_to_id)
            cloud = aligned.point_cloud.xyz
            if s.dense_quality:
                started = time.monotonic()
                dense = mvs.dense_reconstruct(
                    base,
                    aligned.model_dir,
                    aligned.image_dir,
                    directory / key / "dense",
                    say,
                    mvs.DenseSettings(quality=s.dense_quality),
                    cancel_token,
                )
                out.dense_seconds = round(time.monotonic() - started, 1)
                out.dense_points = dense.point_count
                cloud = mvs.read_ply_points(dense.fused_ply_path).xyz
            if key == "A":
                control_centres, control_cloud = centres, cloud
                out.camera_fit = 0.0
            elif control_centres:
                (scale, rotation, shift), out.camera_fit = fit_to(centres, control_centres)
                cloud = scale * cloud @ rotation.T + shift
            target = reference if reference is not None else control_cloud
            if target is not None and (key != "A" or reference is not None):
                for name, value in cloud_distances(cloud, target, s.threshold).items():
                    setattr(out, name, value)
        except Exception as error:  # one variant failing must not lose the others
            if cancel_token is not None and cancel_token.cancelled:
                raise
            out.error = f"{type(error).__name__}: {error}"
            say(f"Variant {key} failed: {out.error}")
        finally:
            _write(directory, results, s)  # what is done so far survives a crash
    return _write(directory, results, s)


def _write(directory: Path, results: list[VariantResult], s: BenchmarkSettings) -> BenchmarkResult:
    rows = [asdict(r) for r in results]
    csv_path = directory / "benchmark.csv"
    with csv_path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    json_path = directory / "benchmark.json"
    json_path.write_text(
        json.dumps(
            {
                "settings": asdict(s),
                "variants": rows,
                "reference": s.reference or "control (variant A)",
            },
            indent=1,
            default=str,
        )
    )
    return BenchmarkResult(
        directory, csv_path, json_path, results, s.reference or "control (variant A)"
    )


__all__ = [
    "VARIANTS",
    "BenchmarkResult",
    "BenchmarkSettings",
    "VariantResult",
    "cloud_distances",
    "fit_to",
    "run",
]


def estimate_parts(
    chunk, s: BenchmarkSettings, dense_seconds_per_unit: float | None = None
) -> dict[str, float]:
    """Seconds per part of a comparison, before this PC's correction:
    each variant's photos made, aligned `repeats` times and (when asked)
    built into a dense cloud, from the stages' own time models."""
    from hylomorph.engines import estimates
    from hylomorph.engines.colmap import mvs, sfm

    n = chunk.photo_count
    width, height = estimates.typical_size(chunk)
    making = aligning = dense = 0.0
    longest = max(width, height, 1)
    scale = min(1.0, s.work_size / longest) if s.work_size > 0 else 1.0
    for key in s.variants:
        settings = VARIANTS[key][1]
        sr = 1
        if settings is None:  # the control: the photos resized only
            making += n * enhance.PHOTO_IO_S
        else:
            making += enhance.estimate_seconds(
                replace(settings, work_size=s.work_size), n, width, height
            )
            if settings.super_resolution in enhance.MODELS:
                sr = enhance.MODELS[settings.super_resolution].scale
        size = round(longest * scale * sr)
        aligning += max(1, s.repeats) * sum(
            estimates.align_parts(
                chunk,
                sfm.ACCURACY_PRESETS.get(s.accuracy, -1),
                s.max_num_features,
                "Auto",
                "Incremental",
                photo_max_size=size,
                copy_needed=False,
            ).values()
        )
        if s.dense_quality and s.dense_quality in mvs.QUALITY_PRESETS:
            w, h = round(width * scale * sr), round(height * scale * sr)
            per_unit = dense_seconds_per_unit or mvs.DEFAULT_SECONDS_PER_UNIT
            dense += mvs.estimate_seconds(mvs.QUALITY_PRESETS[s.dense_quality], n, w, h, per_unit)
    parts = {"making photos": making, "aligning": aligning}
    if dense:
        parts["dense clouds"] = dense
    return parts
