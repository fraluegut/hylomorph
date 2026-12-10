"""Batch Process, as in Metashape: a list of jobs (Align Photos, Build
Dense Cloud, Build Model…, each with its settings) run unattended, job
after job, over the chosen chunks.

This module holds the job types, their editable fields and choices, and
JSON save/load; the main window runs the jobs with its usual stages.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Any

from hylomorph.engines.colmap import mvs, sfm
from hylomorph.reconstruction import (
    enhance,
    mapping,
    meshing,
    refine_mesh,
    retopology,
    splat_clean,
    splats,
    texturing,
)


@dataclass(frozen=True)
class JobType:
    name: str
    settings: type | None  # a settings dataclass, or None
    #: field -> allowed values (shown as a list); other fields by type.
    choices: dict[str, tuple] = field(default_factory=dict)
    #: fields not shown (set by the app, not the user)
    hidden: tuple[str, ...] = ()
    #: hidden fields kept when a job is given them (a recorded flow's
    #: camera view), not edited
    kept: tuple[str, ...] = ()
    #: fields shown for this job that are not in the settings dataclass
    extra: dict[str, Any] = field(default_factory=dict)
    help: str = ""


def _export_folder() -> dict[str, Any]:
    return {"folder": ""}


JOB_TYPES: dict[str, JobType] = {
    t.name: t
    for t in (
        JobType(
            "Align Photos",
            sfm.AlignmentSettings,
            {
                "accuracy": tuple(sfm.ACCURACY_PRESETS),
                "pair_preselection": sfm.PAIR_PRESELECTION,
                "mapper": sfm.MAPPERS,
                "camera_model": sfm.CAMERA_MODELS,
            },
            help="Feature matching and camera alignment (sparse cloud)",
        ),
        JobType(
            "Build Dense Cloud",
            mvs.DenseSettings,
            {"quality": tuple(mvs.QUALITY_PRESETS)},
            help="Depth maps and fusion on the GPU",
        ),
        JobType(
            "Build Model",
            meshing.MeshSettings,
            {
                "method": meshing.METHODS,
                "source": ("Dense cloud", "Sparse cloud"),
                "face_count": ("High", "Medium", "Low", "Custom"),
                "interpolation": meshing.INTERPOLATION_MODES,
            },
            hidden=("limited_to_region",),
            help="Surface from the cloud: Poisson, or Delaunay on the lines of sight",
        ),
        JobType(
            "Clean Model",
            retopology.CleanSettings,
            {
                "detail": tuple(retopology.DETAIL_FACTORS),
                "interpolation": meshing.INTERPOLATION_MODES,
            },
            hidden=("limited_to_region",),
            help="Light model: flat surfaces flattened, relief kept",
        ),
        JobType(
            "Refine Mesh",
            refine_mesh.RefineSettings,
            help="Move the model to where the photos agree best (photo-consistency)",
        ),
        JobType(
            "Build Texture",
            texturing.TextureSettings,
            {"texture_size": texturing.TEXTURE_SIZES},
            help="Mosaic texture atlas from the photos",
        ),
        JobType(
            "Build Gaussian Splats",
            splats.SplatSettings,
            {
                "quality": tuple(splats.QUALITY_ITERATIONS),
                "sh_degree": (0, 1, 2, 3),
                "kind": splats.KINDS,
            },
            help="Gaussian Splatting on the GPU: photographic views to fly through; 2DGS also fuses a "
            "surface (iterations 0 = from the quality; voxel 0 = automatic)",
        ),
        JobType(
            "Clean Gaussian Splats",
            splat_clean.CleanSettings,
            help="Remove floaters, what lies outside the region and the Gaussians that add least "
            "to the photos (prune: share of their colour given up)",
        ),
        JobType(
            "Build DEM",
            mapping.DemSettings,
            {"source": ("Dense cloud", "Mesh"), "interpolation": mapping.INTERPOLATION},
            hidden=("bounds",),
            help="Elevation model (GeoTIFF); resolution 0 = automatic",
        ),
        JobType(
            "Build Orthomosaic",
            mapping.OrthoSettings,
            {
                "surface": mapping.SURFACES,
                "blending": mapping.BLENDING,
                "view": tuple(mapping.VIEWS),
                "format": mapping.FORMATS,
            },
            hidden=("view_axes",),
            kept=("view_axes",),
            help="Image with no perspective from a side (Top = map) on the DEM, the model, the dense cloud "
            "or a plane; a new one each run; resolution 0 = automatic",
        ),
        JobType("Analyse Precision", None, help="Precision map of the dense cloud"),
        JobType(
            "Enhance Photos",
            enhance.EnhanceSettings,
            {
                "branch": enhance.BRANCHES,
                "denoise": ("", *enhance.models_for("denoise")),
                "deblur": ("", *enhance.models_for("deblur")),
                "super_resolution": ("", *enhance.models_for("super_resolution")),
            },
            help="A new photo set: geometric (used by the next alignment) or visual (used by the texture); "
            "checked against the alignment when there is one",
        ),
        JobType(
            "Photo Copy",
            None,
            extra={"max_size": 2000},
            help="Align from reduced copies of the photos (longest side in pixels; -1 = the originals)",
        ),
        JobType("Set Scale", None, extra={"metres_per_unit": 1.0}, help="Metres per model unit"),
        JobType(
            "Export DEM", None, extra=_export_folder(), help="Copy the DEM GeoTIFF to a folder"
        ),
        JobType(
            "Export Orthomosaic",
            None,
            extra=_export_folder(),
            help="Copy the last orthomosaic (and its layers) to a folder",
        ),
        JobType(
            "Export Cameras",
            None,
            extra=_export_folder() | {"undistort": False},
            help="The aligned cameras as USD, a Blender script and a Nuke .chan (matchmoving)",
        ),
        JobType("Save Project", None, help="Save the project"),
    )
}

#: Jobs that run on each chosen chunk (Save Project runs once).
PER_CHUNK = frozenset(name for name in JOB_TYPES if name != "Save Project")


@dataclass
class BatchJob:
    kind: str
    values: dict[str, Any] = field(default_factory=dict)  # editable fields
    all_chunks: bool = True
    enabled: bool = True

    def __post_init__(self) -> None:
        if self.kind not in JOB_TYPES:
            raise ValueError(f"Unknown batch job: {self.kind}")
        defaults = default_values(self.kind)
        # Unknown keys (from an older file) are dropped; missing ones default.
        kept = {
            k: self.values[k] for k in JOB_TYPES[self.kind].kept if self.values.get(k) is not None
        }
        self.values = {k: self.values.get(k, v) for k, v in defaults.items()} | kept

    def settings(self):
        """The settings dataclass for this job, or None."""
        job_type = JOB_TYPES[self.kind]
        if job_type.settings is None:
            return None
        names = {f.name for f in fields(job_type.settings)}
        return job_type.settings(**{k: v for k, v in self.values.items() if k in names})

    def summary(self) -> str:
        if not self.values:
            return ""
        hidden = JOB_TYPES[self.kind].hidden
        return ", ".join(
            f"{label(k)}: {_show(k, v)}" for k, v in self.values.items() if k not in hidden
        )


def default_values(kind: str) -> dict[str, Any]:
    job_type = JOB_TYPES[kind]
    values: dict[str, Any] = {}
    if job_type.settings is not None:
        for name, value in asdict(job_type.settings()).items():
            if name not in job_type.hidden:
                values[name] = value
    values.update(job_type.extra)
    return values


def label(name: str) -> str:
    return name.replace("_", " ").capitalize()


#: Fields where 0 means "choose automatically".
AUTOMATIC_ZERO = frozenset({"resolution", "texture_count"})


def _show(name: str, value: Any) -> str:
    if name in AUTOMATIC_ZERO and value == 0:
        return "automatic"
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, str) and not value:
        return "—"
    return str(value)


def save_jobs(path: Path, jobs: list[BatchJob]) -> None:
    Path(path).write_text(
        json.dumps({"hylomorph_batch": 1, "jobs": [asdict(j) for j in jobs]}, indent=1),
        encoding="utf-8",
    )


def load_jobs(path: Path) -> list[BatchJob]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(data, dict) or "jobs" not in data:
        raise ValueError("Not a Hylomorph batch file")
    return [BatchJob(**job) for job in data["jobs"]]


def plan(
    jobs: list[BatchJob], chunk_ids: list[str], active_id: str | None
) -> list[tuple[str | None, BatchJob]]:
    """(chunk id, job) in run order: each job over its chunks, then the
    next job (as Metashape does)."""
    steps: list[tuple[str | None, BatchJob]] = []
    for job in jobs:
        if not job.enabled:
            continue
        if job.kind not in PER_CHUNK:
            steps.append((None, job))
            continue
        targets = chunk_ids if job.all_chunks else [active_id] if active_id else []
        steps.extend((cid, job) for cid in targets)
    return steps
