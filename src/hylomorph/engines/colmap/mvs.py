"""Dense multi-view stereo via PyCOLMAP: undistortion, patch-match stereo,
stereo fusion.

Requires a CUDA- or HIP-enabled pycolmap build — the plain `pycolmap` wheel
on PyPI is CPU-only and cannot run `patch_match_stereo` at all. Install
`pycolmap-cuda12` instead (the `colmap-cuda` extra) on a machine with an
NVIDIA GPU. `is_available()` must be checked before calling `dense_reconstruct`.
"""

from __future__ import annotations

import shutil
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from hylomorph.core.chunk import Chunk, ReconstructionStatus
from hylomorph.core.exceptions import EngineNotAvailableError
from hylomorph.engines.colmap.sfm import ProgressCallback, SparsePointCloud, best_model_dir

#: (max_image_size, geom_consistency, num_iterations) per Metashape-style
#: quality preset. Resolution alone isn't the main cost: COLMAP's default
#: geom_consistency=True runs a *second* full sweep per image (photometric,
#: then geometric refinement) at num_iterations=5 each — roughly double the
#: work of a single photometric-only pass. Low/Lowest drop both, trading
#: noisier depth maps for a real, not just resolution-scaled, speedup.
QUALITY_PRESETS: dict[str, tuple[int, bool, int]] = {
    "Ultra": (-1, True, 5),
    "High": (3200, True, 5),
    "Medium": (1600, True, 5),
    "Low": (800, False, 3),
    "Lowest": (400, False, 2),
}

#: The undistorted photos are also what Build Texture projects onto the
#: model, so they are never made smaller than this, whatever the stereo
#: quality — but no bigger either (except Ultra): undistorting 24 MP
#: photos at full size only to have patch-match shrink them again wastes
#: minutes of disk I/O.
MIN_UNDISTORT_SIZE = 3200


def is_available() -> bool:
    try:
        import pycolmap
    except ImportError:
        return False
    return bool(getattr(pycolmap, "has_cuda", False))


@dataclass
class DenseSettings:
    """User-facing knob for patch-match stereo cost, mirroring Metashape's
    dense-cloud Quality control."""

    quality: str = "High"


@dataclass
class DenseResult:
    point_count: int
    fused_ply_path: Path
    point_cloud: SparsePointCloud = field(default_factory=SparsePointCloud)


def dense_reconstruct(
    chunk: Chunk,
    workspace_dir: Path,
    progress: ProgressCallback | None = None,
    settings: DenseSettings | None = None,
) -> DenseResult:
    """Run COLMAP dense stereo on an already-aligned chunk.

    `workspace_dir` must be the same directory `align_photos` used for this
    chunk (it reads `sparse/0` and `images/` from it). Mutates
    `chunk.dense_cloud_status` and `chunk.dense_point_count` in place.
    """
    report = progress or (lambda _msg: None)
    settings = settings or DenseSettings()

    if not is_available():
        raise EngineNotAvailableError(
            "Dense reconstruction needs a CUDA-enabled pycolmap build. "
            "Install it with: pip install hylomorph[colmap-cuda] "
            "(requires an NVIDIA GPU)."
        )
    import pycolmap

    model_dir = best_model_dir(workspace_dir)
    if model_dir is None:
        raise ValueError("No sparse reconstruction found — run Align Photos first")

    max_image_size, geom_consistency, num_iterations = QUALITY_PRESETS.get(
        settings.quality, QUALITY_PRESETS["High"]
    )

    dense_dir = workspace_dir / "dense"
    shutil.rmtree(dense_dir, ignore_errors=True)  # depth maps of an older run/model
    chunk.dense_cloud_status = ReconstructionStatus.BUILDING

    undistort_size = -1 if max_image_size == -1 else max(max_image_size, MIN_UNDISTORT_SIZE)
    report(
        "Undistorting images for dense stereo"
        + (f" (longest side {undistort_size}px)…" if undistort_size > 0 else " (full resolution)…")
    )
    undistort_options = pycolmap.UndistortCameraOptions()
    undistort_options.max_image_size = undistort_size
    pycolmap.undistort_images(
        output_path=dense_dir,
        input_path=model_dir,
        image_path=workspace_dir / "images",
        undistort_options=undistort_options,
    )

    n_images = len(list((dense_dir / "images").iterdir()))
    report(
        f"Running patch-match stereo on the GPU for {n_images} photos (quality={settings.quality}, "
        f"geometric refinement {'on' if geom_consistency else 'off'})…"
    )
    patch_match_options = pycolmap.PatchMatchOptions()
    patch_match_options.max_image_size = max_image_size
    patch_match_options.geom_consistency = geom_consistency
    patch_match_options.num_iterations = num_iterations
    start = time.monotonic()
    pycolmap.patch_match_stereo(dense_dir, options=patch_match_options)
    report(f"Patch-match stereo done ({time.monotonic() - start:.0f}s elapsed).")

    report("Fusing per-image depth maps into a dense point cloud…")
    fused_path = dense_dir / "fused.ply"
    fusion_options = pycolmap.StereoFusionOptions()
    fusion_options.max_image_size = max_image_size
    # Geometric-consistency depth maps only exist when that pass ran above —
    # fusing "geometric" input without it silently produces zero points.
    fusion_input_type = "geometric" if geom_consistency else "photometric"
    pycolmap.stereo_fusion(
        fused_path, dense_dir, input_type=fusion_input_type, options=fusion_options, output_type="PLY"
    )

    point_cloud = read_ply_points(fused_path)

    chunk.dense_point_count = len(point_cloud)
    chunk.dense_cloud_status = ReconstructionStatus.BUILT

    report(f"Done: {len(point_cloud):,} dense points fused.")

    return DenseResult(point_count=len(point_cloud), fused_ply_path=fused_path, point_cloud=point_cloud)


_PLY_TYPES = {
    "char": "i1", "int8": "i1", "uchar": "u1", "uint8": "u1",
    "short": "i2", "int16": "i2", "ushort": "u2", "uint16": "u2",
    "int": "i4", "int32": "i4", "uint": "u4", "uint32": "u4",
    "float": "f4", "float32": "f4", "double": "f8", "float64": "f8",
}


def read_ply_points(path: Path) -> SparsePointCloud:
    """Read a binary point-cloud PLY (COLMAP's fused.ply: x y z nx ny nz
    red green blue) straight into numpy — millions of points in well
    under a second, instead of a Python loop over pycolmap objects."""
    with path.open("rb") as handle:
        if handle.readline().strip() != b"ply":
            raise ValueError(f"{path} is not a PLY file")
        fmt, count, props, in_vertex = None, 0, [], False
        while True:
            line = handle.readline()
            if not line:
                raise ValueError(f"{path}: truncated PLY header")
            words = line.decode("ascii", "replace").split()
            if not words:
                continue
            if words[0] == "format":
                fmt = words[1]
            elif words[0] == "element":
                in_vertex = words[1] == "vertex"
                if in_vertex:
                    count = int(words[2])
            elif words[0] == "property" and in_vertex:
                if words[1] == "list":
                    raise ValueError(f"{path}: list properties in vertices are not supported")
                props.append((words[2], _PLY_TYPES[words[1]]))
            elif words[0] == "end_header":
                break
        if fmt not in ("binary_little_endian", "binary_big_endian"):
            raise ValueError(f"{path}: only binary PLY is supported (got {fmt})")
        endian = "<" if fmt == "binary_little_endian" else ">"
        dtype = np.dtype([(name, endian + code) for name, code in props])
        data = np.fromfile(handle, dtype=dtype, count=count)

    names = set(dtype.names or ())
    xyz = np.stack([data["x"], data["y"], data["z"]], axis=1).astype(np.float64)
    if {"red", "green", "blue"} <= names:
        rgb = np.stack([data["red"], data["green"], data["blue"]], axis=1).astype(np.uint8)
    else:
        rgb = np.full((count, 3), 200, dtype=np.uint8)
    normals = (
        np.stack([data["nx"], data["ny"], data["nz"]], axis=1).astype(np.float64)
        if {"nx", "ny", "nz"} <= names
        else None
    )
    return SparsePointCloud(xyz=xyz, rgb=rgb, normals=normals)
