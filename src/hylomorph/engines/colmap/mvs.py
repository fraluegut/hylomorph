"""Dense multi-view stereo via PyCOLMAP: undistortion, patch-match stereo,
stereo fusion.

Requires a CUDA- or HIP-enabled pycolmap build — the plain `pycolmap` wheel
on PyPI is CPU-only and cannot run `patch_match_stereo` at all. Install
`pycolmap-cuda12` instead (the `colmap-cuda` extra) on a machine with an
NVIDIA GPU. `is_available()` must be checked before calling `dense_reconstruct`.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from hylomorph.core.chunk import Chunk, ReconstructionStatus
from hylomorph.core.exceptions import EngineNotAvailableError
from hylomorph.engines.colmap.sfm import ProgressCallback, SparsePointCloud

#: Longest-edge pixel size images are downscaled to before patch-match
#: stereo, mirroring Metashape's Ultra/High/Medium/Low/Lowest quality
#: presets. -1 means full resolution — COLMAP's own default, which on a
#: modern 24MP+ camera photo set can take many minutes per image on a GPU.
QUALITY_PRESETS: dict[str, int] = {
    "Ultra": -1,
    "High": 3200,
    "Medium": 1600,
    "Low": 800,
    "Lowest": 400,
}


def is_available() -> bool:
    try:
        import pycolmap
    except ImportError:
        return False
    return bool(getattr(pycolmap, "has_cuda", False))


@dataclass
class DenseSettings:
    """User-facing knob for patch-match stereo cost, mirroring Metashape's
    dense-cloud Quality control — COLMAP's own default runs at full image
    resolution, which is why dense reconstruction looked stuck for minutes
    at a time with no way to trade quality for speed."""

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
    chunk (it reads `sparse/<n>` and `images/` from it). Mutates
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

    sparse_path = workspace_dir / "sparse"
    recon_dirs = sorted(p for p in sparse_path.iterdir() if p.is_dir()) if sparse_path.exists() else []
    if not recon_dirs:
        raise ValueError("No sparse reconstruction found — run Align Photos first")

    dense_dir = workspace_dir / "dense"
    chunk.dense_cloud_status = ReconstructionStatus.BUILDING

    report("Undistorting images for dense stereo…")
    pycolmap.undistort_images(
        output_path=dense_dir, input_path=recon_dirs[0], image_path=workspace_dir / "images"
    )

    report(f"Running patch-match stereo on the GPU (quality={settings.quality}) — one pass per image…")
    patch_match_options = pycolmap.PatchMatchOptions()
    patch_match_options.max_image_size = QUALITY_PRESETS.get(settings.quality, -1)
    pycolmap.patch_match_stereo(dense_dir, options=patch_match_options)

    report("Fusing per-image depth maps into a dense point cloud…")
    fused_path = dense_dir / "fused.ply"
    fused = pycolmap.stereo_fusion(fused_path, dense_dir, input_type="geometric", output_type="PLY")

    point_cloud = SparsePointCloud(
        xyz=[tuple(float(v) for v in pt.xyz) for pt in fused.points3D.values()],
        rgb=[tuple(int(c) for c in pt.color) for pt in fused.points3D.values()],
    )

    chunk.dense_point_count = fused.num_points3D()
    chunk.dense_cloud_status = ReconstructionStatus.BUILT

    report(f"Done: {fused.num_points3D():,} dense points fused.")

    return DenseResult(
        point_count=fused.num_points3D(), fused_ply_path=fused_path, point_cloud=point_cloud
    )
