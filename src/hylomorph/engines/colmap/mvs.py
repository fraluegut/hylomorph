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
from hylomorph.engines.cancel import CancelToken, check, colmap_token
from hylomorph.engines.colmap.sfm import ProgressCallback, SparsePointCloud


@dataclass(frozen=True)
class QualityPreset:
    """One row of the Build Dense Cloud table.

    Patch-match cost per photo is roughly proportional to
    pixels x neighbour photos x iterations x passes (the geometric
    refinement is a second full pass). COLMAP's own default — 20
    neighbours, 5 iterations, both passes, full resolution — took about
    a minute per photo at 3200 px on an RTX 4080; fewer neighbours and
    iterations cost little quality (Metashape uses fewer too).
    """

    name: str
    max_image_size: int  # longest side; -1 = original
    neighbours: int
    iterations: int
    geom_consistency: bool
    description: str


QUALITY_PRESETS: dict[str, QualityPreset] = {
    p.name: p
    for p in (
        QualityPreset("Ultra", -1, 20, 5, True, "Full resolution, COLMAP defaults. Very slow."),
        QualityPreset("High", 3200, 12, 5, True, "Fine detail for final models."),
        QualityPreset("Medium", 1600, 10, 4, True, "Good balance; recommended to start."),
        QualityPreset("Low", 800, 8, 3, False, "Quick preview, noisier surface."),
        QualityPreset("Lowest", 400, 6, 2, False, "Fastest check that dense works."),
    )
}
DEFAULT_QUALITY = "Medium"

#: Seconds of patch-match per (megapixel x neighbour x iteration x pass),
#: measured on an RTX 4080 (30.8 s per photo per pass at 7.7 MP, 20
#: neighbours, 5 iterations). Recalibrated after each run on this PC.
DEFAULT_SECONDS_PER_UNIT = 0.040
#: Undistortion + fusion, per photo, roughly.
OVERHEAD_SECONDS_PER_PHOTO = 0.4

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


def work_units(preset: QualityPreset, photo_count: int, width: int, height: int) -> float:
    """Megapixel x neighbour x iteration x pass, summed over the photos."""
    if photo_count <= 0 or width <= 0 or height <= 0:
        return 0.0
    scale = 1.0
    if preset.max_image_size > 0 and max(width, height) > preset.max_image_size:
        scale = preset.max_image_size / max(width, height)
    megapixels = width * height * scale * scale / 1e6
    neighbours = min(preset.neighbours, max(photo_count - 1, 1))
    passes = 2 if preset.geom_consistency else 1
    return photo_count * megapixels * neighbours * preset.iterations * passes


def estimate_seconds(
    preset: QualityPreset, photo_count: int, width: int, height: int, seconds_per_unit: float
) -> float:
    return (
        work_units(preset, photo_count, width, height) * seconds_per_unit
        + photo_count * OVERHEAD_SECONDS_PER_PHOTO
    )


@dataclass
class DenseSettings:
    quality: str = DEFAULT_QUALITY
    #: Extra, off by default: close holes on smooth surfaces surrounded by
    #: measured points (reconstruction.hole_fill). Adds unmeasured surface.
    fill_holes: bool = False
    #: Extra, off by default: take the reflections out of the photos before
    #: stereo (reconstruction.highlights), from a quick first pass's surface.
    #: Dense stereo, fill holes and the texture then use the cleaned photos.
    remove_highlights: bool = False


@dataclass
class DenseResult:
    point_count: int
    fused_ply_path: Path
    dense_dir: Path
    quality: str
    point_cloud: SparsePointCloud = field(default_factory=SparsePointCloud)
    #: For recalibrating the time estimate: measured patch-match seconds
    #: and the work units they correspond to.
    patch_match_seconds: float = 0.0
    work_units: float = 0.0


def dense_reconstruct(
    chunk: Chunk,
    model_dir: Path,
    image_dir: Path,
    dense_dir: Path,
    progress: ProgressCallback | None = None,
    settings: DenseSettings | None = None,
    cancel_token: CancelToken | None = None,
) -> DenseResult:
    """Run COLMAP dense stereo for the alignment in `model_dir` (photos in
    `image_dir`), writing into the new, versioned `dense_dir`. Earlier
    dense results are left untouched (undo). Mutates
    `chunk.dense_cloud_status` and `chunk.dense_point_count`.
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

    if not model_dir.is_dir():
        raise ValueError("No sparse reconstruction found — run Align Photos first")
    preset = QUALITY_PRESETS.get(settings.quality, QUALITY_PRESETS[DEFAULT_QUALITY])

    shutil.rmtree(dense_dir, ignore_errors=True)
    chunk.dense_cloud_status = ReconstructionStatus.BUILDING
    if settings.remove_highlights:
        image_dir = _remove_highlights(model_dir, Path(image_dir), dense_dir, report, cancel_token)

    undistort_size = (
        -1 if preset.max_image_size == -1 else max(preset.max_image_size, MIN_UNDISTORT_SIZE)
    )
    report(
        "Undistorting images for dense stereo"
        + (f" (longest side {undistort_size}px)…" if undistort_size > 0 else " (full resolution)…")
    )
    undistort_options = pycolmap.UndistortCameraOptions()
    undistort_options.max_image_size = undistort_size
    pycolmap.undistort_images(
        output_path=dense_dir,
        input_path=model_dir,
        image_path=image_dir,
        num_patch_match_src_images=preset.neighbours,
        undistort_options=undistort_options,
        cancellation_token=colmap_token(cancel_token),
    )
    check(cancel_token)

    undistorted = (
        sorted((dense_dir / "images").iterdir()) if (dense_dir / "images").is_dir() else []
    )
    n_images = len(undistorted)
    if n_images == 0:
        chunk.dense_cloud_status = ReconstructionStatus.FAILED
        missing = (
            next((p for p in sorted(Path(image_dir).iterdir()) if not p.exists()), None)
            if Path(image_dir).is_dir()
            else None
        )
        raise ValueError(
            "No photo could be read for dense stereo"
            + (
                f" (e.g. {missing.name} is a link to {missing.readlink()}, which is gone)"
                if missing
                else f" in {image_dir}"
            )
            + ". Run Align Photos again to gather the photos."
        )
    width, height = _image_size(undistorted[0]) if undistorted else (0, 0)
    units = work_units(preset, n_images, width, height)
    report(
        f"Running patch-match stereo on the GPU for {n_images} photos (quality={preset.name}: "
        f"{preset.neighbours} neighbour photos, {preset.iterations} iterations, geometric refinement "
        f"{'on' if preset.geom_consistency else 'off'})…"
    )
    patch_match_options = pycolmap.PatchMatchOptions()
    patch_match_options.max_image_size = preset.max_image_size
    patch_match_options.geom_consistency = preset.geom_consistency
    patch_match_options.num_iterations = preset.iterations
    start = time.monotonic()
    pycolmap.patch_match_stereo(
        dense_dir, options=patch_match_options, cancellation_token=colmap_token(cancel_token)
    )
    check(cancel_token)
    patch_match_seconds = time.monotonic() - start
    report(f"Patch-match stereo done ({patch_match_seconds:.0f}s elapsed).")

    report("Fusing per-image depth maps into a dense point cloud…")
    fused_path = dense_dir / "fused.ply"
    fusion_options = pycolmap.StereoFusionOptions()
    fusion_options.max_image_size = preset.max_image_size
    # Geometric-consistency depth maps only exist when that pass ran above —
    # fusing "geometric" input without it silently produces zero points.
    fusion_input_type = "geometric" if preset.geom_consistency else "photometric"
    mask_dir = _fusion_masks(chunk, model_dir, dense_dir, fusion_input_type, report)
    if mask_dir is not None:
        fusion_options.mask_path = str(mask_dir)
    pycolmap.stereo_fusion(
        fused_path,
        dense_dir,
        input_type=fusion_input_type,
        options=fusion_options,
        output_type="PLY",
        cancellation_token=colmap_token(cancel_token),
    )
    check(cancel_token)

    freed = _remove_depth_maps(dense_dir)
    if freed:
        report(
            f"Removed intermediate depth/normal maps ({freed / 1e9:.1f} GB) — the fused cloud is kept."
        )

    point_cloud = read_ply_points(fused_path) if fused_path.exists() else None
    if point_cloud is None or len(point_cloud) == 0:
        chunk.dense_cloud_status = ReconstructionStatus.FAILED
        raise ValueError(
            "Dense stereo fused no points: the photos matched too little depth. "
            "Try a higher quality, or check the alignment and the region."
        )
    if settings.fill_holes:
        point_cloud = _fill_holes(
            point_cloud, model_dir, image_dir, fused_path, report, cancel_token
        )
    chunk.dense_point_count = len(point_cloud)
    chunk.dense_cloud_status = ReconstructionStatus.BUILT
    report(f"Done: {len(point_cloud):,} dense points fused.")

    return DenseResult(
        point_count=len(point_cloud),
        fused_ply_path=fused_path,
        dense_dir=dense_dir,
        quality=preset.name,
        point_cloud=point_cloud,
        patch_match_seconds=patch_match_seconds,
        work_units=units,
    )


#: The quick first pass whose surface the reflections are found on.
SURFACE_PASS = QualityPreset("Surface", 400, 6, 2, False, "")
SURFACE_PASS_UNDISTORT = 800


def _remove_highlights(
    model_dir: Path, image_dir: Path, dense_dir: Path, report, cancel_token
) -> Path:
    """The extra Remove reflections step: a quick dense pass for the
    surface, then each photo with its reflections taken out into
    `dense_dir`/highlights (masks of what was taken in its masks/). Returns
    the folder of the cleaned photos."""
    import pycolmap

    from hylomorph.reconstruction import highlights

    work = dense_dir / "surface_pass"
    work.mkdir(parents=True, exist_ok=True)
    report("Reflections: a quick dense pass for the surface…")
    undistort_options = pycolmap.UndistortCameraOptions()
    undistort_options.max_image_size = SURFACE_PASS_UNDISTORT
    pycolmap.undistort_images(
        output_path=work,
        input_path=model_dir,
        image_path=image_dir,
        num_patch_match_src_images=SURFACE_PASS.neighbours,
        undistort_options=undistort_options,
        cancellation_token=colmap_token(cancel_token),
    )
    check(cancel_token)
    options = pycolmap.PatchMatchOptions()
    options.max_image_size = SURFACE_PASS.max_image_size
    options.geom_consistency = False
    options.num_iterations = SURFACE_PASS.iterations
    pycolmap.patch_match_stereo(
        work, options=options, cancellation_token=colmap_token(cancel_token)
    )
    check(cancel_token)
    fusion_options = pycolmap.StereoFusionOptions()
    fusion_options.max_image_size = SURFACE_PASS.max_image_size
    pycolmap.stereo_fusion(
        work / "fused.ply",
        work,
        input_type="photometric",
        options=fusion_options,
        output_type="PLY",
        cancellation_token=colmap_token(cancel_token),
    )
    check(cancel_token)
    cloud = read_ply_points(work / "fused.ply") if (work / "fused.ply").exists() else None
    shutil.rmtree(work, ignore_errors=True)
    if cloud is None or len(cloud) < 1000:
        raise ValueError(
            "Remove reflections: the quick dense pass found too little surface to look for "
            "reflections on. Build the dense cloud without that option."
        )
    cleaned = dense_dir / "highlights"
    highlights.remove_highlights(
        model_dir,
        image_dir,
        cloud.xyz,
        cleaned,
        normals=cloud.normals
        if cloud.normals is not None and len(cloud.normals) == len(cloud)
        else None,
        progress=report,
        cancel_token=cancel_token,
    )
    return cleaned


def _fill_holes(
    cloud: SparsePointCloud,
    model_dir: Path,
    image_dir: Path,
    fused_path: Path,
    report,
    cancel_token,
) -> SparsePointCloud:
    """The extra Fill holes step: the measured cloud is kept as
    fused_measured.ply, the points added as filled.ply, and fused.ply
    becomes both together."""
    from hylomorph.reconstruction import hole_fill

    report("Filling holes in smooth surfaces…")
    result = hole_fill.fill_holes(
        cloud.xyz,
        cloud.rgb,
        cloud.normals,
        model_dir,
        image_dir,
        progress=report,
        cancel_token=cancel_token,
    )
    check(cancel_token)
    if result.added == 0:
        report("No closed holes to fill.")
        return cloud
    n = len(cloud)
    shutil.copyfile(fused_path, fused_path.with_name("fused_measured.ply"))
    added = SparsePointCloud(xyz=result.xyz[n:], rgb=result.rgb[n:], normals=result.normals[n:])
    write_ply_points(added, fused_path.with_name("filled.ply"))
    merged = SparsePointCloud(xyz=result.xyz, rgb=result.rgb, normals=result.normals)
    write_ply_points(merged, fused_path)
    report(
        f"Filled holes with {result.added:,} points ({100 * result.added / n:.0f}% of the measured cloud); "
        "they are also in filled.ply."
    )
    return merged


def _depth_map_size(path: Path) -> tuple[int, int] | None:
    """(width, height) from a COLMAP depth map's text header."""
    try:
        with path.open("rb") as f:
            head = f.read(64).split(b"&")
        return int(head[0]), int(head[1])
    except (OSError, ValueError, IndexError):
        return None


def _fusion_masks(
    chunk: Chunk, model_dir: Path, dense_dir: Path, input_type: str, report
) -> Path | None:
    """The chunk's photo masks carried into the undistorted images, at the
    depth maps' size, for stereo fusion (masked pixels give no points)."""
    if not chunk.masks_dir or not chunk.masks_enabled:
        return None
    from hylomorph.reconstruction import masks as photo_masks

    sizes = {}
    for path in (dense_dir / "stereo" / "depth_maps").glob(f"*.{input_type}.bin"):
        size = _depth_map_size(path)
        if size is not None:
            sizes[path.name[: -len(f".{input_type}.bin")]] = size
    carried = photo_masks.undistorted_masks(
        chunk, chunk.masks_dir, model_dir, dense_dir / "sparse", sizes
    )
    if not carried:
        return None
    out = dense_dir / "masks"
    photo_masks.write_png_masks(carried, out)
    report(f"Applying masks to {len(carried)} photo(s): no dense points from masked areas.")
    return out


def _image_size(path: Path) -> tuple[int, int]:
    try:
        from PIL import Image

        with Image.open(path) as image:
            return image.size
    except Exception:  # noqa: BLE001 — only used for the time calibration
        return (0, 0)


def _remove_depth_maps(dense_dir: Path) -> int:
    """Delete stereo/{depth,normal}_maps and consistency graphs: tens of GB
    for a few hundred photos, needed only to fuse, which is done."""
    freed = 0
    for name in ("depth_maps", "normal_maps", "consistency_graphs"):
        folder = dense_dir / "stereo" / name
        if folder.is_dir():
            freed += sum(f.stat().st_size for f in folder.rglob("*") if f.is_file())
            shutil.rmtree(folder, ignore_errors=True)
    return freed


def load_dense_cloud(path: Path) -> SparsePointCloud | None:
    """A dense cloud saved by an earlier run (or point edit), or None."""
    if not path.is_file():
        return None
    try:
        return read_ply_points(path)
    except (OSError, ValueError, KeyError):
        return None


def write_ply_points(cloud: SparsePointCloud, path: Path) -> None:
    """Binary PLY in COLMAP's fused.ply layout (x y z [nx ny nz] r g b)."""
    fields = [("x", "<f4"), ("y", "<f4"), ("z", "<f4")]
    if cloud.normals is not None:
        fields += [("nx", "<f4"), ("ny", "<f4"), ("nz", "<f4")]
    fields += [("red", "u1"), ("green", "u1"), ("blue", "u1")]
    data = np.empty(len(cloud), dtype=np.dtype(fields))
    data["x"], data["y"], data["z"] = cloud.xyz.T
    if cloud.normals is not None:
        data["nx"], data["ny"], data["nz"] = cloud.normals.T
    data["red"], data["green"], data["blue"] = cloud.rgb.T
    names = {"<f4": "float", "u1": "uchar"}
    header = (
        f"ply\nformat binary_little_endian 1.0\nelement vertex {len(cloud)}\n"
        + "".join(f"property {names[t]} {n}\n" for n, t in fields)
        + "end_header\n"
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    with tmp.open("wb") as handle:
        handle.write(header.encode("ascii"))
        handle.write(data.tobytes())
    tmp.replace(path)


_PLY_TYPES = {
    "char": "i1",
    "int8": "i1",
    "uchar": "u1",
    "uint8": "u1",
    "short": "i2",
    "int16": "i2",
    "ushort": "u2",
    "uint16": "u2",
    "int": "i4",
    "int32": "i4",
    "uint": "u4",
    "uint32": "u4",
    "float": "f4",
    "float32": "f4",
    "double": "f8",
    "float64": "f8",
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
