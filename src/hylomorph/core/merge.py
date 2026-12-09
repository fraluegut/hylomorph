"""Several chunks as one, as Metashape's Align Chunks and Merge Chunks.

Align Chunks finds, for each chunk, the similarity (scale, rotation,
shift) that puts its cloud in the reference chunk's frame, from:

- cameras: photos both chunks aligned (the same files);
- markers: markers with the same label placed in both;
- georeference: both are in the same map system (GPS or ground control).

Merge Chunks then makes a new chunk with every photo, one alignment (the
cameras and tie points of all, in the reference frame, a photo both
aligned kept once), the dense clouds put together and the markers joined
by label; DEM, orthomosaic and model are built on it as on any chunk.
"""

from __future__ import annotations

import os
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from uuid import uuid4

import numpy as np

from hylomorph.core.paths import link_or_copy

METHODS = ("Cameras", "Markers", "Georeference")


@dataclass
class ChunkAlignment:
    """other chunk -> reference chunk: x_ref = scale * R x + t."""

    reference: str  # chunk id
    method: str
    scale: float
    rotation: list[list[float]]
    translation: list[float]
    pairs: int  # correspondences used
    rms: float  # their residual, in reference units
    model_dir: str  # the alignment it applies to

    def apply(self, xyz: np.ndarray) -> np.ndarray:
        return self.scale * np.asarray(xyz, dtype=np.float64) @ np.asarray(
            self.rotation
        ).T + np.asarray(self.translation)

    def to_json(self) -> dict:
        return asdict(self)

    @classmethod
    def from_json(cls, data: dict) -> ChunkAlignment:
        known = set(cls.__dataclass_fields__)
        return cls(**{k: v for k, v in data.items() if k in known})


def identity(reference: str, model_dir: str) -> ChunkAlignment:
    return ChunkAlignment(
        reference, "Reference", 1.0, np.eye(3).tolist(), [0.0, 0.0, 0.0], 0, 0.0, model_dir
    )


def robust_similarity(
    src: np.ndarray, dst: np.ndarray, rounds: int = 4
) -> tuple[float, np.ndarray, np.ndarray, np.ndarray]:
    """Umeyama, refitted without pairs far off (3x the median residual).
    Returns s, R, t and the pairs kept."""
    from hylomorph.core.georef import umeyama

    src, dst = np.asarray(src, dtype=np.float64), np.asarray(dst, dtype=np.float64)
    if len(src) < 3:
        raise ValueError("At least three correspondences are needed")
    keep = np.ones(len(src), dtype=bool)
    origin = dst.mean(axis=0)
    for _ in range(rounds):
        s, r, t = umeyama(src[keep], dst[keep] - origin)
        residual = np.linalg.norm(s * src @ r.T + t - (dst - origin), axis=1)
        limit = max(3 * float(np.median(residual[keep])), 1e-12)
        new = residual <= limit
        if new.sum() < 3 or (new == keep).all():
            break
        keep = new
    return s, r, t + origin, keep


def _centres(chunk, model_dir: str) -> dict[str, np.ndarray]:
    """Image id -> camera centre, for the chunk's aligned photos."""
    import pycolmap

    from hylomorph.reconstruction.masks import alignment_names

    names = alignment_names(chunk)
    rec = pycolmap.Reconstruction(str(model_dir))
    return {
        names[im.name]: np.asarray(im.projection_center())
        for im in rec.images.values()
        if im.has_pose and im.name in names
    }


def _photo_key(image) -> str:
    return os.path.realpath(str(image.path))


def align_by_cameras(reference, other) -> ChunkAlignment:
    ref = _centres(reference, reference.sparse_model_dir)
    oth = _centres(other, other.sparse_model_dir)
    by_key = {_photo_key(reference.images[i]): i for i in ref}
    pairs = [
        (oth[i], ref[by_key[_photo_key(other.images[i])]])
        for i in oth
        if _photo_key(other.images[i]) in by_key
    ]
    if len(pairs) < 3:
        # The same file names (copies of the same photos elsewhere).
        by_name = {reference.images[i].path.name: i for i in ref}
        pairs = [
            (oth[i], ref[by_name[other.images[i].path.name]])
            for i in oth
            if other.images[i].path.name in by_name
        ]
    if len(pairs) < 3:
        raise ValueError(
            f"“{other.name}” shares fewer than three aligned photos with “{reference.name}”"
        )
    return _fit(
        reference,
        other,
        "Cameras",
        np.array([p[0] for p in pairs]),
        np.array([p[1] for p in pairs]),
    )


def align_by_markers(reference, other) -> ChunkAlignment:
    from hylomorph.core import gcp

    def located(chunk) -> dict[str, np.ndarray]:
        cams = gcp.Cameras(chunk, chunk.sparse_model_dir)
        out = {}
        for data in chunk.markers:
            m = gcp.Marker.from_json(data)
            point, _err = cams.locate(m)
            if point is not None:
                out[m.label] = point
        return out

    ref, oth = located(reference), located(other)
    common = sorted(set(ref) & set(oth))
    if len(common) < 3:
        raise ValueError(
            f"“{other.name}” and “{reference.name}” have fewer than three markers with the same "
            "label placed on two photos or more in each"
        )
    return _fit(
        reference,
        other,
        "Markers",
        np.array([oth[k] for k in common]),
        np.array([ref[k] for k in common]),
    )


def align_by_georeference(reference, other, ref_frame, other_frame) -> ChunkAlignment:
    """Both chunks in one map system: cloud -> map -> reference cloud."""
    if ref_frame.epsg is None or ref_frame.epsg != other_frame.epsg:
        raise ValueError(
            f"“{other.name}” and “{reference.name}” are not in the same map system (photos' GPS or "
            "ground control in one EPSG)"
        )
    sample = np.array(list(_centres(other, other.sparse_model_dir).values()))
    if len(sample) < 3:
        raise ValueError(f"“{other.name}” has too few aligned photos")
    # Spread the sample over the cameras' bounding box, not only their line.
    lo, hi = sample.min(axis=0), sample.max(axis=0)
    grid = lo + (hi - lo) * np.array([[a, b, c] for a in (0, 1) for b in (0, 1) for c in (0, 1)])
    sample = np.vstack([sample, grid])
    target = ref_frame.to_cloud(other_frame.to_plane(sample))
    return _fit(reference, other, "Georeference", sample, target)


def _fit(reference, other, method: str, src: np.ndarray, dst: np.ndarray) -> ChunkAlignment:
    s, r, t, keep = robust_similarity(src, dst)
    residual = np.linalg.norm(s * src[keep] @ r.T + t - dst[keep], axis=1)
    return ChunkAlignment(
        reference.id,
        method,
        float(s),
        r.tolist(),
        t.tolist(),
        int(keep.sum()),
        float(np.sqrt((residual**2).mean())),
        str(other.sparse_model_dir),
    )


# -------------------------------------------------------------------- merge


@dataclass
class MergeResult:
    chunk: object  # the new Chunk
    images: int
    cameras: int
    tie_points: int
    dense_points: int
    markers: int


def merge(
    chunks: list,
    alignments: dict[str, ChunkAlignment],
    root: Path,
    name: str = "Merged Chunk",
    dense: bool = True,
    progress=None,
) -> MergeResult:
    """A new chunk from `chunks` (the first is the reference; alignments[
    chunk id] puts each in its frame). Files go under root/sparse/<id>/."""
    import pycolmap

    from hylomorph.core import gcp
    from hylomorph.core.chunk import Chunk, ReconstructionStatus, staged_names
    from hylomorph.engines.colmap import mvs
    from hylomorph.engines.colmap.sfm import SparsePointCloud
    from hylomorph.reconstruction.masks import alignment_names

    say = progress or (lambda _m: None)
    reference = chunks[0]
    merged = Chunk(name=name)
    # Photos: each file once (the reference's record when both have it).
    owner: dict[str, tuple[object, str]] = {}  # merged image id -> (source chunk, source image id)
    by_key: dict[str, str] = {}
    for chunk in chunks:
        for image_id, image in chunk.images.items():
            key = _photo_key(image)
            if key in by_key:
                continue
            new_id = image_id if image_id not in merged.images else uuid4().hex[:12]
            merged.images[new_id] = image.model_copy(update={"id": new_id})
            owner[new_id] = (chunk, image_id)
            by_key[key] = new_id
    names = staged_names(merged)

    work = root / "sparse" / merged.id / f"align_merge_{time.strftime('%Y%m%d_%H%M%S')}"
    model_dir = work / "sparse" / "0"
    images_dir = work / "images"
    model_dir.mkdir(parents=True)
    images_dir.mkdir()

    out = pycolmap.Reconstruction()
    next_camera = 1
    next_image = 1
    placed: set[str] = set()  # merged image ids already in the model
    tie_points = 0
    for chunk in chunks:
        say(f"Merging the alignment of {chunk.name}…")
        align = alignments[chunk.id]
        rec = pycolmap.Reconstruction(str(chunk.sparse_model_dir))
        rec.transform(
            pycolmap.Sim3d(
                align.scale,
                pycolmap.Rotation3d(np.asarray(align.rotation)),
                np.asarray(align.translation),
            )
        )
        source_names = alignment_names(chunk)
        camera_map: dict[int, int] = {}
        image_map: dict[int, int] = {}
        for old_id, image in rec.images.items():
            source_id = source_names.get(image.name)
            if source_id is None or not image.has_pose:
                continue
            new_image_id = by_key.get(_photo_key(chunk.images[source_id]))
            if new_image_id is None or new_image_id in placed:
                continue  # aligned in an earlier chunk already
            if image.camera_id not in camera_map:
                camera = rec.cameras[image.camera_id]
                copy = pycolmap.Camera(
                    model=camera.model,
                    width=camera.width,
                    height=camera.height,
                    params=camera.params,
                    camera_id=next_camera,
                )
                out.add_camera_with_trivial_rig(copy)
                camera_map[image.camera_id] = next_camera
                next_camera += 1
            name_in_model = names[new_image_id]
            points = pycolmap.Point2DList(
                [pycolmap.Point2D(np.asarray(p.xy)) for p in image.points2D]
            )
            new = pycolmap.Image(
                name=name_in_model,
                points2D=points,
                camera_id=camera_map[image.camera_id],
                image_id=next_image,
            )
            out.add_image_with_trivial_frame(new, image.cam_from_world())
            image_map[old_id] = next_image
            next_image += 1
            placed.add(new_image_id)
            source = Path(chunk.alignment_image_dir or "") / image.name
            target = images_dir / name_in_model
            if source.exists() and not target.exists():
                link_or_copy(target, source.resolve())
        for point in rec.points3D.values():
            elements = [
                (image_map[e.image_id], e.point2D_idx)
                for e in point.track.elements
                if e.image_id in image_map
            ]
            if len(elements) < 2:
                continue
            track = pycolmap.Track()
            for image_id, idx in elements:
                track.add_element(image_id, idx)
            out.add_point3D(np.asarray(point.xyz), track, np.asarray(point.color))
            tie_points += 1
    out.update_point_3d_errors()
    out.write(str(model_dir))

    merged.alignment_dir = str(work)
    merged.sparse_model_dir = str(model_dir)
    merged.alignment_image_dir = str(images_dir)
    merged.sparse_cloud_status = ReconstructionStatus.BUILT
    merged.sparse_point_count = out.num_points3D()
    merged.camera_count_aligned = out.num_reg_images()
    merged.mean_reprojection_error = float(out.compute_mean_reprojection_error())
    merged.mean_track_length = float(out.compute_mean_track_length())
    for key in (
        "metres_per_unit",
        "scale_source",
        "up_axis",
        "model_rotation",
        "model_translation",
        "ground_level",
    ):
        setattr(merged, key, getattr(reference, key))
    if merged.scale_source:
        merged.scale_source = f"{merged.scale_source} (from {reference.name})"

    dense_points = 0
    if dense:
        clouds = []
        for chunk in chunks:
            if chunk.dense_cloud_status != ReconstructionStatus.BUILT or not chunk.dense_cloud_path:
                continue
            say(f"Merging the dense cloud of {chunk.name}…")
            cloud = mvs.load_dense_cloud(Path(chunk.dense_cloud_path))
            if cloud is None:
                continue
            align = alignments[chunk.id]
            rotation = np.asarray(align.rotation)
            normals = cloud.normals @ rotation.T if cloud.normals is not None else None
            clouds.append(SparsePointCloud(align.apply(cloud.xyz), cloud.rgb, normals))
        if clouds:
            with_normals = all(c.normals is not None for c in clouds)
            joined = SparsePointCloud(
                np.vstack([c.xyz for c in clouds]),
                np.vstack([c.rgb for c in clouds]),
                np.vstack([c.normals for c in clouds if c.normals is not None])
                if with_normals
                else None,
            )
            dense_dir = work / "dense_merge"
            dense_dir.mkdir()
            path = dense_dir / "fused.ply"
            mvs.write_ply_points(joined, path)
            merged.dense_dir = str(dense_dir)
            merged.dense_cloud_path = str(path)
            merged.dense_point_count = dense_points = len(joined)
            merged.dense_cloud_status = ReconstructionStatus.BUILT
            merged.dense_quality = "Merged"

    # Markers joined by label; placements follow their photos.
    by_label: dict[str, gcp.Marker] = {}
    crs = None
    for chunk in chunks:
        ids = {image_id: by_key.get(_photo_key(img)) for image_id, img in chunk.images.items()}
        for data in chunk.markers:
            m = gcp.Marker.from_json(data)
            moved = {new_id: xy for i, xy in m.projections.items() if (new_id := ids.get(i))}
            if m.label in by_label:
                by_label[m.label].projections.update(
                    {k: v for k, v in moved.items() if k not in by_label[m.label].projections}
                )
            else:
                m.projections = moved
                by_label[m.label] = m
        crs = crs or chunk.marker_crs
    merged.markers = [m.to_json() for m in by_label.values()]
    merged.marker_crs = crs
    return MergeResult(
        merged, len(merged.images), out.num_reg_images(), tie_points, dense_points, len(by_label)
    )
