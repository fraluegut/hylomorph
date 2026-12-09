"""Surface reconstruction from a point cloud, via Open3D's Poisson solver.

Engine-agnostic: works on any SparsePointCloud (dense or sparse), not tied
to COLMAP. Requires the `mesh` extra (`pip install hylomorph[mesh]`).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from hylomorph.core.chunk import Chunk, ReconstructionStatus
from hylomorph.core.exceptions import EngineNotAvailableError
from hylomorph.engines.cancel import CancelToken, check
from hylomorph.engines.colmap.sfm import ProgressCallback, SparsePointCloud

#: Metashape-style face-count presets: target faces = input points / ratio,
#: and how many octree levels below the cloud's own resolution Poisson
#: works at (0 = one octree cell per point spacing).
FACE_COUNT_PRESETS: dict[str, tuple[int, int]] = {"High": (5, 0), "Medium": (15, 1), "Low": (45, 2)}
#: Poisson octree depth limits. A fixed depth was the reason big scenes
#: came out blobby: depth 9 is a 512³ grid over the whole bounding box,
#: whether that box is a cup or a field. Depth is now derived from the
#: point spacing; 12 needs several GB of RAM on dense clouds.
MIN_DEPTH, MAX_DEPTH = 7, 12
#: Outlier removal before meshing: points whose mean distance to their
#: neighbours is this many standard deviations above average are dropped.
#: Stray fused points otherwise turn into blobs on the Poisson surface.
OUTLIER_NEIGHBOURS = 20
OUTLIER_STD_RATIO = 2.0
SPACING_SAMPLE = 200_000

#: Interpolation (Metashape's names) -> how the Poisson surface is trimmed.
#: Poisson always closes the surface, inventing geometry where there are
#: no points; this controls how much of that is kept.
#: - Disabled: keep only surface close to actual points (holes stay holes).
#: - Enabled: trim the lowest-density fringe (small gaps get filled).
#: - Extrapolated: keep everything (watertight).
INTERPOLATION_MODES = ("Disabled", "Enabled", "Extrapolated")
DENSITY_TRIM_QUANTILE = 0.02
#: Disabled mode: drop vertices farther than this many times the median
#: point spacing from the nearest input point.
DISABLED_DISTANCE_FACTOR = 3.0
NORMAL_NEIGHBOURS = 30


#: Surface methods: Poisson (smooth, closed; objects) or Delaunay with a
#: graph cut on the cameras' lines of sight (sharp, open where nothing was
#: seen; scenes, facades, terrain; dense cloud only) — see delaunay.py.
METHODS = ("Poisson", "Delaunay (visibility)")
#: Delaunay: triangles with an edge longer than this many times the median
#: edge bridge what no photo saw, and are dropped (as Meshroom does).
LARGE_TRIANGLE_FACTOR = 10.0


@dataclass
class MeshSettings:
    method: str = "Poisson"
    source: str = "Dense cloud"  # or "Sparse cloud"
    face_count: str = "Medium"  # High / Medium / Low / Custom
    custom_face_count: int = 200_000
    interpolation: str = "Enabled"
    vertex_colors: bool = True
    #: Set by the caller when the input was clipped to the region box.
    limited_to_region: bool = False


def is_available() -> bool:
    try:
        import open3d  # noqa: F401
    except ImportError:
        return False
    return True


@dataclass
class MeshResult:
    vertex_count: int
    face_count: int
    mesh_path: Path


def target_face_count(point_count: int, settings: MeshSettings) -> int:
    if settings.face_count == "Custom":
        return max(int(settings.custom_face_count), 100)
    ratio, _ = FACE_COUNT_PRESETS.get(settings.face_count, FACE_COUNT_PRESETS["Medium"])
    return max(point_count // ratio, 100)


def build_mesh(
    chunk: Chunk,
    point_cloud: SparsePointCloud,
    output_path: Path,
    progress: ProgressCallback | None = None,
    settings: MeshSettings | None = None,
    camera_centers: list[tuple[float, float, float]] | None = None,
    cancel_token: CancelToken | None = None,
) -> MeshResult:
    """Reconstruct a triangle mesh from a point cloud via screened Poisson.

    `camera_centers` (the aligned cameras) orient the normals: each point's
    normal is turned toward its nearest camera, which is fast and right for
    both objects shot from around and spaces shot from inside. Without
    them a slower tangent-plane propagation is used.

    Mutates `chunk.mesh_status`, `chunk.mesh_vertex_count` and
    `chunk.mesh_face_count` in place.
    """
    report = progress or (lambda _msg: None)
    settings = settings or MeshSettings()

    if not is_available():
        raise EngineNotAvailableError(
            "Meshing needs Open3D. Install it with: pip install hylomorph[mesh]"
        )
    if len(point_cloud) == 0:
        raise ValueError("Point cloud is empty — build a dense cloud first (or enlarge the region)")
    import open3d as o3d

    chunk.mesh_status = ReconstructionStatus.BUILDING
    target = target_face_count(point_cloud.xyz.shape[0], settings)
    if settings.method.startswith("Delaunay"):
        mesh = _delaunay_surface(chunk, point_cloud, settings, report, cancel_token)
    else:
        mesh = poisson_surface(point_cloud, settings, report, camera_centers, cancel_token)

    if len(mesh.triangles) > target:
        report(f"Decimating {len(mesh.triangles):,} faces to {target:,}…")
        mesh = mesh.simplify_quadric_decimation(target_number_of_triangles=target)
        mesh.remove_unreferenced_vertices()
    if not settings.vertex_colors:
        mesh.vertex_colors = o3d.utility.Vector3dVector()
    mesh.compute_vertex_normals()

    output_path.parent.mkdir(parents=True, exist_ok=True)
    o3d.io.write_triangle_mesh(str(output_path), mesh)  # type: ignore[arg-type]

    vertex_count = len(mesh.vertices)
    face_count = len(mesh.triangles)

    chunk.mesh_status = ReconstructionStatus.BUILT
    chunk.mesh_vertex_count = vertex_count
    chunk.mesh_face_count = face_count
    chunk.mesh_path = str(output_path)

    report(f"Done: {vertex_count:,} vertices, {face_count:,} faces.")

    return MeshResult(vertex_count=vertex_count, face_count=face_count, mesh_path=output_path)


def _delaunay_surface(
    chunk: Chunk,
    point_cloud: SparsePointCloud,
    settings: MeshSettings,
    report,
    cancel_token: CancelToken | None,
):
    import numpy as np

    from hylomorph.engines.colmap.mvs import read_ply_points
    from hylomorph.reconstruction import delaunay

    fused = Path(chunk.dense_cloud_path or "")
    vis_path = fused.with_name(fused.name + ".vis")
    if settings.source != "Dense cloud" or not vis_path.exists():
        raise ValueError(
            "Delaunay meshing needs the dense cloud and the photos that saw each point "
            "(fused.ply.vis): build the dense cloud again, or use Poisson."
        )
    report("Reading which photos saw each dense point…")
    original = read_ply_points(fused)
    visibility = delaunay.visibility_for(
        point_cloud.xyz, original.xyz, delaunay.read_visibility(vis_path)
    )
    cameras = delaunay.dense_cameras(fused.parent)
    mesh = delaunay.visibility_surface(
        point_cloud.xyz, point_cloud.rgb, visibility, cameras, report, cancel_token
    )
    v, f = np.asarray(mesh.vertices), np.asarray(mesh.triangles)
    if len(f):
        edges = np.stack(
            [np.linalg.norm(v[f[:, a]] - v[f[:, b]], axis=1) for a, b in ((0, 1), (1, 2), (2, 0))],
            1,
        )
        longest = edges.max(axis=1)
        large = longest > LARGE_TRIANGLE_FACTOR * np.median(longest)
        if large.any() and settings.interpolation != "Extrapolated":
            report(f"Dropping {int(large.sum()):,} large triangles over what no photo saw.")
            mesh.remove_triangles_by_mask(large)
            mesh.remove_unreferenced_vertices()
    return mesh


def poisson_surface(
    point_cloud: SparsePointCloud,
    settings: MeshSettings,
    progress: ProgressCallback | None = None,
    camera_centers: list[tuple[float, float, float]] | None = None,
    cancel_token: CancelToken | None = None,
):
    """Screened Poisson surface of a cloud, trimmed per the interpolation
    mode, not decimated. Returns an Open3D TriangleMesh (with vertex
    colours)."""
    import numpy as np
    import open3d as o3d

    report = progress or (lambda _msg: None)
    points = point_cloud.xyz
    region_note = " inside the region" if settings.limited_to_region else ""

    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(points)
    pcd.colors = o3d.utility.Vector3dVector(point_cloud.rgb.astype(np.float64) / 255.0)
    if point_cloud.normals is not None:
        pcd.normals = o3d.utility.Vector3dVector(point_cloud.normals)

    if len(pcd.points) > OUTLIER_NEIGHBOURS * 2:
        report(f"Removing stray points from {len(pcd.points):,}{region_note}…")
        pcd, _ = pcd.remove_statistical_outlier(OUTLIER_NEIGHBOURS, OUTLIER_STD_RATIO)
        report(f"Kept {len(pcd.points):,} of {points.shape[0]:,} points.")

    depth = poisson_depth(np.asarray(pcd.points), settings)

    if pcd.has_normals():
        # Dense fusion already gives each point a normal facing the camera
        # it was seen from — better than any re-estimate or re-orientation.
        report("Using the normals from dense fusion…")
    elif camera_centers:
        report(f"Estimating normals for {len(pcd.points):,} points…")
        pcd.estimate_normals(search_param=o3d.geometry.KDTreeSearchParamKNN(NORMAL_NEIGHBOURS))
        report("Orienting normals toward the cameras…")
        _orient_towards_cameras(pcd, np.asarray(camera_centers, dtype=np.float64))
    else:
        report(f"Estimating normals for {len(pcd.points):,} points…")
        pcd.estimate_normals(search_param=o3d.geometry.KDTreeSearchParamKNN(NORMAL_NEIGHBOURS))
        report("Orienting normals (tangent-plane propagation)…")
        pcd.orient_normals_consistent_tangent_plane(NORMAL_NEIGHBOURS)

    check(cancel_token)
    report(f"Running screened Poisson surface reconstruction (octree depth {depth})…")
    mesh, densities = o3d.geometry.TriangleMesh.create_from_point_cloud_poisson(
        pcd, depth=depth, linear_fit=True
    )

    check(cancel_token)
    densities_arr = np.asarray(densities)
    if settings.interpolation == "Enabled":
        report("Trimming low-confidence surface fringe…")
        mesh.remove_vertices_by_mask(
            densities_arr < np.quantile(densities_arr, DENSITY_TRIM_QUANTILE)
        )
    elif settings.interpolation == "Disabled":
        report("Removing surface not supported by points…")
        spacing = float(np.median(np.asarray(pcd.compute_nearest_neighbor_distance())))
        vertex_cloud = o3d.geometry.PointCloud(mesh.vertices)
        distance = np.asarray(vertex_cloud.compute_point_cloud_distance(pcd))
        mesh.remove_vertices_by_mask(distance > DISABLED_DISTANCE_FACTOR * max(spacing, 1e-12))  # type: ignore[arg-type]
    mesh.remove_unreferenced_vertices()
    return mesh


def poisson_depth(points, settings: MeshSettings) -> int:
    """Octree depth whose cells match the cloud's point spacing (minus the
    preset's offset): log2(bounding-box size / median spacing)."""
    import numpy as np
    import open3d as o3d

    if points.shape[0] < 10:
        return MIN_DEPTH
    rng = np.random.default_rng(0)
    sample = (
        points
        if points.shape[0] <= SPACING_SAMPLE
        else points[rng.choice(points.shape[0], SPACING_SAMPLE, replace=False)]
    )
    cloud = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(sample))
    spacing = float(np.median(np.asarray(cloud.compute_nearest_neighbor_distance())))
    # A random sample is sparser than the full cloud by sqrt(ratio) on a surface.
    spacing /= np.sqrt(points.shape[0] / sample.shape[0])
    extent = float((points.max(axis=0) - points.min(axis=0)).max())
    if spacing <= 0 or extent <= 0:
        return MIN_DEPTH
    offset = (
        0
        if settings.face_count == "Custom"
        else FACE_COUNT_PRESETS.get(settings.face_count, (0, 1))[1]
    )
    return int(np.clip(round(np.log2(extent / spacing)) - offset, MIN_DEPTH, MAX_DEPTH))


def _orient_towards_cameras(pcd, centers) -> None:
    import numpy as np
    import open3d as o3d

    points = np.asarray(pcd.points)
    normals = np.asarray(pcd.normals).copy()
    step = 50_000
    center_sq = (centers**2).sum(axis=1)
    for start in range(0, points.shape[0], step):
        block = points[start : start + step]
        d2 = center_sq[None, :] - 2.0 * block @ centers.T  # + |p|^2, same for every camera
        to_camera = centers[np.argmin(d2, axis=1)] - block
        flip = (normals[start : start + step] * to_camera).sum(axis=1) < 0
        normals[start : start + step][flip] *= -1
    pcd.normals = o3d.utility.Vector3dVector(normals)
