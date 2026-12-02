"""Surface reconstruction from a point cloud, via Open3D's Poisson solver.

Engine-agnostic: works on any SparsePointCloud (dense or sparse), not tied
to COLMAP. Requires the `mesh` extra (`pip install hylomorph[mesh]`).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from hylomorph.core.chunk import Chunk, ReconstructionStatus
from hylomorph.core.exceptions import EngineNotAvailableError
from hylomorph.engines.colmap.sfm import ProgressCallback, SparsePointCloud

#: fraction of lowest-density vertices trimmed after Poisson reconstruction
#: — Poisson extrapolates a closed surface even where points are sparse, so
#: the lowest-confidence fringe is cut away rather than shown as real geometry.
DENSITY_TRIM_QUANTILE = 0.02
POISSON_DEPTH = 9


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


def build_mesh(
    chunk: Chunk,
    point_cloud: SparsePointCloud,
    output_path: Path,
    progress: ProgressCallback | None = None,
) -> MeshResult:
    """Reconstruct a triangle mesh from a point cloud via screened Poisson.

    Mutates `chunk.mesh_status`, `chunk.mesh_vertex_count` and
    `chunk.mesh_face_count` in place.
    """
    report = progress or (lambda _msg: None)

    if not is_available():
        raise EngineNotAvailableError(
            "Meshing needs Open3D. Install it with: pip install hylomorph[mesh]"
        )
    if not point_cloud.xyz:
        raise ValueError("Point cloud is empty — build a dense cloud first")
    import numpy as np
    import open3d as o3d

    chunk.mesh_status = ReconstructionStatus.BUILDING

    report(f"Estimating normals for {len(point_cloud.xyz):,} points…")
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(np.asarray(point_cloud.xyz, dtype=np.float64))
    pcd.colors = o3d.utility.Vector3dVector(np.asarray(point_cloud.rgb, dtype=np.float64) / 255.0)
    pcd.estimate_normals(search_param=o3d.geometry.KDTreeSearchParamHybrid(radius=0.1, max_nn=30))
    pcd.orient_normals_consistent_tangent_plane(30)

    report(f"Running screened Poisson surface reconstruction (depth {POISSON_DEPTH})…")
    mesh, densities = o3d.geometry.TriangleMesh.create_from_point_cloud_poisson(
        pcd, depth=POISSON_DEPTH
    )

    report("Trimming low-confidence surface fringe…")
    densities_arr = np.asarray(densities)
    threshold = np.quantile(densities_arr, DENSITY_TRIM_QUANTILE)
    mesh.remove_vertices_by_mask(densities_arr < threshold)
    mesh.remove_unreferenced_vertices()
    mesh.compute_vertex_normals()

    output_path.parent.mkdir(parents=True, exist_ok=True)
    o3d.io.write_triangle_mesh(str(output_path), mesh)

    vertex_count = len(mesh.vertices)
    face_count = len(mesh.triangles)

    chunk.mesh_status = ReconstructionStatus.BUILT
    chunk.mesh_vertex_count = vertex_count
    chunk.mesh_face_count = face_count
    chunk.mesh_path = str(output_path)

    report(f"Done: {vertex_count:,} vertices, {face_count:,} faces.")

    return MeshResult(vertex_count=vertex_count, face_count=face_count, mesh_path=output_path)
