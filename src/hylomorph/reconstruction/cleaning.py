"""Finding floating points: noise and small blobs hanging in the air.

Two kinds, found separately and combined:

- **Stray points**: points much farther from their neighbours than is
  normal for this cloud (statistical outlier test on the k nearest
  neighbours).
- **Floating blobs**: small groups of points that are dense among
  themselves but not connected to the rest of the scene (false matches
  in the sky, bits of reflections…). The cloud is put on a voxel grid a
  few point-spacings wide; voxels that touch form one piece; pieces with
  only a tiny share of the points are floating.

Only a mask is returned: the caller shows the points in red and deletes
them through the normal, undoable point-deletion path.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from hylomorph.engines.cancel import CancelToken, check


@dataclass(frozen=True)
class CleanPreset:
    name: str
    #: Stray points: farther than mean + std_ratio * std from their neighbours.
    std_ratio: float
    #: Blob connectivity: voxel size in median point spacings.
    voxel_spacings: float
    #: Blobs with fewer than this share of all points are floating.
    min_piece_share: float
    description: str


CLEAN_PRESETS: dict[str, CleanPreset] = {
    p.name: p
    for p in (
        CleanPreset("Gentle", 3.0, 6.0, 0.0005, "Only obvious noise and tiny specks."),
        CleanPreset("Normal", 2.2, 5.0, 0.002, "Noise and small blobs floating in the air."),
        CleanPreset(
            "Strong", 1.6, 4.0, 0.01, "Also larger detached pieces — check before deleting."
        ),
    )
}
DEFAULT_CLEAN = "Normal"
NEIGHBOURS = 16


@dataclass
class CleanResult:
    mask: np.ndarray  # True = floating
    stray: int
    in_blobs: int
    blobs: int
    spacing: float

    @property
    def count(self) -> int:
        return int(self.mask.sum())


def estimate_seconds(points: int) -> float:
    """Model seconds (measured: 660k points in ~1.4 s)."""
    return 0.3 + 1.7e-6 * points


def _o3d_cloud(xyz: np.ndarray):
    import open3d as o3d

    cloud = o3d.geometry.PointCloud()
    cloud.points = o3d.utility.Vector3dVector(np.asarray(xyz, dtype=np.float64))
    return cloud


def median_spacing(xyz: np.ndarray, sample: int = 20000) -> float:
    import open3d as o3d

    rng = np.random.default_rng(0)
    pick = rng.choice(len(xyz), size=min(sample, len(xyz)), replace=False)
    tree = o3d.geometry.KDTreeFlann(_o3d_cloud(xyz))
    dists = []
    for i in pick:
        _, _, d2 = tree.search_knn_vector_3d(xyz[i], 2)
        if len(d2) == 2:
            dists.append(d2[1])
    return float(np.sqrt(np.median(dists))) if dists else 1.0


def _pieces(xyz: np.ndarray, voxel: float) -> tuple[np.ndarray, int]:
    """Label of the connected voxel piece each point belongs to."""
    keys = np.floor((xyz - xyz.min(axis=0)) / voxel).astype(np.int64)
    unique, inverse = np.unique(keys, axis=0, return_inverse=True)
    inverse = inverse.reshape(-1)
    # Connected voxels: DBSCAN on voxel centres with eps just over the
    # diagonal of a voxel (26-neighbourhood), every voxel a core point.
    centres = _o3d_cloud(unique.astype(np.float64))
    labels = np.asarray(centres.cluster_dbscan(eps=1.75, min_points=1, print_progress=False))
    return labels[inverse], int(labels.max()) + 1


def find_floating_points(
    xyz: np.ndarray,
    preset: str = DEFAULT_CLEAN,
    progress: Callable[[str], None] | None = None,
    cancel_token: CancelToken | None = None,
) -> CleanResult:
    say = progress or (lambda _m: None)
    settings = CLEAN_PRESETS[preset]
    xyz = np.asarray(xyz, dtype=np.float64)
    n = len(xyz)
    if n < NEIGHBOURS * 4:
        return CleanResult(np.zeros(n, dtype=bool), 0, 0, 0, 0.0)

    say(f"Measuring point spacing ({n:,} points)…")
    spacing = median_spacing(xyz)
    check(cancel_token)

    say("Finding stray points…")
    _, kept = _o3d_cloud(xyz).remove_statistical_outlier(
        nb_neighbors=NEIGHBOURS, std_ratio=settings.std_ratio
    )
    stray = np.ones(n, dtype=bool)
    stray[np.asarray(kept, dtype=np.int64)] = False
    check(cancel_token)

    say("Finding floating blobs…")
    rest = np.flatnonzero(~stray)
    labels, count = _pieces(xyz[rest], spacing * settings.voxel_spacings)
    sizes = np.bincount(labels, minlength=count)
    small = sizes < max(settings.min_piece_share * len(rest), 8)
    small[np.argmax(sizes)] = False  # the main scene is never floating
    blob_points = small[labels]
    mask = stray.copy()
    mask[rest[blob_points]] = True
    result = CleanResult(mask, int(stray.sum()), int(blob_points.sum()), int(small.sum()), spacing)
    say(
        f"Found {result.count:,} floating points ({result.count / n:.1%}): "
        f"{result.stray:,} stray, {result.in_blobs:,} in {result.blobs:,} small blobs"
    )
    return result
