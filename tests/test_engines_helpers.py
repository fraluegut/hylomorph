from pathlib import Path

import numpy as np

from hylomorph.core.chunk import Chunk
from hylomorph.core.image import Image
from hylomorph.core.paths import windows_to_wsl, wsl_to_windows
from hylomorph.engines.colmap.mvs import read_ply_points
from hylomorph.engines.colmap.sfm import SparsePointCloud, staged_names


def test_windows_paths_translate_to_wsl() -> None:
    assert windows_to_wsl("C:\\Users\\Ana\\Imágenes\\a b.JPG") == Path("/mnt/c/Users/Ana/Imágenes/a b.JPG")
    assert windows_to_wsl('"D:\\fotos\\x.jpg"') == Path("/mnt/d/fotos/x.jpg")
    assert windows_to_wsl("\\\\wsl.localhost\\Ubuntu\\home\\ana") == Path("/home/ana")
    assert windows_to_wsl("/home/ana/x.jpg") == Path("/home/ana/x.jpg")
    assert wsl_to_windows(Path("/mnt/c/Users/x")) == "C:\\Users\\x"
    assert wsl_to_windows(Path("/home/x")) is None


def test_point_cloud_subset_and_len() -> None:
    cloud = SparsePointCloud(xyz=[(0, 0, 0), (1, 1, 1), (2, 2, 2)], rgb=[(1, 2, 3)] * 3)
    assert len(cloud) == 3
    part = cloud.subset(np.array([True, False, True]))
    assert len(part) == 2
    assert part.xyz[1].tolist() == [2.0, 2.0, 2.0]
    assert len(SparsePointCloud()) == 0


def test_read_binary_ply(tmp_path: Path) -> None:
    dtype = np.dtype([("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("nx", "<f4"), ("ny", "<f4"), ("nz", "<f4"),
                      ("red", "u1"), ("green", "u1"), ("blue", "u1")])
    data = np.zeros(2, dtype=dtype)
    data["x"], data["nz"], data["red"] = [1.5, -2.0], [1.0, -1.0], [255, 7]
    header = (
        "ply\nformat binary_little_endian 1.0\nelement vertex 2\n"
        + "".join(f"property float {n}\n" for n in ("x", "y", "z", "nx", "ny", "nz"))
        + "property uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n"
    )
    path = tmp_path / "fused.ply"
    path.write_bytes(header.encode("ascii") + data.tobytes())
    cloud = read_ply_points(path)
    assert cloud.xyz[:, 0].tolist() == [1.5, -2.0]
    assert cloud.rgb[:, 0].tolist() == [255, 7]
    assert cloud.normals is not None and cloud.normals[:, 2].tolist() == [1.0, -1.0]


def test_staged_names_disambiguate_duplicates() -> None:
    chunk = Chunk()
    for image_id, folder in (("a1", "day1"), ("b2", "day2"), ("c3", "day2")):
        name = "DSC_0001.JPG" if image_id != "c3" else "DSC_0002.JPG"
        chunk.images[image_id] = Image(id=image_id, path=Path(f"/photos/{folder}/{name}"))
    names = staged_names(chunk)
    assert names["a1"] == "a1_DSC_0001.JPG"
    assert names["b2"] == "b2_DSC_0001.JPG"
    assert names["c3"] == "DSC_0002.JPG"
