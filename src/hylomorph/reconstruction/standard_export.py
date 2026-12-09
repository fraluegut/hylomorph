"""Exports in the formats other programs read: point clouds as LAS / LAZ
(with the coordinate system), PLY (double precision) or XYZ text, and the
textured model as Cesium 3D Tiles (a level-of-detail tree any 3D Tiles
viewer streams: CesiumJS, Cesium ion, QGIS, Unreal / Unity plug-ins).

Everything is written in map coordinates (mapping.MapFrame: the ground
control or GPS map system, or the view's upright frame in metres/units).
"""

from __future__ import annotations

import json
import math
import struct
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np

POINT_FORMATS = ("LAS", "LAZ", "PLY", "XYZ")
SUFFIX = {"LAS": ".las", "LAZ": ".laz", "PLY": ".ply", "XYZ": ".xyz"}
#: 3D Tiles: faces in a leaf tile; parents are simplified to about this.
TILE_FACES = 150_000
MAX_DEPTH = 8


# ------------------------------------------------------------------ points


def _geokeys(epsg: int) -> tuple[list[int], int]:
    """GeoTIFF keys for a projected EPSG (in metres)."""
    keys = [
        1,
        1,
        0,
        4,
        1024,
        0,
        1,
        1,  # GTModelType: projected
        1025,
        0,
        1,
        1,  # GTRasterType: pixel is area
        3072,
        0,
        1,
        epsg,  # ProjectedCSType
        3076,
        0,
        1,
        9001,
    ]  # ProjLinearUnits: metre
    return keys, 4


def export_points(
    xyz: np.ndarray,
    rgb: np.ndarray,
    normals: np.ndarray | None,
    frame,
    path: Path,
    fmt: str,
    progress: Callable[[str], None] | None = None,
) -> Path:
    """The cloud in map coordinates, as `fmt` (POINT_FORMATS)."""
    say = progress or (lambda _m: None)
    path = Path(path)
    plane = frame.to_plane(np.asarray(xyz, dtype=np.float64))
    rgb = np.asarray(rgb, dtype=np.uint8)
    say(f"Writing {len(plane):,} points as {fmt}…")
    if fmt in ("LAS", "LAZ"):
        import laspy

        header = laspy.LasHeader(point_format=2, version="1.2")
        lo = np.floor(plane.min(axis=0)) if len(plane) else np.zeros(3)
        # Millimetres in metres; a thousandth of the size otherwise.
        step = 0.001 if frame.units == "m" else max(float(np.ptp(plane, axis=0).max()) * 1e-7, 1e-9)
        header.offsets = lo
        header.scales = np.array([step, step, step])
        header.system_identifier = "Hylomorph Studio"
        header.generating_software = "Hylomorph Studio"
        if frame.epsg:
            from laspy.vlrs.known import GeoKeyDirectoryVlr

            vlr = GeoKeyDirectoryVlr()
            keys, _count = _geokeys(int(frame.epsg))
            vlr.parse_record_data(struct.pack(f"<{len(keys)}H", *keys))
            header.vlrs.append(vlr)
        las = laspy.LasData(header)
        las.x, las.y, las.z = plane[:, 0], plane[:, 1], plane[:, 2]
        # 16-bit colour, as LAS readers expect.
        las.red, las.green, las.blue = (
            rgb[:, 0].astype(np.uint16) * 257,
            rgb[:, 1].astype(np.uint16) * 257,
            rgb[:, 2].astype(np.uint16) * 257,
        )
        if fmt == "LAZ":
            las.write(str(path), laz_backend=laspy.LazBackend.Lazrs)
        else:
            las.write(str(path))
        if frame.epsg:
            _write_prj(path, int(frame.epsg))
    elif fmt == "PLY":
        fields = [("x", "<f8"), ("y", "<f8"), ("z", "<f8")]
        has_n = normals is not None and len(normals) == len(plane)
        if has_n:
            fields += [("nx", "<f4"), ("ny", "<f4"), ("nz", "<f4")]
        fields += [("red", "u1"), ("green", "u1"), ("blue", "u1")]
        data = np.empty(len(plane), dtype=np.dtype(fields))
        data["x"], data["y"], data["z"] = plane.T
        if has_n:
            n = np.asarray(normals, dtype=np.float64) @ np.asarray(frame.linear).T
            n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
            data["nx"], data["ny"], data["nz"] = n.T
        data["red"], data["green"], data["blue"] = rgb.T
        kinds = {"<f8": "double", "<f4": "float", "u1": "uchar"}
        header = [
            "ply",
            "format binary_little_endian 1.0",
            "comment Hylomorph Studio",
            f"comment crs {frame.crs_name}" + (f" EPSG:{frame.epsg}" if frame.epsg else ""),
            f"element vertex {len(plane)}",
        ]
        header += [f"property {kinds[t]} {name}" for name, t in fields] + ["end_header"]
        with open(path, "wb") as f:
            f.write(("\n".join(header) + "\n").encode())
            f.write(data.tobytes())
    elif fmt == "XYZ":
        decimals = 3 if frame.units == "m" else 6
        table = np.c_[plane, rgb]
        np.savetxt(
            path,
            table,
            fmt=[f"%.{decimals}f"] * 3 + ["%d"] * 3,
            delimiter=" ",
            header="x y z r g b",
            comments="// ",
        )
    else:
        raise ValueError(f"Unknown point format: {fmt}")
    return path


def _write_prj(path: Path, epsg: int) -> None:
    """A .prj with the UTM WKT (ESRI style), for readers that ignore the
    LAS GeoKeys; only for WGS 84 / UTM, which can be written from scratch."""
    if not (32601 <= epsg <= 32660 or 32701 <= epsg <= 32760):
        return
    zone, north = epsg % 100, epsg < 32700
    wkt = (
        f'PROJCS["WGS_1984_UTM_Zone_{zone}{"N" if north else "S"}",GEOGCS["GCS_WGS_1984",DATUM["D_WGS_1984",'
        'SPHEROID["WGS_1984",6378137.0,298.257223563]],PRIMEM["Greenwich",0.0],UNIT["Degree",0.0174532925199433]]'
        ',PROJECTION["Transverse_Mercator"],PARAMETER["False_Easting",500000.0],PARAMETER["False_Northing",'
        f'{0.0 if north else 10000000.0}],PARAMETER["Central_Meridian",{(zone - 1) * 6 - 180 + 3}.0],'
        'PARAMETER["Scale_Factor",0.9996],PARAMETER["Latitude_Of_Origin",0.0],UNIT["Meter",1.0]]'
    )
    path.with_suffix(".prj").write_text(wkt)


# ------------------------------------------------------------------- tiles


@dataclass
class TilesResult:
    folder: Path
    tiles: int
    depth: int
    faces: int
    georeferenced: bool


def _site_frame(
    frame, centre_map: np.ndarray
) -> tuple[Callable[[np.ndarray], np.ndarray], np.ndarray | None]:
    """map -> local east/north/up metres at the site centre, and the 4x4
    tile transform from there into ECEF (None when not georeferenced)."""
    from hylomorph.core import georef

    epsg = frame.epsg
    zone = None
    if epsg and (32601 <= epsg <= 32660 or 32701 <= epsg <= 32760):
        zone = (epsg % 100, epsg < 32700)
    elif epsg and 25828 <= epsg <= 25838:  # ETRS89 / UTM: within centimetres of WGS 84 here
        zone = (epsg - 25800, True)
    if zone is None:
        return (lambda p: np.asarray(p, dtype=np.float64) - centre_map), None
    lat0, lon0 = georef.utm_to_geodetic(
        np.array([centre_map[0]]), np.array([centre_map[1]]), *zone
    )[0]
    h0 = float(centre_map[2])
    origin = georef.geodetic_to_ecef(np.array([lat0]), np.array([lon0]), np.array([h0]))[0]
    axes = georef.enu_axes(lat0, lon0)

    def to_local(p: np.ndarray) -> np.ndarray:
        p = np.asarray(p, dtype=np.float64)
        geo = georef.utm_to_geodetic(p[:, 0], p[:, 1], *zone)
        ecef = georef.geodetic_to_ecef(geo[:, 0], geo[:, 1], p[:, 2])
        return (ecef - origin) @ axes.T

    transform = np.eye(4)
    transform[:3, :3] = axes.T  # columns: east, north, up in ECEF
    transform[:3, 3] = origin
    return to_local, transform


def _glb(
    positions: np.ndarray,
    indices: np.ndarray,
    uvs: np.ndarray | None,
    colours: np.ndarray | None,
    texture_uri: str | None,
) -> bytes:
    """One mesh primitive as GLB: z-up local metres turned to glTF's y-up."""
    pos = np.c_[positions[:, 0], positions[:, 2], -positions[:, 1]].astype(np.float32)
    chunks: list[bytes] = []
    views, accessors = [], []

    def add(data: np.ndarray, kind: str, component: int, target: int, minmax: bool = False) -> int:
        raw = np.ascontiguousarray(data).tobytes()
        offset = sum(len(c) for c in chunks)
        chunks.append(raw + b"\0" * (-len(raw) % 4))
        views.append({"buffer": 0, "byteOffset": offset, "byteLength": len(raw), "target": target})
        acc = {
            "bufferView": len(views) - 1,
            "componentType": component,
            "count": len(data),
            "type": kind,
        }
        if minmax:
            acc["min"], acc["max"] = data.min(axis=0).tolist(), data.max(axis=0).tolist()
        if component == 5121:
            acc["normalized"] = True
        accessors.append(acc)
        return len(accessors) - 1

    attributes = {"POSITION": add(pos, "VEC3", 5126, 34962, minmax=True)}
    material: dict = {"pbrMetallicRoughness": {"metallicFactor": 0.0, "roughnessFactor": 1.0}}
    extra: dict = {}
    if uvs is not None and texture_uri:
        attributes["TEXCOORD_0"] = add(uvs.astype(np.float32), "VEC2", 5126, 34962)
        material["pbrMetallicRoughness"]["baseColorTexture"] = {"index": 0}
        extra = {
            "images": [{"uri": texture_uri}],
            "textures": [{"sampler": 0, "source": 0}],
            "samplers": [{"magFilter": 9729, "minFilter": 9987, "wrapS": 33071, "wrapT": 33071}],
        }
    elif colours is not None:
        attributes["COLOR_0"] = add(
            np.c_[colours, np.full(len(colours), 255)].astype(np.uint8), "VEC4", 5121, 34962
        )
    material["extensions"] = {
        "KHR_materials_unlit": {}
    }  # photogrammetry: the light is in the colours
    index = add(indices.astype(np.uint32).ravel(), "SCALAR", 5125, 34963)
    gltf = {
        "asset": {"version": "2.0", "generator": "Hylomorph Studio"},
        "scene": 0,
        "scenes": [{"nodes": [0]}],
        "nodes": [{"mesh": 0}],
        "meshes": [{"primitives": [{"attributes": attributes, "indices": index, "material": 0}]}],
        "materials": [material],
        "extensionsUsed": ["KHR_materials_unlit"],
        "buffers": [{"byteLength": sum(len(c) for c in chunks)}],
        "bufferViews": views,
        "accessors": accessors,
        **extra,
    }
    js = json.dumps(gltf, separators=(",", ":")).encode()
    js += b" " * (-len(js) % 4)
    binary = b"".join(chunks)
    total = 12 + 8 + len(js) + 8 + len(binary)
    return (
        struct.pack("<III", 0x46546C67, 2, total)
        + struct.pack("<II", len(js), 0x4E4F534A)
        + js
        + struct.pack("<II", len(binary), 0x004E4942)
        + binary
    )


def _box(points: np.ndarray) -> list[float]:
    lo, hi = points.min(axis=0), points.max(axis=0)
    c, h = (lo + hi) / 2, np.maximum((hi - lo) / 2, 1e-3)
    return [*c.tolist(), float(h[0]), 0, 0, 0, float(h[1]), 0, 0, 0, float(h[2])]


def _sample_texture(texture: np.ndarray, uv: np.ndarray) -> np.ndarray:
    h, w = texture.shape[:2]
    x = np.clip((uv[:, 0] * (w - 1)).round().astype(np.int64), 0, w - 1)
    y = np.clip(((1 - uv[:, 1]) * (h - 1)).round().astype(np.int64), 0, h - 1)
    return texture[y, x, :3]


def export_tiles(
    texture_dir: Path,
    frame,
    model_to_cloud: Callable[[np.ndarray], np.ndarray] | None,
    out_dir: Path,
    progress: Callable[[str], None] | None = None,
    leaf_faces: int = TILE_FACES,
) -> TilesResult:
    """The textured model (texture_dir: viewport.npz + texture.png) as 3D
    Tiles 1.1 (glTF content, REPLACE refinement): leaves with the full
    mesh and texture, parents simplified with colours from the texture."""
    import open3d as o3d
    from PIL import Image as PILImage

    say = progress or (lambda _m: None)
    data = np.load(Path(texture_dir) / "viewport.npz")
    vertices = np.asarray(data["vertices"], dtype=np.float64)
    faces = np.asarray(data["faces"], dtype=np.int64)
    uvs = np.asarray(data["uvs"], dtype=np.float64)  # (faces, 3, 2), v up
    pages = data["face_page"] if "face_page" in data.files else np.zeros(len(faces), dtype=np.int64)
    if model_to_cloud is not None:
        vertices = model_to_cloud(vertices)
    plane = frame.to_plane(vertices)
    centre = (plane.min(axis=0) + plane.max(axis=0)) / 2
    to_local, transform = _site_frame(frame, centre)
    local = to_local(plane)

    out_dir = Path(out_dir)
    tiles_dir = out_dir / "tiles"
    tiles_dir.mkdir(parents=True, exist_ok=True)
    texture_files = sorted(Path(texture_dir).glob("texture*.png"))
    atlas = []
    for page, png in enumerate(texture_files):
        say(f"Texture {png.name}…")
        image = PILImage.open(png).convert("RGB")
        name = "texture.jpg" if page == 0 else f"texture_{page}.jpg"
        image.save(tiles_dir / name, quality=90)
        atlas.append(np.asarray(image))

    centroids = local[faces].mean(axis=1)
    counter = [0]
    depth_reached = [0]

    def leaf(ids: np.ndarray, name: str) -> list[str]:
        files = []
        for page in np.unique(pages[ids]):
            sel = ids[pages[ids] == page]
            corner_v = faces[sel].ravel()
            corner_uv = uvs[sel].reshape(-1, 2)
            key = np.c_[corner_v, np.round(corner_uv * 1e6)]
            unique, inverse = np.unique(key, axis=0, return_inverse=True)
            first = np.zeros(len(unique), dtype=np.int64)
            first[inverse.ravel()] = np.arange(len(inverse.ravel()))
            pos = local[corner_v[first]]
            uv = corner_uv[first].copy()
            uv[:, 1] = 1.0 - uv[:, 1]  # glTF: v down
            uri = "texture.jpg" if page == 0 else f"texture_{page}.jpg"
            file = f"{name}_{page}.glb" if page else f"{name}.glb"
            (tiles_dir / file).write_bytes(
                _glb(pos, inverse.reshape(-1, 3), uv, None, uri if atlas else None)
            )
            files.append(file)
        return files

    def simplified(ids: np.ndarray, name: str) -> tuple[str, float]:
        used, inverse = np.unique(faces[ids].ravel(), return_inverse=True)
        mesh = o3d.geometry.TriangleMesh(
            o3d.utility.Vector3dVector(local[used]),
            o3d.utility.Vector3iVector(inverse.reshape(-1, 3).astype(np.int32)),
        )
        if atlas:  # vertex colours from the texture, at each vertex's first corner
            corner_uv = uvs[ids].reshape(-1, 2)
            corner_page = np.repeat(pages[ids], 3)
            colour = np.zeros((len(used), 3), dtype=np.float64)
            first = np.zeros(len(used), dtype=np.int64)
            first[inverse.ravel()] = np.arange(len(inverse.ravel()))
            for page, image in enumerate(atlas):
                sel = corner_page[first] == page
                colour[sel] = _sample_texture(image, corner_uv[first[sel]]) / 255.0
            mesh.vertex_colors = o3d.utility.Vector3dVector(colour)
        target = max(leaf_faces // 2, 1000)
        light = mesh.simplify_quadric_decimation(target)
        light.remove_unreferenced_vertices()
        pos = np.asarray(light.vertices)
        tri = np.asarray(light.triangles)
        col = (np.asarray(light.vertex_colors) * 255).round() if light.has_vertex_colors() else None
        file = f"{name}.glb"
        (tiles_dir / file).write_bytes(_glb(pos, tri, None, col, None))
        # Geometric error: the typical edge of the simplified mesh.
        area = float(light.get_surface_area()) if len(tri) else 0.0
        return file, math.sqrt(2 * area / max(len(tri), 1))

    def node(ids: np.ndarray, depth: int, name: str) -> dict:
        counter[0] += 1
        depth_reached[0] = max(depth_reached[0], depth)
        box = _box(local[np.unique(faces[ids].ravel())])
        if len(ids) <= leaf_faces or depth >= MAX_DEPTH:
            files = leaf(ids, name)
            tile = {"boundingVolume": {"box": box}, "geometricError": 0.0}
            if len(files) == 1:
                tile["content"] = {"uri": f"tiles/{files[0]}"}
            else:
                tile["contents"] = [{"uri": f"tiles/{f}"} for f in files]
            return tile
        say(f"Tile {name}: {len(ids):,} faces…")
        file, error = simplified(ids, name)
        c = centroids[ids]
        mid = np.median(c[:, :2], axis=0)
        children = []
        for k, quad in enumerate(
            (
                (c[:, 0] < mid[0]) & (c[:, 1] < mid[1]),
                (c[:, 0] >= mid[0]) & (c[:, 1] < mid[1]),
                (c[:, 0] < mid[0]) & (c[:, 1] >= mid[1]),
                (c[:, 0] >= mid[0]) & (c[:, 1] >= mid[1]),
            )
        ):
            if quad.any():
                children.append(node(ids[quad], depth + 1, f"{name}{k}"))
        return {
            "boundingVolume": {"box": box},
            "geometricError": error,
            "refine": "REPLACE",
            "content": {"uri": f"tiles/{file}"},
            "children": children,
        }

    say(f"Tiling {len(faces):,} faces…")
    root = node(np.arange(len(faces)), 0, "t")
    root["geometricError"] = max(root["geometricError"], 1e-3)
    if transform is not None:
        root["transform"] = transform.T.ravel().tolist()  # column-major
    tileset = {
        "asset": {"version": "1.1", "generator": "Hylomorph Studio"},
        "geometricError": root["geometricError"] * 4,
        "root": root,
    }
    (out_dir / "tileset.json").write_text(json.dumps(tileset, indent=1))
    return TilesResult(out_dir, counter[0], depth_reached[0], len(faces), transform is not None)
