"""Export the model with its materials for Blender (and any glTF tool).

Writes a folder with:

- `model.glb` — the mesh in metres (when the scale is known), upright
  (glTF's +Y up), split into one primitive per material. Each material is
  a glTF PBR material (base colour, normal, roughness/metallic) with
  repeat-wrapped textures; UVs come from a box projection in real units,
  divided by the material's repeat size, so textures sit at true scale.
- `textures/` — the same images, plus each material's height map.
- `blender_setup.py` — run it in Blender (Scripting tab, or
  `blender --python blender_setup.py`): it imports `model.glb` and
  rebuilds every material as a Principled BSDF with *box*-projected
  textures in object space (no seams, no stretching on slanted walls) and
  height as bump.
- `export.json` — what was exported, with the scale and sizes.

Which material a face gets: the label of the site nearest its centre,
then a few rounds of majority vote over neighbouring faces so isolated
faces follow their surroundings.
"""

from __future__ import annotations

import json
import shutil
import struct
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from hylomorph.engines.cancel import CancelToken, check
from hylomorph.reconstruction import materials as mat

SMOOTHING_ROUNDS = 3
UNLABELLED = "Unlabelled"
REPEAT = 10497
LINEAR, LINEAR_MIPMAP_LINEAR = 9729, 9987


@dataclass
class ExportResult:
    out_dir: Path
    glb: Path
    faces: int
    materials: list[tuple[str, int]]  # (name, faces)
    metres: bool


def estimate_seconds(faces: int) -> float:
    return 2.0 + faces * 6e-6


# -- face labels -----------------------------------------------------------------------


def face_labels(
    vertices: np.ndarray, faces: np.ndarray, sites: mat.SiteFeatures, mmap: mat.MaterialMap
) -> np.ndarray:
    """Material index of every face (UNKNOWN where no site is near)."""
    from scipy.spatial import cKDTree

    centres = vertices[faces].mean(axis=1)
    dist, site = cKDTree(sites.centres).query(centres, k=1, distance_upper_bound=4 * sites.voxel)
    labels = np.where(
        np.isfinite(dist), mmap.label[np.minimum(site, len(mmap.label) - 1)], mat.UNKNOWN
    )
    return smooth_face_labels(faces, labels.astype(np.int64), len(mmap.materials))


def smooth_face_labels(
    faces: np.ndarray, labels: np.ndarray, n_materials: int, rounds: int = SMOOTHING_ROUNDS
) -> np.ndarray:
    """Majority vote over faces sharing a vertex (unknown faces take their
    neighbours' label)."""
    import scipy.sparse as sp

    if n_materials == 0 or len(faces) == 0:
        return labels
    n_faces, n_verts = len(faces), int(faces.max()) + 1
    rows = np.repeat(np.arange(n_faces), 3)
    incidence = sp.csr_matrix(
        (np.ones(len(rows)), (rows, faces.reshape(-1))), shape=(n_faces, n_verts)
    )
    for _ in range(rounds):
        known = labels >= 0
        onehot = sp.csr_matrix(
            (np.ones(int(known.sum())), (np.flatnonzero(known), labels[known])),
            shape=(n_faces, n_materials),
        )
        votes = incidence @ (incidence.T @ onehot)  # faces -> vertices -> faces
        votes = np.asarray(votes.todense())
        has = votes.sum(axis=1) > 0
        labels = np.where(has, votes.argmax(axis=1), labels)
    return labels


# -- geometry ----------------------------------------------------------------------------


def vertex_normals(vertices: np.ndarray, faces: np.ndarray) -> np.ndarray:
    tri = vertices[faces]
    fn = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    normals = np.zeros_like(vertices)
    for k in range(3):
        np.add.at(normals, faces[:, k], fn)
    return normals / np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-12)


def box_uvs(
    vertices: np.ndarray, faces: np.ndarray, tile: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Box projection (Z up): each face is projected along its dominant
    axis; vertices are duplicated where faces of different axes meet.
    Returns (new faces, source vertex of each new vertex, uvs)."""
    tri = vertices[faces]
    fn = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    axis = np.argmax(np.abs(fn), axis=1)
    key = faces * 3 + axis[:, None]  # (vertex, axis) pairs
    unique, inverse = np.unique(key.reshape(-1), return_inverse=True)
    source, ax = unique // 3, unique % 3
    p = vertices[source]
    # In-plane axes per projection: X-facing -> (y, z), Y-facing -> (x, z), Z-facing -> (x, y)
    u = np.where(ax == 0, p[:, 1], p[:, 0])
    v = np.where(ax == 2, p[:, 1], p[:, 2])
    uvs = np.c_[u, -v] / max(tile, 1e-9)  # glTF's v goes down the image
    return inverse.reshape(-1, 3), source, uvs.astype(np.float32)


# -- GLB writer ------------------------------------------------------------------------


class _Glb:
    def __init__(self) -> None:
        self.bin = bytearray()
        self.gltf: dict = {
            "asset": {"version": "2.0", "generator": "Hylomorph Studio"},
            "scene": 0,
            "scenes": [{"nodes": [0]}],
            "nodes": [],
            "meshes": [],
            "materials": [],
            "textures": [],
            "images": [],
            "samplers": [
                {
                    "wrapS": REPEAT,
                    "wrapT": REPEAT,
                    "magFilter": LINEAR,
                    "minFilter": LINEAR_MIPMAP_LINEAR,
                }
            ],
            "buffers": [],
            "bufferViews": [],
            "accessors": [],
        }

    def _view(self, data: bytes, target: int | None = None) -> int:
        while len(self.bin) % 4:
            self.bin.append(0)
        view = {"buffer": 0, "byteOffset": len(self.bin), "byteLength": len(data)}
        if target:
            view["target"] = target
        self.bin.extend(data)
        self.gltf["bufferViews"].append(view)
        return len(self.gltf["bufferViews"]) - 1

    def accessor(self, array: np.ndarray, kind: str, indices: bool = False) -> int:
        component = 5125 if indices else 5126  # uint32 / float32
        data = np.ascontiguousarray(array, dtype=np.uint32 if indices else np.float32)
        view = self._view(data.tobytes(), 34963 if indices else 34962)
        acc = {"bufferView": view, "componentType": component, "count": len(data), "type": kind}
        if kind == "VEC3" and not indices:
            acc["min"], acc["max"] = data.min(axis=0).tolist(), data.max(axis=0).tolist()
        self.gltf["accessors"].append(acc)
        return len(self.gltf["accessors"]) - 1

    def texture(self, png: bytes) -> int:
        view = self._view(png)
        self.gltf["images"].append({"bufferView": view, "mimeType": "image/png"})
        self.gltf["textures"].append({"sampler": 0, "source": len(self.gltf["images"]) - 1})
        return len(self.gltf["textures"]) - 1

    def write(self, path: Path) -> None:
        self.gltf["buffers"] = [{"byteLength": len(self.bin)}]
        js = json.dumps(self.gltf, separators=(",", ":")).encode()
        js += b" " * (-len(js) % 4)
        while len(self.bin) % 4:
            self.bin.append(0)
        total = 12 + 8 + len(js) + 8 + len(self.bin)
        with open(path, "wb") as f:
            f.write(struct.pack("<III", 0x46546C67, 2, total))
            f.write(struct.pack("<II", len(js), 0x4E4F534A))
            f.write(js)
            f.write(struct.pack("<II", len(self.bin), 0x004E4942))
            f.write(self.bin)


def _png_bytes(img: np.ndarray) -> bytes:
    import io

    from PIL import Image

    buffer = io.BytesIO()
    Image.fromarray(img).save(buffer, format="PNG")
    return buffer.getvalue()


def _orm(roughness_png: Path, metallic: float) -> np.ndarray:
    """glTF packs roughness in green and metallic in blue."""
    from PIL import Image

    rough = np.asarray(Image.open(roughness_png).convert("L"))
    out = np.zeros(rough.shape + (3,), dtype=np.uint8)
    out[..., 0] = 255  # occlusion: none
    out[..., 1] = rough
    out[..., 2] = round(metallic * 255)
    return out


# -- driver -------------------------------------------------------------------------------


def export_model(
    mesh_path: Path,
    sites: mat.SiteFeatures | None,
    mmap: mat.MaterialMap | None,
    pbr_dir: Path | None,
    out_dir: Path,
    to_display: tuple[np.ndarray, np.ndarray],
    metres_per_unit: float | None = None,
    progress: Callable[[str], None] | None = None,
    cancel_token: CancelToken | None = None,
) -> ExportResult:
    """`to_display` = (R, t): display = R @ model + t (the viewport's
    upright view, +Z up, ground at z = 0)."""
    import open3d as o3d
    from PIL import Image

    say = progress or (lambda _m: None)
    out_dir.mkdir(parents=True, exist_ok=True)
    textures_dir = out_dir / "textures"
    textures_dir.mkdir(exist_ok=True)
    say(f"Reading {mesh_path.name}…")
    mesh = o3d.io.read_triangle_mesh(str(mesh_path))  # type: ignore[arg-type]
    vertices = np.asarray(mesh.vertices, dtype=np.float64)
    faces = np.asarray(mesh.triangles, dtype=np.int64)
    if len(faces) == 0:
        raise ValueError("The model has no faces.")
    vcolors = np.asarray(mesh.vertex_colors) if mesh.has_vertex_colors() else None
    check(cancel_token)

    if sites is not None and mmap is not None:
        say(f"Assigning a material to each of {len(faces):,} faces…")
        labels = face_labels(vertices, faces, sites, mmap)
    else:  # no materials detected: one material with the vertex colours
        mmap = mat.MaterialMap(
            [], np.zeros(0, np.int16), np.zeros(0, np.float16), np.zeros(0, np.int16)
        )
        labels = np.full(len(faces), mat.UNKNOWN, dtype=np.int64)
    check(cancel_token)

    # Upright, metres (or model units), Z up; then glTF's Y up.
    rotation, translation = to_display
    scale = metres_per_unit or 1.0
    upright = (vertices @ np.asarray(rotation).T + np.asarray(translation)) * scale
    normals_up = vertex_normals(upright, faces)
    to_gltf = np.array(
        [[1, 0, 0], [0, 0, 1], [0, -1, 0]], dtype=np.float64
    )  # (x, y, z) -> (x, z, -y)

    manifest = (
        json.loads((pbr_dir / "materials.json").read_text())
        if pbr_dir and (pbr_dir / "materials.json").is_file()
        else {"materials": []}
    )
    pbr_by_name = {m["name"]: m for m in manifest["materials"]}
    glb = _Glb()
    primitives = []
    exported: list[tuple[str, int]] = []
    blender_materials = []
    names = [m.name for m in mmap.materials] + [UNLABELLED]
    for index, name in enumerate(names):
        check(cancel_token)
        mask = labels == index if index < len(mmap.materials) else labels < 0
        if not mask.any():
            continue
        say(f"Material {name}: {int(mask.sum()):,} faces")
        sub = faces[mask]
        info = pbr_by_name.get(name)
        if info is None:
            tile = 1.0
        elif metres_per_unit and info.get("tile_size_m"):
            tile = float(info["tile_size_m"])
        else:
            tile = float(info["tile_size"]) * scale
        new_faces, source, uvs = box_uvs(upright, sub, tile)
        positions = upright[source] @ to_gltf.T
        normals = normals_up[source] @ to_gltf.T
        prim: dict[str, Any] = {
            "attributes": {
                "POSITION": glb.accessor(positions, "VEC3"),
                "NORMAL": glb.accessor(normals, "VEC3"),
                "TEXCOORD_0": glb.accessor(uvs, "VEC2"),
            },
            "indices": glb.accessor(new_faces.reshape(-1), "SCALAR", indices=True),
            "material": len(glb.gltf["materials"]),
        }
        use_vcolors = vcolors is not None and name == UNLABELLED
        if use_vcolors:
            assert vcolors is not None
            prim["attributes"]["COLOR_0"] = glb.accessor(vcolors[source], "VEC3")
        primitives.append(prim)

        material: dict = {"name": name, "doubleSided": True}
        entry = {"name": name, "faces": int(mask.sum())}
        if info:
            folder = pbr_dir / info["folder"]
            slug = info["folder"]
            maps = info["maps"]
            copies = {}
            for role, file in maps.items():
                target = textures_dir / f"{slug}_{file}"
                shutil.copyfile(folder / file, target)
                copies[role] = target.name
            orm = _orm(folder / maps["roughness"], info["metallic"])
            orm_name = f"{slug}_orm.png"
            Image.fromarray(orm).save(textures_dir / orm_name)
            base = glb.texture((folder / maps["base_color"]).read_bytes())
            normal = glb.texture((folder / maps["normal"]).read_bytes())
            orm_tex = glb.texture(_png_bytes(orm))
            material["pbrMetallicRoughness"] = {
                "baseColorTexture": {"index": base},
                "metallicRoughnessTexture": {"index": orm_tex},
                "metallicFactor": 1.0,
                "roughnessFactor": 1.0,
            }
            material["normalTexture"] = {"index": normal, "scale": 1.0}
            material["extras"] = {"kind": info["kind"], "tile_size_m": tile, "hylomorph": True}
            entry.update(
                kind=info["kind"],
                tile=tile,
                textures=copies,
                roughness=info["roughness"],
                metallic=info["metallic"],
            )
        else:
            kind = next((m.kind for m in mmap.materials if m.name == name), "other")
            preset = mat.KIND_BY_KEY.get(kind, mat.KIND_BY_KEY["other"])
            color = (
                list(preset.color)
                if name != UNLABELLED
                else ([1.0, 1.0, 1.0] if use_vcolors else [0.5, 0.5, 0.5])
            )
            material["pbrMetallicRoughness"] = {
                "baseColorFactor": [*np.asarray(color, float).tolist(), 1.0],
                "metallicFactor": preset.metallic,
                "roughnessFactor": preset.roughness,
            }
            entry.update(
                kind=kind,
                color=color,
                roughness=preset.roughness,
                metallic=preset.metallic,
                vertex_colors=use_vcolors,
            )
        glb.gltf["materials"].append(material)
        blender_materials.append(entry)
        exported.append((name, int(mask.sum())))

    glb.gltf["meshes"].append({"name": "model", "primitives": primitives})
    glb.gltf["nodes"].append({"name": "Hylomorph model", "mesh": 0})
    glb_path = out_dir / "model.glb"
    say("Writing model.glb…")
    glb.write(glb_path)

    info = {
        "units": "metres" if metres_per_unit else "model units",
        "metres_per_unit": metres_per_unit,
        "faces": len(faces),
        "materials": blender_materials,
    }
    (out_dir / "export.json").write_text(json.dumps(info, indent=2))
    (out_dir / "blender_setup.py").write_text(BLENDER_SCRIPT)
    return ExportResult(out_dir, glb_path, len(faces), exported, bool(metres_per_unit))


BLENDER_SCRIPT = r'''"""Hylomorph -> Blender: import model.glb and rebuild its materials.

Run in Blender (Scripting tab > Open > Run Script), or:
    blender --python blender_setup.py
Needs the files next to it (model.glb, export.json, textures/).

Each material becomes a Principled BSDF whose textures are box-projected
in object space at their real repeat size: no UV seams, no stretching on
slanted walls. Height drives a Bump node. Keep the object's scale at 1
(the model is already in metres) or the textures change size with it.
"""

import json
from pathlib import Path
from typing import Any

import bpy

HERE = Path(__file__).resolve().parent if "__file__" in globals() else Path(bpy.path.abspath("//"))
BOX_BLEND = 0.25
BUMP_STRENGTH = 0.6


def image(name, colour):
    img = bpy.data.images.load(str(HERE / "textures" / name), check_existing=True)
    img.colorspace_settings.name = "sRGB" if colour else "Non-Color"
    return img


def rebuild(mat, info, colour_layer=None):
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    out.location = (900, 0)
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.location = (600, 0)
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    bsdf.inputs["Roughness"].default_value = info.get("roughness", 0.8)
    bsdf.inputs["Metallic"].default_value = info.get("metallic", 0.0)
    textures = info.get("textures")
    if info.get("vertex_colors") and colour_layer:
        attr = nt.nodes.new("ShaderNodeVertexColor")
        attr.layer_name = colour_layer
        attr.location = (300, 200)
        nt.links.new(attr.outputs["Color"], bsdf.inputs["Base Color"])
        return
    if not textures:
        colour = info.get("color", [0.5, 0.5, 0.5])
        bsdf.inputs["Base Color"].default_value = (*colour, 1.0)
        return
    coords = nt.nodes.new("ShaderNodeTexCoord")
    coords.location = (-900, 0)
    mapping = nt.nodes.new("ShaderNodeMapping")
    mapping.location = (-700, 0)
    tile = float(info.get("tile", 1.0))
    mapping.inputs["Scale"].default_value = (1 / tile, 1 / tile, 1 / tile)
    nt.links.new(coords.outputs["Object"], mapping.inputs["Vector"])

    def tex(role, colour, y):
        node = nt.nodes.new("ShaderNodeTexImage")
        node.image = image(textures[role], colour)
        node.projection = "BOX"
        node.projection_blend = BOX_BLEND
        node.location = (-400, y)
        nt.links.new(mapping.outputs["Vector"], node.inputs["Vector"])
        return node

    nt.links.new(tex("base_color", True, 300).outputs["Color"], bsdf.inputs["Base Color"])
    nt.links.new(tex("roughness", False, 0).outputs["Color"], bsdf.inputs["Roughness"])
    if "metallic" in textures:
        nt.links.new(tex("metallic", False, -150).outputs["Color"], bsdf.inputs["Metallic"])
    bump = nt.nodes.new("ShaderNodeBump")
    bump.location = (300, -300)
    bump.inputs["Strength"].default_value = BUMP_STRENGTH
    nt.links.new(tex("height", False, -300).outputs["Color"], bump.inputs["Height"])
    nt.links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])


def main():
    info = json.loads((HERE / "export.json").read_text())
    before = set(bpy.data.objects)
    bpy.ops.import_scene.gltf(filepath=str(HERE / "model.glb"))
    by_name = {m["name"]: m for m in info["materials"]}
    for obj in set(bpy.data.objects) - before:
        if obj.type != "MESH":
            continue
        layers = obj.data.color_attributes
        layer = layers[0].name if len(layers) else None
        for slot in obj.material_slots:
            if slot.material and slot.material.name.split(".")[0] in by_name:
                rebuild(slot.material, by_name[slot.material.name.split(".")[0]], layer)
    print("Hylomorph: imported", len(by_name), "materials, units:", info["units"])


main()
'''
