"""Aligned cameras for 3D and compositing programs (matchmoving), as
Meshroom's ExportAnimatedCamera does.

Written for every aligned photo, in the chunk's frame (scaled to metres
when the scale is known):

- **USD** (`cameras.usda`, text): one camera per photo with its focal
  length, film back and principal point, plus `/Scene/AnimatedCamera`
  stepping through the photos in name order (frame 1, 2, …) — for a
  video's keyframes, the camera move. Opens in Blender, Houdini, Maya,
  Nuke, Unreal, Omniverse. The tie points come along as a point cloud.
- **Blender** (`cameras_blender.py`): a script run from Blender's
  Scripting tab: the cameras, the animated camera, the scene resolution
  and frame range; each photo as the camera's background image.
- **Nuke** (`camera.chan` + `camera_nuke.txt`): the animated camera as a
  .chan file (frame, translation, rotation ZXY in degrees, vertical field
  of view) and the film back to set on the Camera node.
- **Undistorted photos** (optional): the photos with the lens distortion
  removed, and the cameras written for them (pinhole: what the programs
  above expect), so a CG render lines up with them.

Conventions: COLMAP cameras look down +Z with +Y down; USD, Blender and
Nuke cameras look down −Z with +Y up, so each camera's axes are turned
by 180° about X.
"""

from __future__ import annotations

import json
import math
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

#: Film back width (mm) used when converting the focal length: a full
#: frame 36 mm sensor, so focal lengths read as 35 mm equivalents.
FILM_WIDTH_MM = 36.0
FORMATS = ("USD", "Blender", "Nuke")
_FLIP = np.diag([1.0, -1.0, -1.0])


@dataclass
class ExportCamerasSettings:
    formats: list[str] = field(default_factory=lambda: list(FORMATS))
    undistort: bool = False
    #: Transform from the alignment's frame to the exported frame (4x4),
    #: and metres per exported unit; set by the caller.
    transform: list[list[float]] | None = None
    metres_per_unit: float | None = None


@dataclass
class CameraShot:
    name: str
    world_from_cam: np.ndarray  # 4x4, the program's convention (looks down -Z, +Y up)
    width: int
    height: int
    focal_px: float
    cx: float
    cy: float
    image_path: Path | None = None

    @property
    def focal_mm(self) -> float:
        return self.focal_px * FILM_WIDTH_MM / self.width

    @property
    def film_height_mm(self) -> float:
        return FILM_WIDTH_MM * self.height / self.width

    @property
    def shift(self) -> tuple[float, float]:
        """Principal point offset as a share of the image width (x right, y up)."""
        return (self.cx - self.width / 2) / self.width, -(self.cy - self.height / 2) / self.width

    @property
    def vertical_fov(self) -> float:
        return math.degrees(2 * math.atan(self.height / (2 * self.focal_px)))


def shots_from_model(
    model_dir: Path, image_dir: Path | None, transform: np.ndarray | None = None
) -> list[CameraShot]:
    """Cameras of a COLMAP model, sorted by photo name, in the programs'
    convention; `transform` (4x4, similarity) maps the model's frame to the
    exported one."""
    import pycolmap

    rec = pycolmap.Reconstruction(model_dir)
    t = np.eye(4) if transform is None else np.asarray(transform, float)
    scale = float(np.cbrt(abs(np.linalg.det(t[:3, :3])))) or 1.0
    shots = []
    for img in sorted(rec.images.values(), key=lambda i: i.name):
        cam = img.camera
        cam_from_world = np.eye(4)
        cam_from_world[:3] = img.cam_from_world().matrix()
        world_from_cam = np.linalg.inv(cam_from_world)
        world_from_cam[:3, :3] = world_from_cam[:3, :3] @ _FLIP
        m = t @ world_from_cam
        m[:3, :3] /= scale  # keep the rotation orthonormal; the scale moves only the position
        params = list(cam.params)
        model = cam.model.name if hasattr(cam.model, "name") else str(cam.model)
        if model in (
            "SIMPLE_PINHOLE",
            "SIMPLE_RADIAL",
            "RADIAL",
            "SIMPLE_RADIAL_FISHEYE",
            "RADIAL_FISHEYE",
        ):
            f, cx, cy = params[0], params[1], params[2]
        else:
            f, cx, cy = (params[0] + params[1]) / 2, params[2], params[3]
        shots.append(
            CameraShot(
                img.name,
                m,
                int(cam.width),
                int(cam.height),
                float(f),
                float(cx),
                float(cy),
                Path(image_dir) / img.name if image_dir else None,
            )
        )
    return shots


def _usd_matrix(m: np.ndarray) -> str:
    # USD matrices are row-major with the translation in the last row (row vectors)
    rows = m.T
    return "( " + ", ".join("(" + ", ".join(f"{v:.9g}" for v in row) + ")" for row in rows) + " )"


def _safe(name: str) -> str:
    out = "".join(c if c.isalnum() else "_" for c in Path(name).stem)
    return out if out and not out[0].isdigit() else f"cam_{out}"


def write_usd(
    shots: list[CameraShot],
    path: Path,
    points: np.ndarray | None = None,
    metres_per_unit: float | None = None,
) -> Path:
    lines = [
        "#usda 1.0",
        "(",
        '    defaultPrim = "Scene"',
        '    upAxis = "Z"',
        f"    metersPerUnit = {metres_per_unit or 1.0:.9g}",
        "    startTimeCode = 1",
        f"    endTimeCode = {max(len(shots), 1)}",
        "    timeCodesPerSecond = 24",
        ")",
        "",
        'def Xform "Scene"',
        "{",
        '    def Xform "Cameras"',
        "    {",
    ]
    used: set[str] = set()

    def camera_body(shot: CameraShot, indent: str) -> list[str]:
        sx, sy = shot.shift
        return [
            f"{indent}float focalLength = {shot.focal_mm:.6g}",
            f"{indent}float horizontalAperture = {FILM_WIDTH_MM:.6g}",
            f"{indent}float verticalAperture = {shot.film_height_mm:.6g}",
            f"{indent}float horizontalApertureOffset = {sx * FILM_WIDTH_MM:.6g}",
            f"{indent}float verticalApertureOffset = {sy * FILM_WIDTH_MM:.6g}",
            f'{indent}token projection = "perspective"',
        ]

    for shot in shots:
        name = _safe(shot.name)
        while name in used:
            name += "_"
        used.add(name)
        lines += [
            f'        def Camera "{name}"',
            "        {",
            f'            custom string hylomorph:photo = "{shot.name}"',
            f"            matrix4d xformOp:transform = {_usd_matrix(shot.world_from_cam)}",
            '            uniform token[] xformOpOrder = ["xformOp:transform"]',
        ]
        lines += camera_body(shot, "            ")
        lines += ["        }"]
    lines += ["    }"]
    if shots:
        lines += [
            '    def Camera "AnimatedCamera"',
            "    {",
            "        matrix4d xformOp:transform.timeSamples = {",
        ]
        lines += [
            f"            {k + 1}: {_usd_matrix(s.world_from_cam)}," for k, s in enumerate(shots)
        ]
        lines += [
            "        }",
            '        uniform token[] xformOpOrder = ["xformOp:transform"]',
            "        float focalLength.timeSamples = {",
        ]
        lines += [f"            {k + 1}: {s.focal_mm:.6g}," for k, s in enumerate(shots)]
        lines += ["        }"] + camera_body(shots[0], "        ")[1:] + ["    }"]
    if points is not None and len(points):
        pts = ", ".join(f"({x:.6g}, {y:.6g}, {z:.6g})" for x, y, z in np.asarray(points)[:200_000])
        lines += [
            '    def Points "TiePoints"',
            "    {",
            f"        point3f[] points = [{pts}]",
            "        float[] widths = [0.01]",
            '        uniform token widths:interpolation = "constant"',
            "    }",
        ]
    lines += ["}", ""]
    path.write_text("\n".join(lines), encoding="utf-8")
    return path


def write_blender(shots: list[CameraShot], path: Path) -> Path:
    data = [
        {
            "name": s.name,
            "matrix": s.world_from_cam.tolist(),
            "lens": s.focal_mm,
            "sensor": FILM_WIDTH_MM,
            "shift": s.shift,
            "width": s.width,
            "height": s.height,
            "image": str(s.image_path) if s.image_path else None,
        }
        for s in shots
    ]
    script = f"""# Hylomorph cameras for Blender: run from the Scripting tab (Run Script).
# Creates one camera per photo in the collection "Hylomorph cameras" and an
# animated camera stepping through them (frame 1 = first photo).
import bpy
from mathutils import Matrix

SHOTS = {json.dumps(data, indent=1)}

collection = bpy.data.collections.get("Hylomorph cameras") or bpy.data.collections.new("Hylomorph cameras")
if collection.name not in bpy.context.scene.collection.children:
    bpy.context.scene.collection.children.link(collection)


def make_camera(name, shot):
    cam = bpy.data.cameras.new(name)
    cam.lens = shot["lens"]
    cam.sensor_fit = "HORIZONTAL"
    cam.sensor_width = shot["sensor"]
    cam.shift_x, cam.shift_y = shot["shift"]
    obj = bpy.data.objects.new(name, cam)
    collection.objects.link(obj)
    obj.matrix_world = Matrix(shot["matrix"])
    if shot["image"]:
        try:
            image = bpy.data.images.load(shot["image"], check_existing=True)
            cam.show_background_images = True
            background = cam.background_images.new()
            background.image = image
        except RuntimeError:
            pass
    return obj


for shot in SHOTS:
    make_camera(shot["name"], shot)

if SHOTS:
    animated = make_camera("AnimatedCamera", SHOTS[0])
    for frame, shot in enumerate(SHOTS, start=1):
        animated.matrix_world = Matrix(shot["matrix"])
        animated.data.lens = shot["lens"]
        animated.keyframe_insert("location", frame=frame)
        animated.keyframe_insert("rotation_euler", frame=frame)
        animated.data.keyframe_insert("lens", frame=frame)
    scene = bpy.context.scene
    scene.camera = animated
    scene.frame_start, scene.frame_end = 1, len(SHOTS)
    scene.render.resolution_x, scene.render.resolution_y = SHOTS[0]["width"], SHOTS[0]["height"]
"""
    path.write_text(script, encoding="utf-8")
    return path


def _euler_zxy(r: np.ndarray) -> tuple[float, float, float]:
    """Rotation matrix -> (rx, ry, rz) degrees for Nuke's ZXY order
    (R = Rz · Rx · Ry, applied to column vectors)."""
    rx = math.asin(max(-1.0, min(1.0, r[2, 1])))
    if abs(math.cos(rx)) > 1e-9:
        ry = math.atan2(-r[2, 0], r[2, 2])
        rz = math.atan2(-r[0, 1], r[1, 1])
    else:
        ry, rz = 0.0, math.atan2(r[1, 0], r[0, 0])
    return math.degrees(rx), math.degrees(ry), math.degrees(rz)


def write_nuke(shots: list[CameraShot], folder: Path) -> list[Path]:
    chan = folder / "camera.chan"
    lines = []
    for k, s in enumerate(shots, start=1):
        m = s.world_from_cam
        rx, ry, rz = _euler_zxy(m[:3, :3])
        lines.append(
            f"{k} {m[0, 3]:.9g} {m[1, 3]:.9g} {m[2, 3]:.9g} {rx:.9g} {ry:.9g} {rz:.9g} {s.vertical_fov:.9g}"
        )
    chan.write_text("\n".join(lines) + "\n")
    info = folder / "camera_nuke.txt"
    if shots:
        s = shots[0]
        info.write_text(
            "Camera node: Import chan file -> camera.chan (rotation order ZXY).\n"
            f"Projection tab: horizontal aperture {FILM_WIDTH_MM} mm, vertical aperture {s.film_height_mm:.4f} mm,\n"
            f"focal length from the chan file's field of view ({s.focal_mm:.3f} mm on the first frame),\n"
            f"window translate {2 * s.shift[0]:.6f} {2 * s.shift[1]:.6f}.\n"
            f"Format: {s.width}x{s.height}. Frames 1-{len(shots)}, in photo name order:\n"
            + "\n".join(f"{k}: {sh.name}" for k, sh in enumerate(shots, start=1))
            + "\n"
        )
    return [chan, info]


def export_cameras(
    model_dir: Path,
    image_dir: Path,
    folder: Path,
    settings: ExportCamerasSettings | None = None,
    progress: Callable[[str], None] | None = None,
    cancel_token=None,
) -> list[Path]:
    """Write the chosen formats into `folder`; returns the files."""
    import pycolmap

    say = progress or (lambda _m: None)
    s = settings or ExportCamerasSettings()
    folder.mkdir(parents=True, exist_ok=True)
    model, images = Path(model_dir), Path(image_dir)
    if s.undistort:
        say("Undistorting the photos (lens distortion removed)…")
        target = folder / "undistorted"
        pycolmap.undistort_images(target, model, images)
        model, images = target / "sparse", target / "images"
    transform = np.asarray(s.transform, float) if s.transform is not None else None
    shots = shots_from_model(model, images, transform)
    if not shots:
        raise ValueError("No aligned cameras to export")
    written: list[Path] = []
    if "USD" in s.formats:
        rec = pycolmap.Reconstruction(model)
        pts = (
            np.array([p.xyz for p in rec.points3D.values()])
            if rec.num_points3D()
            else np.zeros((0, 3))
        )
        if transform is not None and len(pts):
            pts = pts @ transform[:3, :3].T + transform[:3, 3]
        written.append(write_usd(shots, folder / "cameras.usda", pts, s.metres_per_unit))
    if "Blender" in s.formats:
        written.append(write_blender(shots, folder / "cameras_blender.py"))
    if "Nuke" in s.formats:
        written += write_nuke(shots, folder)
    say(f"Exported {len(shots)} cameras: {', '.join(p.name for p in written)}.")
    return written
