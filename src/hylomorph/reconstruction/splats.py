"""3D Gaussian Splatting: the scene as millions of small coloured,
see-through ellipsoids fitted to the photos (Kerbl et al. 2023), trained
with gsplat (nerfstudio, Apache-2.0) on the GPU.

Splats render photographic views (reflections, fine hair, foliage, thin
parts) that a mesh cannot, but they are not a surface: for measuring,
use the dense cloud or the model.

Training starts from the alignment: the photos are undistorted to pinhole
cameras (scaled to `max_image_size`), the tie points seed the Gaussians,
and each step renders one photo and moves, grows, splits and prunes the
Gaussians to match it (L1 + SSIM). Growth is the original adaptive
density control (split and clone where the image error pulls hardest,
prune the transparent), stopped at `max_gaussians` so the result fits in
memory. With a dense cloud, it seeds the Gaussians instead of the tie
points: more detail from the start. View-dependent colour uses spherical harmonics, one degree more
every 1000 steps.

The result is a standard 3DGS `.ply` (positions, scales, rotations,
opacities, SH colours) that SuperSplat, Postshot, Blender add-ons and web
viewers open; coordinates are the reconstruction's, like the clouds.

**Surfaces (2DGS).** With `kind="2DGS"` the Gaussians are flat discs
(surfels, each with a normal: 2D Gaussian Splatting, Huang et al. 2024),
trained with two more terms: the rendered normals must agree with the
normals of the rendered depth, and each ray's weight must gather at one
depth (distortion). Their depth is then a surface: rendered (median
depth) from every aligned photo and fused into a mesh with a TSDF
(`splat_surface.ply`). Where photogrammetry is weakest — plain walls,
floors, plaster, glass — every photo constrains each disc at once, so
the surface stays flat and closed where the dense cloud is thin.

`SplatRenderer` draws a `.ply` from any camera for the 3D view.
"""

from __future__ import annotations

import json
import math
import os
import shutil
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from hylomorph.engines.cancel import CancelToken, check

QUALITY_ITERATIONS = {"Draft": 7000, "Standard": 15000, "High": 30000}
KINDS = ("3DGS", "2DGS")
#: 2DGS regularisers (weights and the step each starts at, as a fraction
#: of the run: geometry is constrained once the colours have settled).
NORMAL_WEIGHT = 0.05
NORMAL_START = 0.25
DISTORTION_WEIGHT = 0.01
DISTORTION_START = 0.1
SH_C0 = 0.28209479177387814
#: Steps per progress message.
REPORT_EVERY = 100


@dataclass
class SplatSettings:
    quality: str = "Standard"
    #: Training steps; 0: from the quality.
    iterations: int = 0
    max_gaussians: int = 1_500_000
    #: Longest side of the training photos (pixels).
    max_image_size: int = 1600
    sh_degree: int = 3
    #: "3DGS" (ellipsoids: the best pictures) or "2DGS" (flat discs: a
    #: surface that can be measured, and a mesh made from it).
    kind: str = "3DGS"
    #: 2DGS: fuse the rendered depth into a mesh (splat_surface.ply).
    surface: bool = True
    #: Surface voxel size in the reconstruction's units; 0: automatic
    #: (from the scene's size).
    voxel: float = 0.0

    def steps(self) -> int:
        return (
            self.iterations if self.iterations > 0 else QUALITY_ITERATIONS.get(self.quality, 15000)
        )


@dataclass
class SplatResult:
    ply_path: Path
    gaussian_count: int
    iterations: int
    psnr: float
    photos: int
    seconds: float
    kind: str = "3DGS"
    #: 2DGS: the mesh fused from the splats' depth, and its faces.
    surface_path: Path | None = None
    surface_faces: int = 0


def _cuda_home() -> None:
    """gsplat compiles its CUDA code the first time: it needs nvcc."""
    if os.environ.get("CUDA_HOME"):
        return
    for candidate in sorted(Path("/usr/local").glob("cuda*"), reverse=True):
        if (candidate / "bin" / "nvcc").exists():
            os.environ["CUDA_HOME"] = str(candidate)
            os.environ["PATH"] = f"{candidate / 'bin'}{os.pathsep}{os.environ.get('PATH', '')}"
            return


def is_available() -> tuple[bool, str]:
    """(usable, why not)."""
    try:
        import torch
    except ImportError:
        return False, "needs PyTorch: uv sync --extra ai"
    if not torch.cuda.is_available():
        return False, "needs an NVIDIA GPU with CUDA"
    try:
        import gsplat  # noqa: F401
    except ImportError:
        return False, "needs gsplat: uv sync --extra splats"
    _cuda_home()
    if not os.environ.get("CUDA_HOME") and shutil.which("nvcc") is None:
        return False, "gsplat needs the CUDA toolkit (nvcc) to build its GPU code once"
    return True, ""


# ------------------------------------------------------------------- PLY


@dataclass
class Splats:
    """Gaussians as arrays: means (N,3), scales (N,3, log), quats (N,4,
    wxyz), opacities (N, logit), sh0 (N,1,3), shN (N,K,3)."""

    means: np.ndarray
    scales: np.ndarray
    quats: np.ndarray
    opacities: np.ndarray
    sh0: np.ndarray
    shN: np.ndarray

    def __len__(self) -> int:
        return int(self.means.shape[0])

    @property
    def sh_degree(self) -> int:
        return round(math.sqrt(self.shN.shape[1] + 1)) - 1

    def colours(self) -> np.ndarray:
        """Base colour (no view dependence), 0–255 RGB."""
        return np.clip((self.sh0[:, 0, :] * SH_C0 + 0.5) * 255, 0, 255).astype(np.uint8)


def write_ply(splats: Splats, path: Path) -> Path:
    """The standard 3DGS PLY (as the reference implementation writes)."""
    n = len(splats)
    rest = splats.shN.transpose(0, 2, 1).reshape(n, -1)  # channel-major, as 3DGS
    names = (
        ["x", "y", "z", "nx", "ny", "nz", "f_dc_0", "f_dc_1", "f_dc_2"]
        + [f"f_rest_{k}" for k in range(rest.shape[1])]
        + ["opacity", "scale_0", "scale_1", "scale_2", "rot_0", "rot_1", "rot_2", "rot_3"]
    )
    data = np.concatenate(
        [
            splats.means,
            np.zeros((n, 3)),
            splats.sh0[:, 0, :],
            rest,
            splats.opacities.reshape(n, 1),
            splats.scales,
            splats.quats,
        ],
        axis=1,
    ).astype("<f4")
    header = f"ply\nformat binary_little_endian 1.0\nelement vertex {n}\n"
    header += "".join(f"property float {name}\n" for name in names) + "end_header\n"
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        f.write(header.encode("ascii"))
        f.write(np.ascontiguousarray(data).tobytes())
    return path


def read_ply(path: Path) -> Splats:
    with open(path, "rb") as f:
        names: list[str] = []
        count = 0
        while True:
            line = f.readline()
            if not line:
                raise ValueError(f"{path}: not a PLY file")
            text = line.decode("ascii", "replace").strip()
            if text.startswith("format") and "binary_little_endian" not in text:
                raise ValueError(f"{path}: only binary little-endian PLY is read")
            if text.startswith("element vertex"):
                count = int(text.split()[-1])
            elif text.startswith("property"):
                kind, name = text.split()[1], text.split()[-1]
                if kind != "float":
                    raise ValueError(f"{path}: property {name} is {kind}, expected float")
                names.append(name)
            elif text == "end_header":
                break
        data = np.frombuffer(f.read(count * 4 * len(names)), dtype="<f4").reshape(count, len(names))
    column = {name: k for k, name in enumerate(names)}
    for needed in ("x", "f_dc_0", "opacity", "scale_0", "rot_0"):
        if needed not in column:
            raise ValueError(f"{path}: not a Gaussian splat PLY (no {needed})")

    def cols(prefix: str, n: int) -> np.ndarray:
        return data[:, [column[f"{prefix}{k}"] for k in range(n)]].astype(np.float32)

    rest_names = sorted(
        (n for n in names if n.startswith("f_rest_")), key=lambda n: int(n.split("_")[-1])
    )
    rest = data[:, [column[n] for n in rest_names]].astype(np.float32)
    k = rest.shape[1] // 3
    return Splats(
        means=data[:, [column["x"], column["y"], column["z"]]].astype(np.float32),
        scales=cols("scale_", 3),
        quats=cols("rot_", 4),
        opacities=data[:, column["opacity"]].astype(np.float32),
        sh0=cols("f_dc_", 3)[:, None, :],
        shN=rest.reshape(-1, 3, k).transpose(0, 2, 1) if k else np.zeros((count, 0, 3), np.float32),
    )


# --------------------------------------------------------------- training


def _ssim(a, b):
    """Structural similarity of two (1, 3, H, W) images (11-px Gaussian window)."""
    import torch
    import torch.nn.functional as F

    sigma, size = 1.5, 11
    x = torch.arange(size, device=a.device, dtype=a.dtype) - size // 2
    g = torch.exp(-x * x / (2 * sigma * sigma))
    g = g / g.sum()
    window = (g[:, None] * g[None, :]).expand(3, 1, size, size).contiguous()

    def blur(t):
        return F.conv2d(t, window, padding=size // 2, groups=3)

    mu_a, mu_b = blur(a), blur(b)
    var_a = blur(a * a) - mu_a**2
    var_b = blur(b * b) - mu_b**2
    cov = blur(a * b) - mu_a * mu_b
    c1, c2 = 0.01**2, 0.03**2
    value = ((2 * mu_a * mu_b + c1) * (2 * cov + c2)) / (
        (mu_a**2 + mu_b**2 + c1) * (var_a + var_b + c2)
    )
    return value.mean()


@dataclass
class _Views:
    images: list  # uint8 tensors (H, W, 3)
    viewmats: object  # (N, 4, 4) world -> camera
    Ks: object  # (N, 3, 3)
    names: list[str]
    points: np.ndarray
    colours: np.ndarray
    scene_scale: float


def _prepare(
    sparse_model_dir: Path, image_dir: Path, work: Path, max_size: int, say, cancel_token
) -> _Views:
    """Undistort the photos to pinhole cameras and load them."""
    import pycolmap
    import torch
    from PIL import Image as PILImage

    undistorted = work / "undistorted"
    if undistorted.exists():
        shutil.rmtree(undistorted)
    say(f"Undistorting the photos (longest side {max_size} px)…")
    options = pycolmap.UndistortCameraOptions()
    options.max_image_size = int(max_size)
    pycolmap.undistort_images(
        str(undistorted), str(sparse_model_dir), str(image_dir), undistort_options=options
    )
    check(cancel_token)
    model = pycolmap.Reconstruction(str(undistorted / "sparse"))
    images, viewmats, Ks, names, centres = [], [], [], [], []
    device = "cuda"
    for image_id in sorted(model.images):
        image = model.images[image_id]
        if not image.has_pose:
            continue
        camera = model.cameras[image.camera_id]
        path = undistorted / "images" / image.name
        if not path.exists():
            continue
        with PILImage.open(path) as photo:
            pixels = np.asarray(photo.convert("RGB"))
        if pixels.shape[1] != camera.width or pixels.shape[0] != camera.height:
            continue
        fx, fy, cx, cy = (
            camera.params[:4]
            if camera.model.name == "PINHOLE"
            else (camera.params[0], camera.params[0], camera.params[1], camera.params[2])
        )
        Ks.append([[fx, 0, cx], [0, fy, cy], [0, 0, 1]])
        world_to_cam = np.eye(4)
        world_to_cam[:3, :] = image.cam_from_world().matrix()
        viewmats.append(world_to_cam)
        centres.append(-world_to_cam[:3, :3].T @ world_to_cam[:3, 3])
        images.append(torch.from_numpy(pixels.copy()))
        names.append(image.name)
    if len(images) < 2:
        raise ValueError("Gaussian splats need at least two aligned photos")
    total = sum(im.numel() for im in images)
    if total < 4e9:
        images = [im.to(device) for im in images]
    xyz = np.array([p.xyz for p in model.points3D.values()], dtype=np.float32)
    rgb = np.array([p.color for p in model.points3D.values()], dtype=np.float32) / 255.0
    if len(xyz) < 10:
        raise ValueError("The alignment has too few tie points to start from")
    centres = np.array(centres)
    # The scene's size, from where the cameras are: the 95th percentile, as a
    # few photos taken from far away would otherwise make it several times
    # larger, and gsplat's growth and pruning thresholds (relative to it)
    # would leave the Gaussians few and large: a blurred, hazy result.
    spread = np.linalg.norm(centres - np.median(centres, axis=0), axis=1)
    scale = float(np.percentile(spread, 95)) * 1.1 or 1.0
    return _Views(
        images,
        torch.tensor(np.array(viewmats), dtype=torch.float32, device=device),
        torch.tensor(np.array(Ks), dtype=torch.float32, device=device),
        names,
        xyz,
        rgb,
        scale,
    )


def _initial(points: np.ndarray, colours: np.ndarray, sh_degree: int, scene_scale: float):
    import torch
    from scipy.spatial import cKDTree

    device = "cuda"
    n = len(points)
    distances, _ = cKDTree(points).query(points, k=4)
    spacing = np.sqrt(np.mean(distances[:, 1:] ** 2, axis=1)).clip(1e-7, None)
    params = {
        "means": torch.tensor(points, device=device),
        "scales": torch.log(torch.tensor(spacing * 0.5, device=device, dtype=torch.float32))[
            :, None
        ].repeat(1, 3),
        "quats": torch.nn.functional.normalize(torch.rand(n, 4, device=device) - 0.5, dim=-1),
        "opacities": torch.logit(torch.full((n,), 0.5, device=device)),
        "sh0": ((torch.tensor(colours, device=device) - 0.5) / SH_C0)[:, None, :],
        "shN": torch.zeros(n, (sh_degree + 1) ** 2 - 1, 3, device=device),
    }
    rates = {
        "means": 1.6e-4 * scene_scale,
        "scales": 5e-3,
        "quats": 1e-3,
        "opacities": 5e-2,
        "sh0": 2.5e-3,
        "shN": 2.5e-3 / 20,
    }
    splats = torch.nn.ParameterDict(
        {k: torch.nn.Parameter(v.float().contiguous()) for k, v in params.items()}
    )
    optimizers = {
        k: torch.optim.Adam([{"params": splats[k], "lr": rates[k], "name": k}], eps=1e-15)
        for k in splats
    }
    return splats, optimizers, rates


def _render_2dgs(splats, viewmat, K, width: int, height: int, sh_degree: int, distortion: bool):
    """2DGS: colour, alpha, rendered normals, normals of the rendered
    depth, distortion and median depth, (H, W, ·) each, and the info."""
    import torch
    from gsplat import rasterization_2dgs

    colours = torch.cat([splats["sh0"], splats["shN"]], 1)
    rgb, alpha, normals, surf_normals, distort, median, info = rasterization_2dgs(
        means=splats["means"],
        quats=splats["quats"],
        scales=splats["scales"].exp(),
        opacities=splats["opacities"].sigmoid(),
        colors=colours,
        viewmats=viewmat[None],
        Ks=K[None],
        width=width,
        height=height,
        sh_degree=sh_degree,
        packed=False,
        render_mode="RGB+ED",
        distloss=distortion,
    )
    return {
        "image": rgb[0, ..., :3],
        "depth": rgb[0, ..., 3:4],
        "alpha": alpha[0],
        "normals": normals[0],
        "surf_normals": surf_normals[0],
        "distort": distort[0],
        "median": median[0],
    }, info


def _render(splats, viewmat, K, width: int, height: int, sh_degree: int):
    import torch
    from gsplat import rasterization

    colours = torch.cat([splats["sh0"], splats["shN"]], 1)
    image, _alpha, info = rasterization(
        means=splats["means"],
        quats=splats["quats"],
        scales=splats["scales"].exp(),
        opacities=splats["opacities"].sigmoid(),
        colors=colours,
        viewmats=viewmat[None],
        Ks=K[None],
        width=width,
        height=height,
        sh_degree=sh_degree,
        packed=False,
    )
    return image[0], info


def train(
    sparse_model_dir: Path,
    image_dir: Path,
    output_dir: Path,
    settings: SplatSettings | None = None,
    progress: Callable[[str], None] | None = None,
    cancel_token: CancelToken | None = None,
    seed_points: tuple[np.ndarray, np.ndarray] | None = None,
    preview: Callable[[LiveSplats], None] | None = None,
) -> SplatResult:
    """Fit Gaussians to the aligned photos; write `splats.ply`.
    `seed_points`: (xyz, rgb 0–255) to start from instead of the tie
    points (a dense cloud). `preview`: called about every
    PREVIEW_EVERY seconds with the splats as they are (a LiveSplats
    over the training tensors, to draw while training goes on)."""
    ok, why = is_available()
    if not ok:
        raise RuntimeError(f"Gaussian splatting {why}")
    import torch
    from gsplat.strategy import DefaultStrategy

    say = progress or (lambda _m: None)
    s = settings or SplatSettings()
    if s.kind not in KINDS:
        raise ValueError(f"kind must be one of {', '.join(KINDS)}")
    flat = s.kind == "2DGS"
    steps = s.steps()
    started = time.monotonic()
    output_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(0)
    np.random.seed(0)
    views = _prepare(
        Path(sparse_model_dir), Path(image_dir), output_dir, s.max_image_size, say, cancel_token
    )
    source = "tie points"
    if seed_points is not None and len(seed_points[0]) > len(views.points):
        xyz, rgb = seed_points
        keep = max(1, int(np.ceil(len(xyz) / max(1, s.max_gaussians // 4))))
        views.points = np.asarray(xyz[::keep], dtype=np.float32)
        views.colours = np.asarray(rgb[::keep], dtype=np.float32) / 255.0
        source = "dense points"
    say(
        f"{len(views.images)} photos, {len(views.points):,} {source} to start from; "
        f"{steps:,} steps, up to {s.max_gaussians:,} Gaussians. (The first run builds gsplat's GPU code: "
        "a few minutes.)"
    )
    splats, optimizers, _rates = _initial(
        views.points, views.colours, s.sh_degree, views.scene_scale
    )
    strategy = DefaultStrategy(
        refine_start_iter=500,
        refine_stop_iter=int(steps * 0.5),
        refine_every=100,
        reset_every=3000,
        key_for_gradient="gradient_2dgs" if flat else "means2d",
    )
    strategy.check_sanity(splats, optimizers)
    state = strategy.initialize_state(scene_scale=views.scene_scale)
    decay = 0.01 ** (1.0 / steps)  # the means' learning rate falls 100× over the run
    order: list[int] = []
    recent: list[float] = []
    last_preview = 0.0
    for step in range(steps):
        if step % 50 == 0:
            check(cancel_token)
        if not order:
            order = list(np.random.permutation(len(views.images)))
        k = order.pop()
        target = views.images[k].to("cuda", non_blocking=True).float() / 255.0
        height, width = target.shape[:2]
        degree = min(step // 1000, s.sh_degree)
        if flat:
            out, info = _render_2dgs(
                splats,
                views.viewmats[k],
                views.Ks[k],
                width,
                height,
                degree,
                distortion=step >= DISTORTION_START * steps,
            )
            image = out["image"]
        else:
            image, info = _render(splats, views.viewmats[k], views.Ks[k], width, height, degree)
        strategy.step_pre_backward(splats, optimizers, state, step, info)
        l1 = (image - target).abs().mean()
        ssim = _ssim(image.permute(2, 0, 1)[None], target.permute(2, 0, 1)[None])
        loss = 0.8 * l1 + 0.2 * (1 - ssim)
        if flat:
            loss = loss + _geometry_loss(out, step, steps)
        loss.backward()
        for optimizer in optimizers.values():
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
        for group in optimizers["means"].param_groups:
            group["lr"] *= decay
        strategy.step_post_backward(splats, optimizers, state, step, info)
        if len(splats["means"]) >= s.max_gaussians and strategy.refine_stop_iter > step:
            strategy.refine_stop_iter = step  # full: no more growth (nor pruning)
            say(f"Reached {s.max_gaussians:,} Gaussians: growth stops.")
        mse = float(((image.detach() - target) ** 2).mean())
        recent.append(-10 * math.log10(max(mse, 1e-10)))
        recent = recent[-100:]
        if preview is not None and time.monotonic() - last_preview >= PREVIEW_EVERY:
            last_preview = time.monotonic()
            preview(
                LiveSplats(
                    {k: splats[k].detach() for k in LiveSplats.KEYS}, degree, step + 1, steps
                )
            )
        if (step + 1) % REPORT_EVERY == 0 or step + 1 == steps:
            say(
                f"Training: {step + 1}/{steps} iterations, {len(splats['means']):,} Gaussians, "
                f"PSNR {np.mean(recent):.1f} dB"
            )
    say("Writing the splats…")
    with torch.no_grad():
        result = Splats(
            **{
                k: splats[k].detach().cpu().numpy()
                for k in ("means", "scales", "quats", "opacities", "sh0", "shN")
            }
        )
        result.quats = result.quats / np.linalg.norm(result.quats, axis=1, keepdims=True)
        psnr = []
        for k in range(len(views.images)):
            target = views.images[k].to("cuda").float() / 255.0
            if flat:
                out, _info = _render_2dgs(
                    splats,
                    views.viewmats[k],
                    views.Ks[k],
                    target.shape[1],
                    target.shape[0],
                    s.sh_degree,
                    distortion=False,
                )
                image = out["image"]
            else:
                image, _info = _render(
                    splats,
                    views.viewmats[k],
                    views.Ks[k],
                    target.shape[1],
                    target.shape[0],
                    s.sh_degree,
                )
            psnr.append(
                -10 * math.log10(max(float(((image.clamp(0, 1) - target) ** 2).mean()), 1e-10))
            )
    if flat:
        # Viewers draw 3DGS ellipsoids: a disc is one with no thickness.
        result.scales[:, 2] = np.minimum(result.scales[:, :2].min(axis=1), -12.0)
    ply = write_ply(result, output_dir / "splats.ply")
    surface_path, faces = None, 0
    if flat and s.surface:
        voxel = s.voxel if s.voxel > 0 else _auto_voxel(views.scene_scale)
        surface_path, faces = fuse_surface(
            splats, views, output_dir / "splat_surface.ply", voxel, say, cancel_token
        )
    seconds = time.monotonic() - started
    out = SplatResult(
        ply,
        len(result),
        steps,
        float(np.mean(psnr)),
        len(views.images),
        seconds,
        s.kind,
        surface_path,
        faces,
    )
    (output_dir / "splats.json").write_text(
        json.dumps(
            {
                **{k: (str(v) if isinstance(v, Path) else v) for k, v in asdict(out).items()},
                "settings": asdict(s),
            },
            indent=1,
        )
    )
    shutil.rmtree(output_dir / "undistorted", ignore_errors=True)
    del views, splats, optimizers
    torch.cuda.empty_cache()
    say(
        f"{len(result):,} Gaussians, PSNR {out.psnr:.1f} dB on the photos, in {seconds / 60:.1f} min."
    )
    return out


def _geometry_loss(out: dict, step: int, steps: int):
    """2DGS regularisers: rendered normals against the normals of the
    rendered depth (weighted by coverage), and depth distortion."""
    loss = 0.0
    if step >= NORMAL_START * steps:
        normals = out["normals"]
        from_depth = out["surf_normals"] * out["alpha"].detach()
        loss = loss + NORMAL_WEIGHT * (1 - (normals * from_depth).sum(dim=-1)).mean()
    if step >= DISTORTION_START * steps:
        loss = loss + DISTORTION_WEIGHT * out["distort"].mean()
    return loss


#: The surface's voxels: the scene (cameras' spread) split this many times
#: over twice its size, as 2DGS's own mesh extraction does.
SURFACE_DIVISIONS = 1024
#: The truncation of the signed distance, in voxels.
SURFACE_TRUNCATION = 5
#: Voxels a side of the blocks the volume is fused in.
SURFACE_BLOCK = 160
#: Bytes a voxel of a block takes (Open3D: distance, weight, colour).
VOXEL_BYTES = 48


def _auto_voxel(scene_scale: float) -> float:
    """The surface voxel for a scene of this size."""
    return max(2 * scene_scale / SURFACE_DIVISIONS, 1e-6)


def _surface_blocks(points: np.ndarray, voxel: float) -> list[np.ndarray]:
    """Corners of the blocks of SURFACE_BLOCK voxels a side that hold
    starting points (and their neighbours): the volume to fuse, without
    the empty space around the scene. Points outside the 0.5–99.5th
    percentiles (stray far ones) are left out."""
    low, high = np.percentile(points, [0.5, 99.5], axis=0)
    inside = points[np.all((points >= low) & (points <= high), axis=1)]
    side = voxel * (SURFACE_BLOCK - 1)  # blocks share their border voxels
    keys = np.unique(np.floor((inside - low) / side).astype(np.int64), axis=0)
    around = np.array(np.meshgrid([-1, 0, 1], [-1, 0, 1], [-1, 0, 1])).reshape(3, -1).T
    keys = np.unique((keys[:, None, :] + around[None]).reshape(-1, 3), axis=0)
    return [low + key * side for key in keys]


def fuse_surface(
    splats,
    views: _Views,
    path: Path,
    voxel: float,
    say: Callable[[str], None],
    cancel_token: CancelToken | None = None,
    alpha_min: float = 0.5,
) -> tuple[Path, int]:
    """The 2DGS surface as a mesh: the median depth rendered from every
    photo, where the splats are opaque, fused into a truncated signed
    distance volume (Open3D) and its zero level extracted. The volume is
    fused in blocks, as many at a time as memory allows, each photo's
    depth rendered once per group. Returns (path, faces).

    (Open3D 0.20's ScalableTSDFVolume integrates nothing from some depth
    images: the uniform volume, in blocks, works in every version.)"""
    import open3d as o3d
    import torch

    from hylomorph.engines import memory

    integration = o3d.pipelines.integration
    trunc = voxel * SURFACE_TRUNCATION
    far = views.scene_scale * 4
    blocks = _surface_blocks(views.points, voxel)
    per_group = max(1, memory.budget(0.4) // (SURFACE_BLOCK**3 * VOXEL_BYTES))
    groups = [blocks[i : i + per_group] for i in range(0, len(blocks), per_group)]
    say(
        f"Fusing the splats' depth from {len(views.images)} photos into a surface "
        f"(voxel {voxel:.4g}, {len(blocks)} blocks)…"
    )
    pieces = []
    for g, group in enumerate(groups):
        volumes = [
            integration.UniformTSDFVolume(
                length=voxel * SURFACE_BLOCK,
                resolution=SURFACE_BLOCK,
                sdf_trunc=trunc,
                color_type=integration.TSDFVolumeColorType.RGB8,
                origin=np.asarray(corner, np.float64).reshape(3, 1),
            )
            for corner in group
        ]
        with torch.no_grad():
            for k in range(len(views.images)):
                if k % 20 == 0:
                    check(cancel_token)
                    say(
                        f"Fusing the surface: {k + 1}/{len(views.images)} photos"
                        + (f" (blocks {g + 1}/{len(groups)})" if len(groups) > 1 else "")
                    )
                height, width = views.images[k].shape[:2]
                out, _info = _render_2dgs(
                    splats, views.viewmats[k], views.Ks[k], width, height, 0, distortion=False
                )
                depth = out["median"][..., 0]
                depth = torch.where(
                    out["alpha"][..., 0] > alpha_min, depth, torch.zeros_like(depth)
                )
                depth = depth.clamp(0, far).float().cpu().numpy()
                rgbd = o3d.geometry.RGBDImage.create_from_color_and_depth(
                    o3d.geometry.Image(np.ascontiguousarray(views.images[k].cpu().numpy())),
                    o3d.geometry.Image(np.ascontiguousarray(depth)),
                    depth_scale=1.0,
                    depth_trunc=float(far),
                    convert_rgb_to_intensity=False,
                )
                K = views.Ks[k].cpu().numpy()
                intrinsic = o3d.camera.PinholeCameraIntrinsic(
                    width, height, float(K[0, 0]), float(K[1, 1]), float(K[0, 2]), float(K[1, 2])
                )
                extrinsic = views.viewmats[k].cpu().numpy().astype(np.float64)
                for volume in volumes:
                    volume.integrate(rgbd, intrinsic, extrinsic)
        for volume in volumes:
            piece = volume.extract_triangle_mesh()
            if len(piece.triangles):
                pieces.append(piece)
        del volumes
    say("Extracting the surface…")
    mesh = o3d.geometry.TriangleMesh()
    for piece in pieces:
        mesh += piece
    mesh.merge_close_vertices(voxel * 0.01)  # the blocks' shared borders
    mesh.remove_duplicated_triangles()
    mesh.remove_degenerate_triangles()
    mesh.remove_unreferenced_vertices()
    # Small floating pieces (stray splats) out: keep components with at
    # least 1 % of the faces of the largest.
    if len(mesh.triangles):
        clusters, counts, _areas = mesh.cluster_connected_triangles()
        clusters, counts = np.asarray(clusters), np.asarray(counts)
        mesh.remove_triangles_by_mask(counts[clusters] < 0.01 * counts.max())
        mesh.remove_unreferenced_vertices()
    mesh.compute_vertex_normals()
    path.parent.mkdir(parents=True, exist_ok=True)
    o3d.io.write_triangle_mesh(str(path), mesh)
    faces = len(mesh.triangles)
    say(f"Surface from the splats: {faces:,} faces, voxel {voxel:.4g}")
    return path, faces


def train_chunk(
    chunk,
    output_dir: Path,
    settings: SplatSettings | None = None,
    progress=None,
    cancel_token: CancelToken | None = None,
    preview=None,
) -> SplatResult:
    if not chunk.sparse_model_dir or not chunk.alignment_image_dir:
        raise ValueError("Align the photos first")
    seed = None
    if chunk.dense_cloud_path and Path(chunk.dense_cloud_path).exists():
        from hylomorph.engines.colmap.mvs import read_ply_points

        cloud = read_ply_points(Path(chunk.dense_cloud_path))
        seed = (cloud.xyz, cloud.rgb)
    return train(
        Path(chunk.sparse_model_dir),
        Path(chunk.alignment_image_dir),
        output_dir,
        settings,
        progress,
        cancel_token,
        seed_points=seed,
        preview=preview,
    )


def export(source: Path, target: Path, sh_degree: int | None = None) -> Path:
    """The splats as `.ply` (the 3DGS standard), `.spz` (compressed, about
    ten times smaller) or `.splat` (web viewers: 32 bytes a Gaussian, no
    view-dependent colour). `sh_degree`: keep the view-dependent colour
    up to this degree (lighter files); None keeps it all."""
    target = Path(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    suffix = target.suffix.lower()
    if suffix == ".spz" or (suffix in (".ply", "") and sh_degree is not None):
        from hylomorph.reconstruction import splat_files

        splats = read_ply(source)
        if sh_degree is not None:
            splats = splat_files.with_degree(splats, sh_degree)
        if suffix == ".spz":
            return splat_files.write_spz(splats, target)
        return write_ply(splats, target.with_suffix(".ply"))
    if suffix == ".splat":
        splats = read_ply(source)
        order = np.argsort(-(np.exp(splats.scales).prod(axis=1) / (1 + np.exp(-splats.opacities))))
        n = len(splats)
        out = np.zeros(
            n, dtype=[("pos", "<f4", 3), ("scale", "<f4", 3), ("rgba", "u1", 4), ("rot", "u1", 4)]
        )
        out["pos"] = splats.means[order]
        out["scale"] = np.exp(splats.scales[order])
        rgba = np.empty((n, 4), np.uint8)
        rgba[:, :3] = splats.colours()[order]
        rgba[:, 3] = np.clip(255 / (1 + np.exp(-splats.opacities[order])), 0, 255).astype(np.uint8)
        out["rgba"] = rgba
        quats = splats.quats[order] / np.linalg.norm(splats.quats[order], axis=1, keepdims=True)
        out["rot"] = np.clip(quats * 128 + 128, 0, 255).astype(np.uint8)
        target.write_bytes(out.tobytes())
        return target
    if target.suffix.lower() != ".ply":
        target = target.with_suffix(".ply")
    shutil.copyfile(source, target)
    return target


# ---------------------------------------------------------------- viewing


class SplatRenderer:
    """Renders a splat file from any camera, on the GPU (gsplat)."""

    def __init__(self, path: Path) -> None:
        ok, why = is_available()
        if not ok:
            raise RuntimeError(f"Viewing splats {why}")
        import torch

        splats = read_ply(Path(path))
        self.path = Path(path)
        self.count = len(splats)
        self.sh_degree = splats.sh_degree
        self.centres = splats.means
        self.colours = splats.colours()
        device = "cuda"
        self.means = torch.tensor(splats.means, device=device)
        self.quats = torch.nn.functional.normalize(
            torch.tensor(splats.quats, device=device), dim=-1
        )
        self.scales = torch.tensor(splats.scales, device=device).exp()
        self.opacities = torch.tensor(splats.opacities, device=device).sigmoid()
        self.sh = torch.cat(
            [torch.tensor(splats.sh0, device=device), torch.tensor(splats.shN, device=device)], 1
        )

    def render(
        self,
        viewmat: np.ndarray,
        fx: float,
        fy: float,
        cx: float,
        cy: float,
        width: int,
        height: int,
        background: tuple[float, float, float] = (0.08, 0.09, 0.11),
    ) -> np.ndarray:
        """RGB uint8 (height, width, 3) seen by a pinhole camera whose
        world->camera matrix (OpenCV axes: x right, y down, z forward) is
        `viewmat`."""
        import torch
        from gsplat import rasterization

        with torch.no_grad():
            K = torch.tensor(
                [[fx, 0, cx], [0, fy, cy], [0, 0, 1]], dtype=torch.float32, device="cuda"
            )
            V = torch.tensor(viewmat, dtype=torch.float32, device="cuda")
            bg = torch.tensor(background, dtype=torch.float32, device="cuda")
            image, alpha, _info = rasterization(
                self.means,
                self.quats,
                self.scales,
                self.opacities,
                self.sh,
                V[None],
                K[None],
                width,
                height,
                sh_degree=self.sh_degree,
                packed=True,
            )
            image = image[0] + (1 - alpha[0]) * bg
            return (image.clamp(0, 1) * 255).to(torch.uint8).cpu().numpy()


#: Seconds between the pictures of a training in progress.
PREVIEW_EVERY = 1.0


class LiveSplats:
    """Splats still training: the training's own GPU tensors (raw, as
    optimised: log scales, logit opacities), drawn as they are. The
    training changes them in place between frames; growth replaces them
    and the next preview brings the new ones. Renders like SplatRenderer."""

    KEYS = ("means", "quats", "scales", "opacities", "sh0", "shN")

    def __init__(self, tensors: dict, sh_degree: int, step: int, steps: int) -> None:
        self.tensors = tensors
        self.sh_degree = int(sh_degree)
        self.step, self.steps = int(step), int(steps)
        self.count = len(tensors["means"])
        self.path = None

    def render(
        self,
        viewmat: np.ndarray,
        fx: float,
        fy: float,
        cx: float,
        cy: float,
        width: int,
        height: int,
        background: tuple[float, float, float] = (0.08, 0.09, 0.11),
    ) -> np.ndarray:
        import torch
        from gsplat import rasterization

        t = self.tensors
        with torch.no_grad():
            K = torch.tensor(
                [[fx, 0, cx], [0, fy, cy], [0, 0, 1]], dtype=torch.float32, device="cuda"
            )
            V = torch.tensor(viewmat, dtype=torch.float32, device="cuda")
            bg = torch.tensor(background, dtype=torch.float32, device="cuda")
            image, alpha, _info = rasterization(
                t["means"],
                torch.nn.functional.normalize(t["quats"], dim=-1),
                t["scales"].exp(),
                t["opacities"].sigmoid(),
                torch.cat([t["sh0"], t["shN"]], 1),
                V[None],
                K[None],
                width,
                height,
                sh_degree=self.sh_degree,
                packed=True,
            )
            image = image[0] + (1 - alpha[0]) * bg
            return (image.clamp(0, 1) * 255).to(torch.uint8).cpu().numpy()
