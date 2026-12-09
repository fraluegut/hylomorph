"""Photometric stereo, as Meshroom's PhotometricStereo node: the shape of
a surface from photos taken from one spot, each lit from another known
direction (a lamp moved around, a dome of lights, RTI).

A matte (Lambertian) surface shows brightness I = albedo · (N · L): with
three or more lights L known, each pixel's normal N and albedo come from
a least-squares fit. The darkest values (cast shadows) and the brightest
(specular highlights) are left out per pixel, which Lambertian surfaces
do not have. The normals are integrated into a height map (Frankot–
Chellappa, in the Fourier domain).

The light directions come from:

- a light file: `.lp` (RTI / Meshroom: a count, then "photo x y z" a
  line) or JSON (`{"photo.jpg": [x, y, z], ...}`); x right, y up, z
  towards the camera;
- a chrome sphere in the photos: the highlight on a mirror ball shows
  where the light is (the reflection of the view direction about the
  sphere's normal there).

Written: the normal map (PNG, the usual RGB = (N + 1) / 2 encoding,
camera axes x right, y up, z towards the camera), the albedo (PNG), the
height map (32-bit TIFF, in pixels) and a JSON report.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from hylomorph.engines.cancel import CancelToken, check

#: Share of the darkest (shadow) and brightest (highlight) values left out per pixel.
DROP_DARK = 0.2
DROP_BRIGHT = 0.1
#: Pixels darker than this (of the brightest value) in every photo are not solved (background).
MIN_BRIGHTNESS = 0.02
#: Pixels solved at once (memory).
BLOCK = 250_000


@dataclass
class PhotometricSettings:
    #: Longest side the photos are scaled to; -1 keeps their size.
    max_size: int = 2000
    #: Leave out shadows and highlights per pixel (needs 5+ lights).
    robust: bool = True
    #: Integrate the normals into a height map.
    height_map: bool = True


@dataclass
class PhotometricResult:
    normal_map: Path
    albedo: Path
    height_map: Path | None
    report: Path
    lights: int
    pixels: int


def read_lights(path: Path) -> dict[str, np.ndarray]:
    """Light directions by photo name (unit vectors), from .lp or JSON."""
    text = Path(path).read_text(encoding="utf-8")
    lights: dict[str, np.ndarray] = {}
    if Path(path).suffix.lower() == ".json":
        data = json.loads(text)
        items = (
            data.items() if isinstance(data, dict) else ((d["photo"], d["direction"]) for d in data)
        )
        for name, direction in items:
            lights[Path(str(name)).name] = np.asarray(direction, float)
    else:
        lines = [
            ln.split() for ln in text.splitlines() if ln.strip() and not ln.lstrip().startswith("#")
        ]
        if lines and len(lines[0]) == 1:  # the count
            lines = lines[1:]
        for parts in lines:
            if len(parts) < 4:
                raise ValueError(f"{path}: expected 'photo x y z', got {' '.join(parts)!r}")
            lights[Path(" ".join(parts[:-3])).name] = np.asarray([float(v) for v in parts[-3:]])
    for name, v in lights.items():
        n = np.linalg.norm(v)
        if not n:
            raise ValueError(f"{path}: zero light direction for {name}")
        lights[name] = v / n
    return lights


def light_from_sphere(grey: np.ndarray, centre: tuple[float, float], radius: float) -> np.ndarray:
    """The light direction from the highlight on a chrome sphere (centre
    and radius in pixels, image rows down). Orthographic view along -z."""
    h, w = grey.shape
    ys, xs = np.mgrid[0:h, 0:w]
    inside = (xs - centre[0]) ** 2 + (ys - centre[1]) ** 2 <= (0.95 * radius) ** 2
    if not inside.any():
        raise ValueError("The sphere is outside the photo")
    values = np.where(inside, grey.astype(np.float64), -np.inf)
    top = values >= np.max(values) - 1e-6
    # the centre of the highlight (several pixels may be saturated)
    hy, hx = np.mean(ys[top]), np.mean(xs[top])
    nx, ny = (hx - centre[0]) / radius, -(hy - centre[1]) / radius
    nz = np.sqrt(max(0.0, 1 - nx * nx - ny * ny))
    normal = np.array([nx, ny, nz])
    view = np.array([0.0, 0.0, 1.0])
    light = 2 * normal.dot(view) * normal - view
    return light / np.linalg.norm(light)


def solve(
    stack: np.ndarray,
    lights: np.ndarray,
    robust: bool = True,
    cancel_token: CancelToken | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Normals (H, W, 3), albedo (H, W) and the solved mask from K grey
    images (K, H, W) and K light directions (K, 3)."""
    k, h, w = stack.shape
    if k < 3 or lights.shape != (k, 3):
        raise ValueError(
            "Photometric stereo needs at least three photos, each with its light direction"
        )
    if np.linalg.matrix_rank(lights) < 3:
        raise ValueError("The light directions all lie in one plane: move the light around more")
    intensity = stack.reshape(k, -1).astype(np.float64)
    peak = float(intensity.max()) or 1.0
    mask = intensity.max(axis=0) > MIN_BRIGHTNESS * peak
    g = np.zeros((3, h * w))
    pixels = np.flatnonzero(mask)
    if robust and k >= 5:
        # Per pixel, only the values between the dark and bright quantiles:
        # a 3×3 normal equation per pixel, solved in blocks.
        lo, hi = int(np.floor(DROP_DARK * k)), k - int(np.floor(DROP_BRIGHT * k))
        outer = np.einsum("ki,kj->kij", lights, lights)  # (K, 3, 3)
        for start in range(0, pixels.size, BLOCK):
            check(cancel_token)
            block = pixels[start : start + BLOCK]
            values = intensity[:, block]
            order = np.argsort(values, axis=0)
            weight = np.zeros(values.shape)
            np.put_along_axis(weight, order[lo:hi], 1.0, axis=0)
            a = np.einsum("kp,kij->pij", weight, outer) + 1e-9 * np.eye(3)
            b = np.einsum("kp,ki->pi", weight * values, lights)
            g[:, block] = np.linalg.solve(a, b[..., None])[..., 0].T
    else:
        g[:, pixels] = np.linalg.lstsq(lights, intensity[:, pixels], rcond=None)[0]
    albedo = np.linalg.norm(g, axis=0)
    normals = np.where(albedo > 0, g / np.maximum(albedo, 1e-12), 0.0)
    normals[2, ~mask] = 1.0
    return normals.T.reshape(h, w, 3), albedo.reshape(h, w), mask.reshape(h, w)


def integrate(normals: np.ndarray, mask: np.ndarray | None = None) -> np.ndarray:
    """Height map (pixels, up towards the camera) from normals: Frankot–
    Chellappa, the least-squares surface in the Fourier domain."""
    nz = np.clip(normals[..., 2], 0.05, None)
    p = -normals[..., 0] / nz  # dz/dx (x right)
    q = normals[..., 1] / nz  # dz/drow (rows go down, y up)
    if mask is not None:
        p, q = np.where(mask, p, 0.0), np.where(mask, q, 0.0)
    h, w = p.shape
    # Mirror to make the gradients periodic (no wrap-around slopes).
    p = np.block([[p, -p[:, ::-1]], [p[::-1, :], -p[::-1, ::-1]]])
    q = np.block([[q, q[:, ::-1]], [-q[::-1, :], -q[::-1, ::-1]]])
    wy, wx = np.meshgrid(
        np.fft.fftfreq(2 * h) * 2 * np.pi, np.fft.fftfreq(2 * w) * 2 * np.pi, indexing="ij"
    )
    den = wx**2 + wy**2
    den[0, 0] = 1.0
    z = (-1j * wx * np.fft.fft2(p) - 1j * wy * np.fft.fft2(q)) / den
    z[0, 0] = 0
    height = np.real(np.fft.ifft2(z))[:h, :w]
    if mask is not None and mask.any():
        height = height - height[mask].min()
        height[~mask] = 0
    return height


def _grey(path: Path, max_size: int) -> np.ndarray:
    from PIL import Image as PILImage

    with PILImage.open(path) as image:
        image = image.convert("L") if image.mode not in ("I;16", "I") else image
        if max_size > 0 and max(image.size) > max_size:
            scale = max_size / max(image.size)
            image = image.resize(
                (round(image.width * scale), round(image.height * scale)), PILImage.LANCZOS
            )
        grey = np.asarray(image, dtype=np.float64)
    # Linear brightness: undo the sRGB curve of 8-bit photos.
    if grey.max() <= 255:
        c = grey / 255.0
        grey = np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
    else:
        grey = grey / grey.max()
    return grey


def photometric_stereo(
    photos: list[Path],
    output_dir: Path,
    lights: dict[str, np.ndarray] | None = None,
    sphere: tuple[float, float, float] | None = None,
    settings: PhotometricSettings | None = None,
    progress: Callable[[str], None] | None = None,
    cancel_token: CancelToken | None = None,
) -> PhotometricResult:
    """Normal map, albedo and height map from photos under known lights
    (`lights` by photo name, or a chrome `sphere` (x, y, radius) in the
    photos' pixels)."""
    from PIL import Image as PILImage

    say = progress or (lambda _m: None)
    s = settings or PhotometricSettings()
    photos = sorted(photos, key=lambda p: p.name)
    if lights is not None:
        missing = [p.name for p in photos if p.name not in lights]
        if missing:
            raise ValueError(
                f"No light direction for {', '.join(missing[:5])}"
                + ("…" if len(missing) > 5 else "")
            )
    elif sphere is None:
        raise ValueError("Give the light directions (a light file) or the chrome sphere's position")
    say(f"Reading {len(photos)} photos…")
    with PILImage.open(photos[0]) as first:
        full_width = first.width
    images = []
    for photo in photos:
        check(cancel_token)
        images.append(_grey(photo, s.max_size))
    shapes = {im.shape for im in images}
    if len(shapes) != 1:
        raise ValueError("The photos must all have the same size (taken from one spot)")
    stack = np.stack(images)
    if lights is not None:
        directions = np.stack([lights[p.name] for p in photos])
    else:
        scale = stack.shape[2] / full_width
        x, y, r = (v * scale for v in sphere)
        directions = np.stack([light_from_sphere(im, (x, y), r) for im in stack])
        ys, xs = np.mgrid[0 : stack.shape[1], 0 : stack.shape[2]]
        stack[:, (xs - x) ** 2 + (ys - y) ** 2 <= (1.05 * r) ** 2] = 0  # not part of the surface
    say(f"Solving normals at {stack.shape[2]}×{stack.shape[1]} from {len(photos)} lights…")
    normals, albedo, mask = solve(stack, directions, s.robust, cancel_token)
    output_dir.mkdir(parents=True, exist_ok=True)
    rgb = np.clip((normals + 1) / 2 * 255 + 0.5, 0, 255).astype(np.uint8)
    rgb[~mask] = (128, 128, 255)
    normal_path = output_dir / "normal_map.png"
    PILImage.fromarray(rgb).save(normal_path)
    shown = albedo / (np.percentile(albedo[mask], 99.5) if mask.any() else 1.0)
    albedo_srgb = np.where(
        shown <= 0.0031308, 12.92 * shown, 1.055 * np.clip(shown, 0, 1) ** (1 / 2.4) - 0.055
    )
    albedo_path = output_dir / "albedo.png"
    PILImage.fromarray(np.clip(albedo_srgb * 255 + 0.5, 0, 255).astype(np.uint8)).save(albedo_path)
    height_path = None
    if s.height_map:
        check(cancel_token)
        say("Integrating the normals into a height map…")
        height = integrate(normals, mask)
        height_path = output_dir / "height_map.tif"
        PILImage.fromarray(height.astype(np.float32)).save(height_path)
    report = output_dir / "photometric_stereo.json"
    report.write_text(
        json.dumps(
            {
                "photos": [str(p) for p in photos],
                "lights": {
                    p.name: [round(float(v), 5) for v in d]
                    for p, d in zip(photos, directions, strict=True)
                },
                "size": [int(stack.shape[2]), int(stack.shape[1])],
                "pixels_solved": int(mask.sum()),
            },
            indent=1,
        )
    )
    say(f"Done: normal map, albedo{' and height map' if height_path else ''} in {output_dir}.")
    return PhotometricResult(
        normal_path, albedo_path, height_path, report, len(photos), int(mask.sum())
    )
