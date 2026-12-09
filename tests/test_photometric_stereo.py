"""Photometric stereo on rendered Lambertian surfaces with known lights."""

from __future__ import annotations

import json

import numpy as np
import pytest
from PIL import Image

from hylomorph.reconstruction import photometric_stereo as ps


def _dome(size=96):
    """A spherical cap: normals, mask and height (pixels)."""
    ys, xs = np.mgrid[0:size, 0:size]
    r = size * 0.45
    x, y = (xs - size / 2) / r, -(ys - size / 2) / r  # y up
    inside = x * x + y * y < 0.95
    z = np.sqrt(np.clip(1 - x * x - y * y, 0, None))
    normals = np.dstack([x, y, z])
    normals[~inside] = (0, 0, 1)
    height = np.where(inside, z * r, np.sqrt(1 - 0.95) * r)
    return normals, inside, height


def _lights(n=8, elevation=50):
    az = np.linspace(0, 2 * np.pi, n, endpoint=False)
    el = np.radians(elevation)
    return np.stack(
        [np.cos(az) * np.cos(el), np.sin(az) * np.cos(el), np.full(n, np.sin(el))], axis=1
    )


def _render(normals, lights, albedo=0.7):
    shading = np.einsum("hwc,kc->khw", normals, lights)
    return albedo * np.clip(shading, 0, None)


def _angle_error(a, b, mask):
    cos = np.clip(np.sum(a * b, axis=-1), -1, 1)
    return np.degrees(np.arccos(cos[mask]))


@pytest.mark.parametrize("robust", [False, True])
def test_normals_from_known_lights(robust):
    normals, inside, _ = _dome()
    lights = _lights()
    stack = _render(normals, lights)
    if robust:  # a specular highlight on a few pixels of one photo
        stack[2, 40:44, 40:44] = 1.0
    found, albedo, mask = ps.solve(stack, lights, robust=robust)
    errors = _angle_error(found, normals, inside & mask)
    # Without shadow handling, attached shadows bias the steep rim.
    assert np.median(errors) < (0.5 if robust else 3)
    if robust:
        assert errors.max() < 25
        assert abs(np.median(albedo[inside]) - 0.7) < 0.01


def test_flat_lights_are_refused():
    lights = np.array([[1, 0, 0], [0, 1, 0], [1, 1, 0.0]])
    with pytest.raises(ValueError, match="one plane"):
        ps.solve(np.ones((3, 4, 4)), lights)


def test_height_from_normals():
    normals, inside, height = _dome(128)
    found = ps.integrate(normals, inside)
    truth = height - height[inside].min()
    relief = truth[inside].max()
    error = np.abs(found[inside] - truth[inside])
    assert np.median(error) < 0.08 * relief


def test_light_from_chrome_sphere():
    size, centre, radius = 200, (100.0, 90.0), 60.0
    light = np.array([0.4, 0.3, 0.866])
    light /= np.linalg.norm(light)
    ys, xs = np.mgrid[0:size, 0:size]
    nx, ny = (xs - centre[0]) / radius, -(ys - centre[1]) / radius
    nz = np.sqrt(np.clip(1 - nx * nx - ny * ny, 0, None))
    n = np.dstack([nx, ny, nz])
    reflected = 2 * n[..., 2:3] * n - np.array([0, 0, 1.0])  # mirror of the view direction
    image = np.clip(np.einsum("hwc,c->hw", reflected, light), 0, None) ** 200
    image[nx * nx + ny * ny > 1] = 0
    found = ps.light_from_sphere(image, centre, radius)
    assert np.degrees(np.arccos(np.clip(found @ light, -1, 1))) < 3


def test_light_files(tmp_path):
    lp = tmp_path / "lights.lp"
    lp.write_text("2\nphotos/a.jpg 0 0 2\nb.jpg 1 0 1\n")
    lights = ps.read_lights(lp)
    assert np.allclose(lights["a.jpg"], (0, 0, 1)) and np.isclose(
        np.linalg.norm(lights["b.jpg"]), 1
    )
    js = tmp_path / "lights.json"
    js.write_text(json.dumps({"c.png": [0, 3, 4]}))
    assert np.allclose(ps.read_lights(js)["c.png"], (0, 0.6, 0.8))


def test_end_to_end_from_photos(tmp_path):
    normals, inside, _ = _dome(80)
    lights = _lights(6)
    stack = _render(normals, lights)
    photos = []
    for k, image in enumerate(stack):
        srgb = np.where(image <= 0.0031308, 12.92 * image, 1.055 * image ** (1 / 2.4) - 0.055)
        path = tmp_path / f"shot_{k}.png"
        Image.fromarray(np.clip(srgb * 255 + 0.5, 0, 255).astype(np.uint8)).save(path)
        photos.append(path)
    result = ps.photometric_stereo(
        photos, tmp_path / "out", lights={p.name: v for p, v in zip(photos, lights)}
    )
    assert result.lights == 6 and result.height_map.exists()
    encoded = np.asarray(Image.open(result.normal_map), dtype=np.float64) / 255 * 2 - 1
    encoded /= np.linalg.norm(encoded, axis=-1, keepdims=True)
    assert np.median(_angle_error(encoded, normals, inside)) < 3
    with pytest.raises(ValueError, match="No light direction"):
        ps.photometric_stereo(photos, tmp_path / "o2", lights={})
