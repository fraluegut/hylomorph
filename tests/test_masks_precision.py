"""Photo masks (storage, combining, files) and the precision map."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from PIL import Image as PILImage

from hylomorph.core.chunk import Chunk
from hylomorph.reconstruction import masks as M
from hylomorph.reconstruction import precision as P


def _chunk_with_photos(tmp_path: Path, count: int = 2, size=(64, 48)) -> Chunk:
    paths = []
    tmp_path.mkdir(parents=True, exist_ok=True)
    for i in range(count):
        path = tmp_path / f"IMG_{i}.jpg"
        PILImage.new("RGB", size, (100 + 40 * i, 90, 80)).save(path)
        paths.append(path)
    chunk = Chunk(name="c")
    chunk.add_photos(paths)
    return chunk


def test_mask_round_trip_and_ids(tmp_path: Path):
    keep = np.zeros((48, 64), bool)
    keep[10:30, 20:50] = True
    M.save_mask(tmp_path / "m", "abc", keep)
    assert np.array_equal(M.load_mask(tmp_path / "m", "abc"), keep)
    assert M.load_mask(tmp_path / "m", "other") is None
    assert M.masked_ids(tmp_path / "m") == {"abc"}


def test_combine_follows_metashape_operations():
    old = np.array([True, True, False, False])  # True = kept
    new = np.array([True, False, True, False])
    assert M.combine(old, new, "Replacement").tolist() == new.tolist()
    # Union of masked parts: masked if either masks.
    assert M.combine(old, new, "Union").tolist() == [True, False, False, False]
    # Intersection: masked only where both mask.
    assert M.combine(old, new, "Intersection").tolist() == [True, True, True, False]
    # Difference: the new masks unmask.
    assert M.combine(old, new, "Difference").tolist() == [True, True, False, True]


def test_masks_from_files_with_template_and_resize(tmp_path: Path):
    chunk = _chunk_with_photos(tmp_path / "photos")
    folder = tmp_path / "masks_in"
    folder.mkdir()
    first = next(iter(chunk.images.values()))
    small = np.zeros((24, 32), np.uint8)
    small[:, 16:] = 255
    PILImage.fromarray(small).save(folder / f"{first.path.stem}_mask.png")
    got = M.from_files(chunk, folder, "{filename}_mask.png", chunk.images)
    assert list(got) == [first.id]
    keep = got[first.id]
    assert keep.shape == (48, 64)  # resized to the photo
    assert keep[:, :30].sum() == 0 and keep[:, 34:].all()
    inverted = M.from_files(chunk, folder, "{filename}_mask.png", chunk.images, invert=True)[
        first.id
    ]
    assert np.array_equal(inverted, ~keep)


def test_import_keeps_untouched_photos_and_combines(tmp_path: Path):
    chunk = _chunk_with_photos(tmp_path / "photos", count=2)
    a, b = list(chunk.images)
    first_dir = tmp_path / "set1"
    left = np.zeros((48, 64), bool)
    left[:, :32] = True
    M.save_mask(first_dir, a, left)
    M.save_mask(first_dir, b, left)
    chunk.masks_dir = str(first_dir)
    folder = tmp_path / "in"
    folder.mkdir()
    top = np.zeros((48, 64), np.uint8)
    top[:24] = 255
    PILImage.fromarray(top).save(folder / f"{chunk.images[a].path.stem}.png")
    result = M.import_masks(
        chunk, "From File", tmp_path / "set2", "Union", folder=folder, template="{filename}.png"
    )
    assert result.changed == 1 and result.photos == 2 and result.missing == 1
    merged = M.load_mask(tmp_path / "set2", a)
    assert merged[:24, :32].all() and not merged[24:].any() and not merged[:, 32:].any()
    assert np.array_equal(M.load_mask(tmp_path / "set2", b), left)  # copied unchanged
    assert np.array_equal(M.load_mask(first_dir, a), left)  # the old set is untouched (undo)


def test_write_colmap_masks_matches_the_processed_image_size(tmp_path: Path):
    chunk = _chunk_with_photos(tmp_path / "photos", count=1)
    image_id = next(iter(chunk.images))
    keep = np.ones((48, 64), bool)
    keep[:, :10] = False
    M.save_mask(tmp_path / "m", image_id, keep)
    reduced = tmp_path / "reduced"
    reduced.mkdir()
    PILImage.new("RGB", (32, 24)).save(reduced / "IMG_0.jpg")
    assert (
        M.write_colmap_masks(
            chunk, tmp_path / "m", tmp_path / "out", {"IMG_0.jpg": image_id}, reduced
        )
        == 1
    )
    with PILImage.open(tmp_path / "out" / "IMG_0.jpg.png") as im:
        assert im.size == (32, 24)
        arr = np.asarray(im)
    assert arr[:, :4].max() == 0 and arr[:, 6:].min() == 255


def test_box_mesh_is_closed():
    corners = np.array([[x, y, z] for z in (0, 1) for y in (0, 1) for x in (0, 1)], float)
    _, faces = M.box_mesh(corners)
    edges = np.sort(np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]]), axis=1)
    _, counts = np.unique(edges, axis=0, return_counts=True)
    assert len(faces) == 12 and (counts == 2).all()


def test_triangulation_sigma_behaves():
    gsd = np.full(4, 0.01)
    sigma = P.triangulation_sigma(
        gsd, np.array([30.0, 30.0, 3.0, 30.0]), np.array([2, 5, 5, 1]), 0.5
    )
    assert sigma[1] < sigma[0]  # more views
    assert sigma[2] > sigma[1] * 3  # narrow angle: poor depth
    assert np.isinf(sigma[3])  # one photo cannot triangulate
    # Gains from views stop at a few: 50 views is not 7x better than 5.
    many = P.triangulation_sigma(gsd[:1], np.array([30.0]), np.array([50]), 0.5)
    assert many[0] > sigma[1] * 0.75


def test_local_noise_measures_scatter_about_the_plane():
    rng = np.random.default_rng(0)
    xyz = np.c_[rng.uniform(0, 1, (20000, 2)), rng.normal(0, 0.002, 20000)]
    noise = P.local_noise(xyz)
    # RMS to a 12-point plane fit underestimates sigma a little.
    assert 0.0012 < np.median(noise) < 0.0022


def test_bands_and_colours():
    rng = np.random.default_rng(1)
    values = np.r_[rng.uniform(0.001, 0.02, 990), np.full(10, np.inf)]
    rows = P.bands("precision", values, metres_per_unit=1.0)
    assert sum(share for _, share, _ in rows) == pytest.approx(1.0, abs=1e-6)
    assert rows[-1][0].startswith("unknown")
    rgba = P.colors("precision", values)
    assert rgba.shape == (1000, 4)
    # Better values are greener than worse ones.
    order = np.argsort(values[:990])
    assert rgba[order[0], 1] - rgba[order[0], 0] > rgba[order[-1], 1] - rgba[order[-1], 0]
    view_rows = P.bands("views", np.array([0, 1, 2, 4, 8, 20]), None)
    assert [share for _, share, _ in view_rows] == pytest.approx([1 / 6] * 6)


def test_precision_map_round_trip(tmp_path: Path):
    n = 5
    m = P.PrecisionMap(
        np.arange(n, dtype=np.int16),
        np.ones(n, np.float32),
        np.ones(n, np.float32),
        np.full(n, 20, np.float32),
        np.zeros(n, np.float32),
        np.ones(n, np.float32),
        0.6,
        "/x.ply",
    )
    m.save(tmp_path / "p.npz")
    back = P.PrecisionMap.load(tmp_path / "p.npz")
    assert (
        back.cloud_path == "/x.ply"
        and back.sigma_px == pytest.approx(0.6)
        and np.array_equal(back.views, m.views)
    )
