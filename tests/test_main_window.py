import math

import pytest

import hylomorph
from hylomorph.ui.main_window import MainWindow


def test_main_window_starts_with_empty_project(qtbot) -> None:  # type: ignore[no-untyped-def]
    window = MainWindow()
    qtbot.addWidget(window)

    assert window.project is not None
    assert window.project.active_chunk is not None
    assert window.windowTitle() == f"Hylomorph Studio {hylomorph.__version__} — Beyond Geometry"


def test_chunks_add_rename_duplicate_remove_undo(qtbot, monkeypatch) -> None:  # type: ignore[no-untyped-def]
    from PySide6.QtWidgets import QInputDialog, QMessageBox

    window = MainWindow()
    qtbot.addWidget(window)
    manifest = window.project.manifest
    first = window.project.active_chunk.id
    window._add_chunk()
    assert len(manifest.chunks) == 2 and window.project.active_chunk.name == "Chunk 2"
    assert window.act_align_chunks.isEnabled() and window.act_merge_chunks.isEnabled()
    second = window.project.active_chunk.id
    monkeypatch.setattr(QInputDialog, "getText", lambda *a, **k: ("Flight B", True))
    window._rename_chunk(second)
    assert manifest.chunks[second].name == "Flight B"
    window._duplicate_chunk(second)
    manifest = window.project.manifest
    assert window.project.active_chunk.name == "Flight B copy" and len(manifest.chunks) == 3
    window._activate_chunk(first)
    assert window.project.active_chunk.id == first
    monkeypatch.setattr(QMessageBox, "question", lambda *a, **k: QMessageBox.StandardButton.Yes)
    window._remove_chunk(first)
    assert first not in window.project.manifest.chunks
    window._undo()
    assert first in window.project.manifest.chunks


def test_orthographic_toggle_and_center_view(qtbot) -> None:  # type: ignore[no-untyped-def]
    window = MainWindow()
    qtbot.addWidget(window)
    viewport = window.viewport
    gl = viewport.gl_view
    fov, distance = gl.opts["fov"], gl.opts["distance"]
    apparent = distance * math.tan(math.radians(fov / 2))

    window.act_orthographic.trigger()  # key 5
    assert viewport.orthographic and window.act_orthographic.isChecked()
    assert gl.opts["fov"] < 1
    # the model keeps its size on screen
    assert gl.opts["distance"] * math.tan(math.radians(gl.opts["fov"] / 2)) == pytest.approx(
        apparent
    )
    assert all(
        math.isfinite(v) for v in gl.projectionMatrix((0, 0, 800, 600), (0, 0, 800, 600)).data()
    )

    viewport.center_view((1.0, 2.0, 3.0))
    centre = gl.opts["center"]
    assert (centre.x(), centre.y(), centre.z()) == pytest.approx((1.0, 2.0, 3.0))

    window.act_orthographic.trigger()
    assert not viewport.orthographic and not window.act_orthographic.isChecked()
    assert gl.opts["fov"] == pytest.approx(fov)
    assert gl.opts["distance"] == pytest.approx(distance)


def test_help_menu_links_the_repository(qtbot, monkeypatch):
    from hylomorph.ui import main_window as MW

    opened = []
    monkeypatch.setattr(
        "PySide6.QtGui.QDesktopServices.openUrl", lambda url: opened.append(url.toString())
    )
    window = MW.MainWindow()
    qtbot.addWidget(window)
    window.act_github.trigger()
    assert opened == [MW.REPOSITORY_URL]


def test_workflow_menu_has_the_new_tools(qtbot):
    from PySide6.QtWidgets import QMenu

    window = MainWindow()
    qtbot.addWidget(window)
    titles = {a.text() for menu in window.menuBar().findChildren(QMenu) for a in menu.actions()}
    for title in ("Photometric Stereo…", "Submit Batch to Render Farm…", "Custom Nodes"):
        assert title in titles
    assert window.act_photometric.isEnabled()  # the sample project has a chunk


def test_add_photos_takes_a_video_too(qtbot, monkeypatch, tmp_path):
    """Picked in Add Photos (or dropped): photos are added, a video goes
    to Import Video, anything else is left out."""
    from pathlib import Path

    from hylomorph.ui import main_window as MW

    window = MainWindow()
    qtbot.addWidget(window)
    calls: dict[str, list] = {"photos": [], "video": []}
    monkeypatch.setattr(window, "_import_photo_paths", lambda paths: calls["photos"].append(paths))
    monkeypatch.setattr(window, "_import_video", lambda path=None: calls["video"].append(path))
    clip, photo, notes = Path("walk.MP4"), Path("a.jpg"), Path("notes.txt")
    monkeypatch.setattr(MW, "pick_photos", lambda *a, **k: [clip])
    window._import_photos()
    assert calls == {"photos": [], "video": [clip]}
    window._import_files([photo, notes, clip])
    assert calls["photos"] == [[photo]] and calls["video"] == [clip, clip]
    assert "notes.txt" in window.statusBar().currentMessage()


def test_region_removed_stays_removed_and_fits_to_everything(qtbot):
    """Remove Region clips nothing and is not refitted on its own; Fit to
    Everything takes in the stray points Fit to Main Body leaves out."""
    from pathlib import Path

    import numpy as np

    from hylomorph.core.chunk import ReconstructionStatus
    from hylomorph.engines.colmap.sfm import SparsePointCloud

    window = MainWindow()
    qtbot.addWidget(window)
    chunk = window.project.active_chunk
    samples = sorted(
        (Path(__file__).resolve().parents[1] / "src/hylomorph/resources/sample_photos").glob(
            "*.JPG"
        )
    )
    chunk.add_photos(samples[:2])
    chunk.sparse_cloud_status = ReconstructionStatus.BUILT
    xyz = np.random.default_rng(0).normal(size=(500, 3))
    xyz[0] = (40.0, 40.0, 40.0)  # a far-off stray point
    cloud = SparsePointCloud(xyz=xyz, rgb=np.full((500, 3), 128, np.uint8))
    window.viewport.refresh(chunk, cloud, None, [])
    assert chunk.region_size is not None and max(chunk.region_size) < 20  # the bulk only

    window._remove_region()
    assert chunk.region_center is None and chunk.region_removed
    window.viewport.refresh(chunk, cloud, None, [])
    assert chunk.region_center is None and window.viewport._region_center is None  # not refitted

    window.act_fit_region_all.trigger()
    assert not chunk.region_removed and min(chunk.region_size) > 40  # the stray point is inside
    window.act_reset_region.trigger()
    assert max(chunk.region_size) < 20


def test_adaptive_point_size_follows_the_gaps(qtbot):
    """World-sized points as wide as the gaps between them: wider where
    the cloud is thin; off gives a fixed size on screen."""
    from pathlib import Path

    import numpy as np

    from hylomorph.core.chunk import ReconstructionStatus
    from hylomorph.engines.colmap.sfm import SparsePointCloud
    from hylomorph.ui.viewport import adaptive_point_sizes

    rng = np.random.default_rng(0)
    dense = rng.uniform(0, 1, size=(4000, 3)) * (1, 1, 0)
    thin = rng.uniform(0, 1, size=(250, 3)) * (1, 1, 0) + (2, 0, 0)
    sizes = adaptive_point_sizes(np.concatenate([dense, thin]).astype(np.float32))
    assert np.median(sizes[4000:]) > 2.5 * np.median(sizes[:4000])

    window = MainWindow()
    qtbot.addWidget(window)
    chunk = window.project.active_chunk
    samples = sorted(
        (Path(__file__).resolve().parents[1] / "src/hylomorph/resources/sample_photos").glob(
            "*.JPG"
        )
    )
    chunk.add_photos(samples[:2])
    chunk.sparse_cloud_status = ReconstructionStatus.BUILT
    xyz = np.concatenate([dense, thin])
    cloud = SparsePointCloud(xyz=xyz, rgb=np.full((len(xyz), 3), 128, np.uint8))
    window.act_adaptive_points.setChecked(True)
    window.viewport.refresh(chunk, cloud, None, [])
    scatter = window.viewport._scatter
    assert (
        scatter.pxMode is False
        and isinstance(scatter.size, np.ndarray)
        and len(scatter.size) == len(scatter.pos)
    )
    window.act_adaptive_points.setChecked(False)
    assert window.viewport._scatter.pxMode is True


def test_material_shading_layout_and_toggle(qtbot):
    """Textured corners carry position, uv, normal, roughness and metallic;
    Material Shading is off by default and switches the textured items."""
    import numpy as np

    from hylomorph.ui.textured_mesh_item import (
        DEFAULT_METALLIC,
        DEFAULT_ROUGHNESS,
        STRIDE,
        GLTexturedMeshItem,
        face_normals,
    )
    from hylomorph.ui.viewport import smooth_normals

    tri = np.float32([[0, 0, 0], [1, 0, 0], [0, 1, 0]])
    assert np.allclose(face_normals(tri), [[0, 0, 1]] * 3)
    item = GLTexturedMeshItem()
    item.setMesh(tri, np.zeros((3, 2), np.float32))
    assert item._vertices.shape == (3, STRIDE)
    assert np.allclose(item._vertices[:, 5:8], [[0, 0, 1]] * 3)
    assert np.allclose(item._vertices[:, 8:], [[DEFAULT_ROUGHNESS, DEFAULT_METALLIC, -1, 0]] * 3)

    # A fold: the shared edge's normal is between both faces.
    vertices = np.float64([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]])
    normals = smooth_normals(vertices, np.array([[0, 1, 2], [0, 3, 1]]))
    assert np.allclose(np.linalg.norm(normals, axis=1), 1, atol=1e-5)
    assert np.allclose(normals[0], [0, np.sqrt(0.5), np.sqrt(0.5)], atol=1e-5)

    window = MainWindow()
    qtbot.addWidget(window)
    assert not window.act_material_shading.isChecked() and not window.viewport.material_shading
    window.viewport._tex_items.append(item)
    window.act_material_shading.setChecked(True)
    assert window.viewport.material_shading and item.shading
    window.act_material_shading.setChecked(False)
    assert not item.shading
    window.viewport._tex_items.remove(item)

    # Roughness and metallic of the model come from the detected materials.
    calls = []
    window.viewport.set_material_source(
        lambda xyz: calls.append(len(xyz)) or np.tile(np.float32([0.2, 1.0]), (len(xyz), 1))
    )
    assert np.allclose(window.viewport._materials_of("t", vertices), [[0.2, 1.0]] * 4)
    window.viewport._materials_of("t", vertices)
    assert calls == [4]  # cached until the materials or the texture change
    window.viewport.set_material_source(lambda xyz: None)
    assert window.viewport._materials_of("t", vertices) is None


def test_material_shading_uses_the_pbr_normal_maps(qtbot, tmp_path):
    """Built PBR textures give Material Shading their normal maps: an
    atlas with a wrapped border per material, one layer per triangle,
    only where the label is confident."""
    import json

    import numpy as np
    from PIL import Image

    from hylomorph.reconstruction import materials as M
    from hylomorph.ui.textured_mesh_item import DETAIL_CELL, DETAIL_INNER, detail_atlas
    from hylomorph.ui.viewport import face_detail

    tile = np.zeros((64, 64, 3), np.uint8)
    tile[:, :32] = 200
    atlas = detail_atlas([tile, tile])
    pad = (DETAIL_CELL - DETAIL_INNER) // 2
    assert atlas.shape == (DETAIL_CELL, 2 * DETAIL_CELL, 4)
    assert atlas[10, pad - 4, 0] < 50 and atlas[10, pad + 4, 0] > 150  # border wraps the right edge
    corners = np.float32([[[0, 2], [1, 3], [1, 3]], [[0, 2], [1, 3], [2, 4]]])
    assert np.allclose(face_detail(corners), [[1, 3]] * 3 + [[0, 2]] * 3)

    folder = tmp_path / "pbr"
    (folder / "metal").mkdir(parents=True)
    Image.fromarray(tile).save(folder / "metal" / "normal.png")
    (folder / "materials.json").write_text(
        json.dumps(
            {
                "materials": [
                    {
                        "name": "Metal",
                        "folder": "metal",
                        "maps": {"normal": "normal.png"},
                        "tile_size": 0.5,
                    }
                ]
            }
        )
    )

    window = MainWindow()
    qtbot.addWidget(window)
    n = 4
    sites = M.SiteFeatures(
        np.float32([[0, 0, 0], [1, 0, 0], [2, 0, 0], [3, 0, 0]]),
        np.zeros((n, 4), np.float16),
        np.ones(n, np.float32),
        np.zeros(n, np.int32),
        np.zeros((n, 2), np.float32),
        np.ones(n, np.float32),
        1.0,
        ["a.jpg"],
    )
    window._mat_sites = sites
    window._mat_map = M.MaterialMap(
        [M.Material.of_kind("metal"), M.Material.of_kind("wood")],
        np.int16([0, 0, 1, M.UNKNOWN]),
        np.float16([1.0, 0.2, 1.0, 0.0]),
        np.full(n, M.UNKNOWN, np.int16),
    )
    window.project.active_chunk.materials_pbr_dir = str(folder)
    window._update_material_source()
    assert window.viewport._detail_atlas.shape == (DETAIL_CELL, DETAIL_CELL, 4)
    values = window._vertex_materials(sites.centres)
    assert values.shape == (4, 4)
    assert np.allclose(values[:, 2:], [[0, 2], [-1, 0], [-1, 0], [-1, 0]])  # confident metal only
