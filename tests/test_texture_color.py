import numpy as np

from hylomorph.reconstruction import texture_color as tc


def _strip(n=40):
    """A strip of 2n triangles over vertices 0..2n+1 (two rows)."""
    faces = []
    for i in range(n):
        a, b, c, d = i, i + 1, n + 1 + i, n + 2 + i
        faces += [[a, b, c], [b, d, c]]
    return np.array(faces)


def _neighbours(faces):
    from hylomorph.reconstruction.texturing import _face_neighbours

    return _face_neighbours(faces, int(faces.max()) + 1)


def test_seam_penalty_merges_scattered_choices():
    faces = _strip()
    m = len(faces)
    rng = np.random.default_rng(0)
    # Two photos almost equally good everywhere: best-per-face flickers.
    scores = np.c_[1.0 + rng.normal(0, 0.05, m), 1.0 + rng.normal(0, 0.05, m)]
    cand, cand_scores = tc.top_candidates(scores, 2)
    labels = tc.choose_photos(cand, cand_scores, _neighbours(faces))
    seams_before = np.sum(np.diff(cand[:, 0]) != 0)
    seams_after = np.sum(np.diff(labels) != 0)
    assert seams_after < seams_before / 3


def test_global_gains_recover_exposure_difference():
    faces = _strip()
    m = len(faces)
    true_colour = np.random.default_rng(1).uniform(60, 180, (m, 3))
    exposure = np.array([[1.0, 1.0, 1.0], [0.6, 0.7, 0.65]])  # photo 1 darker
    labels = np.where(np.arange(m) < m // 2, 0, 1)
    candidates = np.c_[labels, 1 - labels].astype(np.int32)

    def face_colour(j, rows):
        return (true_colour[rows] * exposure[j]).astype(np.float32)

    gains = tc.global_gains(labels, candidates, face_colour, 2)
    corrected = exposure * gains
    assert np.allclose(corrected[0] / corrected[1], 1.0, atol=0.02)


def test_seam_levelling_closes_the_seam():
    faces = _strip()
    m = len(faces)
    labels = np.where(np.arange(m) < m // 2, 0, 1)
    offset = {0: 0.0, 1: 30.0}  # photo 1 is 30 levels brighter

    def vertex_colour(j, ids):
        return np.full((len(ids), 3), 100.0 + offset[j], dtype=np.float32)

    vertex, label, corr = tc.seam_corrections(faces, labels, vertex_colour)
    seam = np.intersect1d(vertex[label == 0], vertex[label == 1])
    for v in seam:
        a = 100 + corr[(vertex == v) & (label == 0)][0, 0]
        b = 130 + corr[(vertex == v) & (label == 1)][0, 0]
        assert abs(a - b) < 1.0


def test_correction_image_interpolates_and_fills():
    points = np.array([[0, 0], [100, 0], [0, 100], [100, 100]], dtype=float)
    values = np.array([[0.0], [10.0], [0.0], [10.0]])
    img = tc.correction_image(points, values, 120, 110)
    assert img.shape == (110, 120, 1)
    assert abs(img[50, 50, 0] - 5.0) < 1.0
    assert not np.isnan(img).any()
