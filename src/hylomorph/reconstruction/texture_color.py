"""Choosing photos per face and evening out their colours.

Three steps make a texture assembled from many photos look like one:

1. **Photo choice with a seam cost.** Every face has a quality score per
   photo (its projected area in pixels: close, frontal, sharp). Taking
   the best photo per face gives a patchwork; instead each face takes
   the photo minimising (lost quality) + (a penalty per neighbouring face
   using another photo), solved by iterated conditional modes over each
   face's few best photos. Patches get larger, seams fewer.

2. **Global colour adjustment.** Photos differ in exposure and white
   balance. Where a face is seen by several photos, their colours should
   agree; one gain per photo and channel is fitted to all those
   agreements at once (robust least squares in log space, outliers such
   as passers-by or moving shadows down-weighted).

3. **Local seam levelling.** What is left at a seam (lighting that
   changed between shots, vignetting) is removed with a smooth additive
   correction per vertex and photo: the two sides of every seam vertex
   are made equal, while the correction varies as little as possible
   inside each patch (Waechter, Moehrle & Goesele 2014, "Let There Be
   Color!"). The correction is then interpolated over each photo.

Colours are sampled on small versions of the photos (each pixel there
averages several photo pixels), which keeps it fast and noise-free.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

TOP_CANDIDATES = 6
SEAM_PENALTY = 0.35  # per differing neighbour, in units of "whole best score"
ICM_ITERATIONS = 40
SAMPLE_SCALE = 0.25
LOCAL_SMOOTHNESS = 0.08  # weight of "no change inside a patch" vs seam agreement
MIN_LEVEL, MAX_LEVEL = 6.0, 249.0  # usable (not black / saturated) colour values


# ------------------------------------------------------------ 1. photo choice


def top_candidates(scores: np.ndarray, k: int = TOP_CANDIDATES) -> tuple[np.ndarray, np.ndarray]:
    """(m, k) photo indices (best first, -1 = none) and their scores."""
    k = min(k, scores.shape[1])
    idx = np.argpartition(-scores, k - 1, axis=1)[:, :k]
    top = np.take_along_axis(scores, idx, axis=1)
    order = np.argsort(-top, axis=1)
    idx = np.take_along_axis(idx, order, axis=1)
    top = np.take_along_axis(top, order, axis=1)
    idx = np.where(top > 0, idx, -1)
    return idx.astype(np.int32), top


def choose_photos(
    candidates: np.ndarray,
    cand_scores: np.ndarray,
    neighbours: np.ndarray,
    penalty: float = SEAM_PENALTY,
) -> np.ndarray:
    """Per-face photo label minimising quality loss + seam penalty (ICM)."""
    m = candidates.shape[0]
    best = np.maximum(cand_scores[:, :1], 1e-12)
    data = np.where(candidates >= 0, 1.0 - cand_scores / best, np.inf)  # 0 for the best photo
    labels = candidates[:, 0].copy()
    has_nb = neighbours >= 0
    nb = np.maximum(neighbours, 0)
    rows = np.arange(m)
    rng = np.random.default_rng(0)
    quiet = 0
    for _ in range(ICM_ITERATIONS):
        nb_labels = np.where(has_nb, labels[nb], -2)  # (m, 3)
        # Seam cost of each candidate: neighbours (that are textured) with another photo.
        differ = (nb_labels[:, None, :] != candidates[:, :, None]) & (nb_labels[:, None, :] >= 0)
        cost = data + penalty * differ.sum(axis=2)
        new = candidates[rows, np.argmin(cost, axis=1)]
        # Update a random half at a time: updating every face at once
        # makes neighbours swap photos back and forth forever.
        update = rng.random(m) < 0.5
        changed = int(((new != labels) & update).sum())
        labels = np.where(update, new, labels)
        quiet = quiet + 1 if changed < max(m // 5000, 1) else 0
        if quiet >= 3:
            break
    return labels


# ------------------------------------------------------------ colour sampling


def sample(image: np.ndarray, uv: np.ndarray) -> np.ndarray:
    """Bilinear RGB at pixel positions `uv` (n, 2) of `image` (h, w, 3);
    positions outside get NaN."""
    h, w = image.shape[:2]
    x, y = uv[:, 0] - 0.5, uv[:, 1] - 0.5
    ok = (x >= 0) & (y >= 0) & (x <= w - 1) & (y <= h - 1)
    x0 = np.clip(np.floor(x).astype(np.int64), 0, w - 2)
    y0 = np.clip(np.floor(y).astype(np.int64), 0, h - 2)
    fx, fy = (x - x0)[:, None], (y - y0)[:, None]
    img = image.astype(np.float32)
    out = (
        img[y0, x0] * (1 - fx) * (1 - fy)
        + img[y0, x0 + 1] * fx * (1 - fy)
        + img[y0 + 1, x0] * (1 - fx) * fy
        + img[y0 + 1, x0 + 1] * fx * fy
    )
    out[~ok] = np.nan
    return out


# ------------------------------------------------------------ 2. global gains


def global_gains(
    labels: np.ndarray,
    candidates: np.ndarray,
    face_colour: Callable[[int, np.ndarray], np.ndarray],
    n_views: int,
    report: Callable[[str], None] | None = None,
) -> np.ndarray:
    """(n_views, 3) multiplicative gains making overlapping photos agree.

    `face_colour(view, faces)` returns the (len(faces), 3) colour of those
    faces in that photo (NaN where unknown)."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.linalg import lsqr

    # Colours of every face in each of its candidate photos.
    m, k = candidates.shape
    colours = np.full((m, k, 3), np.nan, dtype=np.float32)
    for j in range(n_views):
        rows, cols = np.nonzero(candidates == j)
        if len(rows):
            colours[rows, cols] = face_colour(j, rows)
    usable = np.all((colours > MIN_LEVEL) & (colours < MAX_LEVEL), axis=2)
    logc = np.log(np.where(usable[..., None], colours, 1.0))

    # Pair every usable candidate with the face's chosen photo.
    chosen_col = np.argmax(candidates == labels[:, None], axis=1)
    has_chosen = (labels >= 0) & usable[np.arange(m), chosen_col]
    pair_f, pair_c = np.nonzero(
        usable & has_chosen[:, None] & (candidates != labels[:, None]) & (candidates >= 0)
    )
    if len(pair_f) == 0:
        return np.ones((n_views, 3))
    a = labels[pair_f]
    b = candidates[pair_f, pair_c]
    # g_a - g_b = log c_b - log c_a  (so that c_a * e^g_a == c_b * e^g_b)
    target = logc[pair_f, pair_c] - logc[pair_f, chosen_col[pair_f]]  # (p, 3)
    n_pairs = len(pair_f)
    reg = 0.05 * np.sqrt(n_pairs / max(n_views, 1))
    gains = np.zeros((n_views, 3))
    weights = np.ones((n_pairs, 3))
    for _ in range(4):  # IRLS with a Huber weight: occlusions, moving shadows
        for ch in range(3):
            w = weights[:, ch]
            rows = np.r_[np.arange(n_pairs), np.arange(n_pairs), n_pairs + np.arange(n_views)]
            cols = np.r_[a, b, np.arange(n_views)]
            vals = np.r_[w, -w, np.full(n_views, reg)]
            matrix = coo_matrix((vals, (rows, cols)), shape=(n_pairs + n_views, n_views)).tocsr()
            rhs = np.r_[w * target[:, ch], np.zeros(n_views)]
            gains[:, ch] = lsqr(matrix, rhs, atol=1e-8, btol=1e-8)[0]
        residual = np.abs(gains[a] - gains[b] - target)
        weights = np.where(residual < 0.08, 1.0, 0.08 / np.maximum(residual, 1e-9))
    gains -= np.median(gains[np.unique(labels[labels >= 0])], axis=0)  # keep overall brightness
    if report is not None:
        spread = np.exp(np.percentile(gains.mean(axis=1), [5, 95]))
        report(
            f"Colour adjustment: photo brightness evened out (gains {spread[0]:.2f}–{spread[1]:.2f}×)"
        )
    return np.exp(np.clip(gains, -1.0, 1.0))


# ------------------------------------------------------------ 3. seam levelling


def seam_corrections(
    faces: np.ndarray,
    labels: np.ndarray,
    vertex_colour: Callable[[int, np.ndarray], np.ndarray],
    report: Callable[[str], None] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Additive per-(vertex, photo) colour corrections that close seams.

    Returns (vertex ids, photo ids, corrections (n, 3)) for every
    (vertex, photo) pair used by a textured face. `vertex_colour(view,
    vertices)` gives those vertices' colour in that photo (gains applied)."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.linalg import lsqr

    textured = labels >= 0
    f_idx = np.nonzero(textured)[0]
    v = faces[f_idx].reshape(-1)
    lab = np.repeat(labels[f_idx], 3)
    keys = v.astype(np.int64) * (int(labels.max()) + 2) + lab
    uniq, inverse = np.unique(keys, return_inverse=True)
    pair_vertex = (uniq // (int(labels.max()) + 2)).astype(np.int64)
    pair_label = (uniq % (int(labels.max()) + 2)).astype(np.int64)
    n = len(uniq)

    colours = np.full((n, 3), np.nan, dtype=np.float32)
    for j in np.unique(pair_label):
        sel = np.nonzero(pair_label == j)[0]
        colours[sel] = vertex_colour(int(j), pair_vertex[sel])

    # Seam equations: pairs sharing a vertex must match.
    order = np.argsort(pair_vertex, kind="stable")
    same_vertex = pair_vertex[order][1:] == pair_vertex[order][:-1]
    s1, s2 = order[:-1][same_vertex], order[1:][same_vertex]
    ok = ~(np.isnan(colours[s1]).any(axis=1) | np.isnan(colours[s2]).any(axis=1))
    s1, s2 = s1[ok], s2[ok]

    # Smoothness: along each edge of a face, within its photo.
    corner = inverse.reshape(-1, 3)
    e1 = np.r_[corner[:, 0], corner[:, 1], corner[:, 2]]
    e2 = np.r_[corner[:, 1], corner[:, 2], corner[:, 0]]
    edges = np.unique(np.sort(np.c_[e1, e2], axis=1), axis=0)

    n_seam, n_edge = len(s1), len(edges)
    if report is not None:
        report(f"Levelling {n_seam:,} seam points across {len(np.unique(pair_label)):,} photos…")
    if n_seam == 0:
        return pair_vertex, pair_label, np.zeros((n, 3))
    w = LOCAL_SMOOTHNESS
    rows = np.r_[
        np.repeat(np.arange(n_seam), 2),
        n_seam + np.repeat(np.arange(n_edge), 2),
        n_seam + n_edge + np.arange(n),
    ]
    cols = np.r_[np.c_[s1, s2].ravel(), edges.ravel(), np.arange(n)]
    vals = np.r_[np.tile([1.0, -1.0], n_seam), np.tile([w, -w], n_edge), np.full(n, 1e-3)]
    matrix = coo_matrix((vals, (rows, cols)), shape=(n_seam + n_edge + n, n)).tocsr()
    corrections = np.zeros((n, 3))
    for ch in range(3):
        rhs = np.r_[colours[s2, ch] - colours[s1, ch], np.zeros(n_edge + n)]
        corrections[:, ch] = lsqr(matrix, rhs, atol=1e-6, btol=1e-6, iter_lim=4000)[0]
    return pair_vertex, pair_label, corrections


def correction_image(
    points: np.ndarray, values: np.ndarray, width: int, height: int, step: int = 6
) -> np.ndarray:
    """Interpolate corrections known at pixel `points` over a (height,
    width) image: linear inside their hull, nearest outside; computed on a
    coarse grid and scaled up (the field is smooth)."""
    from scipy.interpolate import LinearNDInterpolator, NearestNDInterpolator
    from scipy.ndimage import zoom

    gw, gh = max(width // step, 2), max(height // step, 2)
    gx, gy = np.meshgrid((np.arange(gw) + 0.5) * width / gw, (np.arange(gh) + 0.5) * height / gh)
    grid = np.c_[gx.ravel(), gy.ravel()]
    if len(points) >= 4:
        try:
            coarse = LinearNDInterpolator(points, values)(grid)
        except Exception:  # noqa: BLE001 — degenerate (collinear) points
            coarse = np.full((len(grid), values.shape[1]), np.nan)
    else:
        coarse = np.full((len(grid), values.shape[1]), np.nan)
    missing = np.isnan(coarse).any(axis=1)
    if missing.any():
        coarse[missing] = NearestNDInterpolator(points, values)(grid[missing])
    coarse = coarse.reshape(gh, gw, -1).astype(np.float32)
    fine = zoom(coarse, (height / gh, width / gw, 1), order=1)[:height, :width]
    if fine.shape[:2] != (height, width):  # rounding: pad with the edge
        fine = np.pad(
            fine, ((0, height - fine.shape[0]), (0, width - fine.shape[1]), (0, 0)), mode="edge"
        )
    return fine
