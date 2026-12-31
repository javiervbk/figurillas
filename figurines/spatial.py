"""Module 6: mutual nearest neighbor correspondences and their spatial consistency."""
import numpy as np

from .config import MAX_ROTATION, MIN_SIMILARITY, RANSAC_SAMPLES, RESIDUAL, SCALE_RANGE


def quantize(descriptors):
    """Rounding to 8 bits with one scale per descriptor, as in the evaluation of E5."""
    if not len(descriptors):
        return descriptors
    scale = np.abs(descriptors).max(axis=1, keepdims=True) / 127.0
    return np.round(descriptors / scale).astype(np.int8).astype(np.float32) * scale


def mutual_correspondences(query, result, grid):
    """Eq. (4). `query` and `result` are (descriptors, selected) pairs; returns the centers of
    the corresponding patches, in [0, 1]^2."""
    (pq, mq), (pr, mr) = query, result
    iq, ir = np.flatnonzero(mq), np.flatnonzero(mr)
    empty = np.zeros((0, 2)), np.zeros((0, 2))
    if len(iq) < 4 or len(ir) < 4:
        return empty
    s = pq[iq] @ pr[ir].T
    best_r, best_q = s.argmax(axis=1), s.argmax(axis=0)
    i = np.arange(len(iq))
    keep = (best_q[best_r] == i) & (s[i, best_r] >= MIN_SIMILARITY)
    if not keep.any():
        return empty
    a, b = iq[i[keep]], ir[best_r[keep]]
    center = lambda p: np.stack([(p % grid + 0.5) / grid, (p // grid + 0.5) / grid], axis=1)
    return center(a), center(b)


def fit_similarity(a, b, rng, grid=37):
    """RANSAC for the similarity transformation zeta -> alpha zeta + beta.

    Returns (inliers, n, mask, scale, rotation in degrees). With fewer than 4 correspondences,
    or without an admissible hypothesis, the number of inliers is 0."""
    n = len(a)
    if n < 4:
        return 0, n, None, np.nan, np.nan
    u, v = a[:, 0] + 1j * a[:, 1], b[:, 0] + 1j * b[:, 1]
    i, j = rng.integers(0, n, RANSAC_SAMPLES), rng.integers(0, n, RANSAC_SAMPLES)
    d = u[j] - u[i]
    valid = (i != j) & (np.abs(d) > 1.0 / grid)
    alpha = np.where(valid, (v[j] - v[i]) / np.where(valid, d, 1), 0)
    scale, rotation = np.abs(alpha), np.degrees(np.abs(np.angle(alpha)))
    valid &= (scale >= SCALE_RANGE[0]) & (scale <= SCALE_RANGE[1]) & (rotation <= MAX_ROTATION)
    if not valid.any():
        return 0, n, None, np.nan, np.nan
    beta = v[i] - alpha * u[i]
    residual = np.abs(alpha[:, None] * u[None] + beta[:, None] - v[None])
    residual[~valid] = np.inf
    inlier = residual <= RESIDUAL
    best = int(inlier.sum(axis=1).argmax())
    k = int(inlier[best].sum())
    if k == 0:
        return 0, n, None, np.nan, np.nan
    return k, n, inlier[best], float(scale[best]), float(np.degrees(np.angle(alpha[best])))


def fraction(inliers, n):
    """Eq. (5)."""
    return inliers / n if n >= 4 else 0.0
