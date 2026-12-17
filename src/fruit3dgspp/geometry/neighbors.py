"""Sparse radius-limited kNN graph on Gaussian centres (no dense N x N).

Local spacing s_i is the median distance from centre i to its k nearest
other centres; an edge (i, j) from the kNN lists is kept when
    d_ij <= radius_factor * sqrt(s_i * s_j),
so the admissible link length follows the local sampling density and sparse
regions do not get long-range links. Spacings are floored at a small
fraction of the global median spacing so duplicate centres (d = 0) do not
produce zero scales.
"""

import numpy as np


def knn(points, k):
    """k nearest OTHER points of every point.

    Args:
        points: [N, 3] float.
        k: neighbours per point (< N).

    Returns:
        (dist [N, k], idx [N, k]); the query point itself is removed even when
        other points share its position.
    """
    from scipy.spatial import cKDTree
    points = np.asarray(points, dtype=np.float64)
    N = points.shape[0]
    if N < 2:
        return np.zeros((N, 0)), np.zeros((N, 0), dtype=np.int64)
    k = int(min(k, N - 1))
    tree = cKDTree(points)
    dist, idx = tree.query(points, k=k + 1)
    # drop the self match: it is the entry equal to the row index (it may not be
    # in column 0 when duplicates exist)
    self_hit = idx == np.arange(N)[:, None]
    has_self = self_hit.any(axis=1)
    keep = ~self_hit
    # rows where self was not returned (k+1 duplicates): drop the last column instead
    keep[~has_self, -1] = False
    dist = dist[keep].reshape(N, k)
    idx = idx[keep].reshape(N, k)
    return dist, idx


def local_spacing(dist, floor_fraction=1e-3):
    """Median kNN distance per point, floored at floor_fraction x global median."""
    if dist.shape[1] == 0:
        return np.zeros(dist.shape[0])
    s = np.median(dist, axis=1)
    pos = s[s > 0]
    floor = floor_fraction * (np.median(pos) if pos.size else 1.0)
    return np.maximum(s, floor)


def radius_knn_edges(points, k, radius_factor, mutual=False):
    """Undirected sparse edge list.

    Args:
        points: [N, 3] Gaussian centres.
        k: neighbours per node.
        radius_factor: edge kept if d <= radius_factor * sqrt(s_i s_j).
        mutual: keep an edge only if each endpoint is among the other's k NN.

    Returns:
        dict with i [E], j [E] (i < j, each undirected edge once), d [E],
        spacing [N], k (effective).
    """
    dist, idx = knn(points, k)
    N, kk = idx.shape
    s = local_spacing(dist)
    rows = np.repeat(np.arange(N), kk)
    cols = idx.reshape(-1)
    d = dist.reshape(-1)
    ok = d <= radius_factor * np.sqrt(s[rows] * s[cols])
    rows, cols, d = rows[ok], cols[ok], d[ok]
    a, b = np.minimum(rows, cols), np.maximum(rows, cols)
    key = a.astype(np.int64) * N + b
    uniq, first, counts = np.unique(key, return_index=True, return_counts=True)
    if mutual:
        sel = counts >= 2   # the pair was found from both endpoints
        uniq, first = uniq[sel], first[sel]
    return {"i": (uniq // N).astype(np.int64), "j": (uniq % N).astype(np.int64), "d": d[first],
            "spacing": s, "k": kk, "knn_idx": idx}
