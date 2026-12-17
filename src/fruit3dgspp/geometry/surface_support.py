"""Observed-surface normals from local PCA of Gaussian centres.

For each centre, the covariance of its k nearest neighbours (including
itself) has eigenvalues l1 >= l2 >= l3; the normal is the eigenvector of l3
(unoriented). Planarity (l2 - l3) / l1 measures how surface-like the
neighbourhood is; normals are flagged reliable only above a threshold.
Covariance eigenvectors of individual Gaussians are NOT used (they are a
proxy, not an observed surface). Without measured depth this is the only
normal estimate; it says nothing about unobserved surfaces.
"""

import numpy as np


def pca_normals(points, knn_idx, min_planarity):
    """Unoriented normals, planarity and reliability.

    Args:
        points: [N, 3].
        knn_idx: [N, k] neighbour indices (fruit3dgspp.geometry.neighbors.knn).
        min_planarity: reliability threshold on (l2 - l3) / l1.

    Returns:
        (normals [N, 3] unit, planarity [N], reliable [N] bool). Points with
        fewer than 3 neighbours are unreliable.
    """
    points = np.asarray(points, dtype=np.float64)
    N, k = knn_idx.shape
    normals = np.zeros((N, 3))
    planarity = np.zeros(N)
    if k < 2:
        return normals, planarity, np.zeros(N, dtype=bool)
    nb = np.concatenate([np.arange(N)[:, None], knn_idx], axis=1)
    chunk = 200000
    for s in range(0, N, chunk):
        P = points[nb[s:s + chunk]]                      # [n, k+1, 3]
        P = P - P.mean(axis=1, keepdims=True)
        cov = np.einsum("nki,nkj->nij", P, P) / P.shape[1]
        w, v = np.linalg.eigh(cov)                       # ascending eigenvalues
        normals[s:s + chunk] = v[:, :, 0]
        l1 = w[:, 2]
        planarity[s:s + chunk] = np.where(l1 > 0, (w[:, 1] - w[:, 0]) / np.maximum(l1, 1e-300), 0.0)
    reliable = planarity >= min_planarity
    return normals, planarity, reliable


def covariance_normals(covariance, flatness_max=0.3):
    """Proxy normals from the Gaussians' own covariances (optional proxy).

    The normal of a flat Gaussian is its smallest principal axis; it is
    trusted only when the Gaussian is clearly flat:
        flatness = sqrt(l_min / l_mid) <= flatness_max.
    This describes the Gaussian's shape, not an observed surface; it is used
    only where the PCA surface normal is unreliable and is flagged as proxy.

    Args:
        covariance: [N, 3, 3] world covariances.

    Returns:
        (normals [N, 3] unit, reliable [N] bool, flatness [N]).
    """
    C = np.asarray(covariance, dtype=np.float64)
    N = C.shape[0]
    normals = np.zeros((N, 3))
    flat = np.ones(N)
    for s in range(0, N, 200000):
        w, v = np.linalg.eigh(C[s:s + 200000])
        normals[s:s + 200000] = v[:, :, 0]
        flat[s:s + 200000] = np.sqrt(np.clip(w[:, 0], 0, None) / np.maximum(w[:, 1], 1e-300))
    return normals, flat <= flatness_max, flat


def combined_normals(pca_n, pca_reliable, cov_n=None, cov_reliable=None):
    """PCA normals where reliable, covariance proxy normals elsewhere (if given).

    Returns (normals [N, 3], reliable [N] bool, source [N] int8: 0 none, 1 PCA, 2 covariance proxy).
    """
    n = np.array(pca_n, dtype=np.float64, copy=True)
    rel = np.array(pca_reliable, dtype=bool, copy=True)
    src = np.where(rel, 1, 0).astype(np.int8)
    if cov_n is not None:
        use = ~rel & cov_reliable
        n[use] = cov_n[use]
        rel |= use
        src[use] = 2
    return n, rel, src
