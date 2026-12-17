"""Instance affinity graph (Stage G2), separate from the semantic graph.

Built on the candidate (and, for region growing, growth-eligible) Gaussians
only, with stronger boundary sensitivity than the semantic graph:

    w_ij = w^x_ij * w^v_ij * w^c_ij * w^k_ij
    w^x = exp(-d_ij^2 / (2 s_i s_j))                    locally normalised distance
    w^v = exp(-(1 - cos(f^V_i, f^V_j)) / sigma_f)        raw DINO similarity
    w^c = exp(-||c_i - c_j||^2 / (2 sigma_c^2))          view-independent RGB
    w^k = exp(-max(0, -kappa_ij) / sigma_k)              concavity (contact boundary)

Concavity uses observed-surface normals oriented to face the cameras:
    kappa_ij = (n_j - n_i) . (x_j - x_i) / ||x_j - x_i||
On a convex surface (a fruit) kappa >= 0; across the crease where two convex
bodies touch, seen from outside, kappa < 0 (the normals turn towards each
other). Flat or curved CONTINUOUS surfaces are therefore not cut just
because normals differ; only concave turns are penalised. Missing cues
(invalid feature, unreliable normal) give factor 1 and are reported.
Semantic relevance only selects the nodes; it is not an identity cue.

Normal orientation: each PCA normal is flipped to face the camera that
observed the Gaussian with the largest lift support (that camera sees the
front of the surface); without that record the nearest camera centre is
used and counted as a fallback. Normals nearly perpendicular to the viewing
direction (|cos| < orientation_min) are marked unreliable.
"""

import numpy as np


def orient_normals(points, normals, camera_centers, view_index=None, orientation_min=0.1):
    """Orient unoriented normals towards the camera that observed each Gaussian.

    Args:
        points: [N, 3]; normals: [N, 3] unit; camera_centers: [V, 3].
        view_index: optional [N] int, camera (row of camera_centers) with the
            largest lift support for each Gaussian (-1 = none). Without it, or
            where it is -1, the nearest camera centre is used (fallback).

    Returns:
        (oriented normals [N, 3], unambiguous [N] bool, method counts dict).
    """
    from scipy.spatial import cKDTree
    points = np.asarray(points, dtype=np.float64)
    C = np.asarray(camera_centers, dtype=np.float64)
    target = cKDTree(C).query(points)[1]
    used_view = np.zeros(len(points), dtype=bool)
    if view_index is not None:
        vi = np.asarray(view_index)
        used_view = vi >= 0
        target = np.where(used_view, vi, target)
    v = C[target] - points
    v /= np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-12)
    out = np.array(normals, dtype=np.float64, copy=True)
    dot = np.einsum("nd,nd->n", out, v)
    out *= np.where(dot < 0, -1.0, 1.0)[:, None]
    return out, np.abs(dot) >= orientation_min, {"best_observing_view": int(used_view.sum()),
                                                  "nearest_camera_fallback": int((~used_view).sum())}


def concavity(points, oriented_normals, i, j):
    """kappa_ij = (n_j - n_i) . (x_j - x_i) / ||x_j - x_i|| for every edge ([E])."""
    dx = points[j] - points[i]
    d = np.linalg.norm(dx, axis=1)
    k = np.einsum("ed,ed->e", oriented_normals[j] - oriented_normals[i], dx)
    return np.where(d > 0, k / np.maximum(d, 1e-30), 0.0)


def instance_affinities(edges, nodes, points, visual, visual_valid, color, oriented_normals, normals_reliable,
                        sigma_feature, sigma_color, sigma_concavity, use_concavity=True):
    """Affinities of the instance graph restricted to `nodes`.

    Args:
        edges: radius_knn_edges dict (i < j, d, spacing) built on all Gaussians.
        nodes: [N] bool, Gaussians taking part (both endpoints required).
        visual / visual_valid: raw DINO field (None disables the cue).
        color: [N, 3]; oriented_normals [N, 3]; normals_reliable [N] bool.

    Returns:
        dict with i, j, w (float64 [E']), kappa [E'] (NaN where normals
        unreliable), and diagnostics.
    """
    keep = nodes[edges["i"]] & nodes[edges["j"]]
    i, j, d = edges["i"][keep], edges["j"][keep], edges["d"][keep]
    s = edges["spacing"]
    E = len(i)
    w = np.exp(-(d ** 2) / (2.0 * s[i] * s[j]))
    diag = {"edges": int(E), "cue_active_fraction": {"x": 1.0}}
    if visual is not None:
        ok = visual_valid[i] & visual_valid[j]
        cos = np.zeros(E)
        if ok.any():
            cos[ok] = np.einsum("ed,ed->e", visual[i[ok]].astype(np.float64), visual[j[ok]].astype(np.float64))
        w *= np.where(ok, np.exp(-(1.0 - np.clip(cos, -1, 1)) / sigma_feature), 1.0)
        diag["cue_active_fraction"]["v"] = float(ok.mean()) if E else 0.0
    if color is not None:
        c = np.clip(color, 0, 1)
        w *= np.exp(-np.sum((c[i] - c[j]) ** 2, axis=1) / (2.0 * sigma_color ** 2))
        diag["cue_active_fraction"]["c"] = 1.0
    kappa = np.full(E, np.nan)
    if use_concavity and oriented_normals is not None:
        ok = normals_reliable[i] & normals_reliable[j]
        kappa[ok] = concavity(points, oriented_normals, i[ok], j[ok])
        w *= np.where(ok, np.exp(-np.maximum(0.0, -np.nan_to_num(kappa)) / sigma_concavity), 1.0)
        diag["cue_active_fraction"]["k"] = float(ok.mean()) if E else 0.0
        if ok.any():
            diag["concave_edge_fraction"] = float((kappa[ok] < 0).mean())
    if not np.all(np.isfinite(w)) or (w < 0).any():
        raise FloatingPointError("non-finite or negative instance affinities")
    if E:
        diag["weight_quantiles"] = np.quantile(w, [0.0, 0.1, 0.5, 0.9, 1.0]).tolist()
    return {"i": i, "j": j, "w": w, "kappa": kappa, "diagnostics": diag}
