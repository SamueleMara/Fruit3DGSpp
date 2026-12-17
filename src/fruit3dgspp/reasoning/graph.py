"""Edge affinities of the semantic graph (Stage F1).

    w_ij = w^x_ij * w^v_ij * w^c_ij * w^s_ij
    w^x = exp(-d_ij^2 / (2 sigma_ij^2)),           sigma_ij = sqrt(s_i s_j) (local spacing)
    w^v = exp(-(1 - cos(f^V_i, f^V_j)) / sigma_f)  raw DINO visual features
    w^c = exp(-||c_i - c_j||^2 / (2 sigma_c^2))    view-independent RGB (SH DC)
    w^s = exp(-(1 - |n_i . n_j|) / sigma_n)        unoriented PCA normals

A cue that is unavailable for an edge (invalid feature, unreliable normal)
contributes factor 1 for that edge -- it is disabled, never turned into a
false negative -- and the fraction of edges where each cue was active is
reported. All weights are finite, non-negative and symmetric (each
undirected edge is stored once).
"""

import numpy as np

AFFINITY_CUES = {
    "off": (),
    "geometry": ("x",),
    "geometry_visual": ("x", "v"),
    "geometry_visual_color": ("x", "v", "c"),
    "geometry_visual_color_surface": ("x", "v", "c", "s"),
}


def edge_affinities(edges, affinity, visual=None, visual_valid=None, color=None, normals=None,
                    normals_reliable=None, sigma_feature=0.1, sigma_color=0.1, sigma_normal=0.2,
                    visual_edge_cos=None):
    """Affinity of every edge of a radius_knn_edges graph.

    Args:
        edges: dict from fruit3dgspp.geometry.neighbors.radius_knn_edges.
        affinity: key of AFFINITY_CUES.
        visual: [N, D] normalised visual features (needed for "v").
        visual_valid: [N] bool.
        visual_edge_cos: optional precomputed [E] cosines of the edge endpoints
            (e.g. FieldView.edge_cos for a compressed field); replaces `visual`.
        color: [N, 3] view-independent RGB (needed for "c"); clipped to [0, 1].
        normals: [N, 3] unit normals, normals_reliable [N] bool (needed for "s").

    Returns:
        (w [E] float64, diagnostics dict with per-cue active fractions and
        weight statistics).
    """
    if affinity not in AFFINITY_CUES:
        raise ValueError("unknown affinity {!r}".format(affinity))
    cues = AFFINITY_CUES[affinity]
    i, j, d, s = edges["i"], edges["j"], edges["d"], edges["spacing"]
    E = len(i)
    w = np.ones(E)
    diag = {"affinity": affinity, "edges": int(E), "cue_active_fraction": {}}
    if "x" in cues:
        sig2 = s[i] * s[j]
        w *= np.exp(-(d ** 2) / (2.0 * sig2))
        diag["cue_active_fraction"]["x"] = 1.0
    if "v" in cues:
        if visual is None and visual_edge_cos is None:
            raise ValueError("affinity {} needs visual features".format(affinity))
        ok = visual_valid[i] & visual_valid[j]
        cos = np.zeros(E)
        if ok.any():
            if visual_edge_cos is not None:
                cos[ok] = np.asarray(visual_edge_cos)[ok]
            else:
                ii, jj = i[ok], j[ok]
                cos[ok] = np.einsum("ed,ed->e", visual[ii].astype(np.float64), visual[jj].astype(np.float64))
        wv = np.where(ok, np.exp(-(1.0 - np.clip(cos, -1, 1)) / sigma_feature), 1.0)
        w *= wv
        diag["cue_active_fraction"]["v"] = float(ok.mean()) if E else 0.0
    if "c" in cues:
        if color is None:
            raise ValueError("affinity {} needs colours".format(affinity))
        c = np.clip(color, 0.0, 1.0)
        w *= np.exp(-np.sum((c[i] - c[j]) ** 2, axis=1) / (2.0 * sigma_color ** 2))
        diag["cue_active_fraction"]["c"] = 1.0
    if "s" in cues:
        if normals is None:
            raise ValueError("affinity {} needs normals".format(affinity))
        ok = normals_reliable[i] & normals_reliable[j]
        dot = np.abs(np.einsum("ed,ed->e", normals[i], normals[j]))
        w *= np.where(ok, np.exp(-(1.0 - np.clip(dot, 0, 1)) / sigma_normal), 1.0)
        diag["cue_active_fraction"]["s"] = float(ok.mean()) if E else 0.0
    if not np.all(np.isfinite(w)) or (w < 0).any():
        raise FloatingPointError("non-finite or negative affinities")
    if E:
        diag["weight_quantiles"] = np.quantile(w, [0.0, 0.1, 0.5, 0.9, 1.0]).tolist()
    return w, diag


def laplacian(n, i, j, w):
    """Sparse graph Laplacian L = D - W (CSR) of an undirected edge list.

    Each undirected edge (i, j) given once contributes w to W[i,j] and W[j,i].
    """
    import scipy.sparse as sp
    W = sp.coo_matrix((np.concatenate([w, w]), (np.concatenate([i, j]), np.concatenate([j, i]))), shape=(n, n)).tocsr()
    deg = np.asarray(W.sum(axis=1)).reshape(-1)
    return (sp.diags(deg) - W).tocsr(), W
