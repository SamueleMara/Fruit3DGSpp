"""Mask-free instance baselines on candidate foreground Gaussians (Stage G1).

Candidates are Gaussians whose refined relevance is >= a global threshold.
Methods (no fruit radius, fruit count or manual seed anywhere):
  * connected_components -- components of the semantic graph restricted to
    candidate-candidate edges;
  * hdbscan_spatial -- HDBSCAN on centres divided by the median local spacing;
  * hdbscan_joint -- HDBSCAN on [centres / median spacing, weight * PCA_d(raw
    visual features)], PCA fitted on the candidates' valid features (basis
    recorded).
`min_cluster_size` is a generic numerical minimum support (Gaussians),
documented in the configuration; smaller groups are noise (-1).

Labels are renumbered deterministically: instance 0 is the cluster holding
the smallest Gaussian id, and so on. Non-candidates and noise get -1.

Semantic similarity is a candidate cue only: these baselines do NOT separate
touching fruits with no spatial gap; the boundary-aware methods are in
fruit3dgspp.reasoning.fragments (G2-G3), region_growing (G4) and
contrastive (G5).

Provenance codes (per Gaussian, int8) used by all instance methods:
  PROVENANCE_NONE      0  not a candidate
  PROVENANCE_CLUSTER   1  label from the instance method itself (core / cluster)
  PROVENANCE_GROWN     2  assigned by competitive region growing
  PROVENANCE_NOISE     3  candidate left unassigned (noise / too small / contested)
  PROVENANCE_BOOTSTRAP 4  label changed by accepted contrastive bootstrapping
"""

import numpy as np

PROVENANCE_NONE, PROVENANCE_CLUSTER, PROVENANCE_GROWN, PROVENANCE_NOISE, PROVENANCE_BOOTSTRAP = 0, 1, 2, 3, 4


def base_provenance(labels, candidate):
    """Provenance of a plain clustering: CLUSTER where labelled, NOISE for
    unlabelled candidates, NONE elsewhere."""
    prov = np.full(len(labels), PROVENANCE_NONE, dtype=np.int8)
    prov[candidate] = PROVENANCE_NOISE
    prov[labels >= 0] = PROVENANCE_CLUSTER
    return prov


def drop_small(labels, min_size):
    """Labels of clusters smaller than min_size -> -1, then renumbered."""
    return renumber(_drop_small(np.asarray(labels), min_size))


def candidates_from_refined(refined, threshold):
    """[N] bool: refined relevance known and >= threshold."""
    r = np.asarray(refined, dtype=np.float64)
    return np.isfinite(r) & (r >= threshold)


def renumber(labels):
    """Deterministic instance ids (order of the first Gaussian of each cluster); -1 kept."""
    labels = np.asarray(labels)
    out = np.full(labels.shape, -1, dtype=np.int64)
    pos = np.nonzero(labels >= 0)[0]
    if pos.size == 0:
        return out
    uniq, first, inverse = np.unique(labels[pos], return_index=True, return_inverse=True)
    rank = np.empty(len(uniq), dtype=np.int64)
    rank[np.argsort(pos[first], kind="stable")] = np.arange(len(uniq))
    out[pos] = rank[inverse]
    return out


def _drop_small(labels, min_size):
    labels = labels.copy()
    ids, counts = np.unique(labels[labels >= 0], return_counts=True)
    for l, n in zip(ids, counts):
        if n < min_size:
            labels[labels == l] = -1
    return labels


def connected_component_instances(num_nodes, i, j, candidate, min_size):
    """Components of the graph restricted to candidate nodes."""
    import scipy.sparse as sp
    from scipy.sparse.csgraph import connected_components
    keep = candidate[i] & candidate[j]
    ii, jj = i[keep], j[keep]
    W = sp.coo_matrix((np.ones(len(ii)), (ii, jj)), shape=(num_nodes, num_nodes))
    _, comp = connected_components(W, directed=False)
    labels = np.where(candidate, comp, -1)
    return renumber(_drop_small(labels, min_size))


def _hdbscan(X, min_size):
    import hdbscan
    return hdbscan.HDBSCAN(min_cluster_size=int(min_size)).fit_predict(X)


def hdbscan_instances(means, spacing, candidate, min_size, visual=None, visual_valid=None, feature_dims=0,
                      feature_weight=1.0):
    """HDBSCAN on candidate centres (optionally joined with PCA'd visual features).

    Args:
        means: [N, 3]; spacing: [N] local spacing (distances are divided by its
            median over the candidates: a robust, GT-free scale).
        candidate: [N] bool.
        visual, visual_valid, feature_dims, feature_weight: joint mode when
            feature_dims > 0; candidates without a valid feature are noise.

    Returns:
        (labels [N], info dict with scale and PCA provenance).
    """
    idx = np.nonzero(candidate)[0]
    info = {"candidates": int(idx.size)}
    labels = np.full(len(means), -1, dtype=np.int64)
    if idx.size < max(2, min_size):
        info["status"] = "TOO_FEW_CANDIDATES"
        return labels, info
    scale = float(np.median(spacing[idx]))
    info["spatial_scale"] = scale
    X = means[idx] / scale
    if feature_dims > 0:
        ok = visual_valid[idx]
        idx, X = idx[ok], X[ok]
        Fv = visual[idx].astype(np.float64)
        mean = Fv.mean(axis=0)
        _, sv, vt = np.linalg.svd(Fv - mean, full_matrices=False)
        basis = vt[:feature_dims]
        Y = (Fv - mean) @ basis.T
        # put features on the same footing as the spatial units: unit RMS per component set
        Y = Y / max(np.sqrt((Y ** 2).sum(axis=1).mean()), 1e-12)
        X = np.concatenate([X, feature_weight * Y], axis=1)
        info.update(pca_dims=int(feature_dims), pca_explained=(sv[:feature_dims] ** 2 / (sv ** 2).sum()).tolist(),
                    pca_fit="candidate Gaussians with valid visual features", feature_weight=feature_weight)
    lab = _hdbscan(X, min_size)
    labels[idx] = lab
    info["status"] = "OK"
    return renumber(labels), info
