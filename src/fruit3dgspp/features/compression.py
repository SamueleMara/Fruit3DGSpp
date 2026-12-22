"""Optional PCA compression of a lifted feature field (Stage C3).

"none" is the reference. "pca" stores, per feature space separately,
    z_i = (f_i - m) B,   B [D, d] orthonormal columns, m [D] mean,
fitted on a seeded random subset of the VALID Gaussians (provenance recorded).

A centred latent cannot be compared with a raw text vector. The exact cosine
between the DECODED feature g_i = m + B z_i and a text vector t is computed in
latent space, without decoding [N, D]:

    <g_i, t>   = <m, t> + z_i . (B^T t)
    ||g_i||^2  = ||m||^2 + 2 z_i . (B^T m) + ||z_i||^2          (B^T B = I)
    cos(g_i, t) = <g_i, t> / (||g_i|| ||t||)

latent_cosine implements this; tests compare it with explicit decoding.
Note the decoded g_i is not unit-norm: the cosine above is the cosine of
the decoded vector, which is what the uncompressed query computes on the
normalised f_i when d = D.
"""

import numpy as np

from fruit3dgspp.contracts import PCAModel


def fit_pca(features, valid, dim, space_id, max_samples=200000, seed=0):
    """Fit a centred PCA on valid rows.

    Args:
        features: [N, D] float (normalised rows; invalid rows ignored).
        valid: [N] bool.
        dim: number of components d (<= D and <= number of samples).
        space_id: feature-space id stored with the model.
        max_samples: rows sampled (without replacement, seeded) for the fit.
        seed: RNG seed.

    Returns:
        PCAModel.
    """
    idx = np.nonzero(valid)[0]
    if idx.size == 0:
        raise ValueError("no valid features to fit a PCA")
    rng = np.random.default_rng(seed)
    if idx.size > max_samples:
        idx = np.sort(rng.choice(idx, size=max_samples, replace=False))
    X = np.asarray(features[idx], dtype=np.float64)
    D = X.shape[1]
    if not 1 <= dim <= min(D, X.shape[0]):
        raise ValueError("PCA dim {} must be in [1, min(D={}, samples={})]".format(dim, D, X.shape[0]))
    mean = X.mean(axis=0)
    # eigen-decomposition of the D x D covariance (cheaper than an SVD of [n, D] for n >> D)
    C = (X - mean).T @ (X - mean) / X.shape[0]
    evals, evecs = np.linalg.eigh(C)
    order = np.argsort(evals)[::-1]
    evals, evecs = np.clip(evals[order], 0, None), evecs[:, order]
    return PCAModel(space_id=space_id, mean=mean.astype(np.float32), basis=evecs[:, :dim].astype(np.float32),
                    explained_variance_ratio=(evals[:dim] / max(evals.sum(), 1e-30)).astype(np.float32),
                    provenance={"fit_rows": int(idx.size), "valid_rows": int(valid.sum()), "seed": int(seed),
                                "max_samples": int(max_samples), "dim": int(dim), "total_dim": int(D)})


def encode(model, features, valid, chunk=262144):
    """Latents [N, d] float32 (zero rows where invalid)."""
    N = features.shape[0]
    Z = np.zeros((N, model.basis.shape[1]), dtype=np.float32)
    idx = np.nonzero(valid)[0]
    for s in range(0, idx.size, chunk):
        r = idx[s:s + chunk]
        Z[r] = (np.asarray(features[r], dtype=np.float32) - model.mean) @ model.basis
    return Z


def decode(model, latents):
    """Decoded features m + B z ([n, D] float32; not re-normalised)."""
    return model.mean[None] + np.asarray(latents, dtype=np.float32) @ model.basis.T


def latent_cosine(model, latents, text_vectors):
    """Exact cos(decode(z_i), t_c) for every row and text vector ([n, C] float64)."""
    Z = np.asarray(latents, dtype=np.float64)
    T = np.asarray(text_vectors, dtype=np.float64)
    m = model.mean.astype(np.float64)
    B = model.basis.astype(np.float64)
    dot = (m @ T.T)[None, :] + Z @ (B.T @ T.T)                       # [n, C]
    n2 = float(m @ m) + 2.0 * Z @ (B.T @ m) + np.einsum("nd,nd->n", Z, Z)
    gnorm = np.sqrt(np.maximum(n2, 1e-30))
    return dot / (gnorm[:, None] * np.linalg.norm(T, axis=1)[None, :])


def compression_quality(model, features, valid, latents, sample=100000, seed=0):
    """Reconstruction quality and memory of a compressed field.

    Returns dict: mean / 5th-percentile cosine between f_i and decode(z_i) on a
    seeded sample of valid rows, explained variance, bytes of the
    uncompressed float32 field vs latents float32 + model.
    """
    idx = np.nonzero(valid)[0]
    rng = np.random.default_rng(seed)
    if idx.size > sample:
        idx = np.sort(rng.choice(idx, size=sample, replace=False))   # sorted: sequential reads of a memory map
    f = np.asarray(features[idx], dtype=np.float64)
    g = decode(model, latents[idx]).astype(np.float64)
    cos = np.einsum("nd,nd->n", f, g) / np.maximum(np.linalg.norm(f, axis=1) * np.linalg.norm(g, axis=1), 1e-30)
    N, D = features.shape
    d = model.basis.shape[1]
    return {"dim": int(d), "evaluated_rows": int(idx.size), "sample_seed": int(seed),
            "mean_cos_reconstruction": float(cos.mean()) if cos.size else None,
            "p05_cos_reconstruction": float(np.percentile(cos, 5)) if cos.size else None,
            "cos_reconstruction_quantiles": {"p01": float(np.percentile(cos, 1)), "p05": float(np.percentile(cos, 5)),
                                             "p25": float(np.percentile(cos, 25)), "p50": float(np.percentile(cos, 50))}
            if cos.size else None,
            "explained_variance": float(model.explained_variance_ratio.sum()),
            "bytes_uncompressed_float32": int(N * D * 4), "bytes_latents_float32": int(N * d * 4),
            "bytes_model": int((D + D * d) * 4)}


def latent_pair_cosine(model, Zi, Zj):
    """Exact cos(decode(z_i), decode(z_j)) for paired rows ([E]).

    <g_i, g_j> = ||m||^2 + (z_i + z_j) . (B^T m) + z_i . z_j  (B^T B = I).
    """
    Zi = np.asarray(Zi, dtype=np.float64)
    Zj = np.asarray(Zj, dtype=np.float64)
    m = model.mean.astype(np.float64)
    bm = model.basis.astype(np.float64).T @ m
    mm = float(m @ m)
    dot = mm + (Zi + Zj) @ bm + np.einsum("nd,nd->n", Zi, Zj)
    ni = np.sqrt(np.maximum(mm + 2 * Zi @ bm + np.einsum("nd,nd->n", Zi, Zi), 1e-30))
    nj = np.sqrt(np.maximum(mm + 2 * Zj @ bm + np.einsum("nd,nd->n", Zj, Zj), 1e-30))
    return dot / (ni * nj)
