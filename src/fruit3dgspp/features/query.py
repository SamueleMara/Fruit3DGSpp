"""Direct 3D language querying of a lifted aligned field (Stage E).

Text enters only here: queries reuse the cached per-Gaussian field and never
recompute features or geometry.

For normalised Gaussian features f_i and category text vectors t_c (same
feature space, checked by space_id):
    r_ic = cos(f_i, t_c)
    P_i(c) = softmax_c(r_ic / tau)  over target labels + competitor labels
    margin_i = max_{c in target} r_ic - max_{c in competitors} r_ic
These are RELATIVE relevance scores (they depend on the competitor set and
tau), not calibrated probabilities. Gaussians without a valid lifted feature
stay "unknown"; nothing is forced into a category.

States (int8): UNKNOWN = -1 (no valid feature), AMBIGUOUS = 0,
FOREGROUND_SEED = 1, BACKGROUND_SEED = 2.
"""

import numpy as np

UNKNOWN, AMBIGUOUS, FOREGROUND_SEED, BACKGROUND_SEED = -1, 0, 1, 2


def check_same_space(field_space_id, text_space_id):
    """Raise ValueError unless the field and the text live in one feature space."""
    if field_space_id != text_space_id:
        raise ValueError("feature space mismatch: field '{}' vs text '{}'; raw visual features cannot be "
                         "compared with text embeddings".format(field_space_id, text_space_id))


def relevance_scores(features, valid, text_vectors, target_idx, competitor_idx, temperature, seed_margin,
                     chunk=262144, cos=None):
    """Per-Gaussian relevance of the target labels against competitors.

    Args:
        features: [N, D] normalised Gaussian features (rows of invalid ones ignored).
        valid: [N] bool.
        text_vectors: [C, D] normalised text embeddings.
        target_idx: indices (into C) of the target label(s) (equivalent prompts).
        competitor_idx: indices of competing labels (>= 1).
        temperature: softmax temperature tau (> 0).
        seed_margin: cosine margin defining foreground / background seeds.
        chunk: rows per matrix product (bounds memory).
        cos: optional precomputed [N, C] cosines (NaN invalid), e.g. the exact
            latent-space cosines of a PCA-compressed field; features is then unused.

    Returns:
        dict: cos [N, C] float32 (NaN for invalid), p_target [N] (NaN invalid),
        margin [N] (NaN invalid), state [N] int8.
    """
    target_idx = np.asarray(target_idx, dtype=np.int64)
    competitor_idx = np.asarray(competitor_idx, dtype=np.int64)
    if len(target_idx) == 0 or len(competitor_idx) == 0:
        raise ValueError("need at least one target and one competitor label")
    if np.intersect1d(target_idx, competitor_idx).size:
        raise ValueError("a label cannot be both target and competitor")
    if temperature <= 0:
        raise ValueError("temperature must be > 0")
    N, C = len(valid), text_vectors.shape[0]
    idx = np.nonzero(valid)[0]
    if cos is None:
        T = np.asarray(text_vectors, dtype=np.float32)
        cos = np.full((N, C), np.nan, dtype=np.float32)
        for s in range(0, len(idx), chunk):
            rows = idx[s:s + chunk]
            cos[rows] = np.asarray(features[rows], dtype=np.float32) @ T.T
    elif cos.shape != (N, C):
        raise ValueError("precomputed cosines have shape {}, expected {}".format(cos.shape, (N, C)))
    used = np.concatenate([target_idx, competitor_idx])
    p_target = np.full(N, np.nan)
    margin = np.full(N, np.nan)
    if len(idx):
        # stable softmax over the valid rows only
        logits = cos[idx][:, used].astype(np.float64) / temperature
        logits -= logits.max(axis=1, keepdims=True)
        e = np.exp(logits)
        p_target[idx] = (e[:, :len(target_idx)].sum(axis=1) / e.sum(axis=1))
        margin[idx] = cos[idx][:, target_idx].max(axis=1) - cos[idx][:, competitor_idx].max(axis=1)
    state = np.full(N, UNKNOWN, dtype=np.int8)
    state[valid] = AMBIGUOUS
    state[valid & (margin >= seed_margin)] = FOREGROUND_SEED
    state[valid & (margin <= -seed_margin)] = BACKGROUND_SEED
    return {"cos": cos, "p_target": p_target.astype(np.float32), "margin": margin.astype(np.float32),
            "state": state}


def fuse_scale_cosines(cos_list):
    """Mean over the VALID scales of per-scale [N, C] cosines (NaN = scale invalid).

    A Gaussian missing at a scale is averaged over its remaining scales (a
    missing scale is not zero relevance); NaN where no scale is valid.
    Returns ([N, C] float32, [N] number of valid scales).
    """
    stack = np.stack([np.asarray(c, np.float64) for c in cos_list])            # [S, N, C]
    ok = np.isfinite(stack[:, :, 0])
    n = ok.sum(0)
    tot = np.where(ok[:, :, None], stack, 0.0).sum(0)
    fused = np.where(n[:, None] > 0, tot / np.maximum(n, 1)[:, None], np.nan)
    return fused.astype(np.float32), n


def margin_scores(cos, valid, n_views, target_idx, competitor_idx, cfg_query):
    """Spec M5 scores from (fused) cosines.

        s+_i = mean over the target descriptions of cos(f_i, t)   (equivalent prompts;
               query.target_reduce "max": max over target prototypes, e.g. image prompts)
        s-_i = max over the competing categories of cos(f_i, t)
        m_i  = s+_i - s-_i ,   P_i = sigmoid(m_i / margin_temperature)
    Seeds: m >= positive_margin -> foreground, m <= negative_margin ->
    background, both only with >= min_seed_views supporting views; all else
    ambiguous; invalid Gaussians unknown. P is a monotonic relevance map, not a
    probability. Without competitors the mode is "raw_cosine": P = (1 + s+) / 2,
    margin NaN and NO seeds (no fabricated margin).

    Returns dict like relevance_scores plus "mode" and "s_plus"/"s_minus".
    """
    q = cfg_query
    N = len(valid)
    ok = valid & np.all(np.isfinite(cos[:, list(target_idx)]), 1)
    s_plus = np.full(N, np.nan)
    tc = cos[ok][:, list(target_idx)]
    s_plus[ok] = tc.max(1) if q.get("target_reduce", "mean") == "max" else tc.mean(1)
    state = np.full(N, UNKNOWN, dtype=np.int8)
    state[ok] = AMBIGUOUS
    if len(competitor_idx) == 0:
        p = np.where(ok, (1.0 + s_plus) / 2.0, np.nan)
        return {"cos": cos, "p_target": p.astype(np.float32), "margin": np.full(N, np.nan, np.float32),
                "state": state, "mode": "raw_cosine", "s_plus": s_plus.astype(np.float32),
                "s_minus": np.full(N, np.nan, np.float32)}
    s_minus = np.full(N, np.nan)
    s_minus[ok] = cos[ok][:, list(competitor_idx)].max(1)
    m = s_plus - s_minus
    p = np.where(ok, 1.0 / (1.0 + np.exp(-np.clip(m / q["margin_temperature"], -60, 60))), np.nan)
    sup = ok & (np.asarray(n_views) >= int(q["min_seed_views"]))
    state[sup & (m >= q["positive_margin"])] = FOREGROUND_SEED
    state[sup & (m <= q["negative_margin"])] = BACKGROUND_SEED
    return {"cos": cos, "p_target": p.astype(np.float32), "margin": m.astype(np.float32), "state": state,
            "mode": "margin_sigmoid", "s_plus": s_plus.astype(np.float32), "s_minus": s_minus.astype(np.float32)}


def query_fields(fields, text, targets, competitors, cfg):
    """Query one or several (per-scale) fields of the SAME aligned base space.

    With query.score_mode "margin_sigmoid" the per-scale cosines are fused
    over valid scales (fuse_scale_cosines) before the margin; "softmax" uses
    the first (global) field only (query_field).

    Returns (scores, info) as query_field; info records the scales used.
    """
    if cfg["query"]["score_mode"] == "softmax":
        return query_field(fields[0], text, targets, competitors, cfg)
    for f in fields:
        from fruit3dgspp.features.encoders import space_scale
        check_same_space(space_scale(f.space_id)[0], space_scale(text.space_id)[0])
    missing = [l for l in list(targets) + list(competitors) if l not in text.labels]
    if missing:
        raise ValueError("labels without text embeddings: {}".format(missing))
    ti = [text.labels.index(l) for l in targets]
    ci = [text.labels.index(l) for l in competitors]
    cos_list = []
    for f in fields:
        c = f.text_cos(text.vectors) if hasattr(f, "text_cos") else np.where(
            f.valid[:, None], np.asarray(f.features, np.float32) @ text.vectors.T, np.nan)
        cos_list.append(c)
    cos, n_scales = fuse_scale_cosines(cos_list)
    valid = n_scales > 0
    n_views = np.max(np.stack([f.n_views for f in fields]), 0)
    scores = margin_scores(cos, valid, n_views, ti, ci, cfg["query"])
    st = scores["state"]
    info = {"targets": list(targets), "competitors": list(competitors), "mode": scores["mode"],
            "scales": [f.space_id for f in fields], "fusion": "mean_valid_scales",
            "margin_temperature": cfg["query"]["margin_temperature"], "target_reduce": cfg["query"]["target_reduce"],
            "positive_margin": cfg["query"]["positive_margin"], "negative_margin": cfg["query"]["negative_margin"],
            "counts": {"unknown": int((st == UNKNOWN).sum()), "ambiguous": int((st == AMBIGUOUS).sum()),
                       "foreground_seeds": int((st == FOREGROUND_SEED).sum()),
                       "background_seeds": int((st == BACKGROUND_SEED).sum())}}
    info["status"] = "OK" if info["counts"]["foreground_seeds"] > 0 else "no_supported_target"
    return scores, info


def query_field(field, text, targets, competitors, cfg):
    """Query a lifted GaussianFeatureField with TextEmbeddings.

    Args:
        field: GaussianFeatureField or fruit3dgspp.features.field_access.FieldView
            in the aligned space.
        text: TextEmbeddings (labels must contain targets and competitors).
        targets, competitors: label lists.
        cfg: resolved configuration (query section).

    Returns:
        (scores dict as relevance_scores, info dict with status and counts).
        status "NO_SEEDS" when no foreground seed exists (no forced detection).
    """
    check_same_space(field.space_id, text.space_id)
    missing = [l for l in list(targets) + list(competitors) if l not in text.labels]
    if missing:
        raise ValueError("labels without text embeddings: {}".format(missing))
    ti = [text.labels.index(l) for l in targets]
    ci = [text.labels.index(l) for l in competitors]
    q = cfg["query"]
    cos = field.text_cos(text.vectors) if hasattr(field, "text_cos") else None
    scores = relevance_scores(getattr(field, "features", None), field.valid, text.vectors, ti, ci, q["temperature"],
                              q["seed_margin"], cos=cos)
    st = scores["state"]
    info = {"targets": list(targets), "competitors": list(competitors), "temperature": q["temperature"],
            "seed_margin": q["seed_margin"], "space_id": field.space_id,
            "counts": {"unknown": int((st == UNKNOWN).sum()), "ambiguous": int((st == AMBIGUOUS).sum()),
                       "foreground_seeds": int((st == FOREGROUND_SEED).sum()),
                       "background_seeds": int((st == BACKGROUND_SEED).sum())}}
    info["status"] = "OK" if info["counts"]["foreground_seeds"] > 0 else "NO_SEEDS"
    return scores, info
