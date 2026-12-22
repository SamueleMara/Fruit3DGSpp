"""Multi-scale / per-view fusion of four-class semantic evidence (semantic-fit, opt-in M1).

Pure numpy; the orchestration (which fields are scored, which observations are streamed) is in
object_extraction.stage_semantic_fit. Every scale's probabilities come from the SAME text scorer (same prompt
families, temperature and pooling): only the lifted field changes.

Comparable class evidence. Per source s (a lifted scale, or the pooled per-view observations) and Gaussian i,
the class-centred log-probabilities
    l_s(i, c) = log max(p_s(i, c), eps) - mean_c' log max(p_s(i, c'), eps)
are the source's logits up to an additive constant (softmax(l_s) = p_s), so sources scored with one temperature
are on one scale. Raw cosines, probabilities and logits are never mixed.

Fusion (a convex logarithmic pool, NOT a product of independent likelihoods: the per-view observations and the
lifted fields are built from the same tokens, so they share evidence and must not be counted twice):
    L(i, c) = (sum_s r_s(i) l_s(i, c) + lambda_view r_v(i) l_v(i, c)) / (sum_s r_s(i) + lambda_view r_v(i))
    p(i) = softmax(L(i))
A source without evidence at i has weight 0 (it is omitted, never favourable or unfavourable); with no source
the row stays NaN (unsupported). One source with no per-view term gives p = that source's p exactly.

Reliability (bounded, transparent, initial values; fusion_mode "reliability"):
    lifted scale  r_s = valid * sat(support, support_half) * sat(n_views, views_half)
                        * (1 - dispersion_weight * clip(dispersion, 0, 1))
    per-view      r_v = sat(W, view_mass_half) * sat(n_eff, views_half) * (1 - d)
with sat(x, h) = x / (x + h); support = the lift's contributor mass (not a pixel count, so overlapping views do
not grant unlimited authority); dispersion = 1 - |weighted mean of the view features| of the lift; W = total
observation mass, n_eff = (sum w)^2 / sum w^2 the effective number of views, d = sum_c weighted variance of the
per-view probabilities (in [0, 1)). Weights never depend on which class wins. fusion_mode "equal": r = 1 for
every source with evidence (the comparator of the spec).
"""

import numpy as np

from fruit3dgspp.reasoning import semantic_classes as SC

EPS = 1e-12


def centred_logprob(P, eps=EPS):
    """[n, C] class-centred log-probabilities (NaN rows stay NaN): softmax of the result gives P back."""
    P = np.asarray(P, np.float64)
    lp = np.log(np.maximum(P, eps))
    return lp - lp.mean(axis=1, keepdims=True)


def saturate(x, half):
    """x / (x + half) for x >= 0 (0 for non-finite or non-positive x)."""
    x = np.nan_to_num(np.asarray(x, np.float64), nan=0.0, posinf=0.0)
    x = np.maximum(x, 0.0)
    return x / (x + float(half))


def lift_reliability(valid, support, n_views, dispersion, rel, mode="reliability"):
    """[n] weight of one lifted scale (module doc). valid: [n] bool; dispersion may be None (no penalty)."""
    v = np.asarray(valid, bool)
    if mode == "equal":
        return v.astype(np.float64)
    r = saturate(support, rel["support_half"]) * saturate(n_views, rel["views_half"])
    if dispersion is not None:
        d = np.clip(np.nan_to_num(np.asarray(dispersion, np.float64), nan=1.0), 0.0, 1.0)
        r = r * (1.0 - float(rel["dispersion_weight"]) * d)
    return np.where(v, r, 0.0)


class WeightedViewEvidence(object):
    """Streaming mass-weighted per-Gaussian statistics of per-view class probabilities (memory O(N C)).

    add(ids, P, w) per view (ids unique within a view); result() -> dict with
      logp [N, C]  weighted mean of log max(p, eps) (NaN without evidence),
      prob [N, C]  weighted mean probability, var [N, C] weighted variance,
      weight [N] = W, n_eff [N] = (sum w)^2 / sum w^2, n_views [N] observations,
      disagreement [N] = sum_c var (NaN without evidence).
    """

    def __init__(self, N, C=len(SC.CLASS_NAMES)):
        self.N, self.C = int(N), int(C)
        self.w = np.zeros(self.N)
        self.w2 = np.zeros(self.N)
        self.n = np.zeros(self.N, np.int32)
        self.lp = np.zeros((self.N, self.C))
        self.p1 = np.zeros((self.N, self.C))
        self.p2 = np.zeros((self.N, self.C))

    def add(self, ids, P, w):
        """One view: ids [n] int (unique), P [n, C] probabilities (finite rows only), w [n] >= 0 masses."""
        ids = np.asarray(ids, np.int64)
        P = np.asarray(P, np.float64)
        w = np.asarray(w, np.float64)
        ok = np.all(np.isfinite(P), axis=1) & np.isfinite(w) & (w > 0)
        ids, P, w = ids[ok], P[ok], w[ok]
        if len(np.unique(ids)) != len(ids):
            raise ValueError("WeightedViewEvidence.add: Gaussian ids repeat within one view")
        self.w[ids] += w
        self.w2[ids] += w * w
        self.n[ids] += 1
        self.lp[ids] += w[:, None] * np.log(np.maximum(P, EPS))
        self.p1[ids] += w[:, None] * P
        self.p2[ids] += w[:, None] * P * P

    def result(self):
        """Per-Gaussian statistics (class doc)."""
        has = self.w > 0
        W = np.where(has, self.w, 1.0)[:, None]
        with np.errstate(invalid="ignore"):
            logp = np.where(has[:, None], self.lp / W, np.nan)
            prob = np.where(has[:, None], self.p1 / W, np.nan)
            var = np.where(has[:, None], np.maximum(self.p2 / W - prob ** 2, 0.0), np.nan)
            n_eff = np.where(has, self.w ** 2 / np.where(self.w2 > 0, self.w2, 1.0), 0.0)
        return {"logp": logp, "prob": prob, "var": var, "weight": self.w.copy(), "n_eff": n_eff,
                "n_views": self.n.copy(), "disagreement": np.where(has, np.nansum(var, axis=1), np.nan)}


def view_reliability(ev, rel, mode="reliability"):
    """[N] weight of the per-view witness from WeightedViewEvidence.result() (module doc)."""
    has = ev["weight"] > 0
    if mode == "equal":
        return has.astype(np.float64)
    d = np.clip(np.nan_to_num(ev["disagreement"], nan=1.0), 0.0, 1.0)
    r = saturate(ev["weight"], rel["view_mass_half"]) * saturate(ev["n_eff"], rel["views_half"]) * (1.0 - d)
    return np.where(has, r, 0.0)


def fuse(logits, weights):
    """Convex log pool of class-centred logits.

    Args:
        logits: list of [N, C] arrays (NaN rows = no evidence of that source).
        weights: list of [N] non-negative weights (same order).
    Returns:
        (P [N, C] fused probabilities, NaN where no source has evidence; total weight [N];
         share [S, N] of each source's weight in the pool).
    """
    if len(logits) != len(weights) or not logits:
        raise ValueError("fuse needs one weight array per source")
    N, C = np.asarray(logits[0]).shape
    num = np.zeros((N, C))
    den = np.zeros(N)
    use = []
    for L, w in zip(logits, weights):
        L, w = np.asarray(L, np.float64), np.asarray(w, np.float64)
        if np.any(w < 0) or not np.all(np.isfinite(w)):
            raise ValueError("fusion weights must be finite and >= 0")
        ok = np.all(np.isfinite(L), axis=1) & (w > 0)
        wk = np.where(ok, w, 0.0)
        num += wk[:, None] * np.where(ok[:, None], L, 0.0)
        den += wk
        use.append(wk)
    has = den > 0
    Lf = np.where(has[:, None], num / np.where(has, den, 1.0)[:, None], np.nan)
    share = np.stack([np.where(has, u / np.where(has, den, 1.0), 0.0) for u in use])
    return SC.softmax(Lf), den, share


def fused_status(P, valid, n_views, min_views, min_margin, n_eff=None, min_effective_views=0):
    """(class, status, margin) of fused probabilities: SC.class_status plus an optional effective-view floor.

    n_eff / min_effective_views: rows with fewer effective views (and not already unknown) get status 2 (low view
    support); 0 disables the check.
    """
    cls, status, margin = SC.class_status(P, valid, n_views, min_views, min_margin)
    if n_eff is not None and min_effective_views > 0:
        low = (status == 0) & (np.nan_to_num(n_eff, nan=0.0) < min_effective_views)
        status = status.copy()
        status[low] = 2
        cls = np.where(status == 0, cls, SC.UNKNOWN).astype(np.int8)
    return cls, status, margin


def change_matrix(a, b, n=len(SC.CLASS_NAMES)):
    """[n + 1, n + 1] counts of class a (rows) -> class b (columns); index n = unknown (-1)."""
    a, b = np.asarray(a), np.asarray(b)
    ia, ib = np.where(a < 0, n, a), np.where(b < 0, n, b)
    out = np.zeros((n + 1, n + 1), np.int64)
    np.add.at(out, (ia, ib), 1)
    return out


def quantiles(x, qs=(0.1, 0.25, 0.5, 0.75, 0.9)):
    """Rounded quantiles of the finite values of x (None when empty)."""
    x = np.asarray(x, np.float64)
    x = x[np.isfinite(x)]
    return np.quantile(x, qs).round(4).tolist() if x.size else None
