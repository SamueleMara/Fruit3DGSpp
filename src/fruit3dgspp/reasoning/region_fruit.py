"""Region-level fruit decision on class-agnostic SAM proposals, self-trained from the zero-shot text scores.

Why: on a fruit tree the per-token text argmax labels most of the canopy as fruit (the scene context makes the
fruit word the nearest text for leaf tokens too), although the RANKING of tokens is good. A decision made on
whole SAM regions with a scene-specific classifier fixes most of it, without any annotation:

  1. region evidence: for every proposal, the pixel mean of its tokens' text log-probabilities (four classes)
     and the pixel-weighted mean of its L2-normalised tokens (descriptor, re-normalised);
  2. pseudo labels from the text alone: positive = the text is confident it is fruit (P_fruit >= pos_min,
     foreground before fruit: fruit + leaf + wood beats background and fruit beats leaf + wood), negative =
     the text is confident it is not (P_fruit <= neg_max); everything in between is unlabelled;
  3. an L2-regularised, class-balanced logistic regression on the descriptors of the pseudo-labelled regions
     of ALL views (one classifier per scene: the visual appearance of this scene's fruit), applied to every
     region; a region is fruit when its probability >= accept (and, with foreground_first, when the text puts
     it in the foreground);
  4. per-view label maps: regions painted large first, small last (a pixel takes the decision of the
     smallest proposal containing it); pixels outside every proposal carry no evidence.

The maps are lifted onto the Gaussians elsewhere (region_semantics). Everything here is plain numpy / scipy and
independent of the renderer, so it is unit-testable on synthetic arrays.
"""

import numpy as np

from fruit3dgspp.reasoning import semantic_classes as SC

FRUIT = SC.CLASS_NAMES.index("target_fruit")
BACKGROUND = SC.CLASS_NAMES.index("background")


def region_token_evidence(masks, tok, F_tok, logp_tok):
    """Text evidence and visual descriptor of each region from the tokens under its pixels.

    Args:
        masks: list of RegionMask on the grid of `tok`.
        tok: [H, W] int flat token index of every pixel (-1 = no valid token).
        F_tok: [T, D] float L2-normalised token features.
        logp_tok: [T, 4] float log class probabilities of the tokens (NaN rows = unscored).

    Returns:
        (P [R, 4] float64 region class probabilities: softmax of the pixel-mean token log-probabilities, NaN rows
        for regions without a scored token; desc [R, D] float32 unit descriptors, zero rows without a valid
        token; n_px [R] int pixels with a valid token).
    """
    R, D = len(masks), F_tok.shape[1]
    P = np.full((R, logp_tok.shape[1]), np.nan)
    desc = np.zeros((R, D), np.float32)
    n_px = np.zeros(R, np.int64)
    ok_tok = np.all(np.isfinite(logp_tok), axis=1)
    for r, m in enumerate(masks):
        t = tok[m.slices()][m.crop]
        t = t[t >= 0]
        if t.size == 0:
            continue
        ids, cnt = np.unique(t, return_counts=True)       # pixel counts per token = pixel-mean weights
        n_px[r] = int(cnt.sum())
        v = (F_tok[ids].astype(np.float64) * cnt[:, None]).sum(0)
        nv = np.linalg.norm(v)
        if nv > 0:
            desc[r] = (v / nv).astype(np.float32)
        s = ok_tok[ids]
        if s.any():
            mean_lp = (logp_tok[ids[s]] * cnt[s, None]).sum(0) / cnt[s].sum()
            e = np.exp(mean_lp - mean_lp.max())
            P[r] = e / e.sum()
    return P, desc, n_px


def foreground(P):
    """[R] bool: the text puts the region in the foreground (fruit + leaf + wood > background); NaN rows False."""
    ok = np.all(np.isfinite(P), axis=1)
    fg = np.nansum(np.delete(P, BACKGROUND, axis=1), axis=1) > np.nan_to_num(P[:, BACKGROUND])
    return ok & fg


def pseudo_labels(P, pos_min, neg_max, foreground_first=True):
    """(positive [R] bool, negative [R] bool) self-training labels from region text probabilities.

    positive: P_fruit >= pos_min and fruit beats leaf + wood (and the region is foreground when
    foreground_first); negative: P_fruit <= neg_max (restricted to foreground regions with foreground_first, so
    the classifier learns fruit against the rest of the plant). Unscored (NaN) regions are neither.
    """
    ok = np.all(np.isfinite(P), axis=1)
    pf = np.nan_to_num(P[:, FRUIT])
    rest = np.nansum(P, axis=1) - pf - np.nan_to_num(P[:, BACKGROUND])
    pos = ok & (pf >= pos_min) & (pf > rest)
    neg = ok & (pf <= neg_max)
    if foreground_first:
        fg = foreground(P)
        pos &= fg
        neg &= fg
    return pos, neg


def fit_logistic(X, y, C, max_iter=500):
    """Class-balanced L2 logistic regression: min_w,b 0.5 |w|^2 + C sum_i s_i logloss(y_i, x_i w + b).

    s_i = n / (2 n_{y_i}) (balanced class weights); the intercept is not penalised (the scikit-learn
    convention, so C means the same as there). Solved with L-BFGS-B on the exact gradient.

    Args:
        X: [n, D] float features; y: [n] bool labels (both classes required); C: inverse L2 strength (> 0).
    Returns:
        (w [D] float64, b float, info dict: iterations, converged, final objective, class counts).
    """
    from scipy.optimize import minimize
    X = np.asarray(X, np.float64)
    y = np.asarray(y, bool)
    n_pos, n_neg = int(y.sum()), int((~y).sum())
    if n_pos == 0 or n_neg == 0:
        raise ValueError("logistic fit needs both classes: {} positive, {} negative".format(n_pos, n_neg))
    s = np.where(y, len(y) / (2.0 * n_pos), len(y) / (2.0 * n_neg))
    t = y.astype(np.float64)
    D = X.shape[1]

    def f(theta):
        w, b = theta[:D], theta[D]
        z = X @ w + b
        # logloss = log(1 + e^z) - t z, computed stably
        loss = np.logaddexp(0.0, z) - t * z
        p = 0.5 * (1.0 + np.tanh(0.5 * z))           # sigmoid without overflow
        g = C * s * (p - t)
        return 0.5 * w @ w + C * (s * loss).sum(), np.concatenate([w + X.T @ g, [g.sum()]])

    res = minimize(f, np.zeros(D + 1), jac=True, method="L-BFGS-B", options={"maxiter": int(max_iter)})
    return res.x[:D], float(res.x[D]), {"iterations": int(res.nit), "converged": bool(res.success),
                                        "objective": float(res.fun), "positives": n_pos, "negatives": n_neg}


def predict_logistic(X, w, b):
    """[n] probability of the positive class."""
    z = np.asarray(X, np.float64) @ w + b
    return 0.5 * (1.0 + np.tanh(0.5 * z))


def paint_regions(masks, values, H, W, fill=-1.0):
    """[H, W] float32 map: each pixel takes the value of the smallest region containing it (`fill` elsewhere).

    Regions are painted in decreasing area order (ties: input order), so a small region nested in a large one
    keeps its own decision.
    """
    out = np.full((H, W), fill, np.float32)
    area = np.array([m.area for m in masks], np.int64)
    for r in np.argsort(-area, kind="stable"):
        m = masks[r]
        sl = m.slices()
        out[sl][m.crop] = values[r]
    return out


def merge_fruit_probabilities(P_src, q, covered):
    """Four-class probabilities whose fruit evidence is the lifted region decision.

    Args:
        P_src: [N, 4] source class probabilities (text field); q: [N] lifted fruit fraction in [0, 1] (NaN where
            no region covered the Gaussian); covered: [N] bool, q is defined.
    Returns:
        [N, 4]: where covered, P(fruit) = q and the non-fruit classes share 1 - q in the source proportions;
        elsewhere the source with its fruit mass removed and renormalised (no region ever showed fruit there).
        Rows of P_src that are NaN stay NaN.
    """
    P = np.array(P_src, np.float64)
    ok = np.all(np.isfinite(P), axis=1)
    rest = P.copy()
    rest[:, FRUIT] = 0.0
    tot = rest.sum(1, keepdims=True)
    # a source that put all its mass on fruit: spread the non-fruit share uniformly
    flat = np.full((1, P.shape[1]), 1.0 / (P.shape[1] - 1))
    flat[0, FRUIT] = 0.0
    rest = np.where(tot > 0, rest / np.maximum(tot, 1e-300), flat)
    qq = np.where(covered, np.nan_to_num(q), 0.0)[:, None]
    out = rest * (1.0 - qq)
    out[:, FRUIT] = qq[:, 0]
    out[~ok] = np.nan
    return out
