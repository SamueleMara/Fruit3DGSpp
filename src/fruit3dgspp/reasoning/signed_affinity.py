"""One continuous signed affinity per candidate edge from embedding cosine, local distance and multi-view evidence.

Spec: Fruit3DGSpp_CODEX_Multiview_Contrastive_Clustering.md section 7.

    A_ij = sigmoid(b + w_f C_ij - w_d D_ij + w_v U_ij),   w_f, w_d, w_v >= 0,   c_ij = logit(clip(A_ij, eps, 1-eps))

C = cosine of the learned unit instance embeddings, D = scale-free distance d_ij of instance_pair_evidence,
U = reliability-weighted signed multi-view evidence U_mv (0 without evidence). c is the signed cost of the
partition (positive: prefer the same instance). A is an affinity score, not a calibrated probability.

Calibration without annotation leakage (section 7.1): camera-block cross-fitting. The views are split in two
disjoint blocks A / B (instance_pair_evidence.camera_blocks). Examples are the edges carrying a SAME / DIFFERENT
pseudo-label from block B, described by (C, D, U from block A), and symmetrically (labels A, features B), so the
target is never a thresholded version of the very U feature it is fitted on. The fit minimises the class-balanced
(each class sums to weight 1/2: this changes the implicit class prior), reliability-weighted logistic loss + l2 on
the three weights (not the intercept) with scipy L-BFGS-B, weights bounded >= 0, disabled cues bounded to 0 (an
ablation calibrator is fitted with only its enabled cues). Each node contributes at most max_examples_per_node
examples. Validation: 2 spatial folds (edge midpoints split at the median of their principal axis): fit on one,
score the other; AUC, precision / recall at A = 0.5 and log loss on pseudo-labels (proxy-label agreement, not
accuracy), for the combined model and for cosine alone. Too few examples (< min_examples positives or negatives
or < min_anchors distinct nodes per class) -> the declared bootstrap FALLBACK coefficients, flagged with the reason.
"""

import numpy as np

AFFINITY_VERSION = "3"  # 2: EM prior shift skipped under FALLBACK calibration; 3: per-edge shift (exempt edges)
FALLBACK = {"b": -1.0, "w_f": 3.0, "w_d": 0.8, "w_v": 3.0}
EPS = 1e-6


def affinity(C, D, U, coef):
    """A = sigmoid(b + w_f C - w_d D + w_v U) (float64, same shape as the inputs)."""
    x = coef["b"] + coef["w_f"] * np.asarray(C, np.float64) - coef["w_d"] * np.asarray(D, np.float64) \
        + coef["w_v"] * np.asarray(U, np.float64)
    return 1.0 / (1.0 + np.exp(-np.clip(x, -60, 60)))


def signed_cost(A, eps=EPS):
    """c = logit(clip(A, eps, 1 - eps)): positive prefers the same instance, negative a separation."""
    a = np.clip(np.asarray(A, np.float64), eps, 1.0 - eps)
    return np.log(a) - np.log1p(-a)


def em_prior(A, max_iter=500, tol=1e-7):
    """SAME prior of an edge population under a model fitted with balanced classes (prior 0.5), by the EM
    prior-shift estimate of Saerens, Latinne & Decaestecker (2002): iterate pi <- mean of the posteriors
    re-weighted by pi / 0.5 and (1 - pi) / 0.5. Annotation-free; it assumes the model is calibrated up to the
    prior (the estimate drifts towards 0 or 1 when it is not). -> (pi, iterations, converged)."""
    A = np.clip(np.asarray(A, np.float64), EPS, 1.0 - EPS)
    pi = 0.5
    for it in range(1, int(max_iter) + 1):
        r, q = pi * A, (1.0 - pi) * (1.0 - A)
        new = float(np.mean(r / (r + q)))
        if abs(new - pi) < tol:
            return new, it, True
        pi = new
    return pi, int(max_iter), False


def apply_cost_prior(c, A_ref, mode, calibration_status, exempt=None):
    """Signed costs under the chosen edge prior. mode "balanced" keeps c = logit(A) of the class-balanced fit;
    "em_prior_shift" adds log(pi / (1 - pi)) to the costs, pi = em_prior(A_ref) (A_ref: posteriors of the
    supported local edges), except on the exempt [E] bool edges (None: no exemption), which keep logit(A): the
    scene-wide SAME prior is dominated by fruit-interior edges and would otherwise turn reliable repulsive
    evidence attractive (tree01: +4.8 log-odds). The shift is skipped when calibration_status is "FALLBACK":
    em_prior assumes a model calibrated up to the prior, which the bootstrap coefficients are not.
    -> (costs [E] float64, per-edge shift [E] float64, record dict, log message or None)."""
    c = np.asarray(c, np.float64)
    none = np.zeros(len(c))
    if mode == "balanced":
        return c, none, {"mode": "balanced"}, None
    if mode != "em_prior_shift":
        raise ValueError("cost_prior must be balanced or em_prior_shift, got {!r}".format(mode))
    if calibration_status == "FALLBACK":
        return c, none, {"mode": "balanced", "requested": "em_prior_shift",
                   "skipped": "calibration FALLBACK: posteriors not calibrated"}, \
            "EM prior shift skipped: calibration fell back to the bootstrap coefficients"
    pi, it, conv = em_prior(A_ref)
    shift = float(np.log(pi / (1.0 - pi)))
    ex = np.zeros(len(c), bool) if exempt is None else np.asarray(exempt, bool)
    if ex.shape != c.shape:
        raise ValueError("exempt must be one bool per edge ({} costs, {} flags)".format(len(c), ex.size))
    per_edge = np.where(ex, 0.0, shift)
    rec = {"mode": "em_prior_shift", "pi_same": pi, "iterations": it, "converged": conv, "log_odds_shift": shift,
           "exempt_edges": int(ex.sum())}
    msg = "EM prior shift: SAME prior {:.3f} -> cost shift {:+.2f} ({} iterations{}), {} edges exempt".format(
        pi, shift, it, "" if conv else ", NOT converged", int(ex.sum()))
    return c + per_edge, per_edge, rec, msg


def auc(score, y):
    """Area under the ROC curve of score for binary y (Mann-Whitney, ties count 1/2); None without both classes."""
    score, y = np.asarray(score, np.float64), np.asarray(y, bool)
    npos, nneg = int(y.sum()), int((~y).sum())
    if not npos or not nneg:
        return None
    from scipy.stats import rankdata
    r = rankdata(score)
    return float((r[y].sum() - npos * (npos + 1) / 2.0) / (npos * nneg))


def _cap_per_node(i, j, cap, rng):
    """Boolean mask keeping at most `cap` examples per node (random but seeded order; an example counts for both
    endpoints)."""
    order = rng.permutation(len(i))
    n = int(max(np.max(i, initial=-1), np.max(j, initial=-1))) + 1
    used = np.zeros(max(n, 1), np.int64)
    keep = np.zeros(len(i), bool)
    for e in order:
        if used[i[e]] < cap and used[j[e]] < cap:
            keep[e] = True
            used[i[e]] += 1
            used[j[e]] += 1
    return keep


def fit_logistic(X, y, w, l2, enabled):
    """(coef dict, final loss) of the class-balanced weighted logistic fit (see module docstring).

    X: [n, 3] columns (C, D, U); y: [n] bool; w: [n] example weights; enabled: (use C, use D, use U).
    """
    from scipy.optimize import minimize
    X, y, w = np.asarray(X, np.float64), np.asarray(y, bool), np.asarray(w, np.float64)
    wb = w.copy()
    for cls in (True, False):
        m = y == cls
        wb[m] = 0.5 * w[m] / max(w[m].sum(), 1e-12)
    sgn = np.array([1.0, -1.0, 1.0])     # A uses +w_f C - w_d D + w_v U

    def loss(p):
        """Weighted logistic loss + l2 on the weights, and its gradient."""
        b, wt = p[0], p[1:]
        x = b + (X * sgn) @ wt
        pr = 1.0 / (1.0 + np.exp(-np.clip(x, -60, 60)))
        ll = -(wb * (y * np.log(np.maximum(pr, 1e-15)) + (~y) * np.log(np.maximum(1 - pr, 1e-15)))).sum()
        g = wb * (pr - y)
        grad = np.concatenate([[g.sum()], (X * sgn).T @ g + 2.0 * l2 * wt])
        return ll + l2 * float(wt @ wt), grad
    p0 = np.array([FALLBACK["b"], FALLBACK["w_f"], FALLBACK["w_d"], FALLBACK["w_v"]]) * \
        np.array([1.0] + [1.0 if e else 0.0 for e in enabled])
    bounds = [(None, None)] + [((0.0, None) if e else (0.0, 0.0)) for e in enabled]
    r = minimize(loss, p0, jac=True, method="L-BFGS-B", bounds=bounds)
    return {"b": float(r.x[0]), "w_f": float(r.x[1]), "w_d": float(r.x[2]), "w_v": float(r.x[3])}, float(r.fun)


def _metrics(coef, X, y):
    """Proxy-label agreement of a coefficient set on examples: AUC, precision / recall at 0.5, mean log loss."""
    A = affinity(X[:, 0], X[:, 1], X[:, 2], coef)
    pred = A >= 0.5
    tp, fp, fn = int((pred & y).sum()), int((pred & ~y).sum()), int((~pred & y).sum())
    ll = float(-np.mean(y * np.log(np.maximum(A, 1e-15)) + (~y) * np.log(np.maximum(1 - A, 1e-15))))
    return {"examples": int(len(y)), "positives": int(y.sum()), "auc": auc(A, y),
            "auc_cosine_only": auc(X[:, 0], y), "precision": tp / (tp + fp) if tp + fp else None,
            "recall": tp / (tp + fn) if tp + fn else None, "log_loss": ll}


def calibration_examples(ei, ej, C, D, U_A, U_B, lab_A, lab_B, R_A, R_B, cap, seed):
    """Cross-fitted examples: labels of one block with U of the other -> (X [n, 3], y [n] bool, w [n], i, j, src).

    src 0 = (labels B, features A), 1 = (labels A, features B). Weight = reliability R of the labelling block.
    """
    rng = np.random.default_rng(int(seed))
    rows = []
    for src, (lab, Uf, R) in enumerate(((lab_B, U_A, R_B), (lab_A, U_B, R_A))):
        e = np.nonzero(lab != 0)[0]
        if not e.size:
            continue
        keep = _cap_per_node(ei[e], ej[e], cap, rng)
        e = e[keep]
        rows.append((np.stack([C[e], D[e], Uf[e]], 1), lab[e] == 1, R[e], ei[e], ej[e], np.full(len(e), src)))
    if not rows:
        z = np.zeros(0)
        return np.zeros((0, 3)), z.astype(bool), z, z.astype(np.int64), z.astype(np.int64), z.astype(np.int8)
    return tuple(np.concatenate([r[c] for r in rows]) for c in range(6))


def calibrate(ei, ej, points, C, D, evd, labels_AB, ev, enabled, log=print):
    """Coefficients of A for the enabled cues -> (coef dict, record dict) (section 7.1, see module docstring).

    labels_AB: ((lab_A, R_A), (lab_B, R_B)) pseudo-labels and reliabilities of the two camera blocks;
    evd: instance_pair_evidence.edge_evidence output (U of each block is recomputed from its S+/S-).
    """
    from fruit3dgspp.reasoning.instance_pair_evidence import signed_evidence
    (lab_A, R_A), (lab_B, R_B) = labels_AB
    U_A = signed_evidence(evd["S_pos_A"], evd["S_neg_A"], ev["evidence_alpha"], ev["evidence_kappa"])[2]
    U_B = signed_evidence(evd["S_pos_B"], evd["S_neg_B"], ev["evidence_alpha"], ev["evidence_kappa"])[2]
    X, y, w, xi, xj, src = calibration_examples(ei, ej, C, D, U_A, U_B, lab_A, lab_B, R_A, R_B,
                                                ev["calibration_max_examples_per_node"], ev["seed"])
    rec = {"version": AFFINITY_VERSION, "enabled": {"cosine": enabled[0], "spatial": enabled[1],
                                                    "multiview": enabled[2]},
           "examples": int(len(y)), "positives": int(y.sum()), "negatives": int((~y).sum()),
           "anchors_positive": int(len(np.unique(np.concatenate([xi[y], xj[y]])))) if y.any() else 0,
           "anchors_negative": int(len(np.unique(np.concatenate([xi[~y], xj[~y]])))) if (~y).any() else 0,
           "class_weighting": "each class sums to 1/2 (changes the implicit class prior)",
           "l2": ev["calibration_l2"], "label_source": "cross-fitted camera blocks (labels B / features A and "
           "labels A / features B); proxy pseudo-labels from SAM-proposal evidence, never masks"}
    if not ev["calibrate"]:
        rec.update(status="FALLBACK", reason="calibrate: false")
        return _masked(FALLBACK, enabled), rec
    short = [name for name, cnt, lo in (("positives", rec["positives"], ev["calibration_min_examples"]),
                                        ("negatives", rec["negatives"], ev["calibration_min_examples"]),
                                        ("anchors_positive", rec["anchors_positive"], ev["calibration_min_anchors"]),
                                        ("anchors_negative", rec["anchors_negative"], ev["calibration_min_anchors"]))
             if cnt < lo]
    if short:
        rec.update(status="FALLBACK", reason="too few calibration examples: " + ", ".join(short))
        log("[contrastive-mv] affinity calibration FALLBACK ({})".format(rec["reason"]))
        return _masked(FALLBACK, enabled), rec
    # spatial 2-fold validation: edges split at the median of their midpoints along the principal axis
    mid = 0.5 * (np.asarray(points, np.float64)[xi] + np.asarray(points, np.float64)[xj])
    ax = np.linalg.svd(mid - mid.mean(0), full_matrices=False)[2][0]
    t = (mid - mid.mean(0)) @ ax
    fold = t > np.median(t)
    val = []
    for f in (False, True):
        tr, te = fold != f, fold == f
        if y[tr].all() or (~y[tr]).all() or y[te].all() or (~y[te]).all():
            continue
        cf, _ = fit_logistic(X[tr], y[tr], w[tr], ev["calibration_l2"], enabled)
        val.append(dict(_metrics(cf, X[te], y[te]), coefficients=cf))
    coef, fun = fit_logistic(X, y, w, ev["calibration_l2"], enabled)
    rec.update(status="FITTED", coefficients=coef, train_loss=fun, train=_metrics(coef, X, y), validation=val)
    log("[contrastive-mv] affinity calibration: {} examples ({} same), coefficients {}, held-out fold AUC {} "
        "(cosine alone {})".format(len(y), int(y.sum()), {k: round(v, 3) for k, v in coef.items()},
                                   [None if v["auc"] is None else round(v["auc"], 3) for v in val],
                                   [None if v["auc_cosine_only"] is None else round(v["auc_cosine_only"], 3)
                                    for v in val]))
    return coef, rec


def _masked(coef, enabled):
    """Copy of coef with the weights of disabled cues set to 0."""
    c = dict(coef)
    for key, on in zip(("w_f", "w_d", "w_v"), enabled):
        if not on:
            c[key] = 0.0
    return c
