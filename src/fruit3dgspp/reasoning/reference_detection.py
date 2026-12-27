"""Fruit / leaf / wood detection from ONE labelled registered view (semantic_field.detection.fruit_source "reference").

The text detector (reasoning.threshold_detection) needs a fixed confidence threshold, and dino.txt similarities are
not calibrated across scenes: the threshold that works on one scene fails on another. Here the fruit labels of one
registered view (e.g. a binary fruit mask) supply both the detector and its threshold, so nothing is set by hand.

Pure numpy / scikit-learn, no rendering and no I/O: the stage (object_extraction.stage_semantic_fit) lifts the
reference onto the Gaussians and renders the candidate decisions; this module holds the decisions themselves.

1. Lifting (reference_gaussian_labels). With z_i = sum_p beta_i(p) the compositing weight of Gaussian i in the
   reference view and z_i^S the part of it on pixels of label set S, a Gaussian with z_i >= min_contribution is
   visible; it is reference FRUIT when its weight on fruit-only pixels is >= inside * z_i, reference NON-FRUIT when
   its weight on sets without the fruit class is >= inside * z_i, unlabelled otherwise (mixed, or on void pixels).
   Its cross-validation fold is the fold of the image blocks holding >= half of z_i (-1 = no majority).

2. Fruit detector: an L2-regularised logistic regression, fruit vs non-fruit, on the unit lifted features
   (class-balanced), score s_i = w . f_i + b. Its strength C and the fruit share rho are chosen by k-fold block
   cross-validation on the reference view alone (select_fruit_detector): for every C and held-out fold, the model is
   fit on the other folds and the view is rendered for every candidate rho; tp / fp / fn are pooled over the held-out
   pixels and the (C, rho) with the best pooled IoU wins. The final model is refit on every labelled Gaussian; its
   threshold t keeps the same share rho of the reference-visible foreground Gaussians (share_threshold). A share,
   unlike a raw score, transfers between the fold models and the refit model.

3. Leaf / wood / background (fit_nonfruit): a 3-class logistic regression on the reference non-fruit Gaussians,
   labelled by a singleton reference label set where the label map has one, else by a supplied fallback labelling
   (the text threshold detector's decided classes). A class is detected where its probability >= nonfruit_threshold.

4. Decision (combine): on the text foreground (threshold_detection step 1), fruit where s_i >= t, else the non-fruit
   class whose probability passes its threshold, else UNKNOWN ("no class detected"); background / undecided Gaussians
   keep their step-1 result. The probability vector for downstream consumers is, on the foreground,
       P = [(1 - c) p_bg, c, (1 - c) p_leaf, (1 - c) p_wood],   c = sigmoid(s_i - t)
   (c = 0.5 at the threshold, so P_fruit >= 0.5, hence argmax P = fruit, exactly where fruit is detected), and
   step 1's P elsewhere.
"""

import numpy as np

from fruit3dgspp.reasoning import semantic_classes as SC
from fruit3dgspp.reasoning import threshold_detection as TD

FRUIT = SC.CLASS_IDS["target_fruit"]
NONFRUIT = (SC.CLASS_IDS["background"], SC.CLASS_IDS["leaf"], SC.CLASS_IDS["wood"])


def reference_gaussian_labels(z_total, z_sets, z_folds, sets, valid, min_contribution, inside):
    """Reference labels of the Gaussians visible in the reference view (step 1 of the module docstring).

    Args:
        z_total: [N] compositing weight of each Gaussian summed over the reference view's pixels.
        z_sets: [N, S] the part of z_total on pixels of each label set (S label sets, void pixels in none).
        z_folds: [N, F] the part of z_total on the pixels of each cross-validation fold.
        sets: list of S label sets (tuples of class ids), reference_labels.read_reference_labels order.
        valid: [N] bool, the Gaussian has a lifted feature.
        min_contribution: visible when z_total >= this (pixel units).
        inside: label share needed for a labelled Gaussian (in (0.5, 1]).
    Returns:
        dict visible [N] bool, label [N] int8 (1 fruit, 0 non-fruit, -1 unlabelled / not visible),
        fold [N] int8 (-1 = no fold holds half of the weight), set_share [N, S] float64.
    """
    if not 0.5 < float(inside) <= 1.0:
        raise ValueError("reference inside share must lie in (0.5, 1], got {}".format(inside))
    z = np.asarray(z_total, np.float64)
    zs, zf = np.asarray(z_sets, np.float64), np.asarray(z_folds, np.float64)
    vis = np.asarray(valid, bool) & (z >= float(min_contribution))
    share = zs / np.maximum(z, 1e-12)[:, None]
    fruit_only = [k for k, s in enumerate(sets) if tuple(s) == (FRUIT,)]
    no_fruit = [k for k, s in enumerate(sets) if FRUIT not in s]
    f = share[:, fruit_only].sum(axis=1) if fruit_only else np.zeros(len(z))
    nf = share[:, no_fruit].sum(axis=1) if no_fruit else np.zeros(len(z))
    label = np.full(len(z), -1, np.int8)
    label[vis & (f >= inside)] = 1
    label[vis & (nf >= inside)] = 0
    fs = zf / np.maximum(z, 1e-12)[:, None]
    fold = np.where(fs.max(axis=1) >= 0.5, fs.argmax(axis=1), -1).astype(np.int8)
    fold[~vis] = -1
    return {"visible": vis, "label": label, "fold": fold, "set_share": share}


def share_threshold(scores, rho):
    """Score threshold that keeps the top share rho of `scores` (at least one element; scores finite)."""
    s = np.sort(np.asarray(scores, np.float64))[::-1]
    if s.size == 0:
        raise ValueError("share_threshold needs at least one score")
    return float(s[min(max(int(round(float(rho) * s.size)) - 1, 0), s.size - 1)])


def fit_logistic(X, y, C, max_iter=3000):
    """Class-balanced L2 logistic regression -> (coef [K, D] float32, intercept [K], classes [K]).

    Binary y gives one row (the log-odds of the larger class label); multi-class y one row per class (softmax).
    """
    from sklearn.linear_model import LogisticRegression
    m = LogisticRegression(C=float(C), max_iter=int(max_iter), class_weight="balanced").fit(X, y)
    return m.coef_.astype(np.float32), m.intercept_.astype(np.float64), m.classes_


def balanced_negatives(label, max_negatives, seed):
    """[n] bool rows used for fitting: every fruit row and at most max_negatives non-fruit rows (random, seeded)."""
    label = np.asarray(label)
    use = label == 1
    neg = np.nonzero(label == 0)[0]
    if neg.size > max_negatives:
        neg = np.random.default_rng(int(seed)).choice(neg, int(max_negatives), replace=False)
    use[neg] = True
    return use


def select_fruit_detector(X, label, fold, fg, Cs, shares, folds, rendered_counts, max_negatives, seed):
    """k-fold block cross-validation of the fruit detector on the reference view (module docstring, step 2).

    Args:
        X: [n, D] unit lifted features of the reference-visible Gaussians.
        label: [n] 1 fruit / 0 non-fruit / -1 unlabelled; fold: [n] fold id or -1; fg: [n] bool foreground.
        Cs: inverse regularisation strengths tried; shares: candidate fruit shares rho of the foreground rows.
        folds: number of folds (fold ids 0 .. folds - 1).
        rendered_counts: callable(fruit_rows [n, R] bool, fold) -> [R, 3] int (tp, fp, fn) on the held-out fold's
            pixels after rendering the decision of each column (the stage renders; this module only decides).
        max_negatives, seed: non-fruit subsampling of every fit (balanced_negatives).
    Returns:
        dict C, share, cv_iou (pooled over folds), curves {C: [len(shares)] IoU}, counts {C: [len(shares), 3]}.
    """
    label, fold, fg = np.asarray(label), np.asarray(fold), np.asarray(fg, bool)
    if not (label == 1).any() or not (label == 0).any():
        raise ValueError("the reference view labels no fruit or no non-fruit Gaussian: cannot fit a detector")
    if not fg.any():
        raise ValueError("no reference-visible Gaussian is foreground")
    use = balanced_negatives(label, max_negatives, seed)
    acc = {}
    for C in Cs:
        tot = np.zeros((len(shares), 3), np.int64)
        for f in range(int(folds)):
            tr = use & (label >= 0) & (fold != f)
            if not ((label[tr] == 1).any() and (label[tr] == 0).any()):
                raise ValueError("fold {} leaves no fruit or no non-fruit training Gaussian".format(f))
            w, b, _ = fit_logistic(X[tr], label[tr], C)
            s = X @ w[0] + b[0]
            cols = np.stack([fg & (s >= share_threshold(s[fg], r)) for r in shares], axis=1)
            tot += np.asarray(rendered_counts(cols, f), np.int64)
        acc[float(C)] = tot
    curves = {C: (a[:, 0] / np.maximum(a.sum(axis=1), 1)).tolist() for C, a in acc.items()}
    best = max(((v, C, j) for C, c in curves.items() for j, v in enumerate(c)), key=lambda x: (x[0], -x[1]))
    return {"C": best[1], "share": float(shares[best[2]]), "cv_iou": float(best[0]), "curves": curves,
            "counts": {C: a.tolist() for C, a in acc.items()}}


def nonfruit_training_labels(set_share, sets, label, fallback_class, inside):
    """[n] non-fruit class (background / leaf / wood id) of each reference non-fruit row, -1 when unknown.

    A row takes the class of a singleton reference label set holding >= inside of its weight; otherwise the
    fallback class (e.g. the text threshold detector's decision) when that is a non-fruit class.
    """
    label = np.asarray(label)
    out = np.full(len(label), -1, np.int64)
    fb = np.asarray(fallback_class, np.int64)
    ok_fb = (label == 0) & np.isin(fb, NONFRUIT)
    out[ok_fb] = fb[ok_fb]
    for k, s in enumerate(sets):
        if len(s) == 1 and s[0] in NONFRUIT:
            hit = (label == 0) & (np.asarray(set_share)[:, k] >= inside)
            out[hit] = s[0]
    return out


def nonfruit_probabilities(logits, classes):
    """[n, 3] probabilities of background, leaf, wood (NONFRUIT order) from the logits of the fitted classes.

    A class absent from the training labels gets probability 0 (it can never be detected).
    """
    L = np.asarray(logits, np.float64)
    if L.ndim == 1 or L.shape[1] == 1:               # binary fit: one log-odds column of classes[1] vs classes[0]
        L = np.concatenate([np.zeros((len(L), 1)), L.reshape(len(L), 1)], axis=1)
    P = SC.softmax(L)
    out = np.zeros((len(L), len(NONFRUIT)))
    for k, c in enumerate(classes):
        out[:, NONFRUIT.index(int(c))] = P[:, k]
    return np.where(np.all(np.isfinite(L), axis=1)[:, None], out, np.nan)


def combine(step1, score, threshold, p_nonfruit, nonfruit_threshold):
    """Final classes / status / P / margin (module docstring, step 4).

    Args:
        step1: threshold_detection.detect result (its foreground decision is kept).
        score: [N] fruit detector score (NaN where invalid); threshold: fruit threshold t.
        p_nonfruit: [N, 3] background / leaf / wood probabilities; nonfruit_threshold: in [0.5, 1].
    Returns:
        dict class [N] int8, status [N] int8, P [N, 4], margin [N] (detected class score - threshold:
        s - t for fruit, probability - threshold otherwise), c_fruit [N].
    """
    if not 0.5 <= float(nonfruit_threshold) <= 1.0:
        raise ValueError("nonfruit_threshold must lie in [0.5, 1], got {}".format(nonfruit_threshold))
    cls, status = step1["class"].copy(), step1["status"].copy()
    margin, P = step1["margin"].copy(), step1["P"].copy()
    s = np.asarray(score, np.float64)
    pn = np.asarray(p_nonfruit, np.float64)
    fg = (status == TD.STATUS_NOT_DETECTED) | np.isin(cls, TD.PLANT)      # step-1 foreground Gaussians
    ok = fg & np.isfinite(s) & np.all(np.isfinite(pn), axis=1)
    c = np.full(len(s), np.nan)
    c[ok] = TD.sigmoid(s[ok] - float(threshold))
    cls[fg] = SC.UNKNOWN
    margin[fg] = np.nan
    status[fg] = TD.STATUS_NOT_DETECTED
    fruit = ok & (s >= float(threshold))
    cls[fruit] = FRUIT
    margin[fruit] = s[fruit] - float(threshold)
    pmax, parg = np.nan_to_num(pn).max(axis=1), np.asarray(NONFRUIT)[np.nan_to_num(pn).argmax(axis=1)]
    other = ok & ~fruit & (pmax >= float(nonfruit_threshold))
    cls[other] = parg[other]
    margin[other] = pmax[other] - float(nonfruit_threshold)
    status[fruit | other] = 0
    P[ok] = 0.0
    P[ok, FRUIT] = c[ok]
    for k, ci in enumerate(NONFRUIT):
        P[ok, ci] = (1.0 - c[ok]) * pn[ok, k]
    P[fg & ~ok] = np.nan
    return {"class": cls, "status": status, "P": P, "margin": margin, "c_fruit": c}
