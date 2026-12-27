"""Hierarchical threshold detection on the lifted text-aligned feature field (semantic_field.decision "threshold").

The 3D counterpart of the open-vocabulary detector logic of Grounded-SAM: a class is DETECTED where its own
confidence passes its own threshold, and a Gaussian that no class detects stays UNKNOWN. It is not a best-fit
(argmax) labelling, where every Gaussian receives its most similar class however weak that similarity is.

Pure numpy, no I/O. Inputs are pooled prompt similarities (semantic_classes.text_probabilities / pooled_scores,
cosine units) of each Gaussian's unit lifted feature f_i:

    S_fg     foreground family (e.g. "{fruit} tree", "fruit tree", "tree", "plant")
    S_bg     background family, sub-classes folded in (background, ground / floor, sky / roof)
    S_c      target_fruit, leaf, wood

Step 1, foreground (the scene is reduced to the plant before any class is reasoned about):
    c_fg = sigmoid((S_fg - S_bg) / tau),  c_bg = 1 - c_fg
    foreground  where c_fg >= foreground_threshold
    background  where c_bg >= background_threshold
    otherwise   UNKNOWN (status "foreground undecided")

Step 2, classes on the foreground only, each class against the other plant classes (one-vs-rest):
    c_c = sigmoid((S_c - tau log sum_{k != c} exp(S_k / tau)) / tau),   c in {target_fruit, leaf, wood}
    detected  where c_c >= threshold_c. A threshold >= 0.5 means S_c exceeds the log-sum-exp of the other two
    classes, hence each of them, so at most one class is detected per Gaussian. No class detected -> UNKNOWN
    (status "no class detected").

tau is the class temperature (default 1 / dino.txt's trained logit scale, i.e. 0.01 cosine units), so a confidence
threshold t is the similarity margin tau * logit(t) (t = 0.99 is a margin of about 0.046). The confidences are
monotone in the similarity margins and are NOT calibrated probabilities.

The four-class probability vector written for downstream consumers (rendered region classes, growth, debug
renders) is the hierarchical product
    P = [c_bg, c_fg * softmax_3(S_fruit, S_leaf, S_wood) / tau],
whose argmax equals the detected class on every detected Gaussian (above the thresholds, which are >= 0.5).
"""

import numpy as np

from fruit3dgspp.reasoning import semantic_classes as SC

PLANT = (SC.CLASS_IDS["target_fruit"], SC.CLASS_IDS["leaf"], SC.CLASS_IDS["wood"])
STATUS_UNDECIDED_FOREGROUND = 4
STATUS_NOT_DETECTED = 5
STATUS_NAMES = dict(SC.STATUS_NAMES)
STATUS_NAMES.update({STATUS_UNDECIDED_FOREGROUND: "foreground undecided (below both thresholds)",
                     STATUS_NOT_DETECTED: "no class detected (foreground, below every class threshold)"})


def sigmoid(z):
    """Numerically stable logistic function (NaN stays NaN)."""
    z = np.asarray(z, dtype=np.float64)
    return 0.5 * (1.0 + np.tanh(0.5 * z))


def foreground_confidence(S_fg, S_bg, tau):
    """[n] c_fg = sigmoid((S_fg - S_bg) / tau) (NaN where either score is NaN)."""
    return sigmoid((np.asarray(S_fg, np.float64) - np.asarray(S_bg, np.float64)) / tau)


def one_vs_rest_confidence(S_plant, tau):
    """[n, 3] c_c = sigmoid((S_c - tau log sum_{k != c} exp(S_k / tau)) / tau) over the three plant classes.

    Args:
        S_plant: [n, 3] pooled similarities of target_fruit, leaf, wood (PLANT order).
        tau: temperature (> 0, cosine units).
    """
    L = np.asarray(S_plant, np.float64) / tau
    out = np.full(L.shape, np.nan)
    for k in range(L.shape[1]):
        rest = np.logaddexp.reduce(np.delete(L, k, axis=1), axis=1)
        out[:, k] = sigmoid(L[:, k] - rest)
    return out


def check_thresholds(foreground_threshold, background_threshold, class_thresholds):
    """Raise ValueError unless every threshold is in [0.5, 1] (>= 0.5 keeps the detections exclusive)."""
    vals = {"foreground_threshold": foreground_threshold, "background_threshold": background_threshold}
    vals.update({"class_thresholds." + k: v for k, v in class_thresholds.items()})
    bad = [k for k, v in vals.items() if not 0.5 <= float(v) <= 1.0]
    missing = [SC.CLASS_NAMES[c] for c in PLANT if SC.CLASS_NAMES[c] not in class_thresholds]
    if bad or missing:
        raise ValueError("detection thresholds must lie in [0.5, 1] for every plant class: bad {}, missing {}".format(
            bad, missing))


def detect(S4, S_fg, tau, foreground_threshold, background_threshold, class_thresholds, valid, n_views, min_views):
    """Hierarchical threshold detection (module docstring).

    Args:
        S4: [n, 4] pooled class similarities (CLASS_NAMES order; background with sub-classes folded).
        S_fg: [n] pooled foreground-family similarity.
        tau: temperature (> 0).
        foreground_threshold, background_threshold: step-1 confidence thresholds.
        class_thresholds: {"target_fruit": t, "leaf": t, "wood": t} step-2 confidence thresholds.
        valid: [n] bool, the Gaussian has a lifted feature; n_views: [n] supporting views; min_views: fewer ->
            status "low view support" (unknown), as in semantic_classes.class_status.
    Returns:
        dict with
            class   [n] int8, detected class or -1 (unknown)
            status  [n] int8, STATUS_NAMES key (0 = detected)
            conf    [n, 4] float64, c_bg and the plant classes' one-vs-rest confidences (conditional on foreground)
            c_fg    [n] float64
            P       [n, 4] float64, hierarchical probabilities (module docstring)
            margin  [n] float64, detected class confidence minus its threshold (NaN when not detected)
    """
    check_thresholds(foreground_threshold, background_threshold, class_thresholds)
    S4 = np.asarray(S4, np.float64)
    n = len(S4)
    ok = np.asarray(valid, bool) & np.all(np.isfinite(S4), axis=1) & np.isfinite(np.asarray(S_fg, np.float64))
    bgi = SC.CLASS_IDS["background"]
    c_fg = np.where(ok, foreground_confidence(S_fg, S4[:, bgi], tau), np.nan)
    c_plant = np.full((n, 3), np.nan)
    c_plant[ok] = one_vs_rest_confidence(S4[ok][:, PLANT], tau)
    conf = np.full((n, 4), np.nan)
    conf[:, bgi] = 1.0 - c_fg
    conf[:, list(PLANT)] = c_plant

    status = np.zeros(n, np.int8)
    status[~ok] = 1
    status[ok & (np.asarray(n_views) < min_views)] = 2
    cls = np.full(n, SC.UNKNOWN, np.int8)
    margin = np.full(n, np.nan)
    live = status == 0
    is_fg = live & (c_fg >= foreground_threshold)
    is_bg = live & ~is_fg & (conf[:, bgi] >= background_threshold)
    cls[is_bg] = bgi
    margin[is_bg] = conf[is_bg, bgi] - background_threshold
    status[live & ~is_fg & ~is_bg] = STATUS_UNDECIDED_FOREGROUND
    detected = np.zeros(n, bool)
    for k, c in enumerate(PLANT):
        t = float(class_thresholds[SC.CLASS_NAMES[c]])
        hit = is_fg & (c_plant[:, k] >= t)
        cls[hit] = c
        margin[hit] = c_plant[hit, k] - t
        detected |= hit
    status[is_fg & ~detected] = STATUS_NOT_DETECTED

    P = np.full((n, 4), np.nan)
    P[ok, bgi] = 1.0 - c_fg[ok]
    P[np.ix_(ok, list(PLANT))] = c_fg[ok, None] * SC.softmax(S4[ok][:, PLANT] / tau)
    return {"class": cls, "status": status, "conf": conf, "c_fg": c_fg, "P": P, "margin": margin}


def margin_of(threshold, tau):
    """Similarity margin (cosine units) equivalent to a confidence threshold: tau * logit(threshold)."""
    t = float(threshold)
    return float(tau * np.log(t / (1.0 - t))) if t < 1.0 else float("inf")


def fill_foreground_prompts(prompts, fruit_type):
    """Foreground prompts, "{fruit}" filled once per species (semantic_classes.fruit_species); each once, in order."""
    out = []
    for p in prompts:
        for q in ([p.replace("{fruit}", s) for s in SC.fruit_species(fruit_type)] if "{fruit}" in p else [p]):
            if q not in out:
                out.append(q)
    return out


def scoring_prompts(sf):
    """Every prompt the semantic field scores: the class families, then (decision "threshold") the foreground family."""
    prompts = SC.all_prompts(SC.fill_prompts(SC.active_families(sf), sf["fruit_type"]))
    if sf.get("decision", "argmax") == "threshold":
        prompts += [p for p in fill_foreground_prompts(sf["detection"]["foreground_prompts"], sf["fruit_type"])
                    if p not in prompts]
    return prompts
