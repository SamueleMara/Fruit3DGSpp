"""3-class (fruit / leaf / branch) semantic debugger: per-Gaussian semantics and their view consistency.

Pure computations (numpy, no I/O, no rendering); orchestration, rendering and
exports live in fruit3dgspp.pipeline.stage_semantic_debug. Semantic debugging
only: nothing here groups Gaussians into instances.

Notation (C = 3 classes, N Gaussians, D feature dimension):
    t_c     class embedding: normalize(mean_j normalize(e_cj)) over the
            prompt family of class c (the official dino.txt prompt-ensemble
            rule: normalise, average, normalise again)
    s_i^c   cos(f_i, t_c) of the lifted (unit) feature f_i
    p_i^c   softmax_c(s_i^c / tau)
    q_i     max_c p_i^c                         (confidence)
    H_i     -sum_c p_i^c log(max(p_i^c, eps))  (entropy, nats; in [0, log C])
Per view k with a retained observation v_ik (unit, see features.observations):
    p_ik^c  softmax_c(cos(v_ik, t_c) / tau)
    A_i     fraction of the views V_i whose argmax_c p_ik^c equals argmax_c p_i^c
    margin  top-1 minus top-2 of p_ik (probability units); mean / variance over V_i
Unsupported Gaussians (no valid lifted feature) get class -1 and NaN values;
Gaussians without a retained observation get num_views 0 and NaN statistics.
"""

import numpy as np

CLASS_NAMES = ("fruit", "leaf", "branch")


def all_prompts(prompt_families):
    """Every prompt of the families, in class order then list order (duplicates kept once)."""
    out = []
    for c in CLASS_NAMES:
        for p in prompt_families[c]:
            if p not in out:
                out.append(p)
    return out


def class_embeddings(text, prompt_families):
    """[C, D] unit class embeddings from verbatim-encoded prompt embeddings.

    Args:
        text: TextEmbeddings whose labels contain every prompt; each must have
            been encoded verbatim (text.prompts[p] == [p]), otherwise a
            template-filled prompt would be silently mixed in.
        prompt_families: {"fruit": [...], "leaf": [...], "branch": [...]}.

    Returns:
        (T [3, D] float32, {class: [prompts]}).

    Raises:
        ValueError for a missing or non-verbatim prompt.
    """
    rows = []
    for c in CLASS_NAMES:
        vecs = []
        for p in prompt_families[c]:
            if p not in text.labels:
                raise ValueError("no text embedding for prompt {!r} (run encode-classes)".format(p))
            if text.prompts and text.prompts.get(p) not in (None, [p]):
                raise ValueError("prompt {!r} was encoded with templates {} (encode-classes encodes it verbatim)"
                                 .format(p, text.prompts.get(p)))
            e = np.asarray(text.vectors[text.labels.index(p)], dtype=np.float64)
            vecs.append(e / max(np.linalg.norm(e), 1e-12))
        m = np.mean(vecs, axis=0)
        rows.append(m / max(np.linalg.norm(m), 1e-12))
    return np.stack(rows).astype(np.float32), {c: list(prompt_families[c]) for c in CLASS_NAMES}


def resolve_temperature(configured, logit_scale):
    """(tau, source): the configured value if > 0, else 1 / dino.txt's trained logit scale.

    Raises ValueError when 0 is configured but no logit scale was recorded.
    """
    if configured and configured > 0:
        return float(configured), "config (semantic_debugger.temperature)"
    if not logit_scale or logit_scale <= 0:
        raise ValueError("semantic_debugger.temperature is 0 (use the model's logit scale) but the text "
                         "embeddings carry no logit_scale; re-run encode-classes or set a temperature")
    return 1.0 / float(logit_scale), "dino.txt trained logit scale (tau = 1 / exp(logit_scale))"


def softmax_rows(z):
    """Row softmax of [n, C] logits (max-shifted; NaN rows stay NaN)."""
    z = np.asarray(z, dtype=np.float64)
    m = np.max(z, axis=1, keepdims=True)
    e = np.exp(z - m)
    return e / np.sum(e, axis=1, keepdims=True)


def entropy_rows(p, eps=1e-12, axis=1):
    """Shannon entropy -sum_c p log p along `axis` (nats, in [0, log C]).

    eps only guards log(0) (0 log 0 = 0). It is written as log(max(p, eps)),
    not the spec's log(p + eps), because the latter is slightly negative for
    one-hot rows; for p >> eps the two agree.
    """
    return -np.sum(p * np.log(np.maximum(p, eps)), axis=axis)


def class_probabilities(cos, tau, eps=1e-12):
    """Per-Gaussian probabilities, class, confidence and entropy from class cosines.

    Args:
        cos: [N, C] cosines, NaN rows for unsupported Gaussians.
        tau: softmax temperature (> 0).

    Returns:
        dict prob [N, C], predicted_class [N] int8 (-1 unsupported),
        confidence [N], entropy [N] (NaN unsupported), supported [N] bool.
    """
    cos = np.asarray(cos, dtype=np.float64)
    ok = np.all(np.isfinite(cos), axis=1)
    prob = np.full(cos.shape, np.nan)
    prob[ok] = softmax_rows(cos[ok] / tau)
    pred = np.full(len(cos), -1, dtype=np.int8)
    pred[ok] = np.argmax(prob[ok], axis=1)
    conf = np.full(len(cos), np.nan)
    conf[ok] = prob[ok].max(axis=1)
    ent = np.full(len(cos), np.nan)
    ent[ok] = entropy_rows(prob[ok], eps)
    return {"prob": prob, "predicted_class": pred, "confidence": conf, "entropy": ent, "supported": ok}


def top2_margin(p):
    """Top-1 minus top-2 of each row of [n, C] probabilities."""
    s = np.sort(p, axis=1)
    return s[:, -1] - s[:, -2]


class ViewConsistency:
    """Streaming per-Gaussian statistics of per-view class probabilities.

    Feed each view's retained observations with add(); memory is O(N C).
    """

    def __init__(self, predicted_class, tau, num_classes=len(CLASS_NAMES)):
        """predicted_class: [N] Gaussian-level class (-1 unsupported); tau: softmax temperature."""
        self.pred = np.asarray(predicted_class)
        self.tau = float(tau)
        N, C = len(self.pred), num_classes
        self.n = np.zeros(N, np.int32)
        self.agree = np.zeros(N)
        self.w = np.zeros(N)
        self.w_agree = np.zeros(N)
        self.m1 = np.zeros(N)
        self.m2 = np.zeros(N)
        self.p1 = np.zeros((N, C))
        self.p2 = np.zeros((N, C))

    def add(self, gaussian_ids, cos, weight):
        """One view: ids [n] (unique), class cosines [n, C] of the observations, weights [n] (mass m_ik)."""
        self.add_prob(gaussian_ids, softmax_rows(np.asarray(cos, dtype=np.float64) / self.tau), weight)

    def add_prob(self, gaussian_ids, p, weight):
        """One view from per-observation class probabilities p [n, C] (any scoring rule)."""
        ids = np.asarray(gaussian_ids, dtype=np.int64)
        p = np.asarray(p, dtype=np.float64)
        w = np.asarray(weight, dtype=np.float64)
        a = (np.argmax(p, axis=1) == self.pred[ids]).astype(np.float64)
        m = top2_margin(p)
        self.n[ids] += 1
        self.agree[ids] += a
        self.w[ids] += w
        self.w_agree[ids] += w * a
        self.m1[ids] += m
        self.m2[ids] += m * m
        self.p1[ids] += p
        self.p2[ids] += p * p

    def result(self):
        """dict num_views, agreement_rate, weighted_agreement_rate, mean_margin, var_margin,
        prob_var [N, C] (per-class variance across views); NaN where num_views == 0 or the
        Gaussian is unsupported (agreement only)."""
        n = self.n.astype(np.float64)
        has = n > 0
        with np.errstate(invalid="ignore", divide="ignore"):
            mean_m = np.where(has, self.m1 / n, np.nan)
            var_m = np.where(has, np.maximum(self.m2 / n - mean_m ** 2, 0.0), np.nan)
            pm = self.p1 / n[:, None]
            pvar = np.where(has[:, None], np.maximum(self.p2 / n[:, None] - pm ** 2, 0.0), np.nan)
            valid = has & (self.pred >= 0)
            agree = np.where(valid, self.agree / n, np.nan)
            w_agree = np.where(valid & (self.w > 0), self.w_agree / self.w, np.nan)
        return {"num_views": self.n.copy(), "agreement_rate": agree, "weighted_agreement_rate": w_agree,
                "mean_margin": mean_m, "var_margin": var_m, "prob_var": pvar}


def _stats(x):
    """count / mean / median / p10 / p90 of the finite values of x (None when empty)."""
    x = np.asarray(x, dtype=np.float64)
    x = x[np.isfinite(x)]
    if not x.size:
        return {"count": 0, "mean": None, "median": None, "p10": None, "p90": None}
    return {"count": int(x.size), "mean": float(x.mean()), "median": float(np.median(x)),
            "p10": float(np.percentile(x, 10)), "p90": float(np.percentile(x, 90))}


def summary_statistics(sem, cons, max_views):
    """Per-class counts and distributions (class_histogram) and consistency statistics.

    Args:
        sem: class_probabilities output.
        cons: ViewConsistency.result() or None.
        max_views: number of cameras (upper bound of the view-support histogram).

    Returns:
        (class_histogram dict, consistency_stats dict).
    """
    pred = sem["predicted_class"]
    hist = {"gaussians": int(len(pred)), "unsupported": int((pred < 0).sum()), "classes": {}}
    cstats = {"note": "agreement / margins of per-view observation probabilities (softmax of cosines / tau)",
              "classes": {}}
    for k, c in enumerate(CLASS_NAMES):
        s = pred == k
        e = {"count": int(s.sum()), "fraction_of_supported": float(s.sum() / max((pred >= 0).sum(), 1)),
             "confidence": _stats(sem["confidence"][s]), "entropy": _stats(sem["entropy"][s])}
        if cons is not None:
            nv = cons["num_views"][s]
            e["agreement_rate"] = _stats(cons["agreement_rate"][s])
            e["views_histogram"] = np.bincount(nv, minlength=max_views + 1)[:max_views + 1].tolist()
            cstats["classes"][c] = {"agreement_rate": _stats(cons["agreement_rate"][s]),
                                    "weighted_agreement_rate": _stats(cons["weighted_agreement_rate"][s]),
                                    "mean_margin": _stats(cons["mean_margin"][s]),
                                    "var_margin": _stats(cons["var_margin"][s]),
                                    "num_views": _stats(nv.astype(np.float64))}
        hist["classes"][c] = e
    if cons is not None:
        sup = pred >= 0
        cstats["all_supported"] = {"agreement_rate": _stats(cons["agreement_rate"][sup]),
                                   "weighted_agreement_rate": _stats(cons["weighted_agreement_rate"][sup]),
                                   "mean_margin": _stats(cons["mean_margin"][sup]),
                                   "num_views": _stats(cons["num_views"][sup].astype(np.float64)),
                                   "supported_without_retained_view": int((sup & (cons["num_views"] == 0)).sum())}
    return hist, cstats
