"""Evaluation (Section 14) -- the ONLY module that reads ground truth.

Ground truth lives in an explicit, evaluation-only folder given to the
`evaluate` command (never to any other stage):

  <gt>/provenance.json   REQUIRED: {"source": ..., "evaluation_only": true, ...}
                         (who/what produced the annotations; e.g. "dataset
                         masks used for legacy training; origin not verified")
  <gt>/gt_3d.npz         optional: semantic [N] int8 (1 fruit, 0 not, -1 unlabelled),
                         instance [N] int64 (-1 none), geometry_hash (str)
  <gt>/semantic/<stem>.png   optional 2D: >0 = fruit (visible-mask annotation)
  <gt>/instance/<stem>.png   optional 2D: instance ids, 0 = background
  <gt>/ignore/<stem>.png     optional 2D: >0 = ignored pixels
  <gt>/gt_centers.json   optional: {"centers": [[x,y,z],...], "frame": ...,
                         "metric": bool}

Metrics are computed only for what exists; everything else is reported as
missing (None with a reason). 2D metrics are visible-mask metrics in the
evaluated views and are never called 3D IoU. Internal relevance is never
treated as a calibrated probability.
"""

import os

import numpy as np


# ------------------------------------------------------------------ helpers

def _iou_matrix(pred, gt):
    """IoU between every predicted and GT instance (labels >= 0).

    Returns (iou [P, G], pred_ids, gt_ids, intersection [P, G], pred sizes, gt sizes).
    """
    pids = np.unique(pred[pred >= 0])
    gids = np.unique(gt[gt >= 0])
    if pids.size == 0 or gids.size == 0:
        return np.zeros((pids.size, gids.size)), pids, gids, np.zeros((pids.size, gids.size)), \
            np.array([(pred == p).sum() for p in pids]), np.array([(gt == g).sum() for g in gids])
    pi = np.searchsorted(pids, pred)
    gi = np.searchsorted(gids, gt)
    both = (pred >= 0) & (gt >= 0)
    inter = np.zeros((pids.size, gids.size))
    np.add.at(inter, (pi[both], gi[both]), 1)
    ps = np.array([(pred == p).sum() for p in pids], dtype=np.float64)
    gs = np.array([(gt == g).sum() for g in gids], dtype=np.float64)
    union = ps[:, None] + gs[None, :] - inter
    return inter / np.maximum(union, 1), pids, gids, inter, ps, gs


def _hungarian(cost):
    from scipy.optimize import linear_sum_assignment
    return linear_sum_assignment(cost)


# ------------------------------------------------------------------ semantic

def semantic_metrics(pred_fg, pred_known, gt_semantic):
    """3D (or pixel) semantic precision / recall / IoU on labelled elements.

    Unknown predictions count as "not fruit" for the scores; the fraction of
    labelled elements that were unknown is reported separately.
    """
    lab = gt_semantic >= 0
    g = gt_semantic[lab] == 1
    p = pred_fg[lab] & pred_known[lab]
    tp, fp, fn = int((p & g).sum()), int((p & ~g).sum()), int((~p & g).sum())
    return {"labelled": int(lab.sum()), "tp": tp, "fp": fp, "fn": fn,
            "precision": tp / (tp + fp) if tp + fp else None, "recall": tp / (tp + fn) if tp + fn else None,
            "iou": tp / (tp + fp + fn) if tp + fp + fn else None,
            "unknown_fraction_of_labelled": float((~pred_known[lab]).mean()) if lab.any() else None,
            "leakage_fraction_of_background": float(p[~g].mean()) if (~g).any() else None}


# ------------------------------------------------------------------ instances

def instance_metrics(pred, gt, scores=None, iou_threshold=0.5, merge_cover=0.5, split_cover=0.2):
    """Instance metrics with threshold-constrained one-to-one matching.

    Args:
        pred, gt: [M] instance labels (-1 none) on the same elements.
        scores: {pred id: confidence} for AP ranking (default: size).

    Returns dict: tp/fp/fn, precision, recall, F1, PQ/SQ/RQ, AP@iou_threshold,
    merges (pred covering > merge_cover of >= 2 GT), splits (GT with >= 2
    preds each covering >= split_cover of it), count error, noise fraction
    (GT instance elements without any prediction), and the historical
    unconstrained Hungarian mean IoU (labelled as such).
    """
    iou, pids, gids, inter, ps, gs = _iou_matrix(pred, gt)
    out = {"pred_instances": int(pids.size), "gt_instances": int(gids.size), "iou_threshold": iou_threshold}
    if gids.size == 0:
        out["status"] = "NO_GT_INSTANCES"
        return out
    tp_pairs = []
    if pids.size:
        r, c = _hungarian(-iou)
        tp_pairs = [(a, b) for a, b in zip(r, c) if iou[a, b] >= iou_threshold]
    tp = len(tp_pairs)
    fp, fn = int(pids.size - tp), int(gids.size - tp)
    out.update(tp=tp, fp=fp, fn=fn, precision=tp / pids.size if pids.size else None, recall=tp / gids.size,
               f1=2 * tp / (pids.size + gids.size) if pids.size + gids.size else None)
    sq = float(np.mean([iou[a, b] for a, b in tp_pairs])) if tp else 0.0
    rq = tp / (tp + 0.5 * fp + 0.5 * fn)
    out.update(sq=sq, rq=rq, pq=sq * rq)
    # AP at the threshold: rank predictions by score, greedy match to unmatched GT
    if pids.size:
        sc = np.array([scores.get(int(p), 0.0) if scores else ps[k] for k, p in enumerate(pids)], dtype=np.float64)
        order = np.argsort(-sc, kind="stable")
        used = np.zeros(gids.size, dtype=bool)
        hits = []
        for k in order:
            cand = np.where(~used, iou[k], -1)
            b = int(np.argmax(cand))
            if cand[b] >= iou_threshold:
                used[b] = True
                hits.append(1)
            else:
                hits.append(0)
        hits = np.array(hits)
        tpc = np.cumsum(hits)
        prec = tpc / np.arange(1, len(hits) + 1)
        rec = tpc / gids.size
        # all-point interpolated AP
        mprec = np.concatenate([[0], prec, [0]])
        mrec = np.concatenate([[0], rec, [rec[-1] if len(rec) else 0]])
        for k in range(len(mprec) - 2, -1, -1):
            mprec[k] = max(mprec[k], mprec[k + 1])
        out["ap"] = float(np.sum((mrec[1:] - mrec[:-1]) * mprec[1:]))
        out["ap_ranking"] = "provided scores" if scores else "instance size"
        cover_gt = inter / np.maximum(gs[None, :], 1)                      # fraction of each GT in each pred
        out["merges"] = int(((cover_gt > merge_cover).sum(axis=1) >= 2).sum())
        out["splits"] = int(((cover_gt >= split_cover).sum(axis=0) >= 2).sum())
        r, c = _hungarian(-iou)
        out["historical_unconstrained_hungarian_mean_iou"] = float(iou[r, c].sum() / gids.size)
    else:
        out.update(ap=0.0, merges=0, splits=0, historical_unconstrained_hungarian_mean_iou=0.0)
    gt_elems = gt >= 0
    out["noise_fraction_of_gt_instance_elements"] = float((pred[gt_elems] < 0).mean())
    out["count_abs_error"] = abs(int(pids.size) - int(gids.size))
    out["count_rel_error"] = abs(int(pids.size) - int(gids.size)) / float(gids.size)
    return out


# ------------------------------------------------------------------ localisation

def pool_view_metrics(per_view):
    """Pool per-view 2D records (stage_evaluate) over a set of views.

    Semantic: TP/FP/FN summed over views, then IoU / precision / recall
    (pooled, not a mean of per-view ratios). Instances: per-view one-to-one
    matches summed (tp/fp/fn, predicted and reference instance counts, merges,
    splits) with pooled precision / recall / F1, and the mean per-view PQ.

    Args:
        per_view: list of dicts with optional keys semantic_2d_raw,
            semantic_2d_refined (semantic_metrics) and instances_2d
            (instance_metrics).

    Returns:
        dict keyed like the per-view records; keys absent from every view are
        omitted.
    """
    out = {}
    for key in ("semantic_2d_refined", "semantic_2d_raw"):
        vals = [r[key] for r in per_view if key in r]
        if vals:
            tp, fp, fn = (sum(v[k] for v in vals) for k in ("tp", "fp", "fn"))
            out[key] = {"views": len(vals), "iou_pooled": tp / max(tp + fp + fn, 1),
                        "precision_pooled": tp / max(tp + fp, 1), "recall_pooled": tp / max(tp + fn, 1)}
    vals = [r["instances_2d"] for r in per_view if "instances_2d" in r]
    if vals:
        tp, fp, fn = (int(sum(v[k] for v in vals)) for k in ("tp", "fp", "fn"))
        p, r = tp / max(tp + fp, 1), tp / max(tp + fn, 1)
        out["instances_2d"] = {"views": len(vals), "tp": tp, "fp": fp, "fn": fn,
                               "pred_instances": int(sum(v["pred_instances"] for v in vals)),
                               "reference_instances": int(sum(v["gt_instances"] for v in vals)),
                               "merges": int(sum(v["merges"] for v in vals)),
                               "splits": int(sum(v["splits"] for v in vals)),
                               "precision_pooled": p, "recall_pooled": r,
                               "f1_pooled": 2 * p * r / max(p + r, 1e-12),
                               "pq_mean_over_views": float(np.mean([v["pq"] for v in vals]))}
    return out


def localization_metrics(pred_centers, gt_centers, tolerances, metric):
    """One-to-one centre matching (Hungarian on distance, gated by the largest tolerance).

    Returns distance statistics of matched pairs and precision / recall at
    each tolerance. Units: metres only when `metric` is True, otherwise
    reconstruction units (reported).
    """
    P = np.asarray(pred_centers, dtype=np.float64).reshape(-1, 3)
    G = np.asarray(gt_centers, dtype=np.float64).reshape(-1, 3)
    out = {"units": "metres" if metric else "reconstruction units (NOT metric)", "pred": len(P), "gt": len(G)}
    if len(P) == 0 or len(G) == 0:
        out["status"] = "EMPTY"
        return out
    D = np.linalg.norm(P[:, None] - G[None], axis=2)
    r, c = _hungarian(D)
    d = D[r, c]
    out.update(matched=len(d), median_error=float(np.median(d)), mean_error=float(d.mean()),
               error_quantiles={str(q): float(np.quantile(d, q)) for q in (0.25, 0.5, 0.75, 0.9)})
    out["at_tolerance"] = {}
    for t in tolerances:
        tp = int((d <= t).sum())
        out["at_tolerance"][str(t)] = {"tp": tp, "precision": tp / len(P), "recall": tp / len(G)}
    return out


# ------------------------------------------------------------------ uncertainty

def coverage_accuracy(confidence, correct, quantiles=(0.25, 0.5, 0.75, 1.0)):
    """Accuracy of the most confident fraction q of elements, for each q."""
    order = np.argsort(-np.asarray(confidence, dtype=np.float64), kind="stable")
    c = np.asarray(correct, dtype=bool)[order]
    out = {}
    for q in quantiles:
        n = max(1, int(round(q * len(c))))
        out[str(q)] = float(c[:n].mean()) if len(c) else None
    return out


# ------------------------------------------------------------------ 2D

def boundary_f_score(pred, gt, tolerance_px=2):
    """Boundary F-score of two binary masks with a pixel tolerance."""
    from scipy.ndimage import binary_erosion, distance_transform_edt

    def boundary(m):
        return m & ~binary_erosion(m)
    bp, bg = boundary(pred), boundary(gt)
    if not bp.any() and not bg.any():
        return {"f": 1.0, "precision": 1.0, "recall": 1.0}
    if not bp.any() or not bg.any():
        return {"f": 0.0, "precision": 0.0 if bp.any() else None, "recall": 0.0 if bg.any() else None}
    dg = distance_transform_edt(~bg)
    dp = distance_transform_edt(~bp)
    prec = float((dg[bp] <= tolerance_px).mean())
    rec = float((dp[bg] <= tolerance_px).mean())
    return {"f": 2 * prec * rec / (prec + rec) if prec + rec else 0.0, "precision": prec, "recall": rec}


def load_gt(gt_dir):
    """Provenance + whichever GT parts exist (paths only for 2D)."""
    prov_path = os.path.join(gt_dir, "provenance.json")
    if not os.path.exists(prov_path):
        raise ValueError("ground truth needs {} stating where the annotations come from".format(prov_path))
    import json
    with open(prov_path) as f:
        prov = json.load(f)
    if not prov.get("evaluation_only", False):
        raise ValueError("provenance.json must declare evaluation_only: true")
    gt = {"provenance": prov}
    p3 = os.path.join(gt_dir, "gt_3d.npz")
    if os.path.exists(p3):
        gt["gt_3d"] = dict(np.load(p3, allow_pickle=False))
    for kind in ("semantic", "instance", "ignore"):
        d = os.path.join(gt_dir, kind)
        if os.path.isdir(d):
            gt[kind + "_2d"] = {os.path.splitext(f)[0]: os.path.join(d, f) for f in sorted(os.listdir(d))}
    pc = os.path.join(gt_dir, "gt_centers.json")
    if os.path.exists(pc):
        with open(pc) as f:
            gt["centers"] = json.load(f)
    return gt


def read_label_png(path, shape=None):
    """Integer label image, resized with nearest neighbour to `shape` (H, W) if given."""
    from PIL import Image
    with Image.open(path) as im:
        if shape is not None and (im.size[1], im.size[0]) != tuple(shape):
            im = im.resize((shape[1], shape[0]), Image.NEAREST)
        a = np.asarray(im)
    if a.ndim == 3:
        a = a[..., 0]
    return a.astype(np.int64)
