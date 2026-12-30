"""Agreement of 3D fruit labels / objects with an external 2D mask reference, per rendered view (evaluation only).

The reference is read here and nowhere else in the pipeline: a folder of binary semantic masks
(<stem>.png, nonzero = fruit) and optionally a folder of instance masks (<stem>_instance_<i>.png, nonzero = the
instance). On tree01 these are the loopmap Grounded-SAM 2 "apple" masks: ANOTHER MODEL'S OUTPUT, not ground
truth, so every number measures agreement with that model, never accuracy.

Per view (render size = the camera's):
  semantic  hard four-class render of the semantic field (debug_field.class_render: per-pixel argmax of the
            composited one-hot classes); pred fruit = class target_fruit. Pixel tp / fp / fn, precision, recall,
            IoU against the binary reference.
  objects   per-pixel object id of largest composited weight (visualization.render_label_map, min_weight 0.5);
            the union of objects is scored like the semantic mask, the ids with evaluation.instance_metrics
            (one-to-one matching at IoU >= 0.5) against the reference instances.
Pooled numbers sum tp / fp / fn over the views (pixel and instance), so large views weigh more.
"""

import os

import numpy as np

from fruit3dgspp.reasoning import semantic_classes as SC


def select_views(names, every=0, offset=0, explicit=(), exclude=()):
    """Sorted view names to score: `explicit` if given, else every `every`-th of the sorted names from `offset`.

    exclude: names never scored (e.g. views used to choose settings). Raises ValueError for unknown names.
    """
    names = sorted(names)
    unknown = sorted(set(explicit) - set(names)) + sorted(set(exclude) - set(names))
    if unknown:
        raise ValueError("unknown views: {}".format(unknown[:5]))
    sel = list(explicit) if explicit else (names[offset::every] if every > 0 else names)
    return sorted(n for n in sel if n not in set(exclude))


def reference_instances(instance_dir, stem, shape):
    """[H, W] int64 instance image of one view (-1 none) from <stem>_instance_<i>.png files; overlaps keep the
    smaller instance (assigned last)."""
    from fruit3dgspp.evaluation import read_label_png
    out = np.full(shape, -1, np.int64)
    if not instance_dir:
        return out
    pre = stem + "_instance_"
    files = sorted(f for f in os.listdir(instance_dir) if f.startswith(pre) and f.endswith(".png"))
    masks = [(int(f[len(pre):-4]), read_label_png(os.path.join(instance_dir, f), shape) > 0) for f in files]
    for i, m in sorted(masks, key=lambda t: -int(t[1].sum())):
        out[m] = i
    return out


def pixel_counts(pred, ref):
    """(tp, fp, fn) of two boolean images."""
    return int((pred & ref).sum()), int((pred & ~ref).sum()), int((~pred & ref).sum())


def rates(tp, fp, fn):
    """precision, recall, IoU dict (None where undefined)."""
    return {"tp": tp, "fp": fp, "fn": fn, "precision": tp / (tp + fp) if tp + fp else None,
            "recall": tp / (tp + fn) if tp + fn else None, "iou": tp / (tp + fp + fn) if tp + fp + fn else None}


def view_agreement(cam, gaussians, pipe, ref_fruit, ref_inst, sem=None, inst=None, min_known=0.05):
    """Metrics of one camera (see the module docstring); sem: semantic field arrays or None, inst: [N] object
    ids (-1 none) or None."""
    from fruit3dgspp.debug_field import class_render
    from fruit3dgspp.evaluation import instance_metrics
    from fruit3dgspp.visualization import render_label_map
    rec = {"view": cam.image_name, "reference_fruit_pixels": int(ref_fruit.sum()),
           "reference_instances": int(len(np.unique(ref_inst[ref_inst >= 0])))}
    if sem is not None:
        lab, _ = class_render(cam, gaussians, pipe, sem["class"], sem["valid"], min_known)
        rec["semantic"] = rates(*pixel_counts(lab == SC.CLASS_NAMES.index("target_fruit"), ref_fruit))
    if inst is not None:
        ids = render_label_map(cam, gaussians, pipe, inst, min_weight=0.5)
        rec["objects_as_mask"] = rates(*pixel_counts(ids >= 0, ref_fruit))
        im = instance_metrics(ids.reshape(-1), ref_inst.reshape(-1))
        rec["instances"] = {k: im.get(k) for k in ("pred_instances", "gt_instances", "tp", "fp", "fn", "precision",
                                                   "recall", "f1", "merges", "splits", "sq")}
    return rec


def pool(per_view):
    """Pooled pixel and instance metrics over views (sums of counts)."""
    out = {"views": len(per_view)}
    for key in ("semantic", "objects_as_mask"):
        recs = [v[key] for v in per_view if key in v]
        if recs:
            out[key] = rates(*(sum(r[k] for r in recs) for k in ("tp", "fp", "fn")))
    recs = [v["instances"] for v in per_view if "instances" in v]
    if recs:
        tp, fp, fn = (sum(r[k] for r in recs) for k in ("tp", "fp", "fn"))
        P, G = tp + fp, tp + fn
        out["instances"] = {"tp": tp, "fp": fp, "fn": fn, "precision": tp / P if P else None,
                            "recall": tp / G if G else None, "f1": 2 * tp / (P + G) if P + G else None,
                            "pred_per_view_median": float(np.median([r["pred_instances"] for r in recs])),
                            "reference_per_view_median": float(np.median([r["gt_instances"] for r in recs])),
                            "merges": sum(r["merges"] or 0 for r in recs),
                            "splits": sum(r["splits"] or 0 for r in recs)}
    return out


def node_reference_instances(cam, gaussians, pipe, roi_idx, ref_inst, min_mass=0.5, min_share=0.8, chunk=24):
    """Reference instance of every ROI Gaussian in one view (evaluation only) -> [n] int64 (-1 none).

    With beta_i(p) the exact compositing weight (features.lifting.transpose_render, every contributor), a
    Gaussian takes reference instance k when its total weight is >= min_mass pixel-equivalents, >= min_share of
    it lies inside reference instances and >= min_share inside k. ref_inst: [H, W] int64 (-1 none)."""
    import torch
    from fruit3dgspp.features.lifting import transpose_render
    H, W = ref_inst.shape
    roi = torch.as_tensor(np.asarray(roi_idx, np.int64), device="cuda")
    K = int(ref_inst.max()) + 1
    n = len(roi_idx)
    if K <= 0:
        return np.full(n, -1, np.int64)
    tot = transpose_render(cam, gaussians, pipe, torch.ones(1, H, W, device="cuda"))[roi, 0].cpu().numpy()
    ri = torch.from_numpy(ref_inst).cuda()
    best, arg, inside = np.zeros(n), np.full(n, -1, np.int64), np.zeros(n)
    for c0 in range(0, K, chunk):
        ks = torch.arange(c0, min(K, c0 + chunk), device="cuda")
        w = transpose_render(cam, gaussians, pipe, (ri[None] == ks[:, None, None]).float())[roi].cpu().numpy()
        inside += w.sum(1)
        m = w.max(1) > best
        arg[m] = w.argmax(1)[m] + c0
        best[m] = w.max(1)[m]
    ok = (tot >= min_mass) & (inside >= min_share * tot) & (best >= min_share * tot)
    return np.where(ok, arg, -1)


def reference_edge_counts(node_labels, ei, ej):
    """Per-edge counts over views of (both endpoints in one reference instance, in two distinct ones) from a list
    of node_reference_instances results -> (n_same [E] int32, n_diff [E] int32)."""
    ns, nd = np.zeros(len(ei), np.int32), np.zeros(len(ei), np.int32)
    for lab in node_labels:
        both = (lab[ei] >= 0) & (lab[ej] >= 0)
        ns += both & (lab[ei] == lab[ej])
        nd += both & (lab[ei] != lab[ej])
    return ns, nd


def reference_edge_labels(n_same, n_diff, min_views=2, min_share=0.8):
    """Proxy edge labels (evaluation only): +1 reference-SAME, -1 reference-DIFFERENT, 0 undecided. An edge is
    reference-DIFFERENT when its endpoints fall in distinct reference instances in >= min_views views and in
    >= min_share of the views where both are assigned (SAME symmetrically). Proxy labels of an UNVERIFIED reference
    unless the masks are a verified annotation."""
    n_same, n_diff = np.asarray(n_same), np.asarray(n_diff)
    tot = n_same + n_diff
    d = (n_diff >= min_views) & (n_diff >= min_share * tot)
    s = (n_same >= min_views) & (n_same >= min_share * tot)
    return np.where(d, -1, np.where(s, 1, 0)).astype(np.int8)
