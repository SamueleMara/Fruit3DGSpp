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
