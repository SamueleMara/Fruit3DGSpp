"""Pooled 2D metrics of several queries (text or image prompts) over fixed view subsets.

Reads <run>/metrics.json (stage evaluate) and the queries' query.json; writes
nothing but the requested report. View subsets are a rule on the sorted names
of the evaluated views, fixed before results are seen:

  all   every evaluated view except the query's prompt views (split "prompt")
  even  views at even positions of the sorted list (development views)
  odd   views at odd positions (test views)

Pooling uses fruit3dgspp.evaluation.pool_view_metrics (TP/FP/FN summed over
views). Reported per query and subset: raw semantic IoU / precision / recall,
mean boundary F (2 px) of the raw map, instance P / R / F1 @ IoU 0.5 and mean
PQ. The reference is whatever evaluate used: when it is unverified (Grounded
SAM 2 predictions) the numbers measure AGREEMENT with it, not accuracy.

  python tools/summarize_prompt_runs.py --run R [--queries ID ...] [--out report.md]
"""

import argparse
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, ROOT)

SUBSETS = ("all", "even", "odd")


def view_subsets(names):
    """{subset: set of image names} from the sorted evaluated view names."""
    s = sorted(names)
    return {"all": set(s), "even": set(s[0::2]), "odd": set(s[1::2])}


def summarize_query(qm):
    """{subset: metrics} of one query's metrics.json entry (prompt views excluded)."""
    from fruit3dgspp.evaluation import pool_view_metrics
    views = qm["2d"]["views"]
    subsets = view_subsets([v["image_name"] for v in views])
    out = {}
    for name in SUBSETS:
        sel = [v for v in views if v["image_name"] in subsets[name] and v.get("split") != "prompt"]
        pooled = pool_view_metrics(sel)
        sem = pooled.get("semantic_2d_raw", {})
        inst = pooled.get("instances_2d", {})
        bf = [v["boundary_f_raw"]["f"] for v in sel if "boundary_f_raw" in v]
        out[name] = {"views": len(sel), "iou": sem.get("iou_pooled"), "precision": sem.get("precision_pooled"),
                     "recall": sem.get("recall_pooled"), "boundary_f_mean": float(np.mean(bf)) if bf else None,
                     "inst_precision": inst.get("precision_pooled"), "inst_recall": inst.get("recall_pooled"),
                     "inst_f1": inst.get("f1_pooled"), "pq_mean": inst.get("pq_mean_over_views"),
                     "pred_instances": inst.get("pred_instances"), "ref_instances": inst.get("reference_instances")}
    return out


def matched_baseline(qm_prompt, qm_base):
    """Baseline metrics pooled over exactly the views the prompt query is pooled over.

    Returns {subset: metrics} like summarize_query, computed from the baseline's per-view
    records restricted to the prompt query's non-prompt views of each subset.
    """
    from fruit3dgspp.evaluation import pool_view_metrics
    pv = qm_prompt["2d"]["views"]
    subsets = view_subsets([v["image_name"] for v in pv])
    excluded = {v["image_name"] for v in pv if v.get("split") == "prompt"}
    base_views = qm_base["2d"]["views"]
    out = {}
    for name in SUBSETS:
        keep = subsets[name] - excluded
        sel = [dict(v, split="lifted") for v in base_views if v["image_name"] in keep]
        pooled = pool_view_metrics(sel)
        out[name] = {"iou": pooled.get("semantic_2d_raw", {}).get("iou_pooled"),
                     "inst_f1": pooled.get("instances_2d", {}).get("f1_pooled"), "views": len(sel)}
    return out


def _f(x):
    return "-" if x is None else "{:.3f}".format(x)


def main(argv=None):
    """Print (and optionally write) the report; returns 0."""
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run", required=True)
    p.add_argument("--queries", nargs="*", default=[], help="query ids (default: every evaluated query)")
    p.add_argument("--out", default="", help="write the markdown report here (+ .json next to it)")
    p.add_argument("--baseline", default="", help="query id compared on exactly each query's views "
                   "(adds IoU / instance-F1 differences, prompt - baseline)")
    a = p.parse_args(argv)
    m = json.load(open(os.path.join(a.run, "metrics.json")))["queries"]
    qids = a.queries or sorted(m)
    rows, data = [], {}
    for q in qids:
        if q not in m:
            raise SystemExit("query {} has no metrics in {}".format(q, a.run))
        qj = json.load(open(os.path.join(a.run, "queries", q, "query.json")))
        s = summarize_query(m[q])
        if a.baseline:
            b = matched_baseline(m[q], m[a.baseline])
            for name in SUBSETS:
                s[name]["baseline_iou"], s[name]["baseline_inst_f1"] = b[name]["iou"], b[name]["inst_f1"]
                s[name]["d_iou"] = None if s[name]["iou"] is None or b[name]["iou"] is None else s[name]["iou"] - b[name]["iou"]
                s[name]["d_inst_f1"] = (None if s[name]["inst_f1"] is None or b[name]["inst_f1"] is None
                                        else s[name]["inst_f1"] - b[name]["inst_f1"])
        data[q] = {"prompt_source": qj.get("prompt_source", "text"), "prompt_images": qj.get("prompt_images", []),
                   "prompt_samples": qj.get("prompt_samples"), "targets": qj["targets"],
                   "competitors": qj["competitors"], "reference_status": m[q].get("reference_status"),
                   "subsets": s}
        for name in SUBSETS:
            r = s[name]
            rows.append("| {} | {} | {} | {} | {} | {} / {} | {} | {} ({} / {}) | {} | {} / {} |{}".format(
                q, ",".join(data[q]["prompt_images"]) or "text", name, r["views"], _f(r["iou"]), _f(r["precision"]),
                _f(r["recall"]), _f(r["boundary_f_mean"]), _f(r["inst_f1"]), _f(r["inst_precision"]),
                _f(r["inst_recall"]), _f(r["pq_mean"]), r["pred_instances"], r["ref_instances"],
                " {} | {} |".format(_f(r.get("d_iou")), _f(r.get("d_inst_f1"))) if a.baseline else ""))
    ref = {data[q]["reference_status"] for q in qids}
    md = ["# Prompt runs: pooled 2D metrics", "", "- run: `{}`".format(os.path.abspath(a.run)),
          "- reference: {}".format("; ".join(sorted(str(r) for r in ref))),
          "- subsets: all / even (development) / odd (test) positions of the sorted evaluated views; "
          "prompt views are never pooled", "",
          "| query | prompt | views | n | IoU | P / R | boundary F | inst F1 (P / R) | PQ | 2D inst pred / ref |"
          + (" dIoU vs {0} | dF1 vs {0} |".format(a.baseline) if a.baseline else ""),
          "|---|---|---|---|---|---|---|---|---|---|" + ("---|---|" if a.baseline else "")] + rows
    text = "\n".join(md) + "\n"
    print(text)
    if a.out:
        with open(a.out, "w") as f:
            f.write(text)
        with open(os.path.splitext(a.out)[0] + ".json", "w") as f:
            json.dump(data, f, indent=2)
    return 0


if __name__ == "__main__":
    sys.exit(main())
