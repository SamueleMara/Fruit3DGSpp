"""Per-checkpoint evaluation report for every query (configuration) of a run.

Reads <run>/metrics.v<version>.json (written by `run_fruit3dgspp.py evaluate`;
--metrics-version 1 = the historical metrics.json) and the run manifest, and writes one Markdown report per run. Each configuration is
described from the configuration the stages actually recorded (manifest
entries query/<id> and instances/<id>), not from a hand-written list. Pooled
values are recomputed from the stored per-view records with the production
fruit3dgspp.evaluation.pool_view_metrics, for all views and per view split
(lifted = used by the feature stages, heldout = used by none; runs without a
hold-out have only lifted views).

The reference status recorded by evaluate (provenance verified flag) is
printed at the top of every report: with unverified references (e.g.
Grounded SAM 2 predictions) every number is agreement with that reference,
not accuracy.

  python tools/summarize_evaluation.py --run results/lemons/contrastive_field_clean --label "clean RGB-only" \
      [--out report.md]
"""

import argparse
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))


def describe(stages, qid):
    """Short configuration string of one query id from the recorded stage configs."""
    q = (stages.get("query/" + qid) or {}).get("config") or {}
    i = (stages.get("instances/" + qid) or {}).get("config") or {}
    if not q:
        return "config not recorded"
    parts = ["scales {}".format(q["features"]["scales"]), "field {}".format(q["query"]["field_variant"]),
             "seed margin {:+.2f}".format(q["query"]["positive_margin"]),
             "diffusion {}".format("on" if q["semantic"]["diffusion"] else "off")]
    if i:
        m = i["instances"]["method"]
        parts.append(m + (" ({})".format(i["instances"]["joint_features"]) if m == "hdbscan_joint" else "")
                     + (" growth {}".format("on" if i["signed"]["growth"] else "off") if m == "signed_fragment_merge" else ""))
        fid = (((stages.get("instances/" + qid) or {}).get("info") or {}).get("instance_features") or {}).get("field_id")
        if fid:
            parts.append("field_id " + fid)
    return "; ".join(parts)


def _r(x, fmt="{:.3f}"):
    return "-" if x is None else fmt.format(x)


def summary_row(qid, split, agg, status, n3d):
    """One Markdown table row of pooled metrics."""
    raw, ref, ins = agg.get("semantic_2d_raw", {}), agg.get("semantic_2d_refined", {}), agg.get("instances_2d")
    sem = "{} | {} / {} | {} | {} / {}".format(
        _r(raw.get("iou_pooled")), _r(raw.get("precision_pooled")), _r(raw.get("recall_pooled")),
        _r(ref.get("iou_pooled")), _r(ref.get("precision_pooled")), _r(ref.get("recall_pooled")))
    if ins:
        inst = "{} / {} | {} / {} / {} | {} / {} / {} | {} | {} | {}".format(
            ins.get("pred_detections_2d_pooled"), ins.get("reference_detections_2d_pooled"),
            ins["tp"], ins["fp"], ins["fn"],
            _r(ins["precision_pooled"]), _r(ins["recall_pooled"]), _r(ins["f1_pooled"]),
            _r(ins["pq_mean_over_views"]), ins["merges"], ins["splits"])
    else:
        inst = "- | - | - | - | - | -"
    views = max([v.get("views", 0) for v in (raw, ref)] + [0])
    return "| {} | {} | {} | {} | {} | {} | {} |".format(qid, split, views, status, n3d, sem, inst)


def per_view_table(views):
    """Markdown per-view table of one query."""
    L = ["| view | split | raw IoU / P / R | refined IoU / P / R | boundary F refined | inst pred / ref | "
         "TP / FP / FN | merges | splits |", "|---|---|---|---|---|---|---|---|---|"]
    for v in views:
        def sem(k):
            m = v.get(k)
            if not m:
                return "-"
            tp, fp, fn = m["tp"], m["fp"], m["fn"]
            return "{:.3f} / {:.3f} / {:.3f}".format(tp / max(tp + fp + fn, 1), tp / max(tp + fp, 1), tp / max(tp + fn, 1))
        bf = v.get("boundary_f_refined")
        bf = bf.get("f") if isinstance(bf, dict) else bf
        i = v.get("instances_2d")
        L.append("| {} | {} | {} | {} | {} | {} | {} | {} | {} |".format(
            v["image_name"], v.get("split", "lifted"), sem("semantic_2d_raw"), sem("semantic_2d_refined"),
            _r(bf) if isinstance(bf, (int, float)) else "-",
            "{} / {}".format(i["pred_instances"], i["gt_instances"]) if i else "-",
            "{} / {} / {}".format(i["tp"], i["fp"], i["fn"]) if i else "-",
            i["merges"] if i else "-", i["splits"] if i else "-"))
    return L


def build_report(run, label, metrics_version=None):
    """Markdown text of the report of one run (metrics of one evaluation version; default current)."""
    from fruit3dgspp.evaluation import pool_view_metrics
    from fruit3dgspp.pipeline import metrics_path
    metrics = json.load(open(metrics_path(run, metrics_version)))["queries"]
    stages = json.load(open(os.path.join(run, "manifest.json")))["stages"]
    some = next(iter(metrics.values()))
    prov = some.get("gt_provenance", {})
    status_line = some.get("reference_status") or (
        "verified annotations" if prov.get("verified") else
        "UNVERIFIED diagnostic reference, not ground truth: metrics measure agreement with it")
    L = ["# Evaluation report: {}".format(label), "",
         "- Run folder: `{}`".format(os.path.abspath(run)),
         "- **Reference: {}**".format(status_line),
         "- Reference source: {} (folder `{}`)".format(prov.get("source", "?"), some.get("gt_dir", "?")),
         "- 2D visible-mask metrics on the rendered registered views (not 3D IoU). Semantic and instance values are "
         "pooled over views (sums of TP/FP/FN), PQ is the mean over views. `2D inst pred / ref` are detections "
         "summed over views (one fruit seen in k views counts k times), not fruit counts; "
         "`3D inst` is the number of predicted unique 3D instances.",
         "- split `lifted`: views used by the feature stages; `heldout`: views excluded from all of them "
         "(only present for runs with views.holdout*).", ""]
    hdr = ["| query | split | views | query status | 3D inst | raw IoU | raw P / R | refined IoU | refined P / R | "
           "2D inst pred / ref | TP / FP / FN | inst P / R / F1 | PQ | merges | splits |",
           "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    rows, details = [], []
    for qid in sorted(metrics, key=lambda s: (s.replace("_argmax", "").replace("_heldout", ""), s)):
        m = metrics[qid]
        views = m.get("2d", {}).get("views", [])
        qrec = stages.get("query/" + qid) or {}
        status = qrec.get("status", "?")
        irec = stages.get("instances/" + qid) or {}
        n3d = irec.get("instances", "-") if irec else "-"
        rows.append(summary_row(qid, "all", pool_view_metrics(views), status, n3d))
        splits = sorted({v.get("split", "lifted") for v in views})
        if len(splits) > 1:
            for s in splits:
                rows.append(summary_row(qid, s, pool_view_metrics([v for v in views if v.get("split", "lifted") == s]),
                                        status, n3d))
        details += ["", "### {}".format(qid), "", "Configuration (recorded): " + describe(stages, qid), ""]
        details += per_view_table(views)
    L += ["## Summary", ""] + hdr + rows + ["", "## Per-view results"] + details
    return "\n".join(L) + "\n"


def main(argv=None):
    """CLI entry."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True)
    ap.add_argument("--label", required=True, help="e.g. 'clean RGB-only checkpoint'")
    ap.add_argument("--out", default="", help="default <run>/evaluation_report.md")
    ap.add_argument("--metrics-version", default="", help="evaluation version to read (default: current; "
                    "1 = historical metrics.json)")
    args = ap.parse_args(argv)
    text = build_report(args.run, args.label, args.metrics_version or None)
    out = args.out or os.path.join(args.run, "evaluation_report.md")
    with open(out, "w") as f:
        f.write(text)
    print(out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
