"""Contact diagnosis table of a contrastive_mv extraction (contact refinement spec section 3, M0).

Thin CLI over fruit3dgspp.contact_diagnosis. Reads only inference artifacts (instance_affinity.npz, partition.npz,
the pair-evidence and observation caches, the interior signatures when present, contact.npz of a contact run)
and optionally the evaluation-only proxy edge labels written by tools/edge_reference_labels.py. No GPU needed.

  PYTHONPATH=.:src python tools/contact_diagnosis.py --out R --object-id obj_contrastive_mv_... \
      [--edge-reference R/agreement/edge_reference__dev__obj_....npz] [--partition coarse|final] [--json path]

--partition coarse diagnoses the coarse (pre-refinement) partition of a contact run (contact.npz), final the
exported one. The edge reference must have been built on the same edge list (same pair-evidence cache).
"""

import argparse
import glob
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [ROOT, os.path.join(ROOT, "src")]


def parse_args(argv=None):
    """Command-line arguments."""
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", default=os.path.join(ROOT, "configs", "fruit3dgspp", "contrastive_mv.yaml"))
    p.add_argument("--set", nargs="*", default=[], help="config overrides (evidence gates of the diagnosis)")
    p.add_argument("--out", required=True)
    p.add_argument("--object-id", required=True)
    p.add_argument("--edge-reference", default="", help="evaluation-only proxy edge labels (npz)")
    p.add_argument("--partition", default="final", choices=("final", "coarse"))
    p.add_argument("--json", default="", help="write the table here (default: <object dir>/contact_diagnosis_"
                                              "<partition>.json)")
    return p.parse_args(argv)


def _load_dir(d):
    """List of per-view npz dicts of a cache folder (sorted file names)."""
    import numpy as np
    out = []
    for f in sorted(glob.glob(os.path.join(d, "views", "*.npz"))):
        with np.load(f) as z:
            out.append({k: z[k] for k in z.files})
    return out


def main(argv=None):
    """Build and print the diagnosis table."""
    a = parse_args(argv)
    import numpy as np
    from fruit3dgspp import contact_diagnosis as CD
    from fruit3dgspp.config import load_config
    from fruit3dgspp.io import read_json, write_json
    from fruit3dgspp.mask_agreement import reference_edge_labels
    from fruit3dgspp.object_extraction import objects_dir
    from fruit3dgspp.reasoning.contrastive_mv import EVIDENCE_KEYS, load_pairs
    cfg = load_config(a.config, a.set)
    ev = dict(cfg["contrastive_mv"])
    ev.update({k: cfg["contact_refine"][k] for k in EVIDENCE_KEYS})
    od = objects_dir(a.out, a.object_id)
    rec = read_json(os.path.join(od, "objects.json"))
    seg = rec["segmentation"]
    with np.load(os.path.join(od, "instance_affinity.npz")) as z:
        edges = {k: z[k] for k in z.files}
    with np.load(os.path.join(od, "partition.npz")) as z:
        inst = z["instance_final"]
    if a.partition == "coarse":
        with np.load(os.path.join(od, "contact.npz")) as z:
            inst = z["coarse_instance"]
    if "base_cost" not in edges:                         # artifacts written before base_cost was exported
        from fruit3dgspp.reasoning.signed_affinity import signed_cost
        edges["base_cost"] = signed_cost(edges["affinity"])
    pairs = load_pairs(seg["pair_evidence_file"]["path"])
    if not (np.array_equal(pairs["i"], edges["i"]) and np.array_equal(pairs["j"], edges["j"])):
        raise SystemExit("pair-evidence cache does not match the extraction's edge list")
    evd = pairs["evidence"]
    for k in ("observed_views", "views_all", "pos_bins_all", "neg_bins_all"):
        edges[k] = evd[k]
    edges["ambiguous_views"] = evd.get("ambiguous_views")
    odir = os.path.dirname(seg["pair_evidence_file"]["path"])
    views = _load_dir(odir)
    interiors = None
    if seg.get("interior"):
        interiors = _load_dir(seg["interior"]["path"])
        if len(interiors) != len(views):
            interiors = None
    n = len(inst)
    nd = CD.node_dominance(views, n, ev, interiors)
    ref = None
    if a.edge_reference:
        with np.load(a.edge_reference) as z:
            if not (np.array_equal(z["i"], edges["i"]) and np.array_equal(z["j"], edges["j"])):
                raise SystemExit("edge reference was built on another edge list")
            ref = reference_edge_labels(z["n_same"], z["n_diff"])
    distinct = CD.distinct_interior_views(views, interiors, edges["i"], edges["j"], n, ev) \
        if interiors is not None else None
    contact = seg.get("contact") if a.partition == "coarse" else None
    res = CD.diagnose(edges, inst, nd, ev, ref, distinct, contact)
    res.update(object_id=a.object_id, partition=a.partition, edge_reference=a.edge_reference or None,
               note="proxy edge labels of an UNVERIFIED reference (evaluation only)" if ref is not None else None)
    path = a.json or os.path.join(od, "contact_diagnosis_{}.json".format(a.partition))
    write_json(path, res)
    keys = ("edges", "local", "cosine_median", "base_cost_median", "effective_cost_median", "base_cost_negative_share",
            "informative_views_median", "ambiguous_views_median", "endpoint_min_certainty_median",
            "ambiguous_endpoint_share", "endpoint_min_interior_anchor_share_median")
    print("| population | " + " | ".join(keys) + " | SAME / DIFF / hard |")
    print("|---" * (len(keys) + 2) + "|")
    for name, p in res["populations"].items():
        vals = ["-" if p.get(k) is None else ("%.3f" % p[k] if isinstance(p[k], float) else str(p[k])) for k in keys]
        print("| {} | {} | {} / {} / {} |".format(name, " | ".join(vals), p["labels"]["same"],
                                                  p["labels"]["different"], p["labels"]["hard"]))
    if "separability" in res:
        print(json.dumps(res["separability"], indent=1))
        print("unknown reasons of merged edges:", res["populations"]["merged"]["unknown_reasons"])
    print("written", path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
