"""Contact diagnosis of a contrastive_mv extraction (contact refinement spec section 3, M0).

Stratifies the ROI graph edges of a finished contrastive_mv extraction by type, scale-free distance, embedding
cosine, base (balanced, unshifted) and effective signed cost, multi-view support (observed / informative /
ambiguous views, evidence bins), endpoint dominance (conditional p1, certainty, entropy and known mass of the
cached per-view observations, interior-anchor share when interior signatures exist), pseudo-label and its reason,
and position relative to the predicted instances. Inference artifacts only; the optional proxy edge labels of an
external reference (mask_agreement.reference_edge_labels, evaluation only) add the within-fruit /
between-fruit / merged populations and separability measures. Nothing here feeds back into any stage.
"""

import numpy as np


def node_dominance(views, n, ev, interiors=None):
    """Per-node medians over the views where the node passes the observation gates: p1, certainty, entropy, k
    (cached q) and the share of those views where it is an interior anchor (needs interiors) -> dict of [n]."""
    from fruit3dgspp.reasoning import interior_evidence as IE
    from fruit3dgspp.reasoning.instance_pair_evidence import _csr
    zmax = np.zeros(n)
    for v in views:
        np.maximum.at(zmax, v["z_idx"], v["z"].astype(np.float64))
    cols = {k: [] for k in ("p1", "certainty", "entropy", "k")}
    anc = np.zeros(n)
    obs_n = np.zeros(n)
    for t, v in enumerate(views):
        z = np.zeros(n)
        z[v["z_idx"]] = v["z"]
        om = np.where(zmax > 0, z / np.where(zmax > 0, zmax, 1.0), 0.0)
        d = IE.conditional_dominance(_csr(v, n))
        obs = (z >= ev["observation_min_mass"]) & (om >= ev["observation_min_omega"]) & \
            (d["k"] >= ev["observation_min_known"])
        for k in cols:
            cols[k].append(np.where(obs, d[k], np.nan).astype(np.float32))
        obs_n += obs
        if interiors is not None:
            dI = IE.conditional_dominance(IE.interior_csr(interiors[t], n, v["n_regions"]))
            anc += IE.interior_anchor_flags(z, om, dI, ev) & obs
    out = {}
    with np.errstate(all="ignore"):
        for k, c in cols.items():
            out[k] = np.nanmedian(np.stack(c), axis=0) if c else np.full(n, np.nan)
    out["observed_views"] = obs_n
    out["interior_anchor_share"] = np.where(obs_n > 0, anc / np.maximum(obs_n, 1), np.nan) \
        if interiors is not None else None
    return out


def _med(x):
    """Median of the finite values (None when none)."""
    x = np.asarray(x, np.float64)
    x = x[np.isfinite(x)]
    return float(np.median(x)) if x.size else None


def population(m, edges, nd, ev):
    """Summary of the edges selected by m (dict of medians, counts, label / reason distribution)."""
    from fruit3dgspp.reasoning.instance_pair_evidence import REASON
    i, j = edges["i"][m], edges["j"][m]

    def lo(a):
        """Value of the weaker endpoint of each selected edge."""
        return np.fmin(a[i], a[j])
    gate = ev["positive_gate_margin"]
    out = {"edges": int(m.sum()), "local": int((edges["type"][m] == 0).sum()),
           "lifted": int((edges["type"][m] == 1).sum()), "distance_median": _med(edges["distance"][m]),
           "cosine_median": _med(edges["cosine"][m]), "base_cost_median": _med(edges["base_cost"][m]),
           "effective_cost_median": _med(edges["signed_cost"][m]),
           "shift_median": _med(edges["signed_cost"][m] - edges["base_cost"][m]),
           "base_cost_negative_share": float((edges["base_cost"][m] < 0).mean()) if m.any() else None,
           "effective_cost_negative_share": float((edges["signed_cost"][m] < 0).mean()) if m.any() else None,
           "observed_views_median": _med(edges["observed_views"][m]),
           "informative_views_median": _med(edges["views_all"][m]),
           "ambiguous_views_median": _med(edges["ambiguous_views"][m]) if edges.get("ambiguous_views") is not None
           else None,
           "positive_bins_median": _med(edges["pos_bins_all"][m]),
           "negative_bins_median": _med(edges["neg_bins_all"][m]),
           "endpoint_min_p1_median": _med(lo(nd["p1"])), "endpoint_min_certainty_median": _med(lo(nd["certainty"])),
           "endpoint_max_entropy_median": _med(np.fmax(nd["entropy"][i], nd["entropy"][j])),
           "endpoint_min_known_median": _med(lo(nd["k"])),
           "ambiguous_endpoint_share": float((lo(nd["certainty"]) < gate).mean()) if m.any() else None,
           "labels": {"same": int((edges["pseudo_label"][m] == 1).sum()),
                      "different": int((edges["pseudo_label"][m] == -1).sum()),
                      "hard": int(edges["hard"][m].sum())},
           "unknown_reasons": {REASON[k]: int(((edges["pseudo_label"][m] == 0) &
                                               (edges["unknown_reason"][m] == k)).sum()) for k in REASON if k}}
    if nd.get("interior_anchor_share") is not None:
        out["endpoint_min_interior_anchor_share_median"] = _med(lo(nd["interior_anchor_share"]))
    return out


def distinct_interior_views(views, interiors, ei, ej, n, ev):
    """Per edge: number of views where both endpoints are interior anchors of DISTINCT proposals, and of the
    same proposal (interior signatures required) -> (n_distinct [E], n_same [E])."""
    from fruit3dgspp.reasoning import interior_evidence as IE
    zmax = np.zeros(n)
    for v in views:
        np.maximum.at(zmax, v["z_idx"], v["z"].astype(np.float64))
    nd_, ns_ = np.zeros(len(ei), np.int64), np.zeros(len(ei), np.int64)
    for v, iv in zip(views, interiors):
        z = np.zeros(n)
        z[v["z_idx"]] = v["z"]
        om = np.where(zmax > 0, z / np.where(zmax > 0, zmax, 1.0), 0.0)
        dI = IE.conditional_dominance(IE.interior_csr(iv, n, v["n_regions"]))
        a = IE.interior_anchor_flags(z, om, dI, ev)
        both = a[ei] & a[ej]
        ns_ += both & (dI["r1"][ei] == dI["r1"][ej])
        nd_ += both & (dI["r1"][ei] != dI["r1"][ej])
    return nd_, ns_


def diagnose(edges, inst, nd, ev, ref=None, distinct=None, contact=None):
    """Diagnosis table (dict) of one extraction.

    edges: dict of edge arrays (instance_affinity + pair-evidence counts); inst [n] final instances; nd:
    node_dominance; ref: optional proxy edge labels [E] (+1 / -1 / 0, evaluation only); distinct: optional
    distinct_interior_views result; contact: optional contact-refinement info (relations of the coarse objects).
    """
    from fruit3dgspp.reasoning.signed_affinity import auc
    i, j = edges["i"], edges["j"]
    asg = (inst[i] >= 0) & (inst[j] >= 0)
    inside = asg & (inst[i] == inst[j])
    pops = {"all": np.ones(len(i), bool), "inside_instance": inside, "between_instances": asg & ~inside,
            "touching_unresolved": (inst[i] >= 0) != (inst[j] >= 0)}
    out = {"populations": {}}
    if ref is not None:
        pops.update(reference_same=ref == 1, reference_different=ref == -1, merged=(ref == -1) & inside,
                    correctly_cut=(ref == -1) & asg & ~inside, split=(ref == 1) & asg & ~inside)
    for k, m in pops.items():
        out["populations"][k] = population(m, edges, nd, ev)
    if ref is not None:
        loc = edges["type"] == 0
        y_diff = (ref == -1) & loc
        y_same = (ref == 1) & loc
        sel = y_diff | y_same
        sep = {}
        for name, score in (("cosine", edges["cosine"]), ("base_cost", edges["base_cost"]),
                            ("effective_cost", edges["signed_cost"])):
            sep[name + "_auc_same_vs_different"] = auc(score[sel], y_same[sel])
            mg = (ref == -1) & inside & loc
            sep[name + "_merge_edges_below_zero"] = float((score[mg] < 0).mean()) if mg.any() else None
        if distinct is not None:
            nd_, ns_ = distinct
            mg = (ref == -1) & inside
            sep["merge_edges_with_distinct_interior_view"] = float((nd_[mg] > 0).mean()) if mg.any() else None
            sep["merge_edges_with_same_interior_view"] = float((ns_[mg] > 0).mean()) if mg.any() else None
            ws = (ref == 1) & inside
            sep["within_fruit_edges_with_distinct_interior_view"] = float((nd_[ws] > 0).mean()) if ws.any() else None
        merged_objects = np.unique(inst[i[(ref == -1) & inside]])
        out["merged_objects"] = int(len(merged_objects))
        if contact is not None:
            rels = contact.get("relation_records", [])
            diff_obj = set(int(r["object"]) for r in rels if r["label"] == -1)
            sep["merged_objects_with_different_anchor_relation"] = \
                float(np.mean([int(o) in diff_obj for o in merged_objects])) if len(merged_objects) else None
            allo = np.unique(inst[inst >= 0])
            other = [o for o in allo if o not in set(merged_objects.tolist())]
            sep["other_objects_with_different_anchor_relation"] = \
                float(np.mean([int(o) in diff_obj for o in other])) if other else None
        out["separability"] = sep
    return out
