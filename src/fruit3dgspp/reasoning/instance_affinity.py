"""Pairwise instance co-membership evidence on the stored surface graph, and core reconciliation (opt-in M5).

Pure numpy / scipy. Evidence is computed by the MCM parent (object-extract backend mcm, mcm.instance_affinity)
where the per-view region signatures exist, stored aligned with the stored graph edges
(mcm/instance_affinity.npz), and consumed by mcm_grow (edge cue, core reconciliation, unknown recovery).

Co-membership (spec 8.1). m_{i,v,k} = fraction of Gaussian i's visible contribution in view v explained by
regions of RELIABLE candidate object k (non-ambiguous target regions of a cluster that became an object; the
region signature fraction f of the MCM table, bounded by 1 per view). Unknown, composite / ambiguous and
non-object regions contribute nothing: disjoint unlabelled masks are never negative evidence. For a stored
graph edge (i, j) with BOTH endpoints observed in v and weight w_v = min(omega_iv, omega_jv) (contribution
relative to each Gaussian's best view):
    same_v = sum_k min(m_ivk, m_jvk)                          in [0, 1]
    diff_v = sum_{k, l verified different} m_ivk m_jvl        in [0, 1]
("verified different": clusters with a hard cannot-link between their regions; min, not product, for SAME so a
Gaussian half-covered by k contributes at most its share). Aggregated over views:
    S+ = sum_v w_v same_v,  S- = sum_v w_v diff_v,  n = views with evidence (same or diff > 0)
    a_inst = (S+ + alpha) / (S+ + S- + 2 alpha)               (0.5 without evidence)
    r_inst = S / (S + half) * n / (n + 2),  S = S+ + S-        (0 without evidence: the cue is neutral)
    hard = S- >= hard_min_mass and (views with diff > 0) >= hard_min_views and a_inst <= hard_max_affinity.
Each view contributes at most w_v <= 1 to S+ and to S-: a burst of near-identical views adds linearly, it is not
re-weighted here (limitation; the reliability saturates).
"""

import numpy as np

EPS_EVIDENCE = 1e-6


def band_edges(gi, gj, sem_class, valid, p_target):
    """Indices of stored edges whose endpoints are both in the fruit / unknown band (class target, or unknown with
    a valid feature and a finite target probability)."""
    c = np.asarray(sem_class)
    band = (c == 1) | ((c < 0) & np.asarray(valid, bool) & np.isfinite(np.asarray(p_target, np.float64)))
    return np.nonzero(band[gi] & band[gj])[0]


def verified_different(n_clusters, a, b, status, cluster, hard_status=2):
    """[C, C] 0/1 csr of cluster pairs with a hard cannot-link (status == hard_status) between their regions."""
    from scipy import sparse
    sel = np.asarray(status) == hard_status
    ca, cb = cluster[np.asarray(a)[sel]], cluster[np.asarray(b)[sel]]
    ok = (ca >= 0) & (cb >= 0) & (ca != cb)
    r, c = np.r_[ca[ok], cb[ok]], np.r_[cb[ok], ca[ok]]
    D = sparse.csr_matrix((np.ones(len(r)), (r, c)), shape=(n_clusters, n_clusters))
    D.data[:] = 1.0
    return D


def comembership_evidence(table, vc, cluster, ambiguous, object_clusters, D, gi, gj, edges, log=None):
    """Per-edge S+, S-, view counts over the selected stored edges (module doc).

    Args:
        table: mcm_instances.RegionTable (rows in view order); vc: ViewContributions (omega, observability);
        cluster [n_regions] candidate cluster (-1 none); ambiguous [n_regions]; object_clusters: cluster ids that
        became objects; D: verified_different over cluster ids; gi, gj [E] stored graph edges; edges: indices
        into them (e.g. band_edges).
    Returns dict edge_index, same_mass, diff_mass, pos_views, neg_views, observed_views (float64 / int32 [m]).
    """
    from scipy import sparse
    edges = np.asarray(edges, np.int64)
    ei, ej = np.asarray(gi, np.int64)[edges], np.asarray(gj, np.int64)[edges]
    N = table.N
    nodes = np.unique(np.r_[ei, ej])
    loc = np.full(N, -1, np.int64)
    loc[nodes] = np.arange(len(nodes))
    la, lb = loc[ei], loc[ej]
    objs = np.asarray(sorted(int(c) for c in object_clusters), np.int64)
    k_of = {int(c): k for k, c in enumerate(objs)}
    K = len(objs)
    m = len(edges)
    out = {"edge_index": edges, "same_mass": np.zeros(m), "diff_mass": np.zeros(m),
           "pos_views": np.zeros(m, np.int32), "neg_views": np.zeros(m, np.int32),
           "evidence_views": np.zeros(m, np.int32), "observed_views": np.zeros(m, np.int32)}
    if K == 0 or m == 0:
        return out
    Dk = D[objs][:, objs].tocsr() if D.shape[0] else sparse.csr_matrix((K, K))
    starts = np.searchsorted(table.view, np.arange(vc.V + 1))
    for v in range(vc.V):
        r_ids, r_k, r_f = [], [], []
        for g in range(int(starts[v]), int(starts[v + 1])):
            c = int(cluster[g])
            if not table.target[g] or ambiguous[g] or c not in k_of:
                continue
            s, e = table.F.indptr[g], table.F.indptr[g + 1]
            ids, f = table.F.indices[s:e], table.F.data[s:e]
            keep = loc[ids] >= 0
            r_ids.append(loc[ids[keep]])
            r_k.append(np.full(int(keep.sum()), k_of[c]))
            r_f.append(f[keep])
        if not r_ids:
            continue
        Mv = sparse.csr_matrix((np.concatenate(r_f), (np.concatenate(r_ids), np.concatenate(r_k))),
                               shape=(len(nodes), K))           # duplicates summed (one Gaussian, several regions)
        Mv.data = np.minimum(Mv.data, 1.0)
        nz = np.diff(Mv.indptr) > 0
        sel = np.nonzero(nz[la] & nz[lb])[0]
        if not sel.size:
            continue
        a_ids, b_ids = ei[sel], ej[sel]
        vis = vc.vis_at(v, a_ids) & vc.vis_at(v, b_ids)
        sel, a_ids, b_ids = sel[vis], a_ids[vis], b_ids[vis]
        if not sel.size:
            continue
        w = np.minimum(vc.omega_at(v, a_ids), vc.omega_at(v, b_ids)).astype(np.float64)
        Ma, Mb = Mv[la[sel]], Mv[lb[sel]]
        same = np.asarray(Ma.minimum(Mb).sum(1)).ravel()
        diff = np.asarray((Ma @ Dk).multiply(Mb).sum(1)).ravel()
        out["same_mass"][sel] += w * same
        out["diff_mass"][sel] += w * diff
        out["pos_views"][sel] += (w * same > EPS_EVIDENCE)
        out["neg_views"][sel] += (w * diff > EPS_EVIDENCE)
        out["evidence_views"][sel] += (w * (same + diff) > EPS_EVIDENCE)
        out["observed_views"][sel] += 1
    if log is not None:
        log("[object-extract mcm] instance co-membership on {} band edges: {} with SAME evidence, {} with "
            "DIFFERENT evidence".format(m, int((out["pos_views"] > 0).sum()), int((out["neg_views"] > 0).sum())))
    return out


def affinity_from_evidence(same, diff, evidence_views, neg_views, alpha, half, hard_min_mass, hard_min_views,
                           hard_max_affinity):
    """(a_inst, r_inst, hard) per edge from aggregated evidence (module doc); evidence_views = n."""
    same, diff = np.asarray(same, np.float64), np.asarray(diff, np.float64)
    S = same + diff
    n = np.asarray(evidence_views, np.float64)
    a = (same + alpha) / (S + 2.0 * alpha)
    r = np.where(S > 0, S / (S + half) * n / (n + 2.0), 0.0)
    hard = (diff >= hard_min_mass) & (np.asarray(neg_views) >= hard_min_views) & (a <= hard_max_affinity)
    return a, r, hard


def full_edge_arrays(n_edges, evidence):
    """Scatter stored per-edge evidence (edge_index + arrays) into full graph-order arrays: a 0.5, r 0, hard False
    (neutral) on edges without evidence. Returns dict affinity, reliability, hard, same_mass, diff_mass."""
    idx = np.asarray(evidence["edge_index"], np.int64)
    out = {"affinity": np.full(n_edges, 0.5), "reliability": np.zeros(n_edges), "hard": np.zeros(n_edges, bool),
           "same_mass": np.zeros(n_edges), "diff_mass": np.zeros(n_edges)}
    if idx.size and idx.max() >= n_edges:
        raise ValueError("instance affinity edge index beyond the stored graph ({} edges)".format(n_edges))
    out["affinity"][idx] = evidence["affinity"]
    out["reliability"][idx] = evidence["reliability"]
    out["hard"][idx] = evidence["hard_instance_boundary"].astype(bool)
    out["same_mass"][idx] = evidence["same_mass"]
    out["diff_mass"][idx] = evidence["diff_mass"]
    return out


def reconcile_cores(seeds, gi, gj, status, inst, hard_object_pairs, means, rg, oc):
    """Merge spatially adjacent parent cores with positive cross-view evidence (spec 8.2) -> derived seeds.

    Args:
        seeds [N] parent core labels (-1 none; never modified in place); gi, gj [E] stored edges; status [E]
            boundary status; inst: full_edge_arrays (None -> no merges: positive evidence is required);
        hard_object_pairs: set of (k, l) object pairs with a verified hard cannot-link between their clusters;
        means [N, 3]; rg: region_growth config; oc: objects config (fruit_objects.fit_shape).
    Returns (new seeds [N] (merged labels -> smallest id), record dict with every candidate pair, its evidence,
        decision and reason, and the merge map).

    A pair (k, l) is a candidate when >= reconcile_min_edges stored edges join the two cores. It merges only when
    (i) no verified hard cannot-link joins any members of the two (transitively: checked on every union),
    (ii) the hard-boundary share of the joining edges <= reconcile_max_hard_fraction,
    (iii) pooled a = (sum S+ + alpha') / (sum S + 2 alpha') >= reconcile_min_affinity with sum S+ > sum S-
          (alpha' = 1; proximity and DINO similarity alone never merge), and
    (iv) reconcile_require_shape: the union admits an identifiable shape (fit_shape model != observed_only);
         no size prior, no sphere forced, no count prior.
    Accepted pairs are joined by descending pooled affinity; a union is refused when the two current groups hold
    a hard pair. Parent cores are never relabelled in the parent artifact.
    """
    from fruit3dgspp.reasoning.fruit_objects import fit_shape
    seeds = np.asarray(seeds, np.int64)
    gi, gj = np.asarray(gi, np.int64), np.asarray(gj, np.int64)
    a_, b_ = seeds[gi], seeds[gj]
    cross = (a_ >= 0) & (b_ >= 0) & (a_ != b_)
    lo, hi = np.minimum(a_[cross], b_[cross]), np.maximum(a_[cross], b_[cross])
    eidx = np.nonzero(cross)[0]
    rec = {"candidates": [], "merges": {}, "rule": "adjacent cores + no hard cannot-link + low hard-boundary share + "
           "positive pooled instance affinity + identifiable union shape (reasoning.instance_affinity)"}
    if not eidx.size:
        return seeds.copy(), rec
    K = int(seeds.max()) + 1
    key = lo * K + hi
    order = np.argsort(key, kind="stable")
    key, eidx = key[order], eidx[order]
    starts = np.flatnonzero(np.r_[True, key[1:] != key[:-1]])
    ends = np.r_[starts[1:], len(key)]
    accepted = []
    for s, e in zip(starts, ends):
        k, m_ = int(key[s] // K), int(key[s] % K)
        ed = eidx[s:e]
        c = {"objects": [k, m_], "joining_edges": int(len(ed)),
             "hard_boundary_share": float(np.mean(np.asarray(status)[ed] == 2))}
        reason = None
        if len(ed) < rg["reconcile_min_edges"]:
            reason = "too_few_joining_edges"
        elif (k, m_) in hard_object_pairs or (m_, k) in hard_object_pairs:
            reason = "verified_hard_cannot_link"
        elif c["hard_boundary_share"] > rg["reconcile_max_hard_fraction"]:
            reason = "hard_boundary_between_cores"
        elif inst is None:
            reason = "no_instance_evidence (positive cross-view evidence is required)"
        else:
            sp, sm = float(inst["same_mass"][ed].sum()), float(inst["diff_mass"][ed].sum())
            c.update(same_mass=sp, diff_mass=sm, pooled_affinity=(sp + 1.0) / (sp + sm + 2.0))
            if not (sp > sm and c["pooled_affinity"] >= rg["reconcile_min_affinity"]):
                reason = "insufficient_positive_instance_evidence"
        if reason is None and rg["reconcile_require_shape"]:
            X = np.asarray(means)[(seeds == k) | (seeds == m_)]
            shp = fit_shape(X, oc)
            c["union_shape_model"] = shp["model"]
            if shp["model"] == "observed_only":
                reason = "union_shape_not_identifiable"
        c["decision"] = "candidate_merge" if reason is None else "rejected"
        c["reason"] = reason
        rec["candidates"].append(c)
        if reason is None:
            accepted.append((-c["pooled_affinity"], k, m_, len(rec["candidates"]) - 1))
    group = {int(k): {int(k)} for k in np.unique(seeds[seeds >= 0])}
    root = {k: k for k in group}

    def find(x):
        while root[x] != x:
            root[x] = root[root[x]]
            x = root[x]
        return x
    for _, k, m_, ci in sorted(accepted):
        rk, rl = find(k), find(m_)
        if rk == rl:
            rec["candidates"][ci]["decision"] = "redundant (already joined)"
            continue
        if any((x, y) in hard_object_pairs or (y, x) in hard_object_pairs for x in group[rk] for y in group[rl]):
            rec["candidates"][ci].update(decision="rejected", reason="transitive_hard_cannot_link")
            continue
        new, old = (rk, rl) if rk < rl else (rl, rk)
        root[old] = new
        group[new] |= group.pop(old)
        rec["candidates"][ci]["decision"] = "merged"
    out = seeds.copy()
    for r, members in group.items():
        tgt = min(members)
        for x in members:
            if x != tgt:
                out[seeds == x] = tgt
                rec["merges"][str(x)] = int(tgt)
    return out, rec
