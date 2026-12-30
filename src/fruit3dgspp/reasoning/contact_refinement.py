"""Contact-aware local refinement of a contrastive_mv partition: interior anchors, anchor relations, anchor-seeded
local splits and their held-out analysis-by-synthesis verification (contact refinement spec sections 5 and 7).

Spec: Fruit3DGSpp_CODEX_Contact_Aware_Instance_Refinement.md. Inputs are the coarse (B0) partition of backend
contrastive_mv, its edge cues, the cached per-view observations and the interior signatures of
reasoning.interior_evidence. No evaluation mask is read: verification compares renders with the cached
class-agnostic SAM proposals only.

Camera blocks (5.4). Views are split into a discovery block (instance_pair_evidence.camera_blocks == 0) and a
validation block (== 1) BEFORE any anchor exists. Anchors, their relations and every split hypothesis use the
discovery block; acceptance uses the validation block only. (The coarse partition, the calibration coefficients
and the embeddings come from all views: declared, they are inputs of this stage, not fitted here.)

Anchors (5.2). Interior-supported nodes are interior anchors (interior_evidence.interior_anchor_flags) in
>= anchor_min_node_views discovery views. A local edge between two of them is strong when both are interior
anchors of one proposal in discovery views of >= anchor_edge_min_bins direction bins. Microcores = the
constrained union-find of contrastive_partition.discover_cores on the strong edges (balanced base costs, no prior
shift; hard links block; prototype cosine >= anchor_min_cosine), kept when >= anchor_min_gaussians members with
mean member-to-prototype cosine >= anchor_min_cosine. Descriptor of anchor A in view v (sparse, exact):
    Z_Av = sum_{i in A} z_iv,   M_Avr = sum_{i in A} mI_ivr,   kI_Av = sum_r M_Avr / Z_Av,
    r1_Av = argmax_r M_Avr,     p1_Av = max_r M_Avr / sum_r M_Avr.
A is informative in v when Z_Av >= anchor_min_view_mass, kI_Av >= anchor_min_interior, p1_Av >= anchor_min_p1.

Relations (5.3), anchors of one coarse object only. In each block view where both are informative: SAME vote
(same r1), NESTED vote (distinct r1 under a shared discounting parent proposal, the parent rule of the pair
evidence: any fruit-supported raw mask with negative_parent_scope fruit_supported, a non-composite one with
fruit_level), DIFFERENT vote (distinct r1 otherwise). Votes are counted once per direction bin (camera centre ->
midpoint of the two anchor centroids). DIFFERENT when diff_bins >= relation_min_bins and same_bins <=
relation_max_same_share x diff_bins; or (parent veto dropped) diff + nested bins >= relation_parent_drop_bins,
same_bins = 0 and prototype cosine <= relation_parent_drop_max_cosine. SAME when same_bins >= relation_min_bins
and diff_bins <= relation_max_same_share x same_bins. Otherwise UNKNOWN. hard = DIFFERENT with >= relation_hard_min_bins
DIFFERENT bins and no SAME or NESTED bin.

Local split (7.1 / 7.2) of a coarse object holding a DIFFERENT anchor pair (a, b), strongest first (DIFFERENT
bins desc, prototype cosine asc, ids). Induced graph of the object's members: its local and lifted edges with
the effective cost
    C0: c_e = c_base = logit(A_base),  A_base = sigmoid(b + w_f C - w_d D + w_v U) (balanced fit, no EM shift),
    C1: c_e = c_base + delta g_e,  delta = clip(EM log-odds of the base A, 0, selective_shift_max),
        g_e = [SAME pseudo-label] R_mv min(purity_i, purity_j) in [0, 1] (purity = interior-anchor views /
        observed views of the node); g_e = 0 on DIFFERENT, UNKNOWN and conflicting edges,
plus lifted anchor edges (members of DIFFERENT anchors: logit(anchor_negative_affinity); of SAME anchors:
logit(anchor_positive_affinity)), at most lifted_partners per member, stably sampled. The anchor member sets
are locked seeds; contrastive_partition.grow assigns the other members competitively over LOCAL edges only
(lifted edges enter the scores, never the reach), with the same model (coefficients + per-edge shift) as the
costs; then boundary reassignment with a strictly negative exact delta (seeds locked, no hard link). Unreached,
low-affinity or ambiguous members stay unresolved; they never bridge the children.

Verification (7.3), validation block only. Views where both anchors are informative, at most verify_max_views,
spread over direction bins. Per view, with every scene Gaussian occluding (feature rasterizer, one-hot member
channels): A_ROI(p) = render of the coarse object's members, P_k(p) = render of child k. Eligible proposals:
positively reliable (non-composite) regions whose interior-weighted mean A_ROI >= verify_min_region_overlap.
    Den = sum_r sum_{L(p)=r} A_ROI(p) w_vr(p),   M_hr = sum_{L(p)=r} P_h(p) w_vr(p)  (same pixels for H1 / H2),
    X_H1 = max_r M_ROI,r / Den,   X_H2 = max_{r0 != r1} (M_0,r0 + M_1,r1) / Den   (one-to-one matching),
    coverage loss = 1 - sum_r (M_0r + M_1r) / Den,   gain = X_H2 - X_H1.
Per direction bin (camera -> object centroid) the gain is the mean of its views; a bin supports the split when
its gain > 0 and one of its views matches both children to distinct regions with M / Den >= verify_min_child_share.
Accepted (rule frozen before the dev run) when: both children >= split_min_gaussians, no hard link inside a child,
>= verify_min_bins qualified bins, mean bin gain >= verify_min_gain, >= verify_min_bins supporting bins, mean
coverage loss <= verify_max_coverage_loss, validation SAME bins of the anchor pair <= verify_max_same_bins, and the
normalised cut cost on the base costs (existing edges only, sum c over cut edges / sum |c| inside the object) <=
split_objective_tolerance. Otherwise the coarse object is kept. Accepted children may be split again (max_rounds).
"""

import time

import numpy as np

CONTACT_VERSION = "1"
DECISIONS = ("accepted", "no_anchor_pair", "children_too_small", "hard_violation", "validation_insufficient",
             "gain_below_minimum", "too_few_supporting_bins", "coverage_loss", "contrary_same_evidence",
             "objective_worse", "accepted_without_validation")


def _logit(p):
    """log(p / (1 - p))."""
    return float(np.log(p) - np.log1p(-p))


# ----------------------------------------------------------------------------------------------------------------
# per-view node states
# ----------------------------------------------------------------------------------------------------------------

def view_states(views, interiors, ev, n):
    """Per view: dense z [n] float32, interior-anchor flag [n], interior dominant region r1 [n] int32, observed
    [n] (z / omega / k gates), and the sparse interior masses (node, region, mI) -> list of dicts."""
    from fruit3dgspp.reasoning import interior_evidence as IE
    from fruit3dgspp.reasoning.instance_pair_evidence import _csr
    zmax = np.zeros(n)
    for v in views:
        np.maximum.at(zmax, v["z_idx"], v["z"].astype(np.float64))
    out = []
    for v, iv in zip(views, interiors):
        z = np.zeros(n)
        z[v["z_idx"]] = v["z"]
        om = np.where(zmax > 0, z / np.where(zmax > 0, zmax, 1.0), 0.0)
        k = np.asarray(_csr(v, n).sum(axis=1)).ravel()
        obs = (z >= ev["observation_min_mass"]) & (om >= ev["observation_min_omega"]) & \
            (k >= ev["observation_min_known"])
        dI = IE.conditional_dominance(IE.interior_csr(iv, n, v["n_regions"]))
        anc = IE.interior_anchor_flags(z, om, dI, ev) & obs
        node = iv["node"].astype(np.int64)
        out.append({"z": z.astype(np.float32), "anchor": anc, "r1": dI["r1"].astype(np.int32), "observed": obs,
                    "node": node, "region": iv["region"].astype(np.int64),
                    "mI": iv["qI"].astype(np.float64) * z[node]})
    return out


def node_purity(states):
    """[n] interior-anchor views / observed views of every node (0 when never observed)."""
    obs = np.sum([s["observed"] for s in states], axis=0)
    anc = np.sum([s["anchor"] for s in states], axis=0)
    return np.where(obs > 0, anc / np.maximum(obs, 1), 0.0)


# ----------------------------------------------------------------------------------------------------------------
# 5.2: microcores
# ----------------------------------------------------------------------------------------------------------------

def strong_interior_edges(ei, ej, etype, states, centers, points, block, bid, cr, ev):
    """Local edges whose endpoints are interior anchors of one proposal in discovery views of >=
    anchor_edge_min_bins direction bins -> (strong [E] bool, same-vote bins [E] int64, supported [n] bool)."""
    from fruit3dgspp.reasoning.instance_pair_evidence import direction_bins
    n = len(points)
    sel = [t for t in range(len(states)) if block[t] == bid]
    cnt = np.sum([states[t]["anchor"] for t in sel], axis=0) if sel else np.zeros(n, np.int64)
    sup = cnt >= int(cr["anchor_min_node_views"])
    loc = np.nonzero((np.asarray(etype) == 0) & sup[ei] & sup[ej])[0]
    mid = 0.5 * (np.asarray(points, np.float64)[ei[loc]] + np.asarray(points, np.float64)[ej[loc]])
    keys = []
    _, nb = direction_bins(np.array([[0.0, 0.0, 1.0]]), ev["view_bin_degrees"])
    for t in sel:
        s = states[t]
        a, b = ei[loc], ej[loc]
        m = s["anchor"][a] & s["anchor"][b] & (s["r1"][a] == s["r1"][b])
        if m.any():
            bins, _ = direction_bins(mid[m] - centers[t][None], ev["view_bin_degrees"])
            keys.append(np.nonzero(m)[0].astype(np.int64) * np.int64(nb) + bins)
    bins_e = np.zeros(len(ei), np.int64)
    if keys:
        u = np.unique(np.concatenate(keys))
        bins_e[loc] = np.bincount(u // np.int64(nb), minlength=len(loc))
    strong = bins_e >= int(cr["anchor_edge_min_bins"])
    return strong, bins_e, sup


def microcores(n, ei, ej, etype, c_base, hard, R, U, D, E, strong, mv, cr):
    """Anchor microcores (module docstring) -> (anchor [n] int64 ids or -1, records list).

    Built by contrastive_partition.discover_cores on the edges among nodes touched by a strong edge, strong
    edges only as union candidates (A = 1 / 0), base costs for the aggregate sign test, hard links blocking."""
    from fruit3dgspp.reasoning import contrastive_partition as CP
    touched = np.zeros(n, bool)
    touched[ei[strong]] = True
    touched[ej[strong]] = True
    m = touched[ei] & touched[ej]
    g = CP.Graph(n, ei[m], ej[m], c_base[m], strong[m].astype(np.float64), R[m], U[m], D[m], etype[m] == 0, hard[m])
    core, _, _ = CP.discover_cores(g, E, {"core_min_affinity": 0.5,
                                          "core_min_positive_fraction": mv["core_min_positive_fraction"],
                                          "core_min_prototype_cosine": cr["anchor_min_cosine"],
                                          "min_core_gaussians": cr["anchor_min_gaussians"]})
    anchor = np.full(n, -1, np.int64)
    recs = []
    K = int(core.max()) + 1 if (core >= 0).any() else 0
    for k in range(K):
        mem = np.nonzero(core == k)[0]
        proto = E[mem].sum(0)
        proto = proto / max(np.linalg.norm(proto), 1e-12)
        mc = float((E[mem] @ proto).mean())
        if len(mem) < int(cr["anchor_min_gaussians"]) or mc < float(cr["anchor_min_cosine"]):
            continue
        a = len(recs)
        anchor[mem] = a
        recs.append({"anchor": a, "members": mem, "prototype": proto, "mean_cosine": mc})
    return anchor, recs


def anchor_signatures(anchor, n_anchors, states):
    """Per anchor and view: Z [A, V], kI [A, V], p1 [A, V], r1 [A, V] int64 (-1 without interior mass)."""
    V = len(states)
    Z, KI, P1 = np.zeros((n_anchors, V)), np.zeros((n_anchors, V)), np.zeros((n_anchors, V))
    R1 = np.full((n_anchors, V), -1, np.int64)
    am = anchor >= 0
    for t, s in enumerate(states):
        if not n_anchors:
            break
        Z[:, t] = np.bincount(anchor[am], weights=s["z"][am].astype(np.float64), minlength=n_anchors)
        a = anchor[s["node"]]
        ok = a >= 0
        if not ok.any():
            continue
        Rn = int(s["region"].max()) + 1
        key = a[ok] * np.int64(Rn) + s["region"][ok]
        u, inv = np.unique(key, return_inverse=True)
        mass = np.bincount(inv, weights=s["mI"][ok])
        ua, ur = u // np.int64(Rn), u % np.int64(Rn)
        tot = np.bincount(ua, weights=mass, minlength=n_anchors)
        o = np.lexsort((ur, -mass, ua))               # per anchor: mass desc, region asc
        first = np.concatenate([[True], ua[o][1:] != ua[o][:-1]])
        fa, fr, fm = ua[o][first], ur[o][first], mass[o][first]
        R1[fa, t] = fr
        P1[fa, t] = fm / np.maximum(tot[fa], 1e-30)
        KI[:, t] = np.where(Z[:, t] > 0, tot / np.where(Z[:, t] > 0, Z[:, t], 1.0), 0.0)
    return {"Z": Z, "kI": KI, "p1": P1, "r1": R1}


def informative(sig, a, cr):
    """[V] bool: anchor a is informative in each view (module docstring)."""
    return (sig["Z"][a] >= cr["anchor_min_view_mass"]) & (sig["kI"][a] >= cr["anchor_min_interior"]) & \
        (sig["p1"][a] >= cr["anchor_min_p1"]) & (sig["r1"][a] >= 0)


class ParentKeys(object):
    """Lazy per-view sorted keys of region pairs sharing a discounting parent proposal (the pair-evidence parent
    rule: fruit-supported raw masks, or only non-composite ones with negative_parent_scope fruit_level)."""

    def __init__(self, views, ev):
        """views: cached observation dicts (region metadata); ev: evidence settings (region reliability)."""
        self.views, self.ev, self.cache = views, ev, {}

    def shared(self, t, ra, rb):
        """True when proposals ra, rb of view t share a discounting parent."""
        from fruit3dgspp.reasoning.instance_pair_evidence import region_reliability, shared_parent_keys
        if t not in self.cache:
            v = self.views[t]
            _, msup, comp = region_reliability(v, self.ev)
            disc = msup & ~comp if self.ev["negative_parent_scope"] == "fruit_level" else msup
            self.cache[t] = (shared_parent_keys(v, disc), np.int64(v["n_regions"]))
        keys, R = self.cache[t]
        k = min(ra, rb) * R + max(ra, rb)
        i = np.searchsorted(keys, k)
        return bool(i < len(keys) and keys[i] == k)


def anchor_relation(a, b, sig, block, bid, centers, centroids, protos, parents, cr, ev):
    """Relation of anchors a, b over the views of block bid (module docstring) -> dict label (1 SAME, -1
    DIFFERENT, 0 UNKNOWN), hard, bins of each vote type, views, parent_veto_dropped, prototype cosine."""
    from fruit3dgspp.reasoning.instance_pair_evidence import direction_bins
    vis = informative(sig, a, cr) & informative(sig, b, cr) & (np.asarray(block) == bid)
    t = np.nonzero(vis)[0]
    cos = float(protos[a] @ protos[b])
    res = {"a": int(a), "b": int(b), "views": int(len(t)), "prototype_cosine": cos}
    same_b, diff_b, nest_b = set(), set(), set()
    if len(t):
        mid = 0.5 * (centroids[a] + centroids[b])
        bins, _ = direction_bins(mid[None] - centers[t], ev["view_bin_degrees"])
        for tt, bb in zip(t.tolist(), bins.tolist()):
            ra, rb = int(sig["r1"][a, tt]), int(sig["r1"][b, tt])
            if ra == rb:
                same_b.add(bb)
            elif parents.shared(tt, ra, rb):
                nest_b.add(bb)
            else:
                diff_b.add(bb)
    sb, db, nb = len(same_b), len(diff_b), len(nest_b)
    share = float(cr["relation_max_same_share"])
    diff = db >= cr["relation_min_bins"] and sb <= share * db
    dropped = (not diff) and db + nb >= cr["relation_parent_drop_bins"] and sb == 0 and \
        cos <= cr["relation_parent_drop_max_cosine"]
    same = sb >= cr["relation_min_bins"] and db <= share * sb
    lab = -1 if (diff or dropped) else (1 if same else 0)
    res.update(label=lab, same_bins=sb, different_bins=db, nested_bins=nb, parent_veto_dropped=bool(dropped),
               hard=bool(lab == -1 and db >= cr["relation_hard_min_bins"] and sb == 0 and nb == 0))
    return res


# ----------------------------------------------------------------------------------------------------------------
# 7.1 / 7.2: local split
# ----------------------------------------------------------------------------------------------------------------

def selective_shift(lab, R_mv, purity, ei, ej, delta):
    """C1 per-edge shift delta g_e (module docstring) -> [E] float64."""
    g = np.where(np.asarray(lab) == 1, np.asarray(R_mv, np.float64) * np.minimum(purity[ei], purity[ej]), 0.0)
    return float(delta) * np.clip(g, 0.0, 1.0)


def anchor_lifted_edges(members_a, members_b, partners, rng_seed):
    """Stably sampled lifted pairs between two member sets: each member of the smaller set gets <= partners
    partners of the other (seeded permutation) -> (i, j) int64 global node ids (i < j), deduplicated."""
    A, B = np.asarray(members_a, np.int64), np.asarray(members_b, np.int64)
    if len(A) > len(B):
        A, B = B, A
    rng = np.random.default_rng(int(rng_seed))
    k = min(int(partners), len(B))
    if not len(A) or not k:
        z = np.zeros(0, np.int64)
        return z, z
    pick = np.stack([rng.permutation(len(B))[:k] for _ in range(len(A))])
    i = np.repeat(A, k)
    j = B[pick.reshape(-1)]
    a, b = np.minimum(i, j), np.maximum(i, j)
    key = np.unique(a * np.int64(1 << 32) + b)
    return key >> np.int64(32), key & np.int64((1 << 32) - 1)


def _reassign(g, labels, locked, sweeps):
    """Boundary reassignment with a strictly negative exact objective delta (no hard link, needs a local edge
    into the target, locked nodes never move) -> (labels, moves)."""
    lab = labels.copy()
    moves = 0
    for _ in range(int(sweeps)):
        changed = 0
        for u in range(g.n):
            if locked[u] or lab[u] < 0:
                continue
            nb, ed = g.incident(u)
            ln = lab[nb]
            own = float(g.c[ed[ln == lab[u]]].sum())
            best, bh = 0.0, -1
            for h in np.unique(ln[(ln >= 0) & (ln != lab[u])]):
                m = ln == h
                if not g.local[ed[m]].any() or g.hard[ed[m]].any():
                    continue
                dlt = own - float(g.c[ed[m]].sum())
                if dlt < best - 1e-12:
                    best, bh = dlt, int(h)
            if bh >= 0:
                lab[u] = bh
                changed += 1
        moves += changed
        if not changed:
            break
    return lab, moves


def propose_split(mem, seeds, edges, E, coef, mv, cr, log=print):
    """Two-seed local split of one coarse object (module docstring).

    Args: mem [m] global node ids of the object; seeds: (members of anchor a, members of anchor b) global ids;
    edges: dict i, j (global ids), c (effective cost), shift, A, R, U, D, local, hard, base (base cost),
    anchor_edge (bool) over the object's induced edges; E [n, d] unit embeddings (global rows); coef: calibration
    coefficients; mv: contrastive_mv growth settings.
    Returns dict labels [m] (0 / 1 children, -1 unresolved, member order), margin [m], grow reason [m], moves,
    objective (cut cost on base costs over existing edges, normalised by sum |base| inside the object; also
    with the anchor edges), hard_inside (hard links inside a child).
    """
    from fruit3dgspp.reasoning import contrastive_partition as CP
    mem = np.asarray(mem, np.int64)
    loc = {int(u): t for t, u in enumerate(mem.tolist())}
    li = np.array([loc[int(u)] for u in edges["i"]], np.int64)
    lj = np.array([loc[int(u)] for u in edges["j"]], np.int64)
    g = CP.Graph(len(mem), li, lj, edges["c"], edges["A"], edges["R"], edges["U"], edges["D"], edges["local"],
                 edges["hard"], shift=edges["shift"])
    core = np.full(len(mem), -1, np.int64)
    for k, s in enumerate(seeds):
        ids = [loc[int(u)] for u in s if int(u) in loc]
        core[ids] = k
    El = E[mem]
    grown, origin, margin, reason, _ = CP.grow(g, El, core, coef, mv, log=lambda *a, **k: None)
    lab, moves = _reassign(g, grown, core >= 0, cr["split_reassign_sweeps"])
    hard_in = int((g.hard & (lab[li] >= 0) & (lab[li] == lab[lj])).sum())
    asg = (lab[li] >= 0) & (lab[lj] >= 0)
    cut = asg & (lab[li] != lab[lj])
    base, ae = np.asarray(edges["base"], np.float64), np.asarray(edges["anchor_edge"], bool)
    inside_abs = float(np.abs(base[asg & ~ae]).sum())
    obj = {"cut_base_existing": float(base[cut & ~ae].sum()),
           "cut_effective_with_anchor_edges": float(np.asarray(edges["c"])[cut].sum()),
           "abs_base_inside_existing": inside_abs}
    obj["normalised_cut_base"] = obj["cut_base_existing"] / max(inside_abs, 1e-12)
    return {"labels": lab, "margin": margin, "reason": reason, "moves": moves, "objective": obj,
            "hard_inside": hard_in}


# ----------------------------------------------------------------------------------------------------------------
# 7.3: analysis-by-synthesis verification
# ----------------------------------------------------------------------------------------------------------------

def hypothesis_scores(A_roi, P, lab, W, regions, rel, cr):
    """One view's one-vs-two hypothesis comparison (module docstring) from rendered channels.

    Args: A_roi [H, W] render of the coarse object's members; P [2, H, W] renders of the two children; lab
    [H, W] smallest-wins labels; W [H, W] interior weights (interior_evidence.interior_weights over `regions`);
    regions: weighted proposal ids; rel [R] bool positively reliable proposals.
    Returns dict eligible (region ids), den, X1, X2, gain, coverage_loss, matched (r0, r1), child_share (2),
    leakage (2), two_region_support (bool), or None when no eligible region / zero denominator.
    """
    regions = [int(r) for r in regions if rel[int(r)]]
    if not regions:
        return None
    lv, wv = lab.reshape(-1), W.reshape(-1)
    ar, p0, p1 = A_roi.reshape(-1), P[0].reshape(-1), P[1].reshape(-1)
    elig, M = [], []
    for r in regions:
        px = lv == r
        w = wv[px]
        sw = float(w.sum())
        if sw <= 0:
            continue
        mr = float((ar[px] * w).sum())
        if mr / sw < cr["verify_min_region_overlap"]:
            continue
        elig.append(r)
        M.append((mr, float((p0[px] * w).sum()), float((p1[px] * w).sum())))
    if not elig:
        return None
    M = np.array(M)
    den = float(M[:, 0].sum())
    if den <= 0:
        return None
    X1 = float(M[:, 0].max()) / den
    best, pair = -1.0, (-1, -1)
    for a in range(len(elig)):
        for b in range(len(elig)):
            if a != b and M[a, 1] + M[b, 2] > best:
                best, pair = M[a, 1] + M[b, 2], (a, b)
    if len(elig) == 1:                                # one region: only one child can be matched
        best = max(M[0, 1], M[0, 2])
        pair = (0, -1) if M[0, 1] >= M[0, 2] else (-1, 0)
    X2 = float(best) / den
    cov = float((M[:, 1] + M[:, 2]).sum()) / den
    a, b = pair
    share = [float(M[a, 1]) / den if a >= 0 else 0.0, float(M[b, 2]) / den if b >= 0 else 0.0]
    leak = [float(M[a, 2] / max(M[a, 1] + M[a, 2], 1e-12)) if a >= 0 else None,
            float(M[b, 1] / max(M[b, 1] + M[b, 2], 1e-12)) if b >= 0 else None]
    return {"eligible": elig, "den": den, "X1": X1, "X2": X2, "gain": X2 - X1, "coverage_loss": 1.0 - cov,
            "matched": [elig[a] if a >= 0 else -1, elig[b] if b >= 0 else -1], "child_share": share,
            "leakage": leak, "two_region_support": bool(a >= 0 and b >= 0 and min(share) >=
                                                         cr["verify_min_child_share"])}


def pick_views(cands, bins, cap):
    """Up to cap view indices spread over direction bins (round-robin over bins in ascending bin id, views in
    ascending index inside a bin)."""
    by = {}
    for t, b in zip(cands, bins):
        by.setdefault(int(b), []).append(int(t))
    out, keys = [], sorted(by)
    while len(out) < cap and any(by[k] for k in keys):
        for k in keys:
            if by[k] and len(out) < cap:
                out.append(by[k].pop(0))
    return sorted(out)


def decide(view_scores, view_bins, rel_val, sizes, hard_inside, objective, cr):
    """Frozen acceptance rule of section 7.3 (module docstring) -> (decision string, summary dict)."""
    by = {}
    for s, b in zip(view_scores, view_bins):
        if s is not None:
            by.setdefault(int(b), []).append(s)
    gains = [float(np.mean([s["gain"] for s in v])) for v in by.values()]
    support = [g > 0 and any(s["two_region_support"] for s in v) for g, v in zip(gains, by.values())]
    cl = [s["coverage_loss"] for v in by.values() for s in v]
    summ = {"qualified_bins": len(by), "mean_bin_gain": float(np.mean(gains)) if gains else None,
            "supporting_bins": int(sum(support)), "mean_coverage_loss": float(np.mean(cl)) if cl else None,
            "validation_same_bins": rel_val["same_bins"], "validation_different_bins": rel_val["different_bins"],
            "child_sizes": [int(x) for x in sizes], "hard_inside": int(hard_inside),
            "normalised_cut_base": objective["normalised_cut_base"]}
    if min(sizes) < cr["split_min_gaussians"]:
        return "children_too_small", summ
    if hard_inside:
        return "hard_violation", summ
    if objective["normalised_cut_base"] > cr["split_objective_tolerance"]:
        return "objective_worse", summ
    if not cr["require_validation"]:
        return "accepted_without_validation", summ
    if len(by) < cr["verify_min_bins"]:
        return "validation_insufficient", summ
    if rel_val["same_bins"] > cr["verify_max_same_bins"]:
        return "contrary_same_evidence", summ
    if summ["mean_bin_gain"] < cr["verify_min_gain"]:
        return "gain_below_minimum", summ
    if summ["supporting_bins"] < cr["verify_min_bins"]:
        return "too_few_supporting_bins", summ
    if summ["mean_coverage_loss"] > cr["verify_max_coverage_loss"]:
        return "coverage_loss", summ
    return "accepted", summ


def anchor_training_pairs(ei, ej, etype, C, D, U, R_mv, hard, coef, E, pts, views, interiors, centers, mv, cr):
    """Verified anchor pairs for the 3D pair term of the embedding (contact refinement 6.4, arm R7).

    Anchors and relations as in refine_contacts, from the discovery camera block only (block 0); no coarse
    partition is needed: candidate anchor pairs are the anchors joined by at least one ROI graph edge (local or
    lifted) between their members, capped at max_pairs_per_object per anchor in ascending prototype cosine
    order. SAME pairs: bounded member pairs inside each anchor and between SAME-related anchors; DIFFERENT pairs:
    bounded member pairs between DIFFERENT-related anchors (anchor_lifted_edges, lifted_partners per member).
    The embedding E only shapes the microcores (prototype coherence), never a relation label.

    Returns dict pos_i, pos_j, pos_w, neg_i, neg_j, neg_w (ROI node indices; weight 1) and a record.
    """
    from fruit3dgspp.reasoning import signed_affinity as SA
    from fruit3dgspp.reasoning.instance_pair_evidence import camera_blocks
    n, V = len(pts), len(views)
    block = camera_blocks(V, mv["calibration_blocks"])
    c_base = SA.signed_cost(SA.affinity(C, D, U, coef))
    states = view_states(views, interiors, mv, n)
    strong, _, _ = strong_interior_edges(ei, ej, etype, states, centers, pts, block, 0, cr, mv)
    anchor, arecs = microcores(n, ei, ej, etype, c_base, hard, R_mv, U, D, E, strong, mv, cr)
    nA = len(arecs)
    empty = np.zeros(0, np.int64)
    out = {"pos_i": empty, "pos_j": empty, "pos_w": np.zeros(0), "neg_i": empty, "neg_j": empty,
           "neg_w": np.zeros(0)}
    rec = {"anchors": nA, "anchor_nodes": int((anchor >= 0).sum()), "candidate_pairs": 0, "same": 0,
           "different": 0, "unknown": 0, "block": "discovery (0)"}
    if nA < 1:
        return out, rec
    sig = anchor_signatures(anchor, nA, states)
    protos = np.array([r["prototype"] for r in arecs])
    cents = np.array([pts[r["members"]].mean(0) for r in arecs])
    parents = ParentKeys(views, mv)
    aa, ab = anchor[ei], anchor[ej]
    m = (aa >= 0) & (ab >= 0) & (aa != ab)
    pa = np.unique(np.stack([np.minimum(aa[m], ab[m]), np.maximum(aa[m], ab[m])], 1), axis=0) if m.any() \
        else np.zeros((0, 2), np.int64)
    # cap per anchor: the least similar prototypes first (the pairs a merge would hide), deterministic
    cos = (protos[pa[:, 0]] * protos[pa[:, 1]]).sum(1) if len(pa) else np.zeros(0)
    order = np.lexsort((pa[:, 1], pa[:, 0], cos)) if len(pa) else np.zeros(0, np.int64)
    used = np.zeros(nA, np.int64)
    pos, neg = [], []
    seed = int(mv["seed"])
    for k in order.tolist():
        a, b = int(pa[k, 0]), int(pa[k, 1])
        if used[a] >= int(cr["max_pairs_per_object"]) or used[b] >= int(cr["max_pairs_per_object"]):
            continue
        used[a] += 1
        used[b] += 1
        rec["candidate_pairs"] += 1
        r = anchor_relation(a, b, sig, block, 0, centers, cents, protos, parents, cr, mv)
        if r["label"] == 0:
            rec["unknown"] += 1
            continue
        li, lj = anchor_lifted_edges(arecs[a]["members"], arecs[b]["members"], cr["lifted_partners"],
                                     seed + a * 7919 + b)
        (pos if r["label"] == 1 else neg).append((li, lj))
        rec["same" if r["label"] == 1 else "different"] += 1
    for r in arecs:                                  # inside one anchor: SAME by construction of the microcore
        mem = r["members"]
        li, lj = anchor_lifted_edges(mem, np.roll(mem, 1), 1, seed + r["anchor"])
        keep = li != lj
        pos.append((li[keep], lj[keep]))
    for key, lst in (("pos", pos), ("neg", neg)):
        if lst:
            i = np.concatenate([x[0] for x in lst]).astype(np.int64)
            j = np.concatenate([x[1] for x in lst]).astype(np.int64)
            out[key + "_i"], out[key + "_j"], out[key + "_w"] = i, j, np.ones(len(i))
    rec.update(positive_pairs=int(len(out["pos_i"])), negative_pairs=int(len(out["neg_i"])))
    return out, rec


class ViewRenderer(object):
    """Validation-view inputs of the verification: smallest-wins labels, interior weights, reliability and
    one-hot member renders (frozen renderer, every Gaussian occluding). Labels / weights are cached per view."""

    def __init__(self, cams, gaussians, pipe, rdir, man, views, fidx, ev, max_cached=24):
        """cams / gaussians / pipe: frozen scene; rdir, man: proposal cache; views: cached observations;
        fidx [n] global Gaussian ids of the ROI nodes; ev: evidence settings."""
        self.cams, self.gs, self.pipe, self.rdir, self.man = cams, gaussians, pipe, rdir, man
        self.views, self.fidx, self.ev, self.cache, self.max_cached = views, fidx, ev, {}, int(max_cached)

    def labels(self, t):
        """(lab [H, W], W [H, W], regions, rel [R]) of view t."""
        if t in self.cache:
            return self.cache[t]
        from fruit3dgspp.features import mcm_regions as MR
        from fruit3dgspp.reasoning.contrastive_instances import smallest_proposal_labels
        from fruit3dgspp.reasoning.instance_pair_evidence import region_reliability
        from fruit3dgspp.reasoning.interior_evidence import interior_weights
        cam, v = self.cams[t], self.views[t]
        masks0, _, (H0, W0), _ = MR.read_view_proposals(self.rdir, self.man, cam.image_name)
        H, Wd = int(cam.image_height), int(cam.image_width)
        masks, _ = MR.map_masks_nearest(masks0, H0, W0, H, Wd)
        lab = smallest_proposal_labels(masks, H, Wd)
        rel = region_reliability(v, self.ev)[0]
        regions = np.nonzero(rel)[0]
        W, _, _ = interior_weights(lab, regions, self.ev)
        if len(self.cache) >= self.max_cached:
            self.cache.pop(next(iter(self.cache)))
        self.cache[t] = (lab, W, regions, rel)
        return self.cache[t]

    def render(self, t, member_sets):
        """[C, H, W] numpy renders of the one-hot channels of the given ROI-local member sets in view t."""
        import torch
        from gaussian_renderer import render_feature_field
        N = int(self.gs.get_xyz.shape[0])
        feat = torch.zeros(N, len(member_sets), device="cuda")
        for c, m in enumerate(member_sets):
            feat[torch.as_tensor(self.fidx[np.asarray(m, np.int64)], device="cuda"), c] = 1.0
        with torch.no_grad():
            out = render_feature_field(self.cams[t], self.gs, self.pipe, feat, detach_geometry=True)["render"]
        return out.cpu().numpy()


# ----------------------------------------------------------------------------------------------------------------
# orchestration
# ----------------------------------------------------------------------------------------------------------------

def refine_contacts(inst, ei, ej, etype, C, D, U, R_mv, lab, hard, coef, E, pts, views, interiors, centers,
                    renderer, mv, cr, log=print):
    """Contact-aware local refinement of a coarse partition (module docstring).

    Args: inst [n] coarse instances (-1 unresolved); ei, ej, etype, C, D, U, R_mv, lab (pseudo-labels), hard [E]
    edge arrays of the ROI graph; coef: calibration coefficients; E [n, d] unit embeddings; pts [n, 3]; views /
    interiors: cached observations and interior signatures; centers [V, 3] camera centres; renderer: a
    ViewRenderer (or a test double with labels(t) / render(t, sets)); mv: contrastive_mv settings merged with
    the evidence keys; cr: contact_refine settings.
    Returns dict instance [n] (refined, -1 unresolved), split_unresolved [n] bool, anchor [n], purity [n],
    candidate [n] bool, info (anchors, relations, candidates with decisions and scores, counts).
    """
    from fruit3dgspp.reasoning import contrastive_partition as CP
    from fruit3dgspp.reasoning import signed_affinity as SA
    from fruit3dgspp.reasoning.instance_pair_evidence import camera_blocks, direction_bins
    t0 = time.time()
    n, V = len(inst), len(views)
    block = camera_blocks(V, mv["calibration_blocks"])
    A_base = SA.affinity(C, D, U, coef)
    c_base = SA.signed_cost(A_base)
    states = view_states(views, interiors, mv, n)
    purity = node_purity(states)
    strong, _, sup = strong_interior_edges(ei, ej, etype, states, centers, pts, block, 0, cr, mv)
    anchor, arecs = microcores(n, ei, ej, etype, c_base, hard, R_mv, U, D, E, strong, mv, cr)
    nA = len(arecs)
    sig = anchor_signatures(anchor, nA, states)
    protos = np.array([r["prototype"] for r in arecs]) if nA else np.zeros((0, E.shape[1]))
    cents = np.array([pts[r["members"]].mean(0) for r in arecs]) if nA else np.zeros((0, 3))
    obj_of = np.full(nA, -1, np.int64)
    for r in arecs:
        li = inst[r["members"]]
        if (li >= 0).any():
            k, c = np.unique(li[li >= 0], return_counts=True)
            if c.max() >= 0.5 * len(r["members"]):
                obj_of[r["anchor"]] = int(k[np.argmax(c)])
    parents = ParentKeys(views, mv)
    delta = 0.0
    shift_all = np.zeros(len(ei))
    if cr["cost_mode"] == "C1":
        both_loc = np.asarray(etype) == 0
        pi, _, _ = SA.em_prior(A_base[both_loc])
        delta = float(np.clip(np.log(pi / (1.0 - pi)), 0.0, cr["selective_shift_max"]))
        shift_all = selective_shift(lab, R_mv, purity, ei, ej, delta)
    c_eff = c_base + shift_all
    A_eff = 1.0 / (1.0 + np.exp(-np.clip(c_eff, -60, 60)))
    log("[contact] anchors: {} microcores ({} nodes, {} interior-supported), {} on a coarse object; cost {} "
        "(delta {:.2f})".format(nA, int((anchor >= 0).sum()), int(sup.sum()), int((obj_of >= 0).sum()),
                                cr["cost_mode"], delta))
    out_inst = inst.copy()
    asize = np.array([len(r["members"]) for r in arecs], np.float64)
    unresolved = np.zeros(n, bool)
    cand_flag = np.zeros(n, bool)
    records, relations = [], []
    queue = sorted(set(obj_of[obj_of >= 0].tolist()))
    next_id = int(inst.max()) + 1 if (inst >= 0).any() else 0
    rounds = {}
    processed = 0
    while queue and processed < int(cr["max_candidates"]):
        o = queue.pop(0)
        rounds[o] = rounds.get(o, 0) + 1
        mem = np.nonzero(out_inst == o)[0]
        am = anchor[mem]
        share = np.bincount(am[am >= 0], minlength=nA) / np.maximum(asize, 1.0)
        A_in = np.nonzero(share >= 0.5)[0].tolist()
        if len(A_in) < 2:
            continue
        processed += 1
        cand_flag[mem] = True
        rels = []
        for x in range(len(A_in)):
            for y in range(x + 1, len(A_in)):
                if len(rels) >= int(cr["max_pairs_per_object"]):
                    break
                rels.append(anchor_relation(A_in[x], A_in[y], sig, block, 0, centers, cents, protos, parents, cr, mv))
        relations += [dict(r, object=int(o)) for r in rels]
        if cr["require_anchor_relation"]:
            pool = [r for r in rels if r["label"] == -1]
            pool.sort(key=lambda r: (-r["different_bins"], r["prototype_cosine"], r["a"], r["b"]))
        else:                                       # negative control: the two largest anchors, no relation needed
            big = sorted(A_in, key=lambda a: (-len(arecs[a]["members"]), a))[:2]
            pool = [r for r in rels if {r["a"], r["b"]} == set(big)]
        rec = {"object": int(o), "round": rounds[o], "members": int(len(mem)), "anchors": [int(a) for a in A_in],
               "different_pairs": int(sum(r["label"] == -1 for r in rels)),
               "same_pairs": int(sum(r["label"] == 1 for r in rels))}
        if not pool:
            rec["decision"] = "no_anchor_pair"
            records.append(rec)
            continue
        rp = pool[0]
        a, b = rp["a"], rp["b"]
        rec["pair"] = rp
        # induced edges of the object + lifted anchor edges
        inm = np.zeros(n, bool)
        inm[mem] = True
        m = inm[ei] & inm[ej]
        ia, ib = arecs[a]["members"], arecs[b]["members"]
        ia, ib = ia[inm[ia]], ib[inm[ib]]
        li, lj = anchor_lifted_edges(ia, ib, cr["lifted_partners"], int(mv["seed"]) + a * 7919 + b)
        extra_i, extra_j, extra_c = [li], [lj], [np.full(len(li), _logit(cr["anchor_negative_affinity"]))]
        for r in rels:
            if r["label"] == 1:
                sa, sb = arecs[r["a"]]["members"], arecs[r["b"]]["members"]
                si, sj = anchor_lifted_edges(sa[inm[sa]], sb[inm[sb]], cr["lifted_partners"],
                                             int(mv["seed"]) + r["a"] * 7919 + r["b"])
                extra_i.append(si)
                extra_j.append(sj)
                extra_c.append(np.full(len(si), _logit(cr["anchor_positive_affinity"])))
        xi, xj, xc = np.concatenate(extra_i), np.concatenate(extra_j), np.concatenate(extra_c)
        ne = len(xi)
        edges = {"i": np.concatenate([ei[m], xi]), "j": np.concatenate([ej[m], xj]),
                 "c": np.concatenate([c_eff[m], xc]), "shift": np.concatenate([shift_all[m], np.zeros(ne)]),
                 "A": np.concatenate([A_eff[m], 1.0 / (1.0 + np.exp(-xc))]),
                 "R": np.concatenate([R_mv[m], np.ones(ne)]), "U": np.concatenate([U[m], np.zeros(ne)]),
                 "D": np.concatenate([D[m], np.full(ne, 1e6)]),     # never a local reach (finite: w_d may be 0)
                 "local": np.concatenate([etype[m] == 0, np.zeros(ne, bool)]),
                 "hard": np.concatenate([hard[m], np.zeros(ne, bool)]),
                 "base": np.concatenate([c_base[m], xc]),
                 "anchor_edge": np.concatenate([np.zeros(int(m.sum()), bool), np.ones(ne, bool)])}
        sp = propose_split(mem, (ia, ib), edges, E, coef, mv, cr, log)
        labs = sp["labels"]
        sizes = [int((labs == 0).sum()), int((labs == 1).sum())]
        rec.update(child_sizes=sizes, unresolved_in_split=int((labs < 0).sum()), reassign_moves=sp["moves"],
                   objective=sp["objective"], lifted_anchor_edges=int(ne))
        # held-out verification
        rel_val = anchor_relation(a, b, sig, block, 1, centers, cents, protos, parents, cr, mv)
        rec["validation_relation"] = rel_val
        scores, sbins = [], []
        if min(sizes) >= cr["split_min_gaussians"] and cr["require_validation"]:
            vis = informative(sig, a, cr) & informative(sig, b, cr) & (block == 1)
            vt = np.nonzero(vis)[0]
            cobj = pts[mem].mean(0)
            vb, _ = direction_bins(cobj[None] - centers[vt], mv["view_bin_degrees"]) if len(vt) else (vt, 0)
            pick = pick_views(vt.tolist(), vb.tolist(), int(cr["verify_max_views"]))
            bmap = dict(zip(vt.tolist(), vb.tolist()))
            for t in pick:
                labv, Wv, regs, relv = renderer.labels(t)
                ch = renderer.render(t, [mem, mem[labs == 0], mem[labs == 1]])
                s = hypothesis_scores(ch[0], ch[1:3], labv, Wv, regs, relv, cr)
                scores.append(s)
                sbins.append(bmap[t])
            rec["verification_views"] = [{"view": int(t), "bin": int(bb), "scores": s}
                                         for t, bb, s in zip(pick, sbins, scores)]
        dec, summ = decide(scores, sbins, rel_val, sizes, sp["hard_inside"], sp["objective"], cr)
        rec.update(decision=dec, summary=summ)
        records.append(rec)
        if dec in ("accepted", "accepted_without_validation"):
            out_inst[mem[labs == 1]] = next_id
            out_inst[mem[labs < 0]] = -1
            unresolved[mem[labs < 0]] = True
            for child in (o, next_id):
                if rounds.get(o, 0) < int(cr["max_rounds"]):
                    rounds.setdefault(child, rounds[o])
                    queue.append(child)
            next_id += 1
    # final: sizes, hard verification on the complete graph (fail closed)
    fin, small = CP.finalize(out_inst, mv["min_object_gaussians"])
    viol = CP.hard_violations(ei, ej, hard, fin)
    if viol:
        raise RuntimeError("contact refinement: {} hard cannot-links inside final instances".format(viol))
    counts = {d: int(sum(r.get("decision") == d for r in records)) for d in DECISIONS}
    info = {"version": CONTACT_VERSION, "cost_mode": cr["cost_mode"], "selective_delta": delta,
            "anchors": nA, "anchor_nodes": int((anchor >= 0).sum()), "interior_supported_nodes": int(sup.sum()),
            "anchors_on_objects": int((obj_of >= 0).sum()), "candidates_processed": processed,
            "relations": {"pairs": len(relations), "different": int(sum(r["label"] == -1 for r in relations)),
                          "same": int(sum(r["label"] == 1 for r in relations)),
                          "hard": int(sum(r["hard"] for r in relations)),
                          "parent_veto_dropped": int(sum(r["parent_veto_dropped"] for r in relations))},
            "decisions": counts, "objects_before": int(len(np.unique(inst[inst >= 0]))),
            "objects_after": int(fin.max()) + 1 if (fin >= 0).any() else 0,
            "split_unresolved_nodes": int(unresolved.sum()), "hard_violations_final": viol,
            "blocks": {"discovery_views": int((block == 0).sum()), "validation_views": int((block == 1).sum())},
            "seconds": round(time.time() - t0, 1), "candidates": records[:5000], "relation_records": relations[:20000]}
    log("[contact] {} candidates: {}; objects {} -> {}, {:.0f} s".format(
        processed, {k: v for k, v in counts.items() if v}, info["objects_before"], info["objects_after"],
        info["seconds"]))
    return {"instance": fin, "split_unresolved": unresolved & (fin < 0), "small": small, "anchor": anchor,
            "purity": purity.astype(np.float32), "candidate": cand_flag, "info": info}
