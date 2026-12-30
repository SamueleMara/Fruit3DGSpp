"""Signed-graph partition of fruit Gaussians into instances: conservative cores, competitive growth, refinement.

Spec: Fruit3DGSpp_CODEX_Multiview_Contrastive_Clustering.md section 8. Pure numpy / python on the sparse ROI graph
(nodes = ROI-local fruit Gaussians; edges local or lifted, each with the signed cost c_ij of
reasoning.signed_affinity, affinity A_ij, hard cannot-link flag, distance D_ij, evidence U_ij, reliability R_ij,
the prior log-odds shift s_ij already contained in c_ij and A_ij (0 unless prior_consistency is all_stages) and a
DIFFERENT pseudo-label flag).

Objective (8.1) on the ASSIGNED nodes: minimise sum c_ij x_ij (x_ij = 1 when i, j are in different instances),
equivalently the disagreement cost (positive cost across instances + |negative cost| inside instances), subject
to hard cannot-links never inside an instance. Unassigned nodes are reported separately (coverage); the
heuristic below approximates signed-graph / multicut optimisation, it is not globally optimal.

Cores (8.2): constrained union-find over strong LOCAL edges (A >= core_min_affinity) in the order affinity desc,
reliability desc, ids. Two tentative groups merge only when no hard cannot-link joins them, their aggregate
cross-group cost (local + lifted) is positive with positive fraction >= core_min_positive_fraction, and their
unit-normalised embedding prototypes have cosine >= core_min_prototype_cosine (no transitive feature chaining).
Group statistics are aggregated on merges (small into large), never as a dense matrix. Groups >=
min_core_gaussians are provisional cores; a core whose internal edges carry mean reliability < 0.05 is flagged
low-evidence.

Growth (8.3): synchronous deterministic passes. An unassigned node reaches core k only through a LOCAL edge;
candidate k is rejected on any hard cannot-link to its members (members added in the same pass included). Score
A(i, k) = the fitted affinity of (cosine to the anchored prototype of k, minimum distance over local edges into k,
reliability-weighted mean U of the incident edges into k), with min s_ij over those edges added to the intercept
(one model with the edge costs; 0 without a shift). Accepted when A >= grow_min_affinity, directional
support G = sum c / sum |c| over the incident edges into k is > 0 (so the signed gain is positive) and the margin
to the second eligible core is >= grow_margin. Prototype of k = normalise(normalise(core mean) + normalise(current
mean)) (anchored, against drift through touching fruits). Up to grow_max_passes passes, until nothing changes.

Refinement (8.4), <= refine_max_sweeps sweeps of: merge of adjacent instances whose cross cost is positive (strict
objective improvement), positive fraction >= core_min_positive_fraction, prototype cosine >=
core_min_prototype_cosine and no hard link; reassignment of non-core boundary nodes with a strictly negative exact
objective delta, no hard link and A >= grow_min_affinity; two-anchor split of instances with internal repulsive
fraction >= split_min_repulsive_fraction, an internal hard link or (split_on_different) an internal DIFFERENT
edge (anchors = the most repulsive internal pair among hard, then DIFFERENT, then negative edges; positive local
edges drive a two-source competitive assignment; accepted only when the cut cost is negative, i.e. the objective
strictly improves, and both sides keep >= min_core_gaussians). Remaining hard contradictions inside an instance
retract the endpoint with the lower support to unresolved.

Attachment (embedding-unsupported nodes, kept out of the steps above): local edges propose the instance, every
hard cannot-link of the COMPLETE graph (local and lifted) is checked against the members at commit time, so two
nodes attached in the same pass are checked against each other. The final labels are then verified on the
complete graph: a remaining hard contradiction retracts its attached endpoint (none can involve two supported
nodes, the refinement already removed those); the objective is reported on the complete graph as well.

Finalise (8.5): instances >= min_object_gaussians become objects (ids by size desc, ties by smallest node id).
"""

import heapq

import numpy as np

PARTITION_VERSION = "3"  # 2: per-edge shift / DIFFERENT flags, full-graph attachment checks; 3: hard-constrained
#                          fallback components (constrained_components)
REASONS = {0: "accepted", 1: "instance_below_min_object_gaussians", 2: "not_reached_by_any_core",
           3: "growth_low_affinity_or_support", 4: "growth_ambiguous_margin", 5: "growth_hard_cannot_link",
           6: "hard_contradiction_retracted", 7: "no_core_in_scene", 8: "embedding_unsupported_not_attached",
           9: "contact_split_unresolved"}
ORIGIN = {0: "none", 1: "core", 2: "grown", 3: "reassigned_by_refinement", 4: "attached_embedding_unsupported"}


def _unit(x):
    """Row-normalised copy (zero rows stay zero)."""
    x = np.asarray(x, np.float64)
    nrm = np.linalg.norm(x, axis=-1, keepdims=True)
    return x / np.where(nrm > 0, nrm, 1.0)


class Graph(object):
    """Sparse signed ROI graph with undirected adjacency (CSR over both edge directions)."""

    def __init__(self, n, ei, ej, c, A, R, U, D, local, hard, shift=None, rep=None):
        """Store int64 endpoints, signed costs and edge attributes; build the adjacency (indptr, nbr, eid).
        shift [E]: prior log-odds shift contained in c and A (None: 0); rep [E] bool: DIFFERENT pseudo-label."""
        self.n = int(n)
        self.ei, self.ej = np.asarray(ei, np.int64), np.asarray(ej, np.int64)
        E = len(self.ei)
        self.c, self.A = np.asarray(c, np.float64), np.asarray(A, np.float64)
        self.R, self.U, self.D = np.asarray(R, np.float64), np.asarray(U, np.float64), np.asarray(D, np.float64)
        self.local, self.hard = np.asarray(local, bool), np.asarray(hard, bool)
        self.shift = np.zeros(E) if shift is None else np.asarray(shift, np.float64)
        self.rep = np.zeros(E, bool) if rep is None else np.asarray(rep, bool)
        for name in ("c", "A", "R", "U", "D", "local", "hard", "shift", "rep"):
            if len(getattr(self, name)) != E:
                raise ValueError("Graph.{} has {} entries for {} edges".format(name, len(getattr(self, name)), E))
        src = np.concatenate([self.ei, self.ej])
        dst = np.concatenate([self.ej, self.ei])
        eid = np.concatenate([np.arange(len(self.ei)), np.arange(len(self.ei))])
        o = np.lexsort((dst, src))
        self.nbr, self.eid = dst[o], eid[o]
        self.indptr = np.concatenate([[0], np.cumsum(np.bincount(src, minlength=self.n))]).astype(np.int64)

    def incident(self, u):
        """(neighbour ids, edge ids) of node u."""
        a, b = self.indptr[u], self.indptr[u + 1]
        return self.nbr[a:b], self.eid[a:b]


def objective(g, labels):
    """Signed objective on the assigned nodes: cost sum c x, disagreement terms and constraint violations."""
    lab = np.asarray(labels)
    both = (lab[g.ei] >= 0) & (lab[g.ej] >= 0)
    cut = both & (lab[g.ei] != lab[g.ej])
    inside = both & ~cut
    return {"cost": float(g.c[cut].sum()), "positive_inter_instance": float(g.c[cut & (g.c > 0)].sum()),
            "negative_intra_instance": float(-g.c[inside & (g.c < 0)].sum()),
            "hard_violations": int((inside & g.hard).sum()), "assigned": int((lab >= 0).sum()),
            "instances": int(len(np.unique(lab[lab >= 0])))}


def discover_cores(g, E, mv):
    """Constrained union-find cores (module docstring) -> (core [n] int64 ids or -1, info, per-core records)."""
    n = g.n
    parent = np.arange(n)
    size = np.ones(n, np.int64)
    esum = _unit(E).copy()
    stats = [dict() for _ in range(n)]           # root -> {other root: [pos, neg, n_edges, R_sum]} (shared lists)
    cannot = [set() for _ in range(n)]
    internal = np.zeros((n, 4))
    for e in range(len(g.ei)):
        a, b, v = int(g.ei[e]), int(g.ej[e]), g.c[e]
        d = stats[a].get(b)
        if d is None:
            d = [0.0, 0.0, 0, 0.0]
            stats[a][b] = d
            stats[b][a] = d
        d[0 if v > 0 else 1] += abs(v)
        d[2] += 1
        d[3] += g.R[e]
        if g.hard[e]:
            cannot[a].add(b)
            cannot[b].add(a)

    def find(x):
        """Root of x with path halving."""
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    strong = np.nonzero(g.local & ~g.hard & (g.A >= mv["core_min_affinity"]))[0]
    strong = strong[np.lexsort((g.ej[strong], g.ei[strong], -g.R[strong], -g.A[strong]))]
    tried = merged = blocked_hard = blocked_frac = blocked_proto = 0
    for e in strong:
        ra, rb = find(int(g.ei[e])), find(int(g.ej[e]))
        if ra == rb:
            continue
        tried += 1
        if rb in cannot[ra]:
            blocked_hard += 1
            continue
        d = stats[ra][rb]
        if d[0] - d[1] <= 0 or d[0] / max(d[0] + d[1], 1e-12) < mv["core_min_positive_fraction"]:
            blocked_frac += 1
            continue
        pa, pb = _unit(esum[ra]), _unit(esum[rb])
        if float(pa @ pb) < mv["core_min_prototype_cosine"]:
            blocked_proto += 1
            continue
        if size[ra] < size[rb] or (size[ra] == size[rb] and ra > rb):
            ra, rb = rb, ra                       # merge the smaller group into the larger one
        for nb, dd in stats[rb].items():
            if nb == ra:
                internal[ra] += dd
                del stats[ra][rb]
                continue
            del stats[nb][rb]
            da = stats[ra].get(nb)
            if da is None:
                stats[ra][nb] = dd
                stats[nb][ra] = dd
            else:
                for t in range(4):
                    da[t] += dd[t]
        stats[rb] = {}
        for x in cannot[rb]:
            cannot[x].discard(rb)
            cannot[x].add(ra)
        cannot[ra] |= cannot[rb]
        cannot[ra].discard(ra)
        cannot[rb] = set()
        internal[ra] += internal[rb]
        esum[ra] += esum[rb]
        size[ra] += size[rb]
        parent[rb] = ra
        merged += 1
    roots = np.array([find(x) for x in range(n)], np.int64) if n else np.zeros(0, np.int64)
    rs, cnt = np.unique(roots, return_counts=True)
    big = rs[cnt >= mv["min_core_gaussians"]]
    first = {int(r): int(np.min(np.nonzero(roots == r)[0])) for r in big}
    order = sorted(big, key=lambda r: (-size[r], first[int(r)]))
    remap = {int(r): k for k, r in enumerate(order)}
    core = np.array([remap.get(int(r), -1) for r in roots], np.int64) if n else np.zeros(0, np.int64)
    recs = []
    for r in order:
        ip, ineg, ne, rsum = internal[r]
        recs.append({"core": remap[int(r)], "size": int(size[r]), "internal_positive": float(ip),
                     "internal_negative": float(ineg), "internal_edges": int(ne),
                     "low_evidence": bool(ne == 0 or rsum / max(ne, 1) < 0.05)})
    info = {"strong_local_edges": int(len(strong)), "unions_tried": tried, "merges": merged,
            "blocked_hard_cannot_link": blocked_hard, "blocked_cross_group_sign_or_fraction": blocked_frac,
            "blocked_prototype_cosine": blocked_proto, "cores": len(order),
            "core_nodes": int((core >= 0).sum()), "low_evidence_cores": int(sum(r["low_evidence"] for r in recs))}
    return core, info, recs


def _prototypes(E, labels, k_count, anchor=None):
    """[K, D] unit prototypes: normalise(mean) of members, anchored to the core prototypes when given."""
    D = E.shape[1]
    s = np.zeros((k_count, D))
    m = labels >= 0
    np.add.at(s, labels[m], E[m])
    cur = _unit(s)
    return cur if anchor is None else _unit(_unit(anchor) + cur)


def _candidate_scores(g, u, labels, E, proto, model):
    """Per neighbouring instance k of node u: dict k -> (A, G, sum c, hard, has local edge) (module docstring)."""
    from fruit3dgspp.reasoning.signed_affinity import affinity
    nb, ed = g.incident(u)
    lab = labels[nb]
    out = {}
    for k in np.unique(lab[lab >= 0]):
        m = lab == k
        e = ed[m]
        loc = g.local[e]
        sc = float(g.c[e].sum())
        G = sc / (float(np.abs(g.c[e]).sum()) + 1e-12)
        Rs = float(g.R[e].sum())
        Uk = float((g.R[e] * g.U[e]).sum() / Rs) if Rs > 0 else 0.0
        Dk = float(g.D[e][loc].min()) if loc.any() else float(g.D[e].min())
        sk = float(g.shift[e].min())
        A = float(affinity(float(E[u] @ proto[k]), Dk, Uk, dict(model, b=model["b"] + sk) if sk else model))
        out[int(k)] = (A, G, sc, bool(g.hard[e].any()), bool(loc.any()))
    return out


def grow(g, E, core, model, mv, log=print):
    """Competitive growth from the cores (module docstring) -> (labels, origin [n] int8, margin [n], reason [n],
    trace list)."""
    labels = core.copy()
    K = int(core.max()) + 1 if (core >= 0).any() else 0
    origin = np.where(core >= 0, 1, 0).astype(np.int8)
    margin = np.where(core >= 0, np.inf, np.nan)
    reason = np.where(core >= 0, 0, 2).astype(np.int8)
    if K == 0:
        return labels, origin, margin, np.where(core >= 0, 0, 7).astype(np.int8), []
    anchor = _prototypes(E, core, K)
    hard_partner = [set() for _ in range(K)]
    for e in np.nonzero(g.hard)[0]:
        for a, b in ((g.ei[e], g.ej[e]), (g.ej[e], g.ei[e])):
            if labels[a] >= 0:
                hard_partner[labels[a]].add(int(b))
    trace = []
    for p in range(int(mv["grow_max_passes"])):
        proto = _prototypes(E, labels, K, anchor)
        lab_i, lab_j = labels[g.ei], labels[g.ej]
        fr = np.unique(np.concatenate([g.ei[g.local & (lab_i < 0) & (lab_j >= 0)],
                                       g.ej[g.local & (lab_j < 0) & (lab_i >= 0)]]))
        acc = []
        for u in fr:
            cs = {k: v for k, v in _candidate_scores(g, int(u), labels, E, proto, model).items() if v[4]}
            if not cs:
                continue
            ok = {k: v for k, v in cs.items() if not v[3] and int(u) not in hard_partner[k]}
            if not ok:
                reason[u] = 5
                continue
            el = {k: v for k, v in ok.items() if v[0] >= mv["grow_min_affinity"] and v[1] > 0 and v[2] > 0}
            if not el:
                reason[u] = 3
                continue
            ranked = sorted(el.items(), key=lambda kv: (-kv[1][0], kv[0]))
            mg = ranked[0][1][0] - ranked[1][1][0] if len(ranked) > 1 else np.inf
            if mg < mv["grow_margin"]:
                reason[u] = 4
                continue
            acc.append((-min(mg, 1e9), -ranked[0][1][0], int(u), ranked[0][0], mg))
        acc.sort()
        added = 0
        for _, _, u, k, mg in acc:
            if u in hard_partner[k]:              # a member added earlier in this pass forbids it
                reason[u] = 5
                continue
            labels[u], origin[u], margin[u], reason[u] = k, 2, mg, 0
            nb, ed = g.incident(u)
            for v in nb[g.hard[ed]]:
                hard_partner[k].add(int(v))
            added += 1
        trace.append({"pass": p + 1, "frontier": int(len(fr)), "assigned": added,
                      "assigned_total": int((labels >= 0).sum())})
        if not added:
            break
    log("[contrastive-mv] growth: {} passes, {} nodes grown onto {} cores".format(
        len(trace), int((origin == 2).sum()), K))
    return labels, origin, margin, reason, trace


def _group_cross(g, labels):
    """Cross-instance aggregates over edges with both endpoints assigned: dict (a, b) -> [pos, neg, hard, local]."""
    la, lb = labels[g.ei], labels[g.ej]
    m = (la >= 0) & (lb >= 0) & (la != lb)
    out = {}
    for e in np.nonzero(m)[0]:
        a, b = int(min(la[e], lb[e])), int(max(la[e], lb[e]))
        d = out.setdefault((a, b), [0.0, 0.0, False, False])
        d[0 if g.c[e] > 0 else 1] += abs(g.c[e])
        d[2] = d[2] or bool(g.hard[e])
        d[3] = d[3] or bool(g.local[e])
    return out


def _two_source_split(g, members, a, b):
    """Two-source competitive assignment of `members` from anchors a, b over positive local edges -> side dict."""
    mem = set(int(x) for x in members)
    side = {a: 0, b: 1}
    score = {}
    heap = []

    def push(u):
        """Queue the neighbours of a newly assigned node with their updated side scores."""
        nb, ed = g.incident(u)
        for v, e in zip(nb, ed):
            v = int(v)
            if v not in mem or v in side or not g.local[e] or g.c[e] <= 0:
                continue
            sc = score.setdefault(v, [0.0, 0.0])
            sc[side[u]] += g.c[e]
            heapq.heappush(heap, (-max(sc), v))
    push(a)
    push(b)
    while heap:
        negs, v = heapq.heappop(heap)
        if v in side or -negs != max(score[v]):
            continue
        sc = score[v]
        side[v] = 0 if sc[0] >= sc[1] else 1
        push(v)
    for v in sorted(mem - set(side)):            # unreachable through positive local edges
        nb, ed = g.incident(v)
        tot = [0.0, 0.0]
        for w, e in zip(nb, ed):
            if int(w) in side:
                tot[side[int(w)]] += g.c[e]
        side[v] = 0 if tot[0] >= tot[1] else 1
    return side


def refine(g, labels, origin, E, model, mv, log=print):
    """Merge / reassignment / split sweeps and hard-contradiction retraction (module docstring)
    -> (labels, origin, reason updates dict node -> code, events list, objective trace)."""
    labels, origin = labels.copy(), origin.copy()
    events, trace, retracted = [], [objective(g, labels)], {}
    min_core = int(mv["min_core_gaussians"])
    for sweep in range(int(mv["refine_max_sweeps"])):
        changed = 0
        K = int(labels.max()) + 1 if (labels >= 0).any() else 0
        if K == 0:
            break
        # --- merge adjacent instances (strict objective improvement)
        proto = _prototypes(E, labels, K)
        cross = _group_cross(g, labels)
        done = set()
        for (a, b), (pp, nn, hd, loc) in sorted(cross.items(), key=lambda kv: (-(kv[1][0] - kv[1][1]), kv[0])):
            if a in done or b in done or hd or not loc or pp - nn <= 0:
                continue
            if pp / max(pp + nn, 1e-12) < mv["core_min_positive_fraction"] or \
                    float(proto[a] @ proto[b]) < mv["core_min_prototype_cosine"]:
                continue
            labels[labels == b] = a
            done |= {a, b}
            events.append({"sweep": sweep + 1, "event": "merge", "a": a, "b": b, "gain": pp - nn})
            changed += 1
        # --- reassign boundary nodes (exact delta, strictly negative)
        K = int(labels.max()) + 1 if (labels >= 0).any() else 0
        proto = _prototypes(E, labels, K)
        sizes = np.bincount(labels[labels >= 0], minlength=K)
        bnd = np.unique(np.concatenate([g.ei[g.local & (labels[g.ei] >= 0) & (labels[g.ej] >= 0)
                                             & (labels[g.ei] != labels[g.ej])],
                                        g.ej[g.local & (labels[g.ei] >= 0) & (labels[g.ej] >= 0)
                                             & (labels[g.ei] != labels[g.ej])]]))
        for u in bnd:
            u = int(u)
            gu = labels[u]
            if origin[u] == 1 or sizes[gu] <= 1:
                continue
            nb, ed = g.incident(u)
            lab = labels[nb]
            own = float(g.c[ed[lab == gu]].sum())
            best, bh = 0.0, -1
            for h in np.unique(lab[(lab >= 0) & (lab != gu)]):
                m = lab == h
                if not g.local[ed[m]].any() or g.hard[ed[m]].any():
                    continue
                delta = own - float(g.c[ed[m]].sum())
                if delta < best - 1e-12:
                    best, bh = delta, int(h)
            if bh < 0:
                continue
            cs = _candidate_scores(g, u, labels, E, proto, model).get(bh)
            if cs is None or cs[0] < mv["grow_min_affinity"]:
                continue
            labels[u], origin[u] = bh, 3
            sizes[gu] -= 1
            sizes[bh] += 1
            events.append({"sweep": sweep + 1, "event": "reassign", "node": u, "from": int(gu), "to": bh,
                           "delta": best})
            changed += 1
        # --- split instances with internal repulsion or an internal hard link
        K = int(labels.max()) + 1 if (labels >= 0).any() else 0
        nxt = K
        la, lb = labels[g.ei], labels[g.ej]
        inside = (la >= 0) & (la == lb)
        for k in range(K):
            ek = np.nonzero(inside & (la == k))[0]
            if not ek.size:
                continue
            ab = np.abs(g.c[ek]).sum()
            rep = -g.c[ek][g.c[ek] < 0].sum() / max(ab, 1e-12)
            hk = ek[g.hard[ek]]
            dk = ek[g.rep[ek]] if mv["split_on_different"] else ek[:0]
            if rep < mv["split_min_repulsive_fraction"] and not hk.size and not dk.size:
                continue
            pool = hk if hk.size else (dk if dk.size else ek[g.c[ek] < 0])
            if not pool.size:
                continue
            e0 = pool[np.lexsort((g.ej[pool], g.ei[pool], g.c[pool]))[0]]
            members = np.nonzero(labels == k)[0]
            side = _two_source_split(g, members, int(g.ei[e0]), int(g.ej[e0]))
            s = np.array([side[int(x)] for x in members])
            if min((s == 0).sum(), (s == 1).sum()) < min_core:
                continue
            sm = np.zeros(g.n, np.int8) - 1
            sm[members] = s
            cutm = inside & (la == k) & (sm[g.ei] != sm[g.ej])
            delta = float(g.c[cutm].sum())
            if delta >= -1e-12:
                continue
            labels[members[s == 1]] = nxt
            events.append({"sweep": sweep + 1, "event": "split", "instance": k, "new": nxt, "delta": delta,
                           "sizes": [int((s == 0).sum()), int((s == 1).sum())]})
            nxt += 1
            changed += 1
        trace.append(dict(objective(g, labels), sweep=sweep + 1, changes=changed))
        if not changed:
            break
    # --- remaining hard contradictions: retract the less supported endpoint
    while True:
        la, lb = labels[g.ei], labels[g.ej]
        bad = np.nonzero(g.hard & (la >= 0) & (la == lb))[0]
        if not bad.size:
            break
        e = bad[0]
        sup = []
        for u in (int(g.ei[e]), int(g.ej[e])):
            nb, ed = g.incident(u)
            sup.append(float(g.c[ed[labels[nb] == labels[u]]].sum()))
        u = int(g.ei[e]) if sup[0] <= sup[1] else int(g.ej[e])
        events.append({"event": "retract_hard_contradiction", "node": u, "instance": int(labels[u])})
        labels[u], origin[u] = -1, 0
        retracted[u] = 6
    trace.append(dict(objective(g, labels), stage="after_retraction"))
    log("[contrastive-mv] refinement: {} merges, {} reassignments, {} splits, {} retractions".format(
        *[sum(ev["event"] == t for ev in events) for t in ("merge", "reassign", "split",
                                                            "retract_hard_contradiction")]))
    return labels, origin, retracted, events, trace


def attach_unsupported(full, labels, unsupported, max_passes):
    """Attach embedding-unsupported nodes (their cosine is unknown, not low) to an instance only when every
    assigned local neighbour belongs to that one instance (>= 2 such neighbours) and no hard cannot-link of the
    complete graph `full` (local or lifted) joins the node to a member of that instance. Proposals of a pass are
    computed from the labels before the pass, then committed in node-id order against the current members, so two
    nodes attached in the same pass are checked against each other; repeated passes let attachments propagate.
    -> (labels, attached [n] bool, passes)."""
    lab = np.asarray(labels, np.int64).copy()
    att = np.zeros(full.n, bool)
    loc = full.local
    ei, ej = full.ei[loc], full.ej[loc]
    hard_nb = {}
    for e in np.nonzero(full.hard)[0]:
        a, b = int(full.ei[e]), int(full.ej[e])
        hard_nb.setdefault(a, []).append(b)
        hard_nb.setdefault(b, []).append(a)
    passes = 0
    for passes in range(1, int(max_passes) + 1):
        la, lb = lab[ei], lab[ej]
        cand = []
        for u_side, lu, lv in ((ei, la, lb), (ej, lb, la)):
            m = unsupported[u_side] & (lu < 0) & (lv >= 0)
            cand.append(np.stack([u_side[m], lv[m]], 1))
        cand = np.concatenate(cand) if cand else np.zeros((0, 2), np.int64)
        if not len(cand):
            break
        cand = cand[np.lexsort((cand[:, 1], cand[:, 0]))]
        start = np.concatenate([[0], np.nonzero(np.diff(cand[:, 0]))[0] + 1, [len(cand)]])
        new = 0
        for s0, e0 in zip(start[:-1], start[1:]):
            u, ks = int(cand[s0, 0]), cand[s0:e0, 1]
            if e0 - s0 < 2 or ks.min() != ks.max():
                continue
            k = int(ks[0])
            if any(lab[v] == k for v in hard_nb.get(u, ())):
                continue
            lab[u] = k
            att[u] = True
            new += 1
        if not new:
            break
    return lab, att, passes


def verify_hard(full, labels, attached):
    """Retract attached endpoints of hard cannot-links inside an instance of the complete graph (in edge order;
    the attached endpoint, the later node id when both are attached). A violation between two non-attached
    nodes cannot occur after refine() and raises. -> (labels, retracted node list)."""
    lab = np.asarray(labels, np.int64).copy()
    out = []
    for e in np.nonzero(full.hard)[0]:
        a, b = int(full.ei[e]), int(full.ej[e])
        if lab[a] < 0 or lab[a] != lab[b]:
            continue
        cand = [x for x in (a, b) if attached[x]]
        if not cand:
            raise RuntimeError("hard cannot-link {}-{} inside instance {} between supported nodes".format(
                a, b, lab[a]))
        u = max(cand)
        lab[u] = -1
        out.append(u)
    return lab, out


def finalize(labels, min_size):
    """(instance [n] int64 ids by size desc / smallest node id, -1 below min_size; small [n] bool)."""
    lab = np.asarray(labels, np.int64)
    out = np.full(len(lab), -1, np.int64)
    ks, cnt = np.unique(lab[lab >= 0], return_counts=True)
    keep = ks[cnt >= int(min_size)]
    first = {int(k): int(np.nonzero(lab == k)[0][0]) for k in keep}
    order = sorted(keep, key=lambda k: (-int(cnt[ks == k][0]), first[int(k)]))
    for new, k in enumerate(order):
        out[lab == k] = new
    return out, (lab >= 0) & (out < 0)


def threshold_components(n, ei, ej, keep, min_size):
    """Connected components over the kept edges, >= min_size -> instance [n] (ids by size desc)."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    ei, ej = np.asarray(ei, np.int64)[keep], np.asarray(ej, np.int64)[keep]
    _, lab = connected_components(coo_matrix((np.ones(len(ei)), (ei, ej)), shape=(n, n)), directed=False)
    return finalize(lab, min_size)[0]


def constrained_components(n, ei, ej, keep, hard_i, hard_j, priority, min_size):
    """Connected components of the kept edges under hard cannot-links (spec contact refinement 8.1).

    Without any hard link this is exactly threshold_components (same labels, same ids). Otherwise a union-find
    visits the kept edges in descending `priority` (ties: ids) and refuses every union that would place two
    hard-linked nodes in one group, so no hard cannot-link can end inside a component.
    Args: n nodes; ei, ej [E] edges; keep [E] bool; hard_i, hard_j [H] hard cannot-link endpoints; priority [E]
    float (e.g. cosine); min_size: smaller components stay unresolved.
    Returns (instance [n] int64 ids by size desc, -1 below min_size; info dict with refused unions).
    """
    hard_i, hard_j = np.asarray(hard_i, np.int64), np.asarray(hard_j, np.int64)
    if not hard_i.size:
        return threshold_components(n, ei, ej, keep, min_size), {"hard_links": 0, "refused_unions": 0}
    ei, ej = np.asarray(ei, np.int64), np.asarray(ej, np.int64)
    parent = np.arange(n)
    size = np.ones(n, np.int64)
    cannot = [set() for _ in range(n)]
    for a, b in zip(hard_i.tolist(), hard_j.tolist()):
        cannot[a].add(b)
        cannot[b].add(a)

    def find(x):
        """Root of x with path halving."""
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    e = np.nonzero(np.asarray(keep, bool))[0]
    e = e[np.lexsort((ej[e], ei[e], -np.asarray(priority, np.float64)[e]))]
    refused = 0
    for k in e:
        ra, rb = find(int(ei[k])), find(int(ej[k]))
        if ra == rb:
            continue
        if rb in cannot[ra]:
            refused += 1
            continue
        if size[ra] < size[rb] or (size[ra] == size[rb] and ra > rb):
            ra, rb = rb, ra
        for x in cannot[rb]:              # cannot-sets live on roots: re-point rb's partners to ra
            cannot[x].discard(rb)
            cannot[x].add(ra)
        cannot[ra] |= cannot[rb]
        cannot[ra].discard(ra)
        cannot[rb] = set()
        size[ra] += size[rb]
        parent[rb] = ra
    roots = np.array([find(x) for x in range(n)], np.int64) if n else np.zeros(0, np.int64)
    inst, _ = finalize(roots, min_size)
    return inst, {"hard_links": int(hard_i.size), "refused_unions": refused}


def hard_violations(ei, ej, hard, labels):
    """Number of hard cannot-links (ei, ej, hard [E] bool) whose endpoints share an instance (labels >= 0)."""
    lab = np.asarray(labels)
    ei, ej = np.asarray(ei, np.int64), np.asarray(ej, np.int64)
    h = np.asarray(hard, bool)
    return int((h & (lab[ei] >= 0) & (lab[ei] == lab[ej])).sum())


def signed_partition(g, E, model, mv, log=print, unsupported=None, full=None):
    """Cores -> (optional) growth -> refinement -> attachment of embedding-unsupported nodes -> verification on
    the complete graph -> finalise.

    g: graph over the embedding-supported nodes' edges (edges touching unsupported nodes removed);
    unsupported [n] bool and full: the Graph of the complete edge set (attachment, verification, objective;
    None: g is complete). Returns dict instance, core, grown (labels before refinement), origin, margin, reason,
    info."""
    full = g if full is None else full
    core, cinfo, crecs = discover_cores(g, E, mv)
    log("[contrastive-mv] cores: {} ({} nodes; {} low-evidence), unions tried {}, blocked: hard {}, sign/fraction "
        "{}, prototype {}".format(cinfo["cores"], cinfo["core_nodes"], cinfo["low_evidence_cores"],
                                  cinfo["unions_tried"], cinfo["blocked_hard_cannot_link"],
                                  cinfo["blocked_cross_group_sign_or_fraction"], cinfo["blocked_prototype_cosine"]))
    if mv["grow"]:
        grown, origin, margin, reason, gtrace = grow(g, E, core, model, mv, log)
    else:
        grown, origin = core.copy(), np.where(core >= 0, 1, 0).astype(np.int8)
        margin = np.where(core >= 0, np.inf, np.nan)
        reason = np.where(core >= 0, 0, 2 if (core >= 0).any() else 7).astype(np.int8)
        gtrace = []
    lab, origin, retracted, events, rtrace = refine(g, grown, origin, E, model, mv, log)
    for u, code in retracted.items():
        reason[u] = code
    ainfo = {"unsupported_nodes": 0}
    att = np.zeros(g.n, bool)
    if unsupported is not None and unsupported.any():
        lab, att, npass = attach_unsupported(full, lab, unsupported, mv["grow_max_passes"])
        origin[att] = 4
        reason[unsupported & ~att] = 8
        ainfo = {"unsupported_nodes": int(unsupported.sum()), "attached": int(att.sum()), "passes": npass}
        log("[contrastive-mv] embedding-unsupported nodes: {} of which {} attached (unanimous local neighbours)"
            .format(ainfo["unsupported_nodes"], ainfo["attached"]))
    lab, vret = verify_hard(full, lab, att)
    for u in vret:
        origin[u], reason[u] = 0, 6
    ainfo["retracted_by_full_graph_verification"] = len(vret)
    inst, small = finalize(lab, mv["min_object_gaussians"])
    reason[small] = 1
    reason[inst >= 0] = 0
    origin[inst < 0] = 0
    info = {"version": PARTITION_VERSION, "cores": cinfo, "core_records": crecs, "growth_trace": gtrace,
            "unsupported_attachment": ainfo,
            "refinement_events": events[:2000], "refinement_event_counts": {
                t: sum(ev["event"] == t for ev in events) for t in ("merge", "reassign", "split",
                                                                    "retract_hard_contradiction")},
            "objective_trace": rtrace, "final_objective": objective(g, inst),
            "final_objective_full_graph": objective(full, inst),
            "unresolved_reasons": {REASONS[k]: int(((inst < 0) & (reason == k)).sum()) for k in REASONS if k}}
    return {"instance": inst, "core": core, "grown": grown, "origin": origin, "margin": margin, "reason": reason,
            "info": info}
