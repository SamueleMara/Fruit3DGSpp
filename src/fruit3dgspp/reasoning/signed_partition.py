"""Signed instance partition on the query-independent surface graph (spec M6).

Input: the M3 surface graph (edges i < j with cues x, v, plane, normal and
multi-view evidence counts), its BOUNDARY- pairs (hard cannot-links), the
raw visual field and optionally a learned instance embedding e_i. The number
of objects is never given: it emerges from the partition. No fruit radius,
count, mask or ground truth is used.

1. Edge evidence (signed_edge_evidence). Each cue distance d_k is mapped to
   t_k = max(d_k - low_k, 0) / (high_k - low_k) with the SAME label-free global
   quantiles as pair mining (low = positive_quantile, high =
   discontinuity_quantile over ALL valid graph edges; pair_mining.cue_thresholds),
   so t = 0 at LOCAL+ smoothness and t = 1 at the discontinuity level; a cue
   with a degenerate or too small distribution abstains. Then
       a_ij = exp(-(sum_k lambda_k t_k) / (sum_k lambda_k))   over cues VALID on that edge
   (weighted mean: the calibration does not depend on how many cues exist;
   a = 1 for perfectly smooth edges, exp(-1) = 0.37 at the discontinuity
   level, so merge_neutral 0.5 sits at mean t = ln 2), with d_e = 1 - cos(e_i, e_j), d_v = 1 - cos(fV_i, fV_j), d_x = |x_i - x_j| /
   sqrt(h_i h_j) and d_g = plane deviation (surface). Missing cues are dropped
   (their count is recorded per edge), never replaced by zero or random values.
   Repulsion: BOUNDARY- edges (free space seen in >= 2 views + a corroborating
   cue) are HARD cannot-links; edges with free space in fewer views carry a
   soft repulsion b_ij = free / (free + continuous) (in [0, 1]); edges with
   both free and continuous evidence are counted as conflicting.
2. Microfragments (conservative oversegmentation): constrained union-find
   over edges with a_ij >= the pre-registered quantile of a on the induced
   graph, in descending a (stable ties), never across a cannot-link and never
   above fragment_max_size nodes (pair_mining.constrained_fragments). The size
   bound is structural: on a kNN graph of degree ~20 any edge quantile
   percolates (measured on the lemon replay: one fragment spanning walls and
   plant), so without it the oversegmentation is not conservative.
3. Fragment merging on the region adjacency graph with interface statistics
   (edge count n, sum a, sum b, distinct endpoint nodes per side). The signed
   per-edge score is s = a - b - neutral; an interface is merged greedily in
   descending mean score when: no hard cannot-link between the components,
   n >= min_interface_support, >= min(min_interface_nodes, component node
   count) distinct nodes on each side (no merge on one isolated node of a
   larger region) and mean score > merge_margin.
   Statistics are additive, so merging two components sums their
   interfaces exactly. The objective is the correlation-clustering energy
       J(l) = sum_{interfaces} n_uv (A_uv - B_uv - neutral) 1[l_u = l_v]
   (maximised) under the hard cannot-links; exhaustive_partition gives the
   exact optimum on tiny graphs to report the greedy objective gap.
4. Resolution: two final components left adjacent by an interface that was
   rejected for insufficient support or margin only (no boundary evidence,
   no cannot-link) between two SUPPORTED components (>= min_component_support
   nodes) are "instance_count_unresolved": they form one ambiguous region;
   components with no such interface are confirmed. Components below
   min_component_support nodes are unresolved (numerical confidence, not a
   size prior), never silently dropped as noise.
5. Competitive growth (signed_competitive_growth) into the candidate band.
"""

import heapq

import numpy as np

from fruit3dgspp.reasoning.pair_mining import BOUNDARY, constrained_fragments

EPS = 1e-12

# full-scene state enum (exported with the labels)
STATE_UNSUPPORTED = -1        # no valid field / no graph support
STATE_BACKGROUND = 0          # not a semantic candidate
STATE_UNCERTAIN_SEMANTIC = 1  # candidate band (0.4 <= y < 0.7), not assigned
STATE_SUPPORTED_FRUIT = 2     # semantic core, not part of a confirmed / ambiguous instance
STATE_CONFIRMED_INSTANCE = 3
STATE_AMBIGUOUS_INSTANCE = 4
STATE_NAMES = {STATE_UNSUPPORTED: "unsupported", STATE_BACKGROUND: "background",
               STATE_UNCERTAIN_SEMANTIC: "uncertain_semantic", STATE_SUPPORTED_FRUIT: "supported_fruit",
               STATE_CONFIRMED_INSTANCE: "confirmed_instance", STATE_AMBIGUOUS_INSTANCE: "ambiguous_instance"}


def boundary_edge_mask(graph, pairs):
    """[E] bool: graph edges that are BOUNDARY- pairs of the PairTable."""
    sel = (pairs["source"] == BOUNDARY) & (pairs["sign"] < 0)
    n = int(max(graph["i"].max(initial=0), graph["j"].max(initial=0), pairs["j"].max(initial=0))) + 1
    key = graph["i"].astype(np.int64) * n + graph["j"]
    bkey = pairs["i"][sel].astype(np.int64) * n + pairs["j"][sel]
    return np.isin(key, bkey)


def signed_edge_evidence(graph, hard, cfg_pairs, visual=None, visual_valid=None, embedding=None,
                         embedding_valid=None, weights=None):
    """Attraction a [E] in (0, 1], soft repulsion b [E] in [0, 1] and diagnostics.

    Args:
        graph: surface graph dict (i, j, x, plane(+_valid), free, continuous).
        hard: [E] bool hard cannot-link edges (boundary_edge_mask).
        cfg_pairs: config "pairs" section (quantiles, min samples, tolerance).
        visual, visual_valid: [N, D] unit raw visual field (cue v) or None.
        embedding, embedding_valid: [N, De] unit learned e_i (cue e) or None
            (the cue is then disabled and reported, never zero-filled).
        weights: {"e", "v", "x", "g"} lambdas (default 1 after normalisation).

    Returns:
        dict a, b, hard, n_cues [E] int8, conflicting [E] bool, info (scales, cue usage).
    """
    lam = {"e": 1.0, "v": 1.0, "x": 1.0, "g": 1.0}
    lam.update(weights or {})
    i, j = graph["i"], graph["j"]
    E = len(i)
    cues = {"x": (np.asarray(graph["x"], np.float64), graph.get("x_valid", np.ones(E, bool)))}
    if "plane" in graph:
        cues["g"] = (np.asarray(graph["plane"], np.float64), graph.get("plane_valid", np.isfinite(graph["plane"])))
    from fruit3dgspp.features.field_access import pair_cosine
    if visual is not None:
        cues["v"] = (1.0 - pair_cosine(visual, i, j), visual_valid[i] & visual_valid[j])
    if embedding is not None:
        cues["e"] = (1.0 - pair_cosine(embedding, i, j), embedding_valid[i] & embedding_valid[j])
    from fruit3dgspp.reasoning.pair_mining import cue_thresholds
    energy = np.zeros(E)
    wsum = np.zeros(E)
    n_cues = np.zeros(E, np.int8)
    info = {"cues": {}, "disabled": [k for k in ("e", "v", "x", "g") if k not in cues]}
    for k, (d, ok) in cues.items():
        ok = ok & np.isfinite(d)
        th = cue_thresholds({"x": d, "x_valid": ok}, cfg_pairs)["x"]     # same rule as pair mining
        if th.get("abstain", True):
            info["disabled"].append(k)
            info["cues"][k] = {"abstain": True, "reason": th.get("reason"), "n": th.get("n")}
            continue
        t = np.maximum(d[ok] - th["low"], 0.0) / (th["high"] - th["low"])
        energy[ok] += lam[k] * t
        wsum[ok] += lam[k]
        n_cues += ok.astype(np.int8)
        info["cues"][k] = {"low": th["low"], "high": th["high"], "lambda": lam[k],
                           "valid_fraction": float(ok.mean()) if E else 0.0}
    a = np.where(wsum > 0, np.exp(-energy / np.maximum(wsum, EPS)), 0.0)   # no evidence: no attraction
    free = np.asarray(graph.get("free", np.zeros(E)), np.float64)
    cont = np.asarray(graph.get("continuous", np.zeros(E)), np.float64)
    b = np.where(hard, 1.0, np.where(free > 0, free / np.maximum(free + cont, 1.0), 0.0))
    conflicting = (free > 0) & (cont > 0)
    info.update(hard_edges=int(hard.sum()), soft_repulsive_edges=int(((b > 0) & ~hard).sum()),
                conflicting_edges=int(conflicting.sum()), edges=int(E))
    return {"a": a, "b": b, "hard": hard, "n_cues": n_cues, "conflicting": conflicting, "info": info}


def microfragments(n_nodes, i, j, a, hard, nodes, quantile, max_size):
    """Conservative fragments of `nodes` from edges with a >= quantile(a) (see module doc).

    Returns ([n_nodes] fragment id (-1 outside nodes), threshold, stats).
    """
    inside = nodes[i] & nodes[j]
    att = inside & ~hard & (a > 0)
    thr = float(np.quantile(a[att], quantile)) if att.any() else np.inf
    pos = att & (a >= thr)
    neg = inside & hard
    frag, st = constrained_fragments(n_nodes, i[pos], j[pos], a[pos], i[neg], j[neg], int(max_size))
    frag = np.where(nodes, frag, -1)
    _, frag_c = np.unique(frag[nodes], return_inverse=True)
    out = np.full(n_nodes, -1, np.int64)
    out[nodes] = frag_c
    st = dict(st, threshold=thr, fragments=int(frag_c.max() + 1) if frag_c.size else 0)
    return out, thr, st


def interface_table(frag, i, j, a, b, hard):
    """Region-adjacency interfaces between fragments.

    Returns dict u, v [I] (u < v), n, sum_a, sum_b, hard (any hard edge),
    and per-interface endpoint node sets (side_u, side_v) as lists of arrays.
    """
    fu, fv = frag[i], frag[j]
    cross = (fu >= 0) & (fv >= 0) & (fu != fv)
    u, v = np.minimum(fu[cross], fv[cross]), np.maximum(fu[cross], fv[cross])
    ni = np.where(fu[cross] <= fv[cross], i[cross], j[cross])       # endpoint in u
    nj = np.where(fu[cross] <= fv[cross], j[cross], i[cross])       # endpoint in v
    K = int(frag.max()) + 1 if frag.size else 0
    key = u.astype(np.int64) * max(K, 1) + v
    order = np.argsort(key, kind="stable")
    key, u, v, ni, nj = key[order], u[order], v[order], ni[order], nj[order]
    ac, bc, hc = a[cross][order], b[cross][order], hard[cross][order]
    uk, start, cnt = np.unique(key, return_index=True, return_counts=True)
    out = {"u": u[start], "v": v[start], "n": cnt.astype(np.int64),
           "sum_a": np.add.reduceat(ac, start) if len(start) else np.zeros(0),
           "sum_b": np.add.reduceat(bc, start) if len(start) else np.zeros(0),
           "hard": np.logical_or.reduceat(hc, start) if len(start) else np.zeros(0, bool),
           "side_u": [np.unique(ni[s:s + c]) for s, c in zip(start, cnt)],
           "side_v": [np.unique(nj[s:s + c]) for s, c in zip(start, cnt)], "K": K}
    return out


def partition_value(labels, iface, neutral):
    """J(l) = sum over interfaces with l_u == l_v of n (A - B - neutral) (to maximise)."""
    same = labels[iface["u"]] == labels[iface["v"]]
    s = iface["sum_a"] - iface["sum_b"] - neutral * iface["n"]
    return float(s[same].sum())


def feasible(labels, cannot):
    """True when no cannot-link pair shares a label."""
    return all(labels[a] != labels[b] for a, b in cannot)


def exhaustive_partition(K, iface, neutral, cannot):
    """Exact optimum of partition_value over all set partitions of K fragments
    (restricted growth strings, Bell(K) candidates; K <= 10) under cannot-links.

    Returns (labels [K], value).
    """
    if K > 10:
        raise ValueError("exhaustive reference limited to K <= 10 fragments")
    best, best_l = -np.inf, None
    lab = np.zeros(K, np.int64)

    def rec(p, m):
        nonlocal best, best_l
        if p == K:
            if feasible(lab, cannot):
                val = partition_value(lab, iface, neutral)
                if val > best + 1e-12:
                    best, best_l = val, lab.copy()
            return
        for c in range(m + 1):
            lab[p] = c
            rec(p + 1, max(m, c + 1))
    if K == 0:
        return np.zeros(0, np.int64), 0.0
    lab[0] = 0
    rec(1, 1)
    return best_l, best


def greedy_merge(K, iface, cfg_signed, sizes=None):
    """Deterministic constrained greedy merging of fragments (module doc, step 3).

    sizes: [K] node count per fragment (caps the per-side node requirement);
    None = unbounded (the full min_interface_nodes is always required).

    Returns (component label per fragment [K] contiguous, merges list,
    rejections {reason: count}, unresolved interface pairs [(cu, cv)] on
    final components, info).
    """
    from fruit3dgspp.reasoning.pair_mining import _UnionFindMutex
    neutral = float(cfg_signed["merge_neutral"])
    margin = float(cfg_signed["merge_margin"])
    min_n = int(cfg_signed["min_interface_support"])
    min_nodes = int(cfg_signed["min_interface_nodes"])
    uf = _UnionFindMutex(K)
    # live interface statistics keyed by component roots
    adj = [dict() for _ in range(K)]
    for t in range(len(iface["u"])):
        u, v = int(iface["u"][t]), int(iface["v"][t])
        if iface["hard"][t]:
            uf.add_cannot(u, v)
        rec = [int(iface["n"][t]), float(iface["sum_a"][t]), float(iface["sum_b"][t]),
               set(iface["side_u"][t].tolist()), set(iface["side_v"][t].tolist())]
        adj[u][v] = rec
        adj[v][u] = [rec[0], rec[1], rec[2], rec[4], rec[3]]
    version = np.zeros(K, np.int64)
    nsize = np.full(K, np.iinfo(np.int64).max, np.int64) if sizes is None else np.asarray(sizes, np.int64).copy()

    def need(c):
        return min(min_nodes, int(nsize[c]))

    def score(rec):
        return (rec[1] - rec[2]) / rec[0] - neutral

    heap = []

    def push(u, v):
        r = adj[u][v]
        heapq.heappush(heap, (-score(r), min(u, v), max(u, v), version[u], version[v]))

    for u in range(K):
        for v in adj[u]:
            if u < v:
                push(u, v)
    merges, rejected = [], {}
    rej_last = {}
    while heap:
        neg, u, v, vu, vv = heapq.heappop(heap)
        if version[u] != vu or version[v] != vv or uf.find(u) != u or uf.find(v) != v or v not in adj[u]:
            continue                                      # stale entry (a newer one was pushed)
        r = adj[u][v]
        s = score(r)
        reason = None
        if uf.conflict(u, v):
            reason = "hard_cannot_link"
        elif r[0] < min_n:
            reason = "insufficient_interface_edges"
        elif len(r[3]) < need(u) or len(r[4]) < need(v):
            reason = "insufficient_interface_nodes"
        elif s <= margin:
            reason = "margin"
        if reason is not None:
            rejected[reason] = rejected.get(reason, 0) + 1
            rej_last[(u, v)] = (reason, s)
            continue
        root = uf.union(u, v)
        other = v if root == u else u
        if sizes is not None:
            nsize[root] = nsize[u] + nsize[v]
        merges.append({"kept": int(root), "absorbed": int(other), "score": float(s), "edges": int(r[0])})
        # merge other's interfaces into root (additive statistics)
        del adj[root][other]
        del adj[other][root]
        for w, rw in list(adj[other].items()):
            if w in adj[root]:
                cur = adj[root][w]
                cur[0] += rw[0]
                cur[1] += rw[1]
                cur[2] += rw[2]
                cur[3] |= rw[3]
                cur[4] |= rw[4]
            else:
                adj[root][w] = [rw[0], rw[1], rw[2], set(rw[3]), set(rw[4])]
            back = adj[w].pop(other)
            if root in adj[w]:
                cw = adj[w][root]
                cw[0] += back[0]
                cw[1] += back[1]
                cw[2] += back[2]
                cw[3] |= back[3]
                cw[4] |= back[4]
            else:
                adj[w][root] = [back[0], back[1], back[2], set(back[3]), set(back[4])]
        adj[other] = {}
        version[root] += 1
        version[other] += 1
        for w in adj[root]:
            push(min(root, w), max(root, w))
    roots = np.array([uf.find(f) for f in range(K)], np.int64)
    _, comp = np.unique(roots, return_inverse=True)
    # unresolved = final adjacent components whose interface failed only on support / margin
    unresolved = set()
    for u in range(K):
        if uf.find(u) != u:
            continue
        for w, r in adj[u].items():
            if u < w and not uf.conflict(u, w):
                s = score(r)
                weak_support = r[0] < min_n or len(r[3]) < need(u) or len(r[4]) < need(w)
                if (weak_support and s > margin) or abs(s) <= margin:
                    unresolved.add((int(comp[u]), int(comp[w])))
    info = {"merges": len(merges), "rejections": rejected, "components": int(comp.max() + 1) if K else 0,
            "unresolved_interfaces": len(unresolved), "neutral": neutral, "margin": margin,
            "min_interface_support": min_n, "min_interface_nodes": min_nodes}
    return comp, merges, rejected, sorted(unresolved), info


def resolve_components(frag, comp, unresolved, min_support):
    """Per-node component labels plus confirmed / ambiguous status.

    Components joined by unresolved interfaces form one ambiguous region
    (instance_count_unresolved); components smaller than min_support nodes
    are unresolved (ambiguous), not dropped.

    Returns (instance [N] (-1 none), ambiguous_region [N] (-1 none; set for
    nodes of count-ambiguous regions AND of small unresolved components),
    confirmed component ids, info, small_node [N] bool (node of a component
    below min_support)).
    """
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    C = int(comp.max()) + 1 if comp.size else 0
    node_comp = np.where(frag >= 0, comp[np.maximum(frag, 0)], -1)
    size = np.bincount(node_comp[node_comp >= 0], minlength=C)
    small = size < int(min_support)
    # instance-count ambiguity only between two supported components; a tiny
    # unresolved piece stays unresolved itself without tainting its neighbour
    unresolved = [(u, v) for u, v in unresolved if not small[u] and not small[v]]
    amb = small.copy()
    if unresolved:
        amb[np.array(unresolved, np.int64).ravel()] = True
    # ambiguous regions: connected components of the unresolved-interface graph over ambiguous comps
    if C:
        uv = np.array(unresolved, np.int64).reshape(-1, 2)
        A = coo_matrix((np.ones(len(uv)), (uv[:, 0], uv[:, 1])), shape=(C, C))
        _, region = connected_components(A, directed=False)
    else:
        region = np.zeros(0, np.int64)
    conf_ids = np.nonzero(~amb)[0]
    remap = np.full(C, -1, np.int64)
    remap[conf_ids] = np.arange(len(conf_ids))
    instance = np.where(node_comp >= 0, remap[np.maximum(node_comp, 0)], -1)
    amb_ids = np.unique(region[amb]) if amb.any() else np.zeros(0, np.int64)
    rmap = {int(r): k for k, r in enumerate(amb_ids)}
    amb_region = np.full(len(frag), -1, np.int64)
    sel = node_comp >= 0
    amb_region[sel] = np.array([rmap[int(region[c])] if amb[c] else -1 for c in node_comp[sel]], np.int64)
    info = {"components": C, "confirmed_instances": int(len(conf_ids)),
            "ambiguous_regions": int(len(amb_ids)), "ambiguous_components": int(amb.sum()),
            "below_min_support": int((size < int(min_support)).sum()), "min_component_support": int(min_support)}
    small_node = (node_comp >= 0) & small[np.maximum(node_comp, 0)] if C else np.zeros(len(frag), bool)
    return instance, amb_region, conf_ids, info, small_node


def unit_cos01(x, proto):
    """(1 + cos) / 2 in [0, 1] for unit rows x and unit prototypes proto."""
    return 0.5 * (1.0 + np.einsum("nd,nd->n", x.astype(np.float64), proto))


def _prototypes(labels, core, X, valid):
    """{m: unit mean of valid core members} (None when no valid member)."""
    out = {}
    for m in np.unique(labels[labels >= 0]):
        sel = (labels == m) & core & valid
        if sel.any():
            v = X[sel].astype(np.float64).mean(0)
            out[int(m)] = v / max(np.linalg.norm(v), EPS)
        else:
            out[int(m)] = None
    return out


def signed_competitive_growth(labels, i, j, a, b, hard, eligible, refined, visual, visual_valid, embedding,
                              embedding_valid, cfg_signed):
    """Grow confirmed instances into eligible nodes (spec 9.6).

    Q(i, m) = [sum_k lambda_k T_k] / [sum_k lambda_k over active terms] - lambda_b B(i, m)
    with T_e = (1 + cos(e_i, z_m)) / 2, T_v = (1 + cos(fV_i, fV_m)) / 2,
    T_g = G(i, m) = max a_ij over edges to current members of m,
    T_s = y_i; B(i, m) = max soft repulsion b_ij over those edges. A term
    whose input is missing for node i is inactive (not negative evidence).
    Any hard cannot-link edge between i and a member of m blocks m for i.
    Accept the best m when Q >= growth_min_score and Q - Q_second >= growth_margin;
    a single adjacent instance needs Q >= growth_min_score and B == 0 (no
    fictitious competitor). Synchronous rounds, cores (initial labels) are
    immutable, prototypes come from the initial cores only.

    Returns (labels, grown_round [N] int16 (-1), info).
    """
    from fruit3dgspp.reasoning.region_growing import best_two
    lam = {k: float(cfg_signed["growth_weight_" + k]) for k in ("e", "v", "g", "s")}
    lam_b = float(cfg_signed["growth_weight_boundary"])
    min_score, margin = float(cfg_signed["growth_min_score"]), float(cfg_signed["growth_margin"])
    labels = labels.copy()
    core = labels >= 0
    pv = _prototypes(labels, core, visual, visual_valid) if visual is not None else {}
    pe = _prototypes(labels, core, embedding, embedding_valid) if embedding is not None else {}
    y = np.asarray(refined, np.float64)
    grown = np.full(len(labels), -1, np.int16)
    A_ = np.concatenate([i, j])
    B_ = np.concatenate([j, i])
    aa, bb, hh = np.concatenate([a, a]), np.concatenate([b, b]), np.concatenate([hard, hard])
    history = []
    Mx = int(labels.max()) + 2 if labels.size else 2
    for rnd in range(int(cfg_signed["growth_max_iters"])):
        sel = eligible[A_] & (labels[A_] < 0) & (labels[B_] >= 0)
        if not sel.any():
            break
        na, m, ea, eb, eh = A_[sel], labels[B_[sel]], aa[sel], bb[sel], hh[sel]
        key = na.astype(np.int64) * Mx + m
        uk, inv = np.unique(key, return_inverse=True)
        G = np.zeros(len(uk))
        np.maximum.at(G, inv, np.where(eh, 0.0, ea))
        Bm = np.zeros(len(uk))
        np.maximum.at(Bm, inv, np.where(eh, 0.0, eb))
        blocked = np.zeros(len(uk), bool)
        np.logical_or.at(blocked, inv, eh)
        node, inst = uk // Mx, uk % Mx
        num = lam["g"] * G
        den = np.full(len(uk), lam["g"])
        ys = np.isfinite(y[node])
        num[ys] += lam["s"] * y[node[ys]]
        den[ys] += lam["s"]
        for X, Xv, P, k in ((visual, visual_valid, pv, "v"), (embedding, embedding_valid, pe, "e")):
            if X is None:
                continue
            has = Xv[node] & np.array([P.get(int(t)) is not None for t in inst], bool)
            if has.any():
                proto = np.stack([P[int(t)] for t in inst[has]])
                num[has] += lam[k] * unit_cos01(X[node[has]], proto)
                den[has] += lam[k]
        Q = num / np.maximum(den, EPS) - lam_b * Bm
        Q[blocked] = -np.inf
        best, sq, has2 = best_two(node, Q)
        bn, bq, bm = node[best], Q[best], inst[best]
        single_ok = ~has2 & (bq >= min_score) & (Bm[best] == 0)
        with np.errstate(invalid="ignore"):                 # -inf - -inf (all blocked) -> NaN -> False
            multi_ok = has2 & (bq >= min_score) & ((bq - sq) >= margin)
        accept = single_ok | multi_ok
        history.append({"round": rnd, "frontier": int(len(bn)), "assigned": int(accept.sum()),
                        "contested": int((has2 & (bq >= min_score) & ~multi_ok).sum()),
                        "blocked_pairs": int(blocked.sum())})
        if not accept.any():
            break
        labels[bn[accept]] = bm[accept]
        grown[bn[accept]] = rnd
    info = {"rounds": len(history), "history": history, "grown": int((grown >= 0).sum()),
            "weights": dict(lam, boundary=lam_b), "min_score": min_score, "margin": margin,
            "terms_disabled": [k for k, X in (("v", visual), ("e", embedding)) if X is None]}
    return labels, grown, info


def signed_partition(graph, pairs, nodes, cfg_signed, cfg_pairs, visual=None, visual_valid=None, embedding=None,
                     embedding_valid=None):
    """Steps 1-4 of the module doc on the induced graph over `nodes` ([N] bool).

    Returns dict: instance [N], ambiguous_region [N], fragment [N], evidence
    (edge dict), merges, info (all diagnostics, objective and gap when small).
    """
    N = len(nodes)
    hard = boundary_edge_mask(graph, pairs)
    ev = signed_edge_evidence(graph, hard, cfg_pairs, visual, visual_valid, embedding, embedding_valid,
                              {k: float(cfg_signed["lambda_" + k]) for k in ("e", "v", "x", "g")})
    i, j = graph["i"], graph["j"]
    frag, thr, fst = microfragments(N, i, j, ev["a"], hard, nodes, float(cfg_signed["fragment_affinity_quantile"]),
                                    int(cfg_signed["fragment_max_size"]))
    iface = interface_table(frag, i, j, ev["a"], ev["b"], hard)
    K = iface["K"]
    sizes = np.bincount(frag[frag >= 0], minlength=K)
    comp, merges, rejected, unresolved, ginfo = greedy_merge(K, iface, cfg_signed, sizes)
    neutral = float(cfg_signed["merge_neutral"])
    info = {"edge_evidence": ev["info"], "fragments": fst, "interfaces": int(len(iface["u"])),
            "merge": ginfo, "objective_greedy": partition_value(comp, iface, neutral) if K else 0.0,
            "embedding_used": embedding is not None,
            "baseline": "direct_feature_baseline (no learned e_i)" if embedding is None else "learned_embedding"}
    if 0 < K <= int(cfg_signed["exhaustive_max_fragments"]):
        cannot = [(int(u), int(v)) for u, v, h in zip(iface["u"], iface["v"], iface["hard"]) if h]
        _, best = exhaustive_partition(K, iface, neutral, cannot)
        info["objective_exhaustive"] = best
        info["objective_gap"] = best - info["objective_greedy"]
    instance, amb_region, conf, rinfo, small = resolve_components(frag, comp, unresolved,
                                                                  int(cfg_signed["min_component_support"]))
    info["resolution"] = rinfo
    return {"instance": instance, "ambiguous_region": amb_region, "small": small, "fragment": frag,
            "evidence": ev, "merges": merges, "info": info}


def run_signed_instances(graph, pairs, refined, cfg, visual, visual_valid, embedding=None, embedding_valid=None):
    """Query-time instances from refined semantics (spec 9.2-9.6) -> InstanceResult + states.

    core = node_valid & y >= core_threshold (instance nodes), band =
    candidate_threshold <= y < core_threshold (growth only). Small unresolved
    core pieces may also be grown into; nodes of count-ambiguous regions are
    not (their ambiguity is kept).

    Returns (InstanceResult, state [N] int8 enum, ambiguous_region [N], info).
    """
    from fruit3dgspp.contracts import InstanceResult
    from fruit3dgspp.reasoning.instance import PROVENANCE_CLUSTER, PROVENANCE_GROWN, PROVENANCE_NONE
    sc = cfg["signed"]
    y = np.asarray(refined, np.float64)
    known = np.isfinite(y) & graph["node_valid"].astype(bool)
    core = known & (y >= sc["core_threshold"])
    band = known & (y >= sc["candidate_threshold"]) & ~core
    part = signed_partition(graph, pairs, core, sc, cfg["pairs"], visual, visual_valid, embedding, embedding_valid)
    labels = part["instance"]
    prov = np.where(labels >= 0, PROVENANCE_CLUSTER, PROVENANCE_NONE).astype(np.int8)
    info = dict(part["info"], core=int(core.sum()), band=int(band.sum()))
    if sc["growth"] and (labels >= 0).any():
        ev = part["evidence"]
        eligible = band | (core & (labels < 0) & part["small"])
        labels, grown, ginfo = signed_competitive_growth(labels, graph["i"], graph["j"], ev["a"], ev["b"],
                                                         ev["hard"], eligible, y, visual, visual_valid, embedding,
                                                         embedding_valid, sc)
        prov[grown >= 0] = PROVENANCE_GROWN
        info["growth"] = dict(ginfo, eligible=int(eligible.sum()))
    amb = part["ambiguous_region"]
    state = np.full(len(y), STATE_UNSUPPORTED, np.int8)
    state[known] = STATE_BACKGROUND
    state[band & (labels < 0)] = STATE_UNCERTAIN_SEMANTIC
    state[core & (labels < 0)] = STATE_SUPPORTED_FRUIT
    state[core & (labels < 0) & (amb >= 0) & ~part["small"]] = STATE_AMBIGUOUS_INSTANCE
    state[labels >= 0] = STATE_CONFIRMED_INSTANCE
    info["states"] = {STATE_NAMES[k]: int((state == k).sum()) for k in STATE_NAMES}
    info["confirmed_instances"] = int(len(np.unique(labels[labels >= 0])))
    info["instance_count_unresolved_regions"] = int(part["info"]["resolution"]["ambiguous_regions"])
    return InstanceResult(labels=labels, provenance=prov, ambiguous=[], info=info), state, amb, info
