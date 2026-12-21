"""REFERENCE (pre-2026-12-21) per-pair implementations of the MCM association, kept verbatim for tests only.

They hold every cannot-link in Python containers and loop over every cross-view region pair in Python, which
ran out of memory on tree01 (48k target regions); the production code in reasoning.mcm_instances is
vectorised and drops cannot-links that can never constrain a merge. Tests check both give the same result.
"""
import numpy as np

from fruit3dgspp.reasoning import mcm_instances as MI


def pair_cues(table, Z, VIS, mc):
    """Evidence of every cross-view pair of target regions -> dict of edge arrays (see module doc).

    Pairs with no shared co-observed support that are not cannot-links are UNKNOWN and only counted.
    """
    vc = MI.as_contributions(Z, VIS)
    V = vc.V
    fmin = mc["signature_min_fraction"]
    cols = {k: [] for k in ("a", "b", "overlap", "jaccard", "frac_a", "frac_b", "n_shared", "c_a", "c_b", "n_a",
                            "n_b", "cosine", "score", "status")}
    unknown_silent = 0
    # Every quantity below involves target-region columns only: restrict to them (identical values; the
    # per-pair vectors shrink from N to the Gaussians any target region touches).
    tg = np.nonzero(table.target)[0]
    pos = np.full(table.n, -1, np.int64)
    pos[tg] = np.arange(len(tg))
    keep = np.unique(table.F[tg].indices) if len(tg) else np.zeros(0, np.int64)
    Ft, Mt = table.F[tg][:, keep].tocsr(), table.M[tg][:, keep].tocsr()
    Ft.sort_indices()
    Mt.sort_indices()
    Zc, VISc = vc.compact(keep)
    tidx = [np.nonzero(table.target & (table.view == v))[0] for v in range(V)]
    from fruit3dgspp.progress import progress
    vpairs = [(va, vb) for va in range(V) for vb in range(va + 1, V) if tidx[va].size and tidx[vb].size]
    for va, vb in progress(vpairs, "[object-extract mcm] association: view pairs with target regions",
                           unit="pair") if len(vpairs) > 200 else vpairs:
            A, B = tidx[va], tidx[vb]
            J = VISc[va] & VISc[vb]
            W = np.minimum(Zc[va], Zc[vb]) * J
            FA, FB = Ft[pos[A]], Ft[pos[B]]
            den_a, den_b = FA @ W, FB @ W
            n_a = MI.participation_rows(FA, W)
            n_b = MI.participation_rows(FB, W)
            c_a = (Mt[pos[A]] @ VISc[vb].astype(np.float64)) / np.maximum(table.mass[A], 1e-30)
            c_b = (Mt[pos[B]] @ VISc[va].astype(np.float64)) / np.maximum(table.mass[B], 1e-30)
            # pairs sharing a co-observed, non-negligible contributor
            co = (MI._support(FA, J, fmin) @ MI._support(FB, J, fmin).T).tocoo()
            num = np.zeros((len(A), len(B)))
            nsh = np.zeros((len(A), len(B)))
            for x, y in zip(co.row, co.col):
                ia, fa = MI._row(Ft, pos[A[x]])
                ib, fb = MI._row(Ft, pos[B[y]])
                common, pa, pb = np.intersect1d(ia, ib, assume_unique=True, return_indices=True)
                xm = W[common] * np.minimum(fa[pa], fb[pb])
                num[x, y] = xm.sum()
                nsh[x, y] = MI.participation(xm)
            for x in range(len(A)):
                for y in range(len(B)):
                    a, b = A[x], B[y]
                    den = min(den_a[x], den_b[y])
                    ov = num[x, y] / den if den > 0 else 0.0
                    jac = num[x, y] / max(den_a[x] + den_b[y] - num[x, y], 1e-30)
                    small_is_a = table.mass_neff[a] <= table.mass_neff[b]
                    common_frac = c_a[x] if small_is_a else c_b[y]
                    cos = float(np.dot(table.descm[a], table.descm[b])) \
                        if table.desc_ok[a] and table.desc_ok[b] else np.nan
                    status, score = MI._classify_pair(ov, jac, nsh[x, y], common_frac, c_a[x], c_b[y], n_a[x], n_b[y],
                                                   cos, mc)
                    if status in (4, 5, 6) and num[x, y] <= 0:
                        unknown_silent += 1
                        continue
                    fra = num[x, y] / den_a[x] if den_a[x] > 0 else 0.0
                    frb = num[x, y] / den_b[y] if den_b[y] > 0 else 0.0
                    for k, val in (("a", a), ("b", b), ("overlap", ov), ("jaccard", jac), ("frac_a", fra),
                                   ("frac_b", frb), ("n_shared", nsh[x, y]),
                                   ("c_a", c_a[x]), ("c_b", c_b[y]), ("n_a", n_a[x]), ("n_b", n_b[y]),
                                   ("cosine", cos), ("score", score), ("status", status)):
                        cols[k].append(val)
    out = {k: np.asarray(v, np.int64 if k in ("a", "b", "status") else np.float64) for k, v in cols.items()}
    out["unknown_pairs_without_shared_support"] = unknown_silent
    return out


def constrained_union_find(n, a, b, score, cannot_a, cannot_b, margin):
    """Descending-score union-find with component-level cannot-link checks before every union.

    Args:
        n: number of nodes; (a, b, score): positive edges; (cannot_a, cannot_b): cannot-link pairs;
        margin: association_margin for the ambiguity flag.

    Returns:
        (root [n] component representative, edge_status [E] 1 accepted / 7 blocked / 8 redundant,
         ambiguous [n] bool, blocked examples list).
    """
    parent = np.arange(n)
    members = {k: {k} for k in range(n)}
    conf = {k: set() for k in range(n)}
    for x, y in zip(cannot_a, cannot_b):
        conf[int(x)].add(int(y))
        conf[int(y)].add(int(x))
    comp_conf = {k: set(conf[k]) for k in range(n)}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    order = sorted(range(len(a)), key=lambda e: (-score[e], int(a[e]), int(b[e])))
    status = np.zeros(len(a), np.int64)
    best = np.full(n, -np.inf)
    blocked = []
    for e in order:
        x, y = int(a[e]), int(b[e])
        rx, ry = find(x), find(y)
        if rx == ry:
            status[e] = 8
            continue
        if members[ry] & comp_conf[rx]:
            status[e] = 7
            blocked.append(e)
            continue
        if len(members[rx]) < len(members[ry]):
            rx, ry = ry, rx
        parent[ry] = rx
        members[rx] |= members.pop(ry)
        comp_conf[rx] |= comp_conf.pop(ry)
        status[e] = 1
        best[x] = max(best[x], score[e])
        best[y] = max(best[y], score[e])
    # a node is ambiguous when its attachment (best accepted edge) is not clearly better than a blocked
    # alternative; a node without any accepted edge was never attached, so a blocked edge cannot make it so
    ambiguous = np.zeros(n, bool)
    for e in blocked:
        for x in (int(a[e]), int(b[e])):
            if np.isfinite(best[x]) and score[e] >= best[x] - margin:
                ambiguous[x] = True
    root = np.array([find(k) for k in range(n)])
    return root, status, ambiguous, blocked


def composite_regions(n, cluster, a, b, frac_a, frac_b, positive, cannot_a, cannot_b, min_frac):
    """[n] bool: target regions that CONTAIN regions of two final clusters with negative evidence between
    them (a cannot-link edge between their members), e.g. one region covering two touching fruits whose fruits
    are separate, cannot-linked regions in other views. Spec: an A-B-C join where A and C have convincing
    negative evidence. Inner clusters without such evidence (an unassociated sub-part of the same fruit, a
    fragment that formed its own cluster) do not make the container composite.

    Region o is a substantial part of region r over a gate-passing (positive / blocked / redundant) edge when
    the share of o's co-observed support explained by r is >= min_frac and >= the share of r's support
    explained by o (o is the inner region; a single-fruit region is explained by a composite one but does not
    contain it), and o explains >= min_frac of r (two small, disjoint sub-parts of one fruit seen in
    different views are cannot-linked to each other but cover little of the fruit region: not a composite).
    Limitation: a region covering many fruits, each explaining < min_frac of it, is not flagged.

    Args: n regions; cluster [n] (-1 = not a target region); per edge a, b, frac_a (share of a's support
    explained by b), frac_b, positive (bool: edge passed the association gates); cannot-link pairs
    (cannot_a, cannot_b); min_frac threshold.
    """
    neg = set()
    for x, y in zip(cluster[np.asarray(cannot_a, np.int64)], cluster[np.asarray(cannot_b, np.int64)]):
        if x >= 0 and y >= 0 and x != y:
            neg.add((int(min(x, y)), int(max(x, y))))
    inner = {}                                                    # r -> {inner cluster: share of r explained}
    for k in np.nonzero(positive)[0]:
        x, y = int(a[k]), int(b[k])
        for r, o, f_r, f_o in ((x, y, frac_a[k], frac_b[k]), (y, x, frac_b[k], frac_a[k])):
            if f_o >= min_frac and f_o >= f_r and f_r >= min_frac and cluster[o] >= 0:     # o inside r, substantial
                d = inner.setdefault(r, {})
                d[int(cluster[o])] = max(d.get(int(cluster[o]), 0.0), float(f_r))
    out = np.zeros(n, bool)
    for r, d in inner.items():
        ks = sorted(d)
        out[r] = any((p, q) in neg for i, p in enumerate(ks) for q in ks[i + 1:])
    return out


def associate(table, Z, VIS, mc):
    """Cross-view association of the target regions -> dict.

    Constrained union-find over the positive edges (score order), then two ambiguity checks whose regions
    vote as unknown: (i) a region whose blocked edge scores within association_margin of its best accepted
    edge, (ii) a COMPOSITE region (composite_regions, threshold min_overlap) containing regions of two
    final clusters that are cannot-linked to each other. (ii) catches a region merging two touching fruits even when it joined one of
    them through a high-Jaccard edge (the other fruit mostly hidden in that pair of views), and a bridge
    region whose own best edge is a match with another composite region.

    Returns: cluster [n_regions] candidate id (-1 for non-target regions; ids ordered by the smallest member
    index), ambiguous / composite [n_regions], edges (pair_cues arrays with final statuses), cluster voting
    views, transitive-check violations.
    """
    cues = pair_cues(table, Z, VIS, mc)
    st = cues["status"]
    pos, cl = np.nonzero(st == 1)[0], np.nonzero(st == 2)[0]
    root, est, amb, _ = constrained_union_find(table.n, cues["a"][pos], cues["b"][pos], cues["score"][pos],
                                               cues["a"][cl], cues["b"][cl], mc["association_margin"])
    st[pos] = est
    cluster = np.full(table.n, -1, np.int64)
    roots = {}
    for k in np.nonzero(table.target)[0]:          # increasing index -> deterministic, smallest member first
        cluster[k] = roots.setdefault(int(root[k]), len(roots))
    viol = MI.cluster_conflicts(cluster, cues["a"][cl], cues["b"][cl])
    if viol:
        raise RuntimeError("cannot-link pairs inside one cluster after the constrained union-find: {}".format(viol[:5]))
    comp = composite_regions(table.n, cluster, cues["a"], cues["b"], cues["frac_a"], cues["frac_b"],
                             np.isin(st, (1, 7, 8)), cues["a"][cl], cues["b"][cl], mc["min_overlap"])
    amb = amb | comp
    views = {}
    for k in np.nonzero(table.target & ~amb)[0]:
        views.setdefault(int(cluster[k]), set()).add(int(table.view[k]))
    return {"cluster": cluster, "ambiguous": amb, "composite": comp, "edges": cues, "n_clusters": len(roots),
            "cluster_voting_views": {c: sorted(v) for c, v in views.items()}, "transitive_violations": len(viol)}
