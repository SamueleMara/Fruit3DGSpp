"""MCM cross-view instances: exact proposal signatures, constrained association, per-Gaussian voting.

Pure numpy / scipy functions first (testable without a GPU); the renderer-facing orchestration of
object-extract --backend mcm (extract_mcm_instances, write_mcm_diagnostics) is at the end.

Signatures (Stage C). For view v with disjoint region labels, beta_iv(p) the frozen renderer's compositing
weight of Gaussian i at pixel p (every contributor):
    z_vi  = sum_p beta_iv(p)                 (all pixels)
    m_vri = sum_p beta_iv(p) [label(p) = r]  (exact, one transpose render per chunk of region masks)
    f_vri = m_vri / z_vi in [0, 1]           (fraction of i's visible contribution explained by r)
plus the unassigned mass; sum_r m_vri + unassigned_vi = z_vi is checked (mass conservation).

Observability (mcm.observability). Gaussian i is OBSERVED in view v when
    contribution (default): omega_vi = z_vi / max_u z_ui >= signature_min_fraction (the renderer's own
                 compositing weight: an occluded Gaussian receives little transmittance, so its z is small
                 relative to its best view; the same omega weights the votes), or
    front_depth: geometry.surface_graph.front_visibility (centre depth within graph.depth_tol x local spacing
                 of the rendered depth). Measured on the real lemon scene (2026-12-18): target Gaussians
                 contribute (omega >= 0.05) in a median of 9 of 14 views but pass front_depth in 1; their
                 centres lie a median 7.7 spacings from the rendered depth (3DGS centres form a shell around
                 the surface), so front_depth starved association and voting. Kept for comparison.

Association. Only confident target_fruit regions are matched, and only across DIFFERENT views. For a
pair (a in view va, b in view vb) on the jointly observable set J (Gaussians observed in both views) with
w_i = min(z_va,i, z_vb,i):
    O     = sum_J w min(f_a, f_b) / min(sum_J w f_a, sum_J w f_b)     (overlap on the smaller signature)
    Jacc  = sum_J w min(f_a, f_b) / sum_J w max(f_a, f_b)
    n_shared = participation ratio (sum x)^2 / sum x^2 of x = w min(f_a, f_b): a weighted count of
            distinct contributing Gaussians (one stray contributor gives ~1)
    c_a   = sum_{i observed in vb} m_a,i / sum_i m_a,i                (a's mass observable in vb)
    common = c of the region with the smaller effective Gaussian count (participation ratio of m)
A positive edge needs common >= min_common_fraction, n_shared >= min_shared_gaussians and O >= min_overlap;
the DINO cosine of the pooled region descriptors is only a compatibility gate (>= min_cosine; not applied
when a descriptor is unreliable: token purity < 0.5). Edge score (union order) = (1 - w) cos + w Jacc
(upstream MCM's combination with the weighted Jaccard as the geometric term; Jacc alone without a
reliable cosine). O gates because it must admit fragments / partial views, but it cannot tell "same
surface" (Jacc ~ 1) from "one region contains another" (Jacc ~ 0.5: a region merging two fruits, or a
fragment); ordering by Jacc joins mutual same-surface matches first, so a containment (bridge) edge
meets the cannot-links of the fruits it would bridge instead of preceding them.
A cannot-link needs both surfaces observable in both views (c_a, c_b >= min_common_fraction), enough
co-observed support on each side (participation of w f >= min_shared_gaussians) and O <= conflict_max_overlap:
two co-observed, non-overlapping surfaces. Everything else is UNKNOWN (neither positive nor negative).
Positive edges are joined by a descending-score union-find that checks component-level cannot-links before
every union (MCM's matcher without frame-gap, top-k, one-to-one, same-view exclusivity, semantic-only
fallback or bridge edges). Same-view regions are never joined directly: only through other views.
AMBIGUOUS regions (votes count as unknown): a blocked edge within association_margin of the region's best
accepted edge, or a COMPOSITE region that contains (>= min_overlap of their co-observed support) regions of
two final clusters with cannot-link evidence between them (e.g. one region covering two touching fruits).

Known limitation (a SPLIT bias): two disjoint patches of ONE fruit that stay separate regions in two
views, each patch visible in both views, form a cannot-link and are never joined (no boundary-strength
check of the 3D surface between them is made).

Voting (Stage D). Each view gives a Gaussian one vote distribution over {candidate clusters, non-fruit
(confident background / leaf / wood regions), unknown (non-confident or ambiguous regions, unassigned
pixels)} = its f values, weighted by omega_vi = z_vi / max_v z_vi. A Gaussian is accepted for its winning
cluster when the winner is supported (f >= signature_min_fraction, front-visible) in >= min_vote_views
views, share >= min_vote_share and margin >= min_vote_margin over the informative (cluster + non-fruit)
mass, informative / (informative + unknown) >= min_vote_informative, and its semantic class is
target_fruit (or, with refine_ambiguous, it is supported, of unknown class with status low-views /
ambiguous and P(target) >= object_segmentation.roi_min_target_prob). Confident non-fruit classes veto.
Objects with fewer than min_object_gaussians accepted Gaussians or fewer than min_vote_views voting views
are rejected (their Gaussians unresolved, never deleted).
"""

import os
import time

import numpy as np

from fruit3dgspp.reasoning.object_segmentation import UNRESOLVED_REASONS as _BASE_REASONS

UNRESOLVED_NO_VOTE = 5
UNRESOLVED_REJECTED_OBJECT = 6
# codes 0-4 keep the meaning of reasoning.object_segmentation; 5 / 6 exist only in backend mcm outputs
UNRESOLVED_REASONS = dict(_BASE_REASONS)
UNRESOLVED_REASONS.update({UNRESOLVED_NO_VOTE: "no_multiview_proposal_vote",
                           UNRESOLVED_REJECTED_OBJECT: "rejected_object (too few Gaussians / voting views)"})
EDGE_STATUS = {1: "positive_accepted", 2: "cannot_link", 3: "rejected_low_cosine",
               4: "unknown_insufficient_common_support", 5: "unknown_insufficient_shared_support",
               6: "unknown_low_overlap", 7: "positive_blocked_by_cannot_link", 8: "positive_redundant"}
ORIGIN = {0: "none", 1: "known_target", 2: "promoted_ambiguous (refine_ambiguous)"}
KIND_CLUSTER, KIND_NONFRUIT, KIND_UNKNOWN = 0, 1, 2
MCM_VERSION = "1"


def observed_views(Z, fmin):
    """[V, N] bool: Gaussian i observed in view v when omega_vi = z_vi / max_u z_ui >= fmin and z_vi > 0.

    Z [V, N]: per-view total compositing weight (view_signatures z). Gaussians with no contribution anywhere
    are observed nowhere.
    """
    Z = np.asarray(Z, np.float64)
    zmax = Z.max(axis=0, keepdims=True)
    omega = np.where(zmax > 0, Z / np.where(zmax > 0, zmax, 1.0), 0.0)
    return (omega >= fmin) & (Z > 0)


def participation(x, axis=None):
    """(sum x)^2 / sum x^2: effective number of contributors of non-negative weights (0 when empty)."""
    x = np.asarray(x, np.float64)
    s, q = x.sum(axis=axis), (x * x).sum(axis=axis)
    return np.where(q > 0, s * s / np.where(q > 0, q, 1.0), 0.0)


# ------------------------------------------------------------------ signatures

def view_signatures(transpose, label, n_regions, chunk):
    """Exact per-region Gaussian masses of one view.

    Args:
        transpose: callable([C, H, W] float32 array) -> [N, C] array of sum_p beta_i(p) T_c(p) (the frozen
            renderer's transpose; a CPU contributor reference in tests).
        label: [H, W] int disjoint region labels (-1 none); n_regions: number of labels; chunk: masks per call.

    Returns:
        (z [N] float64, unassigned [N] float64, signatures [(ids int64 sorted, m float64)] per region,
         stats dict). Raises RuntimeError when sum_r m + unassigned differs from z (mass conservation).
    """
    label = np.asarray(label)
    base = np.asarray(transpose(np.stack([np.ones(label.shape), label < 0]).astype(np.float32)), np.float64)
    z, un = base[:, 0], base[:, 1]
    total = np.zeros_like(z)
    sigs = []
    for c0 in range(0, n_regions, chunk):
        ids = np.arange(c0, min(n_regions, c0 + chunk))
        T = (label[None] == ids[:, None, None]).astype(np.float32)
        Mx = np.asarray(transpose(T), np.float64)
        for j in range(len(ids)):
            col = Mx[:, j]
            nz = np.nonzero(col > 0)[0]
            sigs.append((nz, col[nz]))
            total += col
    zs = float(z.sum())
    resid = total + un - z
    tol = 1e-3 * max(zs, 1e-12)
    if np.abs(resid).sum() > tol or np.any(total > z * (1 + 1e-3) + 1e-6 * max(z.max(initial=0.0), 1e-12)):
        raise RuntimeError("region masses do not conserve the view's contribution mass (|residual| {:.3g} of {:.3g})"
                           .format(float(np.abs(resid).sum()), zs))
    nnz = [len(s[0]) for s in sigs]
    stats = {"z_sum": zs, "region_mass": float(total.sum()), "unassigned_mass": float(un.sum()),
             "residual_rel": float(np.abs(resid).sum() / max(zs, 1e-12)), "supported_gaussians": int((z > 0).sum()),
             "signature_nnz_mean": float(np.mean(nnz)) if nnz else 0.0, "signature_nnz_max": int(max(nnz, default=0))}
    return z, un, sigs, stats


class RegionTable(object):
    """Every final local region of every view, with sparse signatures (rows = global region index).

    Attributes: view [n], local [n], cls [n] confident class or -1, target [n] bool, desc [n, D] float32
    (unit, NaN rows unreliable), desc_ok [n], M / F csr [n, N] (mass m, fraction f), mass_neff [n].
    """

    def __init__(self, views, N, Z):
        from scipy import sparse
        rows, cols, vals, fvals = [], [], [], []
        self.view, self.local, self.cls, self.desc, self.desc_ok, self.records = [], [], [], [], [], []
        g = 0
        for v, vd in enumerate(views):
            for r, (ids, m) in enumerate(vd["signatures"]):
                rows.append(np.full(len(ids), g))
                cols.append(ids)
                vals.append(m)
                fvals.append(np.minimum(m / np.maximum(Z[v][ids], 1e-30), 1.0))
                self.view.append(v)
                self.local.append(r)
                self.cls.append(vd["classes"][r])
                d = vd["descriptors"][r]
                ok = d is not None and vd["purity"][r] >= 0.5
                self.desc.append(d if d is not None else None)
                self.desc_ok.append(ok)
                g += 1
        self.n, self.N = g, N
        def cat(a, dt):
            return np.concatenate(a).astype(dt) if a else np.zeros(0, dt)
        r_, c_ = cat(rows, np.int64), cat(cols, np.int64)
        self.M = sparse.csr_matrix((cat(vals, np.float64), (r_, c_)), shape=(g, N))
        self.F = sparse.csr_matrix((cat(fvals, np.float64), (r_, c_)), shape=(g, N))
        self.M.sort_indices()
        self.F.sort_indices()
        self.view, self.local, self.cls = (np.asarray(self.view, np.int64), np.asarray(self.local, np.int64),
                                           np.asarray(self.cls, np.int64))
        self.desc_ok = np.asarray(self.desc_ok, bool)
        D = next((len(d) for d in self.desc if d is not None), 0)
        self.descm = np.full((g, D), np.nan, np.float32)
        for k, d in enumerate(self.desc):
            if d is not None:
                self.descm[k] = d
        self.target = self.cls == 1
        msum = np.asarray(self.M.sum(1)).ravel()
        msq = np.asarray(self.M.multiply(self.M).sum(1)).ravel()
        self.mass_neff = np.where(msq > 0, msum * msum / np.where(msq > 0, msq, 1), 0.0)
        self.mass = msum


# ------------------------------------------------------------------ association

def _row(F, k):
    s, e = F.indptr[k], F.indptr[k + 1]
    return F.indices[s:e], F.data[s:e]


def pair_cues(table, Z, VIS, mc):
    """Evidence of every cross-view pair of target regions -> dict of edge arrays (see module doc).

    Pairs with no shared co-observed support that are not cannot-links are UNKNOWN and only counted.
    """
    V = Z.shape[0]
    fmin = mc["signature_min_fraction"]
    cols = {k: [] for k in ("a", "b", "overlap", "jaccard", "frac_a", "frac_b", "n_shared", "c_a", "c_b", "n_a",
                            "n_b", "cosine", "score", "status")}
    unknown_silent = 0
    tidx = [np.nonzero(table.target & (table.view == v))[0] for v in range(V)]
    for va in range(V):
        for vb in range(va + 1, V):
            A, B = tidx[va], tidx[vb]
            if not A.size or not B.size:
                continue
            J = VIS[va] & VIS[vb]
            W = np.minimum(Z[va], Z[vb]) * J
            FA, FB = table.F[A], table.F[B]
            den_a, den_b = FA @ W, FB @ W
            n_a = participation_rows(FA, W)
            n_b = participation_rows(FB, W)
            c_a = (table.M[A] @ VIS[vb].astype(np.float64)) / np.maximum(table.mass[A], 1e-30)
            c_b = (table.M[B] @ VIS[va].astype(np.float64)) / np.maximum(table.mass[B], 1e-30)
            # pairs sharing a co-observed, non-negligible contributor
            co = (_support(FA, J, fmin) @ _support(FB, J, fmin).T).tocoo()
            num = np.zeros((len(A), len(B)))
            nsh = np.zeros((len(A), len(B)))
            for x, y in zip(co.row, co.col):
                ia, fa = _row(table.F, A[x])
                ib, fb = _row(table.F, B[y])
                common, pa, pb = np.intersect1d(ia, ib, assume_unique=True, return_indices=True)
                xm = W[common] * np.minimum(fa[pa], fb[pb])
                num[x, y] = xm.sum()
                nsh[x, y] = participation(xm)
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
                    status, score = _classify_pair(ov, jac, nsh[x, y], common_frac, c_a[x], c_b[y], n_a[x], n_b[y],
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


def _support(F, J, fmin):
    """csr 0/1 of entries with f >= fmin on columns where J (stored entries only: never densified)."""
    X = F.multiply(J[None, :].astype(np.float64)).tocsr()
    X.data = (X.data >= fmin).astype(np.float64)
    X.eliminate_zeros()
    return X


def participation_rows(F, W):
    """Participation ratio of every row of (F * W) (csr F [n, N], dense W [N])."""
    s = np.asarray(F @ W).ravel()
    q = np.asarray(F.multiply(F) @ (W * W)).ravel()
    return np.where(q > 0, s * s / np.where(q > 0, q, 1.0), 0.0)


def _classify_pair(ov, jac, n_shared, common, c_a, c_b, n_a, n_b, cos, mc):
    """(status, score) of one pair: positive, cannot-link, rejected, or unknown (EDGE_STATUS codes)."""
    mcf, msh = mc["min_common_fraction"], mc["min_shared_gaussians"]
    if c_a >= mcf and c_b >= mcf and n_a >= msh and n_b >= msh and ov <= mc["conflict_max_overlap"]:
        return 2, np.nan
    if common < mcf:
        return 4, np.nan
    if n_shared < msh:
        return 5, np.nan
    if ov < mc["min_overlap"]:
        return 6, np.nan
    if np.isfinite(cos) and cos < mc["min_cosine"]:
        return 3, np.nan
    gw = mc["geometry_weight"]
    return 1, float((1 - gw) * cos + gw * jac) if np.isfinite(cos) else float(jac)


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


def cluster_conflicts(labels, cannot_a, cannot_b):
    """Cannot-link pairs that ended inside one cluster (must be empty: transitive-join check)."""
    la, lb = labels[np.asarray(cannot_a, np.int64)], labels[np.asarray(cannot_b, np.int64)]
    bad = (la == lb) & (la >= 0)
    return [(int(x), int(y)) for x, y in zip(np.asarray(cannot_a)[bad], np.asarray(cannot_b)[bad])]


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
    viol = cluster_conflicts(cluster, cues["a"][cl], cues["b"][cl])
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


# ------------------------------------------------------------------ voting

def vote(table, Z, VIS, cluster, ambiguous, mc):
    """Per-Gaussian vote statistics (see module doc) -> dict of [N] arrays.

    winner: best cluster or -1; share / margin over the informative mass; informative_fraction;
    support_views of the winner; nonfruit and unknown mass; cluster_mass (all clusters).
    """
    N, V = table.N, Z.shape[0]
    zmax = Z.max(0)
    omega = np.where(zmax[None] > 0, Z / np.where(zmax[None] > 0, zmax[None], 1.0), 0.0)
    fmin = mc["signature_min_fraction"]
    nonfruit = np.zeros(N)
    unknown = np.zeros(N)
    keys, vals, vkeys = [], [], []
    C = int(cluster.max()) + 1 if (cluster >= 0).any() else 1
    assigned = np.zeros((V, N))
    for g in range(table.n):
        ids, f = _row(table.F, g)
        v = table.view[g]
        assigned[v, ids] += f
        w = omega[v, ids] * f
        if table.target[g] and not ambiguous[g]:
            k = int(cluster[g])
            keys.append(ids * C + k)
            vals.append(w)
            sup = (f >= fmin) & VIS[v, ids]
            vkeys.append((ids[sup] * C + k) * V + v)
        elif table.cls[g] >= 0 and not table.target[g]:
            np.add.at(nonfruit, ids, w)
        else:
            np.add.at(unknown, ids, w)
    unknown += (omega * np.clip(1.0 - assigned, 0.0, 1.0) * (Z > 0)).sum(0)   # unassigned pixels of each view
    winner = np.full(N, -1, np.int64)
    top1, top2 = np.zeros(N), np.zeros(N)
    cmass = np.zeros(N)
    sviews = np.zeros(N, np.int64)
    if keys:
        kk, vv = np.concatenate(keys), np.concatenate(vals)
        uk, inv = np.unique(kk, return_inverse=True)
        s = np.bincount(inv, weights=vv)
        gi, ci = uk // C, uk % C
        np.add.at(cmass, gi, s)
        order = np.lexsort((ci, -s, gi))            # per Gaussian: score descending, then smaller cluster id
        gi_o, ci_o, s_o = gi[order], ci[order], s[order]
        first = np.r_[True, gi_o[1:] != gi_o[:-1]]
        winner[gi_o[first]] = ci_o[first]
        top1[gi_o[first]] = s_o[first]
        second = np.r_[False, (gi_o[1:] == gi_o[:-1]) & first[:-1]]
        top2[gi_o[second]] = s_o[second]
        vk = np.unique(np.concatenate(vkeys)) if vkeys else np.zeros(0, np.int64)
        gc = vk // V
        uk2, cnt = np.unique(gc, return_counts=True)
        has = winner >= 0
        wk = np.where(has, np.arange(N) * C + np.maximum(winner, 0), -1)
        pos = np.searchsorted(uk2, wk)
        ok = has & (pos < len(uk2)) & (uk2[np.minimum(pos, len(uk2) - 1)] == wk)
        sviews[ok] = cnt[pos[ok]]
    informative = cmass + nonfruit
    runner = np.maximum(top2, nonfruit)
    with np.errstate(invalid="ignore", divide="ignore"):
        share = np.where(informative > 0, top1 / informative, 0.0)
        margin = np.where(informative > 0, (top1 - runner) / informative, 0.0)
        inf_frac = np.where(informative + unknown > 0, informative / (informative + unknown), 0.0)
    return {"winner": winner, "share": share, "margin": margin, "informative_fraction": inf_frac,
            "support_views": sviews, "nonfruit": nonfruit, "unknown": unknown, "cluster_mass": cmass}


def decide(votes, sem_class, sem_status, valid, p_target, cluster_voting_views, mc, sc):
    """Final per-Gaussian assignment -> (instance [N], semantic class [N], unresolved reason [N], origin [N], info).

    Compact instance ids follow the candidate cluster id order; info maps them back.
    """
    N = len(sem_class)
    w = votes["winner"]
    known_target = sem_class == 1
    promote = np.zeros(N, bool)
    if mc["refine_ambiguous"]:
        promote = valid & (sem_class < 0) & np.isin(sem_status, (2, 3)) & \
            (np.nan_to_num(p_target, nan=0.0) >= sc["roi_min_target_prob"])
    eligible_sem = known_target | promote
    ok_views = votes["support_views"] >= mc["min_vote_views"]
    ok_inf = votes["informative_fraction"] >= mc["min_vote_informative"]
    ok_vote = (votes["share"] >= mc["min_vote_share"]) & (votes["margin"] >= mc["min_vote_margin"])
    acc = (w >= 0) & ok_views & ok_inf & ok_vote & eligible_sem
    reason = np.zeros(N, np.int8)
    reason[eligible_sem & (w < 0)] = UNRESOLVED_NO_VOTE
    reason[eligible_sem & (w >= 0) & ~(ok_views & ok_inf)] = 1
    reason[eligible_sem & (w >= 0) & ok_views & ok_inf & ~ok_vote] = 3
    # objects: enough accepted Gaussians and enough voting views, else rejected (unresolved)
    raw = np.where(acc, w, -1)
    ids, cnt = np.unique(raw[raw >= 0], return_counts=True)
    keep, rejected = [], {}
    for k, c in zip(ids, cnt):
        nv = len(cluster_voting_views.get(int(k), []))
        if c >= sc["min_object_gaussians"] and nv >= mc["min_vote_views"]:
            keep.append(int(k))
        else:
            rejected[int(k)] = {"accepted_gaussians": int(c), "voting_views": nv}
    rej = acc & ~np.isin(raw, keep)
    reason[rej] = UNRESOLVED_REJECTED_OBJECT
    acc &= ~rej
    compact = {k: i for i, k in enumerate(sorted(keep))}
    inst = np.full(N, -1, np.int64)
    inst[acc] = [compact[int(k)] for k in raw[acc]]
    origin = np.zeros(N, np.int8)
    origin[acc & known_target] = 1
    origin[acc & ~known_target] = 2
    cls = np.where(acc, 1, sem_class).astype(np.int64)
    info = {"object_to_cluster": {int(i): int(k) for k, i in compact.items()}, "rejected_clusters": rejected,
            "accepted_gaussians": int(acc.sum()), "promoted_gaussians": int((origin == 2).sum()),
            "confident_nonfruit_vetoed": int(((w >= 0) & (sem_class >= 0) & (sem_class != 1)).sum())}
    return inst, cls, reason, origin, info


# ------------------------------------------------------------------ renderer-facing orchestration

def _gpu_transpose(cam, gaussians, pipe):
    """transpose callable of one camera on the frozen renderer (autograd on a disposable field only)."""
    import torch
    from fruit3dgspp.features.lifting import transpose_render

    def f(T):
        t = torch.from_numpy(np.ascontiguousarray(T, dtype=np.float32)).cuda()
        return transpose_render(cam, gaussians, pipe, t).double().cpu().numpy()
    return f


def _view_evidence(cam, gaussians, pipe, out, space, Pf, known, mc):
    """ViewEvidence of one camera: rendered four-class mass, cached tokens, LoG edges, rendered depth."""
    import torch
    from fruit3dgspp.features.grid import pixel_token_index
    from fruit3dgspp.features.mcm_regions import ViewEvidence, normalize_depth
    from fruit3dgspp.geometry.surface_graph import rendered_depth
    from fruit3dgspp.io import read_feature_map
    from fruit3dgspp.third_party.mcm import merge as MM
    from fruit3dgspp.visualization import render_channels
    mg = mc["merge"]
    V, K, U = render_channels(cam, gaussians, pipe, Pf, known, min_known=1e-12)
    num = np.nan_to_num(V) * K[None]
    H, W = K.shape
    fmap, _ = read_feature_map(out, space, cam.image_name)
    g = fmap.grid
    if abs(W / float(H) - g.orig_w / float(g.orig_h)) > 0.01 * (g.orig_w / float(g.orig_h)):
        raise ValueError("render and cached feature image of {} have different aspect ratios".format(cam.image_name))
    tok = pixel_token_index(g, H, W)
    F_tok = np.asarray(fmap.features, np.float32).reshape(-1, fmap.features.shape[-1])
    F_tok = F_tok / np.maximum(np.linalg.norm(F_tok, axis=1, keepdims=True), 1e-12)
    tvalid = np.asarray(fmap.valid).reshape(-1)
    tok = np.where((tok >= 0) & tvalid[np.maximum(tok, 0)], tok, -1)
    with torch.no_grad():
        D, A = rendered_depth(cam, gaussians, pipe)
        rgb = (cam.original_image.detach().clamp(0, 1).permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8)
    depth, dinfo = normalize_depth(D.cpu().numpy(), A.cpu().numpy(), mc["depth_min_alpha"])
    grad = MM.depth_gradients(depth, mg["depth_gradient_sigma"]) if depth is not None else None
    edge = MM.LoGEdgeDetector(mg["log_sigma"], mg["laplacian_ksize"]).compute(rgb)
    return ViewEvidence(num, K, U, tok, F_tok, edge, depth, grad), rgb, dinfo


def extract_mcm_instances(dataset, out, cfg, srec, sem, cams, gaussians, pipe, node_h, log=print):
    """object_segmentation.backend mcm: proposals -> local regions -> signatures -> association -> votes.

    Args:
        srec / sem: semantic.json record and semantic_field.npz arrays; cams: the feature cameras;
        node_h: [N] surface-graph spacing (front visibility tolerance).

    Returns dict: instance [N], semantic_class [N], reason [N], origin [N], votes, association, per-view
    records / label images / panel inputs, info and the generated files read (path, sha256, origin).
    """
    import torch
    from fruit3dgspp.features import mcm_regions as MR
    from fruit3dgspp.geometry.surface_graph import front_visibility
    from fruit3dgspp.progress import progress
    mc, sf, sc = cfg["mcm"], cfg["semantic_field"], cfg["object_segmentation"]
    if not mc["region_id"]:
        raise ValueError("object-extract --backend mcm needs mcm.region_id (run propose-regions first)")
    t_all = time.time()
    rdir, man = MR.load_regions(out, mc["region_id"])
    MR.check_regions(man, srec, [c.image_name for c in cams], dataset)
    N = len(sem["class"])
    Pf = sem["p_final"].astype(np.float32)
    known = (sem["valid"].astype(bool) & (sem["status"] == 0)).astype(np.float32)
    ht = torch.from_numpy(np.nan_to_num(node_h, nan=0.0)).float().cuda()
    Z = np.zeros((len(cams), N), np.float32)
    VIS = np.zeros((len(cams), N), bool)
    views, files = [], []
    for v, cam in enumerate(progress(cams, "[object-extract mcm] views", unit="view")):
        t0 = time.time()
        masks0, info, (H0, W0), frec = MR.read_view_proposals(rdir, man, cam.image_name)
        files.append(frec)
        H, W = int(cam.image_height), int(cam.image_width)
        masks, kept = MR.map_masks_nearest(masks0, H0, W0, H, W)
        quality = (info["predicted_iou"].astype(np.float64) * info["stability_score"])[kept]
        ev, rgb, dinfo = _view_evidence(cam, gaussians, pipe, out, srec["space_id"], Pf, known, mc)
        min_area = max(1, int(round(mc["min_area_px"] * (H * W) / float(H0 * W0))))
        res = MR.build_view_regions(masks, quality, ev, mc, sf["min_margin"], min_area)
        t1 = time.time()
        z, un, sigs, mstats = view_signatures(_gpu_transpose(cam, gaussians, pipe), res["label"],
                                              len(res["regions"]), mc["signature_chunk"])
        if mc["observability"] == "front_depth":
            with torch.no_grad():
                VIS[v] = front_visibility(cam, gaussians, pipe, ht, float(cfg["graph"]["depth_tol"]),
                                          float(cfg["graph"]["acc_min"]))[0].cpu().numpy()
        Z[v] = z
        regions = res["regions"]
        panel = v < mc["export_views"]                    # keep images only for the exported panels
        views.append({"name": cam.image_name, "signatures": sigs, "classes": [r.cls for r in regions],
                      "descriptors": [r.stats["descriptor"] for r in regions],
                      "purity": [r.stats["token_purity"] for r in regions],
                      "records": [MR.region_record(r, k) for k, r in enumerate(regions)],
                      "label": res["label"] if panel else None, "raw_masks": masks if panel else None,
                      "rgb": rgb if panel else None, "class_mass": ev.num if panel else None,
                      "known": ev.K if panel else None,
                      "report": {"image_sha256": man["views"][cam.image_name]["image_sha256"], "proposals": len(masks0),
                                 "proposals_on_render_grid": len(masks), "render_size": [H, W],
                                 "proposal_size": [H0, W0], "proposal_classes": {
                                     str(c): int((res["proposal_classes"] == c).sum()) for c in (-1, 0, 1, 2, 3)},
                                 "arbitration": res["arbitration"], "merge": res["merge"], "depth": dinfo,
                                 "mass": mstats,
                                 "seconds_regions": t1 - t0, "seconds_signatures": time.time() - t1}})
        log("[object-extract mcm] {}: {} proposals -> {} regions ({} target), {:.1f}s".format(
            cam.image_name, len(masks0), len(regions), sum(r.cls == 1 for r in regions), time.time() - t0))
    if mc["observability"] == "contribution":
        VIS = observed_views(Z, mc["signature_min_fraction"])
    for v, rec in enumerate(views):
        rec["report"]["observed_gaussians"] = int(VIS[v].sum())
    t2 = time.time()
    table = RegionTable(views, N, Z)
    assoc = associate(table, Z, VIS, mc)
    votes = vote(table, Z, VIS, assoc["cluster"], assoc["ambiguous"], mc)
    inst, cls, reason, origin, dinfo = decide(votes, sem["class"].astype(np.int64), sem["status"],
                                              sem["valid"].astype(bool), sem["p_final"][:, 1],
                                              assoc["cluster_voting_views"], mc, sc)
    info = {"mcm_version": MCM_VERSION, "region_id": mc["region_id"], "region_digest": man["input_digest"],
            "status": "OK" if table.target.any() else "NO_SUPPORTED_TARGET_REGIONS",
            "regions_total": int(table.n), "target_regions": int(table.target.sum()),
            "ambiguous_regions": int(assoc["ambiguous"].sum()), "candidate_clusters": assoc["n_clusters"],
            "edges_by_status": {EDGE_STATUS[k]: int((assoc["edges"]["status"] == k).sum()) for k in EDGE_STATUS},
            "unknown_pairs_without_shared_support": assoc["edges"]["unknown_pairs_without_shared_support"],
            "transitive_violations": assoc["transitive_violations"], "decision": dinfo,
            "seconds_views": t2 - t_all, "seconds_association_voting": time.time() - t2,
            "note": "proposal-assisted (SAM regions on RGB), annotation-free; not a pure mask-free result"}
    if not table.target.any():
        log("[object-extract mcm] no confident target_fruit region in any view: 0 objects (no fallback)")
    return {"instance": inst, "semantic_class": cls, "reason": reason, "origin": origin, "votes": votes,
            "association": assoc, "table": table, "views": views, "info": info, "files": files}


def write_mcm_diagnostics(odir, res, sem_class, colors, n_views):
    """Additive diagnostics under <odir>/mcm: regions_global.json, association_edges.npz, votes.npz, views/."""
    from fruit3dgspp.io import write_json
    d = os.path.join(odir, "mcm")
    os.makedirs(d, exist_ok=True)
    table, assoc, inst = res["table"], res["association"], res["instance"]
    to_obj = {c: o for o, c in res["info"]["decision"]["object_to_cluster"].items()}
    out_views, g = [], 0
    for vd in res["views"]:
        regs = []
        for rec in vd["records"]:
            c = int(assoc["cluster"][g])
            regs.append(dict(rec, global_region=g, candidate_cluster=c if c >= 0 else None,
                             object_id=to_obj.get(c), ambiguous_association=bool(assoc["ambiguous"][g])))
            g += 1
        out_views.append({"view": vd["name"], "report": vd["report"], "regions": regs})
    clusters = {}
    for k in range(table.n):
        c = int(assoc["cluster"][k])
        if c >= 0:
            clusters.setdefault(c, []).append([res["views"][int(table.view[k])]["name"], int(table.local[k])])
    rej = res["info"]["decision"]["rejected_clusters"]
    write_json(os.path.join(d, "regions_global.json"), {
        "info": res["info"], "views": out_views,
        "clusters": {str(c): {"members": m, "voting_views": assoc["cluster_voting_views"].get(c, []),
                              "object_id": to_obj.get(c), "rejected": rej.get(c),
                              "status": "object" if c in to_obj else ("rejected" if c in rej else
                                                                      "no accepted Gaussians")}
                     for c, m in sorted(clusters.items())},
        "edge_status_codes": EDGE_STATUS, "origin_codes": ORIGIN,
        "note": "association edges are cross-view only; merges inside a view come from the local MCM merge "
                "(regions[].sources), cross-view joins from shared rendered geometry; the 3D render consistency "
                "is not independent corroboration of the 2D proposals"})
    e = assoc["edges"]
    np.savez(os.path.join(d, "association_edges.npz"), **{k: v for k, v in e.items() if isinstance(v, np.ndarray)},
             view_a=table.view[e["a"]], view_b=table.view[e["b"]], local_a=table.local[e["a"]],
             local_b=table.local[e["b"]])
    vt = res["votes"]
    np.savez_compressed(os.path.join(d, "votes.npz"), instance_id=inst.astype(np.int32),
                        original_class=sem_class.astype(np.int8), final_class=res["semantic_class"].astype(np.int8),
                        origin=res["origin"], unresolved_reason=res["reason"],
                        **{k: v.astype(np.float32 if v.dtype.kind == "f" else np.int32) for k, v in vt.items()})
    if n_views > 0:
        _write_panels(os.path.join(d, "views"), res, colors, to_obj, n_views)
    return d


def _outline(label):
    """[H, W] bool: pixels whose 4-neighbour label differs (region boundaries)."""
    b = np.zeros(label.shape, bool)
    b[:, 1:] |= label[:, 1:] != label[:, :-1]
    b[1:, :] |= label[1:, :] != label[:-1, :]
    return b


def _write_panels(d, res, colors, to_obj, n_views):
    """Per-view 2 x 3 panel: RGB | SAM proposals | merged regions | 4-class render | region classes | objects."""
    from PIL import Image
    from scipy import ndimage
    from fruit3dgspp import visualization as Vz
    os.makedirs(d, exist_ok=True)
    pal = Vz.label_colors(4096)
    cc = np.array([colors[n] for n in ("background", "target_fruit", "leaf", "wood")], np.uint8)
    unk = np.array(colors["unknown"], np.uint8)
    assoc, g0 = res["association"], 0
    for vd in res["views"][:n_views]:
        rgb, lab = vd["rgb"], vd["label"]
        H, W = lab.shape
        dim = (rgb * 0.5).astype(np.uint8)
        p_sam = dim.copy()
        for m in vd["raw_masks"]:
            sl = m.slices()
            edge = m.crop & ~ndimage.binary_erosion(m.crop)
            p_sam[sl][edge] = 255
        p_reg = rgb.copy()
        p_reg[_outline(lab)] = [255, 255, 0]
        K = vd["known"]
        cm = vd["class_mass"]
        arg = np.argmax(cm, 0)
        p_cls = np.where((K >= 0.05)[..., None], cc[arg], unk[None, None]).astype(np.uint8)
        p_cls[K < 1e-3] = 0
        p_rc = dim.copy()
        p_obj = dim.copy()
        nreg = len(vd["records"])
        for k in range(nreg):
            sel = lab == k
            c = vd["records"][k]["class"]
            p_rc[sel] = cc[c] if c >= 0 else unk
            gk = g0 + k
            cl = int(assoc["cluster"][gk])
            if assoc["ambiguous"][gk]:
                p_obj[sel] = unk
            elif cl in to_obj:
                p_obj[sel] = pal[to_obj[cl] % 4096]
            elif cl >= 0:
                p_obj[sel] = (0.5 * dim[sel] + 0.5 * np.array([200, 200, 200])).astype(np.uint8)
        g0 += nreg
        p_obj[_outline(lab)] = 0
        caps = ["RGB", "SAM proposals ({})".format(len(vd["raw_masks"])), "regions after arbitration + merge",
                "4-class render (magenta: unknown)", "region classes (magenta: not confident)",
                "objects by global id (magenta: ambiguous, grey: unaccepted)"]
        tiles = [Vz.caption(t, c) for t, c in zip((rgb, p_sam, p_reg, p_cls, p_rc, p_obj), caps)]
        grid = np.concatenate([np.concatenate(tiles[:3], 1), np.concatenate(tiles[3:], 1)], 0)
        Image.fromarray(grid).save(os.path.join(d, os.path.splitext(vd["name"])[0] + ".png"))
    # remaining views still advance the global region index only (nothing to draw)
