"""Boundary-aware oversegmentation, fragment merging and cuts (Stages G2-G3).

* felzenszwalb_fragments: conservative oversegmentation of the instance
  graph (Felzenszwalb & Huttenlocher 2004, graph version): edges sorted by
  dissimilarity delta = 1 - w; two components merge when
      delta <= min(Int(A) + k/|A|, Int(B) + k/|B|)
  with Int the largest internal delta (MST edge). Small k = conservative.
  Components below fragment_min_size are then joined to their best-connected
  neighbour (only through an existing edge).
* merge_fragments: priority-queue agglomeration of fragments. The score of
  an adjacent pair (a, b) is
      s_ab = min(1, mean_w(a, b) / w_ref) * min(1, n_ab / min_contact) * exp(-(1 - cos(z_a, z_b)) / sigma_f)
  with mean_w the mean instance affinity over the n_ab edges joining them,
  w_ref the median affinity of the whole instance graph (label-free scale);
  when at least min_contact joining edges have a reliable concavity
  measurement, s_ab is further multiplied by (1 - their concave fraction):
  a contact crease is separating evidence, a convex continuation is not
  (distance, DINO, colour and concavity already inside) and z the
  size-weighted DINO prototypes, recomputed after every merge (so chains of
  weak transitive edges are re-scored against the merged group).
      s >= merge_threshold                       -> merge (continuity)
      separate_threshold <= s < merge_threshold  -> merge, group flagged AMBIGUOUS
                                                    (no reliable separating evidence;
                                                     never a fabricated split)
      s < separate_threshold                     -> kept apart (separating evidence)
  Every decision is recorded.
* ncut_partition: recursive spectral normalised-cut bisection of each
  connected candidate component: the Fiedler vector sweep gives the
  minimum-Ncut bisection; it is ACCEPTED only when the boundary contrast
      contrast = mean affinity of the cut edges / mean affinity of the
                 edges inside the two sides
  is below ncut_threshold and both sides reach min_size. (The raw Ncut value
  shrinks with graph size even on a homogeneous surface, so it is reported
  but not thresholded.) A component whose best cut has contrast below
  ambiguous_factor * threshold is kept whole and flagged ambiguous.
* seeded_microcluster_instances: adapter to the legacy seeded microcluster
  merge (utils/cluster_utils.py, unchanged), with seeds = 3D fragment-core
  Gaussians and distances 1 - w on the sparse instance graph.

No fruit radius, fruit count or manual seed is used anywhere.
"""

import heapq

import numpy as np


# ------------------------------------------------------------------ G2 oversegmentation

def felzenszwalb_fragments(num_nodes, i, j, w, nodes, scale, min_size):
    """Fragment id per node ([N] int64, -1 outside `nodes`)."""
    from utils.cluster_utils import UnionFind
    delta = 1.0 - np.asarray(w, dtype=np.float64)
    order = np.argsort(delta, kind="stable")
    uf = UnionFind(int(num_nodes))
    size = np.ones(num_nodes, dtype=np.int64)
    internal = np.zeros(num_nodes)
    for e in order:
        a, b = uf.find(int(i[e])), uf.find(int(j[e]))
        if a == b:
            continue
        if delta[e] <= min(internal[a] + scale / size[a], internal[b] + scale / size[b]):
            uf.union(a, b)
            r = uf.find(a)
            size[r] = size[a] + size[b]
            internal[r] = delta[e]                       # edges are processed in increasing delta
    for e in order:                                      # absorb tiny components (through real edges)
        a, b = uf.find(int(i[e])), uf.find(int(j[e]))
        if a != b and (size[a] < min_size or size[b] < min_size):
            uf.union(a, b)
            r = uf.find(a)
            size[r] = size[a] + size[b]
            internal[r] = max(internal[a], internal[b], delta[e])
    roots = np.array([uf.find(k) for k in range(num_nodes)])
    labels = np.where(nodes, roots, -1)
    from fruit3dgspp.reasoning.instance import renumber
    return renumber(labels)


# ------------------------------------------------------------------ fragment statistics

def fragment_stats(frag, i, j, w, visual=None, visual_valid=None, kappa=None, core_quantile=0.5):
    """Per-fragment and per-adjacent-pair aggregates.

    Returns dict:
        K, size [K], proto_sum [K, D] (sum of valid visual features) or None,
        proto_n [K], pairs {(a, b): {"n": edges, "sum_w": .., "n_concave": .., "n_kappa": ..}},
        core [N] bool (the core_quantile most internally connected nodes of
        each fragment), medoid [K] node with the largest internal weighted degree.
    """
    N = len(frag)
    K = int(frag.max()) + 1 if (frag >= 0).any() else 0
    nodes = np.nonzero(frag >= 0)[0]
    size = np.bincount(frag[nodes], minlength=K)
    fa, fb = frag[i], frag[j]
    both = (fa >= 0) & (fb >= 0)
    inside = both & (fa == fb)
    deg_in = np.zeros(N)
    np.add.at(deg_in, i[inside], w[inside])
    np.add.at(deg_in, j[inside], w[inside])
    core = np.zeros(N, dtype=bool)
    medoid = np.full(K, -1, dtype=np.int64)
    order = np.lexsort((-deg_in[nodes], frag[nodes]))      # by fragment, then degree descending
    sorted_nodes = nodes[order]
    starts = np.searchsorted(frag[sorted_nodes], np.arange(K))
    for k in range(K):
        members = sorted_nodes[starts[k]:starts[k] + size[k]]
        medoid[k] = members[0]
        core[members[:max(1, int(np.ceil(core_quantile * len(members))))]] = True
    proto_sum, proto_n = None, None
    if visual is not None:
        ok = nodes[visual_valid[nodes]]
        proto_sum = np.zeros((K, visual.shape[1]))
        np.add.at(proto_sum, frag[ok], visual[ok].astype(np.float64))
        proto_n = np.bincount(frag[ok], minlength=K)
    pairs = {}
    cross = both & (fa != fb)
    for a, b, ww, kk in zip(np.minimum(fa[cross], fb[cross]), np.maximum(fa[cross], fb[cross]), w[cross],
                            kappa[cross] if kappa is not None else np.full(int(cross.sum()), np.nan)):
        p = pairs.setdefault((int(a), int(b)), {"n": 0, "sum_w": 0.0, "n_concave": 0, "n_kappa": 0})
        p["n"] += 1
        p["sum_w"] += float(ww)
        if np.isfinite(kk):
            p["n_kappa"] += 1
            p["n_concave"] += int(kk < 0)
    return {"K": K, "size": size, "proto_sum": proto_sum, "proto_n": proto_n, "pairs": pairs, "core": core,
            "medoid": medoid}


# ------------------------------------------------------------------ G3 merging

def merge_fragments(stats, merge_threshold, separate_threshold, sigma_feature, min_contact=3, log_limit=5000,
                    w_ref=1.0):
    """Priority-queue agglomeration of fragments.

    w_ref: reference affinity (label-free: the median affinity of the
    instance graph); mean_w / w_ref (clipped to 1) enters the score, so the
    thresholds are relative to the typical affinity of the scene.

    Returns:
        (group [K] int64 group id per fragment, ambiguous_groups set,
         info dict with counts and the decision log).
    """
    K = stats["K"]
    parent = list(range(K))
    size = stats["size"].astype(np.float64).copy()
    psum = None if stats["proto_sum"] is None else stats["proto_sum"].copy()
    pn = None if stats["proto_n"] is None else stats["proto_n"].astype(np.float64).copy()
    # adjacency of current groups: nbr[g][h] = [n, sum_w, n_concave, n_kappa]
    nbr = [dict() for _ in range(K)]
    for (a, b), p in stats["pairs"].items():
        v = [p["n"], p["sum_w"], p["n_concave"], p["n_kappa"]]
        nbr[a][b] = list(v)
        nbr[b][a] = list(v)
    version = [0] * K
    ambiguous = set()
    decisions, counts = [], {"merged": 0, "merged_ambiguous": 0, "separated": 0}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def score(a, b):
        n, sw, nc, nk = nbr[a][b]
        s = min(1.0, (sw / n) / max(w_ref, 1e-12)) * min(1.0, n / float(min_contact))
        if nk >= min_contact:
            # boundary evidence: share of the reliably measured joining edges that are concave
            s *= 1.0 - nc / float(nk)
        cosp = None
        if psum is not None and pn[a] > 0 and pn[b] > 0:
            za = psum[a] / np.linalg.norm(psum[a])
            zb = psum[b] / np.linalg.norm(psum[b])
            cosp = float(za @ zb)
            s *= np.exp(-(1.0 - cosp) / sigma_feature)
        return float(s), {"edges": int(n), "mean_w": sw / n, "proto_cos": cosp,
                          "concave_fraction": (nc / nk) if nk else None}

    def run(threshold, ambiguous_phase):
        heap = []
        for a in range(K):
            if find(a) != a:
                continue
            for b in nbr[a]:
                if a < b:
                    s, _ = score(a, b)
                    heapq.heappush(heap, (-s, a, b, version[a], version[b]))
        while heap:
            negs, a, b, va, vb = heapq.heappop(heap)
            if find(a) != a or find(b) != b or version[a] != va or version[b] != vb or b not in nbr[a]:
                continue
            s, ev = score(a, b)
            if s < threshold:
                continue
            # merge b into a
            parent[b] = a
            size[a] += size[b]
            if psum is not None:
                psum[a] += psum[b]
                pn[a] += pn[b]
            for h, v in nbr[b].items():
                if h == a:
                    continue
                cur = nbr[a].get(h, [0, 0.0, 0, 0])
                merged = [cur[k] + v[k] for k in range(4)]
                nbr[a][h] = merged
                nbr[h][a] = merged
                nbr[h].pop(b, None)
            nbr[a].pop(b, None)
            nbr[b] = {}
            version[a] += 1
            version[b] += 1
            if ambiguous_phase or b in ambiguous:
                ambiguous.add(a)
            ambiguous.discard(b)
            kind = "merged_ambiguous" if ambiguous_phase else "merged"
            counts[kind] += 1
            if len(decisions) < log_limit:
                decisions.append(dict(ev, a=int(a), b=int(b), score=s, decision=kind))
            for h in nbr[a]:
                s2, _ = score(min(a, h), max(a, h))
                lo, hi = min(a, h), max(a, h)
                heapq.heappush(heap, (-s2, lo, hi, version[lo], version[hi]))

    run(merge_threshold, False)
    run(separate_threshold, True)
    for a in range(K):
        if find(a) != a:
            continue
        for b in nbr[a]:
            if a < b:
                s, ev = score(a, b)
                counts["separated"] += 1
                if len(decisions) < log_limit:
                    decisions.append(dict(ev, a=int(a), b=int(b), score=s, decision="separated"))
    roots = np.array([find(k) for k in range(K)], dtype=np.int64)
    _, group = np.unique(roots, return_inverse=True)
    root_to_group = {int(r): int(g) for r, g in zip(roots, group)}
    amb_groups = sorted({root_to_group[a] for a in ambiguous if find(a) == a})
    return group.astype(np.int64), amb_groups, {"counts": counts, "decisions": decisions,
                                                "decisions_truncated": sum(counts.values()) > log_limit,
                                                "merge_threshold": merge_threshold,
                                                "separate_threshold": separate_threshold,
                                                "min_contact": min_contact, "w_ref": w_ref}


def separated_fragment_pairs(info):
    """(a, b) fragment pairs kept apart with separating evidence (score < separate_threshold)."""
    return [(d["a"], d["b"]) for d in info["decisions"] if d["decision"] == "separated"]


# ------------------------------------------------------------------ normalised cut

def _best_ncut(W):
    """Best Ncut bisection of a connected sparse graph from its Fiedler vector.

    Returns (ncut value, side [n] bool) or (inf, None) when it cannot be computed.
    """
    import scipy.sparse as sp
    from scipy.sparse.linalg import eigsh
    n = W.shape[0]
    deg = np.asarray(W.sum(axis=1)).reshape(-1)
    if n < 4 or (deg <= 0).any():
        return np.inf, None
    dm = sp.diags(1.0 / np.sqrt(deg))
    M = (dm @ W @ dm).tocsr()
    try:
        vals, vecs = eigsh(M, k=2, which="LA", tol=1e-6, maxiter=5000)
    except Exception:  # noqa: BLE001 - no convergence: no cut
        return np.inf, None
    y = vecs[:, np.argsort(vals)[0]] / np.sqrt(deg)      # second largest of M = Fiedler of L_sym
    order = np.argsort(y, kind="stable")
    pos = np.empty(n, dtype=np.int64)
    pos[order] = np.arange(n)
    C = W.tocoo()
    up = pos[C.row] < pos[C.col]                          # each undirected edge once (W symmetric)
    later = np.maximum(pos[C.row[up]], pos[C.col[up]])
    earlier_w = np.bincount(later, weights=C.data[up], minlength=n)   # weight to earlier nodes, by position
    deg_sorted = deg[order]
    cut = np.cumsum(deg_sorted - 2.0 * earlier_w)       # cut after taking the first p+1 nodes
    vol = np.cumsum(deg_sorted)
    total = vol[-1]
    with np.errstate(divide="ignore", invalid="ignore"):
        ncut = cut / vol + cut / (total - vol)
    ncut[-1] = np.inf
    return ncut, order


def ncut_partition(num_nodes, i, j, w, nodes, threshold, min_size, max_depth, ambiguous_factor=2.0):
    """Recursive normalised-cut partition of the candidate graph.

    Returns:
        (labels [N] int64, ambiguous label ids, info dict with accepted / rejected cuts).
    """
    import scipy.sparse as sp
    from scipy.sparse.csgraph import connected_components
    from fruit3dgspp.reasoning.instance import renumber
    keep = nodes[i] & nodes[j]
    ii, jj, ww = i[keep], j[keep], w[keep]
    Wfull = sp.coo_matrix((np.concatenate([ww, ww]), (np.concatenate([ii, jj]), np.concatenate([jj, ii]))),
                          shape=(num_nodes, num_nodes)).tocsr()
    labels = np.full(num_nodes, -1, dtype=np.int64)
    ambiguous, cuts = [], []
    next_label = [0]

    def leaf(members, amb):
        labels[members] = next_label[0]
        if amb:
            ambiguous.append(next_label[0])
        next_label[0] += 1

    def split(members, depth):
        W = Wfull[members][:, members]
        nc, comp = connected_components(W, directed=False)
        if nc > 1:
            for c in range(nc):
                split(members[comp == c], depth)
            return
        if depth >= max_depth or len(members) < 2 * min_size:
            leaf(members, False)
            return
        ncut, order = _best_ncut(W)
        if order is None:
            leaf(members, False)
            return
        p = np.arange(len(members))
        allowed = (p + 1 >= min_size) & (len(members) - p - 1 >= min_size)
        if not allowed.any():
            leaf(members, False)
            return
        cand = np.where(allowed, ncut, np.inf)
        best = int(np.argmin(cand))
        side = np.zeros(len(members), dtype=bool)
        side[order[:best + 1]] = True
        C = W.tocoo()
        cut_e = side[C.row] != side[C.col]
        mean_cut = float(C.data[cut_e].mean()) if cut_e.any() else 0.0
        mean_in = float(C.data[~cut_e].mean()) if (~cut_e).any() else 0.0
        val = mean_cut / max(mean_in, 1e-12)
        rec = {"size": int(len(members)), "depth": depth, "ncut": float(cand[best]), "contrast": val}
        if val < threshold:
            rec["decision"] = "split"
            cuts.append(rec)
            split(members[order[:best + 1]], depth + 1)
            split(members[order[best + 1:]], depth + 1)
        else:
            rec["decision"] = "kept"
            cuts.append(rec)
            leaf(members, val < ambiguous_factor * threshold)

    split(np.nonzero(nodes)[0], 0)
    out = renumber(labels)
    # map ambiguous ids through the renumbering
    amb = sorted({int(out[np.nonzero(labels == a)[0][0]]) for a in ambiguous})
    return out, amb, {"cuts": cuts[:5000], "threshold": threshold, "ambiguous_factor": ambiguous_factor}


# ------------------------------------------------------------------ legacy microcluster adapter

def seeded_microcluster_instances(num_nodes, i, j, w, nodes, seeds, min_samples, iou_thresh, min_size):
    """Legacy seeded microcluster merge with 3D seeds on the sparse instance graph.

    Args:
        nodes: [N] bool candidate mask; seeds: global ids of seed Gaussians
            (e.g. fragment cores). Distances are 1 - w (+1e-6 so every edge
            is stored in the sparse matrix).

    Returns:
        (labels [N] int64, info dict).
    """
    import scipy.sparse as sp
    from utils.cluster_utils import (build_seed_microclusters_from_precomputed, labels_from_merged_sets,
                                     merge_microclusters_by_iou_unionfind, precompute_seed_sorted_neighbors)
    from fruit3dgspp.reasoning.instance import renumber
    loc = np.full(num_nodes, -1, dtype=np.int64)
    idx = np.nonzero(nodes)[0]
    loc[idx] = np.arange(idx.size)
    keep = nodes[i] & nodes[j]
    a, b, dist = loc[i[keep]], loc[j[keep]], 1.0 - w[keep] + 1e-6
    M = idx.size
    D = sp.coo_matrix((np.concatenate([dist, dist]), (np.concatenate([a, b]), np.concatenate([b, a]))),
                      shape=(M, M)).tocsr()
    seed_loc = loc[np.asarray(seeds, dtype=np.int64)]
    seed_loc = seed_loc[seed_loc >= 0]
    neigh = precompute_seed_sorted_neighbors(D, seed_loc, max_take=int(min_samples))
    micro, kept, dropped = build_seed_microclusters_from_precomputed(seed_loc, neigh, int(min_samples),
                                                                     require_full=False)
    merged = merge_microclusters_by_iou_unionfind(micro, M=M, iou_thresh=float(iou_thresh))
    lab_loc = labels_from_merged_sets(merged, M=M, min_cluster_size=int(min_size), conflict_policy="noise")
    labels = np.full(num_nodes, -1, dtype=np.int64)
    labels[idx] = lab_loc
    return renumber(labels), {"seeds": int(seed_loc.size), "microclusters": int(kept), "dropped_seeds": int(dropped),
                              "merged_sets": len(merged), "legacy_functions": "utils.cluster_utils (unchanged)"}
