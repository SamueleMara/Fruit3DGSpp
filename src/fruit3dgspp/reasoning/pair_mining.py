"""Query-independent pair mining with explicit evidence rules (spec M3, 6.2).

Input: the surface graph (geometry.surface_graph) with visual distances and
multi-view evidence counts. No text, no masks, no fruit prior, no GT.

Thresholds are fixed, label-free global quantiles of the VALID edge cue
distributions, computed once before training and stored:
    low  = quantile(cue, positive_quantile)       (high similarity / smoothness)
    high = quantile(cue, discontinuity_quantile)  (strong discontinuity)
A cue with too few valid samples (< min_cue_samples) or a degenerate
distribution (high - low <= tolerance) abstains.

Pair classes (canonical i < j; sign +1 / -1; every other pair is UNKNOWN and
never enters a loss):

LOCAL+     mutual graph edge with x <= low_x, v <= low_v, plane <= low_plane and
           normal <= low_normal (normals reliable at both ends), both endpoints
           front-visible in >= min_shared_views common views, NO view
           observed free space along the segment and no occluded/behind view
           contradicting a smooth surface (continuous >= occluded).
BOUNDARY-  graph edge with free-space evidence in >= min_independent_views
           distinct views AND at least one independent corroborating cue at
           its discontinuity level (normal >= high_normal, plane >= high_plane
           or v >= high_v). Flagged "hard" when visually similar (v <= median v):
           those test instance identity rather than category.
FRAGMENT+  between two distinct microfragments (built from LOCAL+ edges only,
           never across a cannot-link, size-bounded) that share >= min_interface
           LOCAL+ edges, have no cannot-link between them and compatible visual
           prototypes (cos >= that of the LOCAL+ visual threshold); positives are
           sampled between their CORE members (interior nodes).
VIEW+      same Gaussian in two distinct reliable views: not stored as pairs; the
           observation index provides them (counted here).

Conflicts (a pair labelled both + and -) are removed from both and counted.
"""

import hashlib

import numpy as np

LOCAL, FRAGMENT, BOUNDARY = 1, 2, 3
SOURCE_NAMES = {LOCAL: "LOCAL+", FRAGMENT: "FRAGMENT+", BOUNDARY: "BOUNDARY-"}


def cue_thresholds(graph, cfg_pairs):
    """Label-free global thresholds per cue: {cue: {"low", "high", "median", "n", "abstain"}}."""
    q_lo, q_hi = float(cfg_pairs["positive_quantile"]), float(cfg_pairs["discontinuity_quantile"])
    out = {}
    for cue in ("x", "v", "plane", "normal", "rgb"):
        if cue not in graph:
            out[cue] = {"abstain": True, "reason": "missing", "n": 0}
            continue
        val = graph[cue][graph[cue + "_valid"]] if cue + "_valid" in graph else graph[cue]
        val = val[np.isfinite(val)]
        if val.size < int(cfg_pairs["min_cue_samples"]):
            out[cue] = {"abstain": True, "reason": "too few valid samples", "n": int(val.size)}
            continue
        lo, hi, med = np.quantile(val, [q_lo, q_hi, 0.5])
        deg = (hi - lo) <= float(cfg_pairs["tolerance"])
        out[cue] = {"low": float(lo), "high": float(hi), "median": float(med), "n": int(val.size),
                    "abstain": bool(deg), "reason": "degenerate distribution" if deg else None}
    return out


def _le(graph, cue, th, key):
    """cue <= th[key] where valid and the cue does not abstain (else False)."""
    t = th[cue]
    if t.get("abstain", True):
        return np.zeros(len(graph["i"]), bool)
    v = graph[cue]
    ok = graph.get(cue + "_valid", np.isfinite(v))
    return ok & np.isfinite(v) & (v <= t[key])


def _ge(graph, cue, th, key):
    t = th[cue]
    if t.get("abstain", True):
        return np.zeros(len(graph["i"]), bool)
    v = graph[cue]
    ok = graph.get(cue + "_valid", np.isfinite(v))
    return ok & np.isfinite(v) & (v >= t[key])


def classify_edges(graph, th, cfg_pairs):
    """Per-edge LOCAL+ / BOUNDARY- masks and the hard-negative flag."""
    shared = graph["shared_front"] >= int(cfg_pairs["min_shared_views"])
    no_free = graph["free"] == 0
    smooth = _le(graph, "x", th, "low") & _le(graph, "v", th, "low") & _le(graph, "plane", th, "low") \
        & _le(graph, "normal", th, "low")
    local = smooth & shared & no_free & (graph["continuous"] >= graph["occluded"])
    corroborated = _ge(graph, "normal", th, "high") | _ge(graph, "plane", th, "high") | _ge(graph, "v", th, "high")
    boundary = (graph["free"] >= int(cfg_pairs["min_independent_views"])) & corroborated
    hard = boundary & _le(graph, "v", th, "median")
    return local, boundary, hard


class _UnionFindMutex:
    """Union-find whose components carry cannot-link sets (mutex constraints)."""

    def __init__(self, n):
        self.parent = np.arange(n)
        self.size = np.ones(n, dtype=np.int64)
        self.cannot = [set() for _ in range(n)]

    def find(self, a):
        root = a
        while self.parent[root] != root:
            root = self.parent[root]
        while self.parent[a] != root:
            self.parent[a], a = root, self.parent[a]
        return root

    def add_cannot(self, a, b):
        ra, rb = self.find(a), self.find(b)
        self.cannot[ra].add(rb)
        self.cannot[rb].add(ra)

    def conflict(self, ra, rb):
        """True if the two components must stay apart (stale roots are resolved)."""
        small, big = (ra, rb) if len(self.cannot[ra]) <= len(self.cannot[rb]) else (rb, ra)
        return any(self.find(c) == big for c in self.cannot[small])

    def union(self, ra, rb):
        if self.size[ra] < self.size[rb]:
            ra, rb = rb, ra
        self.parent[rb] = ra
        self.size[ra] += self.size[rb]
        self.cannot[ra] |= {self.find(c) for c in self.cannot[rb]}
        self.cannot[rb] = set()
        return ra


def constrained_fragments(n_nodes, pos_i, pos_j, order_key, neg_i, neg_j, max_size):
    """Microfragments from positive edges, never merging across a cannot-link.

    Edges are processed in descending `order_key` (ties broken by (i, j) for
    determinism); a union is skipped when it would join two components with a
    cannot-link between any of their members, or exceed `max_size` nodes.

    Returns:
        (labels [n_nodes] int64 contiguous by first appearance, stats dict).
    """
    uf = _UnionFindMutex(n_nodes)
    for a, b in zip(neg_i, neg_j):
        uf.add_cannot(int(a), int(b))
    order = np.lexsort((pos_j, pos_i, -np.asarray(order_key)))
    blocked_mutex = blocked_size = merged = 0
    for e in order:
        ra, rb = uf.find(int(pos_i[e])), uf.find(int(pos_j[e]))
        if ra == rb:
            continue
        if uf.conflict(ra, rb):
            blocked_mutex += 1
            continue
        if uf.size[ra] + uf.size[rb] > max_size:
            blocked_size += 1
            continue
        uf.union(ra, rb)
        merged += 1
    roots = np.array([uf.find(a) for a in range(n_nodes)])
    _, labels = np.unique(roots, return_inverse=True)
    return labels.astype(np.int64), {"unions": merged, "blocked_by_cannot_link": blocked_mutex,
                                     "blocked_by_size": blocked_size,
                                     "fragments": int(labels.max() + 1) if n_nodes else 0}


def fragment_positive_pairs(frag, local_i, local_j, neg_i, neg_j, graph_i, graph_j, visual, visual_valid,
                            min_interface, min_proto_cos, per_interface, rng):
    """FRAGMENT+ pairs between core members of distinct fragments (see module doc).

    Args:
        frag: [N] fragment label per node (-1 = none).
        local_i/j: LOCAL+ edges; neg_i/j: BOUNDARY- edges; graph_i/j: all graph edges.
        visual, visual_valid: [N, D] lifted visual features (prototypes).

    Returns:
        (i [P], j [P], interface_count [P], fragment pairs considered, stats).
    """
    fi, fj = frag[local_i], frag[local_j]
    cross = (fi >= 0) & (fj >= 0) & (fi != fj)
    a, b = np.minimum(fi[cross], fj[cross]), np.maximum(fi[cross], fj[cross])
    nf = int(frag.max()) + 1 if frag.size and frag.max() >= 0 else 0
    if nf == 0 or not cross.any():
        return (np.zeros(0, np.int64),) * 2 + (np.zeros(0, np.int64), 0, {"interfaces": 0})
    key, cnt = np.unique(a.astype(np.int64) * nf + b, return_counts=True)
    gi, gj = frag[neg_i], frag[neg_j]
    neg_key = set((np.minimum(gi, gj).astype(np.int64) * nf + np.maximum(gi, gj)).tolist())
    # core = nodes all of whose graph neighbours lie in the same fragment
    border = np.zeros(len(frag), bool)
    diff = frag[graph_i] != frag[graph_j]
    border[graph_i[diff]] = True
    border[graph_j[diff]] = True
    core = (frag >= 0) & ~border
    proto = np.zeros((nf, visual.shape[1]))
    ok = (frag >= 0) & visual_valid
    np.add.at(proto, frag[ok], visual[ok])
    proto /= np.maximum(np.linalg.norm(proto, axis=1, keepdims=True), 1e-12)
    members = [[] for _ in range(nf)]
    for n in np.nonzero(core)[0]:
        members[frag[n]].append(n)
    out_i, out_j, out_c = [], [], []
    stats = {"interfaces": int(key.size), "rejected_interface": 0, "rejected_cannot_link": 0,
             "rejected_prototype": 0, "rejected_no_core": 0, "accepted": 0}
    for k, c in zip(key, cnt):
        u, v = int(k // nf), int(k % nf)
        if c < min_interface:
            stats["rejected_interface"] += 1
            continue
        if int(k) in neg_key:
            stats["rejected_cannot_link"] += 1
            continue
        if float(proto[u] @ proto[v]) < min_proto_cos:
            stats["rejected_prototype"] += 1
            continue
        if not members[u] or not members[v]:
            stats["rejected_no_core"] += 1
            continue
        stats["accepted"] += 1
        m = min(per_interface, len(members[u]) * len(members[v]))
        out_i.append(rng.choice(members[u], m))
        out_j.append(rng.choice(members[v], m))
        out_c.append(np.full(m, c))
    if not out_i:
        return np.zeros(0, np.int64), np.zeros(0, np.int64), np.zeros(0, np.int64), int(key.size), stats
    return (np.concatenate(out_i).astype(np.int64), np.concatenate(out_j).astype(np.int64),
            np.concatenate(out_c).astype(np.int64), int(key.size), stats)


def spatial_blocks(points, i, j, block_size):
    """Spatial block id of every pair (voxel of the pair midpoint), int64."""
    mid = 0.5 * (points[i] + points[j])
    v = np.floor(mid / block_size).astype(np.int64)
    return (v[:, 0] * 73856093) ^ (v[:, 1] * 19349663) ^ (v[:, 2] * 83492791)


def mine_pairs(graph, means, visual, visual_valid, obs_count, cfg_pairs, seed):
    """Build the PairTable (see module docstring).

    Args:
        graph: surface graph with cues, visual distance "v" and view evidence counts.
        means: [N, 3]; visual: [N, D] unit lifted visual features; visual_valid: [N].
        obs_count: [N] retained reliable observations per Gaussian (VIEW+ capacity).
        cfg_pairs: config "pairs" section; seed: RNG seed (FRAGMENT+ sampling).

    Returns:
        dict: i, j, sign (+1/-1), source (LOCAL/FRAGMENT/BOUNDARY), weight,
        support (views), hard (bool), diagnostic (bool split), plus fragments,
        thresholds and statistics.
    """
    rng = np.random.default_rng(seed)
    th = cue_thresholds(graph, cfg_pairs)
    local, boundary, hard = classify_edges(graph, th, cfg_pairs)
    gi, gj = graph["i"], graph["j"]
    N = len(means)
    # microfragments from LOCAL+ edges, ordered by smoothness (low x + v), never across BOUNDARY-
    score = -(np.nan_to_num(graph["x"]) + np.nan_to_num(graph["v"]))
    frag, fstats = constrained_fragments(N, gi[local], gj[local], score[local], gi[boundary], gj[boundary],
                                         int(cfg_pairs["fragment_max_size"]))
    sizes = np.bincount(frag)
    frag = np.where(sizes[frag] >= 2, frag, -1)       # singletons are not fragments
    min_cos = 1.0 - th["v"]["low"] if not th["v"].get("abstain", True) else 1.0
    fi, fj, fc, n_if, fpstats = fragment_positive_pairs(
        frag, gi[local], gj[local], gi[boundary], gj[boundary], gi, gj, visual, visual_valid,
        int(cfg_pairs["min_interface_support"]), min_cos, int(cfg_pairs["fragment_pairs_per_interface"]), rng)
    i = np.concatenate([gi[local], fi, gi[boundary]])
    j = np.concatenate([gj[local], fj, gj[boundary]])
    a, b = np.minimum(i, j), np.maximum(i, j)
    sign = np.concatenate([np.ones(local.sum() + len(fi), np.int8), -np.ones(boundary.sum(), np.int8)])
    source = np.concatenate([np.full(local.sum(), LOCAL, np.int8), np.full(len(fi), FRAGMENT, np.int8),
                             np.full(boundary.sum(), BOUNDARY, np.int8)])
    support = np.concatenate([graph["shared_front"][local], np.minimum(fc, 32), graph["free"][boundary]]).astype(
        np.int16)
    weight = support / (support + 1.0)
    hardf = np.concatenate([np.zeros(local.sum() + len(fi), bool), hard[boundary]])
    # remove exact self pairs and resolve sign conflicts
    keep = a != b
    key = a.astype(np.int64) * N + b
    pos_keys = set(key[keep & (sign > 0)].tolist())
    neg_keys = set(key[keep & (sign < 0)].tolist())
    conflict = pos_keys & neg_keys
    keep &= ~np.isin(key, np.fromiter(conflict, np.int64, len(conflict)))
    # deduplicate (first occurrence wins, LOCAL before FRAGMENT)
    _, first = np.unique(key[keep], return_index=True)
    sel = np.nonzero(keep)[0][np.sort(first)]
    a, b, sign, source, support, weight, hardf = (x[sel] for x in (a, b, sign, source, support, weight, hardf))
    block = spatial_blocks(np.asarray(means, np.float64), a, b,
                           float(cfg_pairs["block_factor"]) * float(np.nanmedian(graph["node_h"])))
    diag = (np.abs(block) % int(cfg_pairs["diagnostic_every"])) == 0
    counts = {SOURCE_NAMES[s]: int((source == s).sum()) for s in SOURCE_NAMES}
    stats = {"counts": counts, "conflicts_removed": len(conflict), "hard_negatives": int(hardf.sum()),
             "thresholds": th, "fragments": fstats, "fragment_pairs": fpstats, "fragment_interfaces": n_if,
             "edges": int(len(gi)), "unknown_edges": int(len(gi) - local.sum() - boundary.sum()),
             "view_plus_gaussians": int((obs_count >= 2).sum()),
             "view_plus_pairs_capacity": int((obs_count * (obs_count - 1) // 2).sum()),
             "diagnostic_fraction": float(diag.mean()) if diag.size else 0.0,
             "anchors_with_both_signs": int(np.intersect1d(np.concatenate([a[sign > 0], b[sign > 0]]),
                                                           np.concatenate([a[sign < 0], b[sign < 0]])).size)}
    return {"i": a, "j": b, "sign": sign, "source": source, "support": support, "weight": weight.astype(np.float32),
            "hard": hardf, "diagnostic": diag, "fragment": frag, "stats": stats}


def pair_table_hash(pairs):
    """SHA-256 over the canonical pair arrays (identifies the immutable table)."""
    h = hashlib.sha256()
    for k in ("i", "j", "sign", "source", "diagnostic"):
        h.update(np.ascontiguousarray(pairs[k]).tobytes())
    return h.hexdigest()
