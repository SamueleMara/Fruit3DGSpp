"""Competitive 3D Gaussian region growing from MCM instance cores (object-extract backend mcm_grow).

Spec: Fruit3DGSpp_CODEX_Competitive_Region_Growing.md. A finished `mcm` extraction (the PARENT) gives reliable
but incomplete instance cores; this module extends them over the known target-fruit Gaussians of the frozen
scene, using only artifacts that already exist (semantic field, stored surface graph and its cues, the lifted
DINOv3 field, the parent's votes). Nothing is trained, rendered or re-segmented; cores never change.

A. Parent (load_verified_mcm_parent): backend mcm, same semantic field / geometry / cameras / row count,
   membership == votes, object -> candidate-cluster map, sha256 of every consumed file. Seeds S_k = parent
   members of object k (immutable, original compact ids kept).

B. Eligible graph (edge_model). Vertices E = {valid, finite P(fruit), class == target_fruit}; unknown and
   non-fruit Gaussians are not traversable. Edges = stored surface-graph edges (mutual kNN over every
   feature-supported Gaussian, built once by build-graph) restricted AFTER construction to eligible endpoints:
       d_ij = ||mu_i - mu_j|| / min(h_i, h_j)         (h: stored local spacing; gate d_ij <= max_relative_gap)
       C_x = 0.5 (d / sigma_spatial)^2                 (always on)
       C_f = clip(1 - cos(F_i, F_j), 0, 2) / sigma_dino   (stored graph cue v, only where v_valid)
       C_m = 0.5 (d_M / sigma_mahalanobis)^2           (capped-covariance gap, object_graph.edge_cues)
       C_p = max(0, plane) / sigma_plane                (only where plane_valid)
       C_b = weak_boundary_penalty if status == 1      (respect_boundaries)
       L = sum(C_t over available enabled terms) / (number of those terms) + C_b,  a = exp(-L)
   An edge is traversable when a >= min_edge_affinity and (respect_boundaries -> status != 2: hard boundaries
   are vetoes, never weights). A missing cue is omitted, never a favourable or unfavourable score.

C1. Local synchronous competitive growth (mode local): for every unlabelled eligible node on the frontier and
   every label k on a traversable edge, A(i, k) = max a_ij over current members j of k; a node with a hard
   edge to a member of k is not eligible for k. Accept the best label when A >= local_min_score and (with two
   or more labels) A_best - A_second >= local_margin; ties / small margins freeze the node as ambiguous.
   Synchronous rounds (order independent), at most max_rounds.
C2. Geodesic competition (mode geodesic): per seed-containing component and per label, SciPy Dijkstra from the
   label's cores over traversable edges with cost_e = max(d_ij, 0.05) (1 + L_e) (positive, so no zero-cost
   chains; never averaged by hop count), other labels' cores removed (no transit), and (respect_boundaries)
   every non-core node with a hard edge to a core of k removed for k. D_k(i) <= max_path_cost. Score
       J_k(i) = D_k(i) / max_path_cost + prototype_weight (1 - S_proto(i, k)) + mcm_prior_weight q_i [k != w_i]
   accepted when J_best <= geodesic_max_score and J_second - J_best >= geodesic_margin (one reachable label:
   no margin needed). Prototype / MCM terms are applied to all compared labels of a node or to none.
Ownership pruning (both modes): every accepted label keeps only the components of its own induced accepted
   graph that contain one of its cores (PATH_BLOCKED otherwise); grown endpoints of an intra-label hard edge
   are removed (seeds never), then connectivity is pruned again until stable.

D. Seed prototypes (prototype_count > 0): unit DINOv3 features of the label's cores, weighted by the parent
   vote reliability r = clip(share) clip(informative_fraction) (uniform fallback), K = 1 mean or up to 4
   spherical k-means centroids (deterministic farthest-point start); S_proto = max_j (1 + cos(F_i, z_kj)) / 2.
   MCM prior (use_mcm_prior): q_i = share * informative_fraction when the parent winner cluster maps to an
   accepted object and has >= 2 support views; other / no winners are neutral.
F. Seedless discovery (discover_seedless): components of the still unassigned eligible nodes on the same
   traversable graph are reported as CANDIDATES (never counted, never promoted in this version).

G. Instance affinity (opt-in, spec Fruit3DGSpp_CODEX_Multiscale_Semantics_Instance_Affinity_Visual_Debug.md M5;
   the parent must be run with mcm.instance_affinity, evidence in mcm/instance_affinity.npz, see
   reasoning.instance_affinity). instance_affinity_enabled and lambda_inst > 0:
       L_new = L + lambda_inst r_inst (-log max(a_inst, 1e-6))
   (r_inst = 0 without evidence: neutral) and a verified hard instance boundary is a veto (EDGE_CAUSE 6).
   lambda_inst = 0 or disabled: the edges are those of B exactly. Note -log a_inst > 0 for every a_inst < 1:
   an edge with weak positive evidence costs slightly more than an edge without evidence (formula of the spec).
   reconcile_cores: adjacent parent cores with positive pooled cross-view evidence, no verified hard
   cannot-link, a low hard-boundary share and an identifiable union shape are merged into one derived seed set
   (instance_affinity.reconcile_cores; growth/reconciliation.json). The parent artifact is never changed.
   grow_supported_unknown: after growth, an UNKNOWN Gaussian (valid, finite P, n_views >= unknown_min_views,
   argmax target_fruit with P_fruit - max P_nonfruit >= unknown_target_margin, parent non-fruit vote mass not
   above its cluster mass) joins label k when it has a stored edge to a member of exactly one label (within
   unknown_max_hops rounds, later rounds may attach to earlier recovered nodes), that edge is not a hard
   boundary, satisfies the gap gate and, with instance_affinity_enabled, carries positive instance evidence
   (a_inst > 0.5, r_inst > 0) and is not a hard instance boundary. Recovered Gaussians get semantic class
   target_fruit in the output (origin 3); several adjacent labels -> not recovered (counted).
   growth_origin: 0 none, 1 core, 2 grown known, 3 recovered unknown, 4 core merged into another label.

Reason codes keep the parent's 0..6 and add GROW_REASONS 7..15; every unassigned eligible node also carries
independent failure flag bits (FLAG_BITS).
"""

import numpy as np

from fruit3dgspp.reasoning import mcm_instances as MI

GROW_VERSION = "1"
NOT_IN_GRAPH, UNREACHABLE, HARD_BOUNDARY, LOW_AFFINITY, PATH_BUDGET = 7, 8, 9, 10, 11
COMPETITIVE_AMBIGUITY, PATH_BLOCKED, SEEDLESS_UNRESOLVED, CONTRADICTORY_EVIDENCE = 12, 13, 14, 15
GROW_REASONS = dict(MI.UNRESOLVED_REASONS)
GROW_REASONS.update({NOT_IN_GRAPH: "not_in_graph", UNREACHABLE: "unreachable_from_any_core",
                     HARD_BOUNDARY: "hard_boundary", LOW_AFFINITY: "low_affinity",
                     PATH_BUDGET: "path_budget", COMPETITIVE_AMBIGUITY: "competitive_ambiguity",
                     PATH_BLOCKED: "path_blocked (ownership / hard-conflict pruning)",
                     SEEDLESS_UNRESOLVED: "seedless_candidate_unresolved",
                     CONTRADICTORY_EVIDENCE: "contradictory_evidence"})
# terminal reason = the first applicable code in this order (most basic failure first)
TERMINAL_ORDER = (NOT_IN_GRAPH, LOW_AFFINITY, HARD_BOUNDARY, SEEDLESS_UNRESOLVED, UNREACHABLE, PATH_BUDGET,
                  CONTRADICTORY_EVIDENCE, COMPETITIVE_AMBIGUITY, PATH_BLOCKED)
FLAG_BITS = {c: 1 << k for k, c in enumerate(sorted(GROW_REASONS)) if c >= NOT_IN_GRAPH}
EDGE_CAUSE = {0: "retained", 1: "endpoint_not_eligible", 2: "invalid_spacing", 3: "relative_gap",
              4: "low_affinity", 5: "hard_boundary", 6: "hard_instance_boundary"}
GROWTH_ORIGIN = {0: "none", 1: "core", 2: "grown_known", 3: "recovered_unknown", 4: "merged_core"}
INSTANCE_EPS = 1e-6
MIN_STEP = 0.05                                  # minimum edge length (local spacing units) of the path cost


# ------------------------------------------------------------------ A. parent

def load_verified_mcm_parent(odir, semantic_id, sem_class, g_hash, c_hash, memo_path=None,
                             with_instance_affinity=False, n_edges=None):
    """Read and verify a finished `mcm` extraction used as seed cores -> parent dict.

    Args:
        odir: <out>/objects/<parent id>; semantic_id: the semantic field of this run;
        sem_class: [N] class of that field (checked against the parent's stored original classes);
        g_hash / c_hash: geometry / camera hashes of this run; memo_path: sha256 memo (provenance);
        with_instance_affinity: also read mcm/instance_affinity.npz (must exist; its graph edge count must equal
        n_edges, the stored graph of this run).
    Returns: dict(object_id, record, instance [N] int64, semantic_class [N], reason [N], votes dict,
        object_to_cluster {object id: cluster id}, hard_object_pairs (set of (k, l) objects with a hard
        cannot-link between regions of their clusters), instance_evidence (npz dict or None), files
        [{path, sha256}], digest, checks).
    Raises ValueError for a stale / foreign / incomplete parent (descriptive reason).
    """
    import os
    from fruit3dgspp.io import read_json, sha256_file
    from fruit3dgspp.provenance import file_fingerprint
    names = ("objects.json", "object_labels.npz", "mcm/votes.npz", "mcm/regions_global.json",
             "mcm/association_edges.npz") + (("mcm/instance_affinity.npz",) if with_instance_affinity else ())
    missing = [n for n in names if not os.path.isfile(os.path.join(odir, n))]
    if missing:
        raise ValueError("seed parent {}: missing {}".format(odir, ", ".join(missing)))
    rec = read_json(os.path.join(odir, "objects.json"))
    pid = rec.get("object_id")
    if rec.get("backend") != "mcm":
        raise ValueError("seed parent {} has backend {!r}; mcm_grow needs an mcm extraction (never another "
                         "mcm_grow)".format(pid, rec.get("backend")))
    if rec.get("semantic_id") != semantic_id:
        raise ValueError("seed parent {} was extracted on semantic field {}, not {}".format(
            pid, rec.get("semantic_id"), semantic_id))
    if (rec.get("geometry_hash"), rec.get("camera_hash")) != (g_hash, c_hash):
        raise ValueError("seed parent {} was extracted on other geometry / cameras".format(pid))
    lab = np.load(os.path.join(odir, "object_labels.npz"))
    votes = dict(np.load(os.path.join(odir, "mcm", "votes.npz")))
    inst = lab["instance_id"].astype(np.int64)
    N = len(sem_class)
    if len(inst) != N or len(votes["instance_id"]) != N:
        raise ValueError("seed parent {} has {} rows, the scene has {}".format(pid, len(inst), N))
    if not np.array_equal(inst, votes["instance_id"].astype(np.int64)):
        raise ValueError("seed parent {}: object_labels.instance_id != mcm/votes.instance_id".format(pid))
    if not np.array_equal(votes["original_class"].astype(np.int64), np.asarray(sem_class, np.int64)):
        raise ValueError("seed parent {}: its stored semantic classes differ from semantic field {}".format(
            pid, semantic_id))
    ids = sorted(int(o["object_id"]) for o in rec["objects"])
    if ids != sorted(int(k) for k in np.unique(inst[inst >= 0])):
        raise ValueError("seed parent {}: objects.json ids differ from the membership vector".format(pid))
    for o in rec["objects"]:
        if int(o["num_gaussians"]) != int((inst == int(o["object_id"])).sum()):
            raise ValueError("seed parent {}: object {} size differs from its membership".format(pid, o["object_id"]))
    rg = read_json(os.path.join(odir, "mcm", "regions_global.json"))
    o2c = {int(k): int(v) for k, v in rg["info"]["decision"]["object_to_cluster"].items()}
    if sorted(o2c) != ids:
        raise ValueError("seed parent {}: object_to_cluster keys {} != object ids {}".format(pid, sorted(o2c), ids))
    # verified-different object pairs: association status 2 between regions of two object clusters (baseline
    # association: every cannot-link; relation_evidence: DIFFERENT_HARD only)
    g2c = {}
    for vw in rg.get("views", []):
        for r in vw["regions"]:
            if r.get("candidate_cluster") is not None:
                g2c[int(r["global_region"])] = int(r["candidate_cluster"])
    c2o = {c: o for o, c in o2c.items()}
    ae = np.load(os.path.join(odir, "mcm", "association_edges.npz"))
    hard_pairs = set()
    has_status = all(k in ae.files for k in ("a", "b", "status"))
    sel = (ae["status"] == 2) if has_status else np.zeros(0, bool)
    for a_, b_ in zip(ae["a"][sel] if has_status else [], ae["b"][sel] if has_status else []):
        ka, kb = c2o.get(g2c.get(int(a_), -1)), c2o.get(g2c.get(int(b_), -1))
        if ka is not None and kb is not None and ka != kb:
            hard_pairs.add((min(ka, kb), max(ka, kb)))
    inst_ev = None
    if with_instance_affinity:
        inst_ev = dict(np.load(os.path.join(odir, "mcm", "instance_affinity.npz")))
        ne = int(inst_ev["n_graph_edges"])
        if n_edges is not None and ne != int(n_edges):
            raise ValueError("seed parent {}: instance_affinity.npz was computed on {} graph edges, the stored "
                             "graph has {}".format(pid, ne, n_edges))
    files = []
    for n in names:
        p = os.path.join(odir, n)
        h = file_fingerprint(p, memo_path) if memo_path else sha256_file(p)
        files.append({"path": os.path.abspath(p), "sha256": h, "origin": "mcm parent {}".format(pid)})
    return {"object_id": pid, "record": rec, "instance": inst, "semantic_class": lab["semantic_class"].astype(np.int64),
            "reason": lab["unresolved_reason"].astype(np.int64), "votes": votes, "object_to_cluster": o2c,
            "hard_object_pairs": hard_pairs, "instance_evidence": inst_ev,
            "files": files, "digest": rec.get("input_digest"),
            "checks": {"backend": "mcm", "semantic_id": "verified", "geometry_camera_hash": "verified",
                       "rows": N, "membership_equals_votes": "verified", "original_classes_equal_field": "verified",
                       "object_to_cluster": "verified",
                       "hard_object_pairs": "from association edges" if has_status else
                       "unavailable (association_edges.npz has no a / b / status arrays)",
                       "instance_affinity_edges": "verified" if inst_ev is not None
                       else "not requested", "parent_semantic_digest": "unavailable (not stored by "
                       "the parent; field identity verified through the per-Gaussian class vector)"}}


def seed_sets(parent, sem_class, eligible):
    """(seed labels [N] int64 (-1 none), report): parent members, refusing known non-fruit seeds.

    A parent member that is not an eligible known fruit Gaussian is kept as a seed only when the parent
    promoted it from unknown (origin 2, refine_ambiguous); a member of class background / leaf / wood is a
    parent inconsistency and raises.
    """
    inst = parent["instance"]
    origin = parent["votes"].get("origin")
    member = inst >= 0
    bad = member & np.isin(sem_class, (0, 2, 3))
    if bad.any():
        raise ValueError("seed parent {}: {} members have a known non-fruit class".format(parent["object_id"],
                                                                                         int(bad.sum())))
    promoted = member & ~eligible
    if promoted.any() and (origin is None or not np.all(origin[promoted] == 2)):
        raise ValueError("seed parent {}: {} non-eligible members without promotion origin".format(
            parent["object_id"], int(promoted.sum())))
    seeds = np.where(member, inst, -1).astype(np.int64)
    return seeds, {"seed_gaussians": int(member.sum()), "promoted_seed_gaussians": int(promoted.sum()),
                   "seed_labels": sorted(int(k) for k in np.unique(inst[member]))}


# ------------------------------------------------------------------ B. edges

def instance_cue_active(rg, inst):
    """True when the instance-affinity edge cue applies (module doc, G): enabled, lambda_inst > 0, evidence."""
    return inst is not None and bool(rg.get("instance_affinity_enabled")) and float(rg.get("lambda_inst", 0)) > 0


def edge_model(gi, gj, means, h, eligible, cues, status, rg, inst=None):
    """Costs, affinities and traversability of every stored graph edge (module doc, B and G).

    Args:
        gi, gj: [E] stored undirected graph edges (original order); means [N, 3]; h [N] stored spacing;
        eligible [N] bool; cues: object_graph.edge_cues dict ((values, valid) per cue: m, v, plane);
        status [E] object_graph boundary status; rg: region_growth config; inst: instance_affinity.
        full_edge_arrays of the parent evidence (None: no instance cue).
    Returns: dict with d, L, a, term costs / validities, traversable [E] bool, cause [E] int8 (EDGE_CAUSE),
        hard [E] bool (status == 2), cost_inst [E] (zeros when inactive), inst_hard [E] bool and summary
        diagnostics.
    """
    gi, gj = np.asarray(gi, np.int64), np.asarray(gj, np.int64)
    E = len(gi)
    h = np.asarray(h, np.float64)
    hv = np.isfinite(h) & (h > 0)
    el = eligible[gi] & eligible[gj]
    spacing_ok = hv[gi] & hv[gj]
    hmin = np.where(spacing_ok, np.minimum(np.where(hv[gi], h[gi], 1.0), np.where(hv[gj], h[gj], 1.0)), 1.0)
    d = np.linalg.norm(np.asarray(means, np.float64)[gj] - np.asarray(means, np.float64)[gi], axis=1) / hmin
    d = np.where(spacing_ok, d, np.inf)
    terms = {"x": (0.5 * (d / rg["sigma_spatial"]) ** 2, spacing_ok)}
    if rg["use_dino"] and "v" in cues:
        v, ok = cues["v"]
        terms["f"] = (np.clip(np.nan_to_num(v, nan=0.0), 0.0, 2.0) / rg["sigma_dino"], ok & np.isfinite(v))
    if rg["use_covariance"] and "m" in cues:
        m, ok = cues["m"]
        terms["m"] = (0.5 * (np.nan_to_num(m, nan=0.0) / rg["sigma_mahalanobis"]) ** 2, ok & np.isfinite(m))
    if rg["use_plane"] and "plane" in cues:
        p, ok = cues["plane"]
        terms["plane"] = (np.maximum(np.nan_to_num(p, nan=0.0), 0.0) / rg["sigma_plane"], ok & np.isfinite(p))
    num, den = np.zeros(E), np.zeros(E)
    for c, ok in terms.values():                   # equal weights over the available enabled terms
        num += np.where(ok, c, 0.0)
        den += ok
    L = np.where(den > 0, num / np.maximum(den, 1), np.inf)
    hard = np.asarray(status) == 2
    if rg["respect_boundaries"]:
        L = L + np.where(np.asarray(status) == 1, rg["weak_boundary_penalty"], 0.0)
    cost_inst, inst_hard = np.zeros(E), np.zeros(E, bool)
    if instance_cue_active(rg, inst):
        # L_new = L + lambda r (-log a): r = 0 where there is no co-membership evidence (neutral)
        cost_inst = float(rg["lambda_inst"]) * inst["reliability"] * \
            -np.log(np.clip(inst["affinity"], INSTANCE_EPS, 1.0))
        inst_hard = inst["hard"].astype(bool)
        L = L + cost_inst
    a = np.exp(-L)
    cause = np.zeros(E, np.int8)
    cause[~el] = 1
    cause[el & ~spacing_ok] = 2
    cause[el & spacing_ok & (d > rg["max_relative_gap"])] = 3
    rest = cause == 0
    cause[rest & (a < rg["min_edge_affinity"])] = 4
    if rg["respect_boundaries"]:
        cause[(cause == 0) & hard] = 5
    cause[(cause == 0) & inst_hard] = 6
    trav = cause == 0
    diag = {"edges_total": int(E), "edges_between_eligible": int(el.sum()),
            "removed_by_cause": {EDGE_CAUSE[k]: int((cause == k).sum()) for k in EDGE_CAUSE},
            "terms_enabled": sorted(terms), "term_available_on_eligible_edges": {
                k: int((ok & el).sum()) for k, (_, ok) in terms.items()},
            "missing_terms_on_eligible_edges": {k: int((~ok & el).sum()) for k, (_, ok) in terms.items()},
            "quantiles_on_eligible_edges": {}}
    q = [0.1, 0.25, 0.5, 0.75, 0.9]
    for name, arr, ok in [("relative_gap", d, el & spacing_ok), ("affinity", a, el & spacing_ok)] + \
            [("cost_" + k, c, ok & el) for k, (c, ok) in terms.items()]:
        vals = arr[ok & np.isfinite(arr)]
        diag["quantiles_on_eligible_edges"][name] = np.quantile(vals, q).round(4).tolist() if vals.size else None
    if instance_cue_active(rg, inst):
        ev = el & (inst["reliability"] > 0)
        diag["instance_cue"] = {"lambda_inst": float(rg["lambda_inst"]), "eligible_edges_with_evidence": int(ev.sum()),
                                "hard_instance_vetoes": int((cause == 6).sum()),
                                "cost_quantiles_on_evidence_edges": np.quantile(cost_inst[ev], q).round(4).tolist()
                                if ev.any() else None}
    return {"d": d, "L": L, "a": a, "terms": terms, "traversable": trav, "cause": cause, "hard": hard,
            "cost_inst": cost_inst, "inst_hard": inst_hard, "diag": diag}


def _csr(n, i, j, val):
    """Symmetric csr [n, n] of undirected edges (i, j) with values val (both orientations equal)."""
    import scipy.sparse as sp
    return sp.csr_matrix((np.concatenate([val, val]), (np.concatenate([i, j]), np.concatenate([j, i]))),
                         shape=(n, n))


def _components(n, i, j, nodes):
    """Component label [n] (-1 outside `nodes`) of the graph (i, j) restricted to nodes."""
    from scipy.sparse.csgraph import connected_components
    keep = nodes[i] & nodes[j]
    _, comp = connected_components(_csr(n, i[keep], j[keep], np.ones(int(keep.sum()))), directed=False)
    return np.where(nodes, comp, -1)


def hard_neighbours(n, gi, gj, hard, nodes):
    """[n] bool: nodes with a hard edge to any node in `nodes`."""
    out = np.zeros(n, bool)
    e = hard & nodes[gj]
    out[gi[e]] = True
    e = hard & nodes[gi]
    out[gj[e]] = True
    return out


# ------------------------------------------------------------------ D. prototypes / MCM prior

def seed_prototypes(F, w, count):
    """[P, D] unit prototypes of one label's core features F [n, D] (unit rows) with weights w [n].

    count 1: weighted mean; count > 1: deterministic spherical k-means with farthest-point start, P reduced to
    max(1, min(count, n // 8)) so every centroid has data. Returns None for no rows.
    """
    F = np.asarray(F, np.float64)
    if not len(F):
        return None
    w = np.asarray(w, np.float64)
    w = w if np.isfinite(w).all() and w.sum() > 0 else np.ones(len(F))

    def unit(x):
        return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-12)
    P = max(1, min(int(count), len(F) // 8))
    mean = unit((w[:, None] * F).sum(0))
    if P == 1:
        return mean[None]
    C = [F[int(np.argmax(F @ mean))]]
    for _ in range(P - 1):                      # farthest point (lowest max cosine) from the chosen centroids
        C.append(F[int(np.argmin(np.max(F @ np.stack(C).T, axis=1)))])
    C = np.stack(C)
    for _ in range(20):
        lab = np.argmax(F @ C.T, axis=1)
        new = np.stack([unit((w[lab == p, None] * F[lab == p]).sum(0)) if (lab == p).any() else C[p]
                        for p in range(P)])
        if np.allclose(new, C):
            break
        C = new
    return C


def mcm_winner_objects(votes, object_to_cluster):
    """([N] accepted object id of the parent winner cluster or -1, [N] q = share * informative_fraction).

    Only winners mapped to an ACCEPTED object with >= 2 support views count; others are neutral (-1).
    """
    c2o = {c: o for o, c in object_to_cluster.items()}
    win = votes["winner"].astype(np.int64)
    wo = np.array([c2o.get(int(c), -1) for c in win]) if len(win) else np.zeros(0, np.int64)
    wo = np.where(votes["support_views"] >= 2, wo, -1)
    q = np.clip(np.nan_to_num(votes["share"]), 0, 1) * np.clip(np.nan_to_num(votes["informative_fraction"]), 0, 1)
    return wo.astype(np.int64), q


# ------------------------------------------------------------------ C. growth

def local_growth(n, gi, gj, a, trav, hard, eligible, seeds, rg):
    """C1 synchronous competitive growth -> (labels [n], round [n] (-1 core / not grown), ambiguous [n],
    low_score [n], trace)."""
    from fruit3dgspp.reasoning.region_growing import best_two
    labels = seeds.copy()
    gi, gj = np.asarray(gi, np.int64), np.asarray(gj, np.int64)    # node * K keys exceed int32 on large scenes
    rnd = np.full(n, -1, np.int32)
    ambiguous = np.zeros(n, bool)
    low = np.zeros(n, bool)
    A = np.concatenate([gi[trav], gj[trav]])
    B = np.concatenate([gj[trav], gi[trav]])
    W = np.concatenate([a[trav], a[trav]])
    hA = np.concatenate([gi[hard], gj[hard]]) if rg["respect_boundaries"] else np.zeros(0, np.int64)
    hB = np.concatenate([gj[hard], gi[hard]]) if rg["respect_boundaries"] else np.zeros(0, np.int64)
    K = int(seeds.max()) + 2 if (seeds >= 0).any() else 2
    trace = []
    for r in range(int(rg["max_rounds"])):
        sel = eligible[A] & (labels[A] < 0) & (labels[B] >= 0) & ~ambiguous[A]
        if not sel.any():
            break
        node, lab, w = A[sel], labels[B[sel]], W[sel]
        key = node * K + lab
        uk, inv = np.unique(key, return_inverse=True)
        S = np.full(len(uk), -np.inf)
        np.maximum.at(S, inv, w)
        un, ul = uk // K, uk % K
        if hA.size:                              # a hard edge to a current member of k blocks label k
            hs = (labels[hA] < 0) & (labels[hB] >= 0)
            bk = np.unique(hA[hs] * K + labels[hB[hs]])
            S[np.isin(uk, bk)] = -np.inf
        best, second, has2 = best_two(un, S)
        sb = S[best]
        ok = np.isfinite(sb) & (sb >= rg["local_min_score"])
        with np.errstate(invalid="ignore"):     # -inf - -inf where no admissible label (masked by ok)
            amb = ok & has2 & (sb - second < rg["local_margin"])
        acc = ok & ~amb
        ambiguous[un[best[amb]]] = True
        low[un[best[~ok]]] = True
        nodes_new = un[best[acc]]
        trace.append({"round": r, "frontier": int(len(best)), "assigned": int(acc.sum()),
                      "ambiguous": int(amb.sum()), "below_min_score": int((~ok).sum())})
        if not acc.any():
            break
        labels[nodes_new] = ul[best[acc]]
        rnd[nodes_new] = r
        low[nodes_new] = False
    low &= labels < 0
    return labels, rnd, ambiguous & (labels < 0), low, trace


def _path_stats(pred, aff_of):
    """(bottleneck, hops) along each node's shortest-path tree by pointer jumping (pred -9999 / -1 = root)."""
    p = np.where(pred >= 0, pred, -1)
    bott = np.where(p >= 0, aff_of, np.inf)
    hops = (p >= 0).astype(np.int64)
    jump = p.copy()
    for _ in range(64):
        act = jump >= 0
        if not act.any():
            break
        bott[act] = np.minimum(bott[act], bott[jump[act]])
        hops[act] += hops[jump[act]]
        jump[act] = jump[jump[act]]
    return bott, hops


def geodesic_candidates(n, gi, gj, a, L, d, trav, hard, eligible, seeds, rg):
    """C2 per-label Dijkstra in every seed-containing component -> candidate arrays (one row per reachable
    (node, label), unbounded cost; the budget is applied by the caller) and per-node component ids.

    Returns dict(node, label, cost, pred (global id, -1 core / root), bottleneck, hops), comp [n], blocked_hard
    [n] bool (blocked for some label by a hard edge to its core), hard_only [n] (reachable only via hard edges).
    """
    from scipy.sparse.csgraph import dijkstra
    from fruit3dgspp.progress import progress
    comp = _components(n, gi[trav], gj[trav], eligible)
    cost = np.maximum(d, MIN_STEP) * (1.0 + L)
    rows = {k: [] for k in ("node", "label", "cost", "pred", "bottleneck", "hops")}
    blocked_hard = np.zeros(n, bool)
    seeded = np.unique(comp[(seeds >= 0) & (comp >= 0)])
    # one pass over the graph instead of one per component / label: traversable edges grouped by component,
    # nodes grouped by component, and the hard edges that touch a core (the only ones that can block)
    e_in = np.nonzero(trav & (comp[gi] >= 0) & (comp[gi] == comp[gj]))[0]
    e_in = e_in[np.argsort(comp[gi[e_in]], kind="stable")]
    e_lo = np.searchsorted(comp[gi[e_in]], seeded)
    e_hi = np.searchsorted(comp[gi[e_in]], seeded, side="right")
    n_in = np.nonzero(comp >= 0)[0]
    n_in = n_in[np.argsort(comp[n_in], kind="stable")]
    n_lo = np.searchsorted(comp[n_in], seeded)
    n_hi = np.searchsorted(comp[n_in], seeded, side="right")
    hsel = hard & ((seeds[gi] >= 0) | (seeds[gj] >= 0)) if rg["respect_boundaries"] else np.zeros(len(gi), bool)
    hi_, hj_ = gi[hsel], gj[hsel]
    jobs = [(x, int(k)) for x, c in enumerate(seeded)
            for k in np.unique(seeds[n_in[n_lo[x]:n_hi[x]]][seeds[n_in[n_lo[x]:n_hi[x]]] >= 0])]
    bar = progress(jobs, "[object-extract mcm_grow] geodesic (component, object) searches", unit="search") \
        if len(jobs) > 20 else jobs
    loc = np.full(n, -1, np.int64)
    for x, k in bar:
        c = seeded[x]
        nodes = n_in[n_lo[x]:n_hi[x]]
        loc[nodes] = np.arange(len(nodes))
        e = e_in[e_lo[x]:e_hi[x]]
        ei, ej = gi[e], gj[e]
        core = nodes[seeds[nodes] == k]
        block = np.zeros(n, bool)
        block[nodes[(seeds[nodes] >= 0) & (seeds[nodes] != k)]] = True        # other labels' cores
        if rg["respect_boundaries"]:
            hb = np.zeros(n, bool)                                            # hard neighbours of k's core
            hb[hj_[(seeds[hi_] == k) & (comp[hi_] == c)]] = True              # cores of k in THIS component
            hb[hi_[(seeds[hj_] == k) & (comp[hj_] == c)]] = True
            hb &= seeds < 0
            blocked_hard |= hb & (comp == c)
            block |= hb
        ok = ~block[ei] & ~block[ej]
        G = _csr(len(nodes), loc[ei[ok]], loc[ej[ok]], cost[e][ok])
        A = _csr(len(nodes), loc[ei[ok]], loc[ej[ok]], a[e][ok])
        res = dijkstra(G, directed=False, indices=loc[core], min_only=True, return_predecessors=True)
        D, P = res[0], res[1]                    # SciPy >= 1.3 also returns the nearest sources
        reach = np.isfinite(D) & ~block[nodes]
        pl = np.where(P >= 0, P, -1)
        aff = np.where(pl >= 0, np.asarray(A[np.maximum(pl, 0), np.arange(len(nodes))]).ravel(), np.inf)
        bott, hops = _path_stats(pl, aff)
        idx = np.nonzero(reach & (seeds[nodes] < 0))[0]
        rows["node"].append(nodes[idx])
        rows["label"].append(np.full(len(idx), int(k), np.int64))
        rows["cost"].append(D[idx])
        rows["pred"].append(np.where(pl[idx] >= 0, nodes[np.maximum(pl[idx], 0)], -1))
        rows["bottleneck"].append(bott[idx])
        rows["hops"].append(hops[idx])
        loc[nodes] = -1
    out = {k: (np.concatenate(v) if v else np.zeros(0)) for k, v in rows.items()}
    for k in ("node", "label", "pred", "hops"):
        out[k] = out[k].astype(np.int64)
    # reachable only by crossing hard edges: same component as a core when hard edges are allowed
    comp_soft = _components(n, gi[trav | hard], gj[trav | hard], eligible) if rg["respect_boundaries"] else comp
    seeded_soft = np.isin(comp_soft, np.unique(comp_soft[(seeds >= 0) & (comp_soft >= 0)])) & (comp_soft >= 0)
    hard_only = seeded_soft & ~np.isin(comp, seeded) & eligible
    return out, comp, blocked_hard, hard_only


def geodesic_decide(n, cand, rg, proto_sim=None, mcm=None):
    """Competition on J (module doc, C2) -> (labels_new [n] (-1 none), best/second label & score, flags dict).

    cand: geodesic_candidates rows; proto_sim: [M] S_proto per row (NaN unavailable) or None;
    mcm: ([N] winner object, [N] q) or None.
    """
    Dm = float(rg["max_path_cost"])
    within = cand["cost"] <= Dm
    J = cand["cost"] / Dm
    node, lab = cand["node"], cand["label"]
    if proto_sim is not None and rg["prototype_weight"] > 0:
        # the term is used at a node only when every within-budget label of that node has it
        miss = within & ~np.isfinite(proto_sim)
        bad_nodes = np.unique(node[miss])
        use = within & ~np.isin(node, bad_nodes)
        J = J + np.where(use, rg["prototype_weight"] * (1.0 - np.nan_to_num(proto_sim)), 0.0)
    if mcm is not None and rg["use_mcm_prior"]:
        wo, q = mcm
        J = J + rg["mcm_prior_weight"] * q[node] * ((wo[node] >= 0) & (wo[node] != lab))
    flags = {"budget": np.zeros(n, bool), "contradictory": np.zeros(n, bool), "ambiguous": np.zeros(n, bool)}
    out = {"labels": np.full(n, -1, np.int64), "best_label": np.full(n, -1, np.int64),
           "second_label": np.full(n, -1, np.int64), "best_score": np.full(n, np.nan),
           "second_score": np.full(n, np.nan), "best_row": np.full(n, -1, np.int64)}
    reach_any = np.zeros(n, bool)
    reach_any[node] = True
    win_any = np.zeros(n, bool)
    win_any[node[within]] = True
    flags["budget"] = reach_any & ~win_any
    if not within.any():
        return out, flags
    rows = np.nonzero(within)[0]
    order = rows[np.lexsort((lab[rows], J[rows], node[rows]))]     # per node: ascending J, then label id
    first = np.ones(len(order), bool)
    first[1:] = node[order][1:] != node[order][:-1]
    sec = np.zeros(len(order), bool)
    sec[1:] = first[:-1] & ~first[1:]
    b = order[first]
    nb = node[b]
    has2 = np.zeros(n, bool)
    has2[node[order[sec]]] = True
    js_n = np.full(n, np.nan)
    js_n[node[order[sec]]] = J[order[sec]]
    out["second_label"][node[order[sec]]] = lab[order[sec]]
    has2, js, jb = has2[nb], js_n[nb], J[b]
    out["best_label"][nb], out["best_score"][nb], out["best_row"][nb] = lab[b], jb, b
    out["second_score"][nb] = js
    ok = jb <= rg["geodesic_max_score"]
    amb = ok & has2 & ((js - jb) < rg["geodesic_margin"])
    flags["contradictory"][nb[~ok]] = True
    flags["ambiguous"][nb[amb]] = True
    acc = ok & ~amb
    out["labels"][nb[acc]] = lab[b[acc]]
    return out, flags


def prune_ownership(n, gi, gj, trav, hard, labels, seeds, respect_boundaries, max_iter=20):
    """Keep, per label, only grown nodes connected to one of its cores inside its own accepted graph; remove
    grown endpoints of intra-label hard edges (seeds never). Iterates until stable.

    Returns (labels, removed_blocked [n] bool, report dict).
    """
    labels = labels.copy()
    removed = np.zeros(n, bool)
    rep = {"iterations": 0, "disconnected_removed": 0, "hard_conflict_removed": 0, "seed_seed_hard_conflicts": 0}
    if respect_boundaries:
        same = hard & (seeds[gi] >= 0) & (seeds[gi] == seeds[gj])
        rep["seed_seed_hard_conflicts"] = int(same.sum())
    for it in range(max_iter):
        rep["iterations"] = it + 1
        changed = False
        if respect_boundaries:                     # grown endpoints of hard edges inside one label
            e = hard & (labels[gi] >= 0) & (labels[gi] == labels[gj])
            g = np.zeros(n, bool)
            g[gi[e & (seeds[gi] < 0)]] = True
            g[gj[e & (seeds[gj] < 0)]] = True
            if g.any():
                labels[g] = -1
                removed |= g
                rep["hard_conflict_removed"] += int(g.sum())
                changed = True
        same = trav & (labels[gi] >= 0) & (labels[gi] == labels[gj])
        comp = _components(n, gi[same], gj[same], labels >= 0)
        good = np.unique(comp[(seeds >= 0) & (labels == seeds)])
        bad = (labels >= 0) & (seeds < 0) & ~np.isin(comp, good)
        if bad.any():
            labels[bad] = -1
            removed |= bad
            rep["disconnected_removed"] += int(bad.sum())
            changed = True
        if not changed:
            break
    if respect_boundaries:
        e = hard & (labels[gi] >= 0) & (labels[gi] == labels[gj]) & ((seeds[gi] < 0) | (seeds[gj] < 0))
        assert not e.any(), "grown node left with an intra-label hard edge"
    return labels, removed, rep


def discover_candidates(n, gi, gj, trav, eligible, labels, means, p_fruit, votes, object_to_cluster, min_object):
    """F: components of unassigned eligible nodes -> (candidate id [n] (-1), list of candidate records).

    Candidates are hypotheses only: never counted, never promoted in this version. Records hold original
    Gaussian ids, size, adjacent existing objects on traversable edges, parent MCM winner clusters (and the
    accepted object they map to, if any), p_fruit quantiles, observed extent / centroid.
    """
    free = eligible & (labels < 0)
    comp = _components(n, gi[trav], gj[trav], free)
    c2o = {c: o for o, c in object_to_cluster.items()}
    ids_all = np.nonzero(comp >= 0)[0]
    if not len(ids_all):
        return np.full(n, -1, np.int64), []
    _, dense = np.unique(comp[ids_all], return_inverse=True)            # contiguous component ids
    sizes = np.bincount(dense)
    rank = np.empty(len(sizes), np.int64)
    rank[np.argsort(-sizes, kind="stable")] = np.arange(len(sizes))       # candidate id: largest first
    cid = np.full(n, -1, np.int64)
    cid[ids_all] = rank[dense]
    adj = {}
    for x, y in ((gi, gj), (gj, gi)):
        e = trav & (cid[x] >= 0) & (labels[y] >= 0)
        for c, k in set(zip(cid[x[e]].tolist(), labels[y[e]].tolist())):
            adj.setdefault(c, set()).add(int(k))
    order = ids_all[np.argsort(cid[ids_all], kind="stable")]
    bounds = np.searchsorted(cid[order], np.arange(len(sizes) + 1))
    win = votes["winner"].astype(np.int64)
    recs = []
    for c in range(len(sizes)):
        ids = order[bounds[c]:bounds[c + 1]]
        w = win[ids]
        wc = {int(a): int(m) for a, m in zip(*np.unique(w[w >= 0], return_counts=True))}
        X = means[ids]
        recs.append({"candidate_id": c, "size": int(len(ids)),
                     "status": "tiny_fragment (below min_object_gaussians)" if len(ids) < min_object
                     else "candidate (not counted, not promoted)",
                     "adjacent_existing_objects": sorted(adj.get(c, ())),
                     "mcm_winner_clusters": {str(a): {"gaussians": m, "accepted_object": c2o.get(a)}
                                             for a, m in sorted(wc.items())},
                     "p_fruit_quantiles": np.quantile(p_fruit[ids], [0.1, 0.5, 0.9]).round(3).tolist(),
                     "observed_extent": (X.max(0) - X.min(0)).round(4).tolist(),
                     "observed_centroid": X.mean(0).round(4).tolist(),
                     "gaussian_ids": ids.tolist()})
    return cid, recs


def recover_supported_unknown(labels, sem, gi, gj, d, status, votes, rg, inst=None, max_gap=np.inf):
    """Supported-unknown recovery (module doc, G) -> (labels [N] with recovered nodes, recovered [N] bool, report).

    Args:
        labels [N] final labels after growth (-1 none; never changed where >= 0); sem: semantic_field arrays
        (class, valid, n_views, p_final); gi, gj, d, status [E]: stored edges, relative gap, boundary status;
        votes: parent votes (nonfruit, cluster_mass); rg: region_growth config; inst: full_edge_arrays or None
        (required positive evidence when instance_affinity_enabled); max_gap: relative-gap gate.
    """
    labels = np.asarray(labels, np.int64).copy()
    P = np.asarray(sem["p_final"], np.float64)
    cls = np.asarray(sem["class"], np.int64)
    ok = np.asarray(sem["valid"], bool) & np.all(np.isfinite(P), axis=1)
    Pz = np.where(ok[:, None], P, 0.0)
    margin = Pz[:, 1] - np.max(Pz[:, [0, 2, 3]], axis=1)
    nf, cm = np.asarray(votes["nonfruit"], np.float64), np.asarray(votes["cluster_mass"], np.float64)
    veto_votes = (nf > 0) & (nf > cm)
    cand = (cls < 0) & ok & (np.asarray(sem["n_views"]) >= rg["unknown_min_views"]) & \
        (np.argmax(Pz, axis=1) == 1) & (margin >= rg["unknown_target_margin"]) & ~veto_votes
    e_ok = (np.asarray(status) != 2) & (np.asarray(d) <= max_gap)
    need_inst = bool(rg.get("instance_affinity_enabled"))
    if need_inst:
        if inst is None:
            raise ValueError("grow_supported_unknown with instance_affinity_enabled needs the parent evidence")
        e_ok &= (inst["affinity"] > 0.5) & (inst["reliability"] > 0) & ~inst["hard"]
    rep = {"candidates": int(cand.sum()), "vetoed_by_parent_nonfruit_votes": int(((cls < 0) & veto_votes).sum()),
           "rounds": [], "instance_evidence_required": need_inst}
    recovered = np.zeros(len(labels), bool)
    gi, gj = np.asarray(gi, np.int64), np.asarray(gj, np.int64)
    for _ in range(int(rg["unknown_max_hops"])):
        # directed views of the usable edges: unlabelled candidate -> labelled neighbour
        src = np.r_[gi[e_ok], gj[e_ok]]
        dst = np.r_[gj[e_ok], gi[e_ok]]
        sel = cand & (labels < 0)
        m = sel[src] & (labels[dst] >= 0)
        s_, k_ = src[m], labels[dst[m]]
        if not s_.size:
            break
        key = np.unique(s_ * (labels.max() + 1) + k_)
        node, lab = key // (labels.max() + 1), key % (labels.max() + 1)
        uniq, cnt = np.unique(node, return_counts=True)
        one = uniq[cnt == 1]
        acc = np.isin(node, one)
        labels[node[acc]] = lab[acc]
        recovered[node[acc]] = True
        rep["rounds"].append({"recovered": int(acc.sum()), "ambiguous_multiple_labels": int((cnt > 1).sum())})
        if not acc.any():
            break
    rep["recovered"] = int(recovered.sum())
    return labels, recovered, rep


def grow_instances(parent, sem, gi, gj, means, h, cues, status, field, cfg, log=print):
    """mcm_grow: seeds -> grown instances (module doc). Pure numpy / scipy on stored artifacts.

    Args:
        parent: load_verified_mcm_parent dict; sem: semantic_field arrays; gi, gj [E] stored graph edges;
        means [N, 3]; h [N] stored spacing; cues: object_graph.edge_cues; status [E] boundary status;
        field: FieldView of the semantic field's DINOv3 space (or None: prototypes unavailable);
        cfg: full configuration.
    Returns dict(instance_id, semantic_class, reason, info, labels (labels.npz arrays), edges (graph_edges.npz
        arrays), candidates).
    """
    rg = cfg["region_growth"]
    N = len(sem["class"])
    P = sem["p_final"][:, 1].astype(np.float64)
    cls = sem["class"].astype(np.int64)
    eligible = sem["valid"].astype(bool) & np.isfinite(P) & (cls == 1)
    from fruit3dgspp.progress import phase
    from fruit3dgspp.reasoning import instance_affinity as IA
    seeds, srep = seed_sets(parent, cls, eligible)
    parent_seeds = seeds.copy()
    inst_full = None
    if parent.get("instance_evidence") is not None:
        inst_full = IA.full_edge_arrays(len(gi), parent["instance_evidence"])
    if (rg["instance_affinity_enabled"] or rg["reconcile_cores"]) and inst_full is None:
        raise ValueError("region_growth instance_affinity_enabled / reconcile_cores need the parent's instance "
                         "evidence (load_verified_mcm_parent with_instance_affinity)")
    rec_rec = None
    if rg["reconcile_cores"] and srep["seed_gaussians"]:
        with phase("[mcm_grow] core reconciliation (positive cross-view evidence only)", log):
            seeds, rec_rec = IA.reconcile_cores(parent_seeds, gi, gj, status, inst_full,
                                                parent.get("hard_object_pairs", set()), means, rg, cfg["objects"])
        log("[mcm_grow] core reconciliation: {} candidate pairs, merges {}".format(
            len(rec_rec["candidates"]), rec_rec["merges"] or "none"))
        srep["seed_labels"] = sorted(int(k) for k in np.unique(seeds[seeds >= 0]))
    log("[mcm_grow] parent {}: {} objects, {} core Gaussians; {} eligible known-fruit Gaussians; mode {}".format(
        parent["object_id"], len(srep["seed_labels"]), srep["seed_gaussians"], int(eligible.sum()), rg["mode"]))
    in_graph = np.zeros(N, bool)
    in_graph[gi] = True
    in_graph[gj] = True
    with phase("[mcm_grow] edge costs on {} stored graph edges".format(len(gi)), log):
        em = edge_model(gi, gj, means, h, eligible | (seeds >= 0), cues, status, rg, inst_full)
    log("[mcm_grow] traversable edges {}; removed by cause {}; cues {}".format(
        int(em["traversable"].sum()), {k: v for k, v in em["diag"]["removed_by_cause"].items() if v},
        em["diag"].get("terms_enabled")))
    trav, hard, a = em["traversable"], em["hard"], em["a"]
    roi = eligible | (seeds >= 0)
    info = {"grow_version": GROW_VERSION, "parent_object_id": parent["object_id"], "mode": rg["mode"],
            "eligible": {"known_fruit_eligible": int(eligible.sum()), "seeds": srep,
                         "eligible_without_graph_edge": int((eligible & ~in_graph).sum()),
                         "eligible_without_traversable_edge": int((roi & in_graph & ~_touched(N, gi, gj, trav)).sum()),
                         "graph": "stored surface graph (mutual kNN over feature-supported Gaussians, build-graph); "
                                  "not the historical all-centre 24-NN diagnostic"},
            "edges": em["diag"]}
    labels = seeds.copy()
    rnd = np.full(N, -1, np.int32)
    flags = np.zeros(N, np.int32)
    extra = {"best_label": np.full(N, -1, np.int64), "second_label": np.full(N, -1, np.int64),
             "best_score": np.full(N, np.nan, np.float32), "second_score": np.full(N, np.nan, np.float32),
             "path_cost": np.full(N, np.nan, np.float32), "bottleneck": np.full(N, np.nan, np.float32),
             "hops": np.full(N, -1, np.int32), "predecessor": np.full(N, -1, np.int64),
             "prototype_similarity": np.full(N, np.nan, np.float32)}
    labels_out = None
    if not srep["seed_gaussians"]:
        info["status"] = "NO_SEEDS"
        labels_out = labels
    elif rg["mode"] == "local":
        with phase("[mcm_grow] local synchronous growth", log):
            labels_out, rnd, amb, low, trace = local_growth(N, gi, gj, a, trav, hard, roi, seeds, rg)
        log("[mcm_grow] local growth: {} rounds, assigned {}, ambiguous {}".format(
            len(trace), sum(t["assigned"] for t in trace), int(amb.sum())))
        info["local_trace"] = trace
        flags[amb] |= FLAG_BITS[COMPETITIVE_AMBIGUITY]
        flags[low] |= FLAG_BITS[LOW_AFFINITY]
    else:
        with phase("[mcm_grow] geodesic shortest paths per object", log):
            cand, comp, blocked_hard, hard_only = geodesic_candidates(N, gi, gj, a, em["L"], em["d"], trav, hard,
                                                                      roi, seeds, rg)
        log("[mcm_grow] {} (Gaussian, object) candidates, {} within the path budget {}".format(
            len(cand["node"]), int((cand["cost"] <= rg["max_path_cost"]).sum()), rg["max_path_cost"]))
        sim, protos_info = None, {"prototype_count": 0}
        if rg["prototype_count"] > 0 and rg["prototype_weight"] > 0:
            sim, protos_info = _prototype_rows(field, seeds, parent, cand, rg)
        mcm = mcm_winner_objects(parent["votes"], parent["object_to_cluster"]) if rg["use_mcm_prior"] else None
        dec, fl = geodesic_decide(N, cand, rg, sim, mcm)
        labels_out = np.where(seeds >= 0, seeds, dec["labels"])
        flags[fl["budget"]] |= FLAG_BITS[PATH_BUDGET]
        flags[fl["contradictory"]] |= FLAG_BITS[CONTRADICTORY_EVIDENCE]
        flags[fl["ambiguous"]] |= FLAG_BITS[COMPETITIVE_AMBIGUITY]
        in_budget = np.zeros(N, bool)
        in_budget[cand["node"][cand["cost"] <= rg["max_path_cost"]]] = True
        flags[blocked_hard & roi & (seeds < 0) & ~in_budget] |= FLAG_BITS[HARD_BOUNDARY]
        flags[hard_only] |= FLAG_BITS[HARD_BOUNDARY]
        unreached = roi & (seeds < 0) & ~np.isin(np.arange(N), cand["node"])
        flags[unreached] |= FLAG_BITS[UNREACHABLE]
        br = dec["best_row"]
        has = br >= 0
        extra["best_label"], extra["second_label"] = dec["best_label"], dec["second_label"]
        extra["best_score"], extra["second_score"] = dec["best_score"].astype(np.float32), \
            dec["second_score"].astype(np.float32)
        extra["path_cost"][has] = cand["cost"][br[has]]
        extra["bottleneck"][has] = cand["bottleneck"][br[has]]
        extra["hops"][has] = cand["hops"][br[has]]
        extra["predecessor"][has] = cand["pred"][br[has]]
        if sim is not None:
            extra["prototype_similarity"][has] = sim[br[has]]
        info["geodesic"] = {"candidate_rows": int(len(cand["node"])), "seed_components": int(len(np.unique(
            comp[(seeds >= 0) & (comp >= 0)]))), "eligible_components": int(len(np.unique(comp[comp >= 0]))),
            "rejected_only_by_path_budget": int(fl["budget"].sum()), "ambiguous": int(fl["ambiguous"].sum()),
            "above_max_score": int(fl["contradictory"].sum()), "prototypes": protos_info,
            "mcm_prior": bool(rg["use_mcm_prior"])}
        rnd[(labels_out >= 0) & (seeds < 0)] = 0
    with phase("[mcm_grow] ownership / connectivity pruning", log):
        labels_final, blocked, prep = prune_ownership(N, gi, gj, trav, hard, labels_out, seeds,
                                                      rg["respect_boundaries"])
    flags[blocked] |= FLAG_BITS[PATH_BLOCKED]
    rnd[labels_final < 0] = -1
    info["ownership_pruning"] = prep
    # nodes with no traversable edge at all (but stored edges): low affinity / gap; not in the graph at all
    unassigned = roi & (labels_final < 0)
    tt = _touched(N, gi, gj, trav)
    flags[unassigned & ~in_graph] |= FLAG_BITS[NOT_IN_GRAPH]
    flags[unassigned & in_graph & ~tt] |= FLAG_BITS[LOW_AFFINITY]
    cand_id, cand_recs = np.full(N, -1, np.int64), []
    if rg["discover_seedless"]:
        cand_id, cand_recs = discover_candidates(N, gi, gj, trav, eligible, labels_final, np.asarray(means), P,
                                                 parent["votes"], parent["object_to_cluster"],
                                                 cfg["object_segmentation"]["min_object_gaussians"])
        flags[(cand_id >= 0) & unassigned & _has(flags, (UNREACHABLE,))] |= FLAG_BITS[SEEDLESS_UNRESOLVED]
    recovered = np.zeros(N, bool)
    if rg["grow_supported_unknown"]:
        with phase("[mcm_grow] supported-unknown recovery", log):
            labels_final, recovered, urep = recover_supported_unknown(
                labels_final, sem, gi, gj, em["d"], status, parent["votes"], rg, inst_full, rg["max_relative_gap"])
        log("[mcm_grow] supported-unknown recovery: {} candidates, {} recovered".format(urep["candidates"],
                                                                                     urep["recovered"]))
        info["unknown_recovery"] = urep
    origin = np.zeros(N, np.int8)
    origin[parent_seeds >= 0] = 1
    origin[(parent_seeds >= 0) & (seeds != parent_seeds)] = 4
    origin[(labels_final >= 0) & (seeds < 0) & ~recovered] = 2
    origin[recovered] = 3
    reason = parent["reason"].copy()
    reason[(labels_final >= 0)] = 0
    for code in reversed(TERMINAL_ORDER):          # earliest code in TERMINAL_ORDER wins
        sel = unassigned & ((flags & FLAG_BITS[code]) > 0)
        reason[sel] = code
    rest = unassigned & (flags == 0)
    reason[rest] = UNREACHABLE                    # e.g. local mode: never reached by any frontier
    flags[rest] |= FLAG_BITS[UNREACHABLE]
    grown = (labels_final >= 0) & (seeds < 0) & ~recovered
    per = {}
    for k in srep["seed_labels"]:
        per[str(k)] = {"seed": int((seeds == k).sum()), "added": int(((labels_final == k) & grown).sum()),
                       "recovered_unknown": int(((labels_final == k) & recovered).sum()),
                       "final": int((labels_final == k).sum())}
    touch = trav & (labels_final[gi] >= 0) & (labels_final[gj] >= 0) & (labels_final[gi] != labels_final[gj])
    pairs = {}
    for x, y in zip(labels_final[gi[touch]], labels_final[gj[touch]]):
        key = "{}-{}".format(min(x, y), max(x, y))
        pairs[key] = pairs.get(key, 0) + 1
    log("[mcm_grow] per object (seed -> final): {}; unassigned eligible {} by reason {}".format(
        {k: "{} -> {}".format(v["seed"], v["final"]) for k, v in per.items()}, int(unassigned.sum()),
        {GROW_REASONS[c]: int((reason[unassigned] == c).sum()) for c in TERMINAL_ORDER
         if (reason[unassigned] == c).any()}))
    info.update(status=info.get("status", "OK"), per_object=per, grown_gaussians=int(grown.sum()),
                unassigned_eligible=int(unassigned.sum()),
                unassigned_by_reason={GROW_REASONS[c]: int((reason[unassigned] == c).sum()) for c in TERMINAL_ORDER},
                touching_label_pairs_on_traversable_edges=pairs,
                seedless_candidates=len(cand_recs), seedless_candidates_counted=0,
                recovered_unknown_gaussians=int(recovered.sum()),
                growth_origin_counts={GROWTH_ORIGIN[k]: int((origin == k).sum()) for k in GROWTH_ORIGIN},
                reconciliation=None if rec_rec is None else {"candidate_pairs": len(rec_rec["candidates"]),
                                                             "merges": rec_rec["merges"]},
                note="seeded growth over stored artifacts; reduced unassigned counts are not accuracy; "
                     "proposal-assisted (MCM parent), annotation-free")
    out_cls = parent["semantic_class"].copy()
    out_cls[recovered] = 1                          # recovered unknowns become target_fruit members (origin 3)
    labels_npz = dict(gaussian_id=np.arange(N, dtype=np.int64), seed_instance=seeds.astype(np.int32),
                      parent_seed_instance=parent_seeds.astype(np.int32), growth_origin=origin,
                      final_instance=labels_final.astype(np.int32), is_core=(seeds >= 0),
                      eligible=eligible, growth_round=rnd, parent_reason=parent["reason"].astype(np.int8),
                      final_reason=reason.astype(np.int8), reject_flags=flags, candidate_id=cand_id.astype(np.int32),
                      **{k: v for k, v in extra.items()})
    e_roi = roi[gi] | roi[gj]
    edges_npz = dict(edge_index=np.nonzero(e_roi)[0].astype(np.int64), i=gi[e_roi], j=gj[e_roi],
                     relative_gap=em["d"][e_roi].astype(np.float32), cost_L=em["L"][e_roi].astype(np.float32),
                     affinity=a[e_roi].astype(np.float32), status=np.asarray(status)[e_roi].astype(np.int8),
                     traversable=trav[e_roi], cause=em["cause"][e_roi],
                     **{"cost_" + k: c[e_roi].astype(np.float32) for k, (c, ok) in em["terms"].items()},
                     **{"valid_" + k: ok[e_roi] for k, (c, ok) in em["terms"].items()})
    if inst_full is not None:
        edges_npz.update(cost_inst=em["cost_inst"][e_roi].astype(np.float32),
                         inst_affinity=inst_full["affinity"][e_roi].astype(np.float32),
                         inst_reliability=inst_full["reliability"][e_roi].astype(np.float32),
                         inst_hard=inst_full["hard"][e_roi])
    return {"instance_id": labels_final, "semantic_class": out_cls, "reason": reason,
            "info": info, "labels": labels_npz, "edges": edges_npz, "candidates": cand_recs,
            "reconciliation": rec_rec}


def _touched(n, gi, gj, mask):
    """[n] bool: nodes incident to at least one edge in mask."""
    t = np.zeros(n, bool)
    t[gi[mask]] = True
    t[gj[mask]] = True
    return t


def _has(flags, codes):
    """[n] bool: any of the reason codes' flag bits set."""
    m = 0
    for c in codes:
        m |= FLAG_BITS[c]
    return (flags & m) > 0


def _prototype_rows(field, seeds, parent, cand, rg):
    """(S_proto per candidate row (NaN unavailable), info) from fixed seed prototypes (module doc, D)."""
    if field is None:
        return None, {"status": "UNAVAILABLE (no lifted field of the semantic space)"}
    votes = parent["votes"]
    r = np.clip(np.nan_to_num(votes["share"]), 0, 1) * np.clip(np.nan_to_num(votes["informative_fraction"]), 0, 1)
    need = np.unique(np.concatenate([np.nonzero(seeds >= 0)[0], cand["node"]]))
    rowsF = field.rows(need).astype(np.float64)
    valid = np.zeros(len(seeds), bool)
    valid[need] = np.asarray(field.valid)[need]
    loc = np.full(len(seeds), -1, np.int64)
    loc[need] = np.arange(len(need))
    protos, cnt = {}, {}
    for k in np.unique(seeds[seeds >= 0]):
        s = np.nonzero((seeds == k) & valid)[0]
        protos[int(k)] = seed_prototypes(rowsF[loc[s]], r[s], rg["prototype_count"]) if len(s) else None
        cnt[str(int(k))] = 0 if protos[int(k)] is None else int(len(protos[int(k)]))
    sim = np.full(len(cand["node"]), np.nan)
    for k, Z in protos.items():
        sel = (cand["label"] == k) & valid[cand["node"]]
        if Z is not None and sel.any():
            sim[sel] = (1.0 + np.max(rowsF[loc[cand["node"][sel]]] @ Z.T, axis=1)) / 2.0
    ks = [k for k in sorted(protos) if protos[k] is not None]
    inter = {}
    for x in range(len(ks)):
        for y in range(x + 1, len(ks)):
            inter["{}-{}".format(ks[x], ks[y])] = float(np.max(protos[ks[x]] @ protos[ks[y]].T))
    return sim, {"status": "OK", "prototypes_per_object": cnt, "max_inter_object_prototype_cosine": inter,
                 "space_id": getattr(field, "space_id", None)}


# ------------------------------------------------------------------ outputs

def write_growth_diagnostics(odir, res, means, manifest, export_debug=True):
    """growth/ under an mcm_grow extraction: manifest.json, labels.npz, candidates.json and (export_debug)
    graph_edges.npz, roi_growth.ply (eligible + seed nodes: seed / final instance, core flag, final reason;
    traversable edges) and candidates.ply. Returns the folder."""
    import os
    from fruit3dgspp.export import write_edge_ply
    from fruit3dgspp.io import write_json
    d = os.path.join(odir, "growth")
    os.makedirs(d, exist_ok=True)
    lab = res["labels"]
    np.savez_compressed(os.path.join(d, "labels.npz"), **lab)
    cands = res["candidates"]
    write_json(os.path.join(d, "candidates.json"), {
        "note": "seedless candidate components of unassigned known-fruit Gaussians: hypotheses only, NOT counted "
                "and NOT promoted in this version", "candidates": cands})
    write_json(os.path.join(d, "manifest.json"), dict(manifest, info=res["info"], reason_codes={
        str(k): v for k, v in GROW_REASONS.items()}, flag_bits={GROW_REASONS[k]: v for k, v in FLAG_BITS.items()},
        edge_causes=EDGE_CAUSE, growth_origin_codes=GROWTH_ORIGIN))
    if res.get("reconciliation") is not None:
        write_json(os.path.join(d, "reconciliation.json"), res["reconciliation"])
    if not export_debug:
        return d
    e = res["edges"]
    np.savez_compressed(os.path.join(d, "graph_edges.npz"), **e)
    roi = lab["eligible"] | lab["is_core"]
    ids = np.nonzero(roi)[0]
    loc = np.full(len(roi), -1, np.int64)
    loc[ids] = np.arange(len(ids))
    t = e["traversable"] & (loc[e["i"]] >= 0) & (loc[e["j"]] >= 0)
    means = np.asarray(means, np.float32)
    write_edge_ply(os.path.join(d, "roi_growth.ply"), means[ids], loc[e["i"][t]], loc[e["j"][t]],
                   [("affinity", e["affinity"][t].astype(np.float32)), ("edge_index", e["edge_index"][t].astype(np.int32))],
                   [("gaussian_id", ids.astype(np.int32)), ("seed_instance", lab["seed_instance"][ids].astype(np.int32)),
                    ("final_instance", lab["final_instance"][ids].astype(np.int32)),
                    ("is_core", lab["is_core"][ids].astype(np.uint8)),
                    ("final_reason", lab["final_reason"][ids].astype(np.int8))])
    cid = lab["candidate_id"]
    cidx = np.nonzero(cid >= 0)[0]
    if cidx.size:
        write_edge_ply(os.path.join(d, "candidates.ply"), means[cidx], np.zeros(0, np.int64), np.zeros(0, np.int64),
                       [], [("gaussian_id", cidx.astype(np.int32)), ("candidate_id", cid[cidx].astype(np.int32))])
    return d
