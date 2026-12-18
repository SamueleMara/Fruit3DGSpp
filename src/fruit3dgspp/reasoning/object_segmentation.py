"""Boundary-constrained class extraction on the object graph (Phase IV, arms P6a / P6b).

Inputs per Gaussian: four-class probabilities P [N, 4] (reasoning.semantic_classes),
their status (known / unsupported / low support / ambiguous) and view
support; per edge: positive affinity w (geometry.object_graph) and boundary
status (hard edges are removed, never negative).

P6a  boundary_filtered_components: connected components of the KNOWN target-
     fruit Gaussians over edges that are not hard boundaries (the minimal test
     of the boundary graph against legacy connected components, which ignore
     edge evidence).

P6b  seeded_potts: four-class Potts energy
         E(y) = sum_i r_i (-log max(P_iy, p_floor)) + lambda sum_ij w_ij [y_i != y_j]
     with r_i = n_i / (n_i + half_views) the view-support reliability (0 for a
     Gaussian without valid feature: no unary evidence at all), reliable seeds
     clamped by a large finite cost (graph_cut.clamp_unary), solved by exact
     alpha-expansion moves on a region of interest (ROI: Gaussians with
     P(target) >= roi_min_target_prob or a target seed, dilated by roi_hops
     graph hops). Nodes outside the ROI keep their status-based class and
     enter as fixed neighbours (their Potts terms become unaries of the ROI
     nodes): exact for the restricted problem, bounded cost.
     Unresolved status after the cut (never forced into a class):
       * insufficient support: no valid feature AND not inside a seeded
         component of its final label (or outside the ROI: a Gaussian without
         feature is not a node of the build-graph surface graph at all);
       * seedless: the node's same-label component (non-hard edges) holds no
         seed of that label;
       * ambiguous: best single-node label change costs < ambiguity_margin
         (graph_cut.local_flip_margin).
"""

import numpy as np

from fruit3dgspp.reasoning.semantic_classes import TARGET, UNKNOWN

UNRESOLVED_REASONS = {0: "accepted", 1: "insufficient_support", 2: "seedless_component", 3: "ambiguous",
                      4: "outside_roi_unknown"}


def reliability(valid, n_views, half_views):
    """r_i = n_i / (n_i + half_views) for valid Gaussians, 0 otherwise."""
    n = np.asarray(n_views, np.float64)
    return np.where(np.asarray(valid, bool), n / (n + half_views), 0.0)


def semantic_unaries(P, rel, p_floor):
    """[N, C] costs r_i (-log max(P, p_floor)); rows without evidence (NaN / r = 0) are 0."""
    P = np.asarray(P, np.float64)
    ok = np.all(np.isfinite(P), axis=1)
    U = -np.log(np.maximum(np.nan_to_num(P, nan=1.0), p_floor)) * np.asarray(rel)[:, None]
    U[~ok] = 0.0
    return U


def seeds_from_status(P, cls, n_views, min_prob, min_views):
    """(seed [N] bool, seed label [N]): known class with probability >= min_prob and >= min_views views."""
    P = np.nan_to_num(np.asarray(P, np.float64))
    c = np.asarray(cls)
    top = P.max(axis=1)
    seed = (c >= 0) & (top >= min_prob) & (np.asarray(n_views) >= min_views)
    return seed, np.where(seed, c, -1)


def boundary_filtered_components(N, i, j, status, target_nodes, min_size):
    """P6a: components of target nodes over non-hard edges; groups smaller than min_size -> -1."""
    from fruit3dgspp.geometry.object_graph import components
    from fruit3dgspp.reasoning.instance import drop_small
    keep = status < 2
    lab, _ = components(N, i[keep], j[keep], np.asarray(target_nodes, bool))
    return drop_small(lab, min_size)


def seeded_potts(P, cls, valid, n_views, i, j, w, status, cfg, log=None):
    """P6b: ROI alpha-expansion of the four-class Potts energy + explicit unresolved status.

    Args:
        P: [N, 4]; cls: [N] status-based class (-1 unknown); valid: [N] feature valid;
        n_views: [N]; i, j, w, status: object-graph edges.
        cfg: object_segmentation config section.

    Returns:
        (labels [N] int (class id, -1 unresolved), reason [N] int8 (UNRESOLVED_REASONS),
        info dict: ROI size, energies, seed counts, backend).
    """
    from fruit3dgspp.geometry.object_graph import components, hop_dilate
    from fruit3dgspp.reasoning.graph_cut import alpha_expansion, clamp_unary, local_flip_margin
    N, C = P.shape
    keep = status < 2
    ei, ej = i[keep], j[keep]
    W = cfg["lambda"] * w[keep]
    rel = reliability(valid, n_views, cfg["half_views"])
    U = semantic_unaries(P, rel, cfg["p_floor"])
    seed, seed_lab = seeds_from_status(P, cls, n_views, cfg["seed_min_prob"], cfg["seed_min_views"])
    pt = np.nan_to_num(P[:, TARGET])
    roi = hop_dilate(N, ei, ej, (pt >= cfg["roi_min_target_prob"]) | (seed & (seed_lab == TARGET)), cfg["roi_hops"])
    info = {"roi_nodes": int(roi.sum()), "seeds": {str(c): int((seed & (seed_lab == c)).sum()) for c in range(C)},
            "hard_edges_removed": int((~keep).sum())}
    # outside the ROI: the status-based class (unknown stays unknown)
    labels = np.where(roi, -1, cls).astype(np.int64)
    if roi.any():
        loc = np.full(N, -1, np.int64)
        idx = np.nonzero(roi)[0]
        loc[idx] = np.arange(idx.size)
        inner = roi[ei] & roi[ej]
        Ur = U[idx].copy()
        # fixed neighbours: W [l != y_fixed] added to the ROI endpoint's unary
        for a, b in ((ei, ej), (ej, ei)):
            m = roi[a] & ~roi[b] & (cls[b] >= 0)
            if m.any():
                pen = np.zeros((int(m.sum()), C)) + W[m][:, None]
                pen[np.arange(int(m.sum())), cls[b][m]] = 0.0
                np.add.at(Ur, loc[a[m]], pen)
        si, sj, sw = loc[ei[inner]], loc[ej[inner]], W[inner]
        Ur = clamp_unary(Ur, seed[idx], np.maximum(seed_lab[idx], 0), si, sj, sw)
        y, ainfo = alpha_expansion(Ur, si, sj, sw, max_sweeps=cfg["max_sweeps"], log=log)
        labels[idx] = y
        margin = local_flip_margin(y, Ur, si, sj, sw)
        info.update(energies=ainfo["energies"], sweeps=ainfo["sweeps"], converged=ainfo["converged"],
                    backend=ainfo["backend"])
    else:
        margin = np.zeros(0)
    reason = np.zeros(N, np.int8)
    vb = np.asarray(valid, bool)
    # outside the ROI: unknown by status (4); without an own feature (often not even a node of the
    # build-graph surface graph, which holds supported Gaussians only): insufficient support (1)
    reason[~roi & (labels < 0) & vb] = 4
    reason[~roi & (labels < 0) & ~vb] = 1
    # seeded components of each label (non-hard edges, same final label)
    same = keep & (labels[i] == labels[j]) & (labels[i] >= 0)
    comp, _ = components(N, i[same], j[same], labels >= 0)
    seeded = np.zeros(int(comp.max()) + 1 if (comp >= 0).any() else 0, bool)
    hit = seed & (seed_lab == labels) & (comp >= 0)
    seeded[comp[hit]] = True
    in_seeded = (comp >= 0) & seeded[np.maximum(comp, 0)]
    r = roi & ~in_seeded & (labels >= 0)
    reason[r & ~np.asarray(valid, bool)] = 1
    reason[r & np.asarray(valid, bool)] = 2
    if roi.any():
        amb = np.zeros(N, bool)
        amb[np.nonzero(roi)[0]] = margin < cfg["ambiguity_margin"]
        reason[amb & (reason == 0)] = 3
    labels = np.where(reason == 0, labels, UNKNOWN)
    info["unresolved"] = {UNRESOLVED_REASONS[k]: int((reason == k).sum()) for k in UNRESOLVED_REASONS if k}
    info["accepted"] = {str(c): int((labels == c).sum()) for c in range(C)}
    return labels, reason, info
