"""Competitive region growing from reliable instance cores (Stage G4).

For each instance m, a prototype z_m = normalize(mean of valid raw DINO
features of its CORE Gaussians) is fixed before growing (cores are never
changed). Unassigned, growth-eligible Gaussians on the frontier (joined by an
instance-graph edge to an assigned Gaussian) are scored against every
adjacent instance:

    Q(i, m) = lf * cos(f^V_i, z_m) + lg * G(i, C_m) + ll * y_i
    G(i, C_m) = max affinity w_ij over edges to Gaussians j currently in m

(cos term 0 when f^V_i is invalid; y_i the refined relevance). An edge only
counts when w_ij >= min_edge, so strong boundaries (low affinity) and gaps
(no edge) are never crossed. A Gaussian is assigned to its best instance
only when Q_best >= min_score and Q_best - Q_second >= margin (Q_second =
-inf with a single adjacent instance); otherwise it stays unassigned and,
if it had competing instances, is recorded as contested. Updates are
synchronous per iteration (decisions use the state at the start of the
iteration), so the result does not depend on node order. Iterations are
bounded by max_iters.
"""

import numpy as np

from fruit3dgspp.reasoning.instance import PROVENANCE_GROWN, PROVENANCE_NOISE


def instance_prototypes(labels, core, visual, visual_valid):
    """{instance id: unit prototype [D] or None} from core Gaussians with valid features."""
    protos = {}
    for m in np.unique(labels[labels >= 0]):
        sel = (labels == m) & core & visual_valid
        if sel.any():
            v = visual[sel].astype(np.float64).mean(axis=0)
            protos[int(m)] = v / max(np.linalg.norm(v), 1e-12)
        else:
            protos[int(m)] = None
    return protos


def best_two(node, Q):
    """Best and runner-up score per node.

    Args:
        node: [M] node id of each (node, instance) candidate.
        Q: [M] scores (-inf = blocked).

    Returns:
        (best [B] indices into node/Q of each node's best candidate (ties:
        first in (node, -Q) lexicographic order), second [B] runner-up score
        (-inf when none), has_second [B] bool).
    """
    order = np.lexsort((-Q, node))
    node_s = node[order]
    first = np.ones(len(node_s), dtype=bool)
    first[1:] = node_s[1:] != node_s[:-1]
    best_pos = np.nonzero(first)[0]
    second = np.full(len(best_pos), -np.inf)
    nxt = best_pos + 1
    same = np.zeros(len(best_pos), dtype=bool)
    ok = nxt < len(node_s)
    same[ok] = node_s[nxt[ok]] == node_s[best_pos[ok]]
    second[same] = Q[order[nxt[same]]]
    return order[best_pos], second, same


def competitive_growth(labels, provenance, i, j, w, eligible, visual, visual_valid, refined, protos,
                       lf, lg, ll, min_score, margin, max_iters, min_edge):
    """Grow labels into eligible unassigned Gaussians.

    Args:
        labels: [N] int64 instance ids (-1 unassigned); copied, not modified.
        provenance: [N] int8; copied.
        i, j, w: instance-graph edges over (instances | eligible) Gaussians.
        eligible: [N] bool Gaussians that may be grown into.
        visual, visual_valid: raw DINO field.
        refined: [N] refined relevance y (NaN unknown -> 0 in the score).
        protos: from instance_prototypes.

    Returns:
        (labels, provenance, growth_iteration [N] int16 (-1 not grown), info).
    """
    labels = labels.copy()
    provenance = provenance.copy()
    it_of = np.full(len(labels), -1, dtype=np.int16)
    ok_e = w >= min_edge
    a = np.concatenate([i[ok_e], j[ok_e]])
    b = np.concatenate([j[ok_e], i[ok_e]])
    ww = np.concatenate([w[ok_e], w[ok_e]])
    y = np.nan_to_num(np.asarray(refined, dtype=np.float64), nan=0.0)
    contested_total, history = set(), []
    for it in range(int(max_iters)):
        # directed edges from an unassigned eligible node a to an assigned node b
        sel = eligible[a] & (labels[a] < 0) & (labels[b] >= 0)
        if not sel.any():
            break
        na, nb, nw = a[sel], b[sel], ww[sel]
        inst = labels[nb]
        # G(i, m): max affinity per (node, instance)
        key = na.astype(np.int64) * (int(labels.max()) + 2) + inst
        uk, inv = np.unique(key, return_inverse=True)
        G = np.full(len(uk), -np.inf)
        np.maximum.at(G, inv, nw)
        node = uk // (int(labels.max()) + 2)
        m = uk % (int(labels.max()) + 2)
        has_p = np.array([protos.get(int(x)) is not None for x in m], dtype=bool) & visual_valid[node]
        cosv = np.zeros(len(uk))
        if has_p.any():
            P = np.stack([protos[int(x)] for x in m[has_p]])
            cosv[has_p] = np.einsum("nd,nd->n", visual[node[has_p]].astype(np.float64), P)
        Q = lf * cosv + lg * G + ll * y[node]
        best, second, has2 = best_two(node, Q)
        qb = Q[best]
        accept = (qb >= min_score) & (qb - second >= margin)
        contested = has2 & (qb >= min_score) & ~accept
        contested_total.update(node[best[contested]].tolist())
        if not accept.any():
            history.append({"iteration": it, "frontier": int(len(best)), "assigned": 0,
                            "contested": int(contested.sum())})
            break
        nodes_new = node[best[accept]]
        labels[nodes_new] = m[best[accept]]
        provenance[nodes_new] = PROVENANCE_GROWN
        it_of[nodes_new] = it
        history.append({"iteration": it, "frontier": int(len(best)), "assigned": int(accept.sum()),
                        "contested": int(contested.sum())})
    contested_left = np.array(sorted(n for n in contested_total if labels[n] < 0), dtype=np.int64)
    provenance[(provenance != PROVENANCE_GROWN) & eligible & (labels < 0)] = PROVENANCE_NOISE
    info = {"iterations": len(history), "history": history, "grown": int((it_of >= 0).sum()),
            "contested_unassigned": int(contested_left.size), "min_score": min_score, "margin": margin,
            "min_edge": min_edge, "weights": {"feature": lf, "graph": lg, "semantic": ll},
            "stopped_by_max_iters": bool(len(history) == int(max_iters) and history[-1]["assigned"] > 0)}
    return labels, provenance, it_of, info
