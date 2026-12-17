"""Instance stage orchestration on numpy arrays (G1-G5), GPU-free.

run_instances(...) builds the instance graph, runs the configured method,
then the optional contrastive bootstrapping (G5, re-clusters the candidate
fragments) and competitive region growing (G4, extends the final instances
into growth-eligible Gaussians), and returns an InstanceResult. All inputs are explicit
arrays so the same function serves the CLI stage, tests and ablations.
"""

import numpy as np

from fruit3dgspp.contracts import InstanceResult
from fruit3dgspp.reasoning.instance import (PROVENANCE_BOOTSTRAP, PROVENANCE_NOISE, PROVENANCE_NONE, base_provenance,
                                            connected_component_instances, drop_small, hdbscan_instances, renumber)


def load_hybrid_labels(path, means):
    """Per-Gaussian legacy instance ids for arm H (hybrid, mask-trained instances).

    Accepts a .npy [N] array or a legacy clustered PLY (cluster_id field).
    The PLY must hold exactly the checkpoint's Gaussians in the same order
    (its x, y, z must equal the checkpoint means); a filtered legacy PLY is
    refused instead of being matched approximately.
    """
    if path.endswith(".npy"):
        lab = np.load(path).astype(np.int64)
    else:
        from plyfile import PlyData
        v = PlyData.read(path).elements[0].data
        if "cluster_id" not in v.dtype.names:
            raise ValueError("{} has no cluster_id field".format(path))
        xyz = np.stack([v["x"], v["y"], v["z"]], axis=1).astype(np.float64)
        if len(xyz) != len(means) or not np.allclose(xyz, means, atol=1e-6):
            raise ValueError("{} does not hold the checkpoint Gaussians in checkpoint order".format(path))
        lab = np.asarray(v["cluster_id"], dtype=np.int64)
    if len(lab) != len(means):
        raise ValueError("hybrid labels have {} rows, checkpoint has {}".format(len(lab), len(means)))
    return lab


def changed_membership(old, new):
    """[N] bool: Gaussians whose instance membership changed between two
    labelings (label ids may differ): each new instance is matched to the
    old label holding most of its Gaussians; members with another old label,
    or newly (un)assigned Gaussians, changed."""
    old = np.asarray(old)
    new = np.asarray(new)
    changed = (old >= 0) != (new >= 0)
    for m in np.unique(new[new >= 0]):
        sel = new == m
        o = old[sel]
        o = o[o >= 0]
        if o.size == 0:
            continue
        vals, counts = np.unique(o, return_counts=True)
        changed |= sel & (old >= 0) & (old != vals[np.argmax(counts)])
    return changed


def _w_ref(w):
    """Label-free affinity scale: median instance-graph affinity (1 if empty)."""
    return float(np.median(w)) if len(w) else 1.0


def _fragments(ic, n, graph, cand, visual, visual_valid):
    from fruit3dgspp.reasoning.fragments import felzenszwalb_fragments, fragment_stats
    keep = cand[graph["i"]] & cand[graph["j"]]
    gi, gj, gw = graph["i"][keep], graph["j"][keep], graph["w"][keep]
    kappa = graph["kappa"][keep]
    frag = felzenszwalb_fragments(n, gi, gj, gw, cand, ic["fragment_scale"], ic["fragment_min_size"])
    stats = fragment_stats(frag, gi, gj, gw, visual, visual_valid, kappa, ic["core_quantile"])
    return frag, stats, (gi, gj, gw, kappa)


def run_instances(cfg, cand, refined, means, color, sem_edges, inst_edges, visual, visual_valid,
                  oriented_normals, normals_reliable, hybrid_labels=None, log=print):
    """Instance labels for the candidate Gaussians.

    Args:
        cfg: resolved configuration (instances, execution sections).
        cand: [N] bool candidate foreground (refined relevance >= threshold).
        refined: [N] refined relevance (NaN unknown).
        means, color: [N, 3].
        sem_edges: semantic-graph radius_knn_edges dict (connected components baseline).
        inst_edges: instance-graph radius_knn_edges dict (instance k / radius / mutual).
        visual, visual_valid: raw DINO field (or None).
        oriented_normals, normals_reliable: from instance_graph.orient_normals / pca_normals.
        hybrid_labels: [N] legacy instance ids (arm H only).

    Returns:
        InstanceResult.
    """
    from fruit3dgspp.reasoning.instance_graph import instance_affinities
    ic = cfg["instances"]
    N = len(cand)
    method = ic["method"]
    rng = np.random.default_rng(cfg["execution"]["seed"])
    eligible = np.zeros(N, dtype=bool)
    if ic["region_growing"]:
        y = np.asarray(refined, dtype=np.float64)
        eligible = np.isfinite(y) & (y >= ic["growth_candidate_threshold"]) & ~cand
    graph = instance_affinities(inst_edges, cand | eligible, means, visual, visual_valid, color, oriented_normals,
                                normals_reliable, ic["sigma_feature"], ic["sigma_color"], ic["sigma_concavity"],
                                ic["use_concavity"])
    info = {"method": method, "candidates": int(cand.sum()), "instance_graph": graph["diagnostics"]}
    ambiguous, frag, stats, sub, group = [], None, None, None, None

    if method == "connected_components":
        labels = connected_component_instances(N, sem_edges["i"], sem_edges["j"], cand, ic["min_cluster_size"])
    elif method in ("hdbscan_spatial", "hdbscan_joint"):
        joint = method == "hdbscan_joint"
        labels, hinfo = hdbscan_instances(means, sem_edges["spacing"], cand, ic["min_cluster_size"],
                                          visual=visual if joint else None,
                                          visual_valid=visual_valid if joint else None,
                                          feature_dims=ic["joint_feature_dims"] if joint else 0,
                                          feature_weight=ic["joint_feature_weight"])
        info.update(hinfo)
    elif method == "boundary_aware_fragments":
        from fruit3dgspp.reasoning.fragments import merge_fragments
        frag, stats, sub = _fragments(ic, N, graph, cand, visual, visual_valid)
        group, amb_groups, minfo = merge_fragments(stats, ic["merge_threshold"], ic["separate_threshold"],
                                                   ic["sigma_feature"], w_ref=_w_ref(sub[2]))
        raw = np.where(frag >= 0, group[np.maximum(frag, 0)], -1)
        labels = drop_small(raw, ic["min_cluster_size"])
        ambiguous = sorted({int(labels[np.nonzero(raw == g)[0][0]]) for g in amb_groups
                            if labels[np.nonzero(raw == g)[0][0]] >= 0})
        info.update(fragments=int(stats["K"]), merge=minfo)
    elif method == "ncut":
        from fruit3dgspp.reasoning.fragments import ncut_partition
        labels, amb, ninfo = ncut_partition(N, graph["i"], graph["j"], graph["w"], cand, ic["ncut_threshold"],
                                            ic["min_cluster_size"], ic["ncut_max_depth"])
        kept = drop_small(labels, ic["min_cluster_size"])
        ambiguous = sorted({int(kept[np.nonzero(labels == a)[0][0]]) for a in amb
                            if kept[np.nonzero(labels == a)[0][0]] >= 0})
        labels = kept
        info.update(ncut=ninfo)
    elif method == "seeded_microcluster":
        from fruit3dgspp.reasoning.fragments import seeded_microcluster_instances
        frag, stats, sub = _fragments(ic, N, graph, cand, visual, visual_valid)
        labels, minfo = seeded_microcluster_instances(N, graph["i"], graph["j"], graph["w"], cand,
                                                      np.nonzero(stats["core"])[0],
                                                      ic["microcluster_min_samples"], ic["microcluster_iou"],
                                                      ic["min_cluster_size"])
        info.update(fragments=int(stats["K"]), microcluster=minfo, seeds="fragment-core Gaussians (3D)")
    elif method == "hybrid_legacy":
        if hybrid_labels is None:
            raise ValueError("hybrid_legacy needs instances.hybrid_labels")
        labels = drop_small(np.where(cand, hybrid_labels, -1), ic["min_cluster_size"])
        info.update(hybrid="legacy mask-trained instance ids restricted to the mask-free semantic candidates "
                           "(arm H; uses instance masks through the legacy training)")
    else:
        raise ValueError("unknown instance method {!r}".format(method))

    labels = renumber(labels)
    prov = base_provenance(labels, cand)

    if ic["contrastive_bootstrap"]:
        if frag is None or method != "boundary_aware_fragments":
            info["contrastive_bootstrap"] = {"status": "SKIPPED",
                                             "reason": "needs instances.method boundary_aware_fragments"}
        else:
            labels, prov, ambiguous, binfo = bootstrap(cfg, labels, prov, ambiguous, frag, stats, group, info,
                                                       sub, means, color, visual, visual_valid, rng, log)
            info["contrastive_bootstrap"] = binfo
    if ic["region_growing"]:
        from fruit3dgspp.reasoning.region_growing import competitive_growth, instance_prototypes
        core = stats["core"] & (labels >= 0) if stats is not None else labels >= 0
        protos = instance_prototypes(labels, core, visual if visual is not None else np.zeros((N, 1)),
                                     visual_valid if visual_valid is not None else np.zeros(N, bool))
        labels, prov, grown_it, ginfo = competitive_growth(
            labels, prov, graph["i"], graph["j"], graph["w"], eligible,
            visual if visual is not None else np.zeros((N, 1)),
            visual_valid if visual_valid is not None else np.zeros(N, bool), refined, protos,
            ic["growth_weight_feature"], ic["growth_weight_graph"], ic["growth_weight_semantic"],
            ic["growth_min_score"], ic["growth_margin"], ic["growth_max_iters"], min_edge=0.0)
        info["region_growing"] = dict(ginfo, eligible=int(eligible.sum()))

    return InstanceResult(labels=labels, provenance=prov, ambiguous=list(ambiguous), info=info)


def bootstrap(cfg, labels, prov, ambiguous, frag, stats, group, info, sub, means, color, visual, visual_valid,
              rng, log=print):
    """G5 rounds (see fruit3dgspp.reasoning.contrastive). Returns updated
    (labels, provenance, ambiguous, info)."""
    from fruit3dgspp.reasoning.contrastive import (collapsed, embedding_inputs, mine_pairs, sample_training_set,
                                                   train_embeddings)
    from fruit3dgspp.reasoning.fragments import fragment_stats, merge_fragments, separated_fragment_pairs
    ic = cfg["instances"]
    gi, gj, gw, kappa = sub
    rounds = []
    separated = separated_fragment_pairs(info["merge"])
    for r in range(int(ic["bootstrap_rounds"])):
        mined = mine_pairs(frag, group, stats["core"], separated, gi, gj)
        rec = {"round": r, "positive_edges": int(len(mined["positives"])), "negative_fragment_pairs": len(mined["neg_pairs"]),
               "contradictory_pairs_excluded": mined["contradictory"], "anchor_fragments": len(mined["anchor_fragments"])}
        sample = sample_training_set(mined, frag, stats["core"], rng, int(ic["contrastive_pairs"]), 8)
        if sample is None:
            rec["status"] = "SKIPPED_INSUFFICIENT_PAIRS"
            rounds.append(rec)
            break
        nodes = np.nonzero(frag >= 0)[0]
        loc = np.full(len(frag), -1, dtype=np.int64)
        loc[nodes] = np.arange(nodes.size)
        X, xinfo = embedding_inputs(means, color, visual, visual_valid if visual is not None else None, nodes,
                                    seed=cfg["execution"]["seed"])
        a, p, n = sample
        E, hist = train_embeddings(X, loc[a], loc[p], loc[n], ic["contrastive_dim"], ic["contrastive_tau"],
                                   ic["contrastive_steps"], ic["contrastive_lr"], cfg["execution"]["seed"] + r)
        rec.update(inputs=xinfo, training=hist)
        if collapsed(E, rng):
            rec["status"] = "REJECTED"
            rec["reason"] = "embedding collapse"
            rounds.append(rec)
            break
        cos = np.einsum("nd,nd->n", E[loc[gi]], E[loc[gj]])
        w2 = gw * np.exp(-(1.0 - cos) / ic["contrastive_tau"])
        st2 = fragment_stats(frag, gi, gj, w2, visual, visual_valid, kappa, ic["core_quantile"])
        group2, amb2, minfo2 = merge_fragments(st2, ic["merge_threshold"], ic["separate_threshold"],
                                               ic["sigma_feature"], w_ref=_w_ref(w2))
        raw = np.where(frag >= 0, group2[np.maximum(frag, 0)], -1)
        new = renumber(drop_small(raw, ic["min_cluster_size"]))
        violated = sum(1 for a_, b_ in mined["neg_pairs"] if group2[a_] == group2[b_])
        n_old = int(len(np.unique(labels[labels >= 0])))
        n_new = int(len(np.unique(new[new >= 0])))
        rec.update(instances_before=n_old, instances_after=n_new, separated_anchor_pairs_violated=violated,
                   merge_counts=minfo2["counts"])
        reason = None
        if violated:
            reason = "{} separated anchor pairs would be merged".format(violated)
        elif n_new == 0:
            reason = "all candidates would become noise"
        elif n_old >= 2 and n_new == 1:
            reason = "all instances would collapse into one"
        if reason:
            rec.update(status="REJECTED", reason=reason)
            rounds.append(rec)
            break
        changed = changed_membership(labels, new)
        prov = prov.copy()
        prov[changed] = PROVENANCE_BOOTSTRAP
        prov[(new < 0) & (prov != PROVENANCE_NONE)] = PROVENANCE_NOISE
        labels = new
        group = group2
        separated = separated_fragment_pairs(minfo2)
        ambiguous = sorted({int(new[np.nonzero(raw == g)[0][0]]) for g in amb2 if new[np.nonzero(raw == g)[0][0]] >= 0})
        rec.update(status="ACCEPTED", changed_gaussians=int(changed.sum()))
        rounds.append(rec)
        log("[instances] bootstrap round {}: {} -> {} instances".format(r, n_old, n_new))
    return labels, prov, ambiguous, {"rounds": rounds}
