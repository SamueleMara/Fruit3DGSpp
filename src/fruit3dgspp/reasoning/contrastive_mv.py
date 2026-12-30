"""Object-extract backend "contrastive_mv": multi-view-consistent contrastive clustering of individual fruits.

Spec: Fruit3DGSpp_CODEX_Multiview_Contrastive_Clustering.md. Orchestration only; the pieces live in
  reasoning.instance_pair_evidence  adaptive local graph, lifted candidates, per-view observations (exact
                                    transpose), SAME / DIFFERENT / UNKNOWN pair evidence, pseudo-labels;
  reasoning.signed_affinity         A = sigmoid(b + w_f C - w_d D + w_v U), cross-fitted calibration;
  reasoning.contrastive_partition   cores, competitive growth, signed refinement, baselines' thresholded CC;
  reasoning.contrastive_instances   16-d embedding training (2D InfoNCE) + the optional verified pair term.

Arms (config contrastive_mv, spec section 11): partition_mode radius_cc (E0 with use_cosine false, E1),
adaptive_cc (E2), signed with use_multiview false (E3a), signed + grow false (E3b), signed (E4); train_3d true
(E5) trains a new embedding with the pair term instead of loading `embedding_source`.

Caches (independent of the clustering settings, so arms share them): per-view observations and pair evidence
under <out>/instance_evidence/<obs_id>/, trained embeddings under <out>/instance_embeddings/<emb_id>/.
Only cached, hash-checked SAM proposals are opened; evaluation masks never are.
"""

import hashlib
import json
import os

import numpy as np

# contact_refine keys read by the pair evidence (instance_pair_evidence / interior_evidence)
EVIDENCE_KEYS = ("evidence_mode", "positive_gate_p1", "positive_gate_margin", "interior_rho_scale", "interior_rho_min",
                 "interior_rho_max", "interior_min_mass", "interior_min_fraction", "interior_min_p1",
                 "interior_min_certainty")
# settings the interior signatures depend on (weights + which proposals are weighted)
INTERIOR_KEYS = ("interior_rho_scale", "interior_rho_min", "interior_rho_max", "region_min_known",
                 "region_min_fruit_share", "region_min_quality", "signature_chunk")
MV_VERSION = "3"  # 2: adaptive_cc partition when the signed calibration falls back; 3: prior scope / consistency,
#                    DIFFERENT-driven splits, full-graph constraint verification
PAIRS_VERSION = "1"
EMBEDDING_VERSION = "1"


def _digest(payload):
    """SHA-1 hex digest of a JSON-serialisable payload (sorted keys)."""
    return hashlib.sha1(json.dumps(payload, sort_keys=True, default=str).encode()).hexdigest()


def _sha256(path):
    """sha256 of a file."""
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def embeddings_dir(out, emb_id):
    """<out>/instance_embeddings/<emb_id>."""
    return os.path.join(out, "instance_embeddings", emb_id)


def load_embedding(out, source, semantic_id, region_id, fidx, g_hash, c_hash):
    """Unit embeddings [F, D] float32 of the ROI fruit Gaussians from a finished contrastive extraction
    (obj_contrastive_*) or a contrastive_mv training artifact (emb_*), after provenance checks -> (E, record).

    Refused when the artifact was made on another semantic field, proposal cache, geometry or cameras, when its
    Gaussian ids are not exactly the ROI (same order), or when a vector is not finite / zero.
    """
    from fruit3dgspp.io import read_json
    from fruit3dgspp.object_extraction import objects_dir
    if source.startswith("obj_"):
        d = objects_dir(out, source)
        rec = read_json(os.path.join(d, "objects.json"))
        if rec.get("backend") not in ("contrastive", "contrastive_mv"):
            raise ValueError("embedding_source {} is a {} extraction, not a contrastive one".format(
                source, rec.get("backend")))
        made = {"semantic_id": rec["semantic_id"], "geometry_hash": rec["geometry_hash"],
                "camera_hash": rec["camera_hash"], "region_id": (rec.get("segmentation") or {}).get("region_id")}
        path = os.path.join(d, "contrastive_features.npz")
    elif source.startswith("emb_"):
        d = embeddings_dir(out, source)
        made = read_json(os.path.join(d, "embedding.json"))
        path = os.path.join(d, "contrastive_embeddings.npz")
    else:
        raise ValueError("contrastive_mv.embedding_source must name an obj_contrastive_* or emb_* artifact, got {!r}"
                         .format(source))
    want = {"semantic_id": semantic_id, "geometry_hash": g_hash, "camera_hash": c_hash, "region_id": region_id}
    bad = [k for k, v in want.items() if made.get(k) != v]
    if bad:
        raise ValueError("embedding_source {} was made with other {}: {}".format(
            source, ", ".join(bad), {k: (made.get(k), want[k]) for k in bad}))
    with np.load(path) as z:
        gid, F = z["gaussian_id"].astype(np.int64), z["features"].astype(np.float32)
    if len(np.unique(gid)) != len(gid) or not np.array_equal(gid, np.asarray(fidx, np.int64)):
        raise ValueError("embedding_source {}: its Gaussian ids are not the ROI fruit Gaussians of {} ({} vs {})"
                         .format(source, semantic_id, len(gid), len(fidx)))
    nrm = np.linalg.norm(F, axis=1)
    if not np.all(np.isfinite(F)) or np.any(nrm <= 0):
        raise ValueError("embedding_source {}: non-finite or zero vectors".format(source))
    return F / nrm[:, None], {"source": source, "path": os.path.abspath(path), "sha256": _sha256(path),
                              "dim": int(F.shape[1]), "rows": int(len(F)), "made_with": made}


def effective_rank(E):
    """exp(entropy of the normalised singular values) of the centred rows (embedding collapse diagnostic)."""
    X = np.asarray(E, np.float64)
    if len(X) < 2:
        return 0.0
    s = np.linalg.svd(X - X.mean(0), compute_uv=False)
    p = s / max(s.sum(), 1e-12)
    p = p[p > 0]
    return float(np.exp(-(p * np.log(p)).sum()))


def dominant_reliable(view, ev, n):
    """[n] bool: nodes holding >= dominant_region_min of their mass in one positively reliable proposal."""
    from fruit3dgspp.reasoning.instance_pair_evidence import _csr, region_reliability
    Q = _csr(view, n)
    out = np.zeros(n, bool)
    rows = np.diff(Q.indptr) > 0
    if not rows.any():
        return out
    rel = region_reliability(view, ev)[0]
    am = np.asarray(Q.argmax(axis=1)).ravel()
    mx = np.asarray(Q.max(axis=1).todense()).ravel()
    out[rows] = (mx[rows] >= ev["dominant_region_min"]) & rel[am[rows]]
    return out


def build_pairs(points, views, mv, log=print, interiors=None):
    """Local graph + optional lifted edges + aggregated evidence -> dict of edge arrays and info (section 4-5).
    interiors: per-view interior signatures (contrastive_mv.evidence_mode interior)."""
    from fruit3dgspp.reasoning import instance_pair_evidence as PE
    n = len(points)
    g = PE.adaptive_graph(points, mv["spacing_k"], mv["graph_k"], mv["max_local_distance"], mv["mutual_graph"])
    ei, ej, d = g["i"], g["j"], g["d"]
    types = np.zeros(len(ei), np.int8)
    linfo = {"enabled": bool(mv["lifted_edges"])}
    if mv["lifted_edges"] and views is not None:
        li, lj, ld = PE.lifted_candidates(points, g["h"], ei, ej, mv["lifted_search_k"], mv["max_lifted_distance"])
        co = np.zeros(len(li), np.int64)
        for v in views:
            dom = dominant_reliable(v, mv, n)
            co += dom[li] & dom[lj]
        keep = PE.select_lifted(li, lj, ld, co, mv["max_lifted_per_node"])
        linfo.update(candidates=int(len(li)), co_observed=int((co > 0).sum()), kept=int(keep.sum()))
        ei, ej = np.concatenate([ei, li[keep]]), np.concatenate([ej, lj[keep]])
        d = np.concatenate([d, ld[keep]])
        types = np.concatenate([types, np.ones(int(keep.sum()), np.int8)])
    o = np.lexsort((ej, ei))
    ei, ej, d, types = ei[o], ej[o], d[o], types[o]
    res = {"i": ei, "j": ej, "d": d, "type": types, "h": g["h"], "info": {"graph": g["info"], "lifted": linfo}}
    if views is not None:
        res["evidence"] = PE.edge_evidence(views, ei, ej, points, mv, n, log=log, interiors=interiors)
    log("[contrastive-mv] graph: {} nodes, {} local edges (degree median {}), {} lifted".format(
        n, int((types == 0).sum()), g["info"].get("degree_median"), int((types == 1).sum())))
    return res


_EVID_KEYS = ("S_pos", "S_neg", "pos_bins", "neg_bins", "views", "max_pos_bin")


def save_pairs(path, pairs):
    """Write a build_pairs result (graph + evidence arrays) to one npz (atomic replace)."""
    arr = {k: pairs[k] for k in ("i", "j", "d", "type", "h")}
    ev = pairs.get("evidence")
    if ev is not None:
        for s in ("all", "A", "B"):
            for k in _EVID_KEYS:
                arr["{}_{}".format(k, s)] = ev["{}_{}".format(k, s)]
        for k in ("observed_views", "discounted_parent_views", "ambiguous_views", "block"):
            if k in ev:
                arr[k] = ev[k]
        arr["n_bins"] = np.int64(ev["n_bins"])
    arr["info"] = np.array(json.dumps(pairs["info"], default=str))
    tmp = path + ".tmp.npz"
    np.savez(tmp, **arr)
    os.replace(tmp, path)


def load_pairs(path):
    """Inverse of save_pairs."""
    with np.load(path) as z:
        f = {k: z[k] for k in z.files}
    res = {k: f[k] for k in ("i", "j", "d", "type", "h")}
    res["info"] = json.loads(str(f["info"]))
    if "S_pos_all" in f:
        ev = {k: f[k] for k in f if k not in res and k != "info"}
        ev["n_bins"] = int(ev["n_bins"])
        res["evidence"] = ev
    return res


def adaptive_cc(n, ei, ej, etype, C, mv, cc, hard=None):
    """Arm E2: connected components of the local adaptive graph over edges with cosine >= min_cos (when
    use_cosine) -> (fruit-local instance [n], reason [n] int8 (1 below min_object_gaussians), partition info).

    hard [E] bool (optional): hard cannot-links over the same edge list (local or lifted). With any, the
    components are built by the hard-constrained union-find (contrastive_partition.constrained_components,
    cosine priority) so no hard link ends inside an instance; without any the result is the plain E2 rule exactly.
    """
    from fruit3dgspp.reasoning import contrastive_partition as CP
    keep = etype == 0
    if mv["use_cosine"]:
        keep &= C >= cc["min_cos"]
    h = np.zeros(len(ei), bool) if hard is None else np.asarray(hard, bool)
    loc_inst, hinfo = CP.constrained_components(n, ei, ej, keep, ei[h], ej[h], C, mv["min_object_gaussians"])
    reason = np.where(loc_inst < 0, 1, 0).astype(np.int8)
    return loc_inst, reason, {"mode": "adaptive_cc", "edges_kept": int(keep.sum()), "min_cos": cc["min_cos"],
                              "hard_constraints": hinfo}


def pair_supervision(ei, ej, fidx, lab, R, U, mv):
    """Verified pair supervision (section 5.4 / 6.1) in global Gaussian ids -> (dict pos_i / pos_j / pos_w /
    neg_i / neg_j / neg_w as numpy, held-out mask over the labelled edges, record).

    Weight = reliability R_mv x |U_mv| (evidence strength, never the embeddings). At most max_pairs_per_node pairs
    per node (seeded); a deterministic 10 % of the labelled pairs (hash of the node pair) is held out from
    training and used to score the trained embedding.
    """
    rng = np.random.default_rng(int(mv["seed"]))
    e = np.nonzero(lab != 0)[0]
    held = ((ei[e] * np.int64(1000003) + ej[e]) % 10) == 0
    tr = e[~held]
    from fruit3dgspp.reasoning.signed_affinity import _cap_per_node
    tr = tr[_cap_per_node(ei[tr], ej[tr], int(mv["max_pairs_per_node"]), rng)]
    w = R * np.abs(U)
    pos, neg = tr[lab[tr] == 1], tr[lab[tr] == -1]
    out = {"pos_i": fidx[ei[pos]], "pos_j": fidx[ej[pos]], "pos_w": w[pos], "neg_i": fidx[ei[neg]],
           "neg_j": fidx[ej[neg]], "neg_w": w[neg]}
    rec = {"labelled_edges": int(len(e)), "held_out": int(held.sum()), "train_positive": int(len(pos)),
           "train_negative": int(len(neg)),
           "train_positive_anchors": int(len(np.unique(np.concatenate([ei[pos], ej[pos]])))) if len(pos) else 0,
           "train_negative_anchors": int(len(np.unique(np.concatenate([ei[neg], ej[neg]])))) if len(neg) else 0,
           "weight": "R_mv x |U_mv| (evidence, not embeddings)"}
    return out, e[held], rec


def train_mv_embedding(cams, gaussians, pipe, rdir, man, sem, means, fidx, sup, cfg, log=print, anchor_sup=None,
                       reliability=None):
    """2D InfoNCE + lambda_mv x verified pair loss (spec 6.1) -> (E [F, D] unit float32, training record).

    anchor_sup (optional, contact refinement 6.4 / arm R7): verified anchor pairs (Gaussian ids, keys pos_i ...
    neg_w) given half of each pair draw; reliability (optional, 6.3 / arm R8): dict views / ev for the
    boundary-aware 2D pair selection. Both None: the training is exactly the B5 / E5 one."""
    import torch
    from fruit3dgspp.reasoning import contrastive_instances as CI
    mv, cc = cfg["contrastive_mv"], cfg["contrastive_instances"]
    cls, valid = sem["class"].astype(np.int64), sem["valid"].astype(bool)
    rel = None
    if reliability is not None:
        pools, _, rel = CI.label_pools(cams, gaussians, pipe, rdir, man, cls, valid, cc, reliability=reliability)
    else:
        pools, _ = CI.label_pools(cams, gaussians, pipe, rdir, man, cls, valid, cc)
    knn = CI.fruit_knn(means, fidx, int(cc["knn"]))

    def t(a, dt):
        """CUDA tensor of a numpy array."""
        return torch.as_tensor(np.asarray(a), dtype=dt, device="cuda")
    n_pos = len(sup["pos_i"]) + (len(anchor_sup["pos_i"]) if anchor_sup is not None else 0)
    n_neg = len(sup["neg_i"]) + (len(anchor_sup["neg_i"]) if anchor_sup is not None else 0)
    pt = None
    if n_pos and n_neg and mv["lambda_mv"] > 0:
        pt = {"pos_i": t(sup["pos_i"], torch.long), "pos_j": t(sup["pos_j"], torch.long),
              "pos_w": t(sup["pos_w"], torch.float32), "neg_i": t(sup["neg_i"], torch.long),
              "neg_j": t(sup["neg_j"], torch.long), "neg_w": t(sup["neg_w"], torch.float32),
              "margin": mv["negative_margin"], "max_pairs": mv["max_pairs_per_step"], "lam": mv["lambda_mv"],
              "warmup": mv["mv_warmup"], "ramp": mv["mv_ramp"]}
        if anchor_sup is not None:
            for key in ("pos", "neg"):
                pt[key + "_anchor"] = {"i": t(anchor_sup[key + "_i"], torch.long),
                                       "j": t(anchor_sup[key + "_j"], torch.long),
                                       "w": t(anchor_sup[key + "_w"], torch.float32)}
    else:
        log("[contrastive-mv] verified pair term OFF: needs SAME and DIFFERENT training pairs and lambda_mv > 0 "
            "({} positive, {} negative, lambda_mv {}); training the 2D InfoNCE embedding only".format(
                n_pos, n_neg, mv["lambda_mv"]))
    E, trec = CI.train_features(cams, gaussians, pipe, pools, fidx, knn, cc, log=log, pair_term=pt,
                                reliability=rel)
    trec["pair_term_active"] = pt is not None
    trec["anchor_pairs"] = None if anchor_sup is None else {"positive": int(len(anchor_sup["pos_i"])),
                                                            "negative": int(len(anchor_sup["neg_i"]))}
    if rel is not None:
        w = np.concatenate([r[0] for r in rel]) if rel else np.zeros(0)
        trec["boundary_2d"] = {"pooled_pixels": int(len(w)), "reliable_share": float((w > 0).mean()) if len(w)
                               else None, "mean_weight": float(w.mean()) if len(w) else None,
                               "fragment_pair_keys": int(sum(len(r[1]) for r in rel))}
    return E[fidx].astype(np.float32), trec


# version of the 2D pixel reliability rule (contrastive_instances.pixel_reliability): 2 = interior weight of any
# proposal of adequate SAM quality (1 weighted reliable fruit proposals only, dropping every other pixel)
PIXEL_RELIABILITY_RULE = 2
# contact_refine keys that change the trained embedding (anchors, relations and the two training options); the
# refinement settings (enabled, cost_mode, verification) never retrain it
EMBED_CONTACT_KEYS = ("embedding_anchor_pairs", "embedding_boundary_2d", "anchor_min_node_views",
                      "anchor_edge_min_bins", "anchor_min_gaussians", "anchor_min_cosine", "anchor_min_view_mass",
                      "anchor_min_interior", "anchor_min_p1", "relation_min_bins", "relation_max_same_share",
                      "relation_parent_drop_bins", "relation_parent_drop_max_cosine", "relation_hard_min_bins",
                      "lifted_partners", "max_pairs_per_object")


def embedding_artifact(out, cfg, srec, cams, gaussians, pipe, sem, means, pe, ev_arrays, g_hash, c_hash,
                       log=print):
    """Train (or reuse) the multi-view instance embedding -> (E [F, D], record, emb_id): the independent
    train-instance-field stage and the train_3d route of backend contrastive_mv write the same artifact
    <out>/instance_embeddings/emb_<id>/ (contrastive_embeddings.npz + embedding.json, hash-checked on load).

    pe: prepare_evidence output; ev_arrays: dict lab, hard, R_mv, U_mv of the all-view pair evidence. The id
    digests the pair cache, the observations, contrastive_instances and the training keys; with the contact
    options (contact_refine.embedding_anchor_pairs / embedding_boundary_2d) also their settings, the anchor
    embedding file and the interior cache. Without them the id and the training are exactly B5 / E5."""
    from fruit3dgspp.io import write_json
    from fruit3dgspp.reasoning import signed_affinity as SA
    mv, cc, cr = cfg["contrastive_mv"], cfg["contrastive_instances"], cfg["contact_refine"]
    fidx, pairs = pe["fidx"], pe["pairs"]
    ei, ej, etype = pairs["i"], pairs["j"], pairs["type"]
    lab, hard, R_mv, U_mv = (ev_arrays[k] for k in ("lab", "hard", "R_mv", "U_mv"))
    sup, held, srec_sup = pair_supervision(ei, ej, fidx, lab, R_mv, U_mv, mv)
    tkeys = {k: mv[k] for k in ("lambda_mv", "negative_margin", "mv_warmup", "mv_ramp", "max_pairs_per_step",
                                "max_pairs_per_node", "positive_share", "negative_share", "min_evidence_bins",
                                "min_informative_mass", "evidence_alpha", "evidence_kappa", "seed")}
    emb_payload = {"embedding_version": EMBEDDING_VERSION, "pairs": pe["pdig"], "obs": pe["obs_dig"],
                   "contrastive_instances": dict(cc), "train": tkeys}
    use_anchor, use_2d = bool(cr["embedding_anchor_pairs"]), bool(cr["embedding_boundary_2d"])
    if use_anchor or use_2d:
        from fruit3dgspp.reasoning import contact_refinement as CR
        emb_payload["contact"] = {"contact_version": CR.CONTACT_VERSION, "anchor_pairs": use_anchor,
                                  "boundary_2d": use_2d, "settings": {k: cr[k] for k in EMBED_CONTACT_KEYS},
                                  "evidence": {k: pe["ev"][k] for k in EVIDENCE_KEYS + INTERIOR_KEYS},
                                  "interior": (pe["interior_record"] or {}).get("digest"),
                                  "anchor_embedding": mv["embedding_source"] if use_anchor else None,
                                  "calibration": {k: mv[k] for k in ("core_min_positive_fraction",
                                                                      "calibration_blocks", "embedding_min_support",
                                                                      "use_cosine", "use_spatial", "use_multiview",
                                                                      "calibrate", "calibration_min_examples",
                                                                      "calibration_min_anchors",
                                                                      "calibration_max_examples_per_node")}}
        if use_2d:                               # rule 1 (the first R8 run) had no key
            emb_payload["contact"]["reliability_rule"] = PIXEL_RELIABILITY_RULE
    emb_id = "emb_" + _digest(emb_payload)[:10]
    edir = embeddings_dir(out, emb_id)
    epath = os.path.join(edir, "contrastive_embeddings.npz")
    if os.path.isfile(epath) and os.path.isfile(os.path.join(edir, "embedding.json")):
        E, erec = load_embedding(out, emb_id, srec["semantic_id"], pe["region_id"], fidx, g_hash, c_hash)
        log("[contrastive-mv] trained embedding reused: {}".format(emb_id))
        return E, erec, emb_id
    anchor_sup, arec = None, None
    if use_anchor:
        from fruit3dgspp.reasoning import contact_refinement as CR
        if not mv["embedding_source"]:
            raise ValueError("contact_refine.embedding_anchor_pairs needs contrastive_mv.embedding_source: the "
                             "embedding that shapes the anchor microcores")
        E0, e0rec = load_embedding(out, mv["embedding_source"], srec["semantic_id"], pe["region_id"], fidx, g_hash,
                                   c_hash)
        C0 = _cos(E0, ei, ej)
        zsum = support_sum(pe["views"], len(fidx))
        coef, crec, _, _, _ = base_calibration(len(fidx), ei, ej, pe["pts"], C0, pairs["d"], pairs["evidence"],
                                               zsum, mv, log=log)
        if crec.get("status") != "FITTED":
            log("[contact] anchor pairs OFF: calibration of the anchor embedding is {}".format(crec.get("status")))
            arec = {"skipped": "calibration {}".format(crec.get("status"))}
        else:
            centers = np.stack([np.asarray(v["center"], np.float64) for v in pe["views"]])
            loc, arec = CR.anchor_training_pairs(ei, ej, etype, C0, pairs["d"], U_mv, R_mv, hard, coef, E0,
                                                 pe["pts"], pe["views"], pe["interiors"], centers, pe["ev"], cr)
            anchor_sup = {k: (fidx[v] if k[-2:] in ("_i", "_j") else v) for k, v in loc.items()}
            arec["anchor_embedding"] = e0rec
            log("[contact] anchor training pairs (discovery block): {}".format(
                {k: v for k, v in arec.items() if k != "anchor_embedding"}))
    reliability = {"views": pe["views"], "ev": pe["ev"]} if use_2d else None
    E, trec = train_mv_embedding(cams, gaussians, pipe, pe["rdir"], pe["man"], sem, means, fidx, sup, cfg, log=log,
                                 anchor_sup=anchor_sup, reliability=reliability)
    os.makedirs(edir, exist_ok=True)
    tmp = epath + ".tmp.npz"
    np.savez(tmp, gaussian_id=fidx, features=E)
    os.replace(tmp, epath)
    ho = {"held_out_pairs": int(len(held)),
          "held_out_cosine_auc": SA.auc(_cos(E, ei[held], ej[held]), lab[held] == 1) if len(held) else None,
          "effective_rank": effective_rank(E),
          "note": "held-out hashed edges of the same views: diagnostic agreement, not an independent view test"}
    write_json(os.path.join(edir, "embedding.json"), dict(
        semantic_id=srec["semantic_id"], geometry_hash=g_hash, camera_hash=c_hash, region_id=pe["region_id"],
        emb_id=emb_id, identity=emb_payload, training=trec, supervision=srec_sup, anchor_supervision=arec,
        training_views=[c.image_name for c in cams], pair_evidence_file=os.path.abspath(pe["ppath"]),
        diagnostics=ho))
    E, erec = load_embedding(out, emb_id, srec["semantic_id"], pe["region_id"], fidx, g_hash, c_hash)
    return E, erec, emb_id


def _cos(E, i, j):
    """Row-wise cosine of unit embeddings."""
    return (E[i] * E[j]).sum(1)


def base_calibration(n, ei, ej, pts, C, D, evd, zsum, mv, log=print):
    """Cross-fitted calibration of the balanced affinity (signed_affinity.calibrate on the two evidence blocks)
    -> (coef, calibration record, unsupported [n] bool, both [E] bool, embedding-support record).

    A weakly rendered Gaussian keeps a near-random (untrained) embedding, so its cosine is UNKNOWN, not low: such
    nodes (zsum < embedding_min_support) are kept out of the calibration (and, in signed_route, out of the cores,
    growth and refinement; they are only attached afterwards)."""
    from fruit3dgspp.reasoning import instance_pair_evidence as PE
    from fruit3dgspp.reasoning import signed_affinity as SA
    enabled = (bool(mv["use_cosine"]), bool(mv["use_spatial"]), bool(mv["use_multiview"]))
    unsup = zsum < float(mv["embedding_min_support"])
    both = ~unsup[ei] & ~unsup[ej]
    srec = {"min_support": mv["embedding_min_support"], "unsupported_nodes": int(unsup.sum()),
            "edges_between_supported": int(both.sum()), "support_median": float(np.median(zsum)) if n else None}
    lab_A, _, _ = PE.pseudo_labels(evd, "A", mv)
    lab_B, _, _ = PE.pseudo_labels(evd, "B", mv)
    R_A = PE.signed_evidence(evd["S_pos_A"], evd["S_neg_A"], mv["evidence_alpha"], mv["evidence_kappa"])[1]
    R_B = PE.signed_evidence(evd["S_pos_B"], evd["S_neg_B"], mv["evidence_alpha"], mv["evidence_kappa"])[1]
    coef, crec = SA.calibrate(ei, ej, pts, C, D, evd, ((np.where(both, lab_A, 0), R_A),
                                                        (np.where(both, lab_B, 0), R_B)), mv, enabled, log=log)
    return coef, crec, unsup, both, srec


def support_sum(views, n):
    """[n] total rendering weight of each ROI node over the cached views (embedding support)."""
    zsum = np.zeros(n)
    for v in views:
        np.add.at(zsum, v["z_idx"], v["z"].astype(np.float64))
    return zsum


def signed_route(n, ei, ej, etype, pts, C, D, E, evd, lab, hard, U_mv, R_mv, zsum, mv, cc, log=print):
    """Signed partition of the ROI graph from its pair evidence (partition_mode signed, arms E3 / E4 / E5):
    cross-fitted calibration, signed costs under the edge prior, then the signed partition (or the declared
    fallback partition when the calibration falls back).

    Args: n ROI nodes; ei, ej, etype [E] edges (0 local, 1 lifted); pts [n, 3]; C, D [E] cosine and scale-free
    distance; E [n, d] unit embeddings; evd pair-evidence dict and lab, hard its all-view pseudo-labels;
    U_mv, R_mv [E] signed evidence and reliability; zsum [n] summed rendering weight over the views (embedding
    support); mv, cc the contrastive_mv / contrastive_instances sections.
    Returns dict instance [n] (-1 unresolved), reason [n], extra (partition.npz arrays), A, c, U_use, hard_use
    [E] and info (embedding_support, cost_prior, calibration, coefficients, partition).
    """
    from fruit3dgspp.reasoning import contrastive_partition as CP
    from fruit3dgspp.reasoning import signed_affinity as SA
    info = {}
    enabled = (bool(mv["use_cosine"]), bool(mv["use_spatial"]), bool(mv["use_multiview"]))
    U_use = U_mv if enabled[2] else np.zeros(len(ei))
    coef, crec, unsup, both, info["embedding_support"] = base_calibration(n, ei, ej, pts, C, D, evd, zsum, mv,
                                                                         log=log)
    A = SA.affinity(C, D, U_use, coef)
    c = SA.signed_cost(A)
    # reliable repulsive edges: a DIFFERENT pseudo-label of the all-view evidence (hard links included)
    rep_use = (lab == -1) & enabled[2]
    exempt = rep_use if mv["cost_prior_scope"] == "non_repulsive" else None
    c, shift, info["cost_prior"], msg = SA.apply_cost_prior(c, A[both & (etype == 0)], mv["cost_prior"],
                                                            crec.get("status"), exempt=exempt)
    if msg:
        log("[contrastive-mv] " + msg)
    if mv["prior_consistency"] == "all_stages":
        # one model everywhere: thresholds on A and the growth score read the shifted posterior too
        A_part, shift_part = 1.0 / (1.0 + np.exp(-np.clip(c, -60, 60))), shift
    else:
        A_part, shift_part = A, np.zeros(len(c))
    info["cost_prior"]["consistency"] = mv["prior_consistency"]
    hard_use = hard & enabled[2]
    Rg = R_mv if enabled[2] else np.zeros(len(ei))
    info["calibration"] = crec
    info["coefficients"] = coef
    if crec.get("status") == "FALLBACK" and mv["fallback_partition"] == "adaptive_cc":
        # without DIFFERENT pseudo-labels the signed costs rest on the uncalibrated bootstrap coefficients,
        # which cut fruits apart (lemons dev, synthetic fixture): partition with the E2 rule on the same graph
        # FALLBACK can happen with some DIFFERENT / hard evidence (too few examples to fit): the hard links still
        # constrain the components (spec contact refinement 8.1); with none the E2 rule is unchanged
        loc_inst, reason, pinfo = adaptive_cc(n, ei, ej, etype, C, mv, cc, hard=hard_use)
        info["partition"] = dict(pinfo, requested_mode="signed", fallback_reason="calibration FALLBACK: " +
                                 str(crec.get("reason")))
        log("[contrastive-mv] calibration FALLBACK -> partition by adaptive_cc (fallback_partition): {} "
            "objects".format(int(loc_inst.max()) + 1 if (loc_inst >= 0).any() else 0))
        extra = {"embedding_support": zsum.astype(np.float32)}
    else:
        b = both
        g = CP.Graph(n, ei[b], ej[b], c[b], A_part[b], Rg[b], U_use[b], D[b], (etype == 0)[b], hard_use[b],
                     shift=shift_part[b], rep=rep_use[b])
        full = CP.Graph(n, ei, ej, c, A_part, Rg, U_use, D, etype == 0, hard_use, shift=shift_part, rep=rep_use)
        pres = CP.signed_partition(g, E, coef, mv, log=log, unsupported=unsup, full=full)
        loc_inst, reason = pres["instance"], pres["reason"]
        info["partition"] = dict(pres["info"], mode="signed")
        extra = {"core": pres["core"], "grown": pres["grown"], "origin": pres["origin"],
                 "margin": pres["margin"], "embedding_support": zsum.astype(np.float32)}
    return {"instance": loc_inst, "reason": reason, "extra": extra, "A": A, "c": c, "U_use": U_use,
            "hard_use": hard_use, "info": info}


def prepare_evidence(dataset, out, cfg, srec, sem, cams, gaussians, pipe, means, g_hash, c_hash, needs_evidence,
                     needs_interior, log=print):
    """Shared inputs of backend contrastive_mv and the train-instance-field stage: proposals (hash-checked), ROI
    (target-fruit Gaussians of the semantic field), cached per-view observations, interior signatures (when
    needed) and the graph + pair evidence cache. Returns a dict (ev = contrastive_mv + contact evidence keys,
    rdir, man, region_id, cls, valid, fidx, pts, views, files, interiors, interior_record, pairs, obs_dig, obs_id,
    odir, pdig, ppath)."""
    from fruit3dgspp.features import mcm_regions as MR
    from fruit3dgspp.io import write_json
    from fruit3dgspp.reasoning import instance_pair_evidence as PE
    from fruit3dgspp.reasoning import semantic_classes as SC
    mv, cr = cfg["contrastive_mv"], cfg["contact_refine"]
    region_id = cfg["mcm"]["region_id"]
    if not region_id:
        raise ValueError("contrastive_mv / train-instance-field need proposals: --region-id <reg_id> | latest")
    # evidence settings = contrastive_mv + the contact-refinement evidence keys (no key is shared)
    ev = dict(mv)
    ev.update({k: cr[k] for k in EVIDENCE_KEYS})
    rdir, man = MR.load_regions(out, region_id)
    MR.check_regions(man, srec, [c.image_name for c in cams], dataset)
    cls, valid = sem["class"].astype(np.int64), sem["valid"].astype(bool)
    fruit = valid & (cls == SC.TARGET)
    fidx = np.nonzero(fruit)[0].astype(np.int64)
    pts = np.asarray(means, np.float64)[fidx]
    files = []
    views = None
    obs_payload = {"semantic_id": srec["semantic_id"], "semantic_digest": srec["input_digest"],
                   "region_id": region_id, "region_digest": man["input_digest"], "geometry_hash": g_hash,
                   "camera_hash": c_hash, "roi_sha1": hashlib.sha1(fidx.tobytes()).hexdigest(),
                   "evidence_version": PE.EVIDENCE_VERSION, "parent_containment": PE.PARENT_CONTAINMENT,
                   "class_render_min_known": 0.05}
    obs_dig = _digest(obs_payload)
    obs_id = "obs_" + obs_dig[:10]
    odir = PE.observation_dir(out, obs_id)
    if needs_evidence:
        os.makedirs(odir, exist_ok=True)
        write_json(os.path.join(odir, "observation_identity.json"), dict(obs_payload, obs_id=obs_id))
        views, files = PE.compute_observations(cams, gaussians, pipe, rdir, man, fidx, cls, valid, SC.TARGET,
                                               int(mv["signature_chunk"]), odir, obs_dig, log=log)
    interiors, int_dig, irec = None, None, None
    if needs_interior:
        from fruit3dgspp.reasoning import interior_evidence as IE
        int_dig = _digest({"interior_version": IE.INTERIOR_VERSION, "obs": obs_dig,
                           "settings": {k: ev[k] for k in INTERIOR_KEYS}})
        int_id = "int_" + int_dig[:10]
        interiors = IE.compute_interior(cams, gaussians, pipe, rdir, man, fidx, views, ev,
                                        IE.interior_dir(odir, int_id), int_dig, log=log)
        irec = {"int_id": int_id, "path": IE.interior_dir(odir, int_id), "digest": int_dig}
    pkeys = ("spacing_k", "graph_k", "max_local_distance", "mutual_graph", "lifted_edges", "lifted_search_k",
             "max_lifted_per_node", "max_lifted_distance", "observation_min_mass", "observation_min_omega",
             "observation_min_known", "region_min_known", "region_min_fruit_share", "region_min_quality",
             "dominant_region_min", "negative_parent_rule", "negative_parent_scope", "view_bin_degrees",
             "calibration_blocks")
    psettings = {k: mv[k] for k in pkeys}
    if cr["evidence_mode"] != "legacy":      # legacy pair caches keep their digest
        psettings.update({k: ev[k] for k in EVIDENCE_KEYS})
        psettings["interior"] = int_dig if cr["evidence_mode"] == "interior" else None
    pdig = _digest({"pairs_version": PAIRS_VERSION, "obs": obs_dig if needs_evidence else None,
                    "settings": psettings})
    ppath = os.path.join(odir, "pairs_{}.npz".format(pdig[:10]))
    if needs_evidence and os.path.isfile(ppath):
        pairs = load_pairs(ppath)
        log("[contrastive-mv] graph + pair evidence reused: {}".format(ppath))
    else:
        pairs = build_pairs(pts, views, ev, log=log,
                            interiors=interiors if cr["evidence_mode"] == "interior" else None)
        if needs_evidence:
            save_pairs(ppath, pairs)
    return {"ev": ev, "rdir": rdir, "man": man, "region_id": region_id, "cls": cls, "valid": valid, "fidx": fidx,
            "pts": pts, "views": views, "files": files, "interiors": interiors, "interior_record": irec,
            "pairs": pairs, "obs_dig": obs_dig, "obs_id": obs_id, "odir": odir, "pdig": pdig, "ppath": ppath}


def extract_contrastive_mv_instances(dataset, out, cfg, srec, sem, cams, gaussians, pipe, means, g_hash, c_hash,
                                     log=print):
    """Backend "contrastive_mv" of object-extract -> dict instance [N], semantic_class [N] (unchanged), reason
    [N] (contrastive_partition.REASONS), features [F, D], fruit_idx [F], info, files, arrays (npz payloads)."""
    from fruit3dgspp.reasoning import contrastive_partition as CP
    from fruit3dgspp.reasoning import instance_pair_evidence as PE
    from fruit3dgspp.reasoning import signed_affinity as SA
    mv, cc, cr = cfg["contrastive_mv"], cfg["contrastive_instances"], cfg["contact_refine"]
    region_id = cfg["mcm"]["region_id"]
    if not region_id:
        raise ValueError("object-extract with backend contrastive_mv needs proposals: --region-id <reg_id> | latest")
    needs_interior = cr["evidence_mode"] == "interior" or cr["enabled"]
    needs_evidence = mv["partition_mode"] == "signed" or mv["train_3d"] or needs_interior
    pe = prepare_evidence(dataset, out, cfg, srec, sem, cams, gaussians, pipe, means, g_hash, c_hash,
                          needs_evidence, needs_interior, log=log)
    ev, rdir, man, cls, fidx, pts, views, interiors = (pe[k] for k in ("ev", "rdir", "man", "cls", "fidx", "pts",
                                                                       "views", "interiors"))
    files, pairs, obs_dig, obs_id, pdig, ppath = (pe[k] for k in ("files", "pairs", "obs_dig", "obs_id", "pdig",
                                                                  "ppath"))
    N, n = len(cls), len(fidx)
    info = {"version": MV_VERSION, "arm": {k: mv[k] for k in ("partition_mode", "grow", "use_cosine", "use_spatial",
                                                              "use_multiview", "lifted_edges", "train_3d")},
            "region_id": region_id, "roi_fruit_gaussians": n}
    if pe["interior_record"]:
        info["interior"] = pe["interior_record"]
    arrays = {}
    ei, ej, D, etype = pairs["i"], pairs["j"], pairs["d"], pairs["type"]
    info["graph"] = pairs["info"]
    if needs_evidence:
        info["pair_evidence_file"] = {"path": os.path.abspath(ppath), "sha256": _sha256(ppath), "obs_id": obs_id}
    evd = pairs.get("evidence")
    lab = hard = reason_e = None
    A_mv = R_mv = U_mv = conflict = np.zeros(len(ei))
    if evd is not None:
        A_mv, R_mv, U_mv, conflict = PE.signed_evidence(evd["S_pos_all"], evd["S_neg_all"], mv["evidence_alpha"],
                                                        mv["evidence_kappa"])
        lab, hard, reason_e = PE.pseudo_labels(evd, "all", mv)
        info["evidence"] = PE.evidence_summary(evd, lab, hard, reason_e, etype)
        log("[contrastive-mv] pair evidence: {}".format({k: v for k, v in info["evidence"].items()
                                                          if k not in ("local", "lifted")}))
    # --- embeddings: verified saved artifact (E1-E4) or a new training with the pair term (E5)
    if mv["train_3d"]:
        E, erec, _ = embedding_artifact(out, cfg, srec, cams, gaussians, pipe, sem, means, pe,
                                        {"lab": lab, "hard": hard, "R_mv": R_mv, "U_mv": U_mv}, g_hash, c_hash,
                                        log=log)
        info["embedding"] = erec
    else:
        if not mv["embedding_source"]:
            raise ValueError("contrastive_mv.embedding_source is required unless train_3d is true (the saved "
                             "obj_contrastive_* features of the same semantic field and proposals)")
        E, erec = load_embedding(out, mv["embedding_source"], srec["semantic_id"], region_id, fidx, g_hash, c_hash)
        info["embedding"] = erec
    info["embedding"]["effective_rank"] = effective_rank(E)
    C = _cos(E, ei, ej)
    # --- partition
    mode = mv["partition_mode"]
    extra = {}
    if mode == "radius_cc":
        from fruit3dgspp.reasoning.contrastive_instances import cluster_instances
        Efull = np.zeros((N, E.shape[1]), np.float32)
        Efull[fidx] = E
        fruit = np.zeros(N, bool)
        fruit[fidx] = True
        inst, cinfo = cluster_instances(means, fruit, Efull, cc["radius_nn_multiple"],
                                        cc["min_cos"] if mv["use_cosine"] else -np.inf, mv["min_object_gaussians"])
        loc_inst = inst[fidx]
        reason = np.where(loc_inst < 0, 1, 0).astype(np.int8)
        info["partition"] = {"mode": mode, "clustering": cinfo}
    elif mode == "adaptive_cc":
        loc_inst, reason, info["partition"] = adaptive_cc(n, ei, ej, etype, C, mv, cc, hard=hard)
    else:
        zsum = support_sum(views, n)             # embedding support (see base_calibration)
        sr = signed_route(n, ei, ej, etype, pts, C, D, E, evd, lab, hard, U_mv, R_mv, zsum, mv, cc, log=log)
        loc_inst, reason, extra = sr["instance"], sr["reason"], sr["extra"]
        for k in ("embedding_support", "cost_prior", "calibration", "coefficients", "partition"):
            info[k] = sr["info"][k]
        A, c, U_use, hard_use, coef = sr["A"], sr["c"], sr["U_use"], sr["hard_use"], sr["info"]["coefficients"]
        arrays["instance_affinity"] = {"i": ei, "j": ej, "type": etype, "cosine": C.astype(np.float32),
                                       "distance": D.astype(np.float32), "A_mv": A_mv.astype(np.float32),
                                       "R_mv": R_mv.astype(np.float32), "U_mv": U_use.astype(np.float32),
                                       "conflict": conflict.astype(np.float32), "affinity": A.astype(np.float32),
                                       "base_cost": SA.signed_cost(A).astype(np.float32),
                                       "signed_cost": c.astype(np.float32), "hard": hard_use,
                                       "pseudo_label": lab, "unknown_reason": reason_e,
                                       "coefficients": np.array(json.dumps(coef))}
        if cr["enabled"]:
            # contact-aware local refinement of the signed partition (anchors, local splits, held-out check)
            from fruit3dgspp.reasoning import contact_refinement as CR
            if sr["info"]["calibration"].get("status") != "FITTED":
                info["contact"] = {"skipped": "calibration {}: no fitted base affinity".format(
                    sr["info"]["calibration"].get("status"))}
                log("[contact] refinement skipped: calibration not fitted")
            else:
                centers = np.stack([np.asarray(v["center"], np.float64) for v in views])
                rend = CR.ViewRenderer(cams, gaussians, pipe, rdir, man, views, fidx, ev)
                cres = CR.refine_contacts(np.asarray(loc_inst, np.int64), ei, ej, etype, C, D, U_use, R_mv, lab,
                                          hard_use, coef, E, pts, views, interiors, centers, rend, ev, cr, log=log)
                coarse = np.asarray(loc_inst, np.int64)
                loc_inst = cres["instance"]
                reason = np.where(cres["split_unresolved"], 9, np.where(cres["small"], 1, reason)).astype(np.int8)
                info["contact"] = cres["info"]
                arrays["contact"] = {"gaussian_id": fidx, "coarse_instance": coarse, "instance": loc_inst,
                                     "anchor": cres["anchor"], "purity": cres["purity"],
                                     "candidate": cres["candidate"], "split_unresolved": cres["split_unresolved"]}
    loc_inst = np.asarray(loc_inst, np.int64)
    # full-graph audit of every route (fail closed): no enforced hard cannot-link may end inside an instance
    h_aud = sr["hard_use"] if mode == "signed" else hard
    info["hard_audit"] = {"hard_links": int(h_aud.sum()) if h_aud is not None else 0,
                          "violations": CP.hard_violations(ei, ej, h_aud, loc_inst) if h_aud is not None else 0}
    if info["hard_audit"]["violations"]:
        raise RuntimeError("contrastive_mv {}: {} hard cannot-links inside final instances".format(
            mode, info["hard_audit"]["violations"]))
    inst = np.full(N, -1, np.int64)
    inst[fidx] = loc_inst
    rN = np.zeros(N, np.int8)
    rN[fidx] = np.where(loc_inst < 0, np.maximum(reason, 1), 0)
    part = {"gaussian_id": fidx, "instance_final": loc_inst, "unresolved_reason": rN[fidx],
            "local_spacing": pairs["h"].astype(np.float32)}
    for k, v in extra.items():
        part[k] = v
    arrays["partition"] = part
    info["objects"] = int(loc_inst.max()) + 1 if (loc_inst >= 0).any() else 0
    info["assigned_fruit_gaussians"] = int((loc_inst >= 0).sum())
    log("[contrastive-mv] {} ({}): {} objects, {} of {} fruit Gaussians assigned".format(
        mode, "grow" if mv["grow"] else "no growth", info["objects"], info["assigned_fruit_gaussians"], n))
    return {"instance": inst, "semantic_class": cls.copy(), "reason": rN, "features": E, "fruit_idx": fidx,
            "info": info, "files": files, "arrays": arrays}
