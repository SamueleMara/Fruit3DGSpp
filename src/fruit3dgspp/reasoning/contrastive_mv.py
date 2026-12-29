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


def build_pairs(points, views, mv, log=print):
    """Local graph + optional lifted edges + aggregated evidence -> dict of edge arrays and info (section 4-5)."""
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
        res["evidence"] = PE.edge_evidence(views, ei, ej, points, mv, n, log=log)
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
        for k in ("observed_views", "discounted_parent_views", "block"):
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


def adaptive_cc(n, ei, ej, etype, C, mv, cc):
    """Arm E2: connected components of the local adaptive graph over edges with cosine >= min_cos (when
    use_cosine) -> (fruit-local instance [n], reason [n] int8 (1 below min_object_gaussians), partition info)."""
    from fruit3dgspp.reasoning import contrastive_partition as CP
    keep = etype == 0
    if mv["use_cosine"]:
        keep &= C >= cc["min_cos"]
    loc_inst = CP.threshold_components(n, ei, ej, keep, mv["min_object_gaussians"])
    reason = np.where(loc_inst < 0, 1, 0).astype(np.int8)
    return loc_inst, reason, {"mode": "adaptive_cc", "edges_kept": int(keep.sum()), "min_cos": cc["min_cos"]}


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


def train_mv_embedding(cams, gaussians, pipe, rdir, man, sem, means, fidx, sup, cfg, log=print):
    """2D InfoNCE + lambda_mv x verified pair loss (spec 6.1) -> (E [F, D] unit float32, training record)."""
    import torch
    from fruit3dgspp.reasoning import contrastive_instances as CI
    mv, cc = cfg["contrastive_mv"], cfg["contrastive_instances"]
    cls, valid = sem["class"].astype(np.int64), sem["valid"].astype(bool)
    pools, _ = CI.label_pools(cams, gaussians, pipe, rdir, man, cls, valid, cc)
    knn = CI.fruit_knn(means, fidx, int(cc["knn"]))
    pt = None
    if len(sup["pos_i"]) and len(sup["neg_i"]) and mv["lambda_mv"] > 0:
        def t(a, dt):
            """CUDA tensor of a numpy array."""
            return torch.as_tensor(np.asarray(a), dtype=dt, device="cuda")
        pt = {"pos_i": t(sup["pos_i"], torch.long), "pos_j": t(sup["pos_j"], torch.long),
              "pos_w": t(sup["pos_w"], torch.float32), "neg_i": t(sup["neg_i"], torch.long),
              "neg_j": t(sup["neg_j"], torch.long), "neg_w": t(sup["neg_w"], torch.float32),
              "margin": mv["negative_margin"], "max_pairs": mv["max_pairs_per_step"], "lam": mv["lambda_mv"],
              "warmup": mv["mv_warmup"], "ramp": mv["mv_ramp"]}
    else:
        log("[contrastive-mv] pair term NOT active: {} positive / {} negative training pairs, lambda_mv {}".format(
            len(sup["pos_i"]), len(sup["neg_i"]), mv["lambda_mv"]))
    if pt is None:
        log("[contrastive-mv] verified pair term OFF: needs SAME and DIFFERENT training pairs and lambda_mv > 0 "
            "({} positive, {} negative); training the 2D InfoNCE embedding only".format(len(sup["pos_i"]),
                                                                                       len(sup["neg_i"])))
    E, trec = CI.train_features(cams, gaussians, pipe, pools, fidx, knn, cc, log=log, pair_term=pt)
    trec["pair_term_active"] = pt is not None
    return E[fidx].astype(np.float32), trec


def _cos(E, i, j):
    """Row-wise cosine of unit embeddings."""
    return (E[i] * E[j]).sum(1)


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
    from fruit3dgspp.reasoning import instance_pair_evidence as PE
    from fruit3dgspp.reasoning import signed_affinity as SA
    info = {}
    enabled = (bool(mv["use_cosine"]), bool(mv["use_spatial"]), bool(mv["use_multiview"]))
    U_use = U_mv if enabled[2] else np.zeros(len(ei))
    # a weakly rendered Gaussian keeps a near-random (untrained) embedding, so its cosine is UNKNOWN, not low:
    # such nodes are kept out of the calibration, cores, growth and refinement and only attached afterwards
    unsup = zsum < float(mv["embedding_min_support"])
    both = ~unsup[ei] & ~unsup[ej]
    info["embedding_support"] = {"min_support": mv["embedding_min_support"], "unsupported_nodes": int(unsup.sum()),
                                 "edges_between_supported": int(both.sum()),
                                 "support_median": float(np.median(zsum)) if n else None}
    lab_A, _, _ = PE.pseudo_labels(evd, "A", mv)
    lab_B, _, _ = PE.pseudo_labels(evd, "B", mv)
    R_A = PE.signed_evidence(evd["S_pos_A"], evd["S_neg_A"], mv["evidence_alpha"], mv["evidence_kappa"])[1]
    R_B = PE.signed_evidence(evd["S_pos_B"], evd["S_neg_B"], mv["evidence_alpha"], mv["evidence_kappa"])[1]
    coef, crec = SA.calibrate(ei, ej, pts, C, D, evd, ((np.where(both, lab_A, 0), R_A),
                                                        (np.where(both, lab_B, 0), R_B)), mv, enabled, log=log)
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
        loc_inst, reason, pinfo = adaptive_cc(n, ei, ej, etype, C, mv, cc)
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


def extract_contrastive_mv_instances(dataset, out, cfg, srec, sem, cams, gaussians, pipe, means, g_hash, c_hash,
                                     log=print):
    """Backend "contrastive_mv" of object-extract -> dict instance [N], semantic_class [N] (unchanged), reason
    [N] (contrastive_partition.REASONS), features [F, D], fruit_idx [F], info, files, arrays (npz payloads)."""
    from fruit3dgspp.features import mcm_regions as MR
    from fruit3dgspp.io import write_json
    from fruit3dgspp.reasoning import instance_pair_evidence as PE
    from fruit3dgspp.reasoning import semantic_classes as SC
    from fruit3dgspp.reasoning import signed_affinity as SA
    mv, cc = cfg["contrastive_mv"], cfg["contrastive_instances"]
    region_id = cfg["mcm"]["region_id"]
    if not region_id:
        raise ValueError("object-extract with backend contrastive_mv needs proposals: --region-id <reg_id> | latest")
    rdir, man = MR.load_regions(out, region_id)
    MR.check_regions(man, srec, [c.image_name for c in cams], dataset)
    cls, valid = sem["class"].astype(np.int64), sem["valid"].astype(bool)
    N = len(cls)
    fruit = valid & (cls == SC.TARGET)
    fidx = np.nonzero(fruit)[0].astype(np.int64)
    n = len(fidx)
    pts = np.asarray(means, np.float64)[fidx]
    info = {"version": MV_VERSION, "arm": {k: mv[k] for k in ("partition_mode", "grow", "use_cosine", "use_spatial",
                                                              "use_multiview", "lifted_edges", "train_3d")},
            "region_id": region_id, "roi_fruit_gaussians": n}
    files, arrays = [], {}
    needs_evidence = mv["partition_mode"] == "signed" or mv["train_3d"]
    # --- observations and pair evidence (shared caches; independent of embeddings and clustering settings)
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
    pkeys = ("spacing_k", "graph_k", "max_local_distance", "mutual_graph", "lifted_edges", "lifted_search_k",
             "max_lifted_per_node", "max_lifted_distance", "observation_min_mass", "observation_min_omega",
             "observation_min_known", "region_min_known", "region_min_fruit_share", "region_min_quality",
             "dominant_region_min", "negative_parent_rule", "negative_parent_scope", "view_bin_degrees",
             "calibration_blocks")
    pdig = _digest({"pairs_version": PAIRS_VERSION, "obs": obs_dig if needs_evidence else None,
                    "settings": {k: mv[k] for k in pkeys}})
    ppath = os.path.join(odir, "pairs_{}.npz".format(pdig[:10]))
    if needs_evidence and os.path.isfile(ppath):
        pairs = load_pairs(ppath)
        log("[contrastive-mv] graph + pair evidence reused: {}".format(ppath))
    else:
        pairs = build_pairs(pts, views, mv, log=log)
        if needs_evidence:
            save_pairs(ppath, pairs)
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
        sup, held, srec_sup = pair_supervision(ei, ej, fidx, lab, R_mv, U_mv, mv)
        tkeys = {k: mv[k] for k in ("lambda_mv", "negative_margin", "mv_warmup", "mv_ramp", "max_pairs_per_step",
                                    "max_pairs_per_node", "positive_share", "negative_share", "min_evidence_bins",
                                    "min_informative_mass", "evidence_alpha", "evidence_kappa", "seed")}
        emb_payload = {"embedding_version": EMBEDDING_VERSION, "pairs": pdig, "obs": obs_dig,
                       "contrastive_instances": dict(cc), "train": tkeys}
        emb_id = "emb_" + _digest(emb_payload)[:10]
        edir = embeddings_dir(out, emb_id)
        epath = os.path.join(edir, "contrastive_embeddings.npz")
        if os.path.isfile(epath) and os.path.isfile(os.path.join(edir, "embedding.json")):
            E, erec = load_embedding(out, emb_id, srec["semantic_id"], region_id, fidx, g_hash, c_hash)
            log("[contrastive-mv] trained embedding reused: {}".format(emb_id))
        else:
            E, trec = train_mv_embedding(cams, gaussians, pipe, rdir, man, sem, means, fidx, sup, cfg, log=log)
            os.makedirs(edir, exist_ok=True)
            np.savez(epath, gaussian_id=fidx, features=E)
            hl = held
            ho = {"held_out_pairs": int(len(hl)),
                  "held_out_cosine_auc": SA.auc(_cos(E, ei[hl], ej[hl]), lab[hl] == 1) if len(hl) else None,
                  "effective_rank": effective_rank(E)}
            write_json(os.path.join(edir, "embedding.json"), dict(
                semantic_id=srec["semantic_id"], geometry_hash=g_hash, camera_hash=c_hash, region_id=region_id,
                emb_id=emb_id, identity=emb_payload, training=trec, supervision=srec_sup, diagnostics=ho))
            E, erec = load_embedding(out, emb_id, srec["semantic_id"], region_id, fidx, g_hash, c_hash)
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
        inst, cinfo = cluster_instances(means, fruit, Efull, cc["radius_nn_multiple"],
                                        cc["min_cos"] if mv["use_cosine"] else -np.inf, mv["min_object_gaussians"])
        loc_inst = inst[fidx]
        reason = np.where(loc_inst < 0, 1, 0).astype(np.int8)
        info["partition"] = {"mode": mode, "clustering": cinfo}
    elif mode == "adaptive_cc":
        loc_inst, reason, info["partition"] = adaptive_cc(n, ei, ej, etype, C, mv, cc)
    else:
        # embedding support: total rendering contribution over the views (see signed_route)
        zsum = np.zeros(n)
        for v in views:
            np.add.at(zsum, v["z_idx"], v["z"].astype(np.float64))
        sr = signed_route(n, ei, ej, etype, pts, C, D, E, evd, lab, hard, U_mv, R_mv, zsum, mv, cc, log=log)
        loc_inst, reason, extra = sr["instance"], sr["reason"], sr["extra"]
        for k in ("embedding_support", "cost_prior", "calibration", "coefficients", "partition"):
            info[k] = sr["info"][k]
        A, c, U_use, hard_use, coef = sr["A"], sr["c"], sr["U_use"], sr["hard_use"], sr["info"]["coefficients"]
        arrays["instance_affinity"] = {"i": ei, "j": ej, "type": etype, "cosine": C.astype(np.float32),
                                       "distance": D.astype(np.float32), "A_mv": A_mv.astype(np.float32),
                                       "R_mv": R_mv.astype(np.float32), "U_mv": U_use.astype(np.float32),
                                       "conflict": conflict.astype(np.float32), "affinity": A.astype(np.float32),
                                       "signed_cost": c.astype(np.float32), "hard": hard_use,
                                       "pseudo_label": lab, "unknown_reason": reason_e,
                                       "coefficients": np.array(json.dumps(coef))}
    loc_inst = np.asarray(loc_inst, np.int64)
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
