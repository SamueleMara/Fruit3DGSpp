"""Stage train-instance-field: the multi-view instance embedding as its own artifact (contact refinement 6.1).

The per-Gaussian 16-D instance embedding is trained once and written to
<out>/instance_embeddings/emb_<id>/ (contrastive_embeddings.npz + embedding.json). object-extract with backend
contrastive_mv reads it through contrastive_mv.embedding_source=emb_<id>; changing a partition setting never
retrains it. The training is the one of contrastive_mv.train_3d (2D InfoNCE + lambda_mv x verified multi-view
pair term, arm B5 / R6), optionally with the contact options of contact_refine (embedding_anchor_pairs: R7,
embedding_boundary_2d: R8). Inputs: the frozen geometry and cameras, the semantic field (its target-fruit ROI),
the class-agnostic SAM proposal cache and the cached per-view observations; never a reference mask.
"""
import os

import numpy as np


def embedding_diagnostics(E, ei, ej, etype, lab, zsum, min_support, E_ref=None):
    """Embedding quality on the ROI graph (6.5) -> dict.

    E [n, d] unit embeddings; ei, ej, etype [E] edges; lab [E] all-view pseudo-labels (1 SAME, -1 DIFFERENT,
    0 UNKNOWN); zsum [n] rendering support; min_support: embedding_min_support; E_ref: optional baseline
    embedding scored on the same edges. Pseudo-labels come from the evidence the training also used, so the
    cosine gaps are agreement with the training signal, not an independent test.
    """
    from fruit3dgspp.reasoning.contrastive_mv import effective_rank
    from fruit3dgspp.reasoning.signed_affinity import auc
    sup = zsum >= float(min_support)
    both = sup[ei] & sup[ej]

    def one(F):
        """Cosine statistics of one embedding."""
        c = (F[ei] * F[ej]).sum(1)
        rec = {"effective_rank": effective_rank(F)}
        for name, m in (("local", etype == 0), ("lifted", etype == 1)):
            m = m & both
            s, d = m & (lab == 1), m & (lab == -1)
            rec[name] = {"same_edges": int(s.sum()), "different_edges": int(d.sum()),
                         "same_cos_median": float(np.median(c[s])) if s.any() else None,
                         "different_cos_median": float(np.median(c[d])) if d.any() else None,
                         "same_vs_different_auc": auc(c[s | d], lab[s | d] == 1) if s.any() and d.any() else None}
        return rec
    out = {"supported_nodes": int(sup.sum()), "nodes": int(len(sup)), "embedding": one(E),
           "note": "pseudo-labels of the training evidence: agreement, not an independent view or object test"}
    if E_ref is not None:
        out["baseline"] = one(E_ref)
    return out


def stage_train_instance_field(dataset, geometry, out, cfg, semantic_id, resume=False):
    """Train (or reuse) the instance embedding of one semantic field and proposal cache -> stage entry dict
    (status, emb_id, output_dir, diagnostics). resume: an existing emb_<id> with the same identity is reused
    (it always is: the id digests every input); the flag is accepted for symmetry with the other stages."""
    from fruit3dgspp import pipeline as P
    from fruit3dgspp.features.lifting import default_pipe
    from fruit3dgspp.io import write_json
    from fruit3dgspp.object_extraction import load_semantic
    from fruit3dgspp.progress import phase
    from fruit3dgspp.reasoning import contrastive_mv as CMV
    from fruit3dgspp.reasoning import instance_pair_evidence as PE
    from fruit3dgspp.reconstruction import scene_geometry_arrays
    mv, cr = cfg["contrastive_mv"], cfg["contact_refine"]
    sem, srec = load_semantic(out, semantic_id)
    log = P.make_logger(out, "train_instance_field__" + semantic_id)
    with P._Stage(cfg) as entry:
        entry.update(semantic_id=semantic_id, region_id=cfg["mcm"]["region_id"])
        with P._audit(cfg) as hits:
            with phase("[instance-field] load frozen scene", log):
                scene, gaussians, cams, g_hash, c_hash = P._load_geometry(dataset, geometry, cfg, entry=entry)
            if (g_hash, c_hash) != (srec["geometry_hash"], srec["camera_hash"]):
                raise ValueError("semantic field {} was computed on other geometry / cameras".format(semantic_id))
            means = scene_geometry_arrays(gaussians)["means"]
            pipe = default_pipe()
            pe = CMV.prepare_evidence(dataset, out, cfg, srec, sem, cams, gaussians, pipe, means, g_hash, c_hash,
                                      True, bool(cr["embedding_anchor_pairs"]), log=log)
            evd = pe["pairs"]["evidence"]
            _, R_mv, U_mv, _ = PE.signed_evidence(evd["S_pos_all"], evd["S_neg_all"], mv["evidence_alpha"],
                                                  mv["evidence_kappa"])
            lab, hard, _ = PE.pseudo_labels(evd, "all", mv)
            E, erec, emb_id = CMV.embedding_artifact(out, cfg, srec, cams, gaussians, pipe, sem, means, pe,
                                                     {"lab": lab, "hard": hard, "R_mv": R_mv, "U_mv": U_mv},
                                                     g_hash, c_hash, log=log)
            E_ref = None
            if mv["embedding_source"]:
                E_ref, _ = CMV.load_embedding(out, mv["embedding_source"], semantic_id, pe["region_id"], pe["fidx"],
                                              g_hash, c_hash)
            pr = pe["pairs"]
            diag = embedding_diagnostics(E, pr["i"], pr["j"], pr["type"], lab, CMV.support_sum(pe["views"],
                                                                                              len(pe["fidx"])),
                                         mv["embedding_min_support"], E_ref=E_ref)
            edir = CMV.embeddings_dir(out, emb_id)
            write_json(os.path.join(edir, "diagnostics.json"), dict(diag, baseline_source=mv["embedding_source"]))
            entry.update(P._check_unchanged(cfg, gaussians, cams, g_hash, c_hash))
            entry["mask_files_opened"] = list(hits)
        log("[instance-field] {}: effective rank {:.2f}, local SAME / DIFFERENT cosine medians {} / {}".format(
            emb_id, diag["embedding"]["effective_rank"], diag["embedding"]["local"]["same_cos_median"],
            diag["embedding"]["local"]["different_cos_median"]))
        entry.update(status="DONE", emb_id=emb_id, output_dir=os.path.abspath(edir), embedding=erec,
                     diagnostics=diag)
    P.record_stage(out, "train_instance_field/" + emb_id, entry)
    return entry
