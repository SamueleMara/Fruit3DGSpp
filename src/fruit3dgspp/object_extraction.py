"""Object-extraction stages (legacy env): semantic-fit, object-extract, evaluate-3d.

Orchestration, I/O and bookkeeping only; the computations live in
reasoning.semantic_classes, features.reference_labels, training.semantic_head,
geometry.object_graph, reasoning.object_segmentation, reasoning.fruit_objects
and evaluation. Every stage records into <out>/manifest.json like the other
stages (fruit3dgspp.pipeline), verifies the frozen geometry / camera hashes
before and after, and runs inside the strict mask audit; the ONE declared
exception is the reference label image of a one-shot semantic field, which is
read outside the audit with its path and sha256 recorded.

semantic-fit  -> <out>/semantics/<semantic_id>/
    semantic_field.npz  per Gaussian (checkpoint order): p_text / p_prior /
        p_final [N, 4] (background, target_fruit, leaf, wood), s_text / s_proto
        pooled similarities, class (-1 unknown), status (reasoning.semantic_classes
        STATUS_NAMES), margin, valid, support, n_views, reference_visible_mass,
        directly_supervised, view votes (mean per-view probabilities, agreement)
    semantic.json       provenance (mode, species, prompts, temperatures,
        reference paths + hashes + class map + verified flag + source, view
        roles, encoder identity), prototype coverage, head training record,
        class / status histograms
    3d/semantic_classes.ply   Gaussian centres coloured by class (unknown magenta)
    reference/            reference token panels (training data fit, diagnostic)
object-extract -> <out>/objects/<object_id>/
    scene_labeled.ply  every Gaussian with its original attributes + class,
        status, unresolved reason, instance id, membership, probabilities
    fruits/fruit_<k>.ply  original-attribute Gaussians of each object
    fruit_only.ply / foreground_only.ply  light 3DGS exports (original properties, then instance_id)
    objects.json       per object: Gaussian ids, observed centroid, observed-surface
        OBB, fitted shape (model, centre, axes, uncertainty, coverage, free-space
        check) and the INFERRED-shape box kept separate, visibility per camera,
        flags; plus counts, unresolved subsets, graph / backend diagnostics
    object_labels.npz  per-Gaussian arrays of the same (+ fragment ids of the joint backend) and the
        boundary status / affinity of every edge, in the edge order of <out>/graph/surface_graph.npz
        (the edge list itself is not duplicated)
    graph/roi_edges.ply  ROI boundary graph (edge status, affinity) for inspection (--debug only)
    hypotheses.json    every initial (candidate) and final hypothesis, fragment assignment and the
        energy trace (backend joint)
    views/*.png        supporting 2D overlays (--debug only: objects.export_views views)
    mcm/               backend mcm only (reasoning.mcm_instances, additive): regions_global.json (per-view
        regions, merges, clusters, decisions), association_edges.npz (every evaluated cross-view pair with
        its cues and status), votes.npz (per-Gaussian vote statistics, original vs final class, origin),
        views/*.png (--debug only, mcm.export_views views: RGB | SAM proposals | regions | 4-class render |
        region classes | global objects). The per-view stage is checkpointed under
        <out>/objects/.<object_id>.views (reasoning.mcm_instances.view_checkpoint_dir): a rerun with the same
        inputs resumes after the last finished view; the folder is removed when the extraction succeeds.
        Proposals are read from <out>/regions/<mcm.region_id> (propose-regions) with hash checks and are
        logged as generated artifacts (generated_region_files_opened), never as masks.
evaluate-3d -> <out>/objects/<object_id>/metrics_3d.json
    NOT_EVALUATED unless an independent 3D reference is given (load_gt layout:
    provenance.json + gt_3d.npz with per-Gaussian instance ids and/or gt_centers.json).
"""

import hashlib
import json
import os

import numpy as np

from fruit3dgspp.io import read_json, write_json
from fruit3dgspp.progress import progress
from fruit3dgspp.reasoning import semantic_classes as SC

SEMANTIC_VERSION = "1"
OBJECTS_VERSION = "1"
MEMBERSHIP = {0: "none", 1: "member (accepted, supported)", 2: "member (accepted, no own feature: graph-supported)"}


def semantic_dir(out, sid):
    """<out>/semantics/<sid>."""
    return os.path.join(out, "semantics", sid)


def objects_dir(out, oid):
    """<out>/objects/<oid>."""
    return os.path.join(out, "objects", oid)


def _digest(payload):
    """SHA-1 hex digest of a JSON-serialisable payload (sorted keys), used for artifact ids."""
    return hashlib.sha1(json.dumps(payload, sort_keys=True, default=str).encode()).hexdigest()


def _claim_id(record_path, digest, what):
    """Refuse to reuse an artifact id whose stored record has another input digest."""
    if os.path.exists(record_path):
        old = read_json(record_path).get("input_digest")
        if old != digest:
            raise ValueError("{} {} already exists with other inputs / settings; choose another id".format(
                what, os.path.dirname(record_path)))


# ------------------------------------------------------------------ scoring

def resolve_tau(configured, logit_scale):
    """(tau, source) of the class softmax: configured if > 0, else 1 / dino.txt's logit scale."""
    if configured and configured > 0:
        return float(configured), "config (semantic_field.temperature)"
    if not logit_scale or logit_scale <= 0:
        raise ValueError("semantic_field.temperature is 0 but the text embeddings carry no logit scale")
    return 1.0 / float(logit_scale), "dino.txt trained logit scale"


class Scorer:
    """Class probabilities of unit features in one frozen space: text -> (+ prototypes) -> (+ head).

    The same object scores Gaussians, reference tokens and per-view observations.
    """

    def __init__(self, T, fam_index, tau, sf, protos=None, proto_groups=None, W=None, b=None):
        """Store the text embeddings T, prompt-family index, temperature, scale factor and the optional
        reference prototypes / linear head used by text() and the prototype scorers."""
        self.T, self.fam, self.tau, self.sf = T, fam_index, tau, sf
        self.protos, self.groups, self.W, self.b = protos, proto_groups, W, b

    def text(self, cos):
        """(S [n, 4], P_text [n, 4]) from text cosines."""
        S, _, P = SC.text_probabilities(cos, self.fam, self.tau, self.sf["text_pooling"],
                                        self.sf["pooling_temperature"])
        return S, P

    def prior(self, P_text, cos_proto):
        """(S_proto [n, 4] or None, P_prior [n, 4])."""
        if self.protos is None:
            return None, P_text
        pc = self.sf["prototypes"]
        S = SC.pooled_scores(cos_proto, self.groups, pc["reduce"], pc["temperature"])
        return S, SC.fuse_prototypes(P_text, S, pc["temperature"])[0]

    def final(self, feats, P_prior):
        """P_final [n, 4]: softmax(log P_prior + f W^T + b), or P_prior without a head."""
        if self.W is None:
            return P_prior
        from fruit3dgspp.training.semantic_head import apply_head
        ok = np.all(np.isfinite(P_prior), axis=1)
        out = np.full(P_prior.shape, np.nan)
        if ok.any():
            lg = apply_head(np.asarray(feats)[ok], np.log(np.maximum(P_prior[ok], 1e-12)), self.W, self.b)
            out[ok] = SC.softmax(lg)
        return out

    def all(self, feats):
        """Every stage for raw unit features [n, D] (tokens / observations)."""
        f = np.asarray(feats, np.float32)
        St, Pt = self.text(f @ self.T.T)
        Sp, Pp = self.prior(Pt, None if self.protos is None else f @ self.protos.T)
        return St, Pt, Sp, Pp, self.final(f, Pp)


# ------------------------------------------------------------------ reference

def read_reference(cfg):
    """Read the one-shot reference labels (call OUTSIDE the strict mask audit: the declared exception).

    Returns dict labels, sets, names, record (paths, hashes, class map, verified flag, source) and
    the label files opened.
    """
    from fruit3dgspp.features.reference_labels import read_reference_labels
    from fruit3dgspp.io import mask_access_audit, sha256_file
    ref = cfg["semantic_field"]["reference"]
    for k in ("image_path", "label_path"):
        if not ref[k] or not os.path.isfile(ref[k]):
            raise ValueError("semantic_field.reference.{} is missing: {!r}".format(k, ref[k]))
    with mask_access_audit(strict=False) as files:
        labels, sets, names, hist = read_reference_labels(ref["label_path"], ref["class_map"])
        label_sha = sha256_file(ref["label_path"])
    rec = {"mode": ref["mode"], "image_path": os.path.abspath(ref["image_path"]),
           "label_path": os.path.abspath(ref["label_path"]), "image_sha256": sha256_file(ref["image_path"]),
           "label_sha256": label_sha, "label_format": ref["label_format"], "class_map": ref["class_map"],
           "label_sets": names, "value_histogram": hist, "verified": bool(ref["verified"]), "source": ref["source"],
           "status": "verified annotation" if ref["verified"] else "UNVERIFIED (declared pseudo-label or unchecked)"}
    return {"labels": labels, "sets": sets, "names": names, "record": rec, "files": list(dict.fromkeys(files))}


def check_registered_reference(refd, cams_all, dataset):
    """A registered reference must be the exact bytes of a registered camera's image; sets record["camera"]."""
    from fruit3dgspp.io import sha256_file
    rec = refd["record"]
    if rec["mode"] != "registered_view":
        return
    want = None
    for c in cams_all:
        p = os.path.join(dataset, "images", c.image_name)
        if os.path.isfile(p) and sha256_file(p) == rec["image_sha256"]:
            want = c.image_name
            break
    if want is None:
        raise ValueError("reference image {} is not byte-identical to any registered view: use mode "
                         "external_prototypes (prototypes / token loss only)".format(rec["image_path"]))
    rec["camera"] = want
    rec["camera_identified_by"] = "sha256 of the image bytes"


def _prototypes(tok, soft, sets, tvalid, train_tok, pc, seed):
    """(vectors [P, D], class groups [4 lists], coverage record) from pure training-block tokens."""
    from fruit3dgspp.features.reference_labels import prototype_samples
    from fruit3dgspp.features.visual_prompt import spherical_kmeans
    samp = prototype_samples(soft, sets, tvalid & train_tok, pc["min_purity"])
    vecs, groups, cov = [], [[] for _ in SC.CLASS_NAMES], {}
    for c in range(len(SC.CLASS_NAMES)):
        idx = samp.get(c, np.zeros(0, np.int64))
        name = SC.CLASS_NAMES[c]
        if idx.size == 0:
            cov[name] = {"samples": 0, "prototypes": 0,
                         "status": "NO PROTOTYPE COVERAGE (no training-block token >= min_purity): text evidence only"}
            continue
        C, _, sizes = spherical_kmeans(tok[idx], int(pc["per_class"]), seed + c, int(pc["kmeans_iters"]))
        groups[c] = list(range(len(vecs), len(vecs) + len(C)))
        vecs.extend(C)
        cov[name] = {"samples": int(idx.size), "prototypes": int(len(C)), "cluster_sizes": sizes.tolist()}
    return (np.stack(vecs).astype(np.float32) if vecs else None), groups, cov


# ------------------------------------------------------------------ semantic-fit

def stage_semantic_fit(dataset, geometry, out, cfg, semantic_id=None, resume=False):
    """Four-class semantic field (zero-shot or one-shot reference) -> <out>/semantics/<id>; see module docstring.

    resume: a finished field with the same input digest is reused as it is (nothing recomputed or rewritten).
    """
    from fruit3dgspp import pipeline as P
    from fruit3dgspp.contracts import BlockedError
    from fruit3dgspp.features.encoders import VISUAL_SPACE_ID, language_space_id, space_scale
    from fruit3dgspp.features.field_access import load_field_view
    from fruit3dgspp.features.query import check_same_space
    from fruit3dgspp.provenance import reconstruction_views, view_roles
    sf = cfg["semantic_field"]
    ref = sf["reference"]
    from fruit3dgspp.reasoning import threshold_detection as TD
    families = SC.fill_prompts(SC.active_families(sf), sf["fruit_type"])
    prompts = TD.scoring_prompts(sf)          # class families (+ the foreground family with decision "threshold")
    thresholded = sf["decision"] == "threshold"
    fg_prompts = TD.fill_foreground_prompts(sf["detection"]["foreground_prompts"], sf["fruit_type"]) \
        if thresholded else []
    # the scored field may be a finer (tiled, ".local<s>") sampling of the same frozen token space; the text
    # vectors are scale-free, so they are always read from the base (global) space id
    text_space = language_space_id(cfg["features"]["language_patch_source"])
    space = language_space_id(cfg["features"]["language_patch_source"], sf["feature_scale"])
    # prototypes / head score the reference image's global tokens: the field must be that space itself; the
    # reference fruit source fits on the lifted field, so any sampling (scale) of the backbone space will do
    ref_space = space_scale(space)[0] if thresholded and sf["detection"]["fruit_source"] == "reference" else space
    if ref["mode"] != "none" and ref_space != VISUAL_SPACE_ID:
        raise ValueError("a reference needs features.language_patch_source backbone: text, prototypes and the head "
                         "must score the same frozen token space")
    log = P.make_logger(out, "semantic_fit")
    with P._Stage(cfg) as entry:
        try:
            text, tmeta = P._load_text(out, text_space, prompts, verbatim=True, with_meta=True)
        except BlockedError as e:
            entry.update(status="BLOCKED", reason="{}; run `encode-classes --class-set semantic_field` (modern env) "
                                                  "first".format(e))
            P.record_stage(out, "semantic_fit", entry)
            return entry
        tau, tau_src = resolve_tau(sf["temperature"], tmeta.get("logit_scale_exp"))
        sel = [text.labels.index(p) for p in prompts]
        T = np.asarray(text.vectors, np.float32)[sel]
        fam = SC.family_index(SC.active_families(sf), sf["fruit_type"], prompts)   # species-grouped target
        refd = read_reference(cfg) if ref["mode"] != "none" else None     # declared exception, before the audit
        if thresholded and sf["detection"]["fruit_source"] == "reference" and ref["mode"] != "registered_view":
            raise ValueError("detection.fruit_source reference needs one labelled registered view: semantic-fit "
                             "--mode one-shot --reference-image I --reference-label L --reference-source S")
        with P._audit(cfg) as hits:
            scene, gaussians, cams, g_hash, c_hash = P._load_geometry(dataset, geometry, cfg, entry=entry)
            _, held, vinfo = P._view_split(scene, cfg)
            if refd is not None:
                check_registered_reference(refd, list(cams) + list(held), dataset)
                if ref["image_name"] and ref["mode"] == "registered_view" \
                        and ref["image_name"] != refd["record"]["camera"]:
                    raise ValueError("reference.image_name {} but the image bytes are those of {}".format(
                        ref["image_name"], refd["record"]["camera"]))
            # keys introduced later (feature_scale, fusion options) at their earlier-behaviour value are left out of
            # the digest, so ids made before the keys existed hold (config.identity_section)
            from fruit3dgspp.config import identity_section
            sf_id = identity_section(cfg, "semantic_field")
            payload = {"version": SEMANTIC_VERSION, "semantic_field": sf_id, "features": cfg["features"],
                       "lifting": cfg["lifting"], "views": cfg["views"], "geometry_hash": g_hash,
                       "camera_hash": c_hash, "text_labels": prompts, "seed": cfg["execution"]["seed"],
                       "reference": None if refd is None else {k: refd["record"][k] for k in (
                           "image_sha256", "label_sha256", "class_map", "mode")}}
            digest = _digest(payload)
            sid = semantic_id or "sem_{}_{}_{}".format("zeroshot" if refd is None else ref["mode"],
                                                       SC.species_slug(sf["fruit_type"]),
                                                       digest[:10])
            sdir = semantic_dir(out, sid)
            _claim_id(os.path.join(sdir, "semantic.json"), digest, "semantic field")
            entry["semantic_id"] = sid
            if resume and os.path.isfile(os.path.join(sdir, "semantic.json")):     # same digest (claim checked)
                log("[semantic-fit] {}: finished with the same inputs, reused (--resume)".format(sid))
                entry.update(status="DONE", reused=True, output_dir=os.path.abspath(sdir))
                return entry
            fv = load_field_view(out, space, g_hash, c_hash, cfg, mmap=True)
            check_same_space(space_scale(fv.space_id)[0], text.space_id)
            N = len(fv.valid)
            log("[semantic-fit] {} -> {}: {} Gaussians ({} with a valid lifted feature), {} prompts, "
                "{} feature views, tau {:.4g} ({})".format(space, sid, N, int(fv.valid.sum()), len(prompts),
                                                           len(cams), tau, tau_src))
            cos_t = fv.text_cos(T, chunk=32768, desc="[semantic-fit] text scores")
            scorer = Scorer(T, fam, tau, sf)
            S_text, P_text = scorer.text(cos_t)
            # which background family (background or a sub-class: ground / floor, sky / roof) wins on the
            # Gaussians where background is the text argmax family (diagnostic; the field stays four-class)
            bg_sub = SC.background_subclass_winners(cos_t, fam, tau, sf["text_pooling"], sf["pooling_temperature"])
            if bg_sub:
                log("[semantic-fit] background families winning the text argmax (Gaussians): {}".format(bg_sub))
            S_proto, P_prior = None, P_text
            head_rec, proto_cov, ref_mass, direct = None, None, np.zeros(N), np.zeros(N, bool)
            ref_detect = thresholded and sf["detection"]["fruit_source"] == "reference"
            ref_det_rec = None
            if refd is not None and not ref_detect:     # prototypes / head (a reference fruit source fits its own)
                from fruit3dgspp.features.extract import prompt_image_features
                from fruit3dgspp.features.reference_labels import set_membership, soft_token_labels
                from fruit3dgspp.training.semantic_head import token_blocks
                fmap, fsrc = prompt_image_features(ref["image_path"], out, cfg, {})
                refd["record"]["feature_source"] = fsrc["source"]
                labels, sets = refd["labels"], refd["sets"]
                if labels.shape != (fmap.grid.orig_h, fmap.grid.orig_w):
                    raise ValueError("reference labels {} do not match the image size {}".format(
                        labels.shape, (fmap.grid.orig_h, fmap.grid.orig_w)))
                D = fmap.features.shape[-1]
                tok = np.asarray(fmap.features, np.float64).reshape(-1, D)
                tok /= np.maximum(np.linalg.norm(tok, axis=1, keepdims=True), 1e-12)
                tvalid = np.asarray(fmap.valid).reshape(-1)
                soft = soft_token_labels(labels, len(sets), fmap.grid)
                hc = sf["head"]
                val_tok = token_blocks(fmap.grid, labels.shape[0], labels.shape[1], hc["blocks"], hc["val_every"])
                if sf["prototypes"]["enabled"]:
                    protos, groups, proto_cov = _prototypes(tok, soft, sets, tvalid, ~val_tok, sf["prototypes"],
                                                            cfg["execution"]["seed"])
                    if protos is not None:
                        scorer.protos, scorer.groups = protos, groups
                        S_proto, P_prior = scorer.prior(P_text, fv.text_cos(protos, chunk=32768,
                                                                             desc="[semantic-fit] prototype scores"))
                M = set_membership(sets)
                tok_ok = tvalid & (soft["a"] > 0)
                if hc["mode"] != "none":
                    head_rec, ref_mass, direct = _train_head(scorer, tok, soft, tok_ok, val_tok, M, refd, fv, P_prior,
                                                             cams, held, gaussians, cfg, log)
                refd["record"]["token_fit"] = _token_fit(scorer, tok, soft, tok_ok, val_tok, sets)
                from fruit3dgspp.config import debug_enabled
                if debug_enabled(cfg):                # visual debug only (--debug)
                    _reference_panel(sdir, ref["image_path"], fmap, scorer, tok, tvalid, labels, sf)
            P_final = P_prior
            if scorer.W is not None:
                P_final = np.full(P_prior.shape, np.nan)
                ok = fv.valid
                idx = np.nonzero(ok)[0]
                for s in progress(range(0, idx.size, 100000), "[semantic-fit] head on Gaussians", unit="chunk"):
                    r = idx[s:s + 100000]
                    P_final[r] = scorer.final(fv.rows(r), P_prior[r])
            valid_out, nv_out, fusion_rec, fusion_arrays = fv.valid, fv.n_views, None, {}
            if sf["feature_scales"] or sf["view_evidence_fusion"]:
                from fruit3dgspp.reasoning import multiscale_semantics as MS
                P_final, valid_out, nv_out, n_eff, fusion_arrays, fusion_rec = _multiscale_fusion(
                    out, cfg, scorer, fv, P_final, g_hash, c_hash, cams, gaussians, log)
                cls, status, margin = MS.fused_status(P_final, valid_out, nv_out, sf["min_views"], sf["min_margin"],
                                                      n_eff, sf["min_effective_views"])
                fusion_rec["class_changes_primary_to_fused"] = MS.change_matrix(
                    fusion_arrays["class_s{}".format(sf["feature_scale"])], cls).tolist()
            elif thresholded:
                # hierarchical threshold detection (reasoning.threshold_detection): foreground first, then each
                # plant class where its own confidence passes its own threshold; the rest stays unknown
                det = sf["detection"]
                S_fg = SC.pooled_scores(cos_t, [[prompts.index(q) for q in fg_prompts]], sf["text_pooling"],
                                        sf["pooling_temperature"] or tau)[:, 0]
                dres = TD.detect(S_text, S_fg, tau, det["foreground_threshold"], det["background_threshold"],
                                 det["class_thresholds"], fv.valid, fv.n_views, sf["min_views"])
                P_final, cls, status, margin = dres["P"], dres["class"], dres["status"], dres["margin"]
                fusion_arrays = {"detection_confidence": dres["conf"].astype(np.float32),
                                 "foreground_confidence": dres["c_fg"].astype(np.float32),
                                 "s_foreground": S_fg.astype(np.float32)}
                if ref_detect:
                    # fruit / leaf / wood from detectors fit on the labelled registered view (foreground step kept)
                    rres, ref_det_rec, ref_arrays, ref_mass = _reference_detection(refd, fv, dres, cams, held,
                                                                                   gaussians, cfg, log)
                    P_final, cls, status, margin = rres["P"], rres["class"], rres["status"], rres["margin"]
                    direct = (ref_mass >= sf["detection"]["reference_fit"]["min_contribution"]) & fv.valid
                    fusion_arrays.update(ref_arrays)
                log("[semantic-fit] threshold detection: foreground {} of {} valid Gaussians (c_fg >= {}), background "
                    "{}, undecided {}; plant thresholds {} (similarity margins {})".format(
                        int(((cls > 0) | (status == TD.STATUS_NOT_DETECTED)).sum()), int(np.asarray(fv.valid).sum()),
                        det["foreground_threshold"], int((cls == SC.CLASS_IDS["background"]).sum()),
                        int((status == TD.STATUS_UNDECIDED_FOREGROUND).sum()), det["class_thresholds"],
                        {k: round(TD.margin_of(v, tau), 4) for k, v in det["class_thresholds"].items()}))
            else:
                cls, status, margin = SC.class_status(P_final, fv.valid, fv.n_views, sf["min_views"], sf["min_margin"])
            log("[semantic-fit] classes {} | unknown (-1) {}".format(
                {n: int((cls == k).sum()) for k, n in enumerate(SC.CLASS_NAMES)}, int((cls < 0).sum())))
            # per-view votes are argmax votes of the text scorer: not computed for a thresholded field
            if sf["view_voting"] and thresholded:
                log("[semantic-fit] view votes skipped: decision threshold (the votes are argmax votes)")
            votes = _view_votes(out, space, g_hash, c_hash, cams, gaussians, cfg, scorer, cls, log) \
                if sf["view_voting"] and not thresholded else None
            entry.update(P._check_unchanged(cfg, gaussians, cams, g_hash, c_hash))
        entry["mask_files_opened"] = list(hits)
        if refd is not None:
            entry["reference_label_files_opened"] = refd["files"]
        names = [c.image_name for c in list(cams) + list(held)]
        train_views, train_rec = reconstruction_views(geometry, names)
        roles = view_roles(names, [c.image_name for c in cams], [c.image_name for c in held],
                           [refd["record"]["camera"]] if refd is not None and "camera" in refd["record"] else [],
                           train_views)
        os.makedirs(os.path.join(sdir, "3d"), exist_ok=True)
        arrays = {"gaussian_id": np.arange(N, dtype=np.int32), "p_text": P_text.astype(np.float32),
                  "p_prior": P_prior.astype(np.float32), "p_final": P_final.astype(np.float32),
                  "s_text": S_text.astype(np.float32),
                  "s_proto": (S_proto if S_proto is not None else np.full((N, 4), np.nan)).astype(np.float32),
                  "class": cls, "status": status, "margin": margin.astype(np.float32),
                  "valid": np.asarray(valid_out, bool),
                  "support": np.asarray(fv.support, np.float32), "n_views": np.asarray(nv_out, np.int32),
                  "dispersion": np.asarray(fv.dispersion, np.float32) if fv.dispersion is not None
                  else np.full(N, np.nan, np.float32),
                  "reference_visible_mass": ref_mass.astype(np.float32), "directly_supervised": direct}
        if votes is not None:
            arrays.update({"vote_" + k: v for k, v in votes.items()})
        arrays.update(fusion_arrays)                 # additive per-scale / per-view arrays (fusion only)
        np.savez(os.path.join(sdir, "semantic_field.npz"), class_names=np.array(SC.CLASS_NAMES), **arrays)
        hist = {"classes": {n: int((cls == k).sum()) for k, n in enumerate(SC.CLASS_NAMES)},
                "background_family_text_winners": bg_sub,
                "unknown": int((cls < 0).sum()),
                "status": {TD.STATUS_NAMES[k]: int((status == k).sum()) for k in TD.STATUS_NAMES
                           if k in SC.STATUS_NAMES or thresholded}}
        _semantic_ply(os.path.join(sdir, "3d", "semantic_classes.ply"), gaussians, cls, P_final, status, sf)
        from fruit3dgspp.pipeline import encoder_identity
        enc_ids = sorted({encoder_identity(out, read_json(os.path.join(out, "features", d, "index.json"))["encoder"])
                          for d in os.listdir(os.path.join(out, "features"))
                          if os.path.exists(os.path.join(out, "features", d, "index.json"))})
        rec = {"semantic_id": sid, "semantic_version": SEMANTIC_VERSION, "input_digest": digest,
               "mode": "zero-shot" if refd is None else ref["mode"], "arm": _arm_name(sf, refd),
               "fruit_type": sf["fruit_type"], "fruit_species": SC.fruit_species(sf["fruit_type"]),
               "class_names": list(SC.CLASS_NAMES),
               "background_subclasses": [k for k in families if k not in SC.CLASS_NAMES],
               "prompts": families, "decision": sf["decision"],
               "detection": dict(sf["detection"], foreground_prompts_filled=fg_prompts,
                                 similarity_margins={k: TD.margin_of(v, tau) for k, v in
                                                     sf["detection"]["class_thresholds"].items()},
                                 reference_detection=ref_det_rec)
               if thresholded else None, "tau": tau, "tau_source": tau_src, "text_pooling": sf["text_pooling"],
               "pooling_temperature": sf["pooling_temperature"],
               "space_id": space, "space_ids": fusion_rec["space_ids"] if fusion_rec else [space],
               "fusion": fusion_rec, "geometry_hash": g_hash, "camera_hash": c_hash, "encoders": enc_ids,
               "reference": None if refd is None else refd["record"], "prototype_coverage": proto_cov,
               "head": head_rec, "histogram": hist, "view_roles": roles, "reconstruction_training_views": train_rec,
               "view_split": vinfo, "note": "probabilities are relative softmax scores, not calibrated"}
        write_json(os.path.join(sdir, "semantic.json"), rec)
        log("[semantic-fit] {}: {}".format(sid, hist))
        entry.update(status="DONE", output_dir=os.path.abspath(sdir), histogram=hist, arm=rec["arm"])
    P.record_stage(out, "semantic_fit/" + entry.get("semantic_id", "?"), entry)
    return entry


def _arm_name(sf, refd):
    """Human-readable name of the semantic-field variant (recorded in semantic.json)."""
    if refd is None:
        return "P2-text (zero-shot four-class)"
    if sf["decision"] == "threshold" and sf["detection"]["fruit_source"] == "reference":
        return "reference-view detectors (text foreground, cross-validated fruit threshold)"
    return {"none": "P2-prototypes", "token": "P3 soft-token head",
            "token_render": "P5 token + rendered reference loss"}[sf["head"]["mode"]]


def _token_fit(scorer, tok, soft, tok_ok, val_tok, sets):
    """Agreement of the scored reference tokens with their dominant label set (training data: a fit check)."""
    _, _, _, _, Pf = scorer.all(tok[tok_ok])
    dom = np.argmax(soft["q"][tok_ok], axis=1)
    pred = np.argmax(Pf, axis=1)
    hit = np.array([pred[k] in sets[dom[k]] for k in range(len(dom))])
    v = val_tok[tok_ok]
    return {"note": "reference tokens vs their dominant label set: fit on the reference itself, not an evaluation",
            "train_blocks_agreement": float(hit[~v].mean()) if (~v).any() else None,
            "validation_blocks_agreement": float(hit[v].mean()) if v.any() else None,
            "tokens": int(tok_ok.sum())}


def _reference_detection(refd, fv, step1, cams, held, gaussians, cfg, log):
    """detection.fruit_source "reference" (reasoning.reference_detection): fit the fruit and leaf / wood / background
    detectors on the labelled registered view and choose the fruit threshold by block cross-validation of that
    view's rendered decision (no other view is read).

    Args:
        refd: read_reference result (registered_view; record["camera"] set by check_registered_reference).
        fv: FieldView of the scored field (unit rows); step1: threshold_detection.detect result (text foreground).
        cams, held: feature / held-out cameras; gaussians: frozen GaussianModel; cfg: configuration; log: logger.
    Returns:
        (reference_detection.combine result, record dict, extra arrays for semantic_field.npz,
         [N] compositing weight of every Gaussian in the reference view).
    """
    import torch
    from fruit3dgspp.features.lifting import default_pipe, transpose_render
    from fruit3dgspp.features.reference_labels import labels_to_size
    from fruit3dgspp.reasoning import reference_detection as RD
    from fruit3dgspp.reasoning import threshold_detection as TD
    from fruit3dgspp.training.semantic_head import spatial_blocks
    from fruit3dgspp.visualization import render_channels
    rf = cfg["semantic_field"]["detection"]["reference_fit"]
    seed = int(cfg["execution"]["seed"])
    N = len(fv.valid)
    cam = {c.image_name: c for c in list(cams) + list(held)}[refd["record"]["camera"]]
    H, W = int(cam.image_height), int(cam.image_width)
    sets = [tuple(int(c) for c in st) for st in refd["sets"]]
    set_idx = labels_to_size(refd["labels"], H, W)                  # -1 = void
    bid, _ = spatial_blocks(H, W, rf["blocks"], 0)
    F = int(rf["folds"])
    fold_px = [(bid % F) == f for f in range(F)]
    fruit_px = np.isin(set_idx, [k for k, st in enumerate(sets) if st == (RD.FRUIT,)])
    non_px = np.isin(set_idx, [k for k, st in enumerate(sets) if RD.FRUIT not in st])
    pipe = default_pipe()
    chan = np.stack([np.ones((H, W))] + [set_idx == k for k in range(len(sets))] + fold_px).astype(np.float32)
    Z = transpose_render(cam, gaussians, pipe, torch.as_tensor(chan, device="cuda")).double().cpu().numpy()
    lab = RD.reference_gaussian_labels(Z[:, 0], Z[:, 1:1 + len(sets)], Z[:, 1 + len(sets):], sets, fv.valid,
                                       rf["min_contribution"], rf["inside"])
    vi = np.nonzero(lab["visible"])[0]
    y, fold = lab["label"][vi].astype(np.int64), lab["fold"][vi].astype(np.int64)
    fg_all = (step1["status"] == TD.STATUS_NOT_DETECTED) | np.isin(step1["class"], TD.PLANT)
    fgv = fg_all[vi]
    log("[semantic-fit] reference {}: {} visible Gaussians, {} fruit, {} non-fruit, {} unlabelled; folds {}".format(
        cam.image_name, vi.size, int((y == 1).sum()), int((y == 0).sum()), int((y < 0).sum()),
        [int(((fold == f) & (y >= 0)).sum()) for f in range(F)]))
    X = np.asarray(fv.rows(vi), np.float32)
    use = RD.balanced_negatives(y, rf["max_negatives"], seed)

    # leaf / wood / background: reference singleton labels where present, else the text detector's decided class
    fallback = np.where(step1["status"][vi] == 0, step1["class"][vi], -1)
    y_nf = RD.nonfruit_training_labels(lab["set_share"][vi], sets, y, fallback, rf["inside"])
    nf_rows = use & (y_nf >= 0)
    nf_classes = np.unique(y_nf[nf_rows])
    nf_rec = {"training_rows": {SC.CLASS_NAMES[int(c)]: int((y_nf[nf_rows] == c).sum()) for c in nf_classes},
              "labels": "reference singleton label sets where present, else the text threshold detector's class"}
    if nf_classes.size == 0:
        raise ValueError("no reference non-fruit Gaussian has a leaf / wood / background label")
    if nf_classes.size == 1:                                         # one class: it is the only non-fruit outcome
        p_nf = np.full((N, 3), np.nan)
        p_nf[fv.valid] = 0.0
        p_nf[fv.valid, RD.NONFRUIT.index(int(nf_classes[0]))] = 1.0
    else:
        Wn, bn, cn = RD.fit_logistic(X[nf_rows], y_nf[nf_rows], rf["nonfruit_C"], rf["max_iter"])
        p_nf = RD.nonfruit_probabilities(fv.text_cos(Wn, chunk=131072) + bn[None], cn)
    # decision with no fruit at all: the categories every candidate starts from
    base = RD.combine(step1, np.where(fv.valid, -1e30, np.nan), 0.0, p_nf, rf["nonfruit_threshold"])["class"]
    valid = np.asarray(fv.valid, bool)

    def rendered_counts(cols, f):
        """tp / fp / fn of fruit on fold f's labelled pixels for each candidate column (production class render)."""
        out = []
        for c0 in range(0, cols.shape[1], 10):
            R = cols[:, c0:c0 + 10]
            oh = np.zeros((N, 6 * R.shape[1]), np.float32)
            for j in range(R.shape[1]):
                cls = base.astype(np.int64).copy()
                cls[vi[R[:, j]]] = RD.FRUIT
                cat = np.where(valid, np.where(cls >= 0, cls, 4), 5)
                oh[np.arange(N), 6 * j + cat] = 1.0
            V, _, _ = render_channels(cam, gaussians, pipe, oh, np.ones(N, np.float32), 0.05)
            for j in range(R.shape[1]):
                Vk = V[6 * j:6 * j + 6]
                lb = np.argmax(np.nan_to_num(Vk, nan=-1.0), axis=0)
                pr = (lb == RD.FRUIT) & np.isfinite(Vk[0]) & fold_px[f]
                out.append(((pr & fruit_px).sum(), (pr & non_px).sum(), (~pr & fruit_px & fold_px[f]).sum()))
        return np.array(out, np.int64)

    shares = [float(r) for r in rf["shares"]]
    sel = RD.select_fruit_detector(X, y, fold, fgv, [float(c) for c in rf["C"]], shares, F, rendered_counts,
                                   rf["max_negatives"], seed)
    for C, cur in sel["curves"].items():
        j = int(np.argmax(cur))
        log("[semantic-fit] reference cross-validation C {:g}: best pooled IoU {:.3f} at fruit share {:.3f}".format(
            C, cur[j], shares[j]))
    tr = use & (y >= 0)
    w, b, _ = RD.fit_logistic(X[tr], y[tr], sel["C"], rf["max_iter"])
    t = RD.share_threshold((X @ w[0] + b[0])[fgv], sel["share"])
    score = fv.text_cos(w, chunk=131072)[:, 0] + b[0]
    res = RD.combine(step1, score, t, p_nf, rf["nonfruit_threshold"])
    rec = {"reference_view": cam.image_name, "selected_C": sel["C"], "selected_share": sel["share"],
           "cv_rendered_iou": sel["cv_iou"], "cv_curves": {str(k): v for k, v in sel["curves"].items()},
           "fruit_threshold": float(t), "labelled_gaussians": {"fruit": int((y == 1).sum()), "non_fruit":
                                                               int((y == 0).sum()), "unlabelled": int((y < 0).sum())},
           "nonfruit": nf_rec, "detected": {n: int((res["class"] == k).sum()) for k, n in enumerate(SC.CLASS_NAMES)},
           "note": "the fruit detector, its strength and its threshold come from the reference view alone "
                   "(block cross-validation); the foreground step is the text one"}
    log("[semantic-fit] reference detection: C {:g}, fruit share {:.3f} (CV IoU {:.3f}), threshold {:.4f}, "
        "{} fruit Gaussians; non-fruit training rows {}".format(sel["C"], sel["share"], sel["cv_iou"], t,
                                                                rec["detected"]["target_fruit"],
                                                                nf_rec["training_rows"]))
    arrays = {"reference_fruit_score": score.astype(np.float32), "reference_label": lab["label"],
              "p_nonfruit": np.asarray(p_nf, np.float32), "c_fruit": res["c_fruit"].astype(np.float32)}
    return res, rec, arrays, Z[:, 0]


def _train_head(scorer, tok, soft, tok_ok, val_tok, M, refd, fv, P_prior, cams, held, gaussians, cfg, log):
    """Train the residual head (token / token + render); returns (record, reference visible mass, direct flags)."""
    import torch
    from fruit3dgspp.features.lifting import default_pipe, transpose_render
    from fruit3dgspp.features.reference_labels import labels_to_size
    from fruit3dgspp.training import semantic_head as SH
    sf = cfg["semantic_field"]
    hc = sf["head"]
    dev = "cuda"
    N = len(fv.valid)
    seed = int(cfg["execution"]["seed"])
    _, Pt_tok, _, Pp_tok, _ = scorer.all(tok[tok_ok])
    dom = np.argmax(soft["q"][tok_ok], axis=1)
    bal = SH.balance_weights(dom, len(refd["sets"]), hc["balance_max_ratio"])
    a = soft["a"][tok_ok]
    v = val_tok[tok_ok]
    t = lambda x: torch.as_tensor(np.asarray(x), dtype=torch.float32, device=dev)  # noqa: E731
    data = {"tok_feat": t(tok[tok_ok]), "tok_prior": t(np.log(np.maximum(Pp_tok, 1e-12))),
            "tok_q": t(soft["q"][tok_ok]),
            "tok_w": t(a * bal * ~v), "tok_w_val": t(a * bal * v), "M": t(M)}
    rec = {"mode": hc["mode"], "tokens_train": int((~v).sum()), "tokens_validation": int(v.sum())}
    ref_mass, direct = np.zeros(N), np.zeros(N, bool)
    pipe = default_pipe()
    cam = None
    if refd["record"]["mode"] == "registered_view":
        cam = {c.image_name: c for c in list(cams) + list(held)}[refd["record"]["camera"]]
    known = torch.as_tensor(fv.valid.astype(np.float32), device=dev)
    if cam is not None:
        H, W = int(cam.image_height), int(cam.image_width)
        set_idx = labels_to_size(refd["labels"], H, W)
        with torch.no_grad():
            _, K, A = SH.render_class_mass(cam, gaussians, pipe, torch.zeros((N, 4), device=dev), known)
        Kn = K.cpu().numpy()
        elig = (set_idx >= 0) & (Kn >= hc["min_known_mass"])
        _, pval = SH.spatial_blocks(H, W, hc["blocks"], hc["val_every"])
        w_pix = SH.balance_weights(np.where(elig, set_idx, -1).reshape(-1), len(refd["sets"]),
                                   hc["balance_max_ratio"]).reshape(H, W)
        tgt_sets = [k for k, s in enumerate(refd["sets"]) if SC.TARGET in s and len(s) == 1]
        labelled = set_idx >= 0
        rec["render_support"] = {
            "labelled_pixels": int(labelled.sum()), "eligible_pixels": int(elig.sum()),
            "labelled_but_uncovered_pixels": int((labelled & ~elig).sum()),
            "uncovered_labelled_target_pixels": int((np.isin(set_idx, tgt_sets) & ~elig).sum()),
            "mean_unknown_mass_on_labelled": (float(np.mean((A.cpu().numpy() - Kn)[labelled]))
                                              if labelled.any() else None),
            "render_size": [H, W], "rule": "eligible = valid annotation and K(p) >= min_known_mass (geometry / support "
                                           "only, independent of the predictions)"}
        el_t = torch.as_tensor(elig.astype(np.float32), device=dev)[None]
        # transpose_render computes R^T g by autograd internally: never call it under torch.no_grad()
        vis = transpose_render(cam, gaussians, pipe, torch.ones((1, H, W), device=dev))[:, 0].detach().cpu().numpy()
        ref_mass = transpose_render(cam, gaussians, pipe, el_t)[:, 0].detach().cpu().numpy()
        direct = (ref_mass > 0) & fv.valid
        if hc["mode"] == "token_render":
            g_idx = np.nonzero((vis > 0) & fv.valid)[0]
            data["render"] = {"camera": cam, "gaussians": gaussians, "pipe": pipe,
                              "g_idx": torch.as_tensor(g_idx, device=dev), "g_feat": t(fv.rows(g_idx)),
                              "g_prior": t(np.log(np.maximum(P_prior[g_idx], 1e-12))), "known": known,
                              "set_idx": torch.as_tensor(np.maximum(set_idx, 0), device=dev),
                              "w_train": t(np.where(elig & ~pval, w_pix, 0.0)),
                              "w_val": t(np.where(elig & pval, w_pix, 0.0))}
            rec["render_gaussians"] = int(g_idx.size)
        invisible = vis <= 0
    else:
        invisible = np.ones(N, bool)
    if hc["lambda_prior"] > 0:
        conf = np.nan_to_num(P_prior).max(axis=1) >= hc["prior_min_confidence"]
        cand = np.nonzero(invisible & fv.valid & conf)[0]
        rng = np.random.default_rng(seed)
        cand = np.sort(rng.choice(cand, min(cand.size, 200000), replace=False)) if cand.size else cand
        if cand.size:
            Pp = np.maximum(P_prior[cand], 1e-12)
            data["prior"] = {"g_feat": t(fv.rows(cand)), "g_prior": t(np.log(Pp)), "P_prior": t(Pp)}
        rec["prior_gaussians"] = int(cand.size)
    res = SH.train_semantic_head(data, hc, seed, log)
    scorer.W, scorer.b = res["W"], res["b"]
    rec.update(history=res["history"], best=res["best"], trainable_parameters=res["trainable_parameters"],
               W_norm=float(np.linalg.norm(res["W"])), b=res["b"].tolist(), seed=seed,
               selection="deterministic early stopping on the reference's validation blocks (same image; not "
                         "held-out scene validation)")
    return rec, ref_mass, direct


def _view_votes(out, space, g_hash, c_hash, cams, gaussians, cfg, scorer, cls, log):
    """Per-view class votes of the retained observations (same scorer as the Gaussians)."""
    from fruit3dgspp.reasoning.semantic_debug import ViewConsistency
    from fruit3dgspp.semantic_debugger import consistency_views
    acc = ViewConsistency(cls, 1.0, num_classes=len(SC.CLASS_NAMES))
    gen = consistency_views(out, space, g_hash, c_hash, cams, gaussians, cfg,
                            cfg["semantic_debugger"]["consistency_source"], log)
    from fruit3dgspp.progress import memory_note
    bar = progress(gen, "[semantic-fit] view votes", total=len(cams), unit="view")
    for name, ids, mass, feats in bar:
        ids, mass = np.asarray(ids), np.asarray(mass)
        for s in range(0, len(ids), 200000):                 # bounded [chunk, D] scorer temporaries
            Pf = scorer.all(np.asarray(feats[s:s + 200000], np.float32))[4]
            ok = np.all(np.isfinite(Pf), axis=1)
            acc.add_prob(ids[s:s + 200000][ok], Pf[ok], mass[s:s + 200000][ok])
        bar.set_postfix_str("{} observations | {}".format(len(ids), memory_note()))
        del feats
    r = acc.result()
    n = np.maximum(r["num_views"], 1)[:, None]
    return {"num_views": r["num_views"], "agreement_rate": r["agreement_rate"].astype(np.float32),
            "mean_prob": np.where(r["num_views"][:, None] > 0, acc.p1 / n, np.nan).astype(np.float32),
            "prob_var": r["prob_var"].astype(np.float32)}


def _multiscale_fusion(out, cfg, scorer, fv_primary, P_primary, g_hash, c_hash, cams, gaussians, log):
    """Opt-in M1 fusion (reasoning.multiscale_semantics): every listed scale scored with the same text scorer,
    optionally the pooled per-view observation scores, then a reliability-weighted convex log pool.

    Args:
        scorer: the zero-shot Scorer of the primary space (its text vectors apply to every scale: one frozen token
            space); fv_primary / P_primary: field and probabilities of semantic_field.feature_scale (reused, not
            rescored).
    Returns:
        (P_fused [N, 4], valid [N] (any source with evidence), n_views [N] (max over the valid scales), n_eff [N] or
         None, arrays {name: [N, ...]} for semantic_field.npz, record for semantic.json).
    """
    from fruit3dgspp.features.encoders import language_space_id, space_scale
    from fruit3dgspp.features.field_access import load_field_view
    from fruit3dgspp.reasoning import multiscale_semantics as MS
    sf = cfg["semantic_field"]
    rel, mode = sf["reliability"], sf["fusion_mode"]
    patch = cfg["features"]["language_patch_source"]
    scales = list(sf["feature_scales"] or [sf["feature_scale"]])
    N = len(fv_primary.valid)
    logits, weights, names, arrays, space_ids = [], [], [], {}, []
    nv = np.zeros(N, np.int64)
    valid_any = np.zeros(N, bool)
    rec = {"mode": mode, "scales": scales, "reliability": rel, "lambda_view": sf["lambda_view"],
           "view_evidence": bool(sf["view_evidence_fusion"]), "per_scale": {},
           "rule": "convex log pool of class-centred log-probabilities (reasoning.multiscale_semantics); "
                   "sources share evidence, so they are pooled, not multiplied; uncalibrated relative scores"}
    for s in scales:
        space_s = language_space_id(patch, s)
        if s == sf["feature_scale"]:
            fv, P = fv_primary, P_primary
        else:
            fv = load_field_view(out, space_s, g_hash, c_hash, cfg, mmap=True)
            if space_scale(fv.space_id)[0] != space_scale(fv_primary.space_id)[0]:
                raise ValueError("scale {} field {} is not a sampling of the primary space".format(s, fv.space_id))
            P = scorer.text(fv.text_cos(scorer.T, chunk=32768, desc="[semantic-fit] text scores scale {}".format(s)))[1]
        r = MS.lift_reliability(fv.valid, fv.support, fv.n_views, fv.dispersion, rel, mode)
        c_s, st_s, m_s = SC.class_status(P, fv.valid, fv.n_views, sf["min_views"], sf["min_margin"])
        arrays.update({"p_s{}".format(s): P.astype(np.float32), "class_s{}".format(s): c_s,
                       "status_s{}".format(s): st_s, "margin_s{}".format(s): m_s.astype(np.float32),
                       "reliability_s{}".format(s): r.astype(np.float32),
                       "valid_s{}".format(s): np.asarray(fv.valid, bool)})
        logits.append(MS.centred_logprob(P))
        weights.append(r)
        names.append("scale{}".format(s))
        space_ids.append(fv.space_id)
        valid_any |= np.asarray(fv.valid, bool)
        nv = np.maximum(nv, np.where(fv.valid, np.asarray(fv.n_views, np.int64), 0))
        rec["per_scale"][str(s)] = {"space_id": fv.space_id, "valid": int(np.sum(fv.valid)),
                                    "reliability_quantiles": MS.quantiles(r[fv.valid]),
                                    "classes": {n: int((c_s == k).sum()) for k, n in enumerate(SC.CLASS_NAMES)},
                                    "unknown": int((c_s < 0).sum())}
        log("[semantic-fit] fusion source scale {} ({}): classes {}, unknown {}".format(
            s, fv.space_id, rec["per_scale"][str(s)]["classes"], rec["per_scale"][str(s)]["unknown"]))
    n_eff = None
    if sf["view_evidence_fusion"]:
        ev, vspace = _weighted_view_evidence(out, cfg, scorer, g_hash, c_hash, cams, gaussians, N, log)
        rv = MS.view_reliability(ev, rel, mode)
        # weighted mean of per-view log p, class-centred (rows without evidence stay NaN)
        logits.append(ev["logp"] - ev["logp"].mean(axis=1, keepdims=True))
        weights.append(float(sf["lambda_view"]) * rv)
        names.append("per_view")
        n_eff = ev["n_eff"]
        valid_any |= ev["weight"] > 0
        arrays.update({"view_prob": ev["prob"].astype(np.float32), "view_weight": ev["weight"].astype(np.float32),
                       "view_n_eff": ev["n_eff"].astype(np.float32), "view_n_views": ev["n_views"].astype(np.int32),
                       "view_disagreement": ev["disagreement"].astype(np.float32),
                       "reliability_view": rv.astype(np.float32)})
        rec["per_view"] = {"space_id": vspace, "gaussians_with_evidence": int((ev["weight"] > 0).sum()),
                           "reliability_quantiles": MS.quantiles(rv[ev["weight"] > 0]),
                           "n_eff_quantiles": MS.quantiles(ev["n_eff"][ev["weight"] > 0])}
    P, total, share = MS.fuse(logits, weights)
    arrays["fusion_weight_total"] = total.astype(np.float32)
    arrays["fusion_share"] = share.astype(np.float32)          # [S, N] in source order (record "sources")
    rec.update(sources=names, space_ids=space_ids, weight_total_quantiles=MS.quantiles(total[total > 0]),
               mean_share_per_source={n: float(share[k][total > 0].mean()) if (total > 0).any() else None
                                      for k, n in enumerate(names)},
               fused_valid=int((total > 0).sum()))
    return P, (total > 0) & valid_any, nv, n_eff, arrays, rec


def _weighted_view_evidence(out, cfg, scorer, g_hash, c_hash, cams, gaussians, N, log):
    """WeightedViewEvidence of the per-view observations at semantic_field.view_evidence_scale -> (result, space)."""
    from fruit3dgspp.features.encoders import language_space_id
    from fruit3dgspp.progress import memory_note
    from fruit3dgspp.reasoning.multiscale_semantics import WeightedViewEvidence
    from fruit3dgspp.semantic_debugger import consistency_views
    sf = cfg["semantic_field"]
    space = language_space_id(cfg["features"]["language_patch_source"], sf["view_evidence_scale"])
    acc = WeightedViewEvidence(N)
    gen = consistency_views(out, space, g_hash, c_hash, cams, gaussians, cfg,
                            cfg["semantic_debugger"]["consistency_source"], log)
    bar = progress(gen, "[semantic-fit] per-view evidence ({})".format(space), total=len(cams), unit="view")
    for name, ids, mass, feats in bar:
        ids, mass = np.asarray(ids), np.asarray(mass)
        for s in range(0, len(ids), 200000):                 # bounded [chunk, D] scorer temporaries
            Pf = scorer.all(np.asarray(feats[s:s + 200000], np.float32))[4]
            acc.add(ids[s:s + 200000], Pf, mass[s:s + 200000])
        bar.set_postfix_str("{} observations | {}".format(len(ids), memory_note()))
        del feats
    return acc.result(), space


def scorer_from_record(out, cfg, srec):
    """Zero-shot text Scorer of a finished semantic field, rebuilt from its record and the stored text vectors.

    Refuses a field with a reference (its prototypes / head are not stored) and a configuration whose prompt
    families no longer match the record (the scores would not be the field's).
    """
    from fruit3dgspp import pipeline as P
    from fruit3dgspp.features.encoders import language_space_id
    if srec.get("reference"):
        raise ValueError("direct proposal scoring is zero-shot only: semantic field {} has a reference whose "
                         "prototypes / head are not stored".format(srec.get("semantic_id")))
    sf = cfg["semantic_field"]
    families = SC.fill_prompts(SC.active_families(sf), srec["fruit_type"])
    if families != srec["prompts"]:
        raise ValueError("semantic_field.prompts differ from those of semantic field {}".format(srec["semantic_id"]))
    prompts = SC.all_prompts(families)
    text = P._load_text(out, language_space_id(cfg["features"]["language_patch_source"]), prompts, verbatim=True)
    T = np.asarray(text.vectors, np.float32)[[text.labels.index(p) for p in prompts]]
    fam = SC.family_index(SC.active_families(sf), srec["fruit_type"], prompts)
    pool_t = srec.get("pooling_temperature", sf["pooling_temperature"])
    return Scorer(T, fam, float(srec["tau"]), {"text_pooling": srec["text_pooling"], "pooling_temperature": pool_t})


def light_subset_masks(semantic_class):
    """The light 3DGS exports of an extraction: [(file name, [N] bool mask)] from its final classes.

    fruit_only.ply = target_fruit (object members carry target_fruit, plus unassigned known fruit);
    foreground_only.ply = target_fruit, leaf or wood. Unknown (-1) and background Gaussians are in neither.
    """
    c = np.asarray(semantic_class)
    fg_ids = [SC.CLASS_IDS[k] for k in ("target_fruit", "leaf", "wood")]
    return [("fruit_only.ply", c == SC.TARGET), ("foreground_only.ply", np.isin(c, fg_ids))]


def add_instance_fields_to_outputs(odir):
    """Write instance_id into fruit_only.ply and foreground_only.ply of an existing extraction, in place.

    For folders made before the extraction wrote the field into these light exports (scene_labeled.ply and
    fruits/fruit_<k>.ply always carried it). Reads <odir>/object_labels.npz (instance_id, semantic_class),
    checks each file's vertex count against its light_subset_masks definition before anything is written,
    and appends export.instance_fields, the field a new extraction writes. Missing files are skipped; no
    other property changes.

    Returns:
        {file name: vertex count} of the updated files.
    """
    from plyfile import PlyData
    from fruit3dgspp.export import add_fields_to_ply, instance_fields
    lab = np.load(os.path.join(odir, "object_labels.npz"))
    f_all = instance_fields(lab["instance_id"])
    jobs = [(os.path.join(odir, name), m) for name, m in light_subset_masks(lab["semantic_class"])
            if os.path.isfile(os.path.join(odir, name))]
    for p, m in jobs:                                 # validate everything before the first write
        n = PlyData.read(p).elements[0].count
        if n != int(m.sum()):
            raise ValueError("{} has {} vertices, its definition selects {}".format(p, n, int(m.sum())))
    return {os.path.basename(p): add_fields_to_ply(p, [(k, a[m]) for k, a in f_all]) for p, m in jobs}


def _semantic_ply(path, gaussians, cls, P, status, sf):
    """Gaussian centres coloured by class (unknown colour for -1) with probabilities and status."""
    from plyfile import PlyData, PlyElement
    from fruit3dgspp.reconstruction import scene_geometry_arrays
    xyz = scene_geometry_arrays(gaussians)["means"]
    pal = np.array([sf["colors"][c] for c in SC.CLASS_NAMES] + [sf["colors"]["unknown"]], np.uint8)
    col = pal[np.where(cls < 0, 4, cls)]
    dt = [("x", "f4"), ("y", "f4"), ("z", "f4"), ("red", "u1"), ("green", "u1"), ("blue", "u1"),
          ("class_id", "i1"), ("status", "i1")] + [("p_" + c, "f4") for c in SC.CLASS_NAMES]
    v = np.empty(len(xyz), dtype=dt)
    v["x"], v["y"], v["z"] = xyz[:, 0], xyz[:, 1], xyz[:, 2]
    v["red"], v["green"], v["blue"] = col[:, 0], col[:, 1], col[:, 2]
    v["class_id"], v["status"] = cls, status
    for k, c in enumerate(SC.CLASS_NAMES):
        v["p_" + c] = np.nan_to_num(P[:, k], nan=-1.0)
    PlyData([PlyElement.describe(v, "vertex")]).write(path)


def _reference_panel(sdir, image_path, fmap, scorer, tok, tvalid, labels, sf):
    """reference/<stem>_tokens.png: token argmax of the final scorer next to the label sets (diagnostic)."""
    from PIL import Image
    from fruit3dgspp import visualization as V
    from fruit3dgspp.features.extract import _load_rgb
    d = os.path.join(sdir, "reference")
    os.makedirs(d, exist_ok=True)
    rgb = _load_rgb(image_path)
    pal = np.array([sf["colors"][c] for c in SC.CLASS_NAMES], np.uint8)
    Pf = scorer.all(tok)[4]
    pred = np.where(tvalid, np.argmax(np.nan_to_num(Pf, nan=-1), axis=1), -1)
    a = V.caption(V.token_label_panel(rgb, fmap.grid, pred, pal),
                  "reference tokens: final class (FIT on training data)")
    lab = np.zeros(labels.shape + (3,), np.uint8)
    lab[labels >= 0] = (np.array([60, 60, 60]) + 40 * labels[labels >= 0, None] % 255).astype(np.uint8)
    b = V.caption(lab, "reference label sets (grey levels), black = void")
    Image.fromarray(np.concatenate([a, b], axis=1)[::2, ::2]).save(
        os.path.join(d, os.path.splitext(os.path.basename(image_path))[0] + "_tokens.png"))


# ------------------------------------------------------------------ object-extract

def load_semantic(out, sid):
    """(arrays dict, record) of a semantic-fit result."""
    d = semantic_dir(out, sid)
    rec = read_json(os.path.join(d, "semantic.json"))
    z = np.load(os.path.join(d, "semantic_field.npz"))
    return {k: z[k] for k in z.files}, rec


def stage_object_extract(dataset, geometry, out, cfg, semantic_id, object_id=None, resume=False):
    """Boundary graph + segmentation backend + objects + exports -> <out>/objects/<id>; see module docstring.

    resume: a finished extraction with the same input digest is reused as it is (nothing recomputed).
    """
    from fruit3dgspp import pipeline as P
    from fruit3dgspp.export import instance_fields, write_edge_ply, write_gaussian_subsets, write_object_plys
    from fruit3dgspp.features.encoders import VISUAL_SPACE_ID, space_scale
    from fruit3dgspp.features.field_access import load_field_view
    from fruit3dgspp.features.lifting import default_pipe
    from fruit3dgspp.geometry import object_graph as OG
    from fruit3dgspp.reasoning import object_segmentation as OS
    from fruit3dgspp.reasoning.instance_graph import orient_normals
    from fruit3dgspp.progress import phase
    from fruit3dgspp.reconstruction import checkpoint_ply_path, scene_geometry_arrays
    sem, srec = load_semantic(out, semantic_id)
    sc, ogc, oc = cfg["object_segmentation"], cfg["object_graph"], cfg["objects"]
    backend = sc["backend"]
    from fruit3dgspp.config import debug_count, debug_enabled, identity_section
    payload = {"version": OBJECTS_VERSION, "semantic_id": semantic_id, "semantic_digest": srec["input_digest"],
               "object_segmentation": sc, "object_graph": ogc, "objects": identity_section(cfg, "objects"),
               "graph": identity_section(cfg, "graph"), "seed": cfg["execution"]["seed"]}
    if backend == "mcm":                     # mcm-only identity: earlier backends keep their artifact ids
        payload.update(_mcm_payload(out, cfg))
    if backend == "mcm_grow":                # mcm_grow-only identity: parent digest + consumed file hashes
        payload.update(_grow_payload(out, cfg, semantic_id))
    if backend == "contrastive":             # contrastive-only identity: its settings + proposal cache digest
        payload.update(_contrastive_payload(out, cfg))
    if backend == "contrastive_mv":          # + its own settings and the embedding source file
        payload.update(_contrastive_mv_payload(out, cfg))
    digest = _digest(payload)
    oid = object_id or "obj_{}_{}".format(backend, digest[:10])
    odir = objects_dir(out, oid)
    _claim_id(os.path.join(odir, "objects.json"), digest, "object extraction")
    log = P.make_logger(out, "object_extract__" + oid)
    if resume and os.path.isfile(os.path.join(odir, "objects.json")):          # same digest (claim checked)
        log("[object-extract] {}: finished with the same inputs, reused (--resume)".format(oid))
        return {"status": "DONE", "reused": True, "object_id": oid, "semantic_id": semantic_id, "backend": backend,
                "output_dir": os.path.abspath(odir)}
    srefd = srec.get("reference")
    ref_labels, ref_files = None, []
    if srefd and srefd.get("camera") and ogc["reference_boundary"]:
        ref_labels, ref_files = read_reference_labels_checked(srefd)      # declared exception, before the audit
    with P._Stage(cfg) as entry:
        entry.update(object_id=oid, semantic_id=semantic_id, backend=backend)
        with P._audit(cfg) as hits:
            log("[object-extract] {} -> {} (backend {}, semantic field {})".format(geometry, odir, backend,
                                                                                    semantic_id))
            with phase("[object-extract] load frozen scene", log):
                scene, gaussians, cams, g_hash, c_hash = P._load_geometry(dataset, geometry, cfg, entry=entry)
            log("[object-extract] {} Gaussians, {} feature views; semantic classes {}".format(
                len(sem["class"]), len(cams), {n: int((sem["class"] == k).sum()) for k, n in
                                               enumerate(SC.CLASS_NAMES)}))
            if (g_hash, c_hash) != (srec["geometry_hash"], srec["camera_hash"]):
                raise ValueError("semantic field {} was computed on other geometry / cameras".format(semantic_id))
            try:
                with phase("[object-extract] load surface graph", log):
                    graph, gmeta = P.load_graph(out, g_hash, c_hash)
            except FileNotFoundError:
                if not ogc["build_if_missing"]:
                    raise
                log("[object-extract] no surface graph: running build-graph")
                r = P.stage_build_graph(dataset, geometry, out, cfg)
                if r["status"] != "DONE":
                    raise RuntimeError("build-graph failed: {}".format(r.get("reason")))
                graph, gmeta = P.load_graph(out, g_hash, c_hash)
            # opt-in DINO edge cue from configurable scales / compressed variant (cached, hash-checked); the stored
            # cue is used unchanged with the default [1] / full
            vcue = P.graph_feature_cues(out, cfg, g_hash, c_hash, graph, log)
            if vcue is not None:
                graph["v"], graph["v_valid"] = vcue["v"], vcue["v_valid"]
                entry["graph_feature_cues"] = vcue["record"]
            geo = scene_geometry_arrays(gaussians)
            N = len(geo["means"])
            nrm = np.nan_to_num(graph["node_normal"])
            centers = np.stack([c.camera_center.detach().cpu().numpy() for c in cams]).astype(np.float64)
            view_index, vf0 = None, None
            try:
                vf0 = load_field_view(out, VISUAL_SPACE_ID, g_hash, c_hash, cfg, mmap=True)
                if vf0.best_view is not None and vf0.meta.get("camera_order") == [c.image_name for c in cams]:
                    view_index = vf0.best_view
            except FileNotFoundError:
                pass
            gi, gj = graph["i"], graph["j"]
            with phase("[object-extract] edge cues on {} graph edges".format(len(gi)), log):
                oriented, unamb, orient_info = orient_normals(geo["means"], nrm, centers, view_index)
                reliable = graph["node_reliable"].astype(bool) & unamb
                cues = OG.edge_cues(graph, geo["means"], geo["covariance"], oriented, reliable, ogc)
                w, adiag = OG.edge_affinity(cues, ogc)
            ref_cut = None
            pipe = default_pipe()
            if ref_labels is not None:
                ref_cut = _reference_cut(srefd, ref_labels, cams, scene, cfg, gaussians, pipe, graph, gi, gj)
            status, flags, thr = OG.boundary_evidence(cues, ogc, ref_cut)
            log("[object-extract] boundary status of edges: {}".format(
                {OG.STATUS[k]: int((status == k).sum()) for k in OG.STATUS}))
            Pf = sem["p_final"].astype(np.float64)
            cls = sem["class"].astype(np.int64)
            valid = sem["valid"].astype(bool)
            nv = sem["n_views"]
            reason = np.zeros(N, np.int8)
            sinfo = {}
            target = cls == SC.TARGET
            labels_sem = cls.copy()
            if backend == "legacy_cc":
                from fruit3dgspp.geometry.neighbors import radius_knn_edges
                from fruit3dgspp.reasoning.instance import connected_component_instances
                e = radius_knn_edges(geo["means"], sc["legacy_k_neighbors"], sc["legacy_radius_factor"], False)
                inst = connected_component_instances(N, e["i"], e["j"], target, sc["min_object_gaussians"])
                sinfo["legacy_graph_edges"] = int(len(e["i"]))
            elif backend == "boundary_cc":
                inst = OS.boundary_filtered_components(N, gi, gj, status, target, sc["min_object_gaussians"])
            elif backend == "mcm":
                # region association + voting replaces instance discovery (no seeded Potts / joint search first)
                from fruit3dgspp.reasoning import mcm_instances as MI
                mres = MI.extract_mcm_instances(dataset, out, cfg, srec, sem, cams, gaussians, pipe,
                                                graph["node_h"], log, graph_edges=(gi, gj, status),
                                                checkpoint=(MI.view_checkpoint_dir(out, oid), digest))
                inst, labels_sem, reason = mres["instance"], mres["semantic_class"], mres["reason"]
                target = labels_sem == SC.TARGET
                sinfo = mres["info"]
            elif backend == "mcm_grow":
                # competitive growth of a finished mcm extraction's cores over stored artifacts (no rendering)
                from fruit3dgspp.reasoning import seeded_region_growth as SRG
                parent = SRG.load_verified_mcm_parent(
                    objects_dir(out, cfg["region_growth"]["seed_object_id"]), semantic_id, sem["class"], g_hash,
                    c_hash, os.path.join(out, "provenance", "file_sha256.json"),
                    with_instance_affinity=bool(cfg["region_growth"]["instance_affinity_enabled"]
                                                or cfg["region_growth"]["reconcile_cores"]), n_edges=len(gi))
                field = vf0 if (vf0 is not None and vf0.space_id == srec.get("space_id")) else None
                if field is None and srec.get("space_id") and srec["space_id"] != VISUAL_SPACE_ID \
                        and space_scale(srec["space_id"])[0] == VISUAL_SPACE_ID:
                    # the semantic field scored a finer (".local<s>") sampling of the visual space: grow on that field
                    field = load_field_view(out, srec["space_id"], g_hash, c_hash, cfg, mmap=True)
                if vcue is not None:
                    # the same feature choice as the edge cue for the core descriptors (spec M2): first listed scale
                    field = vcue["prototype_field"]
                gres = SRG.grow_instances(parent, sem, gi, gj, geo["means"], graph["node_h"], cues, status, field,
                                          cfg, log=log)
                inst, labels_sem, reason = gres["instance_id"], gres["semantic_class"], gres["reason"]
                target = labels_sem == SC.TARGET
                sinfo = gres["info"]
            elif backend == "contrastive":
                # per-Gaussian features trained on the SAM proposals of every view replace region association
                from fruit3dgspp.reasoning import contrastive_instances as CI
                cres = CI.extract_contrastive_instances(dataset, out, cfg, srec, sem, cams, gaussians, pipe,
                                                        geo["means"], log)
                inst, labels_sem, reason = cres["instance"], cres["semantic_class"], cres["reason"]
                target = labels_sem == SC.TARGET
                sinfo = cres["info"]
            elif backend == "contrastive_mv":
                # signed graph of embedding cosine, local distance and multi-view proposal evidence
                from fruit3dgspp.reasoning import contrastive_mv as CMV
                cres = CMV.extract_contrastive_mv_instances(dataset, out, cfg, srec, sem, cams, gaussians, pipe,
                                                            geo["means"], g_hash, c_hash, log)
                inst, labels_sem, reason = cres["instance"], cres["semantic_class"], cres["reason"]
                target = labels_sem == SC.TARGET
                sinfo = cres["info"]
            else:
                labels_sem, reason, sinfo = OS.seeded_potts(Pf, cls, valid, nv, gi, gj, w, status, sc, log=log)
                target = labels_sem == SC.TARGET
                inst = OS.boundary_filtered_components(N, gi, gj, status, target, sc["min_object_gaussians"])
            hyp_rec, fragment = None, np.full(N, -1, np.int64)
            if backend == "joint":
                inst, hyp_rec, fragment = _joint_objects(geo, oriented, reliable, gi, gj, w, status, target, cfg, log)
            # objects too small are unresolved (kept in the scene with their class, never deleted)
            too_small = target & (inst < 0)
            log("[object-extract] backend {}: {} objects, sizes {}".format(
                backend, int(inst.max()) + 1 if (inst >= 0).any() else 0,
                np.bincount(inst[inst >= 0]).tolist() if (inst >= 0).any() else []))
            with phase("[object-extract] object geometry (observed surface, inferred shape)", log):
                objects = _object_geometry(geo["means"], inst, oc)
            with phase("[object-extract] free-space checks", log):
                fs = _free_space_checks(objects, cams, gaussians, pipe, oc, log)
            with phase("[object-extract] per-camera visibility of objects", log):
                vis = _visibility(cams, gaussians, pipe, graph["node_h"], cfg["graph"], inst)
            entry.update(P._check_unchanged(cfg, gaussians, cams, g_hash, c_hash))
        entry["mask_files_opened"] = list(hits)
        entry["reference_label_files_opened"] = ref_files
        if backend == "mcm":                 # generated artifacts, logged with hash and origin (not masks)
            entry["generated_region_files_opened"] = mres["files"]
        if backend in ("contrastive", "contrastive_mv"):   # generated proposal files with hash and origin
            entry["generated_region_files_opened"] = cres["files"]
        if backend == "mcm_grow":            # parent artifacts (generated, hashed), never masks
            entry["parent_object_id"] = parent["object_id"]
            entry["parent_files_opened"] = parent["files"]
        membership = np.where(inst >= 0, np.where(valid, 1, 2), 0).astype(np.int8)
        ply, _ = checkpoint_ply_path(geometry, cfg["geometry"]["iteration"])
        os.makedirs(odir, exist_ok=True)
        inst_f = instance_fields(inst)                # instance_id, in every PLY of the extraction
        fields = [("semantic_class", labels_sem.astype(np.int8)), ("semantic_status", sem["status"].astype(np.int8)),
                  ("unresolved_reason", reason.astype(np.int8))] + inst_f + [("membership", membership)] + \
                 [("p_" + c, np.nan_to_num(Pf[:, k], nan=-1.0).astype(np.float32))
                  for k, c in enumerate(SC.CLASS_NAMES)]
        log("[object-extract] writing outputs to {}".format(odir))
        p_scene, p_fruits = write_object_plys(ply, odir, fields, inst)
        # default light 3DGS exports from the extraction's final classes (original attributes + instance_id)
        subsets = write_gaussian_subsets(ply, odir, light_subset_masks(labels_sem), fields=inst_f)
        for name, r in subsets.items():
            log("[object-extract] {}: {} of {} Gaussians, {:.1f} MB".format(r["path"], r["gaussians"], N,
                                                                             r["bytes"] / 2 ** 20))
        np.savez(os.path.join(odir, "object_labels.npz"), instance_id=inst, semantic_class=labels_sem,
                 unresolved_reason=reason, membership=membership, fragment=fragment.astype(np.int32),
                 edge_status=status, edge_affinity=w.astype(np.float16))   # edges: graph/surface_graph.npz order
        roi = np.zeros(N, bool)
        roi[np.nonzero(target | (np.nan_to_num(Pf[:, SC.TARGET]) >= sc["roi_min_target_prob"]))[0]] = True
        roi = OG.hop_dilate(N, gi, gj, roi, 1)
        e_roi = roi[gi] & roi[gj]
        loc = np.full(N, -1, np.int64)
        loc[np.nonzero(roi)[0]] = np.arange(int(roi.sum()))
        if debug_enabled(cfg):                    # visual debug only (--debug)
            os.makedirs(os.path.join(odir, "graph"), exist_ok=True)
            write_edge_ply(os.path.join(odir, "graph", "roi_edges.ply"), geo["means"][roi], loc[gi[e_roi]],
                           loc[gj[e_roi]],
                           [("status", status[e_roi].astype(np.int8)), ("affinity", w[e_roi].astype(np.float32))],
                           [("gaussian_id", np.nonzero(roi)[0].astype(np.int32)),
                            ("semantic_class", labels_sem[roi].astype(np.int8)),
                            ("instance_id", inst[roi].astype(np.int32))])
        if hyp_rec is not None:
            write_json(os.path.join(odir, "hypotheses.json"), hyp_rec)
        metric = bool(cfg["geometry"]["metric_validated"])
        recs = []
        for k, ob in objects.items():
            ob.update(free_space=fs.get(k), visibility_per_camera=vis.get(k), fruit_ply=p_fruits.get(k),
                      flags=_flags(ob, metric, fs.get(k)))
            recs.append(ob)
        bstat = {OG.STATUS[k]: int((status == k).sum()) for k in OG.STATUS}
        codes = OS.UNRESOLVED_REASONS
        if backend == "mcm":
            from fruit3dgspp.reasoning import mcm_instances as MI
            codes = MI.UNRESOLVED_REASONS
            MI.write_mcm_diagnostics(odir, mres, sem["class"], cfg["semantic_field"]["colors"],
                                     debug_count(cfg, cfg["mcm"]["export_views"]))
        if backend == "contrastive":
            from fruit3dgspp.reasoning import contrastive_instances as CI
            codes = CI.UNRESOLVED_REASONS
            np.savez(os.path.join(odir, "contrastive_features.npz"), gaussian_id=cres["fruit_idx"],
                     features=cres["features"].astype(np.float16))
        if backend == "contrastive_mv":
            from fruit3dgspp.reasoning import contrastive_partition as CP
            codes = CP.REASONS
            np.savez(os.path.join(odir, "contrastive_features.npz"), gaussian_id=cres["fruit_idx"],
                     features=cres["features"].astype(np.float16))
            for name, arrs in cres["arrays"].items():
                np.savez(os.path.join(odir, name + ".npz"), **{k: v for k, v in arrs.items() if v is not None})
        if backend == "mcm_grow":
            codes = SRG.GROW_REASONS
            SRG.write_growth_diagnostics(odir, gres, geo["means"], {
                "object_id": oid, "parent_object_id": parent["object_id"], "parent_digest": parent["digest"],
                "parent_files": parent["files"], "parent_checks": parent["checks"], "semantic_id": semantic_id,
                "semantic_digest": srec["input_digest"], "geometry_hash": g_hash, "camera_hash": c_hash,
                "graph": {"diagnostics": gmeta.get("diagnostics"), "config": gmeta.get("config")},
                "region_growth": cfg["region_growth"], "grow_version": SRG.GROW_VERSION,
                "feature_space": None if field is None else field.space_id,
                "mask_files_opened": list(hits), "note": "proposal-assisted (MCM parent), annotation-free"},
                bool(cfg["region_growth"]["export_debug"]) and debug_enabled(cfg))
        summary = {"objects_version": OBJECTS_VERSION, "object_id": oid, "input_digest": digest, "backend": backend,
                   "semantic_id": semantic_id, "semantic_arm": srec.get("arm"), "geometry_hash": g_hash,
                   "camera_hash": c_hash, "units": "metres (validated)" if metric else
                   "reconstruction units (metric scale NOT validated)",
                   "predicted_unique_objects": len(recs), "objects": recs,
                   "unresolved": {"target_gaussians_without_object": int(too_small.sum()),
                                  "reasons": {codes[k]: int((reason == k).sum()) for k in codes if k}},
                   "segmentation": sinfo, "graph": {"surface_graph": gmeta.get("diagnostics"), "affinity": adiag,
                                                    "boundary_status": bstat, "boundary_thresholds": thr,
                                                    "boundary_cue_counts": {k: int(v.sum()) for k, v in flags.items()},
                                                    "normal_orientation": orient_info,
                                                    "feature_cue": entry.get("graph_feature_cues") or
                                                    "stored build-graph cue (scale 1, full field)"},
                   "gaussian_subsets": dict(subsets, definition={
                       "fruit_only.ply": "final semantic_class == target_fruit (object members + unassigned "
                                         "known fruit)",
                       "foreground_only.ply": "final semantic_class in {target_fruit, leaf, wood}",
                       "format": "checkpoint 3DGS vertex records (original properties unchanged), checkpoint "
                                 "order, then instance_id (int32, -1 = in no object); background and unknown (-1) "
                                 "excluded"}),
                   "membership_codes": MEMBERSHIP, "unresolved_codes": codes,
                   "edge_status_codes": OG.STATUS,
                   "note": "objects are subsets of the original Gaussians (observed surfaces); fitted shapes are "
                           "INFERRED and kept separate from observed geometry"}
        write_json(os.path.join(odir, "objects.json"), summary)
        n_ov = debug_count(cfg, oc["export_views"])
        if n_ov > 0:
            _object_views(odir, cams[:n_ov], gaussians, pipe, inst)
        log("[object-extract] {}: {} objects ({}), unresolved target Gaussians {}".format(
            oid, len(recs), backend, int(too_small.sum())))
        entry["gaussian_subsets"] = {k: v["path"] for k, v in subsets.items()}
        entry.update(status="DONE", output_dir=os.path.abspath(odir), predicted_unique_objects=len(recs),
                     scene_ply=p_scene, boundary_status=bstat)
    P.record_stage(out, "object_extract/" + oid, entry)
    if backend == "mcm" and entry.get("status") == "DONE":
        from fruit3dgspp.reasoning import mcm_instances as MI
        MI.remove_view_checkpoint(MI.view_checkpoint_dir(out, oid), log)   # finished: the views are in odir
    return entry


def _grow_payload(out, cfg, semantic_id):
    """Input-digest entries of backend mcm_grow: growth settings with the concrete parent id, parent digest,
    sha256 of the consumed parent files and of the stored graph, growth version.

    region_growth.seed_object_id `latest` resolves (run_ids) to the newest finished mcm extraction of the same
    semantic field and is replaced in cfg by the concrete id (logged). An mcm_grow artifact is never a parent.
    """
    from fruit3dgspp import run_ids
    from fruit3dgspp.pipeline import graph_dir
    from fruit3dgspp.provenance import file_fingerprint
    from fruit3dgspp.reasoning.seeded_region_growth import GROW_VERSION
    rg = cfg["region_growth"]
    if not rg["seed_object_id"]:
        raise ValueError("object-extract with backend mcm_grow needs region_growth.seed_object_id=<obj_mcm_id> "
                         "(or latest)")
    sid = run_ids.resolve(out, "objects", rg["seed_object_id"], semantic_id=semantic_id, backend="mcm",
                          flag="region_growth.seed_object_id")
    rg["seed_object_id"] = sid
    pdir = objects_dir(out, sid)
    rec = read_json(os.path.join(pdir, "objects.json"))
    if rec.get("backend") != "mcm":
        raise ValueError("region_growth.seed_object_id {} is a {} extraction, not mcm".format(sid, rec.get("backend")))
    memo = os.path.join(out, "provenance", "file_sha256.json")
    files = {n: file_fingerprint(os.path.join(pdir, n), memo) for n in (
        "objects.json", "object_labels.npz", "mcm/votes.npz", "mcm/regions_global.json", "mcm/association_edges.npz")}
    graph = {n: file_fingerprint(os.path.join(graph_dir(out), n), memo) for n in ("surface_graph.json",
                                                                                 "surface_graph.npz")}
    if rg["instance_affinity_enabled"] or rg["reconcile_cores"]:
        p = os.path.join(pdir, "mcm", "instance_affinity.npz")
        if not os.path.isfile(p):
            raise ValueError("region_growth.instance_affinity_enabled / reconcile_cores need the parent's "
                             "mcm/instance_affinity.npz: rerun the parent with mcm.instance_affinity=true")
        files["mcm/instance_affinity.npz"] = file_fingerprint(p, memo)
    from fruit3dgspp.config import identity_section
    return {"region_growth": identity_section(cfg, "region_growth", dict(rg)), "grow_version": GROW_VERSION,
            "parent_digest": rec.get("input_digest"), "parent_files_sha256": files, "graph_files_sha256": graph}


def _mcm_payload(out, cfg):
    """Input-digest entries of backend mcm: extraction settings (not the SAM ones), proposal cache digest, version."""
    from fruit3dgspp.features.mcm_regions import SAM_SETTINGS, load_regions
    from fruit3dgspp.reasoning.mcm_instances import MCM_VERSION
    mc = cfg["mcm"]
    if not mc["region_id"]:
        raise ValueError("object-extract with backend mcm needs proposals: --region-id <reg_id> | latest "
                         "(run propose-regions first)")
    _, man = load_regions(out, mc["region_id"])
    from fruit3dgspp.config import identity_section
    sam_only = set(SAM_SETTINGS) | {"sam_checkpoint", "sam_repo", "sam_device"}
    return {"mcm": identity_section(cfg, "mcm", {k: v for k, v in mc.items() if k not in sam_only}),
            "mcm_version": MCM_VERSION, "region_digest": man["input_digest"]}


def _contrastive_payload(out, cfg):
    """Input-digest entries of backend contrastive: its settings, the proposal cache digest, the version."""
    from fruit3dgspp.config import identity_section
    from fruit3dgspp.features.mcm_regions import load_regions
    from fruit3dgspp.reasoning.contrastive_instances import CONTRASTIVE_VERSION
    if not cfg["mcm"]["region_id"]:
        raise ValueError("object-extract with backend contrastive needs proposals: --region-id <reg_id> | latest "
                         "(run propose-regions first)")
    _, man = load_regions(out, cfg["mcm"]["region_id"])
    return {"contrastive_instances": identity_section(cfg, "contrastive_instances"),
            "contrastive_version": CONTRASTIVE_VERSION, "region_id": cfg["mcm"]["region_id"],
            "region_digest": man["input_digest"]}


def _contrastive_mv_payload(out, cfg):
    """Input-digest entries of backend contrastive_mv: both instance sections, the proposal cache digest, the
    embedding source file digest and the module versions."""
    from fruit3dgspp.config import identity_section
    from fruit3dgspp.reasoning import contrastive_mv as CMV
    from fruit3dgspp.reasoning.contrastive_partition import PARTITION_VERSION
    from fruit3dgspp.reasoning.instance_pair_evidence import EVIDENCE_VERSION
    from fruit3dgspp.reasoning.signed_affinity import AFFINITY_VERSION
    pay = _contrastive_payload(out, cfg)
    mv = cfg["contrastive_mv"]
    src = mv["embedding_source"]
    if src:
        d = objects_dir(out, src) if src.startswith("obj_") else CMV.embeddings_dir(out, src)
        f = "contrastive_features.npz" if src.startswith("obj_") else "contrastive_embeddings.npz"
        if not os.path.isfile(os.path.join(d, f)):
            raise ValueError("contrastive_mv.embedding_source {}: {} not found".format(src, os.path.join(d, f)))
        pay["embedding_source_sha256"] = CMV._sha256(os.path.join(d, f))
    pay.update(contrastive_mv=identity_section(cfg, "contrastive_mv"), versions={
        "mv": CMV.MV_VERSION, "evidence": EVIDENCE_VERSION, "affinity": AFFINITY_VERSION,
        "partition": PARTITION_VERSION, "pairs": CMV.PAIRS_VERSION, "embedding": CMV.EMBEDDING_VERSION})
    cr = cfg["contact_refine"]
    if cr["evidence_mode"] != "legacy" or cr["enabled"]:   # opt-in: absent from the id of every other run
        from fruit3dgspp.reasoning.contact_refinement import CONTACT_VERSION
        from fruit3dgspp.reasoning.interior_evidence import INTERIOR_VERSION
        pay["contact_refine"] = identity_section(cfg, "contact_refine")
        pay["versions"].update(contact=CONTACT_VERSION, interior=INTERIOR_VERSION)
    return pay


def read_reference_labels_checked(srefd):
    """(labels, sets) of a semantic field's reference, refusing a label file changed since semantic-fit."""
    from fruit3dgspp.features.reference_labels import read_reference_labels
    from fruit3dgspp.io import mask_access_audit, sha256_file
    with mask_access_audit(strict=False) as files:
        if sha256_file(srefd["label_path"]) != srefd["label_sha256"]:
            raise ValueError("reference label file changed since semantic-fit: {}".format(srefd["label_path"]))
        labels, sets, _, _ = read_reference_labels(srefd["label_path"], srefd["class_map"])
    return (labels, sets), list(dict.fromkeys(files))


def _reference_cut(srefd, ref_labels, cams, scene, cfg, gaussians, pipe, graph, gi, gj):
    """Reference-label boundary flags on reference-visible edges (registered one-shot reference)."""
    import torch
    from fruit3dgspp import pipeline as P
    from fruit3dgspp.features.reference_labels import labels_to_size
    from fruit3dgspp.geometry.object_graph import reference_boundary_flags
    from fruit3dgspp.geometry.surface_graph import front_visibility
    _, held, _ = P._view_split(scene, cfg)
    cam = {c.image_name: c for c in list(cams) + list(held)}[srefd["camera"]]
    labels, sets = ref_labels
    H, W = int(cam.image_height), int(cam.image_width)
    lab = labels_to_size(labels, H, W)
    ht = torch.from_numpy(np.nan_to_num(graph["node_h"], nan=0.0)).float().cuda()
    with torch.no_grad():
        front, px, py, _, _ = front_visibility(cam, gaussians, pipe, ht, float(cfg["graph"]["depth_tol"]),
                                               float(cfg["graph"]["acc_min"]))
    xi = torch.round(px).long().clamp(0, W - 1).cpu().numpy()
    yi = torch.round(py).long().clamp(0, H - 1).cpu().numpy()
    fr = front.cpu().numpy()
    pix = np.where(fr, lab[yi, xi], -1)
    return reference_boundary_flags(gi, gj, fr, pix, sets)


def _joint_objects(geo, oriented, reliable, gi, gj, w, status, target, cfg, log):
    """P7: fruit_objects.extract_objects on the accepted target Gaussians -> ([N] ids, hypotheses record)."""
    from fruit3dgspp.reasoning.fruit_objects import extract_objects
    N = len(target)
    idx = np.nonzero(target)[0]
    loc = np.full(N, -1, np.int64)
    loc[idx] = np.arange(idx.size)
    e = target[gi] & target[gj]
    res = extract_objects(geo["means"][idx], oriented[idx], reliable[idx], loc[gi[e]], loc[gj[e]], w[e], status[e],
                          cfg["objects"], seed=cfg["execution"]["seed"], log=log)
    inst = np.full(N, -1, np.int64)
    inst[idx] = res["object_id"]
    fragment = np.full(N, -1, np.int64)
    fragment[idx] = res["fragment"]
    from fruit3dgspp.reasoning.instance import drop_small
    inst = drop_small(inst, cfg["object_segmentation"]["min_object_gaussians"])

    def js(hs):
        """JSON form of (center, rotation, axes) shape hypotheses."""
        return [{"center": np.asarray(c).tolist(), "rotation": np.asarray(R).tolist(), "axes": np.asarray(a).tolist()}
                for c, R, a in hs]
    hyp = {"info": res["info"], "trace": res["trace"], "initial_hypotheses": js(res["initial_hypotheses"]),
           "final_hypotheses": js(res["hypotheses"]),
           "fragment_assignment": np.asarray(res["fragment_assignment"]).tolist(),
           "note": "initial hypotheses are every candidate fruit centre / shape (alternatives included); the "
                   "final ones survived the joint partition; objects (after the minimum size) are in objects.json; "
                   "per-Gaussian fragment ids are in object_labels.npz"}
    return inst, hyp, fragment


def _object_geometry(means, inst, oc):
    """{object id: record} with observed centroid / OBB and the fitted (inferred) shape, kept separate."""
    import tempfile
    from fruit3dgspp.export import inferred_shape_box, observed_obbs
    from fruit3dgspp.reasoning.fruit_objects import fit_shape, hypothesis_from_shape
    with tempfile.TemporaryDirectory() as td:
        boxes, _ = observed_obbs(means, inst, os.path.join(td, "obb.json"))
    out = {}
    for k in np.unique(inst[inst >= 0]):
        members = np.nonzero(inst == k)[0]
        X = means[members]
        shape = fit_shape(X, oc)
        out[int(k)] = {"object_id": int(k), "gaussian_ids": members.tolist(), "num_gaussians": int(members.size),
                       "observed_centroid": X.mean(0).tolist(), "observed_surface_obb": boxes.get(int(k)),
                       "shape": shape, "inferred_shape_box": inferred_shape_box(shape),
                       "physical_center_estimate": None if hypothesis_from_shape(shape) is None
                       else np.asarray(hypothesis_from_shape(shape)[0]).tolist()}
    return out


def _free_space_checks(objects, cams, gaussians, pipe, oc, log):
    """Inferred-surface samples that lie in OBSERVED free space (camera sees through them); downgrades shapes."""
    import torch
    from fruit3dgspp.geometry.surface_graph import project, rendered_depth
    from fruit3dgspp.reasoning.fruit_objects import fibonacci_directions, hypothesis_from_shape
    S = {}
    pts, owner = [], []
    for k, ob in objects.items():
        h = hypothesis_from_shape(ob["shape"])
        if h is None:
            continue
        c, R, a = h
        d = fibonacci_directions(int(oc["free_space_samples"]))
        pts.append(c + (d * a) @ R.T)
        owner.append(np.full(len(d), k))
    if not pts:
        return S
    X = torch.as_tensor(np.concatenate(pts), dtype=torch.float32, device="cuda")
    own = np.concatenate(owner)
    tol = {k: oc["free_space_tol_rel"] * float(np.exp(np.mean(np.log(hypothesis_from_shape(objects[k]["shape"])[2]))))
           for k in np.unique(own)}
    tol_t = torch.as_tensor(np.array([tol[o] for o in own]), dtype=torch.float32, device="cuda")
    n_ev = np.zeros(len(own))
    n_viol = np.zeros(len(own))
    for cam in progress(cams, "[object-extract] free-space checks", unit="view"):
        with torch.no_grad():
            D, A = rendered_depth(cam, gaussians, pipe)
            H, W = D.shape
            px, py, z = project(cam, X)
            xi, yi = torch.round(px).long(), torch.round(py).long()
            inside = (xi >= 0) & (xi < W) & (yi >= 0) & (yi < H) & (z > 0)
            xi, yi = xi.clamp(0, W - 1), yi.clamp(0, H - 1)
            d, acc = D[yi, xi], A[yi, xi]
            ev = inside & (acc >= 0.9)
            viol = ev & (d - z > tol_t)          # the observed surface lies BEHIND the inferred point: seen through
        n_ev += ev.cpu().numpy()
        n_viol += viol.cpu().numpy()
    for k in np.unique(own):
        m = own == k
        ev_k = float(n_ev[m].sum())
        frac = float(n_viol[m].sum() / ev_k) if ev_k else None
        rec = {"samples": int(m.sum()), "sample_views_with_evidence": int(ev_k), "violation_fraction": frac,
               "rule": "inferred surface point with rendered surface behind it (alpha >= 0.9) = observed free space; "
                       "radiance-field opacity is not definitive occupancy"}
        if frac is not None and frac > oc["max_free_space_violation"]:
            ob = objects[k]
            rec["downgraded_from"] = ob["shape"]["model"]
            ob["shape"]["model"] = "observed_only"
            ob["shape"]["reasons"].append("inferred shape contradicted by observed free space ({:.2f})".format(frac))
            ob["inferred_shape_box"] = None
            ob["physical_center_estimate"] = None
        S[int(k)] = rec
    return S


def _visibility(cams, gaussians, pipe, h, cfg_graph, inst):
    """{object id: {camera: front-visible member Gaussians}}."""
    import torch
    from fruit3dgspp.geometry.surface_graph import front_visibility
    out = {}
    ids = np.unique(inst[inst >= 0])
    if not ids.size:
        return out
    ht = torch.from_numpy(np.nan_to_num(h, nan=0.0)).float().cuda()
    for cam in progress(cams, "[object-extract] object visibility", unit="view"):
        with torch.no_grad():
            fr = front_visibility(cam, gaussians, pipe, ht, float(cfg_graph["depth_tol"]),
                                  float(cfg_graph["acc_min"]))[0].cpu().numpy()
        cnt = np.bincount(inst[(inst >= 0) & fr], minlength=int(ids.max()) + 1)
        for k in ids:
            out.setdefault(int(k), {})[cam.image_name] = int(cnt[k])
    return out


def _flags(ob, metric, fs):
    """Quality flags of one object record (observed-surface only, non-metric, shape underdetermined, ...)."""
    f = ["observed_surface_only_in_gaussians"]
    if not metric:
        f.append("non_metric")
    if ob["shape"]["model"] == "observed_only":
        f.append("shape_underdetermined")
    box = ob.get("observed_surface_obb")
    if box:
        e = np.asarray(box["extent"])
        if e[0] > 0 and (e[0] - e[1]) / e[0] < 0.1:
            f.append("obb_axes_1_2_ambiguous")
        if e[1] > 0 and (e[1] - e[2]) / e[1] < 0.1:
            f.append("obb_axes_2_3_ambiguous")
    if fs and fs.get("downgraded_from"):
        f.append("inferred_shape_rejected_by_free_space")
    return f


def _object_views(odir, cams, gaussians, pipe, inst):
    """views/<stem>.png: rendered object labels over the RGB render (supporting diagnostics only)."""
    from PIL import Image
    from fruit3dgspp import visualization as V
    d = os.path.join(odir, "views")
    os.makedirs(d, exist_ok=True)
    for cam in cams:
        rgb = V.render_rgb(cam, gaussians, pipe)
        img = V.render_label_colors(cam, gaussians, pipe, inst, rgb=rgb)
        Image.fromarray(V.caption(img, "{}: objects (diagnostic overlay)".format(cam.image_name))).save(
            os.path.join(d, os.path.splitext(cam.image_name)[0] + ".png"))


# ------------------------------------------------------------------ evaluate-3d

def stage_evaluate_3d(out, cfg, object_id, reference_3d=None, tolerances=(0.01, 0.02, 0.05)):
    """3D metrics of one object extraction, or NOT_EVALUATED without an independent 3D reference."""
    from fruit3dgspp import evaluation as E
    from fruit3dgspp import pipeline as P
    from fruit3dgspp.io import mask_access_audit
    odir = objects_dir(out, object_id)
    objs = read_json(os.path.join(odir, "objects.json"))
    lab = np.load(os.path.join(odir, "object_labels.npz"))
    m = {"object_id": object_id, "evaluation_version": E.EVALUATION_VERSION,
         "predicted_unique_objects": objs["predicted_unique_objects"], "units": objs["units"]}
    with P._Stage(cfg) as entry:
        if not reference_3d:
            m.update(status="NOT_EVALUATED", reason="no independent 3D reference given (needs per-Gaussian instance "
                     "ids of the same checkpoint and / or 3D centres from an independent source)")
        else:
            with mask_access_audit(strict=False) as files:
                gt = E.load_gt(reference_3d)
            m["reference"] = {"dir": os.path.abspath(reference_3d), "provenance": gt["provenance"],
                              "files_opened": list(files)}
            m["reference_status"] = ("verified annotations" if gt["provenance"].get("verified")
                                     else "UNVERIFIED reference: metrics measure agreement, not accuracy")
            if "gt_3d" in gt and "instance" in gt["gt_3d"]:
                g3 = gt["gt_3d"]
                if str(g3.get("geometry_hash", "")) != objs["geometry_hash"]:
                    raise ValueError("gt_3d.npz geometry_hash does not match the evaluated checkpoint")
                inst = lab["instance_id"]
                gi = np.asarray(g3["instance"]).astype(np.int64)
                if "labelled" in g3:
                    keep = np.asarray(g3["labelled"]).astype(bool)
                    inst, gi = np.where(keep, inst, -1), np.where(keep, gi, -1)
                m["instances_3d"] = dict(E.instance_metrics(inst, gi), elements="Gaussians of the same checkpoint "
                                         "(membership, not physical area)")
            else:
                m["instances_3d"] = {"status": "MISSING", "reason": "no gt_3d.npz instance ids"}
            if "centers" in gt:
                metric = bool(gt["centers"].get("metric")) and objs["units"].startswith("metres")
                tol = tuple(tolerances)
                fitted = [o["physical_center_estimate"] for o in objs["objects"] if o["physical_center_estimate"]]
                observed = [o["observed_centroid"] for o in objs["objects"]]
                m["centers_fitted"] = E.localization_metrics(fitted, gt["centers"]["centers"], tol, metric)
                m["centers_observed_centroid"] = E.localization_metrics(observed, gt["centers"]["centers"], tol, metric)
                m["centers_note"] = ("fitted physical centre (inferred) and observed-surface centroid are reported "
                                     "separately; objects without a justified fit have no physical centre")
            else:
                m["centers_fitted"] = {"status": "MISSING", "reason": "no gt_centers.json"}
            m["status"] = "EVALUATED"
        write_json(os.path.join(odir, "metrics_3d.json"), m)
        entry.update(status="DONE", object_id=object_id, result_status=m["status"])
    P.record_stage(out, "evaluate_3d/" + object_id, entry)
    return entry
