"""region-fruit stage: a semantic field whose fruit evidence comes from self-trained SAM-region decisions.

Input: a finished zero-shot semantic field (semantic-fit), the SAM proposals of its feature views (propose-regions)
and the cached tokens of the field's space. Output: a NEW semantic field <out>/semantics/<id> with the same
contract (semantic_field.npz + semantic.json), so propose-regions / object-extract / debug-field consume it
unchanged. Annotation-free: no mask or label file is read (the mask-access audit is active).

Steps (reasoning.region_fruit for the computations):
  pass 1, per view: render-grid proposals, the view's own token text log-probabilities (the source field's
          text scorer) and descriptors -> region evidence (cached per view under the SOURCE field, so another
          classifier setting reuses it);
  fit:    pseudo labels from the region text evidence of all views -> one class-balanced L2 logistic
          regression on the region descriptors -> fruit probability and decision of every region;
          self-training rounds > 1: the lifted fruit share of the previous round, rendered back into every view
          and averaged over each region, gives the next pseudo labels (multi-view consensus), then refit;
  pass 2, per view: label maps (smallest proposal wins) lifted onto the Gaussians with the exact transpose of
          the renderer: Zc_i = sum_{k,p} beta_ki(p) c_k(p), Zf_i = sum_{k,p} beta_ki(p) f_k(p) (c = covered by a
          proposal, f = covered by a fruit proposal), q_i = Zf_i / Zc_i (the compositing-weighted share of the
          Gaussian's covered pixels that the regions call fruit, over all views);
  merge:  P_final(fruit) = q, the non-fruit classes share 1 - q in the source field's proportions; the class /
          status rule of the source field (min_views on views with region coverage, min_margin).
"""

import os

import numpy as np

from fruit3dgspp.io import write_json
from fruit3dgspp.reasoning import region_fruit as RF
from fruit3dgspp.reasoning import semantic_classes as SC

REGION_FRUIT_VERSION = "2"   # 2: per-region L2 strength


def _evidence_path(out, source_id, region_id, image_name):
    """Per-view region evidence cache of a source field and a proposal set."""
    from fruit3dgspp.object_extraction import semantic_dir
    stem = os.path.splitext(image_name)[0]
    return os.path.join(semantic_dir(out, source_id), "region_evidence", region_id, stem + ".npz")


def view_region_evidence(cam, rdir, man, out, srec, scorer):
    """Render-grid proposals of one view and their text evidence / descriptors.

    Returns (masks [RegionMask on the render grid], P [R, 4], desc [R, D] float32, n_px [R], area [R]).
    """
    from fruit3dgspp.features import mcm_regions as MR
    from fruit3dgspp.features.grid import pixel_token_index
    from fruit3dgspp.io import read_feature_map
    masks0, _, (H0, W0), _ = MR.read_view_proposals(rdir, man, cam.image_name)
    H, W = int(cam.image_height), int(cam.image_width)
    masks, _ = MR.map_masks_nearest(masks0, H0, W0, H, W)
    fmap, _ = read_feature_map(out, srec["space_id"], cam.image_name)
    g = fmap.grid
    if abs(W / float(H) - g.orig_w / float(g.orig_h)) > 0.01 * (g.orig_w / float(g.orig_h)):
        raise ValueError("render and cached feature image of {} have different aspect ratios".format(cam.image_name))
    F = np.asarray(fmap.features, np.float32).reshape(-1, fmap.features.shape[-1])
    F /= np.maximum(np.linalg.norm(F, axis=1, keepdims=True), 1e-12)
    tvalid = np.asarray(fmap.valid).reshape(-1)
    tok = pixel_token_index(g, H, W)
    tok = np.where((tok >= 0) & tvalid[np.maximum(tok, 0)], tok, -1)
    lp = np.full((len(F), 4), np.nan)
    if tvalid.any():
        lp[tvalid] = np.log(np.maximum(scorer.text(F[tvalid] @ scorer.T.T)[1], 1e-12))
    P, desc, n_px = RF.region_token_evidence(masks, tok, F, lp)
    return masks, P, desc, n_px, np.array([m.area for m in masks], np.int64)


def _cached_evidence(cam, rdir, man, out, srec, scorer, region_id):
    """(P, desc float16, n_px, area) of one view, from the per-view cache when it matches the proposal file."""
    path = _evidence_path(out, srec["semantic_id"], region_id, cam.image_name)
    file_sha = man["views"][cam.image_name]["file_sha256"]
    key = "{}|{}|{}x{}".format(file_sha, srec["input_digest"], int(cam.image_height), int(cam.image_width))
    if os.path.isfile(path):
        with np.load(path) as z:
            if str(z["key"]) == key:
                return z["P"], z["desc"], z["n_px"], z["area"]
    _, P, desc, n_px, area = view_region_evidence(cam, rdir, man, out, srec, scorer)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp.npz"
    np.savez(tmp, key=np.array(key), P=P, desc=desc.astype(np.float16), n_px=n_px, area=area)
    os.replace(tmp, path)
    return P, desc.astype(np.float16), n_px, area


def fit_region_classifier(P_all, desc_all, pos, neg, rf, seed):
    """Logistic regression on the descriptors of pseudo-labelled regions of all views (reasoning.region_fruit).

    Args: P_all [R, 4] region text probabilities (foreground gate); desc_all [R, D]; pos / neg [R] bool pseudo
    labels; rf: the region_fruit config section; seed: subsampling seed.
    Returns (p_fruit [R], decision [R] bool, info dict, weights [D]).
    """
    has_desc = np.linalg.norm(desc_all.astype(np.float32), axis=1) > 0
    pos, neg = pos & has_desc, neg & has_desc
    idx = np.nonzero(pos | neg)[0]
    if len(idx) > rf["max_training_regions"]:
        idx = np.sort(np.random.RandomState(seed).choice(idx, rf["max_training_regions"], replace=False))
    # per-region L2 strength -> the summed-loss C of fit_logistic: a fixed C would weaken the penalty as the
    # number of training regions grows (measured on tree01: 6-view C on 344 views lost ~0.26 dev IoU)
    C = 1.0 / (rf["l2_per_region"] * len(idx))
    w, b, info = RF.fit_logistic(desc_all[idx].astype(np.float32), pos[idx], C, rf["max_iterations"])
    info["C"] = C
    p = RF.predict_logistic(desc_all.astype(np.float32), w, b)
    p[~has_desc] = 0.0
    dec = p >= rf["accept"]
    if rf["foreground_first"]:
        dec &= RF.foreground(P_all)
    info.update(training_regions=int(len(idx)), pseudo_positive=int(pos.sum()), pseudo_negative=int(neg.sum()),
                regions=int(len(p)), regions_fruit=int(dec.sum()), weight_norm=float(np.linalg.norm(w)), bias=b)
    return p, dec, info, w


def _view_masks(cam, rdir, man, n_expected):
    """Render-grid proposals of one view, checked against the number of cached region records."""
    from fruit3dgspp.features import mcm_regions as MR
    masks0, _, (H0, W0), _ = MR.read_view_proposals(rdir, man, cam.image_name)
    masks, _ = MR.map_masks_nearest(masks0, H0, W0, int(cam.image_height), int(cam.image_width))
    if len(masks) != n_expected:
        raise ValueError("view {}: {} proposals but {} cached region records".format(cam.image_name, len(masks),
                                                                                     n_expected))
    return masks


def lift_decisions(cams, gaussians, pipe, rdir, man, view_of, dec, rf, desc="[region-fruit] lift region decisions"):
    """Lift per-view region decisions onto the Gaussians (exact transpose of the renderer).

    Returns (Zc [N] covered weight, Zf [N] fruit weight, nv [N] views with covered weight > min_view_weight,
    per-view summary dict).
    """
    import torch
    from fruit3dgspp.features.lifting import transpose_render
    from fruit3dgspp.progress import memory_note, progress
    N = gaussians.get_xyz.shape[0]
    Zc, Zf, nv, per_view = np.zeros(N), np.zeros(N), np.zeros(N, np.int32), {}
    bar = progress(list(enumerate(cams)), desc, unit="view")
    for k, cam in bar:
        sel = view_of == k
        masks = _view_masks(cam, rdir, man, int(sel.sum()))
        H, W = int(cam.image_height), int(cam.image_width)
        # hard region decisions are lifted (lifting the classifier probabilities instead was measured worse on
        # tree01 dev views: best pixel IoU 0.455 vs 0.53; the probabilities are not calibrated)
        lab = RF.paint_regions(masks, dec[sel].astype(np.float32), H, W, fill=-1.0)
        cov = (lab >= 0).astype(np.float32)
        tgt = torch.from_numpy(np.stack([cov, np.maximum(lab, 0.0)])).cuda()
        z = transpose_render(cam, gaussians, pipe, tgt).double().cpu().numpy()
        Zc += z[:, 0]
        Zf += z[:, 1]
        nv += (z[:, 0] > rf["min_view_weight"]).astype(np.int32)
        per_view[cam.image_name] = {"regions": int(sel.sum()), "fruit_regions": int(dec[sel].sum()),
                                    "fruit_pixel_fraction": float((lab > 0).mean()),
                                    "covered_pixel_fraction": float(cov.mean())}
        bar.set_postfix_str("{} fruit regions | {}".format(int(dec[sel].sum()), memory_note()))
        del tgt, z
    return Zc, Zf, nv, per_view


def region_consensus(cams, gaussians, pipe, rdir, man, view_of, q, covered,
                     desc="[region-fruit] multi-view consensus of the regions"):
    """[R] mean rendered lifted fruit share q over each region's pixels (NaN: no covered pixel).

    The lifted q pools every view's decision; rendered back into one view it says how much the OTHER views
    agree that a region is fruit, which makes cleaner pseudo labels than the view's own text scores.
    """
    from fruit3dgspp.progress import progress
    from fruit3dgspp.visualization import render_channels
    rq = np.full(len(view_of), np.nan)
    qv = np.nan_to_num(q).astype(np.float32)[:, None]
    for k, cam in progress(list(enumerate(cams)), desc, unit="view"):
        sel = np.nonzero(view_of == k)[0]
        masks = _view_masks(cam, rdir, man, len(sel))
        V, _, _ = render_channels(cam, gaussians, pipe, qv, covered.astype(np.float32), 0.05)
        qi = V[0]
        for r, m in zip(sel, masks):
            x = qi[m.slices()][m.crop]
            x = x[np.isfinite(x)]
            if x.size:
                rq[r] = float(x.mean())
    return rq


def stage_region_fruit(dataset, geometry, out, cfg, semantic_id, region_id, resume=False):
    """region-fruit stage -> entry dict (semantic_id of the new field); see the module docstring."""
    from fruit3dgspp import pipeline as P
    from fruit3dgspp.features import mcm_regions as MR
    from fruit3dgspp.features.lifting import default_pipe
    from fruit3dgspp.object_extraction import (_claim_id, _digest, _semantic_ply, load_semantic, scorer_from_record,
                                               semantic_dir)
    from fruit3dgspp.progress import memory_note, phase, progress
    rf = cfg["region_fruit"]
    sf = cfg["semantic_field"]
    log = P.make_logger(out, "region_fruit")
    with P._Stage(cfg) as entry:
        sem, srec = load_semantic(out, semantic_id)
        if srec.get("region_fruit"):
            raise ValueError("semantic field {} is already a region-fruit field; give its source {}".format(
                semantic_id, srec["region_fruit"]["source_semantic_id"]))
        rdir, man = MR.load_regions(out, region_id)
        payload = {"version": REGION_FRUIT_VERSION, "source": srec["input_digest"], "regions": man["input_digest"],
                   "region_fruit": rf, "min_views": sf["min_views"], "min_margin": sf["min_margin"],
                   "seed": cfg["execution"]["seed"]}
        digest = _digest(payload)
        sid = "sem_regionfruit_{}_{}".format(SC.species_slug(srec["fruit_type"]), digest[:10])
        sdir = semantic_dir(out, sid)
        _claim_id(os.path.join(sdir, "semantic.json"), digest, "region-fruit semantic field")
        entry["semantic_id"] = sid
        if resume and os.path.isfile(os.path.join(sdir, "semantic.json")):
            log("[region-fruit] {}: finished with the same inputs, reused (--resume)".format(sid))
            entry.update(status="DONE", reused=True, output_dir=os.path.abspath(sdir))
            return entry
        scorer = scorer_from_record(out, cfg, srec)
        with P._audit(cfg) as hits:
            scene, gaussians, cams, g_hash, c_hash = P._load_geometry(dataset, geometry, cfg, entry=entry)
            if g_hash != srec["geometry_hash"] or c_hash != srec["camera_hash"]:
                raise ValueError("semantic field {} was computed on other geometry / cameras".format(semantic_id))
            MR.check_regions(man, srec, [c.image_name for c in cams], dataset)
            N = len(sem["class"])
            log("[region-fruit] {} + {} -> {}: {} Gaussians, {} views".format(semantic_id, region_id, sid, N,
                                                                              len(cams)))
            # ---- pass 1: region evidence of every view
            Ps, Ds, view_of = [], [], []
            bar = progress(list(enumerate(cams)), "[region-fruit] region evidence", unit="view")
            for k, cam in bar:
                Pv, Dv, _, _ = _cached_evidence(cam, rdir, man, out, srec, scorer, region_id)
                Ps.append(Pv)
                Ds.append(Dv)
                view_of.append(np.full(len(Pv), k, np.int32))
                bar.set_postfix_str("{} regions | {}".format(len(Pv), memory_note()))
            P_all, D_all, view_of = np.concatenate(Ps), np.concatenate(Ds), np.concatenate(view_of)
            del Ps, Ds
            # ---- round 1: pseudo labels from the region text scores; later rounds: from the multi-view consensus
            pipe = default_pipe()
            fg = RF.foreground(P_all)
            pos, neg = RF.pseudo_labels(P_all, rf["pseudo_positive_min"], rf["pseudo_negative_max"],
                                        rf["foreground_first"])
            rounds, Zc, Zf = [], None, None
            for rnd in range(1, rf["self_training_rounds"] + 1):
                if rnd > 1:
                    covered = Zc > rf["min_view_weight"]
                    q = np.where(covered, Zf / np.maximum(Zc, 1e-300), np.nan)
                    rq = region_consensus(cams, gaussians, pipe, rdir, man, view_of, q, covered)
                    gate = fg if rf["foreground_first"] else np.ones(len(rq), bool)
                    pos = gate & (np.nan_to_num(rq, nan=-1.0) >= rf["consensus_positive_min"])
                    neg = gate & np.isfinite(rq) & (rq <= rf["consensus_negative_max"])
                with phase("[region-fruit] round {}: self-trained region classifier".format(rnd), log):
                    p_reg, dec, cinfo, w = fit_region_classifier(P_all, D_all, pos, neg, rf, cfg["execution"]["seed"])
                cinfo["round"] = rnd
                rounds.append(cinfo)
                log("[region-fruit] round {} | regions {} | pseudo positive {} negative {} | training {} | fruit "
                    "regions {} | L-BFGS {} iterations (converged {})".format(
                        rnd, cinfo["regions"], cinfo["pseudo_positive"], cinfo["pseudo_negative"],
                        cinfo["training_regions"], cinfo["regions_fruit"], cinfo["iterations"], cinfo["converged"]))
                Zc, Zf, nv, per_view = lift_decisions(cams, gaussians, pipe, rdir, man, view_of, dec, rf,
                                                      "[region-fruit] round {}: lift region decisions".format(rnd))
            del D_all
            covered = Zc > rf["min_view_weight"]
            q = np.where(covered, Zf / np.maximum(Zc, 1e-300), np.nan)
            P_src = sem["p_final"].astype(np.float64)
            P_final = RF.merge_fruit_probabilities(P_src, q, covered)
            valid = sem["valid"].astype(bool) & np.all(np.isfinite(P_final), axis=1)
            n_views = np.where(covered, nv, sem["n_views"]).astype(np.int32)
            cls, status, margin = SC.class_status(P_final, valid, n_views, sf["min_views"], sf["min_margin"])
            entry.update(P._check_unchanged(cfg, gaussians, cams, g_hash, c_hash))
        entry["mask_files_opened"] = list(hits)
        hist = {"classes": {n: int((cls == c).sum()) for c, n in enumerate(SC.CLASS_NAMES)},
                "unknown": int((cls < 0).sum()),
                "status": {SC.STATUS_NAMES[c]: int((status == c).sum()) for c in SC.STATUS_NAMES},
                "source_classes": srec["histogram"]["classes"],
                "region_covered_gaussians": int(covered.sum())}
        os.makedirs(os.path.join(sdir, "3d"), exist_ok=True)
        arrays = {k: v for k, v in sem.items() if not k.startswith("vote_") and k != "class_names"}
        arrays.update({"p_source": P_src.astype(np.float32), "p_final": P_final.astype(np.float32),
                       "class": cls, "status": status, "margin": margin.astype(np.float32), "valid": valid,
                       "n_views": n_views, "region_fruit_q": q.astype(np.float32),
                       "region_cover_weight": Zc.astype(np.float32), "region_fruit_weight": Zf.astype(np.float32),
                       "region_views": nv})
        np.savez(os.path.join(sdir, "semantic_field.npz"), class_names=np.array(SC.CLASS_NAMES), **arrays)
        np.savez(os.path.join(sdir, "region_decisions.npz"), view=view_of, p_fruit=p_reg.astype(np.float32),
                 fruit=dec, pseudo_positive=pos, pseudo_negative=neg, text_p=P_all.astype(np.float32),
                 weights=w.astype(np.float32), view_names=np.array([c.image_name for c in cams]))
        _semantic_ply(os.path.join(sdir, "3d", "semantic_classes.ply"), gaussians, cls, P_final, status, sf)
        rec = dict(srec)
        rec.pop("histogram", None)
        rec.update({"semantic_id": sid, "input_digest": digest,
                    "arm": srec["arm"] + " + region-fruit (self-trained SAM-region classifier)",
                    "histogram": hist,
                    "region_fruit": {"version": REGION_FRUIT_VERSION, "source_semantic_id": semantic_id,
                                     "region_id": region_id, "settings": rf, "classifier": rounds,
                                     "per_view": per_view,
                                     "note": "pseudo labels come from the source field's text scores; no "
                                             "annotation or mask file is used"}})
        write_json(os.path.join(sdir, "semantic.json"), rec)
        log("[region-fruit] {}: {}".format(sid, hist))
        entry.update(status="DONE", output_dir=os.path.abspath(sdir), histogram=hist)
    P.record_stage(out, "region_fruit/" + entry.get("semantic_id", "?"), entry)
    return entry
