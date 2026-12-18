"""3-class semantic debugger stage (command `semantic-debug`, legacy env): orchestration, rendering, exports.

Question answered: after lifting image features onto the frozen Gaussians, do
the Gaussians carry meaningful, cross-view consistent fruit / leaf / branch
semantics in 3D? Semantic debugging only; no instance reasoning.

Inputs (all produced by existing stages; nothing is recomputed that exists):
  <out>/lifted/<space>[.<variant>]  lifted field of the text-aligned space
      (features.language_patch_source; "backbone" = the raw DINOv3 space),
      variant query.field_variant (direct / optimized / distilled)
  <out>/text/...                     verbatim prompt embeddings (encode-classes)
  <out>/observations/<space>/        per-view observations if present; otherwise
      they are streamed per view with the same production functions
      (view_patch_contributions + view_records) and only 3 cosines per
      observation are kept.

Outputs in <debug_out> (default <out>/semantic_debugger):
  config_used.yaml, gaussian_semantics.npz / .csv
  3d/{hard_labels,confidence,entropy,consistency,view_support}_3d.ply
      Gaussian CENTRES as points (one vertex per Gaussian, checkpoint order),
      colour = the named quantity, plus every per-Gaussian diagnostic field;
      unsupported / no-data Gaussians in the "unsupported" grey.
  views/<image stem>[_heldout]/{semantic_overlay, semantic_hard_labels,
      fruit_prob, leaf_prob, branch_prob, confidence, entropy, panel}.png
      Rerendered from per-Gaussian probabilities:
      P^c(p) = sum_i beta_i(p) p_i^c / sum_i beta_i(p) over SUPPORTED Gaussians
      (pixels with supported coverage < min_known are "no data", black).
      Fixed scene-wide colour ranges: probabilities [0, 1], confidence
      [1/3, 1], entropy [0, ln 3] (viridis).
  summary/{class_histogram.json, consistency_stats.json, view_stats.json,
      reference_diagnostics.json (optional), README.md}
"""

import csv
import math
import os

import numpy as np

from fruit3dgspp.io import write_json
from fruit3dgspp.progress import progress
from fruit3dgspp.reasoning import semantic_debug as SD


def _class_colors(sd):
    """([3, 3] uint8 class colours in CLASS_NAMES order, [3] uint8 unsupported colour)."""
    return (np.array([sd["colors"][c] for c in SD.CLASS_NAMES], dtype=np.uint8),
            np.array(sd["colors"]["unsupported"], dtype=np.uint8))


def _scalar_colors(values, vmin, vmax, missing):
    """[N] values -> [N, 3] uint8 viridis colours on a fixed range, `missing` for NaN."""
    from fruit3dgspp.visualization import colorize_scalar
    v = np.asarray(values, dtype=np.float64)
    out = colorize_scalar(v, vmin, vmax)
    out[~np.isfinite(v)] = missing
    return out


def per_gaussian_table(means, cos, sem, cons, field):
    """Column dict of every per-Gaussian diagnostic (also the PLY / CSV / NPZ payload)."""
    N = len(means)
    nan = np.full(N, np.nan)
    cols = {"gaussian_id": np.arange(N, dtype=np.int32),
            "x": means[:, 0].astype(np.float32), "y": means[:, 1].astype(np.float32), "z": means[:, 2].astype(np.float32)}
    for k, c in enumerate(SD.CLASS_NAMES):
        cols["score_" + c] = cos[:, k].astype(np.float32)
    for k, c in enumerate(SD.CLASS_NAMES):
        cols["prob_" + c] = sem["prob"][:, k].astype(np.float32)
    cols["predicted_class"] = sem["predicted_class"].astype(np.int8)
    cols["confidence"] = sem["confidence"].astype(np.float32)
    cols["entropy"] = sem["entropy"].astype(np.float32)
    cols["num_views"] = (cons["num_views"] if cons else np.zeros(N, np.int32)).astype(np.int32)
    for key in ("agreement_rate", "weighted_agreement_rate", "mean_margin", "var_margin"):
        cols[key] = (cons[key] if cons else nan).astype(np.float32)
    if cons:
        for k, c in enumerate(SD.CLASS_NAMES):
            cols["prob_var_" + c] = cons["prob_var"][:, k].astype(np.float32)
    cols["lift_support"] = np.asarray(field.support, dtype=np.float32)
    cols["lift_n_views"] = np.asarray(field.n_views, dtype=np.int32)
    return cols


def write_table(cols, ddir, export_csv):
    """gaussian_semantics.npz (full precision) and optionally .csv (class as name)."""
    np.savez(os.path.join(ddir, "gaussian_semantics.npz"), class_names=np.array(SD.CLASS_NAMES), **cols)
    if not export_csv:
        return
    names = list(cols)
    label = np.array(list(SD.CLASS_NAMES) + ["unsupported"])
    with open(os.path.join(ddir, "gaussian_semantics.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(names)
        N = len(cols["gaussian_id"])
        for s in progress(range(0, N, 50000), "[semantic-debug] CSV", unit="chunk"):
            block = []
            for n in names:
                a = cols[n][s:s + 50000]
                if n == "predicted_class":
                    block.append(label[np.where(a < 0, 3, a)])
                elif a.dtype.kind == "f":
                    block.append(np.char.mod("%.6g", a))
                else:
                    block.append(a.astype(str))
            w.writerows(zip(*block))


def write_plys(cols, ddir, colors, n_cams):
    """The five point PLYs (Gaussian centres) with all per-Gaussian fields; returns paths."""
    from plyfile import PlyData, PlyElement
    d = os.path.join(ddir, "3d")
    os.makedirs(d, exist_ok=True)
    cls_col, grey = colors
    pred = cols["predicted_class"]
    hard = np.where((pred >= 0)[:, None], cls_col[np.maximum(pred, 0)], grey)
    nv = cols["num_views"].astype(np.float64)
    specs = {"hard_labels_3d.ply": hard,
             "confidence_3d.ply": _scalar_colors(cols["confidence"], 1.0 / 3.0, 1.0, grey),
             "entropy_3d.ply": _scalar_colors(cols["entropy"], 0.0, math.log(3.0), grey),
             "consistency_3d.ply": _scalar_colors(cols["agreement_rate"], 0.0, 1.0, grey),
             "view_support_3d.ply": _scalar_colors(nv, 0.0, float(max(n_cams, 1)), grey)}
    fields = [(n, a) for n, a in cols.items() if n not in ("x", "y", "z")]
    paths = []
    for name, rgb in progress(list(specs.items()), "[semantic-debug] PLY export", unit="file"):
        dt = [("x", "f4"), ("y", "f4"), ("z", "f4"), ("red", "u1"), ("green", "u1"), ("blue", "u1")] + \
             [(n, a.dtype.str) for n, a in fields]
        v = np.empty(len(pred), dtype=dt)
        v["x"], v["y"], v["z"] = cols["x"], cols["y"], cols["z"]
        v["red"], v["green"], v["blue"] = rgb[:, 0], rgb[:, 1], rgb[:, 2]
        for n, a in fields:
            v[n] = a
        p = os.path.join(d, name)
        PlyData([PlyElement.describe(v, "vertex")]).write(p)
        paths.append(p)
    return paths


def consistency_views(out, space, g_hash, c_hash, cams, gaussians, cfg, source, log):
    """Yield (image name, gaussian ids, mass, unit features [n, D]) of every feature view.

    source "stored": <out>/observations of the space (hash-checked); "stream":
    recompute per view with view_patch_contributions + view_records (the
    functions `observe` uses); "auto": stored when present, else stream.
    """
    from fruit3dgspp.features.observations import Observations, observation_dir
    have = os.path.exists(os.path.join(observation_dir(out, space), "index.json"))
    if source == "stored" or (source == "auto" and have):
        obs = Observations(out, space, g_hash, c_hash)
        log("[semantic-debug] consistency from stored observations ({} views)".format(len(obs.views)))
        for k, name in enumerate(obs.views):
            ids, mass, feats = obs.view(k)
            yield name, ids, mass, feats
        return
    from fruit3dgspp.features.lifting import default_pipe
    from fruit3dgspp.features.observations import view_records
    from fruit3dgspp.features.patch_contributions import view_patch_contributions
    from fruit3dgspp.io import read_feature_map
    pipe = default_pipe()
    log("[semantic-debug] consistency streamed per view (no stored observations)")
    for cam in cams:
        fmap, _ = read_feature_map(out, space, cam.image_name)
        c = view_patch_contributions(cam, gaussians, pipe, fmap.grid, periods=tuple(cfg["observations"]["periods"]),
                                     channel_chunk=cfg["lifting"]["channel_chunk"])
        rec = view_records(c, fmap.features, cfg["lifting"]["min_view_support"])
        yield cam.image_name, rec["gaussian"], rec["mass"], rec["features"]
        del c, rec


def chunk_cos(feats, T, chunk=200000):
    """[n, C] float32 cosines of (unit) feature rows with unit class vectors, chunked."""
    out = np.empty((len(feats), T.shape[0]), np.float32)
    for s in range(0, len(feats), chunk):
        out[s:s + chunk] = np.asarray(feats[s:s + chunk], dtype=np.float32) @ T.T
    return out


def render_view_maps(cam, gaussians, pipe, sem, min_known):
    """Rerendered class probabilities of one view and derived maps.

    Returns dict P [3, H, W] (NaN no data), hard [H, W] int (-1 no data),
    confidence [H, W], entropy [H, W] (NaN no data), coverage [H, W].
    P sums to 1 where covered (a convex combination of distributions).
    """
    from fruit3dgspp.visualization import render_channels
    P, cov, _ = render_channels(cam, gaussians, pipe, sem["prob"], sem["supported"], min_known)
    covered = np.all(np.isfinite(P), axis=0)
    Pz = np.nan_to_num(P)
    hard = np.where(covered, np.argmax(Pz, axis=0), -1)
    conf = np.where(covered, Pz.max(axis=0), np.nan)
    ent = np.where(covered, SD.entropy_rows(Pz, axis=0), np.nan)
    return {"P": P, "hard": hard, "confidence": conf, "entropy": ent, "coverage": cov}


def view_images(maps, photo, colors, alpha):
    """The per-view PNG images (uint8) keyed by output file stem."""
    from PIL import Image, ImageDraw
    from fruit3dgspp import visualization as V
    cls_col, _ = colors
    hard = maps["hard"]
    cov = hard >= 0
    hard_img = np.zeros(hard.shape + (3,), np.uint8)
    hard_img[cov] = cls_col[hard[cov]]
    over = (photo.astype(np.float64) * 0.6).astype(np.uint8)
    over[cov] = ((1 - alpha) * photo[cov] + alpha * cls_col[hard[cov]]).astype(np.uint8)
    im = Image.fromarray(over)
    dr = ImageDraw.Draw(im)
    for k, c in enumerate(SD.CLASS_NAMES):                       # legend
        dr.rectangle([8, 8 + 20 * k, 24, 24 + 20 * k], fill=tuple(int(x) for x in cls_col[k]))
        dr.text((30, 10 + 20 * k), c, fill=(255, 255, 255))
    dr.text((30, 10 + 20 * 3), "no data: dimmed photo", fill=(255, 255, 255))
    imgs = {"semantic_overlay": np.asarray(im), "semantic_hard_labels": hard_img}
    for k, c in enumerate(SD.CLASS_NAMES):
        imgs[c + "_prob"] = V.colorize_scalar(maps["P"][k], 0.0, 1.0)
    imgs["confidence"] = V.colorize_scalar(maps["confidence"], 1.0 / 3.0, 1.0)
    imgs["entropy"] = V.colorize_scalar(maps["entropy"], 0.0, math.log(3.0))
    return imgs


def panel(photo, imgs, title):
    """Captioned 3x3 contact sheet of one view (quick inspection)."""
    from fruit3dgspp import visualization as V
    items = [(photo, "photo | " + title), (imgs["semantic_overlay"], "PREDICTION class overlay"),
             (imgs["semantic_hard_labels"], "PREDICTION hard labels (fruit/leaf/branch)"),
             (imgs["fruit_prob"], "PREDICTION P(fruit) [0,1]"), (imgs["leaf_prob"], "PREDICTION P(leaf) [0,1]"),
             (imgs["branch_prob"], "PREDICTION P(branch) [0,1]"),
             (imgs["confidence"], "PREDICTION confidence [1/3,1]"), (imgs["entropy"], "PREDICTION entropy [0,ln3]")]
    tiles = [V.caption(a, t) for a, t in items]
    tiles.append(np.zeros_like(tiles[0]))
    rows = [np.concatenate(tiles[k:k + 3], axis=1) for k in range(0, 9, 3)]
    return np.concatenate(rows, axis=0)


def reference_diagnostics(view_hard, ref_dir):
    """Optional fruit-vs-reference agreement of the rerendered hard maps (diagnostic only).

    Args:
        view_hard: {image_name: (split, hard [H, W] int)}.
        ref_dir: evaluation-only folder (fruit3dgspp.evaluation.load_gt layout).

    Returns dict with per-view and pooled fruit IoU / precision / recall and
    the rendered class distribution over reference-fruit pixels.
    """
    from fruit3dgspp import evaluation as E
    gt = E.load_gt(ref_dir)
    per_view, tp_s, fp_s, fn_s = [], 0, 0, 0
    conf_counts = np.zeros(4, np.int64)
    for name, (split, hard) in view_hard.items():
        stem = os.path.splitext(name)[0]
        if stem not in gt.get("semantic_2d", {}):
            continue
        # same reading as stage_evaluate: label > 0 is fruit, ignore_2d pixels are unlabelled
        ref = E.read_label_png(gt["semantic_2d"][stem], hard.shape) > 0
        ign = np.zeros(hard.shape, bool)
        if stem in gt.get("ignore_2d", {}):
            ign = E.read_label_png(gt["ignore_2d"][stem], hard.shape) > 0
        g2 = np.where(ign, -1, ref.astype(np.int64))
        known = hard >= 0
        pred = hard == 0                                          # fruit
        m = E.semantic_metrics(pred.reshape(-1), known.reshape(-1), g2.reshape(-1))
        tp, fp, fn = m["tp"], m["fp"], m["fn"]
        tp_s, fp_s, fn_s = tp_s + tp, fp_s + fp, fn_s + fn
        lab = hard[ref & ~ign]
        conf_counts += np.bincount(np.where(lab < 0, 3, lab), minlength=4)
        per_view.append({"image_name": name, "split": split, "fruit_iou": tp / max(tp + fp + fn, 1),
                         "fruit_precision": tp / max(tp + fp, 1), "fruit_recall": tp / max(tp + fn, 1),
                         "reference_fruit_pixels": int((ref & ~ign).sum())})
    prov = gt["provenance"]
    return {"status": "DIAGNOSTIC ONLY" + ("" if prov.get("verified") else
                                           ": UNVERIFIED reference, not ground truth (agreement, not accuracy)"),
            "reference": {"dir": os.path.abspath(ref_dir), "source": prov.get("source"), "verified": prov.get("verified")},
            "note": "no threshold or setting of the debugger was chosen with this reference",
            "pooled": {"views": len(per_view), "fruit_iou": tp_s / max(tp_s + fp_s + fn_s, 1),
                       "fruit_precision": tp_s / max(tp_s + fp_s, 1), "fruit_recall": tp_s / max(tp_s + fn_s, 1)},
            "rendered_class_on_reference_fruit_pixels": dict(zip(list(SD.CLASS_NAMES) + ["no_data"],
                                                                 (conf_counts / max(conf_counts.sum(), 1)).tolist())),
            "views": per_view}


def write_readme(path, info, hist, cstats, view_stats, refd):
    """summary/README.md: the most important counts and where everything is."""
    sup = hist["gaussians"] - hist["unsupported"]
    L = ["# Semantic debugger summary", "",
         "Semantic debugging only (no instances). All values are PREDICTIONS from relative text-feature cosines.", "",
         "- Field: `{}` (variant `{}`), {} Gaussians, {} supported (valid lifted feature), {} unsupported.".format(
             info["space"], info["variant"], hist["gaussians"], sup, hist["unsupported"]),
         "- Temperature tau = {:.5f} ({}).".format(info["tau"], info["tau_source"]),
         "- Prompts (encoded verbatim, averaged per class): " + "; ".join(
             "{}: {}".format(c, ", ".join(p)) for c, p in info["families"].items()),
         "- Consistency source: {}; views: {} feature + {} held-out.".format(
             info["consistency_source"], info["n_feature_views"], info["n_heldout_views"]), "",
         "| class | Gaussians | share of supported | confidence mean / median | entropy mean / median | "
         "agreement mean / median |", "|---|---|---|---|---|---|"]

    def mm(d):
        return "-" if d is None or d.get("mean") is None else "{:.3f} / {:.3f}".format(d["mean"], d["median"])
    for c, e in hist["classes"].items():
        L.append("| {} | {} | {:.3f} | {} | {} | {} |".format(c, e["count"], e["fraction_of_supported"], mm(e["confidence"]),
                                                            mm(e["entropy"]), mm(e.get("agreement_rate"))))
    if "all_supported" in cstats:
        a = cstats["all_supported"]
        L += ["", "- All supported Gaussians: agreement mean / median {}, per-view margin mean / median {}, "
              "views mean / median {}; supported without a retained view: {}.".format(
                  mm(a["agreement_rate"]), mm(a["mean_margin"]), mm(a["num_views"]), a["supported_without_retained_view"])]
    L += ["", "Rendered class share of covered pixels per view: see view_stats.json."]
    if refd:
        p = refd["pooled"]
        L += ["", "Optional reference diagnostic ({}): pooled fruit IoU {:.3f}, precision {:.3f}, recall {:.3f} over {} "
              "views; rendered class on reference-fruit pixels: {}.".format(
                  refd["status"], p["fruit_iou"], p["fruit_precision"], p["fruit_recall"], p["views"],
                  ", ".join("{} {:.3f}".format(k, v) for k, v in refd["rendered_class_on_reference_fruit_pixels"].items()))]
    L += ["", "Files: `../gaussian_semantics.{npz,csv}`, `../3d/*.ply` (Gaussian centres as points, all fields), "
          "`../views/<view>/*.png` (fixed colour ranges: probabilities [0,1], confidence [1/3,1], entropy [0,ln 3]; "
          "`panel.png` = captioned contact sheet), `class_histogram.json`, `consistency_stats.json`."]
    with open(path, "w") as f:
        f.write("\n".join(L) + "\n")


def stage_semantic_debug(dataset, geometry, out, cfg, debug_out=None):
    """Run the 3-class semantic debugger on an existing run folder (legacy env).

    Returns the stage record (status DONE / BLOCKED / FAILED); see the module
    docstring for inputs and outputs. Semantics are computed for every
    Gaussian; per-view consistency uses the feature views only; renders cover
    the first semantic_debugger.views feature views (0 = all) and every
    held-out view.
    """
    import torch
    import yaml
    from fruit3dgspp import pipeline as P
    from fruit3dgspp.features.encoders import language_space_id
    from fruit3dgspp.features.field_access import load_field_view, variant_name
    from fruit3dgspp.features.lifting import default_pipe
    from fruit3dgspp.features.query import check_same_space
    from fruit3dgspp.reconstruction import scene_geometry_arrays
    from fruit3dgspp.contracts import BlockedError
    from fruit3dgspp.io import mask_access_audit
    from PIL import Image
    sd = cfg["semantic_debugger"]
    ddir = debug_out or os.path.join(out, "semantic_debugger")
    log = P.make_logger(out, "semantic_debug")
    space = language_space_id(cfg["features"]["language_patch_source"])
    with P._Stage(cfg) as entry:
        try:
            text, tmeta = P._load_text(out, space, SD.all_prompts(sd["prompts"]), verbatim=True, with_meta=True)
        except BlockedError as e:
            entry.update(status="BLOCKED", reason="{}; run encode-classes (modern env) first".format(e))
            P.record_stage(out, "semantic_debug", entry)
            return entry
        T, families = SD.class_embeddings(text, sd["prompts"])
        tau, tau_src = SD.resolve_temperature(sd["temperature"], tmeta.get("logit_scale_exp"))
        os.makedirs(os.path.join(ddir, "summary"), exist_ok=True)
        with open(os.path.join(ddir, "config_used.yaml"), "w") as f:
            yaml.safe_dump(cfg, f, sort_keys=False)
        colors = _class_colors(sd)
        view_hard = {}
        with P._audit(cfg) as hits:
            scene, gaussians, cams, g_hash, c_hash = P._load_geometry(dataset, geometry, cfg, entry=entry)
            _, held, vinfo = P._view_split(scene, cfg)
            fv = load_field_view(out, space, g_hash, c_hash, cfg)
            check_same_space(fv.space_id, text.space_id)
            cos = fv.text_cos(T, chunk=32768, desc="[semantic-debug] class scores")
            sem = SD.class_probabilities(cos, tau)
            log("[semantic-debug] {} Gaussians, {} supported; tau {:.5f} ({})".format(
                len(cos), int(sem["supported"].sum()), tau, tau_src))
            cons, src_used = None, "off"
            if sd["consistency"]:
                acc = SD.ViewConsistency(sem["predicted_class"], tau)
                gen = consistency_views(out, space, g_hash, c_hash, cams, gaussians, cfg, sd["consistency_source"], log)
                for name, ids, mass, feats in progress(gen, "[semantic-debug] view consistency", total=len(cams),
                                                       unit="view"):
                    acc.add(ids, chunk_cos(feats, T), mass)
                    log("[semantic-debug] consistency {}: {} observations".format(name, len(ids)))
                cons = acc.result()
                src_used = sd["consistency_source"]
            means = scene_geometry_arrays(gaussians)["means"]
            cols = per_gaussian_table(means, cos, sem, cons, fv)
            write_table(cols, ddir, sd["export_csv"])
            plys = write_plys(cols, ddir, colors, len(cams)) if sd["export_ply"] else []
            view_stats = []
            if sd["export_views"]:
                pipe = default_pipe()
                sel = cams if sd["views"] <= 0 else cams[:int(sd["views"])]
                todo = [("lifted", c) for c in sel] + [("heldout", c) for c in held]
                for split, cam in progress(todo, "[semantic-debug] rendering", unit="view"):
                    stem = os.path.splitext(cam.image_name)[0] + ("_heldout" if split == "heldout" else "")
                    vdir = os.path.join(ddir, "views", stem)
                    os.makedirs(vdir, exist_ok=True)
                    maps = render_view_maps(cam, gaussians, pipe, sem, sd["min_known"])
                    with torch.no_grad():
                        photo = (cam.original_image.clamp(0, 1).permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8)
                    imgs = view_images(maps, photo, colors, sd["overlay_alpha"])
                    for k, a in imgs.items():
                        Image.fromarray(a).save(os.path.join(vdir, k + ".png"))
                    Image.fromarray(panel(photo, imgs, cam.image_name + (" (HELD-OUT)" if split == "heldout" else ""))
                                    ).save(os.path.join(vdir, "panel.png"))
                    hard = maps["hard"]
                    covered = int((hard >= 0).sum())
                    view_stats.append({"image_name": cam.image_name, "split": split,
                                       "covered_fraction": covered / float(hard.size),
                                       "class_share_of_covered": {c: float((hard == k).sum()) / max(covered, 1)
                                                                  for k, c in enumerate(SD.CLASS_NAMES)},
                                       "mean_confidence_covered": float(np.nanmean(maps["confidence"])) if covered else None,
                                       "mean_entropy_covered": float(np.nanmean(maps["entropy"])) if covered else None})
                    view_hard[cam.image_name] = (split, hard)
                    log("[semantic-debug] {} -> {}".format(cam.image_name, vdir))
            entry.update(P._check_unchanged(cfg, gaussians, cams, g_hash, c_hash))
        entry["mask_files_opened"] = list(hits)
        hist, cstats = SD.summary_statistics(sem, cons, len(cams))
        write_json(os.path.join(ddir, "summary", "class_histogram.json"), hist)
        write_json(os.path.join(ddir, "summary", "consistency_stats.json"), cstats)
        write_json(os.path.join(ddir, "summary", "view_stats.json"), view_stats)
        refd = None
        ref_dir = sd["reference_dir"]
        if ref_dir and view_hard:
            # evaluation-only reference: read OUTSIDE the strict mask audit, files recorded
            with mask_access_audit(strict=False) as ref_files:
                refd = reference_diagnostics(view_hard, ref_dir)
            refd["files_opened"] = len(list(ref_files))
            write_json(os.path.join(ddir, "summary", "reference_diagnostics.json"), refd)
        info = {"space": space, "variant": variant_name(cfg) or "direct", "tau": tau, "tau_source": tau_src,
                "families": families, "consistency_source": src_used,
                "n_feature_views": len(cams), "n_heldout_views": len(held)}
        write_readme(os.path.join(ddir, "summary", "README.md"), info, hist, cstats, view_stats, refd)
        entry.update(status="DONE", output_dir=os.path.abspath(ddir), plys=plys, tau=tau, tau_source=tau_src,
                     class_counts={c: hist["classes"][c]["count"] for c in SD.CLASS_NAMES},
                     unsupported=hist["unsupported"], views_rendered=len(view_stats), view_split=vinfo,
                     reference_diagnostics=refd["pooled"] if refd else None)
    P.record_stage(out, "semantic_debug", entry)
    return entry
