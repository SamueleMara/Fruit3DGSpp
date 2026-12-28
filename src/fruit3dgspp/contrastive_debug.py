"""Visual-debug layer `contrastive/` of `debug-field` for the contrastive instance backends (contrastive,
contrastive_mv). Spec: Fruit3DGSpp_CODEX_Multiview_Contrastive_Clustering.md section 10.

Reads the finished extraction only (object_labels.npz, contrastive_features.npz, and for contrastive_mv
partition.npz / instance_affinity.npz) and renders through the frozen rasterizer; nothing is trained or
re-clustered and no reference mask is opened. SAM labels come from the extraction's own proposal cache.

Outputs (under the debug folder, listed in the manifest and the gallery index):
  per-Gaussian columns of gaussians_debug.ply: inst_embedding_pca (rgb), inst_embedding_supported, inst_core_id,
      inst_grown_id, inst_final_id, inst_assignment_margin, inst_unresolved_reason, inst_local_spacing,
      inst_mv_support, inst_membership_origin (+ cmp_final_id / cmp_embedding_pca for --compare-object-id).
  contrastive/embedding_pca_centres.ply   fruit Gaussian centres coloured by the 16-D embedding PCA.
  contrastive/signed_edges.ply            line set of the signed affinity graph (contrastive_mv): green
      attractive (cost > 0), red repulsive (cost < 0), grey no multi-view reliability (R_mv = 0), cyan hard
      cannot-link; per edge cosine / adaptive distance / A_mv / R_mv / affinity / cost / hard / type. Capped
      deterministically (hard first, then R_mv descending); the cap and the kept count are recorded.
  contrastive/pairs.json + contrastive/pairs/<a>_<b>/   the touching final-instance pairs with the most local
      edges between them (pre-specified proxy): per-pair edge evidence counts, and in the 3 views where the
      pair has the most projected members: crops of RGB, SAM labels (smallest-proposal map), final ids and the
      anchor-cosine heatmap cos(e_g, prototype of instance a) over both instances.
  contrastive/views/<view>/   embedding PCA render (grey = no fruit embedding, not a valid colour), cores,
      final ids, membership origin, unresolved-reason map, compare final / compare embedding, and one panel.
Difficult views: debug.instance_problem_views feature views with the most unresolved fruit Gaussian centres
projected in front of the camera (occlusion ignored; declared proxy), added after the evenly spaced views.
"""

import hashlib
import os

import numpy as np

UNSUPPORTED_RGB = np.array([110, 110, 110], np.uint8)
EDGE_CAP = 200000
ORIGIN_RGB = np.array([[90, 90, 90], [40, 110, 255], [0, 200, 90], [255, 120, 0], [255, 0, 200]], np.uint8)
REASON_RGB = np.array([[0, 0, 0], [255, 255, 0], [255, 0, 0], [255, 140, 0], [0, 200, 255], [200, 0, 255],
                       [255, 255, 255], [120, 60, 0], [0, 255, 120]], np.uint8)


def load_extraction(odir):
    """Per-Gaussian arrays of one contrastive extraction folder -> dict final [N] int64, fidx [F], E [F, D] unit
    float32 (or None), emb_sha (sha256 of the stored embedding bytes, or None), part (partition.npz dict or None),
    aff (instance_affinity.npz dict or None)."""
    lab = np.load(os.path.join(odir, "object_labels.npz"))
    out = {"final": lab["instance_id"].astype(np.int64), "fidx": None, "E": None, "emb_sha": None, "part": None,
           "aff": None}
    fp = os.path.join(odir, "contrastive_features.npz")
    if os.path.isfile(fp):
        with np.load(fp) as f:
            fidx, E = f["gaussian_id"].astype(np.int64), f["features"].astype(np.float32)
        h = hashlib.sha256()
        h.update(fidx.tobytes())
        h.update(E.astype(np.float16).tobytes())
        E = E / np.maximum(np.linalg.norm(E, axis=1, keepdims=True), 1e-12)
        out.update(fidx=fidx, E=E, emb_sha=h.hexdigest())
    for key, name in (("part", "partition.npz"), ("aff", "instance_affinity.npz")):
        p = os.path.join(odir, name)
        if os.path.isfile(p):
            with np.load(p) as z:
                out[key] = {k: z[k] for k in z.files}
    return out


def same_embedding(orec, compare_id, ex, cmp, tol=2e-3):
    """True when the two extractions carry the same embedding: the extraction records the compare extraction as
    its embedding source, or the stored rows match (same Gaussians, max abs difference <= tol; the backend
    re-normalises and re-quantises to float16 when saving, so the bytes alone may differ)."""
    src = ((orec.get("segmentation") or {}).get("embedding") or {}).get("source")
    if src == compare_id:
        return True
    if ex["E"] is None or cmp["E"] is None or not np.array_equal(ex["fidx"], cmp["fidx"]):
        return False
    return bool(np.abs(ex["E"] - cmp["E"]).max() <= tol)


def embedding_rgb(E, basis):
    """Unit embeddings [F, D] -> PCA colours [F, 3] uint8 in the basis' robust (percentile) ranges."""
    from fruit3dgspp import visual_debug as VD
    return VD.components_to_rgb(VD.project(E, basis), basis)


def scatter(N, idx, values, fill):
    """[N, ...] array filled with `fill`, rows idx set to values."""
    values = np.asarray(values)
    out = np.empty((N,) + values.shape[1:], values.dtype)
    out[...] = fill
    out[idx] = values
    return out


def touching_pairs(ei, ej, local, inst_local, count):
    """Final-instance pairs (a < b) joined by the most local graph edges -> [(a, b, edges)] (largest first,
    ties by ids; at most count)."""
    li, lj = inst_local[ei[local]], inst_local[ej[local]]
    m = (li >= 0) & (lj >= 0) & (li != lj)
    a, b = np.minimum(li[m], lj[m]), np.maximum(li[m], lj[m])
    if not len(a):
        return []
    key = a.astype(np.int64) * np.int64(1 << 32) + b
    k, cnt = np.unique(key, return_counts=True)
    order = np.lexsort((k, -cnt))[:int(count)]
    return [(int(k[o] >> 32), int(k[o] & ((1 << 32) - 1)), int(cnt[o])) for o in order]


def problem_views(cams, means, unresolved_idx, count, exclude):
    """Feature cameras with the most unresolved fruit centres projected inside the image and in front (no
    occlusion test; declared proxy) -> [(camera, count)] (most first, at most count, excluding names)."""
    from fruit3dgspp import visualization as Vz
    rows = []
    if not len(unresolved_idx) or count <= 0:
        return rows
    P = means[unresolved_idx]
    for cam in cams:
        if cam.image_name in exclude:
            continue
        uv, front = Vz.project_points(cam, P)
        W, H = int(cam.image_width), int(cam.image_height)
        inside = front & (uv[:, 0] >= 0) & (uv[:, 0] < W) & (uv[:, 1] >= 0) & (uv[:, 1] < H)
        rows.append((cam, int(inside.sum())))
    rows.sort(key=lambda r: (-r[1], r[0].image_name))
    return rows[:int(count)]


def pair_visible_area(cams, gaussians, pipe, N, ga, gb, min_known):
    """Per camera, the rendered visible area (pixels, coverage-weighted) of the less visible of two Gaussian
    sets ga / gb (occlusion by the whole scene included) -> [len(cams)] float."""
    from fruit3dgspp import visualization as Vz
    vals = np.zeros((N, 2), np.float32)
    vals[ga, 0] = 1.0
    vals[gb, 1] = 1.0
    known = vals.max(1)
    out = []
    for cam in cams:
        V, cov, _ = Vz.render_channels(cam, gaussians, pipe, vals, known, min_known)
        w = np.nan_to_num(V) * cov[None]
        out.append(float(min(w[0].sum(), w[1].sum())))
    return out


def _crop_box(cam, pts, pad, H, W):
    """Pixel box (y0, y1, x0, x1) around the projected points in front of the camera, padded; None if none."""
    from fruit3dgspp import visualization as Vz
    uv, front = Vz.project_points(cam, pts)
    uv = uv[front & (uv[:, 0] >= 0) & (uv[:, 0] < W) & (uv[:, 1] >= 0) & (uv[:, 1] < H)]
    if len(uv) < 3:
        return None
    x0, y0 = np.floor(uv.min(0)).astype(int)
    x1, y1 = np.ceil(uv.max(0)).astype(int)
    s = max(x1 - x0, y1 - y0)
    p = int(pad * s) + 8
    return max(0, y0 - p), min(H, y1 + p), max(0, x0 - p), min(W, x1 + p)


def contrastive_layer(wr, manifest, cfg, out, object_id, orec, sel, photos, cams, gaussians, pipe, means, sem,
                      compare_id, log):
    """Write the contrastive/ layer (module doc). sel: [(camera, role, reason)] views already chosen by the
    debugger; extra difficult views are appended here. Returns the list of views rendered."""
    from fruit3dgspp.debug_field import _stem, _tile_grid, overlay
    from fruit3dgspp.object_extraction import objects_dir
    from fruit3dgspp.progress import progress
    from fruit3dgspp import visual_debug as VD
    from fruit3dgspp import visualization as Vz
    dbg = cfg["debug"]
    N = len(means)
    notes = []
    ex = load_extraction(objects_dir(out, object_id))
    final, fidx, E, part, aff = ex["final"], ex["fidx"], ex["E"], ex["part"], ex["aff"]
    if fidx is None:
        manifest["layers"]["contrastive"] = {"status": "UNAVAILABLE (no contrastive_features.npz)"}
        return sel
    F = len(fidx)
    basis = VD.fit_pca_basis(E, 3)
    emb_rgb = embedding_rgb(E, basis)
    cmp = None
    if compare_id:
        cmp = load_extraction(objects_dir(out, compare_id))
        if cmp["fidx"] is not None and not np.array_equal(cmp["fidx"], fidx):
            notes.append("compare extraction has another fruit set ({} vs {} Gaussians)".format(len(cmp["fidx"]), F))
        same_emb = same_embedding(orec, compare_id, ex, cmp)
        cmp["basis"] = basis if same_emb else (VD.fit_pca_basis(cmp["E"], 3) if cmp["E"] is not None else None)
        cmp["basis_note"] = ("same embedding (recorded source or matching rows): shared PCA basis" if same_emb else
                             "different embedding: SEPARATE PCA basis (colours not comparable across arms)")
        notes.append("compare {}: {}".format(compare_id, cmp["basis_note"]))
    # ---------------------------------------------------------------- per-Gaussian columns
    supported = scatter(N, fidx, np.ones(F, bool), False)
    rgb_N = scatter(N, fidx, emb_rgb, 0)
    rgb_N[~supported] = UNSUPPORTED_RGB
    origin_N = np.where(final >= 0, 1, 0).astype(np.int64)
    core_N = final.copy()
    grown_N = final.copy()
    if part is not None and "core" in part:
        g = part["gaussian_id"].astype(np.int64)
        core_N = scatter(N, g, part["core"].astype(np.int64), -1)
        grown_N = scatter(N, g, part["grown"].astype(np.int64), -1)
        origin_N = scatter(N, g, part["origin"].astype(np.int64), 0)
    else:
        notes.append("{} has no cores / growth stages (partition {}): core = grown = final".format(
            object_id, ((orec.get("segmentation") or {}).get("partition") or {}).get("mode", orec["backend"])))
    if dbg["gaussian_ply"]:
        from fruit3dgspp.reasoning import contrastive_partition as CP
        wr.column("inst_embedding_pca", "rgb", rgb_N, "contrastive",
                  "16-D instance embedding, fixed PCA basis {} (grey = no embedding)".format(basis["hash"][:10]))
        wr.column("inst_embedding_supported", "flag", supported, "contrastive", "Gaussian has an embedding")
        wr.column("inst_core_id", "id", core_N, "contrastive", "conservative core id (-1 none)")
        wr.column("inst_grown_id", "id", grown_N, "contrastive", "label after growth, before refinement (-1 none)")
        wr.column("inst_final_id", "id", final, "contrastive", "final instance of {} (-1 none)".format(object_id))
        wr.column("inst_membership_origin", "code", origin_N, "contrastive",
                  ", ".join("{} {}".format(k, v) for k, v in sorted(CP.ORIGIN.items())))
        if part is not None:
            g = part["gaussian_id"].astype(np.int64)
            if "margin" in part:
                wr.column("inst_assignment_margin", "scalar", scatter(N, g, part["margin"].astype(np.float32),
                                                                      np.nan),
                          "contrastive", "growth score margin best - second (NaN: not grown)")
            wr.column("inst_unresolved_reason", "code", scatter(N, g, part["unresolved_reason"].astype(np.int64), 0),
                      "contrastive", ", ".join("{} {}".format(k, v) for k, v in sorted(CP.REASONS.items())))
            wr.column("inst_local_spacing", "scalar", scatter(N, g, part["local_spacing"].astype(np.float32),
                                                              np.nan), "contrastive", "local spacing h_i (scene units)")
            wr.column("inst_mv_support", "scalar", scatter(N, g, part["embedding_support"].astype(np.float32),
                                                           np.nan), "contrastive",
                      "embedding support: total rendering contribution over the feature views")
        if cmp is not None:
            wr.column("cmp_final_id", "id", cmp["final"], "contrastive",
                      "final instance of the compare extraction {} (-1 none)".format(compare_id))
            if cmp["basis"] is not None:
                c_rgb = scatter(N, cmp["fidx"], embedding_rgb(cmp["E"], cmp["basis"]), 0)
                c_rgb[~scatter(N, cmp["fidx"], np.ones(len(cmp["fidx"]), bool), False)] = UNSUPPORTED_RGB
                wr.column("cmp_embedding_pca", "rgb", c_rgb, "contrastive",
                          "compare embedding PCA ({})".format(cmp["basis_note"]))
    wr.ply("contrastive/embedding_pca_centres.ply", means[fidx], emb_rgb,
           [("gaussian_id", fidx.astype(np.int32)), ("instance_final", final[fidx].astype(np.int32))],
           layer="contrastive", quantity="fruit Gaussian centres coloured by the embedding PCA (basis {})".format(
               basis["hash"][:10]), ids=fidx)
    # ---------------------------------------------------------------- signed edges
    edge_rec = None
    pairs = []
    if aff is not None:
        ei, ej = aff["i"].astype(np.int64), aff["j"].astype(np.int64)
        cost, R, hard = aff["signed_cost"], aff["R_mv"], aff["hard"].astype(bool)
        order = np.lexsort((-R, ~hard))
        keep = order[:EDGE_CAP]
        col = np.where((cost[keep] > 0)[:, None], [0, 200, 0], [220, 40, 40])
        col[R[keep] <= 0] = [150, 150, 150]
        col[hard[keep]] = [0, 220, 255]
        nodes = np.unique(np.r_[ei[keep], ej[keep]])
        loc = np.full(F, -1, np.int64)
        loc[nodes] = np.arange(len(nodes))
        wr.edge_ply("contrastive/signed_edges.ply", means[fidx[nodes]], loc[ei[keep]], loc[ej[keep]],
                    col.astype(np.uint8),
                    [(k, aff[k][keep].astype(np.float32)) for k in ("cosine", "distance", "A_mv", "R_mv", "affinity",
                                                                    "signed_cost")] +
                    [("hard", hard[keep].astype(np.int32)), ("type", aff["type"][keep].astype(np.int32))],
                    [("gaussian_id", fidx[nodes].astype(np.int32))], layer="contrastive",
                    quantity="green attractive (cost > 0), red repulsive (cost < 0), grey R_mv = 0 (no multi-view "
                             "reliability), cyan hard cannot-link")
        edge_rec = {"edges_total": int(len(ei)), "edges_written": int(len(keep)), "cap": EDGE_CAP,
                    "order": "hard first, then R_mv descending (deterministic)"}
        pairs = touching_pairs(ei, ej, aff["type"] == 0, final[fidx], dbg.get("contrastive_pairs", 3))
    elif orec["backend"] == "contrastive_mv":
        notes.append("no instance_affinity.npz (partition mode without a signed graph)")
    # ---------------------------------------------------------------- touching pairs
    pair_rows = []
    if pairs:
        from fruit3dgspp.features import mcm_regions as MR
        from fruit3dgspp.reasoning.contrastive_instances import smallest_proposal_labels
        rid = (orec.get("segmentation") or {}).get("region_id")
        rdir = man = None
        if rid:
            rdir, man = MR.load_regions(out, rid)
        else:
            notes.append("extraction does not record its region id: no SAM label crops")
        inst_local = final[fidx]
        for a, b, ne in pairs:
            ma, mb = inst_local == a, inst_local == b
            proto = E[ma].mean(0)
            proto /= max(np.linalg.norm(proto), 1e-12)
            cos_a = E @ proto
            m_ab = (inst_local[ei] == a) & (inst_local[ej] == b) | (inst_local[ei] == b) & (inst_local[ej] == a)
            pl = aff["pseudo_label"][m_ab]
            row = {"a": a, "b": b, "local_edges": ne, "edges_between": int(m_ab.sum()),
                   "same": int((pl == 1).sum()), "different": int((pl == -1).sum()), "unknown": int((pl == 0).sum()),
                   "hard": int(aff["hard"][m_ab].sum()), "attractive_cost": int((aff["signed_cost"][m_ab] > 0).sum()),
                   "cos_to_a_median": {"a": float(np.median(cos_a[ma])), "b": float(np.median(cos_a[mb]))},
                   "views": []}
            pts = means[fidx[ma | mb]]
            counts = pair_visible_area(cams, gaussians, pipe, N, fidx[ma], fidx[mb], dbg["min_known"])
            vsel = [cams[k] for k in np.lexsort((np.arange(len(cams)), -np.asarray(counts)))[:3]]
            heat_vals = scatter(N, fidx[ma | mb], cos_a[ma | mb], 0.0)
            known = scatter(N, fidx[ma | mb], np.ones(int((ma | mb).sum()), np.float32), 0.0)
            pd = "contrastive/pairs/{}_{}/".format(a, b)
            for cam in vsel:
                with __import__("torch").no_grad():
                    rgb = (cam.original_image.detach().clamp(0, 1).permute(1, 2, 0).cpu().numpy() * 255).astype(
                        np.uint8)
                H, W = rgb.shape[:2]
                box = _crop_box(cam, pts, 0.25, H, W)
                if box is None:
                    continue
                y0, y1, x0, x1 = box
                fin = Vz.render_label_colors(cam, gaussians, pipe, final, rgb)
                V, _, _ = Vz.render_scalar(cam, gaussians, pipe, heat_vals, known, dbg["min_known"])
                heat = VD.scalar_rgb(V.reshape(-1), -1.0, 1.0, missing=tuple(int(x) for x in UNSUPPORTED_RGB)
                                     ).reshape(H, W, 3)
                tiles = [Vz.caption(rgb[y0:y1, x0:x1], "RGB {}".format(cam.image_name)),
                         Vz.caption(fin[y0:y1, x0:x1], "final ids {} / {}".format(a, b)),
                         Vz.caption(heat[y0:y1, x0:x1], "cos to prototype of {} (-1..1, grey none)".format(a))]
                if rdir is not None:
                    masks0, _, (H0, W0), _ = MR.read_view_proposals(rdir, man, cam.image_name)
                    masks, _ = MR.map_masks_nearest(masks0, H0, W0, H, W)
                    lab = smallest_proposal_labels(masks, H, W)
                    tiles.insert(1, Vz.caption(Vz.colorize_labels(lab, rgb)[y0:y1, x0:x1], "SAM labels (smallest)"))
                stem = cam.image_name.rsplit(".", 1)[0]
                wr.png(pd + stem + ".png", _tile_grid(tiles, len(tiles)), layer="contrastive", view=cam.image_name,
                       role="pair {}-{}".format(a, b))
                row["views"].append({"image_name": cam.image_name, "visible_area_px": counts[cams.index(cam)],
                                     "crop_yx": [int(y0), int(y1), int(x0), int(x1)]})
            pair_rows.append(row)
        from fruit3dgspp.io import write_json
        write_json(wr.path("contrastive/pairs.json"),
                   {"rule": "final-instance pairs with the most local graph edges between them; views: the 3 "
                            "cameras with the largest rendered visible area of the less visible instance",
                    "pairs": pair_rows})
        wr.files.append({"path": "contrastive/pairs.json", "kind": "json", "layer": "contrastive"})
    # ---------------------------------------------------------------- per-view renders
    unresolved = fidx[final[fidx] < 0]
    extra = problem_views([c for c in cams], means, unresolved, dbg.get("instance_problem_views", 2),
                          {c.image_name for c, _, _ in sel})
    sel2 = list(sel) + [(c, "feature", "difficult view: {} unresolved fruit centres in view".format(k))
                        for c, k in extra]
    emb_known = scatter(N, fidx, np.ones(F, np.float32), 0.0)
    comps = scatter(N, fidx, emb_rgb.astype(np.float32) / 255.0, 0.0)
    reason_N = scatter(N, part["gaussian_id"].astype(np.int64), part["unresolved_reason"].astype(np.int64), 0) \
        if part is not None else np.where((final < 0) & supported, 1, 0)
    if dbg["instance_renders"]:
        for cam, role, _ in progress(sel2, "[debug-field] contrastive renders", unit="view"):
            if cam.image_name in photos:
                rgb = photos[cam.image_name]
            else:
                import torch
                with torch.no_grad():
                    rgb = (cam.original_image.detach().clamp(0, 1).permute(1, 2, 0).cpu().numpy() * 255).astype(
                        np.uint8)
            H, W = rgb.shape[:2]
            vd = "contrastive/views/{}/".format(_stem(cam, role))
            V, _, _ = Vz.render_channels(cam, gaussians, pipe, comps, emb_known, dbg["min_known"])
            emb_img = np.where(np.isfinite(V[0])[..., None], np.nan_to_num(V).transpose(1, 2, 0) * 255.0,
                               UNSUPPORTED_RGB[None, None]).clip(0, 255).astype(np.uint8)
            core_img = Vz.render_label_colors(cam, gaussians, pipe, core_N, rgb)
            fin_img = Vz.render_label_colors(cam, gaussians, pipe, final, rgb)
            Vo, _, _ = Vz.render_channels(cam, gaussians, pipe, np.eye(5, dtype=np.float32)[np.clip(origin_N, 0, 4)],
                                          supported.astype(np.float32), dbg["min_known"])
            ol = np.argmax(np.nan_to_num(Vo, nan=-1), 0)
            org = overlay(rgb, ORIGIN_RGB[ol].astype(np.float64), np.isfinite(Vo[0]) & (ol > 0))
            nr = len(REASON_RGB)
            Vr, _, _ = Vz.render_channels(cam, gaussians, pipe, np.eye(nr, dtype=np.float32)[np.clip(reason_N, 0,
                                                                                                    nr - 1)],
                                          supported.astype(np.float32), dbg["min_known"])
            rl = np.argmax(np.nan_to_num(Vr, nan=-1), 0)
            rea = overlay(rgb, REASON_RGB[rl].astype(np.float64), np.isfinite(Vr[0]) & (rl > 0))
            imgs = [("embedding_pca", emb_img, "embedding PCA (grey: no fruit embedding)"),
                    ("cores", core_img, "cores"), ("final", fin_img, "final {}".format(object_id)),
                    ("origin", org, "origin: blue core, green grown, orange reassigned, magenta attached"),
                    ("unresolved", rea, "unresolved reason (colour = code, partition REASONS)")]
            if cmp is not None:
                imgs.append(("compare_final", Vz.render_label_colors(cam, gaussians, pipe, cmp["final"], rgb),
                             "final {}".format(compare_id)))
                if cmp["basis"] is not None:
                    c_known = scatter(N, cmp["fidx"], np.ones(len(cmp["fidx"]), np.float32), 0.0)
                    c_comps = scatter(N, cmp["fidx"], embedding_rgb(cmp["E"], cmp["basis"]).astype(np.float32) / 255.,
                                      0.0)
                    Vc, _, _ = Vz.render_channels(cam, gaussians, pipe, c_comps, c_known, dbg["min_known"])
                    imgs.append(("compare_embedding_pca",
                                 np.where(np.isfinite(Vc[0])[..., None], np.nan_to_num(Vc).transpose(1, 2, 0) * 255.,
                                          UNSUPPORTED_RGB[None, None]).clip(0, 255).astype(np.uint8),
                                 "compare embedding ({})".format(cmp["basis_note"])))
            for nm, im, _ in imgs:
                wr.png(vd + nm + ".png", im, (H, W), layer="contrastive", view=cam.image_name, role=role)
            tiles = [Vz.caption(rgb, "RGB {} ({})".format(cam.image_name, role))] + [Vz.caption(im, cap)
                                                                                     for _, im, cap in imgs]
            wr.png(vd + "panel.png", _tile_grid(tiles, 4), layer="contrastive", view=cam.image_name, role=role)
    manifest["layers"]["contrastive"] = {
        "status": "DONE", "backend": orec["backend"], "object_id": object_id, "compare_object_id": compare_id,
        "embedding_basis": {"hash": basis["hash"], "explained_variance": basis["explained_variance"].tolist(),
                            "samples": basis["samples"], "percentiles": basis["percentiles"]},
        "signed_edges": edge_rec, "touching_pairs": len(pair_rows),
        "difficult_views": [{"image_name": c.image_name, "unresolved_centres_in_view": k} for c, k in extra],
        "notes": notes}
    return sel2
