"""3D contrastive instance features from SAM proposals (object-extract backend "contrastive").

Replaces the cross-view region association of MCM by a feature that is consistent across views by construction:
every Gaussian i carries one unit vector e_i in R^D, and a view renders it with the same alpha compositing as RGB,

    f(p) = sum_i beta_i(p) e_i,  beta_i(p) = alpha_i(p) T_i(p)   (all contributors, features.lifting weights)

normalised per pixel. Training (geometry and semantic field frozen; only e is optimised):
  * pixel labels of a view: the SMALLEST cached SAM proposal covering the pixel (painted largest -> smallest, so
    a small fruit mask wins over a large canopy mask); pixels outside every proposal are unused;
  * per step one view, `pixels` sampled pixels (share `fruit_share` among pixels the semantic field renders as
    target fruit), each with `positives` same-label and `negatives` different-label partners, and the
    multi-positive InfoNCE of reasoning.contrastive.multi_positive_infonce at temperature `tau`;
  * optional 3D term (lambda_3d > 0): mean (1 - cos) between each fruit Gaussian and its `knn` nearest fruit
    Gaussians (a smoothness prior; it also pulls touching fruits together, so it is off by default).
Instances: the target-fruit Gaussians of the semantic field are linked when they lie within
radius_nn_multiple x (median nearest-neighbour distance among them) AND cos(e_i, e_j) >= min_cos; connected
components with >= min_object_gaussians Gaussians are objects, smaller ones stay unresolved.

The reference masks are never read (proposals are generated SAM output, opened through the hash-checked cache).
"""

import time

import numpy as np

CONTRASTIVE_VERSION = "1"
UNRESOLVED_REASONS = {0: "accepted", 1: "component_below_min_object_gaussians"}


def smallest_proposal_labels(masks, H, W):
    """[H, W] int64 id of the smallest proposal covering each pixel (-1 = none).

    masks: features.mcm_regions.RegionMask list at render size. Painting from the largest to the smallest area
    makes a small (fruit-sized) proposal win over every larger proposal that contains it.
    """
    lab = np.full((H, W), -1, np.int64)
    area = np.array([m.crop.sum() for m in masks], np.int64)
    for k in np.argsort(-area, kind="stable"):
        x0, y0, x1, y1 = masks[k].bbox
        lab[y0:y1 + 1, x0:x1 + 1][masks[k].crop] = k
    return lab


def sample_pixel_pool(lab, is_fruit, pool, fruit_share, rng):
    """(flat pixel index [n], label [n]) of one view: up to `pool` labelled pixels, fruit_share of them fruit.

    lab: [H, W] proposal ids (-1 none); is_fruit: [H, W] bool rendered target-fruit pixels.
    """
    lab, fr = lab.reshape(-1), np.asarray(is_fruit, bool).reshape(-1)
    ok = lab >= 0
    a, b = np.nonzero(ok & fr)[0], np.nonzero(ok & ~fr)[0]
    na = min(a.size, int(pool * fruit_share))
    nb = min(b.size, pool - na)
    sel = np.concatenate([rng.choice(a, na, replace=False) if na else a[:0],
                          rng.choice(b, nb, replace=False) if nb else b[:0]])
    return sel.astype(np.int64), lab[sel]


def sample_pairs(labels, n_pos, n_neg, gen):
    """Positive / negative partners of every sampled pixel (torch, on labels.device).

    Returns (pos [A, n_pos] indices, wp [A, n_pos] float 1 = a same-label partner other than the anchor,
    neg [A, n_neg] indices, nmask [A, n_neg] bool = a different-label partner).
    """
    import torch
    A = labels.numel()
    order = torch.argsort(labels)
    uniq, counts = torch.unique_consecutive(labels[order], return_counts=True)
    start = torch.cumsum(counts, 0) - counts
    grp = torch.searchsorted(uniq, labels)
    r = torch.randint(0, 1 << 30, (A, n_pos), generator=gen, device=labels.device)
    pos = order[start[grp][:, None] + r % counts[grp][:, None]]
    me = torch.arange(A, device=labels.device)[:, None]
    wp = ((labels[pos] == labels[:, None]) & (pos != me)).float()
    neg = torch.randint(0, A, (A, n_neg), generator=gen, device=labels.device)
    return pos, wp, neg, labels[neg] != labels[:, None]


def pair_loss(En, pt, gen):
    """Verified multi-view pair term of backend contrastive_mv (spec 6.1) on unit embeddings En [N, D].

    pt: dict pos_i / pos_j / pos_w, neg_i / neg_j / neg_w (CUDA tensors of Gaussian ids and confidences),
    margin, max_pairs, optional pos_anchor / neg_anchor (dicts i, j, w: verified anchor pairs, contact refinement
    6.4; half of each draw is reserved for them). Up to max_pairs pairs of each sign are drawn without replacement
    per call;
    L_pos = weighted mean (1 - c), L_neg = weighted mean max(0, c - margin)^2, L = (L_pos + L_neg) / 2.
    Returns (L, mean positive cosine, mean negative cosine).
    """
    import torch

    def draw(n, cap):
        """Indices of up to cap pairs out of n, without replacement."""
        return torch.randperm(n, generator=gen, device=En.device)[:int(cap)]

    def side(key):
        """(cosines, weights) of the drawn pairs of one sign; with a verified anchor pool (pt key + "_anchor",
        contact refinement 6.4) half of the draw is reserved for it when it is not empty."""
        cap = int(pt["max_pairs"])
        extra = pt.get(key + "_anchor")
        parts = []
        if extra is not None and len(extra["i"]):
            k = draw(len(extra["i"]), cap // 2)
            parts.append((extra["i"][k], extra["j"][k], extra["w"][k]))
            cap -= len(k)
        if len(pt[key + "_i"]):
            k = draw(len(pt[key + "_i"]), cap)
            parts.append((pt[key + "_i"][k], pt[key + "_j"][k], pt[key + "_w"][k]))
        i = torch.cat([q[0] for q in parts])
        j = torch.cat([q[1] for q in parts])
        return (En[i] * En[j]).sum(1), torch.cat([q[2] for q in parts])
    if pt.get("pos_anchor") is None and pt.get("neg_anchor") is None:      # the original draw, unchanged
        a = draw(len(pt["pos_i"]), pt["max_pairs"])
        b = draw(len(pt["neg_i"]), pt["max_pairs"])
        cp = (En[pt["pos_i"][a]] * En[pt["pos_j"][a]]).sum(1)
        cn = (En[pt["neg_i"][b]] * En[pt["neg_j"][b]]).sum(1)
        wp, wn = pt["pos_w"][a], pt["neg_w"][b]
    else:
        cp, wp = side("pos")
        cn, wn = side("neg")
    lp = (wp * (1.0 - cp)).sum() / wp.sum().clamp_min(1e-12)
    ln = (wn * torch.relu(cn - float(pt["margin"])) ** 2).sum() / wn.sum().clamp_min(1e-12)
    return 0.5 * (lp + ln), float(cp.mean()), float(cn.mean())


def pair_weight_schedule(step, steps, lam, warmup, ramp):
    """lambda_mv at a step: 0 for the first warmup share of the steps, linear ramp over the next ramp share, then
    lam (spec 6.1 warm-up)."""
    t = step / float(max(steps, 1))
    if t < warmup:
        return 0.0
    if ramp <= 0 or t >= warmup + ramp:
        return float(lam)
    return float(lam) * (t - warmup) / ramp


def pixel_pair_masks(w, keys, labels, pos, wp, neg, nmask):
    """Boundary-aware pair selection of one 2D InfoNCE batch (contact refinement 6.3) -> (anchor_weight [A],
    wp [A, P], nmask [A, M]).

    w: [A] pixel reliability in [0, 1] (interior weight of the pixel's smallest proposal; 0 = border / unreliable
    region); keys: sorted int64 tensor of label pairs min * K + max that may be fragments of one fruit (shared
    discounting parent, K = keys_base) or None; labels: [A] proposal ids; pos / neg sampled partner indices,
    wp / nmask their weights / validity (sample_pairs). An anchor is weighted by its reliability, a positive by
    the partner's, a negative is kept only when the partner is reliable (w > 0) and the two labels are not
    possible fragments. With all weights 1 and no keys the outputs equal (ones, wp, nmask): the loss is the
    original one exactly.
    """
    import torch
    wpos = wp * w[pos]
    nm = nmask & (w[neg] > 0)
    if keys is not None and keys["keys"].numel():
        a, b = labels[:, None].expand_as(neg), labels[neg]
        k = torch.minimum(a, b) * keys["base"] + torch.maximum(a, b)
        i = torch.searchsorted(keys["keys"], k).clamp(max=keys["keys"].numel() - 1)
        nm = nm & (keys["keys"][i] != k)
    return w, wpos, nm


def train_features(cams, gaussians, pipe, pools, fruit_idx, knn_idx, cc, log=print, pair_term=None,
                   reliability=None):
    """Optimise the per-Gaussian unit features e [N, D] (see the module docstring) -> (E numpy, history dict).

    pools: per camera (pixel index, label) from sample_pixel_pool; fruit_idx [F] and knn_idx [F, k] Gaussian ids
    of the 3D term; cc: contrastive_instances config. pair_term (backend contrastive_mv, optional): pair_loss
    inputs plus lam / warmup / ramp of pair_weight_schedule; None leaves the training exactly as before (no
    extra random draws). reliability (optional, contact refinement 6.3): per camera (w [pool] pixel reliability
    aligned with the pool, keys sorted int64 fragment-pair keys, key base) for pixel_pair_masks; None keeps the
    original loss (no extra random draws in either case).
    """
    import torch
    from gaussian_renderer import render_feature_field
    from fruit3dgspp.reasoning.contrastive import multi_positive_infonce
    N = int(gaussians.get_xyz.shape[0])
    rng = np.random.default_rng(int(cc["seed"]))
    torch.manual_seed(int(cc["seed"]))
    gen = torch.Generator(device="cuda")
    gen.manual_seed(int(cc["seed"]))
    E = torch.nn.Parameter(torch.randn(N, int(cc["dim"]), device="cuda") * 0.1)
    opt = torch.optim.Adam([E], lr=float(cc["lr"]))
    fi = torch.as_tensor(fruit_idx, device="cuda")
    fj = torch.as_tensor(knn_idx, device="cuda")
    usable = [k for k, (idx, lab) in enumerate(pools) if len(idx) >= 2]
    if not usable:
        raise ValueError("no view has labelled proposal pixels to train on")
    steps, t0, hist, every = int(cc["steps"]), time.time(), [], max(1, int(cc["steps"]) // 10)
    for s in range(steps):
        v = usable[int(rng.integers(len(usable)))]
        idx, lab = pools[v]
        pick = rng.choice(len(idx), min(int(cc["pixels"]), len(idx)), replace=False)
        En = torch.nn.functional.normalize(E, dim=1)
        f = render_feature_field(cams[v], gaussians, pipe, En, detach_geometry=True)["render"]
        f = f.reshape(f.shape[0], -1)[:, torch.as_tensor(idx[pick], device="cuda")]
        z = torch.nn.functional.normalize(f.T, dim=1)
        labels = torch.as_tensor(lab[pick], device="cuda")
        pos, wp, neg, nmask = sample_pairs(labels, int(cc["positives"]), int(cc["negatives"]), gen)
        aw = None
        if reliability is not None:
            rw, rkeys, rbase = reliability[v]
            wt = torch.as_tensor(rw[pick], dtype=torch.float32, device="cuda")
            kt = {"keys": torch.as_tensor(rkeys, dtype=torch.long, device="cuda"), "base": int(rbase)}
            aw, wp, nmask = pixel_pair_masks(wt, kt, labels, pos, wp, neg, nmask)
        loss, _ = multi_positive_infonce(z, z[pos], wp, z[neg], nmask, float(cc["tau"]), anchor_weight=aw)
        l3 = torch.zeros((), device="cuda")
        if float(cc["lambda_3d"]) > 0 and len(fruit_idx):
            b = torch.randint(0, len(fruit_idx), (min(8192, len(fruit_idx)),), generator=gen, device="cuda")
            l3 = (1.0 - (En[fi[b]][:, None, :] * En[fj[b]]).sum(-1)).mean()
        total = loss + float(cc["lambda_3d"]) * l3
        lmv, cpos, cneg, lam_t = 0.0, float("nan"), float("nan"), 0.0
        if pair_term is not None:
            lam_t = pair_weight_schedule(s, steps, pair_term["lam"], pair_term["warmup"], pair_term["ramp"])
            if lam_t > 0:
                lmv_t, cpos, cneg = pair_loss(En, pair_term, gen)
                total = total + lam_t * lmv_t
                lmv = float(lmv_t)
        opt.zero_grad(set_to_none=True)
        total.backward()
        gnorm = float(E.grad.norm()) if pair_term is not None and E.grad is not None else float("nan")
        opt.step()
        hist.append((float(loss), float(l3), lmv, lam_t, cpos, cneg, gnorm))
        if (s + 1) % every == 0 or s + 1 == steps:
            h = np.array(hist[-every:])
            msg = "[contrastive] step {}/{}: contrastive loss {:.4f}, 3d {:.4f}".format(
                s + 1, steps, h[:, 0].mean(), h[:, 1].mean())
            if pair_term is not None:
                msg += ", pair loss {:.4f} (lambda {:.3f}, cos same {:.3f} / different {:.3f}, grad {:.3g})".format(
                    h[:, 2].mean(), h[-1, 3], np.nanmean(h[:, 4]) if np.isfinite(h[:, 4]).any() else float("nan"),
                    np.nanmean(h[:, 5]) if np.isfinite(h[:, 5]).any() else float("nan"), np.nanmean(h[:, 6]))
            log(msg + ", {:.0f} s".format(time.time() - t0))
    H = np.array(hist)
    rec = {"steps": steps, "seconds": round(time.time() - t0, 1),
           "loss_first_tenth": float(H[:every, 0].mean()), "loss_last_tenth": float(H[-every:, 0].mean())}
    if pair_term is not None:
        on = H[:, 3] > 0
        rec["pair_term"] = {"steps_active": int(on.sum()),
                            "pair_loss_first_active_tenth": float(H[on][:max(1, on.sum() // 10), 2].mean())
                            if on.any() else None,
                            "pair_loss_last_tenth": float(H[-every:, 2].mean()) if on.any() else None}
    return torch.nn.functional.normalize(E.detach(), dim=1).cpu().numpy(), rec


def cluster_instances(means, fruit, E, radius_nn_multiple, min_cos, min_size):
    """Instances of the fruit Gaussians: radius graph edges with cos(e_i, e_j) >= min_cos, components >= min_size.

    Args:
        means: [N, 3] Gaussian centres; fruit: [N] bool target-fruit Gaussians; E: [N, D] or [F, D] unit features
            (rows of the fruit Gaussians when F = fruit.sum()).
    Returns:
        (instance [N] int64, -1 = none; info dict with the radius, nearest-neighbour median and counts).
    """
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    from scipy.spatial import cKDTree
    fidx = np.nonzero(np.asarray(fruit, bool))[0]
    N = len(fruit)
    inst = np.full(N, -1, np.int64)
    if fidx.size < 2:
        return inst, {"fruit_gaussians": int(fidx.size), "objects": 0}
    Ef = E if len(E) == fidx.size else E[fidx]
    pts = np.asarray(means, np.float64)[fidx]
    tree = cKDTree(pts)
    nn = float(np.median(tree.query(pts, k=2)[0][:, 1]))
    r = float(radius_nn_multiple) * nn
    pairs = tree.query_pairs(r, output_type="ndarray")
    if len(pairs):
        pairs = pairs[(Ef[pairs[:, 0]] * Ef[pairs[:, 1]]).sum(1) >= float(min_cos)]
    n = fidx.size
    A = coo_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])), shape=(n, n))
    k, lab = connected_components(A, directed=False)
    sizes = np.bincount(lab, minlength=k)
    big = np.nonzero(sizes >= int(min_size))[0]
    # object ids ordered by size (largest first) for stable, readable ids
    big = big[np.argsort(-sizes[big], kind="stable")]
    remap = -np.ones(k, np.int64)
    remap[big] = np.arange(big.size)
    inst[fidx] = remap[lab]
    return inst, {"fruit_gaussians": int(n), "nn_median": nn, "radius": r, "edges_kept": int(len(pairs)),
                  "components": int(k), "objects": int(big.size), "assigned_gaussians": int((inst >= 0).sum())}


def label_pools(cams, gaussians, pipe, rdir, man, cls, valid, cc, reliability=None):
    """Per-camera (pixel index, proposal label) training pools of the smallest-wins proposal labels, and the
    proposal file records (hash-checked cache reads). One seeded generator (cc seed) runs over the views in order.

    reliability (optional, contact refinement 6.3): dict views (cached contrastive_mv observations, same camera
    order) and ev (evidence settings). Then a third value is returned: per camera (w [pool] interior weight of
    each pooled pixel's proposal, 0 for unreliable regions; sorted fragment-pair keys; key base) for
    train_features. The pools themselves (and the generator draws) are unchanged."""
    from fruit3dgspp.debug_field import class_render
    from fruit3dgspp.features import mcm_regions as MR
    from fruit3dgspp.progress import progress
    from fruit3dgspp.reasoning import semantic_classes as SC
    rng = np.random.default_rng(int(cc["seed"]))
    pools, files, rel = [], [], []
    for cam in progress(cams, "[contrastive] proposal label pools", unit="view"):
        masks0, _, (H0, W0), frec = MR.read_view_proposals(rdir, man, cam.image_name)
        H, W = int(cam.image_height), int(cam.image_width)
        masks, _ = MR.map_masks_nearest(masks0, H0, W0, H, W)
        lab = smallest_proposal_labels(masks, H, W)
        cmap, _ = class_render(cam, gaussians, pipe, cls, valid, 0.05)
        pools.append(sample_pixel_pool(lab, cmap == SC.TARGET, int(cc["pool"]), float(cc["fruit_share"]), rng))
        files.append(frec)
        if reliability is not None:
            rel.append(pixel_reliability(lab, pools[-1][0], reliability["views"][len(pools) - 1], cam.image_name,
                                         reliability["ev"]))
    if reliability is not None:
        return pools, files, rel
    return pools, files


def pixel_reliability(lab, pix, view, image_name, ev):
    """(w [len(pix)] float32, fragment keys sorted int64, key base) of one view for pixel_pair_masks.

    lab: [H, W] smallest-wins labels; pix: pooled flat pixel indices; view: the cached observation of this camera
    (region metadata, checked by image name); ev: evidence settings. w = interior weight (interior_evidence) of
    the pixel's proposal when its SAM quality reaches region_min_quality, else 0, for proposals of every class:
    leaf, wood and background pixels stay ordinary anchors and negatives, only their proposal borders become
    uncertain (spec 6.3: keep robust negatives outside the contacts). keys = label pairs sharing a discounting
    parent proposal (the pair-evidence parent rule), whose negatives are omitted.
    """
    from fruit3dgspp.reasoning import interior_evidence as IE
    from fruit3dgspp.reasoning.instance_pair_evidence import region_reliability, shared_parent_keys
    vname = view.get("image_name")
    if vname is not None and str(vname) != image_name:
        raise ValueError("pixel reliability: observation of {} used for camera {}".format(vname, image_name))
    _, msup, comp = region_reliability(view, ev)
    ok = (np.asarray(view["quality"]) >= ev["region_min_quality"]) & (np.asarray(view["region_px"]) > 0)
    W, _, _ = IE.interior_weights(lab, np.nonzero(ok)[0], ev)
    disc = msup & ~comp if ev["negative_parent_scope"] == "fruit_level" else msup
    return W.reshape(-1)[pix].astype(np.float32), shared_parent_keys(view, disc), np.int64(view["n_regions"])


def fruit_knn(means, fidx, k):
    """[F, k] Gaussian ids of the k nearest fruit Gaussians of each fruit Gaussian (input of the lambda_3d term)."""
    from scipy.spatial import cKDTree
    if fidx.size > k:
        pts = np.asarray(means, np.float64)[fidx]
        return fidx[cKDTree(pts).query(pts, k=k + 1)[1][:, 1:]]
    return np.zeros((fidx.size, k), np.int64) + (fidx[:1] if fidx.size else 0)


def extract_contrastive_instances(dataset, out, cfg, srec, sem, cams, gaussians, pipe, means, log=print):
    """Backend "contrastive" of object-extract.

    Proposals: cfg mcm.region_id (the hash-checked propose-regions cache MCM reads; checked against the semantic
    field's views and the dataset image bytes). Returns dict instance [N], semantic_class [N] (the field's,
    unchanged), reason [N] (UNRESOLVED_REASONS: 1 = fruit Gaussian in a component below min_object_gaussians),
    features [F, D] and fruit_idx [F] of the target-fruit Gaussians, info, files (proposal files opened).
    """
    from fruit3dgspp.features import mcm_regions as MR
    from fruit3dgspp.reasoning import semantic_classes as SC
    cc = cfg["contrastive_instances"]
    region_id = cfg["mcm"]["region_id"]
    if not region_id:
        raise ValueError("object-extract with backend contrastive needs proposals: --region-id <reg_id> | latest")
    rdir, man = MR.load_regions(out, region_id)
    MR.check_regions(man, srec, [c.image_name for c in cams], dataset)
    cls, valid = sem["class"].astype(np.int64), sem["valid"].astype(bool)
    fruit = valid & (cls == SC.TARGET)
    pools, files = label_pools(cams, gaussians, pipe, rdir, man, cls, valid, cc)
    log("[contrastive] {} views, labelled pixels per view median {}, {} target-fruit Gaussians".format(
        len(cams), int(np.median([len(p[0]) for p in pools])), int(fruit.sum())))
    fidx = np.nonzero(fruit)[0]
    knn = fruit_knn(means, fidx, int(cc["knn"]))
    E, trec = train_features(cams, gaussians, pipe, pools, fidx, knn, cc, log=log)
    inst, cinfo = cluster_instances(means, fruit, E, cc["radius_nn_multiple"], cc["min_cos"],
                                    cc["min_object_gaussians"])
    log("[contrastive] {} objects, {} of {} target-fruit Gaussians assigned (radius {:.4g}, min cos {})".format(
        cinfo["objects"], cinfo.get("assigned_gaussians", 0), cinfo["fruit_gaussians"], cinfo.get("radius", 0.0),
        cc["min_cos"]))
    reason = np.where(fruit & (inst < 0), 1, 0).astype(np.int8)
    return {"instance": inst, "semantic_class": cls.copy(), "reason": reason, "features": E[fidx], "fruit_idx": fidx,
            "info": {"contrastive_version": CONTRASTIVE_VERSION, "region_id": region_id, "training": trec,
                     "clustering": cinfo, "unassigned_fruit_gaussians": int((fruit & (inst < 0)).sum())},
            "files": files}
