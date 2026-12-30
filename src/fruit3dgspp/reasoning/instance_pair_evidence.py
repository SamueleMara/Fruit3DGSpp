"""Local 3D graph and multi-view SAME / DIFFERENT / UNKNOWN pair evidence for fruit instances (backend contrastive_mv).

Spec: Fruit3DGSpp_CODEX_Multiview_Contrastive_Clustering.md sections 4-5. Everything here is independent of the
learned instance embeddings (so embedding training may consume it without circularity) and of the evaluation masks
(the only masks are the cached, hash-checked SAM proposals of propose-regions).

Graph (section 4). ROI = the target-fruit Gaussians of the semantic field. For node i
    h_i = median of the positive distances to its `spacing_k` nearest ROI neighbours  (robust local spacing),
    d_ij = ||mu_i - mu_j|| / (sqrt(h_i h_j) + eps)                                       (scale-free distance),
local edges = undirected union of both directed `graph_k`-NN lists with d_ij <= max_local_distance, canonical i < j.
d_ij is invariant to an isotropic rescaling of the scene. Absent edges are never negatives.
Lifted edges (optional): pairs among the `lifted_search_k` nearest neighbours that are not local edges, with
d_ij <= max_lifted_distance, co-observed as dominant members of reliable fruit proposals in at least one view;
at most `max_lifted_per_node` per node, ranked by the number of such views, then distance, then ids.

Per-view observation (section 5.1). Pixel labels L_v(p) = the smallest cached SAM proposal covering p (the same
smallest-wins labels as backend contrastive; -1 = uncovered). With beta_ivp the exact compositing weight of the
frozen renderer (transpose of the full-contributor rasterizer, mcm_instances.view_signatures):
    z_iv = sum_p beta_ivp,   m_ivr = sum_{p: L_v(p)=r} beta_ivp,   q_ivr = m_ivr / z_iv,
    k_iv = sum_r q_ivr <= 1 (uncovered mass stays unknown),   omega_iv = z_iv / max_u z_iu.
Only ROI rows are kept (sparse per view, int64 ids, float32 values); occluders still take part in the render.

Pair evidence of one view (section 5.2), both nodes observed (z >= observation_min_mass, omega >=
observation_min_omega, k >= observation_min_known), else nothing:
    s_v = sum over positively reliable regions r of q_ivr q_jvr,
    d_v = q_iv,a q_jv,b  when the dominant regions a != b both hold >= dominant_region_min of the node's mass, are
          both reliable fruit regions and do not share a discounting raw parent proposal; else 0,
so 0 <= s_v + d_v <= k_iv k_jv <= 1. A region r is positively reliable when its labelled pixels have rendered known
coverage >= region_min_known and fruit share >= region_min_fruit_share, its SAM quality >= region_min_quality and it
is not composite (its raw mask does not contain >= 2 other fruit-supported proposals). A discounting parent is a
fruit-supported raw mask (negative_parent_scope fruit_supported) or, with fruit_level, a fruit-supported mask that
is not composite: a mask holding >= 2 fruit-supported proposals is a cluster of several fruits, so it must not veto
their separation (spec 5.2: only a plausible fruit-level parent discounts); whether two such proposals are one
fruit seen in fragments or two fruits is then left to the cross-view aggregation below. Rejected evidence stays
UNKNOWN; it is never reversed into the other sign. Observation weight w_v = min(omega_iv, omega_jv).

Aggregation (section 5.3). Views are grouped by the direction from the camera centre to the pair midpoint in a
fixed world frame: polar bands of view_bin_degrees on the angle from +z, each band split into
max(1, ceil(360 sin(band centre) / view_bin_degrees)) azimuth bins (atan2(y, x) in [0, 360)), so bins near the
poles are not degenerate. Inside a bin s and d are w-weighted means and the bin weighs max w; across bins
    S+ = sum_b w_b s_b,  S- = sum_b w_b d_b,  A_mv = (S+ + alpha) / (S+ + S- + 2 alpha),
    R_mv = (S+ + S-) / (S+ + S- + kappa),  U_mv = R_mv (2 A_mv - 1),  conflict = min(S+, S-) / (S+ + S- + eps).
No evidence: A_mv = 0.5, R_mv = 0, U_mv = 0. Bins are a diversity heuristic, not proof of independence.
The same reduction runs on two disjoint camera blocks (A / B: contiguous runs of the sorted views, alternating)
for the cross-fitted calibration of reasoning.instance_affinity.

Pseudo-labels (section 5.4), unsmoothed q_same = S+ / (S+ + S-) when S+ + S- > 0:
    SAME      q_same >= positive_share, >= min_evidence_bins positive bins, S+ + S- >= min_informative_mass;
    DIFFERENT q_same <= negative_share, >= min_evidence_bins negative bins, same mass;
    HARD      DIFFERENT with >= hard_min_bins negative bins, q_same <= hard_max_share and no bin with s_b >=
              hard_max_positive_bin (cannot-link); everything else UNKNOWN.
"""

import json
import os
import time

import numpy as np

EVIDENCE_VERSION = "1"
PARENT_CONTAINMENT = 0.9       # a raw proposal is a parent of a labelled region holding >= 90 % of its pixels
LABEL = {0: "unknown", 1: "same", -1: "different"}
REASON = {0: "evidence", 1: "never_co_observed", 2: "observed_without_reliable_region",
          3: "negative_discounted_shared_parent", 4: "insufficient_bins_or_mass", 5: "conflicting"}


# ----------------------------------------------------------------------------------------------------------------
# section 4: adaptive local graph and lifted candidates
# ----------------------------------------------------------------------------------------------------------------

def local_spacing(points, k, eps=1e-12):
    """(h [n] float64, info): median of the positive distances to the k nearest other points.

    Zero distances (duplicate centres) are excluded; a node without any positive neighbour distance gets the
    scene floor = 5th percentile of all positive neighbour distances (recorded as a fallback). n < 2: h = floor 1.
    """
    from scipy.spatial import cKDTree
    pts = np.asarray(points, np.float64)
    n = len(pts)
    if n < 2:
        return np.ones(n), {"nodes": n, "fallback_nodes": n, "floor": 1.0, "degenerate": True}
    kk = min(int(k) + 1, n)
    dist, _ = cKDTree(pts).query(pts, k=kk)
    dist = dist[:, 1:]
    pos = dist > eps
    allpos = dist[pos]
    floor = float(np.percentile(allpos, 5)) if allpos.size else 1.0
    d = np.where(pos, dist, np.nan)
    with np.errstate(all="ignore"):
        h = np.nanmedian(d, axis=1) if d.shape[1] else np.full(n, np.nan)
    bad = ~np.isfinite(h)
    h[bad] = floor
    h = np.maximum(h, floor)
    return h, {"nodes": n, "k": kk - 1, "fallback_nodes": int(bad.sum()), "floor": floor,
               "degenerate": not allpos.size, "spacing_median": float(np.median(h)),
               "spacing_p05": float(np.percentile(h, 5)), "spacing_p95": float(np.percentile(h, 95))}


def adaptive_distance(points, h, i, j, eps=1e-12):
    """d_ij = ||mu_i - mu_j|| / (sqrt(h_i h_j) + eps) for index arrays i, j (scale-free)."""
    p = np.asarray(points, np.float64)
    return np.linalg.norm(p[i] - p[j], axis=1) / (np.sqrt(h[i] * h[j]) + eps)


def canonical_pairs(i, j):
    """Unique undirected pairs (i < j, sorted by i then j, self pairs dropped) as int64 arrays."""
    i, j = np.asarray(i, np.int64), np.asarray(j, np.int64)
    a, b = np.minimum(i, j), np.maximum(i, j)
    keep = a != b
    a, b = a[keep], b[keep]
    if not a.size:
        return a, b
    n = int(b.max()) + 1
    key = np.unique(a * n + b)
    return key // n, key % n


def adaptive_graph(points, spacing_k, graph_k, max_d, mutual=False):
    """Local edges of section 4.2 -> dict i, j (int64, i < j), d (float64), h [n], info.

    mutual=True keeps only pairs found in both directions (diagnostic variant).
    """
    from scipy.spatial import cKDTree
    pts = np.asarray(points, np.float64)
    n = len(pts)
    h, sinfo = local_spacing(pts, spacing_k)
    if n < 2:
        z = np.zeros(0, np.int64)
        return {"i": z, "j": z, "d": np.zeros(0), "h": h, "info": {"nodes": n, "edges": 0, "spacing": sinfo}}
    kk = min(int(graph_k) + 1, n)
    _, nb = cKDTree(pts).query(pts, k=kk)
    src = np.repeat(np.arange(n, dtype=np.int64), kk - 1)
    dst = nb[:, 1:].reshape(-1).astype(np.int64)
    if mutual:
        n2 = np.int64(n)
        fwd = np.unique(src * n2 + dst)
        rev = dst * n2 + src
        both = np.isin(rev, fwd)
        src, dst = src[both], dst[both]
    i, j = canonical_pairs(src, dst)
    d = adaptive_distance(pts, h, i, j)
    keep = d <= float(max_d)
    i, j, d = i[keep], j[keep], d[keep]
    deg = np.bincount(np.concatenate([i, j]), minlength=n)
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    ncomp = connected_components(coo_matrix((np.ones(len(i)), (i, j)), shape=(n, n)), directed=False)[0]
    info = {"nodes": n, "edges": int(len(i)), "graph_k": kk - 1, "max_local_distance": float(max_d),
            "mutual": bool(mutual), "degree_median": float(np.median(deg)), "degree_min": int(deg.min()),
            "isolated_nodes": int((deg == 0).sum()), "components": int(ncomp),
            "distance_median": float(np.median(d)) if d.size else None, "spacing": sinfo}
    return {"i": i, "j": j, "d": d, "h": h, "info": info}


def lifted_candidates(points, h, local_i, local_j, search_k, max_d):
    """Candidate non-local pairs (i < j) among the search_k nearest neighbours with local-graph-absent pairs and
    max_local < d_ij <= max_d -> (i, j, d). Their evidence decides whether they are kept (select_lifted)."""
    from scipy.spatial import cKDTree
    pts = np.asarray(points, np.float64)
    n = len(pts)
    if n < 3:
        z = np.zeros(0, np.int64)
        return z, z, np.zeros(0)
    kk = min(int(search_k) + 1, n)
    _, nb = cKDTree(pts).query(pts, k=kk)
    i, j = canonical_pairs(np.repeat(np.arange(n, dtype=np.int64), kk - 1), nb[:, 1:].reshape(-1))
    n2 = np.int64(n)
    is_local = np.isin(i * n2 + j, np.asarray(local_i, np.int64) * n2 + np.asarray(local_j, np.int64))
    i, j = i[~is_local], j[~is_local]
    d = adaptive_distance(pts, h, i, j)
    keep = d <= float(max_d)
    return i[keep], j[keep], d[keep]


def select_lifted(i, j, d, views_co, max_per_node):
    """Keep lifted candidates co-observed in >= 1 view, at most max_per_node per endpoint, ranked by co-observing
    views (desc), distance (asc), ids -> boolean mask over the candidates (deterministic)."""
    i, j = np.asarray(i, np.int64), np.asarray(j, np.int64)
    ok = np.asarray(views_co) > 0
    order = np.lexsort((j, i, d, -np.asarray(views_co)))
    order = order[ok[order]]
    n = int(max(i.max(initial=-1), j.max(initial=-1))) + 1
    used = np.zeros(max(n, 1), np.int64)
    keep = np.zeros(len(i), bool)
    cap = int(max_per_node)
    for e in order:                     # greedy in rank order; per-node caps
        a, b = i[e], j[e]
        if used[a] < cap and used[b] < cap:
            keep[e] = True
            used[a] += 1
            used[b] += 1
    return keep


# ----------------------------------------------------------------------------------------------------------------
# section 5.1: per-view observations (exact transpose, ROI rows only)
# ----------------------------------------------------------------------------------------------------------------

def region_metadata(masks, lab, cmap, quality, target_class):
    """Per-proposal statistics of one view on the render grid.

    Args:
        masks: RegionMask list (render grid); lab: [H, W] smallest-wins labels (index into masks, -1 none);
        cmap: [H, W] class_render palette indices (0..3 classes, 4 unknown, 5 no mass); quality: [R] SAM
        predicted_iou x stability_score; target_class: palette index of the fruit class.
    Returns dict of arrays: region_px / region_known / region_fruit (labelled pixels of each region), mask_px /
    mask_known / mask_fruit (raw mask pixels), quality, parent_ptr / parent_idx (CSR: raw masks holding >=
    PARENT_CONTAINMENT of the region's labelled pixels, the region itself excluded).
    """
    R = len(masks)
    known = (cmap >= 0) & (cmap <= 3)
    fruit = cmap == target_class
    lv = lab.reshape(-1)
    has = lv >= 0
    region_px = np.bincount(lv[has], minlength=R).astype(np.int64)
    region_known = np.bincount(lv[has & known.reshape(-1)], minlength=R).astype(np.int64)
    region_fruit = np.bincount(lv[has & fruit.reshape(-1)], minlength=R).astype(np.int64)
    mask_px, mask_known, mask_fruit = (np.zeros(R, np.int64) for _ in range(3))
    par_r, par_p = [], []
    for p, m in enumerate(masks):
        x0, y0, x1, y1 = m.bbox
        crop = m.crop
        mask_px[p] = int(crop.sum())
        mask_known[p] = int(known[y0:y1 + 1, x0:x1 + 1][crop].sum())
        mask_fruit[p] = int(fruit[y0:y1 + 1, x0:x1 + 1][crop].sum())
        inside = lab[y0:y1 + 1, x0:x1 + 1][crop]
        inside = inside[(inside >= 0) & (inside != p)]
        if inside.size:
            cnt = np.bincount(inside, minlength=R)
            rs = np.nonzero(cnt)[0]
            rs = rs[cnt[rs] >= PARENT_CONTAINMENT * np.maximum(region_px[rs], 1)]
            par_r.append(rs)
            par_p.append(np.full(len(rs), p, np.int64))
    pr = np.concatenate(par_r) if par_r else np.zeros(0, np.int64)
    pp = np.concatenate(par_p) if par_p else np.zeros(0, np.int64)
    o = np.lexsort((pp, pr))
    pr, pp = pr[o], pp[o]
    ptr = np.zeros(R + 1, np.int64)
    np.add.at(ptr, pr + 1, 1)
    return {"region_px": region_px, "region_known": region_known, "region_fruit": region_fruit,
            "mask_px": mask_px, "mask_known": mask_known, "mask_fruit": mask_fruit,
            "quality": np.asarray(quality, np.float32), "parent_ptr": np.cumsum(ptr), "parent_idx": pp}


def roi_transpose(cam, gaussians, pipe, roi_idx):
    """transpose callable of one camera restricted to the ROI rows (frozen renderer, every contributor renders)."""
    import torch
    from fruit3dgspp.features.lifting import transpose_render
    rows = torch.as_tensor(np.asarray(roi_idx, np.int64), device="cuda")

    def f(T):
        """[C, H, W] image channels -> [len(rows), C] float64 transpose render of the ROI Gaussians."""
        t = torch.from_numpy(np.ascontiguousarray(T, dtype=np.float32)).cuda()
        return transpose_render(cam, gaussians, pipe, t)[rows].double().cpu().numpy()
    return f


def observe_view(transpose, lab, n_regions, chunk):
    """Sparse per-view observation of the ROI -> dict z_idx / z (nodes with z > 0), node / region / q (int64,
    int32, float32; q = m / z), stats. Mass conservation is checked by mcm_instances.view_signatures."""
    from fruit3dgspp.reasoning.mcm_instances import view_signatures
    z, _, sigs, st = view_signatures(transpose, lab, n_regions, chunk)
    nodes, regs, qs = [], [], []
    for r, (ids, m) in enumerate(sigs):
        if len(ids):
            nodes.append(np.asarray(ids, np.int64))
            regs.append(np.full(len(ids), r, np.int32))
            qs.append((np.asarray(m) / np.maximum(z[ids], 1e-30)).astype(np.float32))
    zi = np.nonzero(z > 0)[0]

    def cat(a, dt):
        """Concatenation of a list of arrays as dtype dt (empty array when the list is empty)."""
        return np.concatenate(a).astype(dt) if a else np.zeros(0, dt)
    return {"z_idx": zi.astype(np.int64), "z": z[zi].astype(np.float32), "node": cat(nodes, np.int64),
            "region": cat(regs, np.int32), "q": np.minimum(cat(qs, np.float32), 1.0), "stats": st}


def observation_dir(out, obs_id):
    """<out>/instance_evidence/<obs_id>: per-view observation cache shared by every contrastive_mv arm."""
    return os.path.join(out, "instance_evidence", obs_id)


def compute_observations(cams, gaussians, pipe, rdir, man, roi_idx, cls, valid, target_class, chunk, cache_dir,
                         digest, log=print):
    """Per-view observations of every camera, cached as <cache_dir>/views/<k>.npz (resumable per view).

    A view file is reused only when it records this digest and the camera's image name; anything else is
    recomputed. Returns (list of view dicts in camera order, file records of the proposals read).
    """
    from fruit3dgspp.debug_field import class_render
    from fruit3dgspp.features import mcm_regions as MR
    from fruit3dgspp.io import read_json, write_json
    from fruit3dgspp.progress import progress
    from fruit3dgspp.reasoning.contrastive_instances import smallest_proposal_labels
    vdir = os.path.join(cache_dir, "views")
    os.makedirs(vdir, exist_ok=True)
    mpath = os.path.join(cache_dir, "observations.json")
    man_obs = read_json(mpath) if os.path.isfile(mpath) else {}
    if man_obs.get("digest") not in (None, digest):
        raise ValueError("observation cache {} holds another digest".format(cache_dir))
    man_obs.update(digest=digest, version=EVIDENCE_VERSION, views=man_obs.get("views", {}))
    out, files, t0, reused = [], [], time.time(), 0
    for k, cam in enumerate(progress(cams, "[contrastive-mv] per-view observations", unit="view")):
        path = os.path.join(vdir, "{:05d}.npz".format(k))
        rec = man_obs["views"].get(cam.image_name)
        masks0, info, (H0, W0), frec = MR.read_view_proposals(rdir, man, cam.image_name)
        files.append(frec)
        if rec and os.path.isfile(path) and rec.get("digest") == digest and rec.get("file") == os.path.basename(path):
            with np.load(path) as zf:
                v = {key: zf[key] for key in zf.files}
            if str(v["image_name"]) == cam.image_name:
                out.append(v)
                reused += 1
                continue
        H, W = int(cam.image_height), int(cam.image_width)
        masks, kept = MR.map_masks_nearest(masks0, H0, W0, H, W)
        quality = (info["predicted_iou"].astype(np.float64) * info["stability_score"])[kept]
        lab = smallest_proposal_labels(masks, H, W)
        cmap, _ = class_render(cam, gaussians, pipe, cls, valid, 0.05)
        meta = region_metadata(masks, lab, cmap, quality, target_class)
        obs = observe_view(roi_transpose(cam, gaussians, pipe, roi_idx), lab, len(masks), chunk)
        center = cam.camera_center.detach().cpu().numpy().astype(np.float64)
        v = dict(obs, **meta)
        v.pop("stats")
        v.update(image_name=np.array(cam.image_name), center=center, n_regions=np.int64(len(masks)))
        tmp = path + ".tmp.npz"
        np.savez(tmp, **v)
        os.replace(tmp, path)
        man_obs["views"][cam.image_name] = {"file": os.path.basename(path), "digest": digest,
                                            "residual_rel": obs["stats"]["residual_rel"],
                                            "supported_roi": int(len(obs["z_idx"])), "regions": len(masks)}
        write_json(mpath, man_obs)
        out.append(v)
    log("[contrastive-mv] observations: {} views ({} reused from the cache), {:.0f} s".format(
        len(out), reused, time.time() - t0))
    return out, files


# ----------------------------------------------------------------------------------------------------------------
# sections 5.2-5.4: pair evidence, direction bins, aggregation, pseudo-labels
# ----------------------------------------------------------------------------------------------------------------

def direction_bins(dirs, degrees):
    """Bin id of each unit direction [n, 3] (polar bands from +z, azimuth bins per band, see module docstring)
    -> (bin [n] int64, number of bins)."""
    deg = float(degrees)
    nb = int(np.ceil(180.0 / deg))
    centres = (np.arange(nb) + 0.5) * deg
    per = np.maximum(1, np.ceil(360.0 * np.sin(np.radians(np.minimum(centres, 180.0))) / deg)).astype(np.int64)
    off = np.concatenate([[0], np.cumsum(per)])
    d = np.asarray(dirs, np.float64)
    d = d / np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-12)
    polar = np.degrees(np.arccos(np.clip(d[:, 2], -1.0, 1.0)))
    band = np.minimum((polar // deg).astype(np.int64), nb - 1)
    az = np.degrees(np.arctan2(d[:, 1], d[:, 0])) % 360.0
    a = np.minimum((az / (360.0 / per[band])).astype(np.int64), per[band] - 1)
    return off[band] + a, int(off[-1])


def camera_blocks(n_views, n_blocks):
    """[V] int8 block 0 / 1 of the sorted views: n_blocks contiguous runs, alternating A, B (calibration)."""
    run = max(1, int(np.ceil(n_views / float(max(1, n_blocks)))))
    return ((np.arange(n_views) // run) % 2).astype(np.int8)


def _csr(view, n):
    """[n, R] CSR of q (ROI rows) of one view."""
    from scipy.sparse import csr_matrix
    R = int(view["n_regions"])
    return csr_matrix((view["q"].astype(np.float64), (view["node"], view["region"].astype(np.int64))),
                      shape=(n, max(R, 1)))


def region_reliability(view, ev):
    """(positive-reliable [R] bool, fruit-supported mask [R] bool, composite [R] bool) of one view's proposals."""
    rp = np.maximum(view["region_px"], 1)
    kcov = view["region_known"] / rp
    fshare = view["region_fruit"] / np.maximum(view["region_known"], 1)
    mp = np.maximum(view["mask_px"], 1)
    msup = (view["mask_known"] / mp >= ev["region_min_known"]) & \
        (view["mask_fruit"] / np.maximum(view["mask_known"], 1) >= ev["region_min_fruit_share"])
    R = len(rp)
    ptr, idx = view["parent_ptr"], view["parent_idx"]
    child = np.repeat(np.arange(R), np.diff(ptr))
    # composite: the raw mask is a parent of >= 2 fruit-supported proposals (a cluster of several fruits)
    sup_child = msup[child] & (view["region_px"][child] > 0)
    n_sup_children = np.bincount(idx[sup_child], minlength=R) if idx.size else np.zeros(R, np.int64)
    composite = n_sup_children >= 2
    rel = (kcov >= ev["region_min_known"]) & (fshare >= ev["region_min_fruit_share"]) & \
        (view["quality"] >= ev["region_min_quality"]) & ~composite & (view["region_px"] > 0)
    return rel, msup, composite


def shared_parent_keys(view, msup):
    """Sorted int64 keys a * R + b (a < b) of region pairs that share a raw parent proposal p with msup[p]
    (msup [R] bool: the masks allowed to discount, e.g. fruit-supported or fruit-supported and non-composite)."""
    R = int(view["n_regions"])
    ptr, idx = view["parent_ptr"], view["parent_idx"]
    child = np.repeat(np.arange(R), np.diff(ptr))
    ok = msup[idx] if idx.size else np.zeros(0, bool)
    child, par = child[ok], idx[ok]
    keys = []
    for p in np.unique(par):
        c = np.unique(child[par == p])
        if len(c) >= 2:
            a, b = np.triu_indices(len(c), 1)
            keys.append(c[a] * np.int64(R) + c[b])
    return np.unique(np.concatenate(keys)) if keys else np.zeros(0, np.int64)


def view_pair_evidence(view, ei, ej, zmax, ev, n, interior=None):
    """Evidence of one view on edges (ei, ej) (ROI indices) -> dict sel (edges with evidence), s, d, w, plus counts
    observed_both [E] bool, discounted_parent [E] bool (negative removed by the shared-parent rule), ambiguous
    [E] bool (both observed, no vote of either sign).

    ev["evidence_mode"] (contact refinement spec 4.1 / 4.2; "legacy" when absent):
      legacy        s_v = sum_r reliable q_ir q_jr (module docstring);
      conservative  s_v = q_i,a q_j,a only when both nodes share the dominant reliable region a and pass the
                    conservative gate (interior_evidence.positive_gate: conditional p1 / p1 - p2) at both ends,
                    so two 50 / 50 mixtures give no SAME vote; d_v unchanged;
      interior      conservative, plus votes of interior anchors (interior_evidence.interior_anchor_flags; needs
                    `interior`, the view's interior signature dict): two anchors of one region raise s_v to at
                    least qI_i,a qI_j,a, of two distinct reliable regions without a discounting shared parent
                    raise d_v to at least qI_i,a qI_j,b. Uncertain mass never becomes a vote of the other sign.
    """
    z = np.zeros(n)
    z[view["z_idx"]] = view["z"]
    omega = np.where(zmax > 0, z / np.where(zmax > 0, zmax, 1.0), 0.0)
    Q = _csr(view, n)
    k = np.asarray(Q.sum(axis=1)).ravel()
    obs = (z >= ev["observation_min_mass"]) & (omega >= ev["observation_min_omega"]) & \
        (k >= ev["observation_min_known"])
    both = obs[ei] & obs[ej]
    E = len(ei)
    disc = np.zeros(E, bool)
    mode = ev.get("evidence_mode", "legacy")
    if not both.any():
        return {"sel": np.zeros(0, np.int64), "s": np.zeros(0), "d": np.zeros(0), "w": np.zeros(0),
                "observed_both": both, "discounted_parent": disc, "ambiguous": np.zeros(E, bool)}
    rel, msup, composite = region_reliability(view, ev)
    from scipy.sparse import diags
    b = np.nonzero(both)[0]
    a_i, a_j = ei[b], ej[b]
    if mode == "legacy":
        Qr = Q @ diags(rel.astype(np.float64))
        s = np.asarray(Qr[a_i].multiply(Qr[a_j]).sum(axis=1)).ravel()
    elif mode in ("conservative", "interior"):
        from fruit3dgspp.reasoning import interior_evidence as IE
        dom = IE.conditional_dominance(Q)
        gate = IE.positive_gate(dom, rel, ev)
        same_ok = gate[a_i] & gate[a_j] & (dom["r1"][a_i] == dom["r1"][a_j])
        s = np.where(same_ok, dom["q1"][a_i] * dom["q1"][a_j], 0.0)
    else:
        raise ValueError("evidence_mode must be legacy, conservative or interior, got {!r}".format(mode))
    # dominant region of each node (original q mass, never renormalised)
    Qc = Q.tocsr()
    dom_r = np.full(n, -1, np.int64)
    dom_q = np.zeros(n)
    nzr = np.diff(Qc.indptr) > 0
    if nzr.any():
        am = np.asarray(Qc.argmax(axis=1)).ravel()
        dom_r[nzr] = am[nzr]
        dom_q[nzr] = np.asarray(Qc.max(axis=1).todense()).ravel()[nzr]
    ri, rj = dom_r[a_i], dom_r[a_j]
    neg_ok = (dom_q[a_i] >= ev["dominant_region_min"]) & (dom_q[a_j] >= ev["dominant_region_min"]) & \
        (ri != rj) & (ri >= 0) & (rj >= 0)
    neg_ok &= rel[np.maximum(ri, 0)] & rel[np.maximum(rj, 0)]
    if ev["negative_parent_rule"] and neg_ok.any():
        R = np.int64(view["n_regions"])
        keys = np.minimum(ri, rj) * R + np.maximum(ri, rj)
        disc_mask = msup & ~composite if ev["negative_parent_scope"] == "fruit_level" else msup
        shared = np.isin(keys, shared_parent_keys(view, disc_mask))
        disc[b[neg_ok & shared]] = True
        neg_ok &= ~shared
    d = np.where(neg_ok, dom_q[a_i] * dom_q[a_j], 0.0)
    if mode == "interior":
        if interior is None:
            raise ValueError("evidence_mode interior needs the interior signatures of the view")
        from fruit3dgspp.reasoning import interior_evidence as IE
        dI = IE.conditional_dominance(IE.interior_csr(interior, n, view["n_regions"]))
        anc = IE.interior_anchor_flags(z, omega, dI, ev) & obs
        ab = anc[a_i] & anc[a_j]
        ri_, rj_ = dI["r1"][a_i], dI["r1"][a_j]
        same_i = ab & (ri_ == rj_)
        s = np.where(same_i, np.maximum(s, dI["q1"][a_i] * dI["q1"][a_j]), s)
        diff_i = ab & (ri_ != rj_)
        if ev["negative_parent_rule"] and diff_i.any():
            R = np.int64(view["n_regions"])
            keys = np.minimum(ri_, rj_) * R + np.maximum(ri_, rj_)
            disc_mask = msup & ~composite if ev["negative_parent_scope"] == "fruit_level" else msup
            shared_i = np.isin(keys, shared_parent_keys(view, disc_mask))
            disc[b[diff_i & shared_i]] = True
            diff_i &= ~shared_i
        d = np.where(diff_i, np.maximum(d, dI["q1"][a_i] * dI["q1"][a_j]), d)
    w = np.minimum(np.minimum(omega[a_i], omega[a_j]), 1.0)
    inf = (s > 0) | (d > 0)
    amb = np.zeros(E, bool)
    amb[b[~inf]] = True
    return {"sel": b[inf], "s": s[inf], "d": d[inf], "w": w[inf], "observed_both": both, "discounted_parent": disc,
            "ambiguous": amb}


def _reduce(keys, w, ws, wd, cnt):
    """Group-by key: sums of w, ws, wd, cnt and max of w (stable; keys sorted ascending)."""
    o = np.argsort(keys, kind="stable")
    k = keys[o]
    if not k.size:
        return k, w[:0], ws[:0], wd[:0], cnt[:0], w[:0]
    start = np.concatenate([[0], np.nonzero(np.diff(k))[0] + 1])
    return (k[start], np.add.reduceat(w[o], start), np.add.reduceat(ws[o], start), np.add.reduceat(wd[o], start),
            np.add.reduceat(cnt[o], start), np.maximum.reduceat(w[o], start))


def _combine(parts):
    """Merge partial reductions (k, w, ws, wd, cnt, wmax): sums add, maxima take the max."""
    k = np.concatenate([p[0] for p in parts])
    cols = [np.concatenate([p[c] for p in parts]) for c in range(1, 6)]
    o = np.argsort(k, kind="stable")
    k = k[o]
    cols = [c[o] for c in cols]
    if not k.size:
        return (k,) + tuple(cols)
    start = np.concatenate([[0], np.nonzero(np.diff(k))[0] + 1])
    return (k[start], np.add.reduceat(cols[0], start), np.add.reduceat(cols[1], start),
            np.add.reduceat(cols[2], start), np.add.reduceat(cols[3], start), np.maximum.reduceat(cols[4], start))


def edge_evidence(views, ei, ej, points, ev, n, log=print, chunk_views=16, interiors=None):
    """Aggregate pair evidence of edges (ei, ej) over all views (section 5.3) for the scopes all / A / B.

    interiors: per-view interior signatures (evidence_mode interior), else None.
    Returns dict with, per scope s in ("all", "A", "B"): S_pos_s, S_neg_s, pos_bins_s, neg_bins_s, views_s,
    max_pos_bin_s; plus observed_views (both observed), discounted_parent_views, ambiguous_views (both observed,
    no vote), informative_views, block [V].
    """
    E, V = len(ei), len(views)
    zmax = np.zeros(n)
    for v in views:
        np.maximum.at(zmax, v["z_idx"], v["z"].astype(np.float64))
    block = camera_blocks(V, ev["calibration_blocks"])
    mid = 0.5 * (np.asarray(points, np.float64)[ei] + np.asarray(points, np.float64)[ej])
    _, nbins = direction_bins(np.array([[0.0, 0.0, 1.0]]), ev["view_bin_degrees"])
    stride = np.int64(nbins * 2)
    obs_cnt = np.zeros(E, np.int64)
    disc_cnt = np.zeros(E, np.int64)
    amb_cnt = np.zeros(E, np.int64)
    parts, pend = [], []
    t0 = time.time()
    for vi, v in enumerate(views):
        r = view_pair_evidence(v, ei, ej, zmax, ev, n, None if interiors is None else interiors[vi])
        obs_cnt += r["observed_both"]
        disc_cnt += r["discounted_parent"]
        amb_cnt += r["ambiguous"]
        if len(r["sel"]):
            sel = r["sel"]
            bins, _ = direction_bins(mid[sel] - v["center"][None], ev["view_bin_degrees"])
            key = sel * stride + bins * 2 + block[vi]
            pend.append((key, r["w"], r["w"] * r["s"], r["w"] * r["d"], np.ones(len(sel))))
        if len(pend) >= chunk_views or vi + 1 == V:
            if pend:
                parts.append(_reduce(*[np.concatenate([p[c] for p in pend]) for c in range(5)]))
                pend = []
            if len(parts) > 1:
                parts = [_combine(parts)]
    k, w, ws, wd, cnt, wmax = parts[0] if parts else (np.zeros(0, np.int64),) + tuple(np.zeros(0) for _ in range(5))
    edge = k // stride
    rest = k % stride
    binid, blk = rest // 2, rest % 2
    out = {"observed_views": obs_cnt, "discounted_parent_views": disc_cnt, "ambiguous_views": amb_cnt,
           "block": block, "n_bins": nbins, "seconds": round(time.time() - t0, 1)}

    def scope(mask, name):
        """Per-edge S+/S-/bin counts over the (edge, bin) groups of the selected blocks."""
        kk = edge[mask] * np.int64(nbins) + binid[mask]
        g = _reduce(kk, w[mask], ws[mask], wd[mask], cnt[mask])
        # within a bin: weighted means; the bin weighs max w over its views
        gk, gw, gws, gwd, gcnt = g[0], g[1], g[2], g[3], g[4]
        gmax = _reduce(kk, wmax[mask], wmax[mask], wmax[mask], cnt[mask])[5]
        s_b, d_b = gws / np.maximum(gw, 1e-30), gwd / np.maximum(gw, 1e-30)
        e = gk // np.int64(nbins)
        Sp = np.bincount(e, weights=gmax * s_b, minlength=E)
        Sn = np.bincount(e, weights=gmax * d_b, minlength=E)
        pb = np.bincount(e, weights=(gmax * s_b > 1e-9).astype(np.float64), minlength=E).astype(np.int64)
        nb_ = np.bincount(e, weights=(gmax * d_b > 1e-9).astype(np.float64), minlength=E).astype(np.int64)
        nv = np.bincount(e, weights=gcnt, minlength=E).astype(np.int64)
        mx = np.zeros(E)
        np.maximum.at(mx, e, s_b)
        out.update({"S_pos_" + name: Sp, "S_neg_" + name: Sn, "pos_bins_" + name: pb, "neg_bins_" + name: nb_,
                    "views_" + name: nv, "max_pos_bin_" + name: mx})
    scope(np.ones(len(k), bool), "all")
    scope(blk == 0, "A")
    scope(blk == 1, "B")
    out["informative_views"] = out["views_all"]
    log("[contrastive-mv] pair evidence on {} edges over {} views: {} edges with evidence, {} never co-observed, "
        "{:.0f} s".format(E, V, int((out["views_all"] > 0).sum()), int((obs_cnt == 0).sum()), out["seconds"]))
    return out


def signed_evidence(S_pos, S_neg, alpha, kappa):
    """(A_mv, R_mv, U_mv, conflict) of section 5.3 (no evidence -> 0.5, 0, 0, 0)."""
    S_pos, S_neg = np.asarray(S_pos, np.float64), np.asarray(S_neg, np.float64)
    tot = S_pos + S_neg
    A = (S_pos + alpha) / (tot + 2.0 * alpha)
    R = tot / (tot + kappa)
    return A, R, R * (2.0 * A - 1.0), np.minimum(S_pos, S_neg) / (tot + 1e-12)


def pseudo_labels(evd, scope, ev):
    """(label [E] int8: 1 SAME, -1 DIFFERENT, 0 UNKNOWN; hard [E] bool cannot-link; reason [E] int8 REASON)."""
    Sp, Sn = evd["S_pos_" + scope], evd["S_neg_" + scope]
    pb, nb = evd["pos_bins_" + scope], evd["neg_bins_" + scope]
    tot = Sp + Sn
    q = np.where(tot > 0, Sp / np.where(tot > 0, tot, 1.0), 0.5)
    mass = tot >= ev["min_informative_mass"]
    same = (tot > 0) & (q >= ev["positive_share"]) & (pb >= ev["min_evidence_bins"]) & mass
    diff = (tot > 0) & (q <= ev["negative_share"]) & (nb >= ev["min_evidence_bins"]) & mass
    hard = diff & (nb >= ev["hard_min_bins"]) & (q <= ev["hard_max_share"]) & \
        (evd["max_pos_bin_" + scope] < ev["hard_max_positive_bin"])
    lab = np.where(same, 1, np.where(diff, -1, 0)).astype(np.int8)
    reason = np.zeros(len(Sp), np.int8)
    unk = lab == 0
    reason[unk & (evd["observed_views"] == 0)] = 1
    reason[unk & (evd["observed_views"] > 0) & (tot <= 0)] = 2
    reason[unk & (tot <= 0) & (evd["discounted_parent_views"] > 0)] = 3
    reason[unk & (tot > 0)] = 4
    reason[unk & (tot > 0) & (np.minimum(Sp, Sn) / (tot + 1e-12) >= 0.25)] = 5
    return lab, hard, reason


def evidence_summary(evd, lab, hard, reason, types):
    """JSON-ready coverage / contradiction summary of the pair evidence."""
    out = {"edges": int(len(lab)), "with_evidence": int((evd["views_all"] > 0).sum()),
           "never_co_observed": int((evd["observed_views"] == 0).sum()),
           "same": int((lab == 1).sum()), "different": int((lab == -1).sum()), "hard": int(hard.sum()),
           "unknown_reasons": {REASON[k]: int(((lab == 0) & (reason == k)).sum()) for k in REASON}}
    for t, name in ((0, "local"), (1, "lifted")):
        m = types == t
        out[name] = {"edges": int(m.sum()), "same": int((lab[m] == 1).sum()), "different": int((lab[m] == -1).sum()),
                     "hard": int(hard[m].sum())}
    return out


def save_json(path, obj):
    """Write obj as indented JSON (numpy scalars converted)."""
    with open(path, "w") as fh:
        json.dump(obj, fh, indent=1, default=lambda x: x.item() if hasattr(x, "item") else str(x))
