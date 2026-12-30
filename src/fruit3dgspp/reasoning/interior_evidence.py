"""Ambiguity-aware per-view node responses and interior-weighted exact signatures (contact refinement M1).

Spec: Fruit3DGSpp_CODEX_Contact_Aware_Instance_Refinement.md section 4. Extends the per-view observations of
reasoning.instance_pair_evidence (q_ivr = m_ivr / z_iv, cached) without changing them.

Conditional dominance (4.1). With k_iv = sum_r q_ivr (known mass, <= 1) and qbar_ivr = q_ivr / k_iv (k_iv > 0):
p1, p2 = largest / second-largest qbar of the node, r1 its region, certainty = max(0, p1 - p2), entropy
H = -sum qbar log qbar. Conditional purity says nothing about absolute support: the gates below always also
require the observation gates on z, omega and k of instance_pair_evidence.

Interior signatures (4.2). For each positively reliable proposal r of a view (instance_pair_evidence.
region_reliability: non-composite, rendered known coverage, fruit share, quality) on its smallest-wins label
pixels L_v(p) = r, at the exact render resolution:
    D_vr(p) = EDT(p) - 1    (labelled pixels of r between p and the nearest pixel outside r; off-image counts as
                             outside, so a border pixel has D = 0),
    rho_r   = clip(rho_scale * sqrt(area_r / pi), rho_min, rho_max) pixels (area_r = labelled pixels of r),
    w_vr(p) = clip(D_vr(p) / rho_r, 0, 1),
    mI_ivr  = sum_p beta_ivp 1[L_v(p) = r] w_vr(p)   (the same exact transpose as m_ivr),
    qI_ivr  = mI_ivr / z_iv <= q_ivr,   kI_iv = sum_r qI_ivr <= k_iv.
Pixels of other regions carry weight 0; eroded / uncovered mass stays unknown (never renormalised).
A node is an interior anchor of view v when z_iv >= observation_min_mass, omega_iv >= observation_min_omega,
z_iv kI_iv >= interior_min_mass (pixel-equivalent), kI_iv >= interior_min_fraction and, conditionally on its
interior mass, p1 >= interior_min_p1 and p1 - p2 >= interior_min_certainty. Anchors identify fruit INTERIORS;
they do not decide the owner of an ambiguous contact Gaussian.
"""

import os
import time

import numpy as np

INTERIOR_VERSION = "1"


# ----------------------------------------------------------------------------------------------------------------
# 4.1: conditional dominance of sparse node x region responses
# ----------------------------------------------------------------------------------------------------------------

def conditional_dominance(Q):
    """Per-row conditional dominance of a sparse [n, R] non-negative response matrix (section 4.1).

    Returns dict k [n] (row sum, known mass), p1, p2 [n] (largest / second qbar = q / k; 0 for empty rows),
    r1 [n] int64 (column of p1, -1 empty), q1 [n] (absolute value of the dominant entry), certainty [n]
    = max(0, p1 - p2) and entropy [n] (natural log, 0 for empty rows). Ties: the smaller column wins.
    """
    Q = Q.tocsr()
    Q.sum_duplicates()
    n = Q.shape[0]
    nnz = np.diff(Q.indptr)
    row = np.repeat(np.arange(n, dtype=np.int64), nnz)
    data, cols = Q.data.astype(np.float64), Q.indices.astype(np.int64)
    k = np.bincount(row, weights=data, minlength=n) if data.size else np.zeros(n)
    o = np.lexsort((cols, -data, row))            # per row: value desc, then column asc
    ds, cs = data[o], cols[o]
    first = Q.indptr[:-1]
    has1, has2 = nnz >= 1, nnz >= 2
    q1, q2 = np.zeros(n), np.zeros(n)
    r1 = np.full(n, -1, np.int64)
    q1[has1], r1[has1] = ds[first[has1]], cs[first[has1]]
    q2[has2] = ds[first[has2] + 1]
    kk = np.where(k > 0, k, 1.0)
    p1, p2 = np.where(k > 0, q1 / kk, 0.0), np.where(k > 0, q2 / kk, 0.0)
    qb = data / kk[row] if data.size else data
    ent = -np.bincount(row, weights=np.where(qb > 0, qb * np.log(np.maximum(qb, 1e-300)), 0.0), minlength=n) \
        if data.size else np.zeros(n)
    return {"k": k, "p1": p1, "p2": p2, "r1": r1, "q1": q1, "certainty": np.maximum(0.0, p1 - p2), "entropy": ent}


def positive_gate(dom, rel, ev):
    """[n] bool: the node may take part in SAME evidence of a view under the conservative gate (section 4.1):
    dominant region positively reliable, conditional p1 >= positive_gate_p1 and p1 - p2 >= positive_gate_margin."""
    r = dom["r1"]
    ok = r >= 0
    ok[ok] = rel[r[ok]]
    return ok & (dom["p1"] >= ev["positive_gate_p1"]) & (dom["p1"] - dom["p2"] >= ev["positive_gate_margin"])


def interior_anchor_flags(z, omega, dom_I, ev):
    """[n] bool interior anchors of one view (module docstring) from z [n], omega [n] and the conditional
    dominance dom_I of the interior responses qI."""
    return (z >= ev["observation_min_mass"]) & (omega >= ev["observation_min_omega"]) & \
        (z * dom_I["k"] >= ev["interior_min_mass"]) & (dom_I["k"] >= ev["interior_min_fraction"]) & \
        (dom_I["p1"] >= ev["interior_min_p1"]) & (dom_I["p1"] - dom_I["p2"] >= ev["interior_min_certainty"]) & \
        (dom_I["r1"] >= 0)


# ----------------------------------------------------------------------------------------------------------------
# 4.2: interior weights and the interior transpose
# ----------------------------------------------------------------------------------------------------------------

def interior_weights(lab, regions, ev):
    """Interior weight image of one view (module docstring) -> (W [H, W] float32, rho [len(regions)], area
    [len(regions)] int64). lab: [H, W] smallest-wins labels (-1 none); regions: proposal ids to weight (others
    get weight 0). Exact render resolution; the crop is padded with outside pixels, so the image border is a
    boundary."""
    from scipy.ndimage import distance_transform_edt, find_objects
    lab = np.asarray(lab)
    H, Wd = lab.shape
    W = np.zeros((H, Wd), np.float32)
    regions = np.asarray(regions, np.int64)
    rho = np.zeros(len(regions))
    area = np.zeros(len(regions), np.int64)
    if not regions.size:
        return W, rho, area
    sl = find_objects(lab + 1, max_label=int(regions.max()) + 1)
    for t, r in enumerate(regions.tolist()):
        s = sl[r] if r < len(sl) else None
        if s is None:
            continue
        m = lab[s] == r
        a = int(m.sum())
        area[t] = a
        rho[t] = float(np.clip(ev["interior_rho_scale"] * np.sqrt(a / np.pi), ev["interior_rho_min"],
                               ev["interior_rho_max"]))
        d = distance_transform_edt(np.pad(m, 1))[1:-1, 1:-1] - 1.0      # border pixels of r -> 0
        w = np.clip(d / rho[t], 0.0, 1.0)
        blk = W[s]
        blk[m] = w[m]
    return W, rho, area


def observe_interior(transpose, lab, W, regions, chunk):
    """Sparse interior masses of one view: mI_ivr for the given regions -> (node int64, region int32, mI float64).

    transpose: callable([C, H, W] float32) -> [n, C] (ROI rows of the frozen renderer's transpose, or a CPU
    reference in tests); lab / W from interior_weights; chunk: regions per call."""
    regions = np.asarray(regions, np.int64)
    nodes, regs, vals = [], [], []
    for c0 in range(0, len(regions), max(1, int(chunk))):
        ids = regions[c0:c0 + int(chunk)]
        T = (lab[None] == ids[:, None, None]).astype(np.float32) * W[None]
        Mx = np.asarray(transpose(T), np.float64)
        for j, r in enumerate(ids.tolist()):
            nz = np.nonzero(Mx[:, j] > 0)[0]
            if nz.size:
                nodes.append(nz.astype(np.int64))
                regs.append(np.full(nz.size, r, np.int32))
                vals.append(Mx[nz, j])
    if not nodes:
        return np.zeros(0, np.int64), np.zeros(0, np.int32), np.zeros(0)
    return np.concatenate(nodes), np.concatenate(regs), np.concatenate(vals)


def check_interior_bounds(view, node, region, mI, tol=1e-3):
    """Raise when an interior mass exceeds the plain region mass of the cached view (mI_ivr <= m_ivr = q z)."""
    n_reg = np.int64(max(int(view["n_regions"]), 1))
    top = int(max(view["z_idx"].max(initial=-1), view["node"].max(initial=-1), np.max(node, initial=-1))) + 1
    z = np.zeros(max(top, 1))
    z[view["z_idx"]] = view["z"].astype(np.float64)
    key_q = view["node"].astype(np.int64) * n_reg + view["region"].astype(np.int64)
    o = np.argsort(key_q)
    key_q, mq = key_q[o], (view["q"].astype(np.float64) * z[view["node"]])[o]
    key_i = node * n_reg + region.astype(np.int64)
    pos = np.searchsorted(key_q, key_i)
    found = (pos < len(key_q)) & (key_q[np.minimum(pos, max(len(key_q) - 1, 0))] == key_i) if len(key_q) else \
        np.zeros(len(key_i), bool)
    if not found.all():
        raise RuntimeError("interior mass on {} (node, region) pairs without any plain region mass".format(
            int((~found).sum())))
    over = mI - mq[pos]
    lim = tol * np.maximum(mq[pos], 1e-6) + 1e-5
    if np.any(over > lim):
        raise RuntimeError("interior mass exceeds the region mass ({} entries, max excess {:.3g})".format(
            int((over > lim).sum()), float(over.max())))


def interior_dir(obs_dir, int_id):
    """<obs_dir>/<int_id>: interior signature cache of one observation cache."""
    return os.path.join(obs_dir, int_id)


def compute_interior(cams, gaussians, pipe, rdir, man, roi_idx, views, ev, cache_dir, digest, log=print):
    """Interior signatures of every camera (section 4.2), cached as <cache_dir>/views/<k>.npz (resumable).

    views: the cached plain observations of instance_pair_evidence.compute_observations (same camera order).
    Returns list per view of dict node / region / qI (sparse, ROI-local node ids, float32 qI = mI / z),
    regions (weighted proposal ids), rho, area.
    """
    from fruit3dgspp.features import mcm_regions as MR
    from fruit3dgspp.io import read_json, write_json
    from fruit3dgspp.progress import progress
    from fruit3dgspp.reasoning.contrastive_instances import smallest_proposal_labels
    from fruit3dgspp.reasoning.instance_pair_evidence import region_reliability, roi_transpose
    vdir = os.path.join(cache_dir, "views")
    os.makedirs(vdir, exist_ok=True)
    mpath = os.path.join(cache_dir, "interior.json")
    rec = read_json(mpath) if os.path.isfile(mpath) else {}
    if rec.get("digest") not in (None, digest):
        raise ValueError("interior cache {} holds another digest".format(cache_dir))
    rec.update(digest=digest, version=INTERIOR_VERSION, views=rec.get("views", {}))
    out, t0, reused = [], time.time(), 0
    for k, (cam, v) in enumerate(progress(list(zip(cams, views)), "[contact] interior signatures", unit="view")):
        if str(v["image_name"]) != cam.image_name:
            raise ValueError("observation {} is not camera {}".format(v["image_name"], cam.image_name))
        path = os.path.join(vdir, "{:05d}.npz".format(k))
        vr = rec["views"].get(cam.image_name)
        if vr and vr.get("digest") == digest and os.path.isfile(path):
            with np.load(path) as zf:
                out.append({key: zf[key] for key in zf.files})
            reused += 1
            continue
        masks0, _, (H0, W0), _ = MR.read_view_proposals(rdir, man, cam.image_name)
        H, Wd = int(cam.image_height), int(cam.image_width)
        masks, _ = MR.map_masks_nearest(masks0, H0, W0, H, Wd)
        if len(masks) != int(v["n_regions"]):
            raise ValueError("view {}: {} proposals, the observation cache has {}".format(
                cam.image_name, len(masks), int(v["n_regions"])))
        lab = smallest_proposal_labels(masks, H, Wd)
        regions = np.nonzero(region_reliability(v, ev)[0])[0]
        W, rho, area = interior_weights(lab, regions, ev)
        node, reg, mI = observe_interior(roi_transpose(cam, gaussians, pipe, roi_idx), lab, W, regions,
                                         int(ev["signature_chunk"]))
        check_interior_bounds(v, node, reg, mI)
        z = np.zeros(len(roi_idx))
        z[v["z_idx"]] = v["z"]
        d = {"node": node, "region": reg, "qI": np.minimum(mI / np.maximum(z[node], 1e-30), 1.0).astype(np.float32),
             "regions": regions.astype(np.int64), "rho": rho.astype(np.float32), "area": area,
             "image_name": np.array(cam.image_name)}
        tmp = path + ".tmp.npz"
        np.savez(tmp, **d)
        os.replace(tmp, path)
        rec["views"][cam.image_name] = {"digest": digest, "file": os.path.basename(path),
                                        "weighted_regions": int(len(regions)), "entries": int(len(node))}
        write_json(mpath, rec)
        out.append(d)
    log("[contact] interior signatures: {} views ({} reused), {:.0f} s".format(len(out), reused, time.time() - t0))
    return out


def interior_csr(iv, n, n_regions):
    """[n, R] CSR of qI of one view's interior signature dict."""
    from scipy.sparse import csr_matrix
    return csr_matrix((iv["qI"].astype(np.float64), (iv["node"].astype(np.int64), iv["region"].astype(np.int64))),
                      shape=(n, max(int(n_regions), 1)))


def node_interior_summary(views, interiors, ev, n, blocks=None):
    """Per-node counts over views: observed (z / omega / k gates), interior-anchor views, and the median interior
    fraction kI over observed views -> dict observed [n], anchor_views [n], anchor_views_block [2, n] (when
    blocks [V] is given), kI_median [n]."""
    from fruit3dgspp.reasoning.instance_pair_evidence import _csr
    zmax = np.zeros(n)
    for v in views:
        np.maximum.at(zmax, v["z_idx"], v["z"].astype(np.float64))
    obs = np.zeros(n, np.int64)
    anc = np.zeros(n, np.int64)
    ab = np.zeros((2, n), np.int64)
    kis = []
    for t, (v, iv) in enumerate(zip(views, interiors)):
        z = np.zeros(n)
        z[v["z_idx"]] = v["z"]
        om = np.where(zmax > 0, z / np.where(zmax > 0, zmax, 1.0), 0.0)
        k = np.asarray(_csr(v, n).sum(axis=1)).ravel()
        o = (z >= ev["observation_min_mass"]) & (om >= ev["observation_min_omega"]) & (k >= ev["observation_min_known"])
        dI = conditional_dominance(interior_csr(iv, n, v["n_regions"]))
        a = interior_anchor_flags(z, om, dI, ev) & o
        obs += o
        anc += a
        if blocks is not None:
            ab[int(blocks[t])] += a
        kis.append(np.where(o, dI["k"], np.nan).astype(np.float32))
    with np.errstate(all="ignore"):
        kmed = np.nanmedian(np.stack(kis), axis=0) if kis else np.zeros(n)
    return {"observed": obs, "anchor_views": anc, "anchor_views_block": ab, "kI_median": np.nan_to_num(kmed)}
