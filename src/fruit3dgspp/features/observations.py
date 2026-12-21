"""Per-view Gaussian observations retained from the exact sparse lift (spec M2).

For Gaussian i, view k and the patch contributions A_k (patch_contributions):

    m_ik = sum_q A_kqi                                   (observation mass)
    v_ik = sum_q A_kqi F_kq / m_ik                       (raw weighted observation, not re-normalised)
    r_ik = sum_q A_kqi (A_kqi / b_kq) / m_ik             (mass-weighted patch responsibility in (0, 1];
                                                          a mixing proxy, NOT a physical purity label)

and the direct (pixel-weighted) lift is f_i = normalize(sum_k m_ik v_ik).
Records with m_ik >= min_view_support are stored ("retained"); weaker views
only enter the exact direct lift, which is kept separately (lifted/).

On-disk layout, <run>/observations/<space dir>/:
    view_<k>.contrib.npz   token, gaussian, value, b, area, grid_hw (sparse A_k)
    view_<k>.features.npy  [n_k, D] float16 v_ik / ||v_ik|| (unit; ||v_ik|| kept in `norm`)
    view_<k>.records.npz   gaussian, mass, resp, norm (float32)
    index.npz              CSR by Gaussian: offsets [N+1], view [M], row [M]
    index.json             space, views (order), hashes, counts, checks
"""

import os
import time

import numpy as np

from fruit3dgspp.io import read_json, safe_space_dir, write_json

SCHEMA = "fruit3dgspp.observations/1"


def observation_dir(run_dir, space_id):
    """<run>/observations/<space dir>."""
    return os.path.join(run_dir, "observations", safe_space_dir(space_id))


def view_records(contrib, token_features, min_mass, device="cuda", chunk_bytes=256 << 20, gpu_rows_bytes=1 << 30):
    """Observation records of one view from its sparse contributions.

    Args:
        contrib: view_patch_contributions output.
        token_features: [gh, gw, D] tokens (re-normalised here in float32).
        min_mass: retain observations with m_ik >= min_mass.
        chunk_bytes: bound of the [chunk, D] float32 gather temporary (the
            entry count of a view times D can reach many GB).
        gpu_rows_bytes: bound of the per-chunk [rows, D] GPU sums: Gaussians are processed in blocks of
            consecutive ids, each with only its own entries on the GPU (a view of a 3 M Gaussian scene has
            ~1 M observed Gaussians = 4 GB of [n, D] float32 per buffer).

    Returns:
        dict gaussian [n] int64, mass [n], resp [n], norm [n] float32,
        features [n, D] float32 unit rows (v / ||v||), plus all_ids / all_mass
        of every Gaussian with m_ik > 0 (for the aggregate check).
    """
    import torch
    from fruit3dgspp.features.patch_contributions import weighted_row_sum
    D = token_features.shape[-1]
    F = torch.nn.functional.normalize(torch.from_numpy(
        np.asarray(token_features, dtype=np.float32).reshape(-1, D)).to(device), dim=1)
    g = contrib["gaussian"]
    ids, inv = np.unique(g, return_inverse=True)
    v = contrib["value"].astype(np.float64)
    mass = np.bincount(inv, weights=v, minlength=ids.size)
    b = contrib["b"][contrib["token"]]
    resp = np.bincount(inv, weights=v * (v / np.maximum(b, 1e-300)), minlength=ids.size) / np.maximum(mass, 1e-300)
    keep = mass >= min_mass
    kept = np.nonzero(keep)[0]
    order = np.argsort(inv, kind="stable")                   # entries grouped by Gaussian, original order kept
    bounds = np.searchsorted(inv[order], np.arange(ids.size + 1))
    unit = np.empty((kept.size, D), np.float32)
    norm = np.empty(kept.size, np.float32)
    rows = max(1, int(gpu_rows_bytes) // (4 * D * 3))       # S, unit and one temporary per block
    for s in range(0, kept.size, rows):
        kk = kept[s:s + rows]
        a, e = int(kk[0]), int(kk[-1]) + 1                   # block of consecutive Gaussian indices
        sel = order[bounds[a]:bounds[e]]
        S = weighted_row_sum(e - a, torch.from_numpy(inv[sel] - a).to(device),
                             torch.from_numpy(contrib["value"][sel]).to(device), F,
                             torch.from_numpy(contrib["token"][sel]).long().to(device), chunk_bytes)
        S = S[torch.from_numpy(kk - a).to(device)]
        n = S.norm(dim=1)
        unit[s:s + len(kk)] = (S / n.clamp(min=1e-30)[:, None]).cpu().numpy()
        norm[s:s + len(kk)] = n.cpu().numpy()
        del S, n
    mk = mass[keep]
    return {"gaussian": ids[keep], "mass": mk.astype(np.float32), "resp": resp[keep].astype(np.float32),
            "norm": (norm / mk).astype(np.float32),        # ||v_ik|| = ||S_ik|| / m_ik
            "features": unit, "all_ids": ids, "all_mass": mass}


def write_view(obs_dir, k, contrib, rec):
    """Write one view's contributions and retained records."""
    os.makedirs(obs_dir, exist_ok=True)
    np.savez(os.path.join(obs_dir, "view_{:04d}.contrib.npz".format(k)), token=contrib["token"].astype(np.int32),
             gaussian=contrib["gaussian"].astype(np.int32), value=contrib["value"], b=contrib["b"],
             area=contrib["area"], grid_hw=np.array(contrib["grid_hw"]))
    np.save(os.path.join(obs_dir, "view_{:04d}.features.npy".format(k)), rec["features"].astype(np.float16))
    np.savez(os.path.join(obs_dir, "view_{:04d}.records.npz".format(k)), gaussian=rec["gaussian"].astype(np.int32),
             mass=rec["mass"], resp=rec["resp"], norm=rec["norm"])


def build_index(obs_dir, num_views, num_gaussians):
    """CSR index by Gaussian over all views' retained records; returns (offsets, view, row)."""
    gid, view, row = [], [], []
    for k in range(num_views):
        g = np.load(os.path.join(obs_dir, "view_{:04d}.records.npz".format(k)))["gaussian"]
        gid.append(g.astype(np.int64))
        view.append(np.full(g.size, k, dtype=np.int32))
        row.append(np.arange(g.size, dtype=np.int32))
    gid = np.concatenate(gid)
    order = np.argsort(gid, kind="stable")
    offsets = np.zeros(num_gaussians + 1, dtype=np.int64)
    np.add.at(offsets, gid + 1, 1)
    offsets = np.cumsum(offsets)
    view, row = np.concatenate(view)[order], np.concatenate(row)[order]
    np.savez(os.path.join(obs_dir, "index.npz"), offsets=offsets, view=view, row=row)
    return offsets, view, row


class Observations:
    """Read access to a stored observation set (memory-mapped features)."""

    def __init__(self, run_dir, space_id, geometry_hash=None, camera_hash=None):
        self.dir = observation_dir(run_dir, space_id)
        self.meta = read_json(os.path.join(self.dir, "index.json"))
        if self.meta.get("schema") != SCHEMA or self.meta["space_id"] != space_id:
            raise ValueError("observation set {} has schema {} / space {}".format(self.dir, self.meta.get("schema"),
                                                                                self.meta.get("space_id")))
        for k, h in (("geometry_hash", geometry_hash), ("camera_hash", camera_hash)):
            if h is not None and self.meta[k] != h:
                raise ValueError("observations were built for another {} ({} != {})".format(k, self.meta[k], h))
        idx = np.load(os.path.join(self.dir, "index.npz"))
        self.offsets, self.view, self.row = idx["offsets"], idx["view"], idx["row"]
        self.views = self.meta["views"]
        self._feat = [np.load(os.path.join(self.dir, "view_{:04d}.features.npy".format(k)), mmap_mode="r")
                      for k in range(len(self.views))]
        self._rec = [dict(np.load(os.path.join(self.dir, "view_{:04d}.records.npz".format(k))))
                     for k in range(len(self.views))]

    @property
    def num_gaussians(self):
        """N of the checkpoint."""
        return len(self.offsets) - 1

    def count(self):
        """[N] retained observations per Gaussian."""
        return np.diff(self.offsets)

    def of(self, i):
        """(view [n], row [n]) of Gaussian i's retained observations."""
        a, b = self.offsets[i], self.offsets[i + 1]
        return self.view[a:b], self.row[a:b]

    def scalars(self, view, row):
        """(mass, resp) of records given by parallel view / row arrays."""
        m = np.empty(len(view), np.float32)
        r = np.empty(len(view), np.float32)
        for k in np.unique(view):
            s = view == k
            m[s] = self._rec[k]["mass"][row[s]]
            r[s] = self._rec[k]["resp"][row[s]]
        return m, r

    def features(self, view, row):
        """[n, D] float32 unit observation vectors of records (view, row)."""
        out = np.empty((len(view), self._feat[0].shape[1]), np.float32)
        for k in np.unique(view):
            s = np.nonzero(view == k)[0]
            out[s] = self._feat[k][np.sort(row[s])][np.argsort(np.argsort(row[s]))]
        return out

    def view(self, k):
        """Retained records of view k: (gaussian ids [n] int64, mass [n], unit features [n, D] memory-mapped float16)."""
        return self._rec[k]["gaussian"].astype(np.int64), self._rec[k]["mass"], self._feat[k]

    def contributions(self, k):
        """Sparse A of view k (dict like view_patch_contributions)."""
        z = np.load(os.path.join(self.dir, "view_{:04d}.contrib.npz".format(k)))
        return {"token": z["token"].astype(np.int64), "gaussian": z["gaussian"].astype(np.int64),
                "value": z["value"], "b": z["b"], "area": z["area"], "grid_hw": tuple(z["grid_hw"])}


def observe_space(cameras, gaussians, run_dir, space_id, cfg, geometry_hash, camera_hash, log=print,
                  verify_views=1):
    """Build and store sparse contributions + retained observations of one space.

    Every camera is processed in turn (one view on the GPU at a time). For the
    first `verify_views` views the A-derived sums are compared with the
    renderer lift of the same view (patch_contributions.check_against_lift);
    at the end the mass-weighted aggregate of the RETAINED observations is
    compared with the stored direct lift (when present).

    Returns:
        dict summary (counts, timing, checks), also written to index.json.
    """
    import torch
    from fruit3dgspp.features.lifting import default_pipe, lift_view
    from fruit3dgspp.features.patch_contributions import check_against_lift, view_patch_contributions
    from fruit3dgspp.io import read_feature_map
    oc = cfg["observations"]
    pipe = default_pipe()
    N = gaussians.get_xyz.shape[0]
    d = observation_dir(run_dir, space_id)
    os.makedirs(d, exist_ok=True)
    t0 = time.time()
    torch.cuda.reset_peak_memory_stats()
    agg = None
    checks, per_view = [], []
    for k, cam in enumerate(cameras):
        fmap, _ = read_feature_map(run_dir, space_id, cam.image_name)
        c = view_patch_contributions(cam, gaussians, pipe, fmap.grid, periods=tuple(oc["periods"]),
                                     channel_chunk=cfg["lifting"]["channel_chunk"])
        rec = view_records(c, fmap.features, cfg["lifting"]["min_view_support"])
        if agg is None:
            agg = np.zeros((N, rec["features"].shape[1]), np.float32)
        agg[rec["gaussian"]] += rec["features"] * (rec["norm"] * rec["mass"])[:, None]
        write_view(d, k, c, rec)
        if k < verify_views:
            ids, S, Z, _ = lift_view(cam, gaussians, pipe, fmap, cfg["lifting"]["channel_chunk"])
            chk = check_against_lift(c, fmap.features, ids, S, Z)
            chk["image_name"] = cam.image_name
            checks.append(chk)
            log("[observe] {} check vs renderer lift: {}".format(cam.image_name, chk))
        per_view.append(dict(c["stats"], image_name=cam.image_name, retained=int(rec["gaussian"].size),
                             with_mass=int(rec["all_ids"].size)))
        log("[observe] {} view {}/{}: {} entries, {} retained observations, {:.1f}s".format(
            space_id, k + 1, len(cameras), c["stats"]["entries"], rec["gaussian"].size, c["stats"]["seconds"]))
        del c, rec
    offsets, view, row = build_index(d, len(cameras), N)
    summary = {"schema": SCHEMA, "space_id": space_id, "views": [c.image_name for c in cameras],
               "geometry_hash": geometry_hash, "camera_hash": camera_hash,
               "min_view_support": cfg["lifting"]["min_view_support"], "periods": list(oc["periods"]),
               "retained_observations": int(len(view)),
               "gaussians_with_2plus_retained": int((np.diff(offsets) >= 2).sum()),
               "lift_checks": checks, "per_view": per_view, "seconds": time.time() - t0,
               "peak_gpu_mb": torch.cuda.max_memory_allocated() / 2 ** 20}
    from fruit3dgspp.io import lifted_paths, read_lifted_field
    if os.path.exists(lifted_paths(run_dir, space_id)[0]):
        fld = read_lifted_field(run_dir, space_id, geometry_hash, camera_hash)
        nrm = np.linalg.norm(agg, axis=1)
        ok = fld.valid & (nrm > 0)
        cos = np.einsum("nd,nd->n", agg[ok] / nrm[ok, None], fld.features[ok])
        summary["aggregate_vs_direct_lift"] = {
            "compared": int(ok.sum()), "min_cos": float(cos.min()) if cos.size else None,
            "p01_cos": float(np.percentile(cos, 1)) if cos.size else None,
            "note": "retained observations only (m >= min_view_support); the direct lift also sums weaker views"}
    write_json(os.path.join(d, "index.json"), summary)
    return summary
