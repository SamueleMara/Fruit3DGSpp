"""MCM cross-view instances: exact proposal signatures, constrained association, per-Gaussian voting.

Pure numpy / scipy functions first (testable without a GPU); the renderer-facing orchestration of
object-extract --backend mcm (extract_mcm_instances, write_mcm_diagnostics) is at the end.

Signatures (Stage C). For view v with disjoint region labels, beta_iv(p) the frozen renderer's compositing
weight of Gaussian i at pixel p (every contributor):
    z_vi  = sum_p beta_iv(p)                 (all pixels)
    m_vri = sum_p beta_iv(p) [label(p) = r]  (exact, one transpose render per chunk of region masks)
    f_vri = m_vri / z_vi in [0, 1]           (fraction of i's visible contribution explained by r)
plus the unassigned mass; sum_r m_vri + unassigned_vi = z_vi is checked (mass conservation).

Observability (mcm.observability). Gaussian i is OBSERVED in view v when
    contribution (default): omega_vi = z_vi / max_u z_ui >= signature_min_fraction (the renderer's own
                 compositing weight: an occluded Gaussian receives little transmittance, so its z is small
                 relative to its best view; the same omega weights the votes), or
    front_depth: geometry.surface_graph.front_visibility (centre depth within graph.depth_tol x local spacing
                 of the rendered depth). Measured on the real lemon scene (2026-12-18): target Gaussians
                 contribute (omega >= 0.05) in a median of 9 of 14 views but pass front_depth in 1; their
                 centres lie a median 7.7 spacings from the rendered depth (3DGS centres form a shell around
                 the surface), so front_depth starved association and voting. Kept for comparison.

Association. Only confident target_fruit regions are matched, and only across DIFFERENT views. For a
pair (a in view va, b in view vb) on the jointly observable set J (Gaussians observed in both views) with
w_i = min(z_va,i, z_vb,i):
    O     = sum_J w min(f_a, f_b) / min(sum_J w f_a, sum_J w f_b)     (overlap on the smaller signature)
    Jacc  = sum_J w min(f_a, f_b) / sum_J w max(f_a, f_b)
    n_shared = participation ratio (sum x)^2 / sum x^2 of x = w min(f_a, f_b): a weighted count of
            distinct contributing Gaussians (one stray contributor gives ~1)
    c_a   = sum_{i observed in vb} m_a,i / sum_i m_a,i                (a's mass observable in vb)
    common = c of the region with the smaller effective Gaussian count (participation ratio of m)
A positive edge needs common >= min_common_fraction, n_shared >= min_shared_gaussians and O >= min_overlap;
the DINO cosine of the pooled region descriptors is only a compatibility gate (>= min_cosine; not applied
when a descriptor is unreliable: token purity < 0.5). Edge score (union order) = (1 - w) cos + w Jacc
(upstream MCM's combination with the weighted Jaccard as the geometric term; Jacc alone without a
reliable cosine). O gates because it must admit fragments / partial views, but it cannot tell "same
surface" (Jacc ~ 1) from "one region contains another" (Jacc ~ 0.5: a region merging two fruits, or a
fragment); ordering by Jacc joins mutual same-surface matches first, so a containment (bridge) edge
meets the cannot-links of the fruits it would bridge instead of preceding them.
A cannot-link needs both surfaces observable in both views (c_a, c_b >= min_common_fraction), enough
co-observed support on each side (participation of w f >= min_shared_gaussians) and O <= conflict_max_overlap:
two co-observed, non-overlapping surfaces. Everything else is UNKNOWN (neither positive nor negative).
Positive edges are joined by a descending-score union-find that checks component-level cannot-links before
every union (MCM's matcher without frame-gap, top-k, one-to-one, same-view exclusivity, semantic-only
fallback or bridge edges). Same-view regions are never joined directly: only through other views.
AMBIGUOUS regions (votes count as unknown): a blocked edge within association_margin of the region's best
accepted edge, or a COMPOSITE region that contains (>= min_overlap of their co-observed support) regions of
two final clusters with cannot-link evidence between them (e.g. one region covering two touching fruits).

Known limitation (a SPLIT bias): two disjoint patches of ONE fruit that stay separate regions in two
views, each patch visible in both views, form a cannot-link and are never joined (no boundary-strength
check of the 3D surface between them is made).

Voting (Stage D). Each view gives a Gaussian one vote distribution over {candidate clusters, non-fruit
(confident background / leaf / wood regions), unknown (non-confident or ambiguous regions, unassigned
pixels)} = its f values, weighted by omega_vi = z_vi / max_v z_vi. A Gaussian is accepted for its winning
cluster when the winner is supported (f >= signature_min_fraction, front-visible) in >= min_vote_views
views, share >= min_vote_share and margin >= min_vote_margin over the informative (cluster + non-fruit)
mass, informative / (informative + unknown) >= min_vote_informative, and its semantic class is
target_fruit (or, with refine_ambiguous, it is supported, of unknown class with status low-views /
ambiguous and P(target) >= object_segmentation.roi_min_target_prob). Confident non-fruit classes veto.
Objects with fewer than min_object_gaussians accepted Gaussians or fewer than min_vote_views voting views
are rejected (their Gaussians unresolved, never deleted).
"""

import os
import time

import numpy as np

from fruit3dgspp.reasoning.object_segmentation import UNRESOLVED_REASONS as _BASE_REASONS

UNRESOLVED_NO_VOTE = 5
UNRESOLVED_REJECTED_OBJECT = 6
# codes 0-4 keep the meaning of reasoning.object_segmentation; 5 / 6 exist only in backend mcm outputs
UNRESOLVED_REASONS = dict(_BASE_REASONS)
UNRESOLVED_REASONS.update({UNRESOLVED_NO_VOTE: "no_multiview_proposal_vote",
                           UNRESOLVED_REJECTED_OBJECT: "rejected_object (too few Gaussians / voting views)"})
EDGE_STATUS = {1: "positive_accepted", 2: "cannot_link", 3: "rejected_low_cosine",
               4: "unknown_insufficient_common_support", 5: "unknown_insufficient_shared_support",
               6: "unknown_low_overlap", 7: "positive_blocked_by_cannot_link", 8: "positive_redundant",
               # association_mode relation_evidence only (2 then means DIFFERENT_HARD):
               9: "different_soft (co-observed disjoint, 3D-continuous: does not block)",
               10: "negative_unknown (co-observed disjoint, support below the hard thresholds)"}
ORIGIN = {0: "none", 1: "known_target", 2: "promoted_ambiguous (refine_ambiguous)"}
KIND_CLUSTER, KIND_NONFRUIT, KIND_UNKNOWN = 0, 1, 2
# "2": vote() keys in int64 (with int32 region-table indices, N * C * V wrapped on tree01 and scrambled every vote);
# outputs of scenes below 2^31 are unchanged, but every mcm id changes so no wrapped artifact is reused
MCM_VERSION = "2"


def observed_views(Z, fmin):
    """[V, N] bool: Gaussian i observed in view v when omega_vi = z_vi / max_u z_ui >= fmin and z_vi > 0.

    Z [V, N]: per-view total compositing weight (view_signatures z). Gaussians with no contribution anywhere
    are observed nowhere.
    """
    Z = np.asarray(Z, np.float64)
    zmax = Z.max(axis=0, keepdims=True)
    omega = np.where(zmax > 0, Z / np.where(zmax > 0, zmax, 1.0), 0.0)
    return (omega >= fmin) & (Z > 0)


class ViewContributions(object):
    """Per-view total compositing weight z_v and observability of V views x N Gaussians, without [V, N] arrays.

    Each view keeps only its support (z_v > 0 after the float32 cast the dense array used): sorted ids and
    float32 z, optionally spilled to `spill_dir` as .npy files read back memory-mapped (a 344-view,
    3 M Gaussian scene holds hundreds of millions of entries). zmax [N] float32 = max_v z_v.
    Observability: with fmin given (mcm.observability contribution) VIS_v(i) = z_vi / zmax_i >= fmin and
    z_vi > 0, evaluated in float64 exactly as observed_views; with fmin None the views are explicit (the
    front_depth render, or a dense VIS in tests) and stored as sorted id lists.
    Every lookup returns the values the dense [V, N] arrays held, so association and voting are unchanged.
    """

    def __init__(self, N, fmin=None, spill_dir=None):
        self.N, self.fmin, self.spill_dir = int(N), fmin, spill_dir
        self.zmax = np.zeros(self.N, np.float32)
        self._z, self._vis = [], []
        self._idt = np.int32 if self.N < 2 ** 31 else np.int64

    @classmethod
    def from_dense(cls, Z, VIS):
        """Explicit container of dense Z [V, N] (any float; stored float32) and VIS [V, N] bool."""
        Z = np.asarray(Z)
        vc = cls(Z.shape[1])
        for v in range(Z.shape[0]):
            vc.add_view(Z[v], VIS[v])
        return vc

    @property
    def V(self):
        return len(self._z)

    def _keep(self, name, arr):
        if self.spill_dir is None:
            return arr
        path = os.path.join(self.spill_dir, "{}_{:05d}.npy".format(name, self.V))
        np.save(path, arr)
        return path

    @staticmethod
    def _get(x):
        return np.load(x, mmap_mode="r") if isinstance(x, str) else x

    def add_view(self, z, vis=None):
        """Append view V: z [N] (stored as float32 on z > 0), vis [N] bool (required when fmin is None)."""
        z32 = np.asarray(z, np.float32)
        ids = np.nonzero(z32 > 0)[0]
        vids = None if vis is None else np.nonzero(np.asarray(vis, bool))[0]
        self.add_support(ids, z32[ids], vids)

    def add_support(self, ids, zv, vis_ids=None):
        """Append view V from its stored support: sorted ids with float32 zv > 0, and the sorted observed ids
        (required when fmin is None). add_view(z, vis) == add_support(nonzero(z), z[nonzero(z)], nonzero(vis))."""
        ids, zv = np.asarray(ids), np.asarray(zv, np.float32)
        self.zmax[ids] = np.maximum(self.zmax[ids], zv)
        if self.fmin is None:
            if vis_ids is None:
                raise ValueError("ViewContributions without fmin needs an explicit visibility per view")
            self._vis.append(self._keep("vis", np.asarray(vis_ids).astype(self._idt)))
        self._z.append((self._keep("zid", ids.astype(self._idt)), self._keep("z", zv)))

    def support(self, v):
        """(ids, z, observed ids or None) of view v as stored: the add_support arguments that rebuild it."""
        i, z = self.view(v)
        return np.asarray(i), np.asarray(z), (np.asarray(self._get(self._vis[v])) if self.fmin is None else None)

    def view(self, v):
        """(ids [n] sorted, z [n] float32) of view v's support."""
        i, z = self._z[v]
        return self._get(i), self._get(z)

    def z_at(self, v, ids):
        """float32 z_v at `ids` (0 where the view has no contribution)."""
        zi, zv = self.view(v)
        ids = np.asarray(ids)
        out = np.zeros(len(ids), np.float32)
        if len(zi) and len(ids):
            pos = np.minimum(np.searchsorted(zi, ids), len(zi) - 1)
            hit = zi[pos] == ids
            out[hit] = zv[pos[hit]]
        return out

    def omega_at(self, v, ids):
        """float32 omega = z_v / zmax at `ids` (0 where zmax == 0), the vote weight."""
        zm = self.zmax[ids]
        return np.where(zm > 0, self.z_at(v, ids) / np.where(zm > 0, zm, np.float32(1.0)), np.float32(0.0))

    def vis_at(self, v, ids):
        """bool observability of `ids` in view v."""
        ids = np.asarray(ids)
        if self.fmin is not None:
            z = self.z_at(v, ids).astype(np.float64)
            zm = self.zmax[ids].astype(np.float64)
            return (np.where(zm > 0, z / np.where(zm > 0, zm, 1.0), 0.0) >= self.fmin) & (z > 0)
        vi = self._get(self._vis[v])
        if not len(vi) or not len(ids):
            return np.zeros(len(ids), bool)
        pos = np.minimum(np.searchsorted(vi, ids), len(vi) - 1)
        return vi[pos] == ids

    def observed_count(self, v):
        """Number of Gaussians observed in view v."""
        if self.fmin is None:
            return int(len(self._get(self._vis[v])))
        zi, _ = self.view(v)
        return int(self.vis_at(v, zi).sum())

    def compact(self, cols):
        """(Z [V, len(cols)] float32, VIS [V, len(cols)] bool) restricted to the sorted columns `cols`."""
        cols = np.asarray(cols)
        Zc = np.zeros((self.V, len(cols)), np.float32)
        Vc = np.zeros((self.V, len(cols)), bool)
        for v in range(self.V):
            Zc[v] = self.z_at(v, cols)
            Vc[v] = self.vis_at(v, cols)
        return Zc, Vc


def as_contributions(Z, VIS):
    """ViewContributions of (Z, VIS): passed through when Z already is one, else from dense arrays."""
    return Z if isinstance(Z, ViewContributions) else ViewContributions.from_dense(Z, VIS)


def participation(x, axis=None):
    """(sum x)^2 / sum x^2: effective number of contributors of non-negative weights (0 when empty)."""
    x = np.asarray(x, np.float64)
    s, q = x.sum(axis=axis), (x * x).sum(axis=axis)
    return np.where(q > 0, s * s / np.where(q > 0, q, 1.0), 0.0)


# ------------------------------------------------------------------ signatures

def view_signatures(transpose, label, n_regions, chunk):
    """Exact per-region Gaussian masses of one view.

    Args:
        transpose: callable([C, H, W] float32 array) -> [N, C] array of sum_p beta_i(p) T_c(p) (the frozen
            renderer's transpose; a CPU contributor reference in tests).
        label: [H, W] int disjoint region labels (-1 none); n_regions: number of labels; chunk: masks per call.

    Returns:
        (z [N] float64, unassigned [N] float64, signatures [(ids int64 sorted, m float64)] per region,
         stats dict). Raises RuntimeError when sum_r m + unassigned differs from z (mass conservation).
    """
    label = np.asarray(label)
    base = np.asarray(transpose(np.stack([np.ones(label.shape), label < 0]).astype(np.float32)), np.float64)
    z, un = base[:, 0], base[:, 1]
    total = np.zeros_like(z)
    sigs = []
    for c0 in range(0, n_regions, chunk):
        ids = np.arange(c0, min(n_regions, c0 + chunk))
        T = (label[None] == ids[:, None, None]).astype(np.float32)
        Mx = np.asarray(transpose(T), np.float64)
        for j in range(len(ids)):
            col = Mx[:, j]
            nz = np.nonzero(col > 0)[0]
            sigs.append((nz, col[nz]))
            total += col
    zs = float(z.sum())
    resid = total + un - z
    tol = 1e-3 * max(zs, 1e-12)
    if np.abs(resid).sum() > tol or np.any(total > z * (1 + 1e-3) + 1e-6 * max(z.max(initial=0.0), 1e-12)):
        raise RuntimeError("region masses do not conserve the view's contribution mass (|residual| {:.3g} of {:.3g})"
                           .format(float(np.abs(resid).sum()), zs))
    nnz = [len(s[0]) for s in sigs]
    stats = {"z_sum": zs, "region_mass": float(total.sum()), "unassigned_mass": float(un.sum()),
             "residual_rel": float(np.abs(resid).sum() / max(zs, 1e-12)), "supported_gaussians": int((z > 0).sum()),
             "signature_nnz_mean": float(np.mean(nnz)) if nnz else 0.0, "signature_nnz_max": int(max(nnz, default=0))}
    return z, un, sigs, stats


def region_block(sigs, classes, z_of):
    """CSR pieces of one view's regions: fractions f of every region, masses m of target regions only.

    Args:
        sigs: [(ids, m)] per region (view_signatures); classes: confident class per region (-1 none);
        z_of: callable(ids) -> float32 z_v at ids.

    Returns dict n (rows), f_len / f_idx / f_val (all rows), m_len / m_idx / m_val (rows of class 1 only; empty
    rows otherwise: association reads masses of target regions only). Rows keep sorted, unique columns
    (duplicates are summed, as the COO -> CSR conversion did).
    """
    f_len, f_idx, f_val, m_len, m_idx, m_val = [], [], [], [], [], []
    for (ids, m), c in zip(sigs, classes):
        ids, m = np.asarray(ids, np.int64), np.asarray(m, np.float64)
        if len(ids) > 1 and np.any(np.diff(ids) <= 0):
            ids, inv = np.unique(ids, return_inverse=True)
            m = np.bincount(inv, weights=m, minlength=len(ids))
        f_len.append(len(ids))
        f_idx.append(ids)
        f_val.append(np.minimum(m / np.maximum(z_of(ids), 1e-30), 1.0))
        tgt = c == 1
        m_len.append(len(ids) if tgt else 0)
        if tgt:
            m_idx.append(ids)
            m_val.append(m)

    def cat(a, dt):
        return np.concatenate(a).astype(dt) if a else np.zeros(0, dt)
    return {"n": len(f_len), "f_len": np.asarray(f_len, np.int64), "f_idx": cat(f_idx, np.int64),
            "f_val": cat(f_val, np.float64), "m_len": np.asarray(m_len, np.int64), "m_idx": cat(m_idx, np.int64),
            "m_val": cat(m_val, np.float64)}


class RegionTable(object):
    """Every final local region of every view, with sparse signatures (rows = global region index).

    Attributes: view [n], local [n], cls [n] confident class or -1, target [n] bool, desc [n, D] float32
    (unit, NaN rows unreliable), desc_ok [n], F csr [n, N] (fraction f, every region), M csr [n, N] (mass m,
    rows of TARGET regions only; other rows empty), mass / mass_neff [n] (of M: 0 for non-target rows).

    views: per view dict with "classes", "descriptors", "purity" and either "block" (region_block, built
    while rendering so the raw signatures can be dropped) or "signatures" [(ids, m)]; Z: dense [V, N] or
    ViewContributions (z of each view for f = min(m / z, 1)).
    """

    def __init__(self, views, N, Z):
        from scipy import sparse
        self.view, self.local, self.cls, self.desc, self.desc_ok = [], [], [], [], []
        blocks = []
        for v, vd in enumerate(views):
            b = vd.get("block")
            if b is None:
                if isinstance(Z, ViewContributions):
                    def z_of(ids, v=v):
                        return Z.z_at(v, ids)
                else:
                    zrow = np.asarray(Z[v], np.float32)

                    def z_of(ids, zrow=zrow):
                        return zrow[ids]
                b = region_block(vd["signatures"], vd["classes"], z_of)
            blocks.append(b)
            for r in range(b["n"]):
                self.view.append(v)
                self.local.append(r)
                self.cls.append(vd["classes"][r])
                d = vd["descriptors"][r]
                self.desc.append(d if d is not None else None)
                self.desc_ok.append(d is not None and vd["purity"][r] >= 0.5)
        g = len(self.view)
        self.n, self.N = g, N

        def csr(kind, blocks):
            lens = np.concatenate([b[kind + "_len"] for b in blocks]) if blocks else np.zeros(0, np.int64)
            nnz = int(lens.sum())
            it = np.int32 if max(nnz, N) < 2 ** 31 else np.int64
            indptr = np.zeros(g + 1, it)
            np.cumsum(lens, out=indptr[1:])
            idx = np.concatenate([b[kind + "_idx"].astype(it) for b in blocks]) if blocks else np.zeros(0, it)
            val = np.concatenate([b[kind + "_val"] for b in blocks]) if blocks else np.zeros(0)
            return sparse.csr_matrix((val, idx, indptr), shape=(g, N))
        self.F = csr("f", blocks)
        self.M = csr("m", blocks)
        del blocks
        self.view, self.local, self.cls = (np.asarray(self.view, np.int64), np.asarray(self.local, np.int64),
                                           np.asarray(self.cls, np.int64))
        self.desc_ok = np.asarray(self.desc_ok, bool)
        D = next((len(d) for d in self.desc if d is not None), 0)
        self.descm = np.full((g, D), np.nan, np.float32)
        for k, d in enumerate(self.desc):
            if d is not None:
                self.descm[k] = d
        self.target = self.cls == 1
        msum = np.asarray(self.M.sum(1)).ravel()
        msq = np.asarray(self.M.multiply(self.M).sum(1)).ravel()
        self.mass_neff = np.where(msq > 0, msum * msum / np.where(msq > 0, msq, 1), 0.0)
        self.mass = msum


# ------------------------------------------------------------------ association

def _row(F, k):
    s, e = F.indptr[k], F.indptr[k + 1]
    return F.indices[s:e], F.data[s:e]


_EDGE_FLOAT_COLS = ("overlap", "jaccard", "frac_a", "frac_b", "n_shared", "c_a", "c_b", "n_a", "n_b", "cosine",
                    "score")
# Storage dtypes of the association edge columns (tree01: 87 M edges, 79 M of them kept cannot-links; 14
# float64 / int64 columns were 9.7 GB per copy). Region ids and status codes are exact in int32 / int8. The cues
# read by later decisions keep float64: score (union-find order), frac_a / frac_b (composite test). Every other
# cue (and the relation columns) is a diagnostic written to association_edges.npz only: float32.
_EDGE_DTYPES = {"a": np.int32, "b": np.int32, "status": np.int8, "score": np.float64, "frac_a": np.float64,
                "frac_b": np.float64}


def _edge_dtype(k):
    """Storage dtype of association edge column k (see _EDGE_DTYPES; float32 for diagnostic cues)."""
    return _EDGE_DTYPES.get(k, np.float32)


def _pair_block(table, Ft, Mt, pos, Zc, VISc, va, vb, A, B, mc):
    """Cues and status of EVERY (a in A, b in B) target-region pair of views (va, vb), as [len(A), len(B)] arrays.

    Vectorised form of the per-pair rule (_classify_pair is the scalar specification; same arithmetic, same
    order of tests). Ft / Mt: fractions / masses of the target rows restricted to the target columns;
    pos: region -> target row; Zc / VISc: z and observability on those columns.
    Returns dict of the module-doc quantities plus "status" (int8) and "score" (NaN unless positive).
    """
    fmin = mc["signature_min_fraction"]
    J = VISc[va] & VISc[vb]
    W = np.minimum(Zc[va], Zc[vb]) * J
    FA, FB = Ft[pos[A]], Ft[pos[B]]
    den_a, den_b = np.asarray(FA @ W).ravel(), np.asarray(FB @ W).ravel()
    n_a, n_b = participation_rows(FA, W), participation_rows(FB, W)
    c_a = (Mt[pos[A]] @ VISc[vb].astype(np.float64)) / np.maximum(table.mass[A], 1e-30)
    c_b = (Mt[pos[B]] @ VISc[va].astype(np.float64)) / np.maximum(table.mass[B], 1e-30)
    # pairs sharing a co-observed, non-negligible contributor: exact overlap numerators (sparse, per pair)
    co = (_support(FA, J, fmin) @ _support(FB, J, fmin).T).tocoo()
    num = np.zeros((len(A), len(B)))
    nsh = np.zeros((len(A), len(B)))
    for x, y in zip(co.row, co.col):
        ia, fa = _row(Ft, pos[A[x]])
        ib, fb = _row(Ft, pos[B[y]])
        common, pa, pb = np.intersect1d(ia, ib, assume_unique=True, return_indices=True)
        xm = W[common] * np.minimum(fa[pa], fb[pb])
        num[x, y] = xm.sum()
        nsh[x, y] = participation(xm)
    da, db = den_a[:, None], den_b[None, :]
    den = np.minimum(da, db)
    ov = np.where(den > 0, num / np.where(den > 0, den, 1.0), 0.0)
    jac = num / np.maximum(da + db - num, 1e-30)
    small_is_a = table.mass_neff[A][:, None] <= table.mass_neff[B][None, :]
    ca, cb = np.broadcast_to(c_a[:, None], num.shape), np.broadcast_to(c_b[None, :], num.shape)
    common = np.where(small_is_a, ca, cb)
    ok = table.desc_ok[A][:, None] & table.desc_ok[B][None, :]
    cos = np.full(num.shape, np.nan)
    if ok.any():
        # float32 matrix product: rounds differently from a per-pair np.dot by <= ~1e-7
        dot = (table.descm[A] @ table.descm[B].T).astype(np.float64)
        cos = np.where(ok, dot, np.nan)
    na, nb = np.broadcast_to(n_a[:, None], num.shape), np.broadcast_to(n_b[None, :], num.shape)
    # _classify_pair, test by test: the first matching rule decides
    mcf, msh = mc["min_common_fraction"], mc["min_shared_gaussians"]
    status = np.ones(num.shape, np.int8)
    rest = np.ones(num.shape, bool)
    finite = np.isfinite(cos)
    for code, hit in ((2, (ca >= mcf) & (cb >= mcf) & (na >= msh) & (nb >= msh) & (ov <= mc["conflict_max_overlap"])),
                      (4, common < mcf), (5, nsh < msh), (6, ov < mc["min_overlap"]),
                      (3, finite & (cos < mc["min_cosine"]))):
        h = rest & hit
        status[h] = code
        rest &= ~h
    gw = mc["geometry_weight"]
    with np.errstate(invalid="ignore"):
        score = np.where(status == 1, np.where(finite, (1 - gw) * cos + gw * jac, jac), np.nan)
    fra = np.where(da > 0, num / np.where(da > 0, da, 1.0), 0.0)
    frb = np.where(db > 0, num / np.where(db > 0, db, 1.0), 0.0)
    return {"num": num, "overlap": ov, "jaccard": jac, "frac_a": fra, "frac_b": frb, "n_shared": nsh, "c_a": ca,
            "c_b": cb, "n_a": na, "n_b": nb, "cosine": cos, "score": score, "status": status}


def _graph_adjacency(boundary, keep):
    """(Adj, AdjB) symmetric csr [K, K] 0/1 over the sorted columns `keep`: stored graph edges with both endpoints
    in keep, and those with a boundary cue (object_graph status >= 1). boundary: dict i, j, status (global ids)."""
    from scipy import sparse
    K = len(keep)
    gi, gj = np.asarray(boundary["i"], np.int64), np.asarray(boundary["j"], np.int64)
    st = np.asarray(boundary["status"])
    li = np.searchsorted(keep, gi)
    lj = np.searchsorted(keep, gj)
    ok = (li < K) & (lj < K)
    ok[ok] = (keep[li[ok]] == gi[ok]) & (keep[lj[ok]] == gj[ok])
    li, lj, b = li[ok], lj[ok], st[ok] >= 1

    def sym(sel):
        r, c = np.r_[li[sel], lj[sel]], np.r_[lj[sel], li[sel]]
        M = sparse.csr_matrix((np.ones(len(r)), (r, c)), shape=(K, K))
        M.data[:] = 1.0
        return M
    return sym(np.ones(len(li), bool)), sym(b)


def relation_classes(Xa, Xb, c_a, c_b, n_a, n_b, Adj, AdjB, mc):
    """Relation-evidence class of co-observed disjoint pairs (association_mode relation_evidence).

    Args:
        Xa, Xb: csr [m, K] 0/1 co-observed supports (f >= signature_min_fraction on jointly observable columns) of
            the two regions of each pair; c_a, c_b, n_a, n_b [m]: observable mass fractions and co-observed
            participation (pair_cues cues); Adj / AdjB: _graph_adjacency of the same columns.
    Returns:
        (status [m] int8: 2 DIFFERENT_HARD, 9 DIFFERENT_SOFT, 10 negative unknown; adj_edges [m], boundary_edges
         [m], reachable [m] bool).

    Rule (an initial hypothesis, documented; the spec's DIFFERENT_HARD needs strong support AND separating 3D
    evidence, never disjoint masks alone). Gaussians in both supports are removed (exclusive supports).
      weak support (c < hard_min_common_fraction or n < hard_min_shared_gaussians on either side) -> 10
      direct graph edges between the supports: boundary share (edges with a boundary cue) >= hard_boundary_
        fraction -> 2 (e.g. touching fruits with a detected contact boundary), else -> 9 (a 3D-continuous surface:
        e.g. one fruit split by a string or a shadow)
      no direct edge, connected within hard_adjacency_hops graph hops through other Gaussians -> 9 (a thin gap)
      not connected within those hops -> 2 (separate surfaces)
    Limitation: two touching fruits whose contact has no boundary cue are DIFFERENT_SOFT here.
    """
    m = Xa.shape[0]
    both = Xa.multiply(Xb)
    Xa = (Xa - both).tocsr()
    Xb = (Xb - both).tocsr()
    Xa.eliminate_zeros()
    Xb.eliminate_zeros()

    def rowdot(A, B):
        return np.asarray(A.multiply(B).sum(1)).ravel()
    adj = rowdot(Xa @ Adj, Xb)
    bnd = rowdot(Xa @ AdjB, Xb)
    R = Xa.copy()
    for _ in range(int(mc["hard_adjacency_hops"])):
        R = (R + R @ Adj).tocsr()
        R.data[:] = 1.0
    reach = rowdot(R, Xb) > 0
    strong = (np.asarray(c_a) >= mc["hard_min_common_fraction"]) & (np.asarray(c_b) >= mc["hard_min_common_fraction"]) \
        & (np.asarray(n_a) >= mc["hard_min_shared_gaussians"]) & (np.asarray(n_b) >= mc["hard_min_shared_gaussians"])
    status = np.full(m, 10, np.int8)
    direct = strong & (adj > 0)
    frac = np.where(adj > 0, bnd / np.maximum(adj, 1), 0.0)
    status[direct & (frac >= mc["hard_boundary_fraction"])] = 2
    status[direct & (frac < mc["hard_boundary_fraction"])] = 9
    status[strong & (adj == 0) & reach] = 9
    status[strong & (adj == 0) & ~reach] = 2
    return status, adj, bnd, reach


def pair_cues(table, Z, VIS, mc, log=None, boundary=None):
    """Evidence of every cross-view pair of target regions -> dict of edge arrays (see module doc).

    Pairs with no shared co-observed support that are not cannot-links are UNKNOWN and only counted
    ("unknown_pairs_without_shared_support"). Cannot-links are kept only between regions of one connected
    component of the positive-edge graph ("cannot_links_between_components" counts the others): the
    union-find merges along positive edges only, so a final cluster never spans two such components, and a
    composite region's inner clusters lie in its own component. A cannot-link across components can thus never
    block a union, flag a composite or be a transitive violation: dropping it leaves every result unchanged,
    and keeps memory bounded when thousands of regions per view pair are co-observed (tree01: ~1e9 pairs).

    Two passes over the view pairs (vectorised per pair, _pair_block): (1) every non-cannot-link edge with its
    cues and the (a, b) ids of all cannot-links; (2) the cues of the kept cannot-links. Edge order: (view of a,
    view of b, a, b), as a per-pair loop over views and regions gives.

    association_mode relation_evidence (needs `boundary`: stored graph edges i, j and object_graph status): the
    kept cannot-links are re-classified by relation_classes (2 hard / 9 soft / 10 unknown) in pass 2, with
    adj_edges / boundary_edges / reachable columns (NaN on other edges). Cannot-links between components are
    still only counted: none of them can constrain a merge in either mode.
    """
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    from fruit3dgspp.progress import progress
    vc = as_contributions(Z, VIS)
    V = vc.V
    # Every quantity involves target-region columns only: restrict to them (identical values; the per-pair
    # vectors shrink from N to the Gaussians any target region touches).
    tg = np.nonzero(table.target)[0]
    pos = np.full(table.n, -1, np.int64)
    pos[tg] = np.arange(len(tg))
    keep = np.unique(table.F[tg].indices) if len(tg) else np.zeros(0, np.int64)
    Ft, Mt = table.F[tg][:, keep].tocsr(), table.M[tg][:, keep].tocsr()
    Ft.sort_indices()
    Mt.sort_indices()
    Zc, VISc = vc.compact(keep)
    tidx = [np.nonzero(table.target & (table.view == v))[0] for v in range(V)]
    vpairs = [(va, vb) for va in range(V) for vb in range(va + 1, V) if tidx[va].size and tidx[vb].size]
    relation = mc.get("association_mode", "baseline") == "relation_evidence"
    if relation and boundary is None:
        raise ValueError("mcm.association_mode relation_evidence needs the stored graph edges and boundary status")
    extra_cols = ("adj_edges", "boundary_edges", "reachable") if relation else ()
    if table.n >= np.iinfo(np.int32).max:
        raise ValueError("pair_cues: {} regions do not fit the int32 edge ids".format(table.n))
    names = ("a", "b", "status") + _EDGE_FLOAT_COLS + extra_cols
    cols = {k: [] for k in names}                   # pass 1 only (non-cannot-link edges: a few million)
    cannot = []                                     # per view pair: (a, b) int32 of every cannot-link
    unknown_silent = 0
    count = {"edges": 0, "cannot": 0}

    def rows(blk, sel, A, B, rel=None):
        """Edge columns (storage dtypes) of the selected (x, y) entries of one view-pair block, row-major."""
        x, y = np.nonzero(sel)
        r = {"a": A[x], "b": B[y], "status": blk["status"][x, y]}
        for k in _EDGE_FLOAT_COLS:
            r[k] = blk[k][x, y]
        for k in extra_cols:
            r[k] = np.full(len(x), np.nan) if rel is None else rel[k]
        if rel is not None:                       # relation classes of these cannot-links (same x, y order)
            r["status"] = rel["status"]
        return {k: np.asarray(v).astype(_edge_dtype(k), copy=False) for k, v in r.items()}

    def add(blk, sel, A, B):
        r = rows(blk, sel, A, B)
        count["edges"] += len(r["a"])
        for k in names:
            cols[k].append(r[k])

    it = progress(vpairs, "[object-extract mcm] association 1/2: view pairs", unit="pair") \
        if len(vpairs) > 200 else vpairs
    for va, vb in it:
        A, B = tidx[va], tidx[vb]
        blk = _pair_block(table, Ft, Mt, pos, Zc, VISc, va, vb, A, B, mc)
        st = blk["status"]
        silent = (st >= 4) & (st <= 6) & (blk["num"] <= 0)
        unknown_silent += int(silent.sum())
        add(blk, ~silent & (st != 2), A, B)
        x, y = np.nonzero(st == 2)
        if x.size:
            cannot.append(np.stack([A[x], B[y]]).astype(np.int32))
            count["cannot"] += x.size
        if hasattr(it, "set_postfix_str"):
            it.set_postfix_str("edges {} | cannot-links {}".format(count["edges"], count["cannot"]))

    out = {}
    for k in names:                                 # concatenate column by column, freeing each list
        out[k] = np.concatenate(cols[k]) if cols[k] else np.zeros(0, _edge_dtype(k))
        cols[k] = None
    cols.clear()                                    # pass 2 writes into `out` directly
    cab = np.concatenate(cannot, axis=1).astype(np.int64) if cannot else np.zeros((2, 0), np.int64)
    del cannot
    # connected components of the positive-edge graph
    p = out["status"] == 1
    g = coo_matrix((np.ones(int(p.sum())), (out["a"][p], out["b"][p])), shape=(table.n, table.n))
    _, comp = connected_components(g, directed=False)
    same = comp[cab[0]] == comp[cab[1]]
    n_between = int((~same).sum())
    cab = cab[:, same]
    if log is not None:
        log("[object-extract mcm] association: {} edges, {} cannot-links ({} inside positive components kept, "
            "{} between components dropped: they can never constrain a merge)".format(
                len(out["a"]), n_between + cab.shape[1], cab.shape[1], n_between))
    if relation and cab.shape[1]:
        Adj, AdjB = _graph_adjacency(boundary, keep)
    if cab.shape[1]:
        # pass 2: cues of the kept cannot-links, per view pair, written in place into the final columns
        # (their count is known: no per-pair lists and no concatenated copies of the largest edge set)
        n1, n2 = len(out["a"]), cab.shape[1]
        for k in names:
            col = np.empty(n1 + n2, _edge_dtype(k))
            col[:n1] = out[k]
            out[k] = col
        fill = n1
        key = table.view[cab[0]].astype(np.int64) * V + table.view[cab[1]]
        order = np.argsort(key, kind="stable")
        cab, key = cab[:, order], key[order]
        del order
        starts = np.flatnonzero(np.r_[True, key[1:] != key[:-1]])
        ends = np.r_[starts[1:], len(key)]
        it2 = progress(list(zip(starts, ends)), "[object-extract mcm] association 2/2: cannot-link cues",
                       unit="pair") if len(starts) > 200 else zip(starts, ends)
        for s, e in it2:
            va, vb = int(key[s] // V), int(key[s] % V)
            A, B = tidx[va], tidx[vb]
            blk = _pair_block(table, Ft, Mt, pos, Zc, VISc, va, vb, A, B, mc)
            sel = np.zeros(blk["status"].shape, bool)
            sel[np.searchsorted(A, cab[0, s:e]), np.searchsorted(B, cab[1, s:e])] = True
            if np.any(blk["status"][sel] != 2):
                raise RuntimeError("association pass 2 disagrees with pass 1 on view pair ({}, {})".format(va, vb))
            rel = None
            if relation:
                x, y = np.nonzero(sel)
                J = VISc[va] & VISc[vb]
                fmin = mc["signature_min_fraction"]
                Xa = _support(Ft[pos[A[x]]], J, fmin)
                Xb = _support(Ft[pos[B[y]]], J, fmin)
                st_r, adj, bnd, reach = relation_classes(Xa, Xb, blk["c_a"][x, y], blk["c_b"][x, y],
                                                         blk["n_a"][x, y], blk["n_b"][x, y], Adj, AdjB, mc)
                rel = {"status": st_r, "adj_edges": adj, "boundary_edges": bnd, "reachable": reach}
            r = rows(blk, sel, A, B, rel)
            m = len(r["a"])
            for k in names:
                out[k][fill:fill + m] = r[k]
            fill += m
            count["edges"] += m
        if fill != n1 + n2:
            raise RuntimeError("association pass 2 wrote {} cannot-links, pass 1 kept {}".format(fill - n1, n2))
        del cab, key
    srt = np.lexsort((out["b"], out["a"], table.view[out["b"]], table.view[out["a"]]))
    for k in names:                                 # permute one column at a time (one extra column in memory)
        out[k] = out[k][srt]
    del srt
    out["unknown_pairs_without_shared_support"] = unknown_silent
    out["cannot_links_between_components"] = n_between
    if relation and log is not None:
        st = out["status"]
        log("[object-extract mcm] relation evidence of the kept cannot-links: hard {}, soft {}, unknown {}".format(
            int((st == 2).sum()), int((st == 9).sum()), int((st == 10).sum())))
    return out


def _support(F, J, fmin):
    """csr 0/1 of entries with f >= fmin on columns where J (stored entries only: never densified)."""
    X = F.multiply(J[None, :].astype(np.float64)).tocsr()
    X.data = (X.data >= fmin).astype(np.float64)
    X.eliminate_zeros()
    return X


def participation_rows(F, W):
    """Participation ratio of every row of (F * W) (csr F [n, N], dense W [N])."""
    s = np.asarray(F @ W).ravel()
    q = np.asarray(F.multiply(F) @ (W * W)).ravel()
    return np.where(q > 0, s * s / np.where(q > 0, q, 1.0), 0.0)


def _classify_pair(ov, jac, n_shared, common, c_a, c_b, n_a, n_b, cos, mc):
    """(status, score) of one pair: positive, cannot-link, rejected, or unknown (EDGE_STATUS codes)."""
    mcf, msh = mc["min_common_fraction"], mc["min_shared_gaussians"]
    if c_a >= mcf and c_b >= mcf and n_a >= msh and n_b >= msh and ov <= mc["conflict_max_overlap"]:
        return 2, np.nan
    if common < mcf:
        return 4, np.nan
    if n_shared < msh:
        return 5, np.nan
    if ov < mc["min_overlap"]:
        return 6, np.nan
    if np.isfinite(cos) and cos < mc["min_cosine"]:
        return 3, np.nan
    gw = mc["geometry_weight"]
    return 1, float((1 - gw) * cos + gw * jac) if np.isfinite(cos) else float(jac)


def constrained_union_find(n, a, b, score, cannot_a, cannot_b, margin):
    """Descending-score union-find with component-level cannot-link checks before every union.

    Args:
        n: number of nodes; (a, b, score): positive edges; (cannot_a, cannot_b): cannot-link pairs;
        margin: association_margin for the ambiguity flag.

    Returns:
        (root [n] component representative, edge_status [E] 1 accepted / 7 blocked / 8 redundant,
         ambiguous [n] bool, blocked examples list).

    Cannot-links are held as a symmetric CSR adjacency (numpy, 2 x 8 bytes per link): a union of components
    P and Q is blocked when any cannot-link neighbour of a member of the side with fewer links lies in the
    other component. Same decisions as checking members(Q) against the union of P's cannot-link sets.
    """
    a, b = np.asarray(a, np.int64), np.asarray(b, np.int64)
    score = np.asarray(score, np.float64)
    # cannot-link CSR in int32 when the ids fit (tree01: 79 M links -> 2 x 0.6 GB instead of 2 x 1.3 GB plus
    # int64 temporaries); a stable sort of the same values gives the same neighbour order in either dtype
    idt = np.int32 if n < np.iinfo(np.int32).max else np.int64
    ca, cb = np.asarray(cannot_a).astype(idt, copy=False), np.asarray(cannot_b).astype(idt, copy=False)
    src = np.concatenate([ca, cb])
    srt = np.argsort(src, kind="stable")
    nbr = np.concatenate([cb, ca])[srt]
    del srt, ca, cb
    deg = np.bincount(src, minlength=n).astype(np.int64)
    del src
    indptr = np.zeros(n + 1, np.int64)
    np.cumsum(deg, out=indptr[1:])
    label = np.arange(n)                         # current component of every node
    members = {}                                 # component -> member list (singletons implicit)
    links = deg.copy()                           # cannot-link endpoints per component

    def gather(mem):
        """Cannot-link neighbours of the nodes `mem` (int array)."""
        s, e = indptr[mem], indptr[mem + 1]
        cnt = e - s
        tot = int(cnt.sum())
        if tot == 0:
            return np.zeros(0, np.int64)
        off = np.repeat(s - np.r_[0, np.cumsum(cnt)[:-1]], cnt)
        return nbr[np.arange(tot) + off]

    order = np.lexsort((b, a, -score))           # (-score, a, b) ascending
    status = np.zeros(len(a), np.int64)
    best = np.full(n, -np.inf)
    blocked = []
    for e in order:
        x, y = int(a[e]), int(b[e])
        rx, ry = int(label[x]), int(label[y])
        if rx == ry:
            status[e] = 8
            continue
        if links[rx] and links[ry]:
            small, other = (rx, ry) if links[rx] <= links[ry] else (ry, rx)
            if np.any(label[gather(np.asarray(members.get(small, [small]), np.int64))] == other):
                status[e] = 7
                blocked.append(e)
                continue
        mx, my = members.get(rx, [rx]), members.get(ry, [ry])
        if len(mx) < len(my):
            rx, ry, mx, my = ry, rx, my, mx
        label[np.asarray(my, np.int64)] = rx
        if rx not in members:
            members[rx] = list(mx)
        members[rx].extend(my)
        members.pop(ry, None)
        links[rx] += links[ry]
        links[ry] = 0
        status[e] = 1
        best[x] = max(best[x], score[e])
        best[y] = max(best[y], score[e])
    # a node is ambiguous when its attachment (best accepted edge) is not clearly better than a blocked
    # alternative; a node without any accepted edge was never attached, so a blocked edge cannot make it so
    ambiguous = np.zeros(n, bool)
    for e in blocked:
        for x in (int(a[e]), int(b[e])):
            if np.isfinite(best[x]) and score[e] >= best[x] - margin:
                ambiguous[x] = True
    return label.copy(), status, ambiguous, blocked


def cluster_conflicts(labels, cannot_a, cannot_b):
    """Cannot-link pairs that ended inside one cluster (must be empty: transitive-join check)."""
    la, lb = labels[np.asarray(cannot_a)], labels[np.asarray(cannot_b)]
    bad = (la == lb) & (la >= 0)
    return [(int(x), int(y)) for x, y in zip(np.asarray(cannot_a)[bad], np.asarray(cannot_b)[bad])]


def composite_regions(n, cluster, a, b, frac_a, frac_b, positive, cannot_a, cannot_b, min_frac):
    """[n] bool: target regions that CONTAIN regions of two final clusters with negative evidence between
    them (a cannot-link edge between their members), e.g. one region covering two touching fruits whose fruits
    are separate, cannot-linked regions in other views. Spec: an A-B-C join where A and C have convincing
    negative evidence. Inner clusters without such evidence (an unassociated sub-part of the same fruit, a
    fragment that formed its own cluster) do not make the container composite.

    Region o is a substantial part of region r over a gate-passing (positive / blocked / redundant) edge when
    the share of o's co-observed support explained by r is >= min_frac and >= the share of r's support
    explained by o (o is the inner region; a single-fruit region is explained by a composite one but does not
    contain it), and o explains >= min_frac of r (two small, disjoint sub-parts of one fruit seen in
    different views are cannot-linked to each other but cover little of the fruit region: not a composite).
    Limitation: a region covering many fruits, each explaining < min_frac of it, is not flagged.

    Args: n regions; cluster [n] (-1 = not a target region); per edge a, b, frac_a (share of a's support
    explained by b), frac_b, positive (bool: edge passed the association gates); cannot-link pairs
    (cannot_a, cannot_b); min_frac threshold.
    """
    cx, cy = cluster[np.asarray(cannot_a)], cluster[np.asarray(cannot_b)]
    m = (cx >= 0) & (cy >= 0) & (cx != cy)
    K = int(cluster.max()) + 1 if len(cluster) else 1
    neg = np.unique(np.minimum(cx[m], cy[m]) * K + np.maximum(cx[m], cy[m]))   # sorted cluster-pair keys
    inner = {}                                                    # r -> {inner cluster: share of r explained}
    for k in np.nonzero(positive)[0]:
        x, y = int(a[k]), int(b[k])
        for r, o, f_r, f_o in ((x, y, frac_a[k], frac_b[k]), (y, x, frac_b[k], frac_a[k])):
            if f_o >= min_frac and f_o >= f_r and f_r >= min_frac and cluster[o] >= 0:     # o inside r, substantial
                d = inner.setdefault(r, {})
                d[int(cluster[o])] = max(d.get(int(cluster[o]), 0.0), float(f_r))
    out = np.zeros(n, bool)
    for r, d in inner.items():
        ks = sorted(d)
        if len(ks) > 1 and neg.size:
            q = np.array([p * K + q for i, p in enumerate(ks) for q in ks[i + 1:]], np.int64)
            k = np.searchsorted(neg, q)
            out[r] = bool(np.any(neg[np.minimum(k, len(neg) - 1)] == q))
    return out


def associate(table, Z, VIS, mc, log=None, boundary=None):
    """Cross-view association of the target regions -> dict.

    Constrained union-find over the positive edges (score order), then two ambiguity checks whose regions
    vote as unknown: (i) a region whose blocked edge scores within association_margin of its best accepted
    edge, (ii) a COMPOSITE region (composite_regions, threshold min_overlap) containing regions of two
    final clusters that are cannot-linked to each other. (ii) catches a region merging two touching fruits even when it joined one of
    them through a high-Jaccard edge (the other fruit mostly hidden in that pair of views), and a bridge
    region whose own best edge is a match with another composite region.

    Returns: cluster [n_regions] candidate id (-1 for non-target regions; ids ordered by the smallest member
    index), ambiguous / composite [n_regions], edges (pair_cues arrays with final statuses), cluster voting
    views, transitive-check violations.
    """
    cues = pair_cues(table, Z, VIS, mc, log=log, boundary=boundary)
    st = cues["status"]          # relation_evidence: only status 2 (DIFFERENT_HARD) constrains below
    pos, cl = np.nonzero(st == 1)[0], np.nonzero(st == 2)[0]
    cna, cnb = cues["a"][cl], cues["b"][cl]       # cannot-link endpoints, gathered once (int32)
    del cl
    root, est, amb, _ = constrained_union_find(table.n, cues["a"][pos], cues["b"][pos], cues["score"][pos],
                                               cna, cnb, mc["association_margin"])
    st[pos] = est
    cluster = np.full(table.n, -1, np.int64)
    roots = {}
    for k in np.nonzero(table.target)[0]:          # increasing index -> deterministic, smallest member first
        cluster[k] = roots.setdefault(int(root[k]), len(roots))
    viol = cluster_conflicts(cluster, cna, cnb)
    if viol:
        raise RuntimeError("cannot-link pairs inside one cluster after the constrained union-find: {}".format(viol[:5]))
    comp = composite_regions(table.n, cluster, cues["a"], cues["b"], cues["frac_a"], cues["frac_b"],
                             np.isin(st, (1, 7, 8)), cna, cnb, mc["min_overlap"])
    amb = amb | comp
    views = {}
    for k in np.nonzero(table.target & ~amb)[0]:
        views.setdefault(int(cluster[k]), set()).add(int(table.view[k]))
    return {"cluster": cluster, "ambiguous": amb, "composite": comp, "edges": cues, "n_clusters": len(roots),
            "cluster_voting_views": {c: sorted(v) for c, v in views.items()}, "transitive_violations": len(viol)}


# ------------------------------------------------------------------ voting

def vote(table, Z, VIS, cluster, ambiguous, mc):
    """Per-Gaussian vote statistics (see module doc) -> dict of [N] arrays.

    winner: best cluster or -1; share / margin over the informative mass; informative_fraction;
    support_views of the winner; nonfruit and unknown mass; cluster_mass (all clusters); second (runner-up
    cluster or -1), top1 / top2 cluster masses; omega_total = sum_v omega_v over the supporting views and
    mass_total = cluster + nonfruit + unknown mass (equal up to the region-fraction clip: every view distributes
    its omega over regions and unassigned pixels; vote_mass_check reports the deviation).
    mcm.visibility_aware_voting: a non-fruit observation with omega < vote_min_omega (weak contribution: mostly
    occluded or grazing) adds UNKNOWN instead of non-fruit mass (no evidence is not negative evidence); reliable
    non-fruit observations stay negative. Off: the baseline operator.
    Streams view by view (table rows are in view order): no [V, N] array.
    """
    vc = as_contributions(Z, VIS)
    N, V = table.N, vc.V
    if len(table.view) > 1 and np.any(np.diff(table.view) < 0):
        raise ValueError("vote: region table rows must be ordered by view")
    fmin = mc["signature_min_fraction"]
    vis_aware, wmin = bool(mc.get("visibility_aware_voting", False)), float(mc.get("vote_min_omega", 0.25))
    nonfruit = np.zeros(N)
    unknown = np.zeros(N)
    omega_total = np.zeros(N)
    keys, vals, vkeys = [], [], []
    C = int(cluster.max()) + 1 if (cluster >= 0).any() else 1
    starts = np.searchsorted(table.view, np.arange(V + 1))
    assigned = np.zeros(N)                     # one view's sum of region fractions (reset after the view)
    U = np.zeros(N)                            # sum_v omega_v * unassigned fraction_v (unassigned pixels)
    for v in range(V):
        rows = range(int(starts[v]), int(starts[v + 1]))
        for g in rows:
            ids, f = _row(table.F, g)
            # the region table's CSR indices are int32 when they fit; the (Gaussian, cluster, view) keys below
            # reach N * C * V (tree01: 3.1 M x 11 k x 344 ~ 1e13) and silently wrap in int32 arithmetic
            ids = ids.astype(np.int64)
            assigned[ids] += f
            om = vc.omega_at(v, ids)
            w = om * f
            if table.target[g] and not ambiguous[g]:
                k = int(cluster[g])
                keys.append(ids * C + k)
                vals.append(w)
                sup = (f >= fmin) & vc.vis_at(v, ids)
                vkeys.append((ids[sup] * C + k) * V + v)
            elif table.cls[g] >= 0 and not table.target[g]:
                if vis_aware:
                    weak = om < wmin
                    np.add.at(nonfruit, ids[~weak], w[~weak])
                    np.add.at(unknown, ids[weak], w[weak])
                else:
                    np.add.at(nonfruit, ids, w)
            else:
                np.add.at(unknown, ids, w)
        zi, zv = vc.view(v)
        zi = np.asarray(zi)
        om = zv / vc.zmax[zi]                  # zmax > 0 on the support
        U[zi] += om * np.clip(1.0 - assigned[zi], 0.0, 1.0)
        omega_total[zi] += om
        for g in rows:
            assigned[_row(table.F, g)[0]] = 0.0
    unknown += U
    winner = np.full(N, -1, np.int64)
    second_c = np.full(N, -1, np.int64)
    top1, top2 = np.zeros(N), np.zeros(N)
    cmass = np.zeros(N)
    sviews = np.zeros(N, np.int64)
    if keys:
        kk, vv = np.concatenate(keys), np.concatenate(vals)
        uk, inv = np.unique(kk, return_inverse=True)
        s = np.bincount(inv, weights=vv)
        gi, ci = uk // C, uk % C
        np.add.at(cmass, gi, s)
        order = np.lexsort((ci, -s, gi))            # per Gaussian: score descending, then smaller cluster id
        gi_o, ci_o, s_o = gi[order], ci[order], s[order]
        first = np.r_[True, gi_o[1:] != gi_o[:-1]]
        winner[gi_o[first]] = ci_o[first]
        top1[gi_o[first]] = s_o[first]
        second = np.r_[False, (gi_o[1:] == gi_o[:-1]) & first[:-1]]
        top2[gi_o[second]] = s_o[second]
        second_c[gi_o[second]] = ci_o[second]
        vk = np.unique(np.concatenate(vkeys)) if vkeys else np.zeros(0, np.int64)
        gc = vk // V
        uk2, cnt = np.unique(gc, return_counts=True)
        has = winner >= 0
        wk = np.where(has, np.arange(N) * C + np.maximum(winner, 0), -1)
        pos = np.searchsorted(uk2, wk)
        ok = has & (pos < len(uk2)) & (uk2[np.minimum(pos, len(uk2) - 1)] == wk)
        sviews[ok] = cnt[pos[ok]]
    informative = cmass + nonfruit
    runner = np.maximum(top2, nonfruit)
    with np.errstate(invalid="ignore", divide="ignore"):
        share = np.where(informative > 0, top1 / informative, 0.0)
        margin = np.where(informative > 0, (top1 - runner) / informative, 0.0)
        inf_frac = np.where(informative + unknown > 0, informative / (informative + unknown), 0.0)
    return {"winner": winner, "share": share, "margin": margin, "informative_fraction": inf_frac,
            "support_views": sviews, "nonfruit": nonfruit, "unknown": unknown, "cluster_mass": cmass,
            "second": second_c, "top1": top1, "top2": top2, "omega_total": omega_total,
            "mass_total": cmass + nonfruit + unknown}


def vote_mass_check(votes):
    """Mass conservation of the votes: relative |mass_total - omega_total| over supported Gaussians (dict)."""
    ot, mt = votes["omega_total"], votes["mass_total"]
    sup = ot > 0
    err = np.abs(mt[sup] - ot[sup]) / ot[sup] if sup.any() else np.zeros(0)
    return {"supported_gaussians": int(sup.sum()), "max_rel_error": float(err.max()) if err.size else 0.0,
            "p99_rel_error": float(np.percentile(err, 99)) if err.size else 0.0,
            "note": "every view distributes omega over regions (f clipped at 1) and unassigned pixels"}


def decide(votes, sem_class, sem_status, valid, p_target, cluster_voting_views, mc, sc):
    """Final per-Gaussian assignment -> (instance [N], semantic class [N], unresolved reason [N], origin [N], info).

    Compact instance ids follow the candidate cluster id order; info maps them back.
    """
    N = len(sem_class)
    w = votes["winner"]
    known_target = sem_class == 1
    promote = np.zeros(N, bool)
    if mc["refine_ambiguous"]:
        promote = valid & (sem_class < 0) & np.isin(sem_status, (2, 3)) & \
            (np.nan_to_num(p_target, nan=0.0) >= sc["roi_min_target_prob"])
    eligible_sem = known_target | promote
    ok_views = votes["support_views"] >= mc["min_vote_views"]
    ok_inf = votes["informative_fraction"] >= mc["min_vote_informative"]
    ok_vote = (votes["share"] >= mc["min_vote_share"]) & (votes["margin"] >= mc["min_vote_margin"])
    acc = (w >= 0) & ok_views & ok_inf & ok_vote & eligible_sem
    reason = np.zeros(N, np.int8)
    reason[eligible_sem & (w < 0)] = UNRESOLVED_NO_VOTE
    reason[eligible_sem & (w >= 0) & ~(ok_views & ok_inf)] = 1
    reason[eligible_sem & (w >= 0) & ok_views & ok_inf & ~ok_vote] = 3
    # objects: enough accepted Gaussians and enough voting views, else rejected (unresolved)
    raw = np.where(acc, w, -1)
    ids, cnt = np.unique(raw[raw >= 0], return_counts=True)
    keep, rejected = [], {}
    for k, c in zip(ids, cnt):
        nv = len(cluster_voting_views.get(int(k), []))
        if c >= sc["min_object_gaussians"] and nv >= mc["min_vote_views"]:
            keep.append(int(k))
        else:
            rejected[int(k)] = {"accepted_gaussians": int(c), "voting_views": nv}
    rej = acc & ~np.isin(raw, keep)
    reason[rej] = UNRESOLVED_REJECTED_OBJECT
    acc &= ~rej
    compact = {k: i for i, k in enumerate(sorted(keep))}
    inst = np.full(N, -1, np.int64)
    inst[acc] = [compact[int(k)] for k in raw[acc]]
    origin = np.zeros(N, np.int8)
    origin[acc & known_target] = 1
    origin[acc & ~known_target] = 2
    cls = np.where(acc, 1, sem_class).astype(np.int64)
    info = {"object_to_cluster": {int(i): int(k) for k, i in compact.items()}, "rejected_clusters": rejected,
            "accepted_gaussians": int(acc.sum()), "promoted_gaussians": int((origin == 2).sum()),
            "confident_nonfruit_vetoed": int(((w >= 0) & (sem_class >= 0) & (sem_class != 1)).sum())}
    return inst, cls, reason, origin, info


# ------------------------------------------------------------------ renderer-facing orchestration

def _gpu_transpose(cam, gaussians, pipe):
    """transpose callable of one camera on the frozen renderer (autograd on a disposable field only)."""
    import torch
    from fruit3dgspp.features.lifting import transpose_render

    def f(T):
        t = torch.from_numpy(np.ascontiguousarray(T, dtype=np.float32)).cuda()
        return transpose_render(cam, gaussians, pipe, t).double().cpu().numpy()
    return f


def _view_evidence(cam, gaussians, pipe, out, space, Pf, known, mc, scorer=None):
    """ViewEvidence of one camera: rendered four-class mass, cached tokens, LoG edges, rendered depth; with a
    scorer (mcm.proposal_score_mode direct_and_rendered) also the log class probabilities of the view's own
    tokens (direct 2D evidence, the semantic field's text scorer)."""
    import torch
    from fruit3dgspp.features.grid import pixel_token_index
    from fruit3dgspp.features.mcm_regions import ViewEvidence, normalize_depth
    from fruit3dgspp.geometry.surface_graph import rendered_depth
    from fruit3dgspp.io import read_feature_map
    from fruit3dgspp.third_party.mcm import merge as MM
    from fruit3dgspp.visualization import render_channels
    mg = mc["merge"]
    V, K, U = render_channels(cam, gaussians, pipe, Pf, known, min_known=1e-12)
    num = np.nan_to_num(V) * K[None]
    H, W = K.shape
    fmap, _ = read_feature_map(out, space, cam.image_name)
    g = fmap.grid
    if abs(W / float(H) - g.orig_w / float(g.orig_h)) > 0.01 * (g.orig_w / float(g.orig_h)):
        raise ValueError("render and cached feature image of {} have different aspect ratios".format(cam.image_name))
    tok = pixel_token_index(g, H, W)
    F_tok = np.asarray(fmap.features, np.float32).reshape(-1, fmap.features.shape[-1])
    F_tok = F_tok / np.maximum(np.linalg.norm(F_tok, axis=1, keepdims=True), 1e-12)
    tvalid = np.asarray(fmap.valid).reshape(-1)
    tok = np.where((tok >= 0) & tvalid[np.maximum(tok, 0)], tok, -1)
    with torch.no_grad():
        D, A = rendered_depth(cam, gaussians, pipe)
        rgb = (cam.original_image.detach().clamp(0, 1).permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8)
    depth, dinfo = normalize_depth(D.cpu().numpy(), A.cpu().numpy(), mc["depth_min_alpha"])
    grad = MM.depth_gradients(depth, mg["depth_gradient_sigma"]) if depth is not None else None
    edge = MM.LoGEdgeDetector(mg["log_sigma"], mg["laplacian_ksize"]).compute(rgb)
    logp_tok = None
    if scorer is not None:
        Pt = np.full((len(F_tok), 4), np.nan)
        Pt[tvalid] = scorer.all(F_tok[tvalid])[4]
        logp_tok = np.log(np.maximum(Pt, 1e-12))
    return ViewEvidence(num, K, U, tok, F_tok, edge, depth, grad, logp_tok, mc.get("direct_token_half", 4.0)), \
        rgb, dinfo


def region_fruit_map(out, srec, man, image_name, masks, kept, n_proposals, H, W):
    """[H, W] float32 2D fruit decisions of one view from a region-fruit semantic field (1 / 0, -1 undecided).

    The decisions are the region-fruit stage's, per proposal of the SAME proposal cache (refused otherwise),
    painted smallest-wins on the render-grid masks (`kept` maps them to the proposal order).
    """
    from fruit3dgspp.object_extraction import semantic_dir
    from fruit3dgspp.reasoning.region_fruit import paint_regions
    rf = srec.get("region_fruit")
    if not rf:
        raise ValueError("mcm.proposal_score_mode region_fruit needs a region-fruit semantic field (region-fruit "
                         "stage), {} is not one".format(srec.get("semantic_id")))
    if rf["region_id"] != man["region_id"]:
        raise ValueError("semantic field {} was made from proposals {}, not {}".format(
            srec["semantic_id"], rf["region_id"], man["region_id"]))
    with np.load(os.path.join(semantic_dir(out, srec["semantic_id"]), "region_decisions.npz")) as z:
        names = [str(n) for n in z["view_names"]]
        dec = z["fruit"][z["view"] == names.index(image_name)]
    if len(dec) != n_proposals:
        raise ValueError("view {}: {} proposals but {} region-fruit decisions".format(image_name, n_proposals,
                                                                                      len(dec)))
    return paint_regions(masks, dec[np.asarray(kept, np.int64)].astype(np.float32), H, W, fill=-1.0)


def view_regions(cam, rdir, man, gaussians, pipe, out, srec, Pf, known, cfg, scorer=None):
    """Stage B of one feature view: verified proposals -> render-grid masks -> evidence -> local regions.

    The same function serves object-extract (backend mcm) and the visual debugger (debug-field), so a debug
    panel is the extraction's own computation, not a re-implementation.
    Returns dict masks0 (count), info, proposal / render sizes, masks (render grid), kept, quality, res
    (build_view_regions), ev, rgb, depth info, file record.
    """
    from fruit3dgspp.features import mcm_regions as MR
    mc, sf = cfg["mcm"], cfg["semantic_field"]
    masks0, info, (H0, W0), frec = MR.read_view_proposals(rdir, man, cam.image_name)
    H, W = int(cam.image_height), int(cam.image_width)
    masks, kept = MR.map_masks_nearest(masks0, H0, W0, H, W)
    quality = (info["predicted_iou"].astype(np.float64) * info["stability_score"])[kept]
    ev, rgb, dinfo = _view_evidence(cam, gaussians, pipe, out, srec["space_id"], Pf, known, mc, scorer)
    if mc["proposal_score_mode"] == "region_fruit":
        ev.fruit_map = region_fruit_map(out, srec, man, cam.image_name, masks, kept, len(masks0), H, W)
    min_area = max(1, int(round(mc["min_area_px"] * (H * W) / float(H0 * W0))))
    res = MR.build_view_regions(masks, quality, ev, mc, sf["min_margin"], min_area)
    return {"n_proposals": len(masks0), "info": info, "proposal_size": (H0, W0), "render_size": (H, W),
            "masks": masks, "kept": kept, "quality": quality, "res": res, "ev": ev, "rgb": rgb, "depth": dinfo,
            "file": frec}


# per-view record entries that hold panel images (kept for the --debug panel views only, never checkpointed)
_PANEL_KEYS = ("label", "raw_masks", "rgb", "class_mass", "known")


def _view_record(cam, rdir, man, gaussians, pipe, out, srec, Pf, known, cfg, scorer, ht, contribution, panel):
    """Stages B + C of one feature view -> (view record, proposal file record, contribution support).

    view record: name, sparse signature block (region_block), classes, descriptors, purity, region records,
    report, and the _PANEL_KEYS images when `panel` (None otherwise). Support: (ids, float32 z, observed ids
    or None) as ViewContributions.add_support takes it (== add_view(z, vis)). ht: [N] graph spacing on the GPU
    (front visibility when observability is not `contribution`).
    """
    import torch
    from fruit3dgspp.features import mcm_regions as MR
    from fruit3dgspp.geometry.surface_graph import front_visibility
    mc = cfg["mcm"]
    t0 = time.time()
    vr = view_regions(cam, rdir, man, gaussians, pipe, out, srec, Pf, known, cfg, scorer)
    masks, res, ev, rgb, dinfo = vr["masks"], vr["res"], vr["ev"], vr["rgb"], vr["depth"]
    masks0_n, (H0, W0), (H, W) = vr["n_proposals"], vr["proposal_size"], vr["render_size"]
    t1 = time.time()
    z, _, sigs, mstats = view_signatures(_gpu_transpose(cam, gaussians, pipe), res["label"],
                                         len(res["regions"]), mc["signature_chunk"])
    vids = None
    if not contribution:
        with torch.no_grad():
            vis = front_visibility(cam, gaussians, pipe, ht, float(cfg["graph"]["depth_tol"]),
                                   float(cfg["graph"]["acc_min"]))[0].cpu().numpy()
        vids = np.nonzero(np.asarray(vis, bool))[0]
    z32 = np.asarray(z, np.float32)
    ids = np.nonzero(z32 > 0)[0]
    regions = res["regions"]
    block = region_block(sigs, [r.cls for r in regions], z32.__getitem__)
    del sigs
    rec = {"name": cam.image_name, "block": block, "classes": [r.cls for r in regions],
           "descriptors": [r.stats["descriptor"] for r in regions],
           "purity": [r.stats["token_purity"] for r in regions],
           "records": [MR.region_record(r, k) for k, r in enumerate(regions)],
           "label": res["label"] if panel else None, "raw_masks": masks if panel else None,
           "rgb": rgb if panel else None, "class_mass": ev.num if panel else None,
           "known": ev.K if panel else None,
           "report": {"image_sha256": man["views"][cam.image_name]["image_sha256"], "proposals": masks0_n,
                      "proposals_on_render_grid": len(masks), "render_size": [H, W],
                      "proposal_size": [H0, W0], "proposal_classes": {
                          str(c): int((res["proposal_classes"] == c).sum()) for c in (-1, 0, 1, 2, 3)},
                      "arbitration": res["arbitration"], "merge": res["merge"], "depth": dinfo,
                      "mass": mstats, "seconds_regions": t1 - t0, "seconds_signatures": time.time() - t1}}
    return rec, vr["file"], (ids, z32[ids], vids)


# ------------------------------------------------------------------ resumable per-view stage

VIEW_CHECKPOINT_VERSION = "1"


def view_checkpoint_dir(out, oid):
    """<out>/objects/.<oid>.views: finished per-view results of an mcm extraction (removed when it succeeds)."""
    return os.path.join(out, "objects", "." + oid + ".views")


def _view_file(path, v):
    return os.path.join(path, "view_{:05d}.pkl".format(v))


def open_view_checkpoint(path, key, names, N, log=print):
    """Prepare the per-view checkpoint folder of one extraction -> number of views it already holds.

    Args: path (view_checkpoint_dir); key: the extraction's input digest (every setting that defines the
    artifact, the proposal cache digest and MCM_VERSION included); names: camera order; N: Gaussians.
    A folder written for other inputs (other digest, version, cameras or N) is discarded and rebuilt; a
    non-empty folder without checkpoint.json is refused (not written by this function).
    """
    import shutil
    from fruit3dgspp.io import read_json, write_json
    meta = {"version": VIEW_CHECKPOINT_VERSION, "mcm_version": MCM_VERSION, "input_digest": key,
            "camera_order": list(names), "n_gaussians": int(N)}
    mp = os.path.join(path, "checkpoint.json")
    if os.path.isdir(path):
        if not os.path.isfile(mp):
            if os.listdir(path):
                raise ValueError("{} exists but is not a view checkpoint (no checkpoint.json)".format(path))
        elif read_json(mp) != meta:
            log("[object-extract mcm] view checkpoint {} was written for other inputs: discarded".format(path))
            shutil.rmtree(path)
    os.makedirs(path, exist_ok=True)
    if not os.path.isfile(mp):
        write_json(mp, meta)
    return sum(1 for f in os.listdir(path) if f.startswith("view_") and f.endswith(".pkl"))


def save_view_checkpoint(path, v, payload):
    """Write view v's finished results atomically (a killed run never leaves a partial view file)."""
    import pickle
    p = _view_file(path, v)
    with open(p + ".tmp", "wb") as fh:
        pickle.dump(payload, fh, protocol=4)
    os.replace(p + ".tmp", p)


def load_view_checkpoint(path, v, name, image_sha256):
    """View v's stored results, or None when the view was not finished; refuses another image / image bytes."""
    import pickle
    p = _view_file(path, v)
    if not os.path.isfile(p):
        return None
    with open(p, "rb") as fh:
        d = pickle.load(fh)
    if d.get("image_name") != name or d.get("image_sha256") != image_sha256:
        raise ValueError("view checkpoint {} holds {} (sha256 {}), expected {} (sha256 {})".format(
            p, d.get("image_name"), d.get("image_sha256"), name, image_sha256))
    return d


def remove_view_checkpoint(path, log=print):
    """Delete a finished extraction's view checkpoint folder (its results are in the artifact)."""
    import shutil
    if os.path.isdir(path):
        shutil.rmtree(path)
        log("[object-extract mcm] view checkpoint removed: {}".format(path))


def extract_mcm_instances(dataset, out, cfg, srec, sem, cams, gaussians, pipe, node_h, log=print, graph_edges=None,
                          checkpoint=None):
    """object_segmentation.backend mcm: proposals -> local regions -> signatures -> association -> votes.

    Args:
        srec / sem: semantic.json record and semantic_field.npz arrays; cams: the feature cameras;
        node_h: [N] surface-graph spacing (front visibility tolerance); graph_edges: (i, j, boundary status) of
        the stored graph (needed by association_mode relation_evidence and mcm.instance_affinity);
        checkpoint: (folder, input digest) to make the per-view stage resumable, or None. Every finished view
        (records, sparse signature block, contribution support) is saved; a rerun with the same digest loads the
        saved views instead of rendering them again. Panel views (the first mcm.export_views views, --debug)
        are always recomputed: their images are not checkpointed.

    Returns dict: instance [N], semantic_class [N], reason [N], origin [N], votes, association, per-view
    records / label images / panel inputs, info and the generated files read (path, sha256, origin).
    """
    from fruit3dgspp.config import debug_count
    import shutil
    import tempfile
    import torch
    from fruit3dgspp.features import mcm_regions as MR
    from fruit3dgspp.progress import memory_note, phase, progress
    mc, sc = cfg["mcm"], cfg["object_segmentation"]
    if not mc["region_id"]:
        raise ValueError("object-extract --backend mcm needs mcm.region_id (run propose-regions first)")
    t_all = time.time()
    rdir, man = MR.load_regions(out, mc["region_id"])
    MR.check_regions(man, srec, [c.image_name for c in cams], dataset)
    scorer = None
    if mc["proposal_score_mode"] == "direct_and_rendered":
        from fruit3dgspp.object_extraction import scorer_from_record
        scorer = scorer_from_record(out, cfg, srec)
        log("[object-extract mcm] region classes: direct token evidence + rendered field (confidence-weighted "
            "log pool)")
    needs_graph = mc["association_mode"] == "relation_evidence" or mc["instance_affinity"]
    if needs_graph and graph_edges is None:
        raise ValueError("mcm association_mode relation_evidence / instance_affinity need the stored graph edges")
    N = len(sem["class"])
    Pf = sem["p_final"].astype(np.float32)
    known = (sem["valid"].astype(bool) & (sem["status"] == 0)).astype(np.float32)
    ht = torch.from_numpy(np.nan_to_num(node_h, nan=0.0)).float().cuda()
    # per-view contributions are kept sparse and spilled to a scratch folder inside the run (no [V, N]
    # arrays: 344 views x 3 M Gaussians would be 4.3 GB per float32 array, 8.7 GB per float64 temporary)
    spill = tempfile.mkdtemp(prefix=".mcm_contributions_", dir=out)
    try:
        contribution = mc["observability"] == "contribution"
        vc = ViewContributions(N, fmin=mc["signature_min_fraction"] if contribution else None, spill_dir=spill)
        views, files = [], []
        totals = {"regions": 0, "target": 0, "proposals": 0}
        log("[object-extract mcm] {} views, {} Gaussians, observability {}; per-view details in the log file".format(
            len(cams), N, mc["observability"]))
        n_panel = debug_count(cfg, mc["export_views"])     # views whose panel images are kept (--debug only)
        ck_dir, ck_key = checkpoint if checkpoint is not None else (None, None)
        if ck_dir is not None:
            n_saved = open_view_checkpoint(ck_dir, ck_key, [c.image_name for c in cams], N, log)
            log("[object-extract mcm] view checkpoint {}: {} of {} views already finished{}".format(
                ck_dir, n_saved, len(cams), " (resuming)" if n_saved else ""))
        resumed = 0
        bar = progress(cams, "[object-extract mcm] proposals -> regions -> signatures", unit="view")
        for v, cam in enumerate(bar):
            t0 = time.time()
            sha = man["views"][cam.image_name]["image_sha256"]
            saved = load_view_checkpoint(ck_dir, v, cam.image_name, sha) \
                if ck_dir is not None and v >= n_panel else None
            if saved is not None:
                rec, frec, sup = saved["view"], saved["file"], saved["support"]
                resumed += 1
            else:
                rec, frec, sup = _view_record(cam, rdir, man, gaussians, pipe, out, srec, Pf, known, cfg, scorer,
                                              ht, contribution, v < n_panel)
                if ck_dir is not None:
                    keep = {k: (None if k in _PANEL_KEYS else x) for k, x in rec.items()}
                    save_view_checkpoint(ck_dir, v, {"image_name": cam.image_name, "image_sha256": sha,
                                                     "view": keep, "file": frec, "support": sup})
            vc.add_support(*sup)
            files.append(frec)
            views.append(rec)
            nt = sum(int(c) == 1 for c in rec["classes"])
            totals["regions"] += len(rec["classes"])
            totals["target"] += nt
            totals["proposals"] += rec["report"]["proposals"]
            msg = "{}: {} proposals -> {} regions ({} target), {} Gaussians contribute, {:.1f}s{}".format(
                cam.image_name, rec["report"]["proposals"], len(rec["classes"]), nt, len(sup[0]), time.time() - t0,
                " (from checkpoint)" if saved is not None else "")
            getattr(log, "file", log)("[object-extract mcm] " + msg)
            bar.set_postfix_str("last: {} regions ({} target) | total target regions {} | {}{}".format(
                len(rec["classes"]), nt, totals["target"], memory_note(),
                " | {} from checkpoint".format(resumed) if resumed else ""))
        if resumed:
            log("[object-extract mcm] {} of {} views loaded from the view checkpoint".format(resumed, len(cams)))
        log("[object-extract mcm] views done: {} proposals -> {} regions, {} confident target_fruit regions".format(
            totals["proposals"], totals["regions"], totals["target"]))
        for v, rec in enumerate(views):
            rec["report"]["observed_gaussians"] = vc.observed_count(v)
        t2 = time.time()
        with phase("[object-extract mcm] region table (sparse signatures)", log):
            table = RegionTable(views, N, vc)
            for rec in views:
                rec.pop("block", None)
        log("[object-extract mcm] region table: {} regions, {} target, {} signature entries".format(
            table.n, int(table.target.sum()), int(table.F.nnz)))
        boundary = None
        if graph_edges is not None and mc["association_mode"] == "relation_evidence":
            boundary = {"i": graph_edges[0], "j": graph_edges[1], "status": graph_edges[2]}
        with phase("[object-extract mcm] cross-view association ({})".format(mc["association_mode"]), log):
            assoc = associate(table, vc, None, mc, log=log, boundary=boundary)
        st = assoc["edges"]["status"]
        log("[object-extract mcm] association: {} candidate clusters; edges {}; ambiguous regions {} (composite {})"
            .format(assoc["n_clusters"], {EDGE_STATUS[k]: int((st == k).sum()) for k in EDGE_STATUS if (st == k).any()},
                    int(assoc["ambiguous"].sum()), int(assoc["composite"].sum())))
        with phase("[object-extract mcm] per-Gaussian votes (streamed per view)", log):
            votes = vote(table, vc, None, assoc["cluster"], assoc["ambiguous"], mc)
        inst, cls, reason, origin, dinfo = decide(votes, sem["class"].astype(np.int64), sem["status"],
                                                  sem["valid"].astype(bool), sem["p_final"][:, 1],
                                                  assoc["cluster_voting_views"], mc, sc)
        mass = vote_mass_check(votes)
        inst_ev = None
        if mc["instance_affinity"]:
            from fruit3dgspp.reasoning import instance_affinity as IA
            with phase("[object-extract mcm] instance co-membership evidence on graph edges", log):
                gi_, gj_, _ = graph_edges
                e_band = IA.band_edges(gi_, gj_, sem["class"], sem["valid"], sem["p_final"][:, 1])
                D = IA.verified_different(max(assoc["n_clusters"], 1), assoc["edges"]["a"], assoc["edges"]["b"],
                                          assoc["edges"]["status"], assoc["cluster"])
                inst_ev = IA.comembership_evidence(table, vc, assoc["cluster"], assoc["ambiguous"],
                                                   dinfo["object_to_cluster"].values(), D, gi_, gj_, e_band, log)
                a_i, r_i, h_i = IA.affinity_from_evidence(
                    inst_ev["same_mass"], inst_ev["diff_mass"], inst_ev["evidence_views"], inst_ev["neg_views"],
                    mc["instance_alpha"], mc["instance_reliability_half"], mc["instance_hard_min_mass"],
                    mc["instance_hard_min_views"], mc["instance_hard_max_affinity"])
                inst_ev.update(affinity=a_i, reliability=r_i, hard_instance_boundary=h_i, n_graph_edges=len(gi_))
        log("[object-extract mcm] decision: {} objects, {} accepted Gaussians, rejected clusters {}; unresolved {}"
            .format(len(dinfo["object_to_cluster"]), dinfo["accepted_gaussians"], len(dinfo["rejected_clusters"]),
                    {UNRESOLVED_REASONS[k]: int((reason == k).sum()) for k in UNRESOLVED_REASONS
                     if k and (reason == k).any()}))
        info = {"mcm_version": MCM_VERSION, "region_id": mc["region_id"], "region_digest": man["input_digest"],
                "status": "OK" if table.target.any() else "NO_SUPPORTED_TARGET_REGIONS",
                "regions_total": int(table.n), "target_regions": int(table.target.sum()),
                "ambiguous_regions": int(assoc["ambiguous"].sum()), "candidate_clusters": assoc["n_clusters"],
                "edges_by_status": {EDGE_STATUS[k]: int((assoc["edges"]["status"] == k).sum()) for k in EDGE_STATUS},
                "unknown_pairs_without_shared_support": assoc["edges"]["unknown_pairs_without_shared_support"],
                "cannot_links_between_components": assoc["edges"]["cannot_links_between_components"],
                "transitive_violations": assoc["transitive_violations"], "decision": dinfo,
                "association_mode": mc["association_mode"], "proposal_score_mode": mc["proposal_score_mode"],
                "visibility_aware_voting": bool(mc["visibility_aware_voting"]), "vote_mass_check": mass,
                "instance_affinity": None if inst_ev is None else {
                    "band_edges": int(len(inst_ev["edge_index"])),
                    "edges_with_same_evidence": int((inst_ev["pos_views"] > 0).sum()),
                    "edges_with_different_evidence": int((inst_ev["neg_views"] > 0).sum()),
                    "hard_instance_boundaries": int(inst_ev["hard_instance_boundary"].sum())},
                "seconds_views": t2 - t_all, "seconds_association_voting": time.time() - t2,
                "note": "proposal-assisted (SAM regions on RGB), annotation-free; not a pure mask-free result"}
        if not table.target.any():
            log("[object-extract mcm] no confident target_fruit region in any view: 0 objects (no fallback)")
        return {"instance": inst, "semantic_class": cls, "reason": reason, "origin": origin, "votes": votes,
                "association": assoc, "table": table, "views": views, "info": info, "files": files,
                "instance_evidence": inst_ev}
    finally:
        shutil.rmtree(spill, ignore_errors=True)


def write_mcm_diagnostics(odir, res, sem_class, colors, n_views):
    """Additive diagnostics under <odir>/mcm: regions_global.json, association_edges.npz, votes.npz, views/."""
    from fruit3dgspp.io import write_json
    d = os.path.join(odir, "mcm")
    os.makedirs(d, exist_ok=True)
    table, assoc, inst = res["table"], res["association"], res["instance"]
    to_obj = {c: o for o, c in res["info"]["decision"]["object_to_cluster"].items()}
    out_views, g = [], 0
    for vd in res["views"]:
        regs = []
        for rec in vd["records"]:
            c = int(assoc["cluster"][g])
            regs.append(dict(rec, global_region=g, candidate_cluster=c if c >= 0 else None,
                             object_id=to_obj.get(c), ambiguous_association=bool(assoc["ambiguous"][g]),
                             composite_association=bool(assoc["composite"][g])))
            g += 1
        out_views.append({"view": vd["name"], "report": vd["report"], "regions": regs})
    clusters = {}
    for k in range(table.n):
        c = int(assoc["cluster"][k])
        if c >= 0:
            clusters.setdefault(c, []).append([res["views"][int(table.view[k])]["name"], int(table.local[k])])
    rej = res["info"]["decision"]["rejected_clusters"]
    write_json(os.path.join(d, "regions_global.json"), {
        "info": res["info"], "views": out_views,
        "clusters": {str(c): {"members": m, "voting_views": assoc["cluster_voting_views"].get(c, []),
                              "object_id": to_obj.get(c), "rejected": rej.get(c),
                              "status": "object" if c in to_obj else ("rejected" if c in rej else
                                                                      "no accepted Gaussians")}
                     for c, m in sorted(clusters.items())},
        "edge_status_codes": EDGE_STATUS, "origin_codes": ORIGIN,
        "note": "association edges are cross-view only; merges inside a view come from the local MCM merge "
                "(regions[].sources), cross-view joins from shared rendered geometry; the 3D render consistency "
                "is not independent corroboration of the 2D proposals"})
    e = assoc["edges"]
    np.savez(os.path.join(d, "association_edges.npz"), **{k: v for k, v in e.items() if isinstance(v, np.ndarray)},
             view_a=table.view[e["a"]].astype(np.int32), view_b=table.view[e["b"]].astype(np.int32),
             local_a=table.local[e["a"]].astype(np.int32), local_b=table.local[e["b"]].astype(np.int32))
    vt = res["votes"]
    np.savez_compressed(os.path.join(d, "votes.npz"), instance_id=inst.astype(np.int32),
                        original_class=sem_class.astype(np.int8), final_class=res["semantic_class"].astype(np.int8),
                        origin=res["origin"], unresolved_reason=res["reason"],
                        **{k: v.astype(np.float32 if v.dtype.kind == "f" else np.int32) for k, v in vt.items()})
    ie = res.get("instance_evidence")
    if ie is not None:
        np.savez_compressed(os.path.join(d, "instance_affinity.npz"),
                            **{k: np.asarray(v) for k, v in ie.items()},
                            note=np.array("per stored-graph edge (edge_index into graph/surface_graph.npz order) "
                                          "co-membership evidence; reasoning.instance_affinity"))
    if n_views > 0:
        _write_panels(os.path.join(d, "views"), res, colors, to_obj, n_views)
    return d


def _outline(label):
    """[H, W] bool: pixels whose 4-neighbour label differs (region boundaries)."""
    b = np.zeros(label.shape, bool)
    b[:, 1:] |= label[:, 1:] != label[:, :-1]
    b[1:, :] |= label[1:, :] != label[:-1, :]
    return b


def _write_panels(d, res, colors, to_obj, n_views):
    """Per-view 2 x 3 panel: RGB | SAM proposals | merged regions | 4-class render | region classes | objects."""
    from PIL import Image
    from scipy import ndimage
    from fruit3dgspp import visualization as Vz
    os.makedirs(d, exist_ok=True)
    pal = Vz.label_colors(4096)
    cc = np.array([colors[n] for n in ("background", "target_fruit", "leaf", "wood")], np.uint8)
    unk = np.array(colors["unknown"], np.uint8)
    assoc, g0 = res["association"], 0
    for vd in res["views"][:n_views]:
        rgb, lab = vd["rgb"], vd["label"]
        H, W = lab.shape
        dim = (rgb * 0.5).astype(np.uint8)
        p_sam = dim.copy()
        for m in vd["raw_masks"]:
            sl = m.slices()
            edge = m.crop & ~ndimage.binary_erosion(m.crop)
            p_sam[sl][edge] = 255
        p_reg = rgb.copy()
        p_reg[_outline(lab)] = [255, 255, 0]
        K = vd["known"]
        cm = vd["class_mass"]
        arg = np.argmax(cm, 0)
        p_cls = np.where((K >= 0.05)[..., None], cc[arg], unk[None, None]).astype(np.uint8)
        p_cls[K < 1e-3] = 0
        p_rc = dim.copy()
        p_obj = dim.copy()
        nreg = len(vd["records"])
        for k in range(nreg):
            sel = lab == k
            c = vd["records"][k]["class"]
            p_rc[sel] = cc[c] if c >= 0 else unk
            gk = g0 + k
            cl = int(assoc["cluster"][gk])
            if assoc["ambiguous"][gk]:
                p_obj[sel] = unk
            elif cl in to_obj:
                p_obj[sel] = pal[to_obj[cl] % 4096]
            elif cl >= 0:
                p_obj[sel] = (0.5 * dim[sel] + 0.5 * np.array([200, 200, 200])).astype(np.uint8)
        g0 += nreg
        p_obj[_outline(lab)] = 0
        caps = ["RGB", "SAM proposals ({})".format(len(vd["raw_masks"])), "regions after arbitration + merge",
                "4-class render (magenta: unknown)", "region classes (magenta: not confident)",
                "objects by global id (magenta: ambiguous, grey: unaccepted)"]
        tiles = [Vz.caption(t, c) for t, c in zip((rgb, p_sam, p_reg, p_cls, p_rc, p_obj), caps)]
        grid = np.concatenate([np.concatenate(tiles[:3], 1), np.concatenate(tiles[3:], 1)], 0)
        Image.fromarray(grid).save(os.path.join(d, os.path.splitext(vd["name"])[0] + ".png"))
    # remaining views still advance the global region index only (nothing to draw)
