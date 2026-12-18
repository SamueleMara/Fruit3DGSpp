"""Class-agnostic boundary graph for physical object extraction (Phase IV).

Starts from the query-independent surface graph (geometry.surface_graph:
adaptive mutual kNN on supported Gaussians, edges capped at
radius_relative * sqrt(h_i h_j) of the local spacing h, PCA normals with an
explicit reliability flag, per-edge x / rgb / plane / normal cues, and, when
built by `build-graph`, the multi-view free-space / continuity evidence of the
rendered 3DGS depth and the DINO cue v). Added here:

  m   covariance-aware separation with capped covariances
          d_M^2 = dmu^T (S~_i + S~_j + eps^2 I)^-1 dmu,
      S~ = R diag(clip(l, (min_rel h)^2, (max_rel h)^2)) R^T: every principal
      variance is clamped to the local spacing scale, so one large elongated
      primitive cannot make a long gap look short (no artificial bridge),
      and a degenerate flat Gaussian cannot make a tiny step look infinite.
      Solved per edge as a stable 3x3 SPD system (chunked, no N x N).
  k   concavity of oriented normals (reasoning.instance_graph.concavity):
      negative across the crease where two convex bodies touch; missing where
      a normal is unreliable (missing cue, never negative evidence).

Affinity (positive same-surface continuity; used by connected components and
as Potts weights):
      w_ij = exp(- sum_c lambda_c z_c),   z_c = cue_c / median(cue_c over valid edges)
over the available cues (m, v, rgb, plane, k: max(0, -kappa)); a missing cue
contributes 0. The median scale is label-free and scene-adaptive.

Boundary status (independent separation cues per edge):
      free  observed free space between the endpoints in >= min_free_views views
      v     DINO dissimilarity strictly above its q_boundary quantile
      k     concave crease kappa <= -kappa_boundary (reliable normals)
      m     covariance-aware gap d_M >= m_boundary
      ref   (optional, registered one-shot reference) both endpoints front-visible
            in the reference view on pixels with disjoint label sets
  HARD (2) needs >= min_hard_cues of these; WEAK (1) one; CONTINUOUS (0) none
  while some cue was available; NO_EVIDENCE (-1) none available. Colour /
  shadow (rgb) is never a separation cue on its own, and one isolated view is
  not a hard cut. Hard edges are removed from connectivity; they are never
  turned into negative capacities.
"""

import numpy as np

STATUS = {-1: "no_evidence", 0: "continuous", 1: "weak_boundary", 2: "hard_boundary"}


def capped_covariance(cov, h, min_rel, max_rel):
    """[N, 3, 3] covariances with principal variances clipped to [(min_rel h)^2, (max_rel h)^2]."""
    C = np.asarray(cov, dtype=np.float64)
    out = np.empty_like(C)
    h = np.nan_to_num(np.asarray(h, dtype=np.float64), nan=np.nanmedian(h))
    for s in range(0, len(C), 200000):
        w, v = np.linalg.eigh(C[s:s + 200000])
        hs = h[s:s + 200000, None]
        w = np.clip(w, (min_rel * hs) ** 2, (max_rel * hs) ** 2)
        out[s:s + 200000] = np.einsum("nij,nj,nkj->nik", v, w, v)
    return out


def mahalanobis_gap(means, cov_capped, i, j, h, eps_rel=1e-3, chunk=500000):
    """[E] d_M = sqrt(dmu^T (S~_i + S~_j + (eps_rel h_ij)^2 I)^-1 dmu) per edge."""
    P = np.asarray(means, dtype=np.float64)
    out = np.empty(len(i))
    eye = np.eye(3)
    for s in range(0, len(i), chunk):
        a, b = i[s:s + chunk], j[s:s + chunk]
        d = P[b] - P[a]
        hij = np.sqrt(np.nan_to_num(h[a]) * np.nan_to_num(h[b]))
        Sg = cov_capped[a] + cov_capped[b] + ((eps_rel * hij) ** 2)[:, None, None] * eye
        x = np.linalg.solve(Sg, d[:, :, None])[:, :, 0]
        out[s:s + chunk] = np.sqrt(np.maximum(np.einsum("ed,ed->e", d, x), 0.0))
    return out


def edge_cues(graph, means, cov, oriented_normals, normals_reliable, cfg):
    """Cue arrays of every graph edge (value, validity).

    Args:
        graph: surface graph dict (i, j, node_h, cues x / rgb / plane / normal,
            optionally v / v_valid and view evidence free / continuous / resolved).
        means, cov: [N, 3], [N, 3, 3] frozen geometry.
        oriented_normals, normals_reliable: [N, 3], [N] (instance_graph.orient_normals).
        cfg: object_graph config section.

    Returns:
        dict cue name -> (values [E] float64, valid [E] bool).
    """
    from fruit3dgspp.reasoning.instance_graph import concavity
    i, j, h = graph["i"], graph["j"], graph["node_h"]
    cues = {}
    capped = capped_covariance(cov, h, cfg["cov_min_rel"], cfg["cov_max_rel"])
    cues["m"] = (mahalanobis_gap(means, capped, i, j, h), np.ones(len(i), bool))
    if "v" in graph:
        cues["v"] = (np.asarray(graph["v"], np.float64), np.asarray(graph["v_valid"], bool))
    cues["rgb"] = (np.asarray(graph["rgb"], np.float64), np.ones(len(i), bool))
    pv = np.asarray(graph["plane_valid"], bool)
    cues["plane"] = (np.where(pv, np.nan_to_num(graph["plane"]), 0.0), pv)
    ok = normals_reliable[i] & normals_reliable[j]
    kap = np.zeros(len(i))
    if ok.any():
        kap[ok] = concavity(np.asarray(means, np.float64), oriented_normals, i[ok], j[ok])
    cues["k"] = (kap, ok)
    if "free" in graph:
        cues["free"] = (np.asarray(graph["free"], np.float64), np.asarray(graph["resolved"]) > 0)
    return cues


def edge_affinity(cues, cfg):
    """(w [E] in (0, 1], diagnostics) from robustly scaled cues (module docstring)."""
    E = len(next(iter(cues.values()))[0])
    expo = np.zeros(E)
    diag = {"scales": {}, "active_fraction": {}}
    for name, lam in cfg["affinity_weights"].items():
        if lam == 0 or name not in cues:
            continue
        val, ok = cues[name]
        x = np.maximum(-val, 0.0) if name == "k" else np.maximum(val, 0.0)
        if not ok.any():
            continue
        pos = x[ok][x[ok] > 0]
        scale = float(np.median(pos)) if pos.size else 1.0
        diag["scales"][name] = scale
        diag["active_fraction"][name] = float(ok.mean())
        expo += np.where(ok, lam * x / max(scale, 1e-12), 0.0)
    w = np.exp(-expo)
    if not np.all(np.isfinite(w)):
        raise FloatingPointError("non-finite object-graph affinity")
    diag["weight_quantiles"] = np.quantile(w, [0.0, 0.1, 0.5, 0.9, 1.0]).tolist() if E else []
    return w, diag


def boundary_evidence(cues, cfg, reference_cut=None):
    """(status [E] int8, per-cue boolean flags dict, thresholds dict).

    reference_cut: optional ([E] bool flag, [E] bool available) from the
    registered reference labels (reference_boundary_flags).
    """
    E = len(next(iter(cues.values()))[0])
    flags, avail, thr = {}, {}, {}
    if "free" in cues:
        val, ok = cues["free"]
        flags["free"] = ok & (val >= cfg["min_free_views"])
        avail["free"] = ok
        thr["free"] = cfg["min_free_views"]
    if "v" in cues:
        val, ok = cues["v"]
        t = float(np.quantile(val[ok], cfg["v_boundary_quantile"])) if ok.any() else np.inf
        # strictly above the quantile: with ties (e.g. a constant cue) nothing is flagged, never everything
        flags["v"], avail["v"], thr["v"] = ok & (val > t), ok, t
    val, ok = cues["k"]
    flags["k"], avail["k"], thr["k"] = ok & (val <= -cfg["kappa_boundary"]), ok, -cfg["kappa_boundary"]
    val, ok = cues["m"]
    flags["m"], avail["m"], thr["m"] = ok & (val >= cfg["m_boundary"]), ok, cfg["m_boundary"]
    if reference_cut is not None:
        flags["ref"], avail["ref"] = reference_cut
    n_cues = np.zeros(E, np.int64)
    n_avail = np.zeros(E, np.int64)
    for k in flags:
        n_cues += flags[k]
        n_avail += avail[k]
    status = np.where(n_cues >= cfg["min_hard_cues"], 2, np.where(n_cues >= 1, 1, np.where(n_avail > 0, 0, -1)))
    return status.astype(np.int8), flags, thr


def reference_boundary_flags(i, j, front, pixel_set, sets):
    """Edges whose endpoints are both front-visible in the reference view on disjoint label sets.

    Args:
        front: [N] bool front-visible in the reference camera.
        pixel_set: [N] int label-set index at each Gaussian's projected pixel (-1 void / outside).
        sets: list of class-id tuples.

    Returns:
        (flag [E] bool, available [E] bool).
    """
    a, b = pixel_set[i], pixel_set[j]
    avail = front[i] & front[j] & (a >= 0) & (b >= 0)
    S = [set(s) for s in sets]
    disjoint = np.zeros((len(S), len(S)), bool)
    for p in range(len(S)):
        for q in range(len(S)):
            disjoint[p, q] = not (S[p] & S[q])
    flag = np.zeros(len(i), bool)
    flag[avail] = disjoint[a[avail], b[avail]]
    return flag, avail


def components(n, i, j, nodes):
    """Connected components restricted to `nodes` ([n] bool): labels [n] (-1 outside), count."""
    import scipy.sparse as sp
    from scipy.sparse.csgraph import connected_components
    keep = nodes[i] & nodes[j]
    A = sp.coo_matrix((np.ones(int(keep.sum())), (i[keep], j[keep])), shape=(n, n))
    _, comp = connected_components(A, directed=False)
    lab = np.where(nodes, comp, -1)
    from fruit3dgspp.reasoning.instance import renumber
    lab = renumber(lab)
    return lab, int(lab.max() + 1) if (lab >= 0).any() else 0


def hop_dilate(n, i, j, seeds, hops):
    """[n] bool: nodes within `hops` graph hops of `seeds`."""
    cur = np.asarray(seeds, bool).copy()
    for _ in range(int(hops)):
        nxt = cur.copy()
        nxt[j[cur[i]]] = True
        nxt[i[cur[j]]] = True
        if nxt.sum() == cur.sum():
            break
        cur = nxt
    return cur
