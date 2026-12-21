"""Query-independent physical surface graph with per-edge cues (spec M3, 6.1).

Built from frozen geometry and frozen visual observations only; no text, no
masks, no fruit-specific prior.

Nodes: supported Gaussians (lifted visual field valid). For node i:
    h_i   local spacing: median distance to its `spacing_k` nearest other
          supported centres (floored; neighbors.local_spacing);
    n_i   unoriented PCA normal of its `k` neighbours (eigenvalues
          l1 >= l2 >= l3), with planarity (l2 - l3) / l1, surface variation
          l3 / (l1 + l2 + l3) and conditioning l3 / l2: the normal is reliable
          when l3 / l2 <= normal_max_ratio (one direction clearly flatter than
          the other two). Unlike a planarity threshold this keeps one-sided
          border neighbourhoods of a plane (l3 = 0, l2 < l1) and rejects
          line-like (l2 ~ l3) and isotropic neighbourhoods;
Edges: mutual kNN (k) kept when ||mu_i - mu_j|| <= r * sqrt(h_i h_j).

Cues per undirected edge (each with its own validity):
    x       ||mu_i - mu_j|| / (sqrt(h_i h_j) + eps)
    v       1 - cos(fV_i, fV_j)                     (both lifted features valid)
    rgb     ||c_i - c_j|| (view-independent RGB from the SH DC term)
    plane   (|n_i . delta| + |n_j . delta|) / (2 sqrt(h_i h_j) + eps)   (both normals reliable)
    normal  1 - |n_i . n_j|                          (sign-invariant; both reliable)
    view evidence (view_boundary_evidence): numbers of views in which the
    segment between the two centres was observed as continuous surface, as
    free space (a gap seen through), as occluded/behind the surface, or was
    unresolvable; plus shared front-visibility.

Covariance normals are not used for these cues (secondary evidence only).
"""

import numpy as np

EPS = 1e-12

EDGE_CUES = ("x", "v", "rgb", "plane", "normal")


def surface_descriptors(points, knn_idx, knn_dist, spacing_k, normal_max_ratio):
    """Local descriptors of every node.

    Args:
        points: [N, 3]; knn_idx / knn_dist: [N, k] sorted neighbours (neighbors.knn).
        spacing_k: neighbours used for the spacing (<= k).

    Returns:
        dict h [N], normal [N, 3], planarity [N], variation [N], reliable [N] bool,
        log_rel_spacing [N] (log(h / median h)).
    """
    from fruit3dgspp.geometry.neighbors import local_spacing
    h = local_spacing(knn_dist[:, :max(1, min(spacing_k, knn_dist.shape[1]))])
    N = len(points)
    nb = np.concatenate([np.arange(N)[:, None], knn_idx], axis=1)
    n = np.zeros((N, 3))
    plan, var, ratio = np.zeros(N), np.zeros(N), np.ones(N)
    P0 = np.asarray(points, dtype=np.float64)
    for s in range(0, N, 200000):
        P = P0[nb[s:s + 200000]]
        P = P - P.mean(axis=1, keepdims=True)
        w, v = np.linalg.eigh(np.einsum("nki,nkj->nij", P, P) / P.shape[1])     # ascending l3, l2, l1
        sl = slice(s, s + len(P))
        n[sl] = v[:, :, 0]
        plan[sl] = (w[:, 1] - w[:, 0]) / np.maximum(w[:, 2], 1e-300)
        var[sl] = w[:, 0] / np.maximum(w.sum(axis=1), 1e-300)
        ratio[sl] = np.where(w[:, 1] > 0, w[:, 0] / np.maximum(w[:, 1], 1e-300), 1.0)
    rel = (ratio <= normal_max_ratio) & (knn_idx.shape[1] >= 3)
    return {"h": h, "normal": n, "planarity": plan, "variation": var, "reliable": rel, "conditioning": ratio,
            "log_rel_spacing": np.log(h / np.median(h))}


def build_surface_graph(means, color, node_valid, cfg_graph):
    """Mutual-kNN surface graph on the supported nodes with geometric cues.

    Args:
        means: [N, 3] centres; color: [N, 3]; node_valid: [N] bool (supported).
        cfg_graph: config "graph" section (spacing_k, k_neighbors, radius_relative,
            mutual, normal_max_ratio).

    Returns:
        dict: i, j [E] global Gaussian ids (i < j), cue arrays x, rgb, plane,
        normal [E] and their validity, plus node descriptors (h, normal,
        planarity, variation, reliable, log_rel_spacing as [N] arrays, NaN /
        False for unsupported nodes) and connectivity diagnostics.
    """
    from fruit3dgspp.geometry.neighbors import knn
    nodes = np.nonzero(node_valid)[0]
    P = np.asarray(means, dtype=np.float64)[nodes]
    k = int(cfg_graph["k_neighbors"])
    dist, idx = knn(P, k)
    desc = surface_descriptors(P, idx, dist, int(cfg_graph["spacing_k"]), float(cfg_graph["normal_max_ratio"]))
    n_loc = len(nodes)
    rows = np.repeat(np.arange(n_loc), idx.shape[1])
    cols = idx.reshape(-1)
    d = dist.reshape(-1)
    h = desc["h"]
    ok = d <= float(cfg_graph["radius_relative"]) * np.sqrt(h[rows] * h[cols])
    rows, cols, d = rows[ok], cols[ok], d[ok]
    a, b = np.minimum(rows, cols), np.maximum(rows, cols)
    key = a.astype(np.int64) * n_loc + b
    uniq, first, counts = np.unique(key, return_index=True, return_counts=True)
    if cfg_graph["mutual"]:
        sel = counts >= 2
        uniq, first = uniq[sel], first[sel]
    li, lj, dd = uniq // n_loc, uniq % n_loc, d[first]
    hij = np.sqrt(h[li] * h[lj])
    delta = P[lj] - P[li]
    nrm = desc["normal"]
    rel = desc["reliable"]
    both = rel[li] & rel[lj]
    unit = delta / np.maximum(np.linalg.norm(delta, axis=1, keepdims=True), EPS)
    plane = (np.abs(np.einsum("ed,ed->e", nrm[li], delta)) + np.abs(np.einsum("ed,ed->e", nrm[lj], delta))) \
        / (2 * hij + EPS)
    normal = 1.0 - np.abs(np.einsum("ed,ed->e", nrm[li], nrm[lj]))
    col = np.asarray(color, dtype=np.float64)[nodes]
    N = len(means)

    def full(x, fill):
        out = np.full((N,) + x.shape[1:], fill, dtype=x.dtype if x.dtype != bool else bool)
        out[nodes] = x
        return out

    deg = np.bincount(np.concatenate([li, lj]), minlength=n_loc)
    graph = {
        "i": nodes[li].astype(np.int64), "j": nodes[lj].astype(np.int64),
        "x": dd / (hij + EPS), "rgb": np.linalg.norm(col[li] - col[lj], axis=1),
        "plane": np.where(both, plane, np.nan), "normal": np.where(both, normal, np.nan),
        "x_valid": np.ones(len(li), bool), "rgb_valid": np.ones(len(li), bool),
        "plane_valid": both, "normal_valid": both, "direction": unit,
        "node_h": full(h, np.nan), "node_normal": full(nrm, np.nan), "node_planarity": full(desc["planarity"], np.nan),
        "node_variation": full(desc["variation"], np.nan), "node_reliable": full(rel, False),
        "node_conditioning": full(desc["conditioning"], np.nan),
        "node_log_rel_spacing": full(desc["log_rel_spacing"], np.nan), "node_degree": full(deg, 0),
    }
    graph["diagnostics"] = {
        "nodes": int(n_loc), "edges": int(len(li)), "isolated_nodes": int((deg == 0).sum()),
        "median_degree": float(np.median(deg)) if n_loc else 0.0,
        "duplicate_centre_edges": int((dd == 0).sum()), "normals_reliable_fraction": float(rel.mean()) if n_loc else 0,
        "k_effective": int(idx.shape[1]), "median_spacing": float(np.median(h)) if n_loc else None}
    return graph


def connected_components_count(n_nodes, i, j):
    """Number of connected components of an undirected graph (isolated nodes included)."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    A = coo_matrix((np.ones(len(i)), (i, j)), shape=(n_nodes, n_nodes))
    return int(connected_components(A, directed=False)[0])


def project(camera, points_t):
    """Pixel coordinates (x, y) and camera-axis depth z of [N, 3] CUDA points.

    Same projection as the rasterizer (full_proj_transform, ndc -> pixel with
    the ((v + 1) * S - 1) / 2 convention). Returns torch tensors (px, py, z).
    """
    import torch
    H, W = int(camera.image_height), int(camera.image_width)
    ones = torch.ones_like(points_t[:, :1])
    ph = torch.cat([points_t, ones], 1) @ camera.full_proj_transform
    pw = 1.0 / (ph[:, 3] + 1e-7)
    px = ((ph[:, 0] * pw + 1.0) * W - 1.0) * 0.5
    py = ((ph[:, 1] * pw + 1.0) * H - 1.0) * 0.5
    z = (torch.cat([points_t, ones], 1) @ camera.world_view_transform)[:, 2]
    return px, py, z


def rendered_depth(camera, gaussians, pipe):
    """Alpha-normalised expected camera-axis depth D(p) and accumulated alpha A(p).

    D(p) = sum_i beta_i(p) z_i / A(p) with the full-contributor weights (CUDA [H, W]).
    """
    import torch
    from gaussian_renderer import render_feature_field
    from fruit3dgspp.features.lifting import default_pipe
    xyz = gaussians.get_xyz.detach()
    z = (torch.cat([xyz, torch.ones_like(xyz[:, :1])], 1) @ camera.world_view_transform)[:, 2:3]
    with torch.no_grad():
        out = render_feature_field(camera, gaussians, pipe or default_pipe(),
                                   torch.cat([z, torch.ones_like(z)], 1), detach_geometry=True)["render"]
    A = out[1]
    return out[0] / A.clamp(min=1e-12), A


def front_visibility(camera, gaussians, pipe, h_t, depth_tol, acc_min):
    """Front-visible Gaussians of one view and the lookup used to test them.

    A Gaussian is FRONT-VISIBLE when its centre projects inside the image onto
    a pixel with accumulated alpha >= acc_min whose rendered depth agrees with
    its own camera-axis depth within depth_tol * h_i (h_t: [N] CUDA spacing).

    Returns:
        (front [N] bool CUDA, px, py, z [N] CUDA, lookup(x, y) -> (D, A, inside)).
    """
    import torch
    H, W = int(camera.image_height), int(camera.image_width)
    D, A = rendered_depth(camera, gaussians, pipe)
    px, py, z = project(camera, gaussians.get_xyz.detach())

    def lookup(x, y):
        xi, yi = torch.round(x).long(), torch.round(y).long()
        inside = (xi >= 0) & (xi < W) & (yi >= 0) & (yi < H)
        xi, yi = xi.clamp(0, W - 1), yi.clamp(0, H - 1)
        return D[yi, xi], A[yi, xi], inside

    d0, a0, in0 = lookup(px, py)
    front = in0 & (a0 >= acc_min) & ((z - d0).abs() <= depth_tol * h_t) & (z > 0)
    return front, px, py, z, lookup


def view_boundary_evidence(cameras, gaussians, i, j, h, cfg_graph, pipe=None, log=print):
    """Multi-view evidence along every edge segment (spec 6.1 B_view).

    In each view: an endpoint is FRONT-VISIBLE when it projects inside the
    image onto a pixel with accumulated alpha >= acc_min whose rendered depth
    agrees with its own depth within tau_i = depth_tol * h_i. For an edge whose
    endpoints are both front-visible and >= min_pixel_separation apart,
    `samples` interior points P(t) of the 3D segment are projected; with the
    rendered depth D and tau = depth_tol * sqrt(h_i h_j) a sample is
        free      D - z_P >  tau  (the ray passes P(t) and hits a surface behind it:
                                    observed empty space between the endpoints),
        behind    z_P - D >  tau  (a surface in front of P(t): convex bulge or occluder),
        surface   otherwise.
    Samples on pixels with alpha < acc_min are not evidence. The view counts as
        continuous  every evidential sample is "surface" (>= min_samples of them),
        free        >= min_samples samples are "free",
        occluded    otherwise with "behind" samples (no evidence about separation),
        unresolved  too few evidential samples / endpoints too close in pixels.
    Missing evidence is UNKNOWN, never same-instance evidence; RGB-only renders
    are the scene's own geometry, so this is a lower evidence grade than
    measured depth (recorded by the caller).

    Returns:
        dict of [E] int16 counts: shared_front, continuous, free, occluded, resolved.
    """
    import torch
    E = len(i)
    out = {k: np.zeros(E, np.int16) for k in ("shared_front", "continuous", "free", "occluded", "resolved")}
    g = cfg_graph
    xyz = gaussians.get_xyz.detach()
    it, jt = torch.from_numpy(i).cuda(), torch.from_numpy(j).cuda()
    ht = torch.from_numpy(np.nan_to_num(h, nan=0.0)).float().cuda()
    tol, acc_min = float(g["depth_tol"]), float(g["acc_min"])
    ts = torch.linspace(0.0, 1.0, int(g["samples"]) + 2, device="cuda")[1:-1]
    from fruit3dgspp.progress import memory_note, progress
    bar = progress(cameras, "[graph] multi-view edge evidence ({} edges)".format(E), unit="view")
    for k, cam in enumerate(bar):
        front, px, py, z, lookup = front_visibility(cam, gaussians, pipe, ht, tol, acc_min)
        for s in range(0, E, 2_000_000):
            ii, jj = it[s:s + 2_000_000], jt[s:s + 2_000_000]
            both = front[ii] & front[jj]
            sep = torch.sqrt((px[ii] - px[jj]) ** 2 + (py[ii] - py[jj]) ** 2)
            cand = both & (sep >= float(g["min_pixel_separation"]))
            tau = tol * torch.sqrt(ht[ii] * ht[jj])
            n_free = torch.zeros_like(sep, dtype=torch.int32)
            n_behind = torch.zeros_like(n_free)
            n_surf = torch.zeros_like(n_free)
            for t in ts:
                P = xyz[ii] + t * (xyz[jj] - xyz[ii])
                qx, qy, qz = project(cam, P)
                dq, aq, iq = lookup(qx, qy)
                ev = cand & iq & (aq >= acc_min)
                free = ev & (dq - qz > tau)
                behind = ev & (qz - dq > tau)
                n_free += free.int()
                n_behind += behind.int()
                n_surf += (ev & ~free & ~behind).int()
            n_ev = n_free + n_behind + n_surf
            ms = int(g["min_samples"])
            is_free = n_free >= ms
            is_cont = (n_ev >= ms) & (n_free == 0) & (n_behind == 0)
            is_occ = (n_ev >= ms) & ~is_free & ~is_cont
            sl = slice(s, s + len(ii))
            out["shared_front"][sl] += both.cpu().numpy().astype(np.int16)
            out["free"][sl] += is_free.cpu().numpy().astype(np.int16)
            out["continuous"][sl] += is_cont.cpu().numpy().astype(np.int16)
            out["occluded"][sl] += is_occ.cpu().numpy().astype(np.int16)
            out["resolved"][sl] += (n_ev >= ms).cpu().numpy().astype(np.int16)
        bar.set_postfix_str("front-visible {} | edges resolved >=1 view {} | {}".format(
            int(front.sum().item()), int((out["resolved"] > 0).sum()), memory_note()))
    log("[graph] evidence: edges continuous in >=1 view {}, free space in >=2 views {}, never resolved {}".format(
        int((out["continuous"] > 0).sum()), int((out["free"] >= 2).sum()), int((out["resolved"] == 0).sum())))
    return out
