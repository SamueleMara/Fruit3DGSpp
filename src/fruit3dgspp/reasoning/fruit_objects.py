"""Fruit instances and physical geometry from accepted fruit Gaussians (Phase V).

Input: the Gaussians accepted as target fruit by the segmentation backend,
the class-agnostic boundary graph (geometry.object_graph) and frozen geometry.
Gaussian centres are estimates of OBSERVED surfaces, not volume samples;
nothing here invents observed surface.

1. Fragments: Felzenszwalb graph segmentation (reasoning.fragments) of the
   fruit subgraph on 1 - w, hard-boundary edges removed: high-continuity
   surface pieces that a thin false-positive bridge cannot join wholesale.
2. Hypotheses (no preset fruit size, no count prior):
     a. robust sphere fit per fragment (algebraic Kasa fit, then a Huber
        geometric refit with scipy least_squares) -- normal free;
     b. inward-normal votes mu_i - r n_i at the radii r of the well-conditioned
        fragment fits (observed scales, not a fruit diameter), both normal signs
        where the orientation is unreliable, clustered by mean shift;
   duplicates (centres closer than dedupe_rel x radius) are merged.
3. Joint assignment of fragments to hypotheses or UNRESOLVED with the fixed
   objective
       E = sum_f sum_{i in f} min(rho(r_ik / s_k), 1) * c_out        (geometric residual, truncated)
         + sum_{f unresolved} |f| * c_out                            (outlier / unresolved cost)
         + lambda_b sum_{f~g, k_f != k_g} B_fg                        (boundary affinity on the fragment graph)
         + beta * #hypotheses used                                    (model complexity)
   r_ik = |rho_k(mu_i)| the normalised surface residual of hypothesis k
   (sphere: ||mu - c|| - a; ellipsoid: (||diag(1/a) R^T (mu - c)|| - 1) * a_bar), s_k =
   residual_scale_rel * a_bar_k (relative to the hypothesis' own size), rho the
   Huber function and B_fg the summed affinity of the non-hard edges between
   two fragments. Assignment moves are exact alpha-expansion moves
   (reasoning.graph_cut) on the fragment graph; then hypotheses are refitted,
   and removal / split proposals are accepted only when E decreases. The
   energy trace is recorded; the loop stops when nothing changes.
4. Shape status per object: an ellipsoid fit is accepted only when well
   conditioned (Jacobian condition number and relative axis uncertainty of
   centre and axes, rotation profiled out as a nuisance parameter), the
   observed surface covers enough directions and BIC prefers it to the sphere
   (its extra parameters must explain real shape, not noise on a partial
   cap); otherwise a sphere, otherwise
   "observed_only". The free-space check of inferred shape against the
   rendered map is done by the caller (GPU).
"""

import numpy as np

UNRESOLVED = -1


# ------------------------------------------------------------------ fits

def huber(r, delta=1.0):
    """Huber rho of |r| (quadratic below delta, linear above)."""
    a = np.abs(r)
    return np.where(a <= delta, 0.5 * a ** 2, delta * (a - 0.5 * delta))


def fibonacci_directions(n=64):
    """[n, 3] near-uniform unit directions on the sphere."""
    k = np.arange(n) + 0.5
    phi = np.arccos(1 - 2 * k / n)
    th = np.pi * (1 + 5 ** 0.5) * k
    return np.stack([np.cos(th) * np.sin(phi), np.sin(th) * np.sin(phi), np.cos(phi)], axis=1)


def direction_coverage(points, center, max_angle_deg=30.0, n_dirs=64):
    """Fraction of sphere directions (Fibonacci set) seen from `center` within max_angle of some point."""
    u = np.asarray(points, np.float64) - center
    u /= np.maximum(np.linalg.norm(u, axis=1, keepdims=True), 1e-12)
    D = fibonacci_directions(n_dirs)
    cos = (u @ D.T).max(axis=0) if len(u) else np.full(n_dirs, -1.0)
    return float((cos >= np.cos(np.radians(max_angle_deg))).mean())


def sphere_fit(points, f_scale):
    """Robust sphere fit -> dict center, radius, rmse, cond, ok, status."""
    from scipy.optimize import least_squares
    X = np.asarray(points, np.float64)
    if len(X) < 4:
        return {"ok": False, "status": "too_few_points"}
    A = np.concatenate([2 * X, np.ones((len(X), 1))], axis=1)
    y = (X ** 2).sum(axis=1)
    sol, *_ = np.linalg.lstsq(A, y, rcond=None)
    c0 = sol[:3]
    r0 = float(np.sqrt(max(sol[3] + c0 @ c0, 1e-24)))

    def res(p):
        return np.linalg.norm(X - p[:3], axis=1) - p[3]
    fit = least_squares(res, np.concatenate([c0, [r0]]), loss="huber", f_scale=max(f_scale, 1e-12))
    J = fit.jac
    sv = np.linalg.svd(J, compute_uv=False)
    cond = float(sv[0] / max(sv[-1], 1e-300))
    c, r = fit.x[:3], float(abs(fit.x[3]))
    rm = float(np.sqrt(np.mean(res(fit.x) ** 2)))
    return {"ok": bool(np.all(np.isfinite(fit.x)) and r > 0), "center": c, "radius": r, "rmse": rmse_or(rm),
            "cond": cond, "status": "fit"}


def rmse_or(x):
    """Finite float or None."""
    return float(x) if np.isfinite(x) else None


def _rot(v):
    """Rotation matrix of a rotation vector (Rodrigues)."""
    th = np.linalg.norm(v)
    if th < 1e-12:
        return np.eye(3)
    k = v / th
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + np.sin(th) * K + (1 - np.cos(th)) * K @ K


def ellipsoid_residual(points, center, R, axes):
    """Normalised surface residual (||diag(1/a) R^T (mu - c)|| - 1) * a_bar ([n], distance units)."""
    q = (np.asarray(points, np.float64) - center) @ R / axes
    abar = float(np.exp(np.mean(np.log(axes))))
    return (np.linalg.norm(q, axis=1) - 1.0) * abar


def ellipsoid_fit(points, sphere, f_scale):
    """Robust ellipsoid fit started from a sphere -> dict center, rotation, axes, cond, axis_rel_std, ok.

    cond and axis_rel_std / center_std refer to (centre, log-axes) with the rotation profiled out
    (see the comment in the body); the rotation itself is reported but may be arbitrary about
    (near-)equal axes.
    """
    from scipy.optimize import least_squares
    X = np.asarray(points, np.float64)
    if len(X) < 9 or not sphere.get("ok"):
        return {"ok": False, "status": "too_few_points_or_no_sphere"}

    def res(p):
        return ellipsoid_residual(X, p[:3], _rot(p[6:9]), np.exp(p[3:6]))
    p0 = np.concatenate([sphere["center"], np.full(3, np.log(sphere["radius"])), np.zeros(3)])
    fit = least_squares(res, p0, loss="huber", f_scale=max(f_scale, 1e-12))
    J = fit.jac
    r = res(fit.x)
    dof = max(len(X) - 9, 1)
    s2 = float(np.sum(r ** 2) / dof)
    # The rotation is a nuisance parameter: it is unidentifiable for a sphere and only partly identifiable
    # for a spheroid (rotation about the symmetry axis), which would make the full 9-parameter Jacobian
    # singular although centre and axes are well determined. Conditioning and uncertainty are therefore
    # those of (centre, log-axes) with the rotation profiled out: the columns are projected onto the
    # orthogonal complement of the (numerically ranked) rotation columns, whose normal matrix is the
    # Schur complement, i.e. the inverse marginal covariance of (centre, log-axes).
    Jr = J[:, 6:9]
    U, sr, _ = np.linalg.svd(Jr, full_matrices=False)
    rank = int((sr > 1e-9 * max(float(sr[0]) if sr.size else 0.0, 1e-300)).sum())
    Q = U[:, :rank]
    J6 = J[:, :6] - Q @ (Q.T @ J[:, :6])
    sv = np.linalg.svd(J6, compute_uv=False)
    cond = float(sv[0] / max(sv[-1], 1e-300))
    try:
        cov = np.linalg.inv(J6.T @ J6) * s2
        axis_rel_std = np.sqrt(np.maximum(np.diag(cov)[3:6], 0.0))    # std of log-axes = relative std
        center_std = np.sqrt(np.maximum(np.diag(cov)[:3], 0.0))
    except np.linalg.LinAlgError:
        axis_rel_std, center_std = np.full(3, np.inf), np.full(3, np.inf)
    axes = np.exp(fit.x[3:6])
    R = _rot(fit.x[6:9])
    order = np.argsort(-axes)
    return {"ok": bool(np.all(np.isfinite(fit.x))), "center": fit.x[:3], "rotation": R[:, order], "axes": axes[order],
            "cond": cond, "axis_rel_std": axis_rel_std[order], "center_std": center_std,
            "rmse": rmse_or(np.sqrt(np.mean(r ** 2))), "status": "fit"}


def fit_shape(points, cfg):
    """Best justified shape model of an object's observed surface points.

    Returns dict model ("ellipsoid" | "sphere" | "observed_only"), the fit,
    direction coverage and the reasons for any downgrade.
    """
    X = np.asarray(points, np.float64)
    ext = float(np.max(np.linalg.norm(X - X.mean(0), axis=1))) if len(X) else 0.0
    sph = sphere_fit(X, cfg["fit_f_scale_rel"] * max(ext, 1e-12))
    out = {"sphere": _json_fit(sph), "reasons": []}
    if not sph.get("ok"):
        out.update(model="observed_only", coverage=None)
        out["reasons"].append("sphere fit failed ({})".format(sph.get("status")))
        return out
    cov = direction_coverage(X, sph["center"], cfg["coverage_angle_deg"])
    out["coverage"] = cov
    sphere_ok = sph["cond"] <= cfg["max_condition"] and cov >= cfg["min_coverage_sphere"]
    if not sphere_ok:
        out["model"] = "observed_only"
        out["reasons"].append("sphere ill-conditioned (cond {:.3g}) or coverage {:.2f} < {}".format(
            sph["cond"], cov, cfg["min_coverage_sphere"]))
        return out
    ell = ellipsoid_fit(X, sph, cfg["fit_f_scale_rel"] * sph["radius"]) if cfg["ellipsoid"] else {"ok": False}
    out["ellipsoid"] = _json_fit(ell)
    # model selection: the ellipsoid's 5 extra parameters must buy a real residual reduction (BIC, no
    # tunable threshold). On a partial cap of a sphere an elongated, shifted ellipsoid fits the noise
    # almost as well; well-conditioned (centre, axes) alone do not exclude that bias.
    bic_s = _bic(sphere_residual(X, sph), 4)
    bic_e = _bic(ellipsoid_residual(X, np.asarray(ell["center"]), ell["rotation"], ell["axes"]), 9) \
        if ell.get("ok") else None
    out["bic"] = {"sphere": bic_s, "ellipsoid": bic_e}
    checks = {"coverage": cov >= cfg["min_coverage_ellipsoid"],
              "condition": bool(ell.get("ok")) and ell["cond"] <= cfg["max_condition"],
              "axis_uncertainty": bool(ell.get("ok")) and float(np.max(ell["axis_rel_std"])) <= cfg["max_axis_rel_std"],
              "bic": bic_e is not None and bic_e < bic_s}
    if ell.get("ok") and all(checks.values()):
        out["model"] = "ellipsoid"
    else:
        out["model"] = "sphere"
        if cfg["ellipsoid"]:
            out["reasons"].append("ellipsoid not justified: failed {} (coverage {:.2f}, cond {}, axis rel. std {}, "
                                  "BIC sphere {:.4g} / ellipsoid {})".format(
                                      [k for k, v in checks.items() if not v], cov,
                                      None if not ell.get("ok") else round(ell["cond"], 3),
                                      None if not ell.get("ok") else np.round(ell["axis_rel_std"], 3).tolist(),
                                      bic_s, None if bic_e is None else round(bic_e, 4)))
    return out


def sphere_residual(points, sph):
    """[n] signed distance ||mu - c|| - r to a sphere fit."""
    return np.linalg.norm(np.asarray(points, np.float64) - sph["center"], axis=1) - sph["radius"]


def _bic(residuals, k):
    """Gaussian-noise BIC n log(RSS / n) + k log n of a fit with k parameters."""
    r = np.asarray(residuals, np.float64)
    n = max(len(r), 1)
    return float(n * np.log(max(float(np.sum(r ** 2)) / n, 1e-300)) + k * np.log(n))


def _json_fit(f):
    return {k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in f.items()}


def hypothesis_from_shape(shape):
    """(center, rotation, axes) of a fit_shape result (sphere -> isotropic axes), or None."""
    if shape["model"] == "ellipsoid":
        e = shape["ellipsoid"]
        return np.array(e["center"]), np.array(e["rotation"]), np.array(e["axes"])
    if shape["model"] == "sphere":
        s = shape["sphere"]
        return np.array(s["center"]), np.eye(3), np.full(3, s["radius"])
    return None


# ------------------------------------------------------------------ hypotheses

def normal_votes(points, normals, reliable, radii, frag_of_point):
    """Centre votes mu - r n for every radius (both signs where the orientation is unreliable).

    Returns (votes [V, 3], fragment id of each vote [V], radius of each vote [V]).
    """
    V, F, Rr = [], [], []
    for r in radii:
        V.append(points - r * normals)
        F.append(frag_of_point)
        Rr.append(np.full(len(points), r))
        un = ~reliable
        if un.any():
            V.append(points[un] + r * normals[un])
            F.append(frag_of_point[un])
            Rr.append(np.full(int(un.sum()), r))
    if not V:
        return np.zeros((0, 3)), np.zeros(0, np.int64), np.zeros(0)
    return np.concatenate(V), np.concatenate(F), np.concatenate(Rr)


def mean_shift_modes(x, bandwidth, min_support, max_seeds=2000, iters=30, seed=0):
    """Flat-kernel mean-shift modes of points x [n, 3] with >= min_support points within bandwidth."""
    from scipy.spatial import cKDTree
    if len(x) == 0:
        return np.zeros((0, 3)), np.zeros(0, np.int64)
    tree = cKDTree(x)
    rng = np.random.default_rng(seed)
    seeds = x[rng.choice(len(x), min(len(x), max_seeds), replace=False)]
    for _ in range(iters):
        nb = tree.query_ball_point(seeds, bandwidth)
        new = np.array([x[n].mean(0) if len(n) else s for s, n in zip(seeds, nb)])
        if np.allclose(new, seeds, atol=1e-6 * bandwidth):
            break
        seeds = new
    support = np.array([len(n) for n in tree.query_ball_point(seeds, bandwidth)])
    order = np.argsort(-support, kind="stable")
    modes, sup = [], []
    for k in order:
        if support[k] < min_support:
            break
        if all(np.linalg.norm(seeds[k] - m) > 0.5 * bandwidth for m in modes):
            modes.append(seeds[k])
            sup.append(support[k])
    return np.array(modes).reshape(-1, 3), np.array(sup, np.int64)


# ------------------------------------------------------------------ assignment

def residual_cost(points, hyp, cfg):
    """[n] truncated robust residual cost of points under hypothesis (center, R, axes)."""
    c, R, a = hyp
    r = ellipsoid_residual(points, c, R, a)
    s = cfg["residual_scale_rel"] * float(np.exp(np.mean(np.log(a))))
    return np.minimum(huber(r / max(s, 1e-12)), cfg["outlier_cost"])


def fragment_costs(points, frag, K, hyps, cfg):
    """[K, H + 1] cost of every fragment under each hypothesis, last column = unresolved."""
    U = np.zeros((K, len(hyps) + 1))
    cnt = np.bincount(frag, minlength=K).astype(np.float64)
    for h, hyp in enumerate(hyps):
        U[:, h] = np.bincount(frag, weights=residual_cost(points, hyp, cfg), minlength=K)
    U[:, -1] = cnt * cfg["outlier_cost"] * cfg["unresolved_factor"]
    return U


def total_energy(assign, U, fi, fj, B, cfg):
    """Objective E of a fragment assignment (module docstring)."""
    K = len(assign)
    e = float(U[np.arange(K), assign].sum())
    e += cfg["lambda_boundary"] * float(np.sum(B[assign[fi] != assign[fj]]))
    used = np.unique(assign[assign < U.shape[1] - 1])
    return e + cfg["model_cost"] * len(used)


def assign_fragments(U, fi, fj, B, cfg, init=None):
    """Alpha-expansion assignment of fragments (labels 0..H-1 hypotheses, H = unresolved)."""
    from fruit3dgspp.reasoning.graph_cut import alpha_expansion
    lab, info = alpha_expansion(U, fi, fj, cfg["lambda_boundary"] * B, init=init, max_sweeps=cfg["max_sweeps"])
    return lab, info


def exhaustive_assignment(U, fi, fj, B, cfg):
    """Global minimum of total_energy by enumeration (tests only)."""
    import itertools
    K, L = U.shape
    best, arg = np.inf, None
    for a in itertools.product(range(L), repeat=K):
        a = np.array(a)
        e = total_energy(a, U, fi, fj, B, cfg)
        if e < best - 1e-12:
            best, arg = e, a
    return arg, best


def fragment_graph(frag, K, i, j, w):
    """(fi, fj, B) adjacency of fragments with summed edge affinity B (each pair once)."""
    a, b = frag[i], frag[j]
    keep = (a >= 0) & (b >= 0) & (a != b)
    lo, hi = np.minimum(a[keep], b[keep]).astype(np.int64), np.maximum(a[keep], b[keep]).astype(np.int64)
    key = lo * K + hi                                 # int64: K^2 exceeds int32 beyond ~46 k fragments
    uniq, inv = np.unique(key, return_inverse=True)
    B = np.bincount(inv, weights=w[keep])
    return (uniq // K).astype(np.int64), (uniq % K).astype(np.int64), B


def joint_partition(points, frag, K, fi, fj, B, hyps, cfg, log=None):
    """Alternate exact assignment moves, refits and removal / split proposals under the fixed objective.

    Args:
        points: [n, 3] fruit Gaussian centres; frag: [n] fragment id (0..K-1).
        fi, fj, B: fragment adjacency and interface affinity.
        hyps: initial list of (center, R, axes).

    Returns:
        (assignment [K] (H = unresolved), hypotheses list, trace list of dicts).
    """
    trace = []
    hyps = list(hyps)
    if not hyps:
        return np.zeros(K, np.int64), [], [{"step": "no_hypothesis", "energy": None}]
    U = fragment_costs(points, frag, K, hyps, cfg)
    assign, _ = assign_fragments(U, fi, fj, B, cfg)
    E = total_energy(assign, U, fi, fj, B, cfg)
    trace.append({"step": "initial_assignment", "hypotheses": len(hyps), "energy": E})
    for it in range(int(cfg["max_outer_iters"])):
        changed = False
        # refit every used hypothesis on its fragments (shape model chosen by fit_shape)
        new_hyps = []
        for h in range(len(hyps)):
            members = np.isin(frag, np.nonzero(assign == h)[0])
            if members.sum() >= 9:
                fh = hypothesis_from_shape(fit_shape(points[members], cfg))
                new_hyps.append(fh if fh is not None else hyps[h])
            else:
                new_hyps.append(hyps[h])
        U2 = fragment_costs(points, frag, K, new_hyps, cfg)
        a2, _ = assign_fragments(U2, fi, fj, B, cfg, init=_remap_unresolved(assign, len(hyps), len(new_hyps)))
        E2 = total_energy(a2, U2, fi, fj, B, cfg)
        if E2 < E - 1e-9 * max(1.0, abs(E)):
            hyps, U, assign, E, changed = new_hyps, U2, a2, E2, True
            trace.append({"step": "refit", "iteration": it, "energy": E})
        # drop unused hypotheses (no energy change: they cost nothing when unused)
        used = sorted(set(assign[assign < len(hyps)].tolist()))
        if len(used) < len(hyps):
            remap = {h: k for k, h in enumerate(used)}
            assign = np.array([remap.get(a, len(used)) if a < len(hyps) else len(used) for a in assign])
            hyps = [hyps[h] for h in used]
            U = fragment_costs(points, frag, K, hyps, cfg)
        # removal proposals: delete one hypothesis, re-assign
        for h in range(len(hyps)):
            if h >= len(hyps):
                break
            cand = hyps[:h] + hyps[h + 1:]
            Uc = fragment_costs(points, frag, K, cand, cfg)
            init = np.where(assign == h, len(cand), np.where(assign > h, assign - 1, assign))
            init = np.where(assign == len(hyps), len(cand), init)
            ac, _ = assign_fragments(Uc, fi, fj, B, cfg, init=init)
            Ec = total_energy(ac, Uc, fi, fj, B, cfg)
            if Ec < E - 1e-9 * max(1.0, abs(E)):
                hyps, U, assign, E, changed = cand, Uc, ac, Ec, True
                trace.append({"step": "remove", "iteration": it, "energy": E, "hypotheses": len(hyps)})
        # split proposals: a hypothesis with >= 2 fragments -> two refitted halves (2-means on fragment centroids)
        for h in range(len(hyps)):
            fr = np.nonzero(assign == h)[0]
            if len(fr) < 2:
                continue
            cents = np.array([points[frag == f].mean(0) for f in fr])
            halves = _two_means(cents)
            parts = [fr[halves == 0], fr[halves == 1]]
            new = []
            for p in parts:
                m = np.isin(frag, p)
                fh = hypothesis_from_shape(fit_shape(points[m], cfg)) if m.sum() >= 9 else None
                new.append(fh)
            if any(x is None for x in new):
                continue
            cand = hyps[:h] + [new[0]] + hyps[h + 1:] + [new[1]]
            Uc = fragment_costs(points, frag, K, cand, cfg)
            init = np.where(assign == len(hyps), len(cand), assign)    # old unresolved -> new unresolved index
            init[parts[1]] = len(cand) - 1                              # the second half -> the appended hypothesis
            ac, _ = assign_fragments(Uc, fi, fj, B, cfg, init=init)
            Ec = total_energy(ac, Uc, fi, fj, B, cfg)
            if Ec < E - 1e-9 * max(1.0, abs(E)):
                hyps, U, assign, E, changed = cand, Uc, ac, Ec, True
                trace.append({"step": "split", "iteration": it, "energy": E, "hypotheses": len(hyps)})
                break
        if log:
            log("[objects] joint partition iteration {}: energy {:.6g}, {} hypotheses".format(it, E, len(hyps)))
        if not changed:
            trace.append({"step": "converged", "iteration": it, "energy": E})
            break
    return assign, hyps, trace


def _remap_unresolved(assign, h_old, h_new):
    return np.where(assign >= h_old, h_new, assign)


def _two_means(x, iters=20):
    """Deterministic 2-means labels of rows of x (farthest-pair initialisation)."""
    d = np.linalg.norm(x[:, None] - x[None], axis=2)
    a, b = np.unravel_index(np.argmax(d), d.shape)
    c = np.stack([x[a], x[b]])
    lab = np.zeros(len(x), np.int64)
    for _ in range(iters):
        new = np.argmin(np.linalg.norm(x[:, None] - c[None], axis=2), axis=1)
        if np.array_equal(new, lab) and _ > 0:
            break
        lab = new
        for k in (0, 1):
            if (lab == k).any():
                c[k] = x[lab == k].mean(0)
    return lab


def dedupe_hypotheses(hyps, rel):
    """Drop hypotheses whose centre lies within rel x (smaller mean axis) of an earlier one."""
    out = []
    for c, R, a in hyps:
        r = float(np.exp(np.mean(np.log(a))))
        if all(np.linalg.norm(c - c2) > rel * min(r, float(np.exp(np.mean(np.log(a2))))) for c2, _, a2 in out):
            out.append((c, R, a))
    return out


def initial_hypotheses(points, normals, reliable, frag, K, cfg, seed=0):
    """Hypotheses from fragment sphere fits and inward-normal votes; returns (list, info)."""
    hyps, radii, info = [], [], {"fragment_fits": 0, "conditioned_fragment_fits": 0, "vote_modes": 0}
    ext = []
    for f in range(K):
        X = points[frag == f]
        if len(X) < cfg["min_fragment_points"]:
            continue
        sh = fit_shape(X, dict(cfg, ellipsoid=False))
        info["fragment_fits"] += 1
        if sh["model"] == "sphere":
            info["conditioned_fragment_fits"] += 1
            h = hypothesis_from_shape(sh)
            hyps.append(h)
            radii.append(float(h[2][0]))
        ext.append(float(np.max(np.linalg.norm(X - X.mean(0), axis=1))))
    if radii and cfg["normal_votes"]:
        rs = np.quantile(radii, [0.25, 0.5, 0.75])
        V, Fv, Rv = normal_votes(points, normals, reliable, rs, frag)
        modes, sup = mean_shift_modes(V, 0.5 * float(np.median(radii)), cfg["min_votes"], seed=seed)
        info["vote_modes"] = int(len(modes))
        info["vote_radii"] = rs.tolist()
        for m in modes:
            hyps.append((m, np.eye(3), np.full(3, float(np.median(radii)))))
    elif not radii:
        info["normal_votes"] = "SKIPPED: no well-conditioned fragment fit gives an observed radius scale"
    hyps = dedupe_hypotheses(hyps, cfg["dedupe_rel"])
    info["hypotheses"] = len(hyps)
    return hyps, info


def segment_fragments(n_local, i, j, w, nodes, cfg):
    """Felzenszwalb fragments of local node ids (reuses reasoning.fragments)."""
    from fruit3dgspp.reasoning.fragments import felzenszwalb_fragments
    return felzenszwalb_fragments(n_local, i, j, w, nodes, cfg["fragment_scale"], cfg["fragment_min_size"])


def extract_objects(points, normals, reliable, i, j, w, status, cfg, seed=0, log=None):
    """Full Phase V on local arrays of the accepted fruit Gaussians.

    Args:
        points, normals: [n, 3]; reliable: [n] bool normal orientation reliability.
        i, j, w, status: local edges among these Gaussians, affinity, boundary status.

    Returns:
        dict object_id [n] (-1 unresolved), fragment [n], hypotheses (final, object order),
        initial_hypotheses (every candidate before the joint partition), fragment_assignment [K]
        (index into the joint partition's hypotheses, len = unresolved), trace, info.
    """
    n = len(points)
    keep = status < 2
    nodes = np.ones(n, bool)
    frag = segment_fragments(n, i[keep], j[keep], w[keep], nodes, cfg) if n else np.zeros(0, np.int64)
    K = int(frag.max() + 1) if n else 0
    info = {"fruit_gaussians": int(n), "fragments": K}
    if K == 0:
        return {"object_id": np.full(n, -1), "fragment": frag, "hypotheses": [], "initial_hypotheses": [],
                "fragment_assignment": np.zeros(0, np.int64), "trace": [], "info": info}
    fi, fj, B = fragment_graph(frag, K, i[keep], j[keep], w[keep])
    hyps, hinfo = initial_hypotheses(points, normals, reliable, frag, K, cfg, seed)
    info["hypotheses_initial"] = hinfo
    initial = list(hyps)
    assign, hyps, trace = joint_partition(points, frag, K, fi, fj, B, hyps, cfg, log)
    H = len(hyps)
    obj = np.where(assign[frag] < H, assign[frag], -1) if H else np.full(n, -1)
    from fruit3dgspp.reasoning.instance import renumber
    order_obj = renumber(obj)
    remap = {}
    for o_old, o_new in zip(obj[obj >= 0], order_obj[obj >= 0]):
        remap[int(o_new)] = int(o_old)
    hyps_sorted = [hyps[remap[k]] for k in range(len(remap))]
    info.update(objects=len(hyps_sorted), unresolved_gaussians=int((order_obj < 0).sum()),
                fragment_edges=int(len(fi)))
    return {"object_id": order_obj, "fragment": frag, "hypotheses": hyps_sorted, "initial_hypotheses": initial,
            "fragment_assignment": assign, "trace": trace, "info": info}
