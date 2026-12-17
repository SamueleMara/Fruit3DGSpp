"""Seeded semantic propagation on the sparse graph (Stage F2).

Refined relevance y minimises
    sum_i c_i (y_i - P_i)^2 + lambda * sum_{(i,j) in E} w_ij (y_i - y_j)^2
(each undirected edge once). Hard seeds are eliminated: y = 1 on foreground
seeds and y = 0 on background seeds, and the free variables u solve
    (C_uu + lambda L_uu) y_u = C_uu P_u - lambda L_us y_s,
an SPD system on every connected component that holds an anchor (a seed or a
node with c_i > 0), solved with conjugate gradients. Components with no
anchor stay unknown (NaN): no semantics is invented for them. The residual
of the solve is checked; a non-converged solve raises. Clipping to [0, 1]
is only a numerical safeguard and its magnitude is reported.
"""

import numpy as np

from fruit3dgspp.features.query import BACKGROUND_SEED, FOREGROUND_SEED


class SolverError(RuntimeError):
    """The sparse solve did not converge to the requested tolerance."""


def support_confidence(valid, n_views, half_views):
    """Data confidence c_i = valid_i * n_i / (n_i + half_views) in [0, 1).

    A label-free rule: confidence grows with the number of independent views
    that observed the Gaussian, 0.5 at `half_views` views; invalid -> 0.
    """
    n = np.asarray(n_views, dtype=np.float64)
    return np.where(valid, n / (n + float(half_views)), 0.0)


def diffuse(num_nodes, i, j, w, prior, confidence, state, lam, tol=1e-6, maxiter=2000):
    """Solve the seeded propagation.

    Args:
        num_nodes: N.
        i, j, w: undirected edges and affinities (fruit3dgspp.reasoning.graph).
        prior: [N] initial relevance P (NaN where unknown).
        confidence: [N] c_i >= 0 (0 where unknown).
        state: [N] query states (FOREGROUND_SEED / BACKGROUND_SEED are hard anchors).
        lam: graph weight lambda >= 0.
        tol, maxiter: CG settings (relative residual).

    Returns:
        (y [N] float64 with NaN for unknown, diagnostics dict).
    """
    import scipy.sparse as sp
    from scipy.sparse.csgraph import connected_components
    from scipy.sparse.linalg import cg
    from fruit3dgspp.reasoning.graph import laplacian

    N = int(num_nodes)
    P = np.where(np.isfinite(prior), prior, 0.0).astype(np.float64)
    c = np.where(np.isfinite(prior), np.asarray(confidence, dtype=np.float64), 0.0)
    if (c < 0).any() or lam < 0:
        raise ValueError("confidence and lambda must be non-negative")
    fg = state == FOREGROUND_SEED
    bg = state == BACKGROUND_SEED
    seeds = fg | bg
    L, W = laplacian(N, i, j, w)
    n_comp, comp = connected_components(W, directed=False)
    anchored_comp = np.zeros(n_comp, dtype=bool)
    np.logical_or.at(anchored_comp, comp, seeds | (c > 0))
    anchored = anchored_comp[comp]

    y = np.full(N, np.nan)
    y[fg] = 1.0
    y[bg] = 0.0
    free = anchored & ~seeds
    diag = {"components": int(n_comp), "anchored_components": int(anchored_comp.sum()),
            "unknown_nodes": int((~anchored).sum()), "free_nodes": int(free.sum()),
            "seeds_fg": int(fg.sum()), "seeds_bg": int(bg.sum()), "lambda": lam}
    if lam == 0 or len(i) == 0:
        # graph off / no edges: the refined relevance IS the input relevance
        # (seeds are not pinned to 0/1), unknown where there is no input
        y = np.where(np.isfinite(prior), np.asarray(prior, dtype=np.float64), np.nan)
        diag["solver"] = "none (graph off)"
        return y, diag
    fu = np.nonzero(free)[0]
    if fu.size:
        ys = np.where(fg, 1.0, 0.0)
        A = (sp.diags(c[fu]) + lam * L[fu][:, fu]).tocsr()
        b = c[fu] * P[fu] - lam * (L[fu][:, np.nonzero(seeds)[0]] @ ys[seeds])
        x0 = np.clip(np.where(c[fu] > 0, P[fu], 0.5), 0, 1)
        # purely relative tolerance (atol=0); scipy >= 1.12 renamed tol to rtol
        try:
            sol, info = cg(A, b, x0=x0, rtol=tol, atol=0.0, maxiter=maxiter)
        except TypeError:
            sol, info = cg(A, b, x0=x0, tol=tol, atol=0.0, maxiter=maxiter)
        res = float(np.linalg.norm(A @ sol - b) / max(np.linalg.norm(b), 1e-300))
        diag.update(cg_info=int(info), relative_residual=res)
        if info != 0 or not np.all(np.isfinite(sol)):
            raise SolverError("CG did not converge (info {}, relative residual {:.3e})".format(info, res))
        diag["clip_max_violation"] = float(max(0.0, -sol.min(), sol.max() - 1.0))
        y[fu] = np.clip(sol, 0.0, 1.0)
        diag["solver"] = "cg"
    return y, diag
