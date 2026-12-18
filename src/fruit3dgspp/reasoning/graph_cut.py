"""Exact binary graph cuts and Potts alpha-expansion on sparse Gaussian graphs.

Energy of a labelling y (one label per node):

    E(y) = sum_i D_i(y_i) + sum_(i,j) W_ij [y_i != y_j],      W_ij = lambda w_ij >= 0

D_i are unary costs (finite; a clamped seed has a large finite cost for every
other label), w_ij >= 0 are positive same-surface affinities. Separation is
expressed by LOW w_ij (a cheap cut), never by negative capacities: hard
cannot-links are not representable in an ordinary s-t cut and are handled by
the caller (they cut the edge out of the graph before the solver runs).

solve_binary_submodular minimises any binary energy with submodular pairwise
terms exactly with one minimum cut (Kolmogorov & Zabih 2004): a pairwise term
theta(x_i, x_j) with values A=(0,0), B=(0,1), C=(1,0), D=(1,1) is written as
    A + (C - A) x_i + (D - C) x_j + (B + C - A - D) (1 - x_i) x_j,
the linear parts are folded into the unaries and the last term is an arc
i -> j of capacity B + C - A - D >= 0 (submodularity). Convention: x_i = 1 iff
node i ends on the sink side.

alpha_expansion (Boykov, Veksler & Zabih 2001) applies such exact binary
moves ("keep current label" vs "switch to alpha") for every label in turn
until no move lowers the energy. For the Potts model the result is within a
factor 2 of the global optimum; every accepted move is exact and the energy
never increases (checked).
"""

import itertools

import numpy as np

from fruit3dgspp.native import maxflow


def solve_binary_submodular(unary0, unary1, i, j, A, B, C, D, tol=1e-9):
    """Exact minimiser of sum_i U_i(x_i) + sum_e theta_e(x_i, x_j), x in {0, 1}.

    Args:
        unary0, unary1: [N] costs of x_i = 0 and x_i = 1.
        i, j: [E] int edge endpoints (any orientation, i != j).
        A, B, C, D: [E] pairwise costs theta(0,0), theta(0,1), theta(1,0), theta(1,1).

    Returns:
        (x [N] bool, energy float, backend str).

    Raises:
        ValueError for a non-submodular term (B + C < A + D - tol) or self loops.
    """
    N = len(unary0)
    i = np.asarray(i, dtype=np.int64)
    j = np.asarray(j, dtype=np.int64)
    A, B, C, D = (np.asarray(a, dtype=np.float64) for a in (A, B, C, D))
    if (i == j).any():
        raise ValueError("self loops are not allowed")
    lam = B + C - A - D
    if (lam < -tol).any():
        raise ValueError("non-submodular pairwise term (B + C < A + D)")
    lam = np.maximum(lam, 0.0)
    u1 = np.asarray(unary1, dtype=np.float64).copy()
    u0 = np.asarray(unary0, dtype=np.float64).copy()
    const = float(A.sum())
    np.add.at(u1, i, C - A)
    np.add.at(u1, j, D - C)
    # make terminal capacities non-negative: subtract the smaller unary (a constant)
    m = np.minimum(u0, u1)
    const += float(m.sum())
    c_src = u1 - m          # s -> i, cut when x_i = 1 (i on the sink side)
    c_snk = u0 - m          # i -> t, cut when x_i = 0
    s, t = N, N + 1
    nodes = np.arange(N)
    tu = np.concatenate([np.full(N, s), nodes])
    tv = np.concatenate([nodes, np.full(N, t)])
    tc = np.concatenate([c_src, c_snk])
    keep = tc > 0
    eu = np.concatenate([tu[keep], i[lam > 0]])
    ev = np.concatenate([tv[keep], j[lam > 0]])
    cuv = np.concatenate([tc[keep], lam[lam > 0]])
    cvu = np.zeros(len(cuv))
    flow, side, backend = maxflow(N + 2, eu, ev, cuv, cvu, s, t)
    x = ~side[:N]
    energy = binary_energy(x, unary0, unary1, i, j, A, B, C, D)
    # the cut value plus the constant is the minimum energy (consistency check)
    if abs(energy - (flow + const)) > 1e-6 * max(1.0, abs(energy)):
        raise RuntimeError("min-cut value {} + {} disagrees with the energy {} of its labelling".format(
            flow, const, energy))
    return x, energy, backend


def binary_energy(x, unary0, unary1, i, j, A, B, C, D):
    """Energy of a binary labelling x [N] bool (same terms as solve_binary_submodular)."""
    x = np.asarray(x, dtype=bool)
    e = float(np.where(x, unary1, unary0).sum())
    xi, xj = x[i], x[j]
    pw = np.where(~xi & ~xj, A, np.where(~xi & xj, B, np.where(xi & ~xj, C, D)))
    return e + float(np.sum(pw))


def potts_energy(labels, unary, i, j, W):
    """E(y) = sum_i unary[i, y_i] + sum_e W_e [y_i != y_j]."""
    y = np.asarray(labels, dtype=np.int64)
    return float(unary[np.arange(len(y)), y].sum() + np.sum(np.asarray(W)[y[i] != y[j]]))


def expansion_move(labels, alpha, unary, i, j, W):
    """Optimal alpha-expansion move: (new labels, energy, backend)."""
    y = np.asarray(labels, dtype=np.int64)
    u0 = unary[np.arange(len(y)), y]
    u1 = unary[:, alpha]
    yi, yj = y[i], y[j]
    A = W * (yi != yj)
    B = W * (yi != alpha)
    C = W * (alpha != yj)
    D = np.zeros(len(W))
    x, _, backend = solve_binary_submodular(u0, u1, i, j, A, B, C, D)
    new = np.where(x, alpha, y)
    return new, potts_energy(new, unary, i, j, W), backend


def alpha_expansion(unary, i, j, W, init=None, max_sweeps=10, rel_tol=1e-9, log=None):
    """Potts alpha-expansion.

    Args:
        unary: [N, L] finite costs.
        i, j: [E] edges; W: [E] >= 0 Potts weights (lambda already applied).
        init: [N] initial labels (default: argmin unary).
        max_sweeps: bound on sweeps over all labels.

    Returns:
        (labels [N] int64, info dict: energies per accepted move, sweeps,
        converged flag, backend).
    """
    unary = np.asarray(unary, dtype=np.float64)
    if not np.all(np.isfinite(unary)):
        raise ValueError("unary costs must be finite (clamp seeds with a large finite cost)")
    W = np.asarray(W, dtype=np.float64)
    if (W < 0).any() or not np.all(np.isfinite(W)):
        raise ValueError("Potts weights must be finite and >= 0")
    N, L = unary.shape
    y = np.argmin(unary, axis=1) if init is None else np.asarray(init, dtype=np.int64).copy()
    E = potts_energy(y, unary, i, j, W)
    hist = [E]
    backend = None
    converged = False
    sweeps = 0
    for sweeps in range(1, max_sweeps + 1):
        improved = False
        for a in range(L):
            new, E2, backend = expansion_move(y, a, unary, i, j, W)
            if E2 > E + 1e-9 * max(1.0, abs(E)):
                raise RuntimeError("expansion move increased the energy ({} -> {})".format(E, E2))
            if E2 < E - rel_tol * max(1.0, abs(E)):
                y, E = new, E2
                hist.append(E)
                improved = True
        if log:
            log("[graph-cut] sweep {}: energy {:.6g}".format(sweeps, E))
        if not improved:
            converged = True
            break
    return y, {"energies": hist, "sweeps": sweeps, "converged": converged, "backend": backend,
               "final_energy": E}


def exhaustive_potts(unary, i, j, W):
    """Global minimum of the Potts energy by enumeration (tests only; L^N labellings)."""
    N, L = unary.shape
    best, best_y = np.inf, None
    for y in itertools.product(range(L), repeat=N):
        e = potts_energy(np.array(y), unary, i, j, W)
        if e < best - 1e-12:
            best, best_y = e, np.array(y)
    return best_y, best


def clamp_unary(unary, seeds, seed_labels, i, j, W):
    """Unary costs with seed nodes clamped to their label by a large FINITE cost.

    Every non-seed label of seed node n gets the extra cost
        big_n = 1 + range_l unary[n, l] + sum of the Potts weights incident to n,
    so moving a seed away from its label always costs more than it can save
    (its own unary range plus all its pairwise terms): an optimal labelling,
    and every optimal expansion move started from the seed label, keeps it.

    Args:
        unary: [N, L]; seeds: [N] bool; seed_labels: [N] int (used where seeds).
        i, j, W: the graph's edges and Potts weights.

    Returns:
        new [N, L] costs (the seed label's cost unchanged).
    """
    u = np.array(unary, dtype=np.float64, copy=True)
    deg = np.zeros(len(u))
    np.add.at(deg, i, W)
    np.add.at(deg, j, W)
    big = 1.0 + np.ptp(u, axis=1) + deg
    idx = np.nonzero(seeds)[0]
    mask = np.ones((len(idx), u.shape[1]), dtype=bool)
    mask[np.arange(len(idx)), np.asarray(seed_labels)[idx]] = False
    u[idx] = u[idx] + mask * big[idx, None]
    return u


def local_flip_margin(labels, unary, i, j, W):
    """Energy increase of the best single-node label change, per node ([N]).

    A small margin means the node's label is weakly determined (ambiguous):
    another label is almost as good given its neighbours. It is a local
    sensitivity, not a probability.
    """
    y = np.asarray(labels, dtype=np.int64)
    N, L = unary.shape
    # pairwise cost of each candidate label at each node: sum_j W_ij [l != y_j]
    deg = np.zeros(N)
    np.add.at(deg, i, W)
    np.add.at(deg, j, W)
    same = np.zeros((N, L))
    for a in range(L):
        np.add.at(same[:, a], i, W * (y[j] == a))
        np.add.at(same[:, a], j, W * (y[i] == a))
    pw = deg[:, None] - same
    local = unary + pw
    cur = local[np.arange(N), y]
    local[np.arange(N), y] = np.inf
    return local.min(axis=1) - cur
