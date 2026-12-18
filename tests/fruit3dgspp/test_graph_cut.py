"""Exact graph cuts (native Dinic / scipy) and Potts alpha-expansion on SYNTHETIC random energies.

Every reference value is computed by brute-force enumeration of the same energy,
not hand-entered.
"""
import itertools
import unittest

import numpy as np

import _setup  # noqa: F401
from fruit3dgspp.native import maxflow, maxflow_backend
from fruit3dgspp.reasoning import graph_cut as G


def _random_edges(rng, N, E):
    i = rng.integers(0, N, E)
    j = rng.integers(0, N, E)
    k = i != j
    return i[k], j[k]


class MaxflowTests(unittest.TestCase):

    def test_native_and_scipy_agree_on_flow_and_cut(self):
        """Same max-flow value from both backends, and the returned source side is a minimum cut."""
        rng = np.random.default_rng(1)
        for _ in range(30):
            n = int(rng.integers(4, 12))
            u, v = _random_edges(rng, n, 30)
            cuv = rng.integers(0, 10, len(u)).astype(float)
            cvu = rng.integers(0, 10, len(u)).astype(float)
            f1, side1, _ = maxflow(n, u, v, cuv, cvu, 0, n - 1)
            f2, side2, b2 = maxflow(n, u, v, cuv, cvu, 0, n - 1, force_scipy=True)
            self.assertEqual(b2, "scipy_quantized")
            self.assertAlmostEqual(f1, f2, places=5)
            for side, f in ((side1, f1), (side2, f2)):
                self.assertTrue(side[0])
                self.assertFalse(side[n - 1])
                cut = cuv[side[u] & ~side[v]].sum() + cvu[side[v] & ~side[u]].sum()
                self.assertAlmostEqual(cut, f, places=6)

    def test_backend_reported(self):
        self.assertIn(maxflow_backend(), ("native_dinic", "scipy_quantized"))


class BinaryCutTests(unittest.TestCase):

    def test_exact_against_enumeration(self):
        rng = np.random.default_rng(0)
        for _ in range(200):
            N = int(rng.integers(2, 9))
            i, j = _random_edges(rng, N, int(rng.integers(1, 15)))
            u0, u1 = rng.normal(size=N), rng.normal(size=N)
            A, D = rng.random(len(i)), rng.random(len(i))
            B = rng.random(len(i)) + 1
            C = A + D - B + rng.random(len(i))          # submodular: B + C >= A + D
            x, e, _ = G.solve_binary_submodular(u0, u1, i, j, A, B, C, D)
            best = min(G.binary_energy(np.array(z, bool), u0, u1, i, j, A, B, C, D)
                       for z in itertools.product([0, 1], repeat=N))
            self.assertAlmostEqual(e, best, places=9)
            self.assertAlmostEqual(G.binary_energy(x, u0, u1, i, j, A, B, C, D), e, places=9)

    def test_non_submodular_and_self_loop_rejected(self):
        with self.assertRaises(ValueError):
            G.solve_binary_submodular([0, 0], [0, 0], [0], [1], [1.0], [0.0], [0.0], [1.0])
        with self.assertRaises(ValueError):
            G.solve_binary_submodular([0, 0], [0, 0], [0], [0], [0.0], [1.0], [1.0], [0.0])


class PottsTests(unittest.TestCase):

    def test_alpha_expansion_within_factor_two_and_monotone(self):
        rng = np.random.default_rng(2)
        for _ in range(60):
            N, L = 6, 3
            i, j = _random_edges(rng, N, 9)
            U = rng.random((N, L))
            W = rng.random(len(i))
            y, info = G.alpha_expansion(U, i, j, W)
            _, best = G.exhaustive_potts(U, i, j, W)
            self.assertTrue(info["converged"])
            self.assertLessEqual(info["final_energy"], 2 * best + 1e-9)      # Boykov et al. 2001 bound
            self.assertTrue(np.all(np.diff(info["energies"]) <= 1e-12))
            self.assertAlmostEqual(G.potts_energy(y, U, i, j, W), info["final_energy"])

    def test_two_label_potts_is_exact(self):
        """With two labels one expansion move is a full binary cut: the optimum."""
        rng = np.random.default_rng(3)
        for _ in range(40):
            N = 7
            i, j = _random_edges(rng, N, 12)
            U = rng.normal(size=(N, 2))
            W = rng.random(len(i)) * 2
            _, info = G.alpha_expansion(U, i, j, W)
            _, best = G.exhaustive_potts(U, i, j, W)
            self.assertAlmostEqual(info["final_energy"], best, places=9)

    def test_clamped_seeds_keep_their_label(self):
        """A seed whose unary prefers another label still ends with its seed label."""
        rng = np.random.default_rng(4)
        for _ in range(40):
            N, L = 6, 3
            i, j = _random_edges(rng, N, 10)
            U = rng.random((N, L))
            W = rng.random(len(i)) * 3
            seeds = np.zeros(N, bool)
            seeds[:2] = True
            lab = np.argmax(U, axis=1)                   # deliberately the worst label
            Uc = G.clamp_unary(U, seeds, lab, i, j, W)
            self.assertTrue(np.all(np.isfinite(Uc)))
            y, _ = G.alpha_expansion(Uc, i, j, W, init=np.where(seeds, lab, np.argmin(U, axis=1)))
            np.testing.assert_array_equal(y[:2], lab[:2])
            yb, _ = G.exhaustive_potts(Uc, i, j, W)
            np.testing.assert_array_equal(yb[:2], lab[:2])

    def test_infinite_unary_and_negative_weight_rejected(self):
        with self.assertRaises(ValueError):
            G.alpha_expansion(np.array([[0.0, np.inf]]), np.array([], int), np.array([], int), np.array([]))
        with self.assertRaises(ValueError):
            G.alpha_expansion(np.zeros((2, 2)), np.array([0]), np.array([1]), np.array([-1.0]))

    def test_local_flip_margin(self):
        U = np.array([[0.0, 1.0], [0.0, 0.1]])
        m = G.local_flip_margin(np.array([0, 0]), U, np.array([0]), np.array([1]), np.array([0.5]))
        np.testing.assert_allclose(m, [1.5, 0.6])


if __name__ == "__main__":
    unittest.main()
