"""Boundary graph (Phase IV) and seeded four-class extraction on SYNTHETIC point sets and chain graphs.

All geometry is hand-placed; the tests check the rules of the boundary graph
(capped covariances, missing cues, the two-cue hard boundary, colour never a
cut on its own, reference cuts on label sets) and of the seeded Potts
extraction (hard edges removed, clamped seeds, explicit unresolved reasons).
"""
import copy
import unittest

import numpy as np

import _setup  # noqa: F401
from fruit3dgspp.config import DEFAULTS
from fruit3dgspp.geometry import object_graph as OG
from fruit3dgspp.reasoning import object_segmentation as OS

OGC = copy.deepcopy(DEFAULTS["object_graph"])
OSC = copy.deepcopy(DEFAULTS["object_segmentation"])


def _cues(E, **over):
    """Cue dict with every cue available and continuous, overridden per name by (values, valid)."""
    c = {"m": (np.zeros(E), np.ones(E, bool)), "v": (np.zeros(E), np.ones(E, bool)),
         "rgb": (np.zeros(E), np.ones(E, bool)), "plane": (np.zeros(E), np.ones(E, bool)),
         "k": (np.zeros(E), np.ones(E, bool))}
    c.update(over)
    return c


class CovarianceTests(unittest.TestCase):

    def test_capping_prevents_an_elongated_bridge(self):
        """Two points 1.0 apart; a huge Gaussian elongated along the gap makes it look short unless capped."""
        means = np.array([[0.0, 0, 0], [1.0, 0, 0]])
        big = np.diag([100.0, 1e-4, 1e-4])
        cov = np.stack([big, big])
        h = np.array([0.1, 0.1])
        i, j = np.array([0]), np.array([1])
        raw = OG.mahalanobis_gap(means, cov, i, j, h)[0]
        capped = OG.mahalanobis_gap(means, OG.capped_covariance(cov, h, 0.05, 1.0), i, j, h)[0]
        self.assertLess(raw, 0.1)                       # uncapped: the gap is "within" the Gaussian
        self.assertGreater(capped, OGC["m_boundary"])   # capped at the spacing: a real gap
        # a degenerate flat Gaussian is floored (no infinite distance for a tiny step)
        flat = np.stack([np.diag([1e-12] * 3)] * 2)
        step = OG.mahalanobis_gap(np.array([[0, 0, 0], [0.01, 0, 0]]), OG.capped_covariance(flat, h, 0.05, 1.0),
                                  i, j, h)[0]
        self.assertTrue(np.isfinite(step))
        self.assertAlmostEqual(step, 0.01 / np.sqrt(2 * 0.005 ** 2 + (1e-3 * 0.1) ** 2), places=6)

    def test_capped_covariance_keeps_axes(self):
        R = np.linalg.qr(np.random.default_rng(0).normal(size=(3, 3)))[0]
        C = R @ np.diag([4.0, 1e-3, 1e-8]) @ R.T
        out = OG.capped_covariance(C[None], np.array([1.0]), 0.05, 1.0)[0]
        np.testing.assert_allclose(np.sort(np.linalg.eigvalsh(out)), [0.05 ** 2, 0.05 ** 2, 1.0], rtol=1e-6)
        np.testing.assert_allclose(out @ R[:, 0], R[:, 0], rtol=1e-6, atol=1e-9)


class BoundaryTests(unittest.TestCase):

    def test_one_cue_is_weak_two_are_hard(self):
        E = 4
        m = np.array([0.0, 5.0, 5.0, 0.0])
        k = np.array([0.0, 0.0, -0.5, 0.0])
        st, flags, _ = OG.boundary_evidence(_cues(E, m=(m, np.ones(E, bool)), k=(k, np.ones(E, bool))), OGC)
        np.testing.assert_array_equal(st[:3], [0, 1, 2])
        self.assertTrue(flags["m"][1] and flags["k"][2])

    def test_rgb_alone_is_never_a_boundary(self):
        E = 3
        st, flags, _ = OG.boundary_evidence(_cues(E, rgb=(np.array([0.0, 50.0, 1e6]), np.ones(E, bool))), OGC)
        np.testing.assert_array_equal(st, [0, 0, 0])
        self.assertNotIn("rgb", flags)

    def test_dino_quantile_flags_outliers_not_ties(self):
        """Regression: a constant DINO cue flagged EVERY edge (val >= its own quantile)."""
        E = 10
        st, flags, _ = OG.boundary_evidence(_cues(E, v=(np.full(E, 0.3), np.ones(E, bool))), OGC)
        self.assertFalse(flags["v"].any())
        v = np.zeros(E)
        v[7] = 1.0
        st, flags, _ = OG.boundary_evidence(_cues(E, v=(v, np.ones(E, bool))), OGC)
        np.testing.assert_array_equal(np.nonzero(flags["v"])[0], [7])
        self.assertEqual(st[7], 1)                         # one cue: weak, not hard

    def test_missing_normals_are_missing_not_negative(self):
        E = 2
        cues = _cues(E, k=(np.array([-5.0, -5.0]), np.array([False, False])),
                     m=(np.zeros(E), np.ones(E, bool)))
        st, flags, _ = OG.boundary_evidence(cues, OGC)
        self.assertFalse(flags["k"].any())
        np.testing.assert_array_equal(st, [0, 0])
        w, _ = OG.edge_affinity(cues, OGC)
        np.testing.assert_allclose(w, 1.0)                # an unavailable cue adds nothing

    def test_no_available_cue_is_no_evidence(self):
        E = 2
        off = (np.zeros(E), np.zeros(E, bool))
        st, _, _ = OG.boundary_evidence({"m": off, "k": off}, OGC)
        np.testing.assert_array_equal(st, [-1, -1])

    def test_free_space_needs_two_views_and_a_second_cue(self):
        E = 3
        free = (np.array([1.0, 2.0, 2.0]), np.ones(E, bool))
        m = (np.array([5.0, 0.0, 5.0]), np.ones(E, bool))
        st, _, _ = OG.boundary_evidence(_cues(E, free=free, m=m), OGC)
        np.testing.assert_array_equal(st, [1, 1, 2])

    def test_affinity_is_median_scaled_and_bounded(self):
        E = 5
        m = np.array([0.0, 1.0, 2.0, 3.0, 4.0])
        w, diag = OG.edge_affinity(_cues(E, m=(m, np.ones(E, bool))), OGC)
        self.assertAlmostEqual(diag["scales"]["m"], 2.5)
        np.testing.assert_allclose(w, np.exp(-m / 2.5))
        self.assertTrue(np.all((w > 0) & (w <= 1)))

    def test_reference_flags_use_label_sets(self):
        """{fruit} vs {non_target} are disjoint (cut); {non_target} vs {leaf} overlap (no cut)."""
        sets = [(1,), (0, 2, 3), (2,)]
        i, j = np.array([0, 1, 0, 3]), np.array([1, 2, 3, 4])
        front = np.array([True, True, True, True, False])
        pix = np.array([0, 1, 2, -1, 0])
        flag, avail = OG.reference_boundary_flags(i, j, front, pix, sets)
        np.testing.assert_array_equal(avail, [True, True, False, False])
        np.testing.assert_array_equal(flag, [True, False, False, False])

    def test_components_and_dilation(self):
        i, j = np.array([0, 1, 3]), np.array([1, 2, 4])
        lab, n = OG.components(5, i, j, np.array([True, True, True, True, False]))
        np.testing.assert_array_equal(lab, [0, 0, 0, 1, -1])
        self.assertEqual(n, 2)
        np.testing.assert_array_equal(OG.hop_dilate(5, i, j, np.array([1, 0, 0, 0, 0], bool), 1),
                                      [True, True, False, False, False])


def _chain(n, start):
    return np.arange(start, start + n - 1), np.arange(start + 1, start + n)


class SeededPottsTests(unittest.TestCase):

    def _scene(self):
        """Fruit chain 0-9 (node 4 without a valid feature) -- leaf chain 10-19, joined by edge 9-10;
        an isolated weak-fruit chain 20-24 (no seed); a far unknown chain 25-29 outside the ROI."""
        N = 30
        P = np.zeros((N, 4))
        P[:10] = [0.03, 0.9, 0.04, 0.03]
        P[10:20] = [0.03, 0.04, 0.9, 0.03]
        P[20:25] = [0.2, 0.6, 0.1, 0.1]
        P[25:30] = [0.3, 0.05, 0.35, 0.3]
        valid = np.ones(N, bool)
        valid[4] = False
        P[4] = np.nan
        n_views = np.full(N, 3)
        n_views[4] = 0
        cls = np.argmax(np.nan_to_num(P), axis=1)
        cls[[4]] = -1
        cls[20:30] = -1                                     # low margin / ambiguous by status
        ii, jj = [], []
        for start, n in ((0, 10), (10, 10), (20, 5), (25, 5)):
            a, b = _chain(n, start)
            ii.append(a)
            jj.append(b)
        ii.append([9])
        jj.append([10])
        i, j = np.concatenate(ii), np.concatenate(jj)
        w = np.ones(len(i))
        status = np.zeros(len(i), np.int8)
        return P, cls, valid, n_views, i, j, w, status

    def test_unsupported_node_inside_a_seeded_component_is_accepted(self):
        P, cls, valid, nv, i, j, w, st = self._scene()
        lab, reason, info = OS.seeded_potts(P, cls, valid, nv, i, j, w, st, OSC)
        np.testing.assert_array_equal(lab[:10], 1)          # node 4 filled by its fruit neighbours
        np.testing.assert_array_equal(lab[10:20], 2)
        self.assertEqual(info["backend"] in ("native_dinic", "scipy_quantized"), True)
        self.assertTrue(np.all(np.diff(info["energies"]) <= 1e-12))

    def test_seedless_component_and_outside_roi_stay_unresolved(self):
        P, cls, valid, nv, i, j, w, st = self._scene()
        lab, reason, info = OS.seeded_potts(P, cls, valid, nv, i, j, w, st, OSC)
        np.testing.assert_array_equal(lab[20:25], -1)
        np.testing.assert_array_equal(reason[20:25], 2)     # seedless (P = 0.6 < seed_min_prob)
        np.testing.assert_array_equal(reason[25:30], 4)     # outside the ROI, unknown by status
        self.assertEqual(info["unresolved"]["seedless_component"], 5)

    def test_featureless_node_outside_the_graph_is_insufficient_support(self):
        P, cls, valid, nv, i, j, w, st = self._scene()
        P = np.vstack([P, np.full((1, 4), np.nan)])
        cls, valid, nv = np.append(cls, -1), np.append(valid, False), np.append(nv, 0)
        lab, reason, _ = OS.seeded_potts(P, cls, valid, nv, i, j, w, st, OSC)     # node 30 has no edge
        self.assertEqual((lab[30], reason[30]), (-1, 1))

    def test_hard_edge_is_removed_not_negative(self):
        """With the joining edge hard, a fruit chain end with leaf-leaning P stays leaf only if seeded."""
        P, cls, valid, nv, i, j, w, st = self._scene()
        st[-1] = 2
        lab, reason, info = OS.seeded_potts(P, cls, valid, nv, i, j, w, st, OSC)
        self.assertEqual(info["hard_edges_removed"], 1)
        np.testing.assert_array_equal(lab[:10], 1)
        np.testing.assert_array_equal(lab[10:20], 2)

    def test_clamped_seed_survives_strong_neighbours(self):
        """A single fruit seed inside a long leaf chain with heavy Potts weights keeps its seed label."""
        N = 7
        P = np.tile([0.02, 0.02, 0.94, 0.02], (N, 1))
        P[3] = [0.02, 0.94, 0.02, 0.02]
        cls = np.argmax(P, 1)
        i, j = _chain(N, 0)
        cfg = dict(OSC, **{"lambda": 50.0})
        lab, reason, _ = OS.seeded_potts(P, cls, np.ones(N, bool), np.full(N, 5), i, j, np.ones(N - 1),
                                         np.zeros(N - 1, np.int8), cfg)
        self.assertEqual(lab[3], 1)
        self.assertEqual(reason[3], 0)

    def test_node_id_permutation_gives_the_same_labelling(self):
        P, cls, valid, nv, i, j, w, st = self._scene()
        lab, reason, _ = OS.seeded_potts(P, cls, valid, nv, i, j, w, st, OSC)
        perm = np.random.default_rng(5).permutation(len(P))
        inv = np.argsort(perm)                     # new id of old node k is inv[k]
        lab2, reason2, _ = OS.seeded_potts(P[perm], cls[perm], valid[perm], nv[perm], inv[i], inv[j], w, st, OSC)
        np.testing.assert_array_equal(lab2[inv], lab)
        np.testing.assert_array_equal(reason2[inv], reason)

    def test_p6a_components_cut_at_hard_edges(self):
        i, j = np.array([0, 1, 2, 3]), np.array([1, 2, 3, 4])
        st = np.array([0, 0, 2, 0], np.int8)
        lab = OS.boundary_filtered_components(5, i, j, st, np.ones(5, bool), 2)
        np.testing.assert_array_equal(lab, [0, 0, 0, 1, 1])
        lab = OS.boundary_filtered_components(5, i, j, st, np.ones(5, bool), 3)
        np.testing.assert_array_equal(lab, [0, 0, 0, -1, -1])

    def test_unaries_and_reliability(self):
        r = OS.reliability([True, True, False], [0, 2, 9], 2.0)
        np.testing.assert_allclose(r, [0.0, 0.5, 0.0])
        U = OS.semantic_unaries(np.array([[0.5, 0.5], [np.nan, np.nan], [1.0, 0.0]]), [1.0, 1.0, 1.0], 1e-4)
        np.testing.assert_allclose(U[0], [np.log(2)] * 2)
        np.testing.assert_allclose(U[1], 0.0)
        self.assertAlmostEqual(U[2, 1], -np.log(1e-4))


if __name__ == "__main__":
    unittest.main()
