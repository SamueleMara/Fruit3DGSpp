"""Fruit instances and physical geometry (Phase V) on SYNTHETIC surface samples.

Points are noisy samples of hand-specified spheres / ellipsoids / planes (1%
of the radius); the graph is built with the production object-graph functions
(edge_cues, edge_affinity, boundary_evidence) on a kNN graph. Expected values
are the known generating shapes, never fitted outputs.
"""
import copy
import unittest

import numpy as np
from scipy.spatial import cKDTree

import _setup  # noqa: F401
from fruit3dgspp.config import DEFAULTS
from fruit3dgspp.geometry import object_graph as OG
from fruit3dgspp.reasoning import fruit_objects as FO

OC = copy.deepcopy(DEFAULTS["objects"])
GC = copy.deepcopy(DEFAULTS["object_graph"])


def _surface(axes, n, rng, center=(0, 0, 0), mask=None, noise=0.01):
    """n noisy samples of an axis-aligned ellipsoid surface (+ outward normals), optionally masked directions."""
    axes = np.asarray(axes, float)
    v = rng.normal(size=(n * 6, 3))
    v /= np.linalg.norm(v, axis=1, keepdims=True)
    if mask is not None:
        v = v[mask(v)]
    v = v[:n]
    nrm = v / axes
    nrm /= np.linalg.norm(nrm, axis=1, keepdims=True)
    return np.asarray(center, float) + v * axes + noise * axes.mean() * rng.normal(size=v.shape), nrm


def _graph(P, normals, k=10):
    """Mutual-free kNN graph capped at 3 x local spacing; production cues, affinity and boundary status."""
    d, idx = cKDTree(P).query(P, k=k + 1)
    h = np.median(d[:, 1:], axis=1)
    i = np.repeat(np.arange(len(P)), k)
    j = idx[:, 1:].ravel()
    dd = d[:, 1:].ravel()
    keep = dd <= 3 * np.sqrt(h[i] * h[j])
    key = np.unique(np.minimum(i, j)[keep] * len(P) + np.maximum(i, j)[keep])
    i, j = key // len(P), key % len(P)
    cov = np.eye(3)[None] * ((0.5 * h) ** 2)[:, None, None]
    g = {"i": i, "j": j, "node_h": h, "rgb": np.zeros(len(i)), "plane": np.zeros(len(i)),
         "plane_valid": np.zeros(len(i), bool)}
    cues = OG.edge_cues(g, P, cov, normals, np.ones(len(P), bool), GC)
    w, _ = OG.edge_affinity(cues, GC)
    status, _, _ = OG.boundary_evidence(cues, GC)
    return i, j, w, status


def _extract(P, normals):
    i, j, w, st = _graph(P, normals)
    return FO.extract_objects(P, normals, np.ones(len(P), bool), i, j, w, st, OC, seed=0)


def _visible(P, center):
    """Drop samples inside another body (not observable surface)."""
    return np.linalg.norm(P - np.asarray(center), axis=1) >= 0.995


class ShapeFitTests(unittest.TestCase):

    def test_sphere_and_its_caps_select_the_sphere(self):
        rng = np.random.default_rng(0)
        for mask in (None, lambda v: v[:, 2] > 0, lambda v: v[:, 2] > 0.5):
            P, _ = _surface([1, 1, 1], 600, rng, mask=mask)
            sh = FO.fit_shape(P, OC)
            self.assertEqual(sh["model"], "sphere")         # BIC: no real elongation to explain
            np.testing.assert_allclose(sh["sphere"]["center"], 0, atol=0.02)
            self.assertAlmostEqual(sh["sphere"]["radius"], 1.0, delta=0.02)

    def test_spheroid_axes_from_full_and_half_views(self):
        rng = np.random.default_rng(1)
        for mask in (None, lambda v: v[:, 1] > 0):
            P, _ = _surface([1.25, 1, 1], 800, rng, mask=mask)
            sh = FO.fit_shape(P, OC)
            self.assertEqual(sh["model"], "ellipsoid")
            np.testing.assert_allclose(sh["ellipsoid"]["axes"], [1.25, 1, 1], atol=0.03)
            np.testing.assert_allclose(sh["ellipsoid"]["center"], 0, atol=0.03)

    def test_triaxial_ellipsoid(self):
        P, _ = _surface([1.3, 1.0, 0.8], 1000, np.random.default_rng(2))
        sh = FO.fit_shape(P, OC)
        self.assertEqual(sh["model"], "ellipsoid")
        np.testing.assert_allclose(sh["ellipsoid"]["axes"], [1.3, 1.0, 0.8], atol=0.02)

    def test_small_cap_of_a_spheroid_is_not_an_ellipsoid(self):
        """Coverage below min_coverage_ellipsoid: the elongation is not identifiable, no ellipsoid reported."""
        P, _ = _surface([1.25, 1, 1], 800, np.random.default_rng(3), mask=lambda v: v[:, 1] > 0.5)
        sh = FO.fit_shape(P, OC)
        self.assertLess(sh["coverage"], OC["min_coverage_ellipsoid"])
        self.assertNotEqual(sh["model"], "ellipsoid")

    def test_plane_has_no_shape(self):
        rng = np.random.default_rng(4)
        P = np.c_[rng.random((500, 2)) * 2, 0.002 * rng.normal(size=500)]
        self.assertEqual(FO.fit_shape(P, OC)["model"], "observed_only")


class ExtractionTests(unittest.TestCase):

    def _check_objects(self, res, P, centers, radius=1.0):
        obj = res["object_id"]
        self.assertEqual(res["info"]["objects"], len(centers))
        got = np.array([h[0] for h in res["hypotheses"]])
        for c in centers:
            k = int(np.argmin(np.linalg.norm(got - c, axis=1)))
            self.assertLess(np.linalg.norm(got[k] - c), 0.03)
            np.testing.assert_allclose(res["hypotheses"][k][2], radius, atol=0.03)
            # members of object k are the samples of that body
            near = np.linalg.norm(P - c, axis=1) < 1.05 * radius
            self.assertGreater(np.mean(obj[near] == k), 0.95)
        energies = [t["energy"] for t in res["trace"] if t["energy"] is not None]
        self.assertTrue(np.all(np.diff(energies) <= 1e-9))   # proposals only accepted when E decreases

    def test_two_separate_spheres(self):
        rng = np.random.default_rng(10)
        A, nA = _surface([1, 1, 1], 700, rng)
        B, nB = _surface([1, 1, 1], 700, rng, center=(3, 0, 0))
        P, N = np.vstack([A, B]), np.vstack([nA, nB])
        self._check_objects(_extract(P, N), P, [np.zeros(3), np.array([3.0, 0, 0])])

    def test_touching_spheres_are_two_objects(self):
        rng = np.random.default_rng(11)
        A, nA = _surface([1, 1, 1], 900, rng)
        B, nB = _surface([1, 1, 1], 900, rng, center=(2, 0, 0))
        keep_a, keep_b = _visible(A, (2, 0, 0)), _visible(B, (0, 0, 0))
        P, N = np.vstack([A[keep_a], B[keep_b]]), np.vstack([nA[keep_a], nB[keep_b]])
        self._check_objects(_extract(P, N), P, [np.zeros(3), np.array([2.0, 0, 0])])

    def test_disconnected_caps_of_one_sphere_are_one_object(self):
        """Front and back caps share no graph edge but one physical centre: one object, not two."""
        P, N = _surface([1, 1, 1], 900, np.random.default_rng(12), mask=lambda v: np.abs(v[:, 2]) > 0.6)
        i, j, _, _ = _graph(P, N)
        self.assertFalse(np.any(np.sign(P[i, 2]) != np.sign(P[j, 2])))      # really disconnected
        res = _extract(P, N)
        self.assertEqual(res["info"]["objects"], 1)
        self.assertTrue(np.all(res["object_id"] == 0))
        np.testing.assert_allclose(res["hypotheses"][0][0], 0, atol=0.03)

    def test_unequal_density_does_not_bias_the_centre(self):
        rng = np.random.default_rng(13)
        A, nA = _surface([1, 1, 1], 1500, rng, mask=lambda v: v[:, 0] > 0)
        B, nB = _surface([1, 1, 1], 150, rng, mask=lambda v: v[:, 0] <= 0)
        res = _extract(np.vstack([A, B]), np.vstack([nA, nB]))
        self.assertEqual(res["info"]["objects"], 1)
        np.testing.assert_allclose(res["hypotheses"][0][0], 0, atol=0.02)

    def test_planar_patch_creates_no_object(self):
        rng = np.random.default_rng(14)
        P = np.c_[rng.random((600, 2)) * 2, 0.002 * rng.normal(size=600)]
        res = _extract(P, np.tile([0, 0, 1.0], (600, 1)))
        self.assertEqual(res["info"]["objects"], 0)
        self.assertTrue(np.all(res["object_id"] == -1))               # unresolved, nothing invented


class AssignmentTests(unittest.TestCase):

    def test_expansion_matches_exhaustive_with_one_hypothesis(self):
        """One hypothesis + unresolved = two labels: alpha-expansion is exact for the assignment energy."""
        rng = np.random.default_rng(20)
        cfg = dict(OC, model_cost=0.0)
        for _ in range(30):
            K = 6
            U = rng.random((K, 2)) * 5
            fi, fj = np.array([0, 1, 2, 3, 4]), np.array([1, 2, 3, 4, 5])
            B = rng.random(5) * 2
            a, _ = FO.assign_fragments(U, fi, fj, B, cfg)
            _, best = FO.exhaustive_assignment(U, fi, fj, B, cfg)
            self.assertAlmostEqual(FO.total_energy(a, U, fi, fj, B, cfg), best, places=9)

    def test_fragment_graph_sums_interface_affinity(self):
        frag = np.array([0, 0, 1, 1, 2])
        i, j, w = np.array([0, 1, 1, 3, 0]), np.array([2, 3, 0, 4, 1]), np.array([0.5, 0.25, 1.0, 2.0, 7.0])
        fi, fj, B = FO.fragment_graph(frag, 3, i, j, w)
        np.testing.assert_array_equal(fi, [0, 1])
        np.testing.assert_array_equal(fj, [1, 2])
        np.testing.assert_allclose(B, [0.75, 2.0])


if __name__ == "__main__":
    unittest.main()
