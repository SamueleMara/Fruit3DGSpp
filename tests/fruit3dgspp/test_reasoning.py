"""Query, graph, diffusion and instance baselines (spec tests 6, 8, 9, 10).

All inputs are SYNTHETIC fixtures (hand-made points, features and scores).
"""
import unittest

import numpy as np

import _setup  # noqa: F401
from fruit3dgspp.config import load_config
from fruit3dgspp.contracts import GaussianFeatureField, TextEmbeddings
from fruit3dgspp.features.query import (AMBIGUOUS, BACKGROUND_SEED, FOREGROUND_SEED, UNKNOWN, query_field,
                                        relevance_scores)
from fruit3dgspp.geometry.neighbors import knn, radius_knn_edges
from fruit3dgspp.geometry.surface_support import pca_normals
from fruit3dgspp.reasoning.graph import edge_affinities, laplacian
from fruit3dgspp.reasoning.instance import (candidates_from_refined, connected_component_instances,
                                            hdbscan_instances, renumber)
from fruit3dgspp.reasoning.semantic import SolverError, diffuse


def _unit(v):
    v = np.asarray(v, dtype=np.float64)
    return v / np.linalg.norm(v, axis=-1, keepdims=True)


class QueryTests(unittest.TestCase):

    def setUp(self):
        self.text = _unit([[1, 0, 0], [0, 1, 0], [0, 0, 1]])   # lemon, leaf, branch
        self.feats = _unit([[1, 0.1, 0], [0.1, 1, 0], [0.5, 0.5, 0], [1, 1, 1]]).astype(np.float32)
        self.valid = np.array([True, True, True, False])

    def test_scores_states_and_unknown(self):
        r = relevance_scores(self.feats, self.valid, self.text, [0], [1, 2], temperature=0.07, seed_margin=0.05)
        self.assertEqual(list(r["state"]), [FOREGROUND_SEED, BACKGROUND_SEED, AMBIGUOUS, UNKNOWN])
        self.assertTrue(np.isnan(r["p_target"][3]) and np.isnan(r["margin"][3]))
        self.assertGreater(r["p_target"][0], 0.5)
        np.testing.assert_allclose(r["cos"][0], self.feats[0] @ self.text.T, rtol=1e-6)

    def test_incompatible_space_and_missing_labels_raise(self):
        cfg = load_config(None)
        fld = GaussianFeatureField(self.feats, np.ones(4), np.ones(4, np.int32), np.zeros(4), self.valid,
                                   "raw_dinov3", "g", "c")
        text = TextEmbeddings(["lemon", "leaf", "branch"], self.text, "dino_txt")
        with self.assertRaises(ValueError):
            query_field(fld, text, ["lemon"], ["leaf"], cfg)               # raw visual vs text space
        fld.space_id = "dino_txt"
        with self.assertRaises(ValueError):
            query_field(fld, text, ["lemon"], ["sky"], cfg)                # no embedding for "sky"

    def test_no_seed_status_instead_of_forced_detection(self):
        cfg = load_config(None)
        feats = _unit([[0, 1, 0], [0, 0, 1]]).astype(np.float32)
        fld = GaussianFeatureField(feats, np.ones(2), np.ones(2, np.int32), np.zeros(2), np.ones(2, bool),
                                   "s", "g", "c")
        _, info = query_field(fld, TextEmbeddings(["lemon", "leaf", "branch"], self.text, "s"),
                              ["lemon"], ["leaf", "branch"], cfg)
        self.assertEqual(info["status"], "NO_SEEDS")


    def test_margin_sigmoid_fusion_and_seed_support(self):
        from fruit3dgspp.features.query import fuse_scale_cosines, margin_scores, query_fields
        cfg = load_config(None, ["query.score_mode=margin_sigmoid"])
        nan = np.nan
        c1 = np.array([[0.9, 0.2], [0.1, 0.8], [0.5, 0.45], [nan, nan]])
        c2 = np.array([[0.7, 0.2], [nan, nan], [0.5, 0.45], [nan, nan]])
        fused, n = fuse_scale_cosines([c1, c2])
        np.testing.assert_allclose(fused[:3], [[0.8, 0.2], [0.1, 0.8], [0.5, 0.45]], atol=1e-6)  # missing scale skipped
        self.assertEqual(list(n), [2, 1, 2, 0])
        r = margin_scores(fused, n > 0, np.array([5, 5, 5, 0]), [0], [1], cfg["query"])
        np.testing.assert_allclose(r["margin"][:3], [0.6, -0.7, 0.05], atol=1e-6)
        np.testing.assert_allclose(r["p_target"][0], 1 / (1 + np.exp(-6.0)), rtol=1e-5)
        self.assertEqual(list(r["state"]), [FOREGROUND_SEED, BACKGROUND_SEED, AMBIGUOUS, UNKNOWN])
        low = margin_scores(fused, n > 0, np.array([1, 1, 1, 0]), [0], [1], cfg["query"])   # 1 view < min 2
        self.assertEqual(list(low["state"]), [AMBIGUOUS, AMBIGUOUS, AMBIGUOUS, UNKNOWN])
        raw = margin_scores(fused, n > 0, np.array([5, 5, 5, 0]), [0], [], cfg["query"])   # no competitors
        self.assertEqual(raw["mode"], "raw_cosine")
        self.assertFalse((raw["state"] == FOREGROUND_SEED).any())
        # two target descriptions are averaged; scale fields share the base space
        fld = GaussianFeatureField(self.feats, np.ones(4), np.full(4, 3, np.int32), np.zeros(4), self.valid,
                                   "dino_txt", "g", "c")
        fld2 = GaussianFeatureField(self.feats, np.ones(4), np.full(4, 3, np.int32), np.zeros(4), self.valid,
                                    "dino_txt.local2", "g", "c")
        text = TextEmbeddings(["lemon", "leaf", "branch"], self.text, "dino_txt")
        s, info = query_fields([fld, fld2], text, ["lemon", "branch"], ["leaf"], cfg)
        np.testing.assert_allclose(s["s_plus"][0], (self.feats[0] @ self.text[[0, 2]].T).mean(), rtol=1e-5)
        self.assertEqual(info["fusion"], "mean_valid_scales")
        _, info = query_fields([fld], text, ["leaf"], ["lemon", "branch"],
                               load_config(None, ["query.score_mode=margin_sigmoid", "query.positive_margin=5"]))
        self.assertEqual(info["status"], "no_supported_target")


class GraphTests(unittest.TestCase):

    def test_knn_drops_self_with_duplicates(self):
        pts = np.array([[0, 0, 0], [0, 0, 0], [1, 0, 0], [2, 0, 0]], dtype=float)
        d, idx = knn(pts, 2)
        for r in range(4):
            self.assertNotIn(r, idx[r])
        self.assertEqual(idx[0, 0], 1)
        self.assertEqual(d[0, 0], 0.0)

    def test_edges_symmetric_bounded_and_nonnegative(self):
        rng = np.random.default_rng(0)
        dense = rng.normal(size=(200, 3)) * 0.1
        far = np.array([[10.0, 0, 0]])                                     # isolated point
        pts = np.concatenate([dense, far])
        e = radius_knn_edges(pts, 8, radius_factor=3.0)
        self.assertTrue(np.all(e["i"] < e["j"]))                           # each undirected edge once
        key = e["i"] * len(pts) + e["j"]
        self.assertEqual(len(np.unique(key)), len(key))
        s = e["spacing"]
        self.assertTrue(np.all(e["d"] <= 3.0 * np.sqrt(s[e["i"]] * s[e["j"]]) + 1e-12))
        self.assertNotIn(200, set(e["i"]) | set(e["j"]))                   # no long-range link
        L, W = laplacian(len(pts), e["i"], e["j"], np.ones(len(e["i"])))
        self.assertEqual(abs(W - W.T).sum(), 0)
        np.testing.assert_allclose(np.asarray(L.sum(axis=1)).ravel(), 0, atol=1e-12)

    def test_missing_cues_are_disabled_not_negative(self):
        pts = np.array([[0, 0, 0], [0.1, 0, 0], [0.2, 0, 0]], dtype=float)
        e = radius_knn_edges(pts, 2, radius_factor=10.0)
        vis = _unit([[1, 0], [0, 1], [0, 1]])
        valid = np.array([True, False, True])
        w_geo, _ = edge_affinities(e, "geometry")
        w_vis, diag = edge_affinities(e, "geometry_visual", visual=vis, visual_valid=valid)
        has_invalid = ~(valid[e["i"]] & valid[e["j"]])
        np.testing.assert_allclose(w_vis[has_invalid], w_geo[has_invalid])  # factor 1 where a feature is missing
        self.assertTrue(np.all(w_vis >= 0) and np.all(np.isfinite(w_vis)))
        self.assertLess(diag["cue_active_fraction"]["v"], 1.0)

    def test_scale_has_no_dense_allocation(self):
        """60k points: a dense N x N float64 matrix would need ~29 GB; the peak
        traced Python allocation must stay far below one dense row block."""
        import tracemalloc
        from fruit3dgspp.geometry.neighbors import radius_knn_edges
        pts = np.random.default_rng(0).uniform(0, 10, (60000, 3))
        tracemalloc.start()
        e = radius_knn_edges(pts, 16, 3.0, False)
        peak = tracemalloc.get_traced_memory()[1]
        tracemalloc.stop()
        self.assertLess(peak, 500e6)                              # << 60000**2 * 8 bytes
        self.assertLessEqual(len(e["i"]), 60000 * 16)

    def test_pca_normals_of_a_plane(self):
        g = np.linspace(0, 1, 10)
        pts = np.stack(np.meshgrid(g, g), -1).reshape(-1, 2)
        pts = np.concatenate([pts, np.zeros((100, 1))], 1)
        _, idx = knn(pts, 8)
        n, planarity, rel = pca_normals(pts, idx, 0.3)
        np.testing.assert_allclose(np.abs(n[:, 2]), 1, atol=1e-6)
        self.assertTrue(rel.all())


class DiffusionTests(unittest.TestCase):

    def test_exact_chain_solution_with_hard_seeds(self):
        # chain 0-1-2, seeds: 0 fg, 2 bg; node 1 has prior 0.5 with confidence 1
        i, j, w = np.array([0, 1]), np.array([1, 2]), np.array([1.0, 1.0])
        prior = np.array([1.0, 0.8, 0.0])
        c = np.array([1.0, 1.0, 1.0])
        state = np.array([FOREGROUND_SEED, AMBIGUOUS, BACKGROUND_SEED])
        lam = 2.0
        y, diag = diffuse(3, i, j, w, prior, c, state, lam)
        # (c1 + 2 lam) y1 = c1 P1 + lam (1 + 0)  ->  y1 = (0.8 + 2) / 5
        self.assertAlmostEqual(y[1], (0.8 + 2.0) / 5.0, places=6)
        self.assertEqual((y[0], y[2]), (1.0, 0.0))
        self.assertLess(diag["relative_residual"], 1e-6)

    def test_unanchored_component_stays_unknown_and_graph_off_is_identity(self):
        i, j, w = np.array([0, 2]), np.array([1, 3]), np.array([1.0, 1.0])
        prior = np.array([0.9, np.nan, np.nan, np.nan])
        c = np.array([1.0, 0.0, 0.0, 0.0])
        state = np.array([FOREGROUND_SEED, UNKNOWN, UNKNOWN, UNKNOWN])
        y, diag = diffuse(4, i, j, w, prior, c, state, 1.0)
        self.assertEqual(y[1], 1.0)                      # pulled by the seed through the edge
        self.assertTrue(np.isnan(y[2]) and np.isnan(y[3]))  # component {2,3}: no anchor -> unknown
        self.assertEqual(diag["unknown_nodes"], 2)
        y0, _ = diffuse(4, i, j, w, prior, c, state, 0.0)
        np.testing.assert_array_equal(np.isnan(y0), np.isnan(prior))
        self.assertEqual(y0[0], 0.9)                     # graph off returns the input scores

    def test_solver_failure_is_surfaced(self):
        n = 400
        i, j = np.arange(n - 1), np.arange(1, n)
        w = np.ones(n - 1)
        prior = np.full(n, 0.5)
        state = np.full(n, AMBIGUOUS)
        state[0] = FOREGROUND_SEED
        with self.assertRaises(SolverError):
            diffuse(n, i, j, w, prior, np.full(n, 1e-6), state, 1.0, tol=1e-14, maxiter=2)


class InstanceTests(unittest.TestCase):

    @staticmethod
    def _sphere(center, r, n, seed):
        v = _unit(np.random.default_rng(seed).normal(size=(n, 3)))
        return center + r * v

    def test_separated_surfaces_two_instances_touching_without_gap_one(self):
        a = self._sphere(np.array([0, 0, 0.0]), 1.0, 600, 0)
        b = self._sphere(np.array([3, 0, 0.0]), 1.0, 600, 1)            # 1-unit gap
        pts = np.concatenate([a, b])
        e = radius_knn_edges(pts, 12, 3.0)
        cand = np.ones(len(pts), bool)
        lab = connected_component_instances(len(pts), e["i"], e["j"], cand, 30)
        self.assertEqual(len(np.unique(lab[lab >= 0])), 2)
        self.assertTrue(len(np.unique(lab[:600])) == 1 and len(np.unique(lab[600:])) == 1)
        # touching spheres with no separating evidence: one ambiguous cluster, no fabricated split
        c = self._sphere(np.array([1.95, 0, 0.0]), 1.0, 600, 2)
        pts2 = np.concatenate([a, c])
        e2 = radius_knn_edges(pts2, 12, 3.0)
        lab2 = connected_component_instances(len(pts2), e2["i"], e2["j"], np.ones(1200, bool), 30)
        self.assertEqual(len(np.unique(lab2[lab2 >= 0])), 1)

    def test_small_groups_are_noise_and_ids_deterministic(self):
        lab = renumber(np.array([5, 5, -1, 2, 2, 9]))
        np.testing.assert_array_equal(lab, [0, 0, -1, 1, 1, 2])
        cand = candidates_from_refined(np.array([0.9, np.nan, 0.2, 0.6]), 0.5)
        np.testing.assert_array_equal(cand, [True, False, False, True])

    def test_hdbscan_spatial_two_blobs(self):
        try:
            import hdbscan  # noqa: F401
        except ImportError:
            self.skipTest("hdbscan not installed")
        a = self._sphere(np.array([0, 0, 0.0]), 1.0, 300, 0)
        b = self._sphere(np.array([4, 0, 0.0]), 1.0, 300, 1)
        pts = np.concatenate([a, b])
        e = radius_knn_edges(pts, 12, 3.0)
        lab, info = hdbscan_instances(pts, e["spacing"], np.ones(600, bool), 30)
        self.assertEqual(info["status"], "OK")
        self.assertEqual(len(np.unique(lab[lab >= 0])), 2)


if __name__ == "__main__":
    unittest.main()
