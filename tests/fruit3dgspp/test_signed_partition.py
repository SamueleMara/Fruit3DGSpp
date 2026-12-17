"""Signed instance partition (spec M6). All fixtures are SYNTHETIC graphs."""
import unittest

import numpy as np

import _setup  # noqa: F401
from fruit3dgspp.config import load_config
from fruit3dgspp.reasoning.pair_mining import BOUNDARY, LOCAL
from fruit3dgspp.reasoning import signed_partition as S


def _two_blobs(gap_edges="boundary", n=8):
    """Two touching n x n patches (spacing 1), edges between all points within 2.1.

    gap_edges: "boundary" -> the edges joining the patches are BOUNDARY- (free
    space in 2 views); "smooth" -> they are ordinary continuous edges (no
    evidence of separation). Cue values are random but identically
    distributed inside and across the patches."""
    yy, xx = np.mgrid[0:n, 0:2 * n]
    pts = np.stack([xx.ravel(), yy.ravel()], 1).astype(float)
    side = (pts[:, 0] >= n).astype(int)
    d = np.linalg.norm(pts[:, None] - pts[None], axis=-1)
    i, j = np.nonzero(np.triu(d <= 2.1, 1))
    E = len(i)
    cross = side[i] != side[j]
    rng = np.random.default_rng(0)
    g = {"i": i, "j": j, "x": d[i, j] * rng.uniform(0.9, 1.1, E), "x_valid": np.ones(E, bool),
         "plane": rng.uniform(0, 0.02, E), "plane_valid": np.ones(E, bool),
         "free": np.where(cross & (gap_edges == "boundary"), 2, 0),
         "continuous": np.where(cross & (gap_edges == "boundary"), 0, 3)}
    N = len(pts)
    sg = -1 if gap_edges == "boundary" else 1
    pairs = {"i": i[cross], "j": j[cross], "sign": np.full(cross.sum(), sg, np.int8),
             "source": np.full(cross.sum(), BOUNDARY if gap_edges == "boundary" else LOCAL, np.int8)}
    vis = rng.normal(size=(N, 8)) * 0.05 + np.eye(8)[0]       # same category everywhere
    vis /= np.linalg.norm(vis, axis=1, keepdims=True)
    return g, pairs, N, vis, side


class SignedPartitionTests(unittest.TestCase):

    def setUp(self):
        cfg = load_config(None, ["pairs.min_cue_samples=10"])
        self.cfg, self.pcfg = cfg["signed"], cfg["pairs"]

    def test_boundary_separates_same_category_and_no_k_given(self):
        g, pairs, N, vis, side = _two_blobs("boundary")
        r = S.signed_partition(g, pairs, np.ones(N, bool), self.cfg, self.pcfg, vis, np.ones(N, bool))
        inst = r["instance"]
        self.assertEqual(r["info"]["resolution"]["confirmed_instances"], 2)
        # each side is one instance; nodes whose edges are all near-neutral stay unresolved
        # (reported in ambiguous_region), never forced into an instance
        l0, l1 = inst[(side == 0) & (inst >= 0)], inst[(side == 1) & (inst >= 0)]
        self.assertEqual(len(np.unique(l0)), 1)
        self.assertEqual(len(np.unique(l1)), 1)
        self.assertNotEqual(l0[0], l1[0])
        self.assertGreaterEqual((inst >= 0).mean(), 0.9)
        self.assertTrue((r["ambiguous_region"][inst < 0] >= 0).all())
        self.assertTrue((r["ambiguous_region"][inst >= 0] == -1).all())     # no instance-count ambiguity
        self.assertEqual(r["info"]["baseline"], "direct_feature_baseline (no learned e_i)")
        self.assertIn("e", r["info"]["edge_evidence"]["disabled"])

    def test_no_separation_evidence_merges(self):
        g, pairs, N, vis, side = _two_blobs("smooth")
        r = S.signed_partition(g, pairs, np.ones(N, bool), self.cfg, self.pcfg, vis, np.ones(N, bool))
        inst = r["instance"]
        self.assertEqual(r["info"]["resolution"]["confirmed_instances"], 1)
        self.assertEqual(len(np.unique(inst[inst >= 0])), 1)
        self.assertGreaterEqual((inst >= 0).mean(), 0.9)
        self.assertTrue((inst[side == 0] >= 0).any() and (inst[side == 1] >= 0).any())

    def test_disconnected_identical_features_do_not_merge_and_deterministic(self):
        g, pairs, N, vis, side = _two_blobs("smooth")
        keep = side[g["i"]] == side[g["j"]]                       # remove every edge between the patches
        g2 = {k: (v[keep] if isinstance(v, np.ndarray) and len(v) == len(keep) else v) for k, v in g.items()}
        vis_same = np.tile(np.eye(8)[0], (N, 1))                  # identical features everywhere
        r1 = S.signed_partition(g2, pairs, np.ones(N, bool), self.cfg, self.pcfg, vis_same, np.ones(N, bool))
        r2 = S.signed_partition(g2, pairs, np.ones(N, bool), self.cfg, self.pcfg, vis_same, np.ones(N, bool))
        inst = r1["instance"]
        self.assertFalse(np.intersect1d(inst[(side == 0) & (inst >= 0)], inst[(side == 1) & (inst >= 0)]).size)
        np.testing.assert_array_equal(r1["instance"], r2["instance"])
        np.testing.assert_array_equal(r1["ambiguous_region"], r2["ambiguous_region"])

    def test_weak_transitive_chain_never_overrides_cannot_link(self):
        # chain 0-1-2-3 of strong attractive interfaces, but hard cannot-link 0-3
        K = 4
        iface = {"u": np.array([0, 1, 2, 0]), "v": np.array([1, 2, 3, 3]), "n": np.array([5, 5, 5, 5]),
                 "sum_a": np.array([5.0, 5.0, 5.0, 0.0]), "sum_b": np.array([0.0, 0.0, 0.0, 5.0]),
                 "hard": np.array([False, False, False, True]),
                 "side_u": [np.arange(3)] * 4, "side_v": [np.arange(3)] * 4, "K": K}
        comp, merges, rej, unres, info = S.greedy_merge(K, iface, self.cfg)
        self.assertNotEqual(comp[0], comp[3])
        self.assertGreaterEqual(rej.get("hard_cannot_link", 0), 1)
        best_l, best = S.exhaustive_partition(K, iface, 0.5, [(0, 3)])
        self.assertTrue(S.feasible(comp, [(0, 3)]))
        self.assertAlmostEqual(S.partition_value(comp, iface, 0.5), best)      # zero gap here

    def test_greedy_vs_exhaustive_random_small(self):
        rng = np.random.default_rng(1)
        gaps = []
        for t in range(20):
            K = 6
            uu, vv = np.triu_indices(K, 1)
            keep = rng.random(len(uu)) < 0.6
            uu, vv = uu[keep], vv[keep]
            n = rng.integers(3, 8, len(uu))
            a = rng.random(len(uu)) * n
            hard = rng.random(len(uu)) < 0.15
            iface = {"u": uu, "v": vv, "n": n, "sum_a": a, "sum_b": np.where(hard, n * 1.0, 0.0), "hard": hard,
                     "side_u": [np.arange(3)] * len(uu), "side_v": [np.arange(3)] * len(uu), "K": K}
            comp, *_ = S.greedy_merge(K, iface, dict(self.cfg, merge_margin=0.0))
            cannot = [(int(x), int(y)) for x, y, h in zip(uu, vv, hard) if h]
            _, best = S.exhaustive_partition(K, iface, 0.5, cannot)
            self.assertTrue(S.feasible(comp, cannot))
            val = S.partition_value(comp, iface, 0.5)
            self.assertLessEqual(val, best + 1e-9)                       # exact optimum is an upper bound
            gaps.append(best - val)
        self.assertGreaterEqual(min(gaps), 0.0)

    def test_isolated_node_interface_is_not_enough(self):
        K = 2
        iface = {"u": np.array([0]), "v": np.array([1]), "n": np.array([4]), "sum_a": np.array([4.0]),
                 "sum_b": np.array([0.0]), "hard": np.array([False]),
                 "side_u": [np.array([7])], "side_v": [np.array([1, 2, 3, 4])], "K": K}
        comp, merges, rej, unres, _ = S.greedy_merge(K, iface, self.cfg)
        self.assertEqual(rej, {"insufficient_interface_nodes": 1})
        self.assertNotEqual(comp[0], comp[1])
        self.assertEqual(len(unres), 1)                                   # unresolved, not separated

    def test_unresolved_and_small_components_are_ambiguous_not_dropped(self):
        frag = np.array([0, 0, 0, 1, 1, 1, 2, -1])
        comp = np.array([0, 1, 2])
        inst, amb, conf, info, small = S.resolve_components(frag, comp, [(0, 1)], min_support=2)
        self.assertEqual(list(small), [False] * 6 + [True, False])
        self.assertEqual(info["confirmed_instances"], 0)
        self.assertEqual(amb[0], amb[3])                                  # one ambiguous region
        self.assertNotEqual(amb[6], -1)                                   # small: unresolved, kept
        self.assertEqual(amb[7], -1)
        self.assertTrue((inst == -1).all())

    def test_growth_blocked_by_cannot_link_and_requires_margin(self):
        # nodes 0 (instance 0), 1 (instance 1), 2 candidate between them, 3 candidate behind a hard edge
        labels = np.array([0, 1, -1, -1])
        i, j = np.array([0, 1, 0]), np.array([2, 2, 3])
        a = np.array([0.9, 0.3, 0.95])
        b = np.array([0.0, 0.0, 1.0])
        hard = np.array([False, False, True])
        vis = np.tile(np.eye(3)[0], (4, 1))
        cfg = dict(self.cfg, growth_weight_e=0.0)
        out, grown, info = S.signed_competitive_growth(labels, i, j, a, b, hard, np.array([0, 0, 1, 1], bool),
                                                       np.array([1, 1, 0.5, 0.5]), vis, np.ones(4, bool),
                                                       None, None, cfg)
        self.assertEqual(out[2], 0)                                        # clear winner
        self.assertEqual(out[3], -1)                                       # hard cannot-link blocks
        self.assertEqual(list(out[:2]), [0, 1])                            # cores immutable
        self.assertIn("e", info["terms_disabled"])
        # near tie -> no assignment (ambiguity retained)
        a2 = np.array([0.9, 0.88, 0.95])
        out2, _, info2 = S.signed_competitive_growth(labels, i, j, a2, b, hard, np.array([0, 0, 1, 1], bool),
                                                     np.array([1, 1, 0.5, 0.5]), vis, np.ones(4, bool), None, None,
                                                     cfg)
        self.assertEqual(out2[2], -1)
        self.assertEqual(info2["history"][0]["contested"], 1)


if __name__ == "__main__":
    unittest.main()
