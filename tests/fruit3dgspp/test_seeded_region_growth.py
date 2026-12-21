"""Competitive region growing from MCM cores (reasoning.seeded_region_growth) on SYNTHETIC CPU fixtures.

Point sets, graphs, cues, seeds and parent records are hand-made fixtures (no SAM, no renderer); the tests
assert properties of the algorithm on them, never real-scene counts.
"""
import json
import os
import tempfile
import unittest

import numpy as np

import _setup  # noqa: F401
from fruit3dgspp.config import load_config
from fruit3dgspp.reasoning import seeded_region_growth as SRG


def _sphere(n, c, r=1.0):
    """[n, 3] Fibonacci points on a sphere of radius r at c (fixture)."""
    k = np.arange(n) + 0.5
    phi = np.arccos(1 - 2 * k / n)
    th = np.pi * (1 + 5 ** 0.5) * k
    return np.asarray(c) + r * np.c_[np.cos(th) * np.sin(phi), np.sin(th) * np.sin(phi), np.cos(phi)]


def _graph(X, rel=2.0):
    """(gi, gj, h): radius graph at rel x median 6-NN spacing (fixture stand-in for the stored graph)."""
    from scipy.spatial import cKDTree
    t = cKDTree(X)
    dd, _ = t.query(X, 7)
    h = np.median(dd[:, 1:], axis=1)
    pairs = np.array(sorted(t.query_pairs(rel * np.median(h))), np.int64).reshape(-1, 2)
    return pairs[:, 0], pairs[:, 1], h


def _cfg(**rg):
    c = load_config(None, ["object_segmentation.min_object_gaussians=5"])
    c["region_growth"].update(dict(use_dino=False, use_covariance=False, use_plane=False, prototype_count=0,
                                   max_relative_gap=2.5), **rg)
    return c


def _parent(seeds, n_obj=None, votes=None):
    """Minimal verified-parent dict (fixture) for grow_instances."""
    N = len(seeds)
    ids = sorted(set(seeds[seeds >= 0].tolist()))
    v = {"winner": np.full(N, -1), "support_views": np.zeros(N), "share": np.zeros(N),
         "informative_fraction": np.zeros(N), "origin": np.where(seeds >= 0, 1, 0)}
    v.update(votes or {})
    return {"object_id": "obj_mcm_fixture", "instance": seeds.astype(np.int64), "semantic_class": None,
            "reason": np.where(seeds >= 0, 0, 1).astype(np.int64), "votes": v,
            "object_to_cluster": {k: 10 + k for k in ids}, "files": [], "digest": "x", "checks": {}}


def _sem(cls):
    N = len(cls)
    P = np.zeros((N, 4))
    P[np.arange(N), np.clip(cls, 0, 3)] = 1.0
    return {"class": np.asarray(cls, np.int64), "p_final": P, "valid": np.ones(N, bool), "status": np.zeros(N)}


def _run(X, cls, seeds, status=None, cues=None, **rg):
    gi, gj, h = _graph(X)
    st = np.zeros(len(gi), np.int8) if status is None else status(gi, gj)
    p = _parent(seeds)
    p["semantic_class"] = np.asarray(cls, np.int64)
    res = SRG.grow_instances(p, _sem(cls), gi, gj, X, h, cues or {}, st, None, _cfg(**rg), log=lambda *a: None)
    return res, gi, gj, h


class EdgeModelTests(unittest.TestCase):

    def test_missing_cues_are_omitted_and_scale_invariant(self):
        X = _sphere(200, [0, 0, 0])
        gi, gj, h = _graph(X)
        el = np.ones(len(X), bool)
        rg = _cfg(use_dino=True, use_covariance=True)["region_growth"]
        e1 = SRG.edge_model(gi, gj, X, h, el, {}, np.zeros(len(gi)), rg)          # no cue arrays at all
        e2 = SRG.edge_model(gi, gj, 7.0 * X, 7.0 * h, el, {}, np.zeros(len(gi)), rg)
        np.testing.assert_allclose(e1["a"], e2["a"])                               # uniform rescaling
        self.assertEqual(e1["diag"]["terms_enabled"], ["x"])
        v = np.full(len(gi), 0.3)
        ok = np.zeros(len(gi), bool)                                               # DINO cue invalid everywhere
        e3 = SRG.edge_model(gi, gj, X, h, el, {"v": (v, ok)}, np.zeros(len(gi)), rg)
        np.testing.assert_allclose(e3["a"], e1["a"])                               # missing != favourable
        hard = SRG.edge_model(gi, gj, X, h, el, {}, np.full(len(gi), 2), rg)
        self.assertFalse(hard["traversable"].any())


class GrowthTests(unittest.TestCase):

    def test_tiny_core_grows_over_its_surface_only(self):
        X = np.r_[_sphere(300, [0, 0, 0]), _sphere(150, [0, 0, -1.08], 0.3)]         # fruit + touching leaf blob
        cls = np.r_[np.ones(300, int), np.full(150, 2)]
        seeds = np.full(len(X), -1)
        seeds[:5] = 0
        for mode in ("local", "geodesic"):
            res, *_ = _run(X, cls, seeds, mode=mode, max_path_cost=1e3)
            inst = res["instance_id"]
            self.assertTrue(np.all(inst[300:] == -1), mode)                         # no leaf admitted
            self.assertGreater((inst[:300] == 0).mean(), 0.95, mode)
            self.assertTrue(np.all(inst[:5] == 0))                                  # cores immutable

    def test_identical_separated_fruits_and_hard_cut_between_touching(self):
        A, B = _sphere(250, [0, 0, 0]), _sphere(250, [2.02, 0, 0])                   # touching surfaces
        X = np.r_[A, B]
        cls = np.ones(len(X), int)
        seeds = np.full(len(X), -1)
        seeds[0], seeds[250] = 0, 1

        def cut(gi, gj):                                                            # reliable cut between bodies
            return np.where((gi < 250) != (gj < 250), 2, 0).astype(np.int8)
        for mode in ("local", "geodesic"):
            res, gi, gj, _ = _run(X, cls, seeds, status=cut, mode=mode, max_path_cost=1e3)
            inst = res["instance_id"]
            self.assertFalse(np.any(inst[:250] == 1) or np.any(inst[250:] == 0), mode)
            same = (inst[gi] >= 0) & (inst[gi] == inst[gj])
            self.assertFalse(np.any(same & ((gi < 250) != (gj < 250))), mode)      # never across the cut
            self.assertGreater((inst[:250] == 0).mean(), 0.9, mode)
            self.assertGreater((inst[250:] == 1).mean(), 0.9, mode)

    def _chain(self, n, seeds, **rg):
        """Unit-spaced chain with h = 1: every edge has d = 1, L = 0.5, cost 1.5 (hand-derivable)."""
        X = np.c_[np.arange(float(n)), np.zeros(n), np.zeros(n)]
        gi, gj = np.arange(n - 1), np.arange(1, n)
        p = _parent(seeds)
        p["semantic_class"] = np.ones(n, np.int64)
        c = _cfg(**rg)
        return SRG.grow_instances(p, _sem(np.ones(n, int)), gi, gj, X, np.ones(n), {}, np.zeros(n - 1), None, c,
                                  log=lambda *a: None)

    def test_competing_seeds_symmetric_tie_is_unresolved(self):
        seeds = np.full(101, -1)
        seeds[0], seeds[100] = 0, 1
        # D_max 100: J = 1.5 k / 100; node 50 +- m: J difference 3 m / 100 >= margin 0.10  <=>  m >= 4
        res = self._chain(101, seeds, mode="geodesic", max_path_cost=100.0, max_relative_gap=1.2)
        inst = res["instance_id"]
        self.assertTrue(np.all(inst[:47] == 0) and np.all(inst[54:] == 1))
        self.assertTrue(np.all(inst[47:54] == -1))
        self.assertTrue(np.all(res["reason"][47:54] == SRG.COMPETITIVE_AMBIGUITY))

    def test_path_budget_bounds_growth(self):
        seeds = np.full(101, -1)
        seeds[0] = 0
        res = self._chain(101, seeds, mode="geodesic", max_path_cost=30.0, max_relative_gap=1.2)
        inst = res["instance_id"]
        self.assertTrue(np.all(inst[:21] == 0) and np.all(inst[21:] == -1))         # 20 x 1.5 = 30 <= D_max
        self.assertTrue(np.all(res["reason"][21:] == SRG.PATH_BUDGET))

    def test_no_seeds(self):
        X = _sphere(100, [0, 0, 0])
        res, *_ = _run(X, np.ones(100, int), np.full(100, -1))
        self.assertEqual(res["info"]["status"], "NO_SEEDS")
        self.assertTrue(np.all(res["instance_id"] == -1))


class GeodesicTests(unittest.TestCase):

    def test_costs_predecessors_bottleneck_against_reference(self):
        from scipy.sparse.csgraph import dijkstra
        rng = np.random.default_rng(0)
        X = rng.uniform(0, 4, (60, 3))
        gi, gj, h = _graph(X, rel=3.0)
        rg = _cfg(max_relative_gap=10.0, min_edge_affinity=0.0)["region_growth"]
        el = np.ones(60, bool)
        em = SRG.edge_model(gi, gj, X, h, el, {}, np.zeros(len(gi)), rg)
        seeds = np.full(60, -1)
        seeds[0] = 0
        cand, comp, _, _ = SRG.geodesic_candidates(60, gi, gj, em["a"], em["L"], em["d"], em["traversable"],
                                                   em["hard"], el, seeds, rg)
        cost = np.maximum(em["d"], SRG.MIN_STEP) * (1 + em["L"])
        G = SRG._csr(60, gi[em["traversable"]], gj[em["traversable"]], cost[em["traversable"]])
        ref = dijkstra(G, directed=False, indices=0)
        np.testing.assert_allclose(cand["cost"], ref[cand["node"]])
        A = SRG._csr(60, gi, gj, em["a"]).toarray()
        prev = dict(zip(cand["node"].tolist(), cand["pred"].tolist()))
        for r in range(len(cand["node"])):                                          # walk the predecessor chain
            u, b, hops = int(cand["node"][r]), np.inf, 0
            while u != 0:
                p = prev[u]
                b, hops, u = min(b, A[p, u]), hops + 1, p
            self.assertAlmostEqual(cand["bottleneck"][r], b)
            self.assertEqual(cand["hops"][r], hops)

    def test_cheap_path_through_other_label_is_not_transit_and_islands_are_pruned(self):
        # 0 -- 1 -- [2: core of label 1] -- 3 : label 0 may not pass through label 1's core
        X = np.c_[np.arange(4.0), np.zeros(4), np.zeros(4)]
        gi, gj = np.array([0, 1, 2]), np.array([1, 2, 3])
        h = np.ones(4)
        rg = _cfg(max_relative_gap=1.5, min_edge_affinity=0.0, max_path_cost=1e3)["region_growth"]
        el = np.ones(4, bool)
        seeds = np.array([0, -1, 1, -1])
        em = SRG.edge_model(gi, gj, X, h, el, {}, np.zeros(3), rg)
        cand, *_ = SRG.geodesic_candidates(4, gi, gj, em["a"], em["L"], em["d"], em["traversable"], em["hard"],
                                           el, seeds, rg)
        self.assertFalse(np.any((cand["node"] == 3) & (cand["label"] == 0)))
        # an island: a label-0 node whose only accepted path runs through label 1 -> PATH_BLOCKED
        labels = np.array([0, 1, 1, 0])
        out, removed, rep = SRG.prune_ownership(4, gi, gj, em["traversable"], em["hard"], labels,
                                                np.array([0, -1, 1, -1]), True)
        self.assertEqual(out.tolist(), [0, 1, 1, -1])
        self.assertTrue(removed[3])

    def test_deterministic_under_edge_and_seed_order(self):
        X = np.r_[_sphere(150, [0, 0, 0]), _sphere(150, [2.4, 0, 0])]
        cls = np.ones(300, int)
        gi, gj, h = _graph(X)
        seeds = np.full(300, -1)
        seeds[3], seeds[160] = 0, 1
        c = _cfg(max_path_cost=1e3)
        p = _parent(seeds)
        p["semantic_class"] = cls
        r1 = SRG.grow_instances(p, _sem(cls), gi, gj, X, h, {}, np.zeros(len(gi)), None, c, log=lambda *a: None)
        perm = np.random.default_rng(1).permutation(len(gi))
        r2 = SRG.grow_instances(p, _sem(cls), gj[perm], gi[perm], X, h, {}, np.zeros(len(gi)), None, c,
                                log=lambda *a: None)
        np.testing.assert_array_equal(r1["instance_id"], r2["instance_id"])


class EvidenceTests(unittest.TestCase):

    def test_prototypes_and_mcm_prior_are_neutral_when_absent(self):
        rng = np.random.default_rng(0)
        F = rng.normal(size=(40, 8))
        F /= np.linalg.norm(F, axis=1, keepdims=True)
        Z1 = SRG.seed_prototypes(F, np.ones(40), 1)
        Z4 = SRG.seed_prototypes(F, np.ones(40), 4)
        self.assertEqual(Z1.shape, (1, 8))
        self.assertEqual(Z4.shape, (4, 8))                                         # 40 // 8 >= 4
        self.assertEqual(SRG.seed_prototypes(F[:10], np.ones(10), 4).shape, (1, 8))  # reduced to the data
        np.testing.assert_allclose(np.linalg.norm(Z4, axis=1), 1.0)
        votes = {"winner": np.array([10, 99, -1, 11]), "support_views": np.array([3, 3, 0, 1]),
                 "share": np.array([0.9, 0.9, 0, 0.9]), "informative_fraction": np.ones(4)}
        wo, q = SRG.mcm_winner_objects(votes, {0: 10, 1: 11})
        self.assertEqual(wo.tolist(), [0, -1, -1, -1])           # rejected cluster / 1 view: neutral
        # geodesic_decide: a disagreeing winner adds a penalty only to the other label
        cand = {"node": np.array([0, 0]), "label": np.array([0, 1]), "cost": np.array([3.0, 3.0])}
        rg = _cfg(use_mcm_prior=True, mcm_prior_weight=0.5, max_path_cost=10.0)["region_growth"]
        out, fl = SRG.geodesic_decide(4, cand, rg, None, (wo, q))
        self.assertEqual(out["labels"][0], 0)
        out, fl = SRG.geodesic_decide(4, cand, dict(rg, use_mcm_prior=False), None, None)
        self.assertEqual(out["labels"][0], -1)                    # tie without evidence: unresolved
        self.assertTrue(fl["ambiguous"][0])

    def test_seedless_candidates_reported_not_counted(self):
        X = np.r_[_sphere(200, [0, 0, 0]), _sphere(200, [5, 0, 0])]
        seeds = np.full(400, -1)
        seeds[:3] = 0
        res, *_ = _run(X, np.ones(400, int), seeds, discover_seedless=True, max_path_cost=1e3)
        self.assertEqual(res["info"]["seedless_candidates_counted"], 0)
        big = [c for c in res["candidates"] if c["size"] >= 100]
        self.assertEqual(len(big), 1)
        self.assertTrue(np.all(res["instance_id"][200:] == -1))
        self.assertTrue(np.all(res["reason"][200:] == SRG.SEEDLESS_UNRESOLVED))


class ParentTests(unittest.TestCase):

    def _write_parent(self, d, backend="mcm", sid="sem_a", n=6, cls=None):
        os.makedirs(os.path.join(d, "mcm"))
        inst = np.array([0, 0, -1, 1, 1, -1])[:n]
        cls = np.ones(n, int) if cls is None else cls
        with open(os.path.join(d, "objects.json"), "w") as f:
            json.dump({"object_id": "obj_mcm_p", "backend": backend, "semantic_id": sid, "geometry_hash": "g",
                       "camera_hash": "c", "input_digest": "dg",
                       "objects": [{"object_id": 0, "num_gaussians": 2}, {"object_id": 1, "num_gaussians": 2}]}, f)
        np.savez(os.path.join(d, "object_labels.npz"), instance_id=inst, semantic_class=cls,
                 unresolved_reason=np.zeros(n, np.int8))
        np.savez(os.path.join(d, "mcm", "votes.npz"), instance_id=inst, original_class=cls, origin=np.ones(n),
                 winner=np.zeros(n), support_views=np.zeros(n), share=np.zeros(n), informative_fraction=np.zeros(n))
        with open(os.path.join(d, "mcm", "regions_global.json"), "w") as f:
            json.dump({"info": {"decision": {"object_to_cluster": {"0": 4, "1": 7}}}}, f)
        np.savez(os.path.join(d, "mcm", "association_edges.npz"), a=np.zeros(0))

    def test_parent_validation(self):
        with tempfile.TemporaryDirectory() as t:
            d = os.path.join(t, "p")
            self._write_parent(d)
            p = SRG.load_verified_mcm_parent(d, "sem_a", np.ones(6, int), "g", "c")
            self.assertEqual(p["object_to_cluster"], {0: 4, 1: 7})
            self.assertEqual(len(p["files"]), 5)
            for args, msg in (((d, "sem_b", np.ones(6, int), "g", "c"), "semantic field"),
                              ((d, "sem_a", np.ones(6, int), "x", "c"), "geometry"),
                              ((d, "sem_a", np.ones(7, int), "g", "c"), "rows"),
                              ((d, "sem_a", np.r_[2, np.ones(5, int)], "g", "c"), "semantic classes")):
                with self.assertRaises(ValueError) as e:
                    SRG.load_verified_mcm_parent(*args)
                self.assertIn(msg, str(e.exception))
            d2 = os.path.join(t, "q")
            self._write_parent(d2, backend="mcm_grow")
            with self.assertRaises(ValueError):
                SRG.load_verified_mcm_parent(d2, "sem_a", np.ones(6, int), "g", "c")
            os.remove(os.path.join(d, "mcm", "votes.npz"))
            with self.assertRaises(ValueError) as e:
                SRG.load_verified_mcm_parent(d, "sem_a", np.ones(6, int), "g", "c")
            self.assertIn("missing", str(e.exception))

    def test_known_nonfruit_seed_is_refused(self):
        cls = np.array([2, 1, 1, 1, 1, 1])
        p = _parent(np.array([0, 0, -1, 1, 1, -1]))
        with self.assertRaises(ValueError):
            SRG.seed_sets(p, cls, cls == 1)


if __name__ == "__main__":
    unittest.main()
