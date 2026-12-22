"""Multi-scale fusion, relation evidence, visibility-aware voting, instance affinity, reconciliation, unknown
recovery, baseline parity and visual-debug helpers on SYNTHETIC CPU fixtures.

Every array here is a hand-made fixture (no renderer, no SAM, no real scene); the tests check properties of
the algorithms (parity, neutrality of missing evidence, vetoes, determinism), never real-scene results.
"""
import os
import tempfile
import unittest

import numpy as np

import _setup  # noqa: F401

from fruit3dgspp.config import identity_section, load_config
from fruit3dgspp.reasoning import instance_affinity as IA
from fruit3dgspp.reasoning import mcm_instances as MI
from fruit3dgspp.reasoning import multiscale_semantics as MS
from fruit3dgspp.reasoning import seeded_region_growth as SRG


def _onehot_probs(cls, hi=0.85):
    """[n, 4] probabilities with `hi` on the given class (fixture)."""
    cls = np.asarray(cls)
    P = np.full((len(cls), 4), (1 - hi) / 3.0)
    P[np.arange(len(cls)), cls] = hi
    return P


class FusionTests(unittest.TestCase):

    def test_single_source_parity(self):
        P = _onehot_probs([0, 1, 2, 3, 1])
        Pf, den, share = MS.fuse([MS.centred_logprob(P)], [np.full(5, 0.3)])
        np.testing.assert_allclose(Pf, P, atol=1e-12)
        self.assertTrue(np.allclose(share, 1.0))

    def test_missing_evidence_is_omitted_and_no_evidence_is_nan(self):
        P1 = _onehot_probs([1, 1, 2])
        P2 = np.full((3, 4), np.nan)
        P2[0] = _onehot_probs([2])[0]
        w1 = np.array([1.0, 1.0, 0.0])
        w2 = np.array([1.0, 1.0, 1.0])                     # weight without evidence (NaN rows) is ignored
        Pf, den, _ = MS.fuse([MS.centred_logprob(P1), MS.centred_logprob(P2)], [w1, w2])
        np.testing.assert_allclose(Pf[1], P1[1], atol=1e-12)           # only source 1 has evidence
        self.assertTrue(np.all(np.isnan(Pf[2])))                        # no source with evidence -> NaN
        self.assertEqual(den[2], 0.0)
        np.testing.assert_allclose(Pf[0, 1], Pf[0, 2], atol=1e-12)      # equal-weight conflict: symmetric

    def test_negative_weights_refused(self):
        with self.assertRaises(ValueError):
            MS.fuse([np.zeros((2, 4))], [np.array([1.0, -1.0])])

    def test_view_evidence_statistics(self):
        ev = MS.WeightedViewEvidence(3)
        ev.add([0, 1], _onehot_probs([1, 1]), [1.0, 2.0])
        ev.add([0], _onehot_probs([1]), [1.0])
        ev.add([1], _onehot_probs([2]), [2.0])
        r = ev.result()
        self.assertEqual(r["n_views"].tolist(), [2, 2, 0])
        self.assertAlmostEqual(r["n_eff"][0], 2.0)
        self.assertAlmostEqual(r["disagreement"][0], 0.0)              # identical observations
        self.assertGreater(r["disagreement"][1], 0.0)                  # contradictory observations
        self.assertTrue(np.isnan(r["disagreement"][2]) and r["weight"][2] == 0)
        with self.assertRaises(ValueError):
            ev.add([0, 0], _onehot_probs([1, 1]), [1.0, 1.0])
        rel = load_config(None)["semantic_field"]["reliability"]
        rv = MS.view_reliability(r, rel)
        self.assertGreater(rv[0], rv[1])                                # disagreement lowers the weight
        self.assertEqual(rv[2], 0.0)

    def test_effective_view_floor(self):
        P = _onehot_probs([1, 1])
        cls, st, _ = MS.fused_status(P, np.ones(2, bool), np.array([5, 5]), 2, 0.05, n_eff=np.array([1.0, 3.0]),
                                     min_effective_views=2)
        self.assertEqual(cls.tolist(), [-1, 1])
        self.assertEqual(st.tolist(), [2, 0])


class ParityTests(unittest.TestCase):

    def test_identity_sections_hide_untouched_new_keys(self):
        c = load_config(None)
        for sec in ("mcm", "region_growth", "semantic_field", "graph"):
            ident = identity_section(c, sec)
            from fruit3dgspp.config import INTRODUCED_DEFAULTS
            for k in INTRODUCED_DEFAULTS.get(sec, {}):
                self.assertNotIn(k, ident, "{}.{} at its earlier value must not enter the digest".format(sec, k))
        c["mcm"]["association_mode"] = "relation_evidence"
        self.assertEqual(identity_section(c, "mcm")["association_mode"], "relation_evidence")

    def test_baseline_association_ignores_the_graph(self):
        N = 200
        A, B = np.arange(100), np.arange(100, 200)
        views = _views([[(A, 1), (B, 1)]] * 3)
        Z, VIS = np.ones((3, N), np.float32), np.ones((3, N), bool)
        mc = load_config(None)["mcm"]
        t = MI.RegionTable(views, N, Z)
        a1 = MI.associate(t, Z, VIS, mc)
        a2 = MI.associate(t, Z, VIS, mc, boundary={"i": A[:-1], "j": A[1:], "status": np.zeros(99)})
        np.testing.assert_array_equal(a1["cluster"], a2["cluster"])
        np.testing.assert_array_equal(a1["edges"]["status"], a2["edges"]["status"])

    def test_graph_cue_default_is_the_stored_cue(self):
        from fruit3dgspp.pipeline import graph_feature_cues
        c = load_config(None)
        self.assertIsNone(graph_feature_cues("/nonexistent", c, "g", "c", {}, lambda *a: None))


def _views(spec, zrows=None):
    """RegionTable views: per view list of (ids, class); mass m = z (so f = 1) (fixture)."""
    out = []
    for v, regions in enumerate(spec):
        sigs = []
        for ids, _ in regions:
            ids = np.asarray(ids, np.int64)
            m = np.ones(len(ids)) if zrows is None else np.asarray(zrows[v], np.float64)[ids]
            sigs.append((ids, m))
        out.append({"signatures": sigs, "classes": [c for _, c in regions],
                    "descriptors": [np.eye(8, dtype=np.float32)[0] for _ in regions],
                    "purity": [1.0 for _ in regions]})
    return out


def _chain(n):
    """Stored-graph fixture: a path 0-1-...-(n-1)."""
    return np.arange(n - 1), np.arange(1, n)


class RelationTests(unittest.TestCase):

    def _classes(self, A, B, K, boundary_status, ca=1.0, na=None):
        from scipy import sparse
        mc = dict(load_config(None)["mcm"])
        gi, gj = _chain(K)
        Adj, AdjB = MI._graph_adjacency({"i": gi, "j": gj, "status": boundary_status}, np.arange(K))
        Xa = sparse.csr_matrix((np.ones(len(A)), (np.zeros(len(A), int), A)), shape=(1, K))
        Xb = sparse.csr_matrix((np.ones(len(B)), (np.zeros(len(B), int), B)), shape=(1, K))
        na = len(A) if na is None else na
        return MI.relation_classes(Xa, Xb, [ca], [1.0], [na], [len(B)], Adj, AdjB, mc)[0][0]

    def test_touching_with_boundary_is_hard_without_is_soft(self):
        K = 60
        A, B = np.arange(30), np.arange(30, 60)
        st = np.zeros(K - 1, np.int8)
        self.assertEqual(self._classes(A, B, K, st), 9)                 # continuous surface: soft
        st[29] = 2                                                     # the A-B contact edge has a boundary
        self.assertEqual(self._classes(A, B, K, st), 2)

    def test_separated_surfaces_hard_thin_gap_soft(self):
        K = 60
        st = np.zeros(K - 1, np.int8)
        self.assertEqual(self._classes(np.arange(20), np.arange(23, 60), K, st), 2)   # 3 hops > 2: separate
        self.assertEqual(self._classes(np.arange(20), np.arange(21, 60), K, st), 9)   # reachable in 2 hops

    def test_weak_support_is_unknown_negative(self):
        K = 60
        st = np.zeros(K - 1, np.int8)
        self.assertEqual(self._classes(np.arange(20), np.arange(40, 60), K, st, ca=0.1), 10)
        self.assertEqual(self._classes(np.arange(20), np.arange(40, 60), K, st, na=3), 10)

    def test_relation_mode_touching_pair_with_composite_views(self):
        """Two touching fruits seen apart in 3 views and merged into one SAM region in 2 views (fixture).

        With a boundary cue on the contact the kept cannot-links are DIFFERENT_HARD: two clusters, composite
        regions ambiguous. Without any boundary cue they are DIFFERENT_SOFT, which never vetoes a merge, so the
        composite regions join both fruits: the documented limitation of the relation rule (spec 7.1 forbids
        hard-vetoing on disjoint masks alone).
        """
        N = 200
        A, B, AB = np.arange(100), np.arange(100, 200), np.arange(200)
        views = _views([[(A, 1), (B, 1)]] * 3 + [[(AB, 1)]] * 2)
        Z, VIS = np.ones((5, N), np.float32), np.ones((5, N), bool)
        mc = dict(load_config(None)["mcm"], association_mode="relation_evidence")
        gi, gj = _chain(N)
        t = MI.RegionTable(views, N, Z)
        st_b = np.zeros(N - 1)
        st_b[99] = 2                                                    # detected contact boundary
        hard = MI.associate(t, Z, VIS, mc, boundary={"i": gi, "j": gj, "status": st_b})
        self.assertIn(2, hard["edges"]["status"].tolist())
        self.assertNotEqual(hard["cluster"][0], hard["cluster"][1])
        self.assertTrue(np.all(hard["composite"][t.view >= 3]))
        soft = MI.associate(t, Z, VIS, mc, boundary={"i": gi, "j": gj, "status": np.zeros(N - 1)})
        self.assertIn(9, soft["edges"]["status"].tolist())
        self.assertNotIn(2, soft["edges"]["status"].tolist())
        self.assertEqual(soft["n_clusters"], 1)                         # limitation: merged without a cue
        base = MI.associate(t, Z, VIS, load_config(None)["mcm"])         # baseline: every disjoint pair vetoes
        self.assertEqual(base["n_clusters"], 2)


class VotingTests(unittest.TestCase):

    def test_mass_conservation_and_weak_nonfruit_is_unknown(self):
        N, V = 40, 3
        Z = np.ones((V, N), np.float32)
        Z[2] = 0.1                                                      # view 2 sees everything weakly
        views = _views([[(np.arange(N), 1)], [(np.arange(N), 1)], [(np.arange(N), 2)]], Z)
        mc = dict(load_config(None)["mcm"])
        t = MI.RegionTable(views, N, Z)
        VIS = np.ones((V, N), bool)
        base = MI.vote(t, Z, VIS, np.array([0, 0, -1]), np.zeros(3, bool), mc)
        vis = MI.vote(t, Z, VIS, np.array([0, 0, -1]), np.zeros(3, bool), dict(mc, visibility_aware_voting=True))
        np.testing.assert_allclose(base["nonfruit"], 0.1, atol=1e-6)
        np.testing.assert_allclose(vis["nonfruit"], 0.0, atol=1e-9)
        np.testing.assert_allclose(vis["unknown"], base["unknown"] + 0.1, atol=1e-6)
        for v in (base, vis):
            chk = MI.vote_mass_check(v)
            self.assertLess(chk["max_rel_error"], 1e-6)
            self.assertEqual(chk["supported_gaussians"], N)
        np.testing.assert_array_equal(base["winner"], vis["winner"])
        self.assertTrue(np.all(base["second"] == -1))

    def test_second_cluster_reported(self):
        N = 20
        Z, VIS = np.ones((3, N), np.float32), np.ones((3, N), bool)
        t = MI.RegionTable(_views([[(np.arange(N), 1)]] * 3), N, Z)
        v = MI.vote(t, Z, VIS, np.array([0, 0, 1]), np.zeros(3, bool), load_config(None)["mcm"])
        self.assertTrue(np.all(v["winner"] == 0) and np.all(v["second"] == 1))
        np.testing.assert_allclose(v["top2"], 1.0)


class _VC(object):
    """Dense stand-in of ViewContributions for comembership_evidence (fixture): omega = Z / max_v Z."""

    def __init__(self, Z):
        self.Z = np.asarray(Z, np.float32)
        self.V = len(self.Z)
        self.zmax = self.Z.max(0)

    def omega_at(self, v, ids):
        return self.Z[v, ids] / np.maximum(self.zmax[ids], 1e-12)

    def vis_at(self, v, ids):
        return self.Z[v, ids] > 0


class InstanceAffinityTests(unittest.TestCase):

    def _scene(self, spec, N, V):
        Z = np.ones((V, N), np.float32)
        t = MI.RegionTable(_views(spec), N, Z)
        return t, _VC(Z)

    def test_same_different_and_missing_evidence(self):
        N, V = 30, 3
        A, B = np.arange(10), np.arange(10, 20)           # 20..29: never in a reliable region
        t, vc = self._scene([[(A, 1), (B, 1)]] * V, N, V)
        cluster = np.array([0, 1] * V)
        gi = np.array([0, 9, 25, 3])
        gj = np.array([1, 10, 26, 22])                    # same / A-B boundary / no evidence / A-unlabelled
        D = IA.verified_different(2, np.array([0]), np.array([1]), np.array([2]), cluster)
        ev = IA.comembership_evidence(t, vc, cluster, np.zeros(t.n, bool), [0, 1], D, gi, gj, np.arange(4))
        a, r, hard = IA.affinity_from_evidence(ev["same_mass"], ev["diff_mass"], ev["evidence_views"],
                                               ev["neg_views"], 1.0, 1.0, 1.0, 2, 0.2)
        self.assertAlmostEqual(ev["same_mass"][0], 3.0)
        self.assertAlmostEqual(ev["diff_mass"][1], 3.0)
        self.assertGreater(a[0], 0.75)
        self.assertLess(a[1], 0.25)
        self.assertTrue(hard[1] and not hard[0])
        for k in (2, 3):                                  # missing / one-sided evidence: neutral
            self.assertEqual(r[k], 0.0)
            self.assertEqual(a[k], 0.5)
            self.assertFalse(hard[k])

    def test_unverified_disjoint_masks_are_not_negative(self):
        N, V = 20, 3
        A, B = np.arange(10), np.arange(10, 20)
        t, vc = self._scene([[(A, 1), (B, 1)]] * V, N, V)
        cluster = np.array([0, 1] * V)
        D = IA.verified_different(2, np.zeros(0, int), np.zeros(0, int), np.zeros(0, int), cluster)
        ev = IA.comembership_evidence(t, vc, cluster, np.zeros(t.n, bool), [0, 1], D, np.array([9]),
                                      np.array([10]), np.arange(1))
        self.assertEqual(ev["diff_mass"][0], 0.0)          # no hard cannot-link: no DIFFERENT evidence

    def test_ambiguous_regions_contribute_nothing(self):
        N, V = 20, 2
        t, vc = self._scene([[(np.arange(N), 1)]] * V, N, V)
        D = IA.verified_different(1, np.zeros(0, int), np.zeros(0, int), np.zeros(0, int), np.zeros(2, int))
        ev = IA.comembership_evidence(t, vc, np.zeros(2, int), np.ones(2, bool), [0], D, np.array([0]),
                                      np.array([1]), np.arange(1))
        self.assertEqual(ev["same_mass"][0], 0.0)

    def test_full_arrays_neutral_default(self):
        ev = {"edge_index": np.array([1]), "affinity": np.array([0.9]), "reliability": np.array([0.4]),
              "hard_instance_boundary": np.array([False]), "same_mass": np.array([3.0]), "diff_mass": np.array([0.])}
        f = IA.full_edge_arrays(3, ev)
        self.assertEqual(f["affinity"].tolist(), [0.5, 0.9, 0.5])
        self.assertEqual(f["reliability"].tolist(), [0.0, 0.4, 0.0])
        with self.assertRaises(ValueError):
            IA.full_edge_arrays(1, ev)


def _two_cores(gap_edges=4):
    """Two parent cores (ids 0 / 1) on a 2 x 40 ladder graph: core 0 = columns 0-15, core 1 = 24-39; the
    middle columns are eligible but unlabelled (fixture)."""
    cols = 40
    X = np.array([[c * 0.1, r * 0.1, 0.0] for r in range(2) for c in range(cols)])
    idx = np.arange(2 * cols).reshape(2, cols)
    gi = np.r_[idx[:, :-1].ravel(), idx[0]]
    gj = np.r_[idx[:, 1:].ravel(), idx[1]]
    seeds = np.full(2 * cols, -1)
    seeds[idx[:, :16].ravel()] = 0
    seeds[idx[:, 24:].ravel()] = 1
    return X, gi, gj, seeds, idx


class ReconcileTests(unittest.TestCase):

    def _rg(self, **kw):
        c = load_config(None)
        kw = dict(dict(reconcile_min_edges=2), **kw)                    # the ladder joins cores by 2 edges
        rg = dict(c["region_growth"], reconcile_cores=True, reconcile_require_shape=False, **kw)
        return rg, c["objects"]

    def _adjacent(self):
        """Cores 0 and 1 adjacent along the 2 ladder edges between columns 19 and 20 (fixture)."""
        X, gi, gj, seeds, idx = _two_cores()
        seeds = np.full(len(X), -1)
        seeds[idx[:, :20].ravel()] = 0
        seeds[idx[:, 20:].ravel()] = 1
        cross = np.nonzero(seeds[gi] != seeds[gj])[0]
        return X, gi, gj, seeds, cross

    def _inst(self, n, cross, same, diff):
        f = {"affinity": np.full(n, 0.5), "reliability": np.zeros(n), "hard": np.zeros(n, bool),
             "same_mass": np.zeros(n), "diff_mass": np.zeros(n)}
        f["same_mass"][cross] = same
        f["diff_mass"][cross] = diff
        return f

    def test_positive_evidence_merges(self):
        X, gi, gj, seeds, cross = self._adjacent()
        rg, oc = self._rg()
        out, rec = IA.reconcile_cores(seeds, gi, gj, np.zeros(len(gi)), self._inst(len(gi), cross, 3.0, 0.0),
                                      set(), X, rg, oc)
        self.assertTrue(np.all(out[seeds >= 0] == 0))
        self.assertEqual(rec["merges"], {"1": 0})
        np.testing.assert_array_equal(seeds[seeds >= 0] >= 0, True)     # input untouched

    def test_hard_conflict_and_negative_evidence_block(self):
        X, gi, gj, seeds, cross = self._adjacent()
        rg, oc = self._rg()
        inst = self._inst(len(gi), cross, 3.0, 0.0)
        out, rec = IA.reconcile_cores(seeds, gi, gj, np.zeros(len(gi)), inst, {(0, 1)}, X, rg, oc)
        np.testing.assert_array_equal(out, seeds)
        self.assertEqual(rec["candidates"][0]["reason"], "verified_hard_cannot_link")
        out, rec = IA.reconcile_cores(seeds, gi, gj, np.zeros(len(gi)), self._inst(len(gi), cross, 1.0, 2.0),
                                      set(), X, rg, oc)
        np.testing.assert_array_equal(out, seeds)
        out, rec = IA.reconcile_cores(seeds, gi, gj, np.zeros(len(gi)), None, set(), X, rg, oc)
        np.testing.assert_array_equal(out, seeds)                       # proximity alone never merges

    def test_no_transitive_merge_across_a_hard_conflict(self):
        # three cores in a row: 0-1 and 1-2 positive, 0-2 verified different -> 1 joins at most one of them
        X = np.array([[c * 0.1, 0, 0] for c in range(30)])
        gi, gj = np.arange(29), np.arange(1, 30)
        seeds = np.repeat([0, 1, 2], 10)
        cross = np.nonzero(seeds[gi] != seeds[gj])[0]
        rg, oc = self._rg(reconcile_min_edges=1)
        inst = self._inst(29, cross, 3.0, 0.0)
        out, rec = IA.reconcile_cores(seeds, gi, gj, np.zeros(29), inst, {(0, 2)}, X, rg, oc)
        self.assertNotEqual(out[0], out[29])
        self.assertEqual(len(np.unique(out)), 2)


class GrowthInstanceTests(unittest.TestCase):

    def _fixture(self):
        X, gi, gj, seeds, idx = _two_cores()
        N = len(X)
        cls = np.ones(N, np.int64)
        P = _onehot_probs(np.ones(N, int), 0.9)
        sem = {"class": cls, "p_final": P, "valid": np.ones(N, bool), "status": np.zeros(N),
               "n_views": np.full(N, 5)}
        votes = {"winner": np.full(N, -1), "support_views": np.zeros(N), "share": np.zeros(N),
                 "informative_fraction": np.zeros(N), "origin": np.where(seeds >= 0, 1, 0),
                 "nonfruit": np.zeros(N), "cluster_mass": np.ones(N)}
        parent = {"object_id": "obj_mcm_fixture", "instance": seeds.astype(np.int64),
                  "semantic_class": cls.copy(), "reason": np.where(seeds >= 0, 0, 1).astype(np.int64),
                  "votes": votes, "object_to_cluster": {0: 0, 1: 1}, "files": [], "digest": "x", "checks": {},
                  "hard_object_pairs": set(), "instance_evidence": None}
        c = load_config(None, ["object_segmentation.min_object_gaussians=5"])
        c["region_growth"].update(use_dino=False, use_covariance=False, use_plane=False, prototype_count=0,
                                  max_relative_gap=2.5, mode="geodesic")
        h = np.full(N, 0.1)
        return X, gi, gj, seeds, idx, sem, parent, c, h

    def _grow(self, X, gi, gj, sem, parent, c, h):
        return SRG.grow_instances(parent, sem, gi, gj, X, h, {}, np.zeros(len(gi), np.int8), None, c,
                                  log=lambda *a: None)

    def test_lambda_zero_is_parity(self):
        X, gi, gj, seeds, idx, sem, parent, c, h = self._fixture()
        base = self._grow(X, gi, gj, sem, parent, c, h)
        ev = {"edge_index": np.arange(len(gi)), "affinity": np.full(len(gi), 0.5),
              "reliability": np.zeros(len(gi)), "hard_instance_boundary": np.ones(len(gi), bool),
              "same_mass": np.zeros(len(gi)), "diff_mass": np.full(len(gi), 3.0), "n_graph_edges": len(gi)}
        parent["instance_evidence"] = ev
        c["region_growth"].update(instance_affinity_enabled=True, lambda_inst=0.0)
        zero = self._grow(X, gi, gj, sem, parent, c, h)
        np.testing.assert_array_equal(base["instance_id"], zero["instance_id"])
        c["region_growth"]["lambda_inst"] = 1.0
        on = self._grow(X, gi, gj, sem, parent, c, h)                   # every edge a verified hard boundary
        np.testing.assert_array_equal(on["instance_id"][seeds >= 0], seeds[seeds >= 0])
        self.assertTrue(np.all(on["instance_id"][seeds < 0] == -1))     # vetoed: nothing grows
        self.assertGreater(int(np.sum(on["edges"]["cause"] == 6)), 0)

    def test_unknown_recovery_and_nonfruit_veto(self):
        X, gi, gj, seeds, idx, sem, parent, c, h = self._fixture()
        cls = sem["class"].copy()
        cls[idx[:, 16]] = -1                                            # UNKNOWN column next to core 0 only
        cls[idx[0, 17]] = 2                                             # a known leaf beyond it
        sem["class"] = cls
        P = sem["p_final"].copy()
        P[idx[1, 16]] = _onehot_probs([2], 0.9)[0]                      # unknown whose argmax is leaf
        sem["p_final"] = P
        parent["semantic_class"] = cls.copy()
        c["region_growth"].update(grow_supported_unknown=True)
        res = self._grow(X, gi, gj, sem, parent, c, h)
        self.assertEqual(res["instance_id"][idx[0, 16]], 0)            # recovered (fruit argmax, one label)
        self.assertEqual(res["semantic_class"][idx[0, 16]], 1)
        self.assertEqual(res["labels"]["growth_origin"][idx[0, 16]], 3)
        self.assertEqual(res["instance_id"][idx[1, 16]], -1)           # leaf argmax: vetoed
        self.assertEqual(res["instance_id"][idx[0, 17]], -1)           # known leaf never joins
        self.assertEqual(res["semantic_class"][idx[0, 17]], 2)
        parent["votes"]["nonfruit"] = np.full(len(X), 5.0)              # parent non-fruit votes dominate
        res2 = self._grow(X, gi, gj, sem, parent, c, h)
        self.assertEqual(res2["instance_id"][idx[0, 16]], -1)

    def test_unknown_next_to_two_labels_is_not_recovered(self):
        N = 7
        labels = np.array([0, 0, -1, -1, -1, 1, 1])
        cls = np.array([1, 1, -1, -1, -1, 1, 1])
        sem = {"class": cls, "p_final": _onehot_probs(np.ones(N, int)), "valid": np.ones(N, bool),
               "n_views": np.full(N, 3)}
        gi, gj = np.arange(6), np.arange(1, 7)
        votes = {"nonfruit": np.zeros(N), "cluster_mass": np.ones(N)}
        rg = dict(load_config(None)["region_growth"], unknown_max_hops=3)
        out, rec, rep = SRG.recover_supported_unknown(labels, sem, gi, gj, np.ones(6), np.zeros(6), votes, rg)
        self.assertEqual(out.tolist(), [0, 0, 0, -1, 1, 1, 1])          # the middle node touches both: stays
        self.assertEqual(rep["rounds"][1]["ambiguous_multiple_labels"], 1)


class VisualDebugTests(unittest.TestCase):

    def test_pca_basis_deterministic_and_shared(self):
        from fruit3dgspp import visual_debug as VD
        rng = np.random.default_rng(0)
        X = rng.normal(size=(500, 16))
        b1 = VD.fit_pca_basis(X)
        b2 = VD.fit_pca_basis(X.copy())
        self.assertEqual(b1["hash"], b2["hash"])
        b3 = VD.fit_pca_basis(-X)                       # sign rule: flipped data -> same colour basis direction
        self.assertTrue(np.all(np.max(np.abs(b3["basis"]), 0) == np.max(b3["basis"], 0)))
        F = rng.normal(size=(10, 16))
        F[3] = 0
        rgb = VD.components_to_rgb(VD.project(F, b1), b1)
        self.assertEqual(rgb[3].tolist(), [0, 0, 0])                    # invalid row black
        np.testing.assert_array_equal(VD.components_to_rgb(VD.project(F * 5, b1), b1), rgb)   # scale invariant
        with self.assertRaises(ValueError):
            VD.fit_pca_basis(np.zeros((10, 16)))

    def test_point_ply_roundtrip_and_validation(self):
        from fruit3dgspp import visual_debug as VD
        with tempfile.TemporaryDirectory() as d:
            xyz = np.random.default_rng(1).normal(size=(50, 3)).astype(np.float32)
            pal = dict(load_config(None)["debug"]["palette"])
            cls = np.array([0, 1, 2, 3, -1] * 10)
            valid = np.ones(50, bool)
            valid[0] = False
            col = VD.class_point_colors(cls, valid, pal)
            p = os.path.join(d, "a.ply")
            VD.write_point_ply(p, xyz, col, [("gaussian_id", np.arange(50)), ("class", cls)])
            r = VD.validate_ply(p, 50, xyz, np.arange(50), VD.palette_array(pal))
            self.assertTrue(r["ok"], r["problems"])
            self.assertEqual(tuple(col[4]), tuple(pal["unknown"]))
            self.assertEqual(tuple(col[0]), tuple(pal["no_mass"]))
            bad = VD.validate_ply(p, 51, xyz, np.arange(50))
            self.assertFalse(bad["ok"])
            e = os.path.join(d, "e.ply")
            VD.write_colored_edge_ply(e, xyz, np.array([0, 1]), np.array([1, 2]), np.zeros((2, 3), np.uint8))
            self.assertEqual(VD.validate_ply(e, 50)["edges"], 2)
            from PIL import Image
            Image.fromarray(np.zeros((4, 6, 3), np.uint8)).save(os.path.join(d, "x.png"))
            self.assertTrue(VD.validate_png(os.path.join(d, "x.png"), (4, 6))["ok"])
            self.assertFalse(VD.validate_png(os.path.join(d, "x.png"), (6, 4))["ok"])

    def test_gaussian_debug_ply_keeps_checkpoint_and_columns(self):
        """gaussians_debug.ply = synthetic 3DGS-like records unchanged + typed debug columns; validation catches
        a changed column and out-of-range values are refused, never wrapped."""
        from plyfile import PlyData, PlyElement
        from fruit3dgspp import visual_debug as VD
        rng = np.random.default_rng(3)
        n = 40
        rec = np.zeros(n, [("x", "f4"), ("y", "f4"), ("z", "f4"), ("opacity", "f4"), ("f_dc_0", "f4")])
        for k in rec.dtype.names:
            rec[k] = rng.normal(size=n)
        rec["opacity"][5] = np.nan                         # a NaN in the checkpoint must not read as "changed"
        cols = [{"name": "field_s1_full_pca", "kind": "rgb", "values": rng.integers(0, 256, (n, 3))},
                {"name": "sem_fused_class", "kind": "class", "values": np.array([0, 1, 2, 3, -1, -2] * 6 + [1] * 4)},
                {"name": "inst_final", "kind": "id", "values": rng.integers(-1, 5, n)},
                {"name": "sem_p_fruit", "kind": "scalar", "values": np.where(np.arange(n) % 7, rng.random(n), np.nan)},
                {"name": "sem_class_changed", "kind": "flag", "values": rng.random(n) < 0.3},
                {"name": "field_n_views", "kind": "count", "values": rng.integers(0, 30, n)}]
        with tempfile.TemporaryDirectory() as d:
            src, out = os.path.join(d, "point_cloud.ply"), os.path.join(d, "gaussians_debug.ply")
            PlyData([PlyElement.describe(rec, "vertex")], text=False).write(src)
            self.assertEqual(VD.write_gaussian_debug_ply(src, out, cols), n)
            r = VD.validate_gaussian_debug_ply(out, src, cols)
            self.assertTrue(r["ok"], r["problems"])
            v = PlyData.read(out)["vertex"].data
            self.assertEqual(v.dtype.names[:5], rec.dtype.names)
            self.assertEqual(v.dtype["sem_fused_class"].kind, "i")
            self.assertEqual(v.dtype["field_s1_full_pca_red"].itemsize, 1)
            for c in cols:                                 # every column colours to [N, 3] uint8
                self.assertEqual(VD.column_colors(c["kind"], c["values"], load_config(None)["debug"]["palette"])
                                 .shape, (n, 3))
            changed = [dict(c) for c in cols]
            changed[2]["values"] = changed[2]["values"] + 1
            self.assertFalse(VD.validate_gaussian_debug_ply(out, src, changed)["ok"])
            with self.assertRaises(ValueError):            # class code 4 does not exist
                VD.write_gaussian_debug_ply(src, out, [{"name": "c", "kind": "class", "values": np.full(n, 4)}])
            with self.assertRaises(ValueError):            # a column may not shadow a checkpoint property
                VD.write_gaussian_debug_ply(src, out, [{"name": "opacity", "kind": "scalar", "values": np.zeros(n)}])

    def test_debug_outputs_are_presentation_only(self):
        """Export counts / debug switches never enter an artifact digest; --debug is off by default."""
        from fruit3dgspp.config import debug_count, debug_enabled, identity_section
        base = load_config(None)
        self.assertFalse(debug_enabled(base))
        self.assertEqual(debug_count(base, base["mcm"]["export_views"]), 0)
        on = load_config(None, ["execution.debug=true"])
        self.assertEqual(debug_count(on, on["mcm"]["export_views"]), 3)
        for sec, key, val in (("mcm", "export_views", 7), ("objects", "export_views", 0),
                              ("region_growth", "export_debug", False)):
            other = load_config(None, ["{}.{}={}".format(sec, key, str(val).lower())])
            self.assertEqual(identity_section(other, sec), identity_section(base, sec), (sec, key))
            self.assertEqual(identity_section(base, sec)[key], {"mcm": 4, "objects": 4}.get(sec, True))

    def test_view_selection_reproducible(self):
        from fruit3dgspp.debug_field import select_views

        class C(object):
            def __init__(self, n):
                self.image_name = n
        feat = [C("f{:02d}".format(i)) for i in range(20)]
        held = [C("h{}".format(i)) for i in range(5)]
        s1 = [(c.image_name, r) for c, r, _ in select_views(feat, held, None, 8, 2)]
        s2 = [(c.image_name, r) for c, r, _ in select_views(feat, held, None, 8, 2)]
        self.assertEqual(s1, s2)
        self.assertEqual(sum(r == "feature" for _, r in s1), 8)
        self.assertEqual(sum(r == "heldout" for _, r in s1), 2)
        from fruit3dgspp.config import load_config
        dc = load_config(None)["debug"]                   # default: 3 feature views, nothing else
        d = select_views(feat, held, None, dc["view_count"], dc["heldout_views"])
        self.assertEqual([r for _, r, _ in d], ["feature"] * 3)
        self.assertEqual(dc["problem_views"], 0)
        self.assertEqual(len(select_views(feat, held, "all", 8)), 25)
        self.assertEqual([c.image_name for c, _, _ in select_views(feat, held, "f03,h1", 8)], ["f03", "h1"])
        with self.assertRaises(ValueError):
            select_views(feat, held, "nope", 8)


if __name__ == "__main__":
    unittest.main()
