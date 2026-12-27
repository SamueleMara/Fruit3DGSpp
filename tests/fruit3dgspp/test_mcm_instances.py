"""MCM integration, Stages C / D (signatures, association, voting) on SYNTHETIC inputs (CPU).

Contributor lists, signatures, visibilities and descriptors are hand-made fixtures; the CPU transpose is the
production reference features.lifting.lift_reference_cpu. Nothing here is a result.
"""
import os
import unittest

import numpy as np

import _setup  # noqa: F401

from fruit3dgspp.reasoning import mcm_instances as MI


def _cfg():
    from fruit3dgspp.config import load_config
    c = load_config(None)
    return c["mcm"], c["object_segmentation"]


def _cpu_transpose(ids, w, N):
    """Transpose operator of explicit per-pixel contributor lists (production CPU reference)."""
    from fruit3dgspp.features.lifting import lift_reference_cpu

    def f(T):
        C = T.shape[0]
        S, _ = lift_reference_cpu(ids, w, T.reshape(C, -1).T, np.ones(T.shape[1] * T.shape[2], bool), N)
        return S
    return f


class SignatureTests(unittest.TestCase):

    def setUp(self):
        rng = np.random.default_rng(3)
        self.H, self.W, self.N = 12, 16, 40
        P = self.H * self.W
        self.ids = rng.integers(-1, self.N, (P, 5))              # -1 = no contributor
        self.w = rng.random((P, 5)) * 0.4
        self.label = rng.integers(-1, 6, (self.H, self.W))        # 6 regions + unassigned pixels

    def test_exact_masses_chunking_and_conservation(self):
        from fruit3dgspp.features.lifting import lift_reference_cpu
        T = _cpu_transpose(self.ids, self.w, self.N)
        z, un, sigs, st = MI.view_signatures(T, self.label, 6, 8)
        _, Zref = lift_reference_cpu(self.ids, self.w, np.zeros((self.H * self.W, 1)),
                                     np.ones(self.H * self.W, bool), self.N)
        np.testing.assert_allclose(z, Zref)
        for r, (ids, m) in enumerate(sigs):
            onehot = (self.label == r).reshape(-1, 1).astype(float)
            S, _ = lift_reference_cpu(self.ids, self.w, onehot, np.ones(len(onehot), bool), self.N)
            dense = np.zeros(self.N)
            dense[ids] = m
            np.testing.assert_allclose(dense, S[:, 0])               # exact, every contributor kept
        total = sum(np.bincount(ids, weights=m, minlength=self.N) for ids, m in sigs)
        np.testing.assert_allclose(total + un, z)                    # mass conservation
        self.assertLess(st["residual_rel"], 1e-12)
        z1, un1, sigs1, _ = MI.view_signatures(T, self.label, 6, 1)  # bounded chunks == one chunk
        for (a, ma), (b, mb) in zip(sigs, sigs1):
            np.testing.assert_array_equal(a, b)
            np.testing.assert_allclose(ma, mb)

    def test_observed_views_relative_to_best_view(self):
        """omega = z / max_v z >= fmin: an occluded (low-transmittance) contribution is not an observation."""
        Z = np.array([[1.0, 0.0, 0.2], [0.04, 0.0, 0.2], [0.5, 0.0, 0.0]])
        obs = MI.observed_views(Z, 0.05)
        self.assertEqual(obs[:, 0].tolist(), [True, False, True])     # 0.04 of the best view: occluded
        self.assertFalse(obs[:, 1].any())                              # never contributes
        self.assertEqual(obs[:, 2].tolist(), [True, True, False])      # z = 0 is never observed

    def test_violation_raises(self):
        T = _cpu_transpose(self.ids, self.w, self.N)

        def broken(Tm):
            out = T(Tm)
            if Tm.shape[0] != 2:
                out = out * 1.5                                      # regions explain more than z
            return out
        with self.assertRaises(RuntimeError):
            MI.view_signatures(broken, self.label, 6, 8)


def _views(spec, N, desc=None):
    """views list for RegionTable: spec = per view list of (gaussian ids, class); m = 1 per Gaussian."""
    e0 = np.eye(8, dtype=np.float32)[0] if desc is None else desc
    out = []
    for regions in spec:
        out.append({"signatures": [(np.asarray(ids, np.int64), np.ones(len(ids))) for ids, _ in regions],
                    "classes": [c for _, c in regions], "descriptors": [e0 for _ in regions],
                    "purity": [1.0 for _ in regions]})
    return out


def _run(spec, N, Z, VIS, sem_class=None, mc_over=None, sc_over=None, valid=None, status=None, p_t=None):
    mc, sc = _cfg()
    mc = dict(mc, **(mc_over or {}))
    sc = dict(sc, **(sc_over or {}))
    table = MI.RegionTable(_views(spec, N), N, Z)
    assoc = MI.associate(table, Z, VIS, mc)
    votes = MI.vote(table, Z, VIS, assoc["cluster"], assoc["ambiguous"], mc)
    sem_class = np.ones(N, np.int64) if sem_class is None else sem_class
    inst, cls, reason, origin, info = MI.decide(
        votes, sem_class, np.zeros(N, np.int64) if status is None else status,
        np.ones(N, bool) if valid is None else valid, np.ones(N) if p_t is None else p_t,
        assoc["cluster_voting_views"], mc, sc)
    return table, assoc, votes, inst, reason, origin, info


class StreamedContributionTests(unittest.TestCase):

    def _scene(self, seed, N=300, V=5):
        """Random SYNTHETIC views: supported Gaussians split into 6 regions of random class (fixture)."""
        rng = np.random.default_rng(seed)
        Z = np.where(rng.random((V, N)) < 0.8, rng.random((V, N)) * 2, 0.0).astype(np.float32)
        lab = rng.integers(-1, 6, N)                       # one surface label per Gaussian, shared by the views
        views = []
        for v in range(V):
            sup = np.nonzero(Z[v] > 0)[0]
            sigs = [(sup[lab[sup] == r], Z[v][sup[lab[sup] == r]] * 0.9) for r in range(6)]
            d = rng.normal(size=(6, 8)).astype(np.float32)
            views.append({"signatures": sigs, "classes": [int(c) for c in rng.choice([-1, 0, 1, 1, 2], 6)],
                          "descriptors": list(d / np.linalg.norm(d, axis=1, keepdims=True)), "purity": [1.0] * 6})
        return views, Z

    def test_streamed_spilled_equals_dense(self):
        """ViewContributions (sparse, spilled to disk, observability derived from z) gives the association and
        votes of the dense [V, N] arrays exactly, and observed counts match observed_views."""
        import shutil
        import tempfile
        mc, _ = _cfg()
        mc = dict(mc, min_shared_gaussians=1, min_common_fraction=0.2)
        for seed in range(4):
            views, Z = self._scene(seed)
            VIS = MI.observed_views(Z, mc["signature_min_fraction"])
            d = tempfile.mkdtemp()
            try:
                vc = MI.ViewContributions(Z.shape[1], fmin=mc["signature_min_fraction"], spill_dir=d)
                for v in range(len(Z)):
                    vc.add_view(Z[v].astype(np.float64))
                self.assertEqual(len(os.listdir(d)), 2 * len(Z))
                t0, t1 = MI.RegionTable(views, Z.shape[1], Z), MI.RegionTable(views, Z.shape[1], vc)
                a0, a1 = MI.associate(t0, Z, VIS, mc), MI.associate(t1, vc, None, mc)
                for k in a0["edges"]:
                    np.testing.assert_array_equal(np.asarray(a0["edges"][k]), np.asarray(a1["edges"][k]), k)
                np.testing.assert_array_equal(a0["cluster"], a1["cluster"])
                v0 = MI.vote(t0, Z, VIS, a0["cluster"], a0["ambiguous"], mc)
                v1 = MI.vote(t1, vc, None, a1["cluster"], a1["ambiguous"], mc)
                for k in v0:
                    np.testing.assert_array_equal(v0[k], v1[k], k)
                self.assertEqual([vc.observed_count(v) for v in range(len(Z))], VIS.sum(1).tolist())
                self.assertGreater(int((a0["edges"]["status"] == 1).sum()), 0)
            finally:
                shutil.rmtree(d)


class AssociationTests(unittest.TestCase):

    def test_identical_features_separate_fruits_stay_separate(self):
        N = 200
        A, B = np.arange(100), np.arange(100, 200)
        spec = [[(A, 1), (B, 1)]] * 3
        Z, VIS = np.ones((3, N), np.float32), np.ones((3, N), bool)
        table, assoc, votes, inst, reason, origin, info = _run(spec, N, Z, VIS)
        self.assertEqual(assoc["n_clusters"], 2)
        e = assoc["edges"]
        self.assertTrue(np.all(e["status"][(table.local[e["a"]] != table.local[e["b"]])] == 2))   # cannot-links
        self.assertEqual(len(np.unique(inst[A])), 1)
        self.assertEqual(len(np.unique(inst[B])), 1)
        self.assertNotEqual(inst[0], inst[150])
        self.assertTrue(np.all(inst >= 0) and np.all(origin == 1))

    def test_disconnected_fragments_join_through_another_view(self):
        N = 100
        spec = [[(np.arange(50), 1), (np.arange(50, 100), 1)], [(np.arange(100), 1)], [(np.arange(100), 1)]]
        Z, VIS = np.ones((3, N), np.float32), np.ones((3, N), bool)
        table, assoc, votes, inst, reason, origin, info = _run(spec, N, Z, VIS)
        self.assertEqual(assoc["n_clusters"], 1)                     # same-view fragments joined via views 1, 2
        self.assertTrue(np.all(inst == 0))
        self.assertEqual(int(np.sum(assoc["edges"]["status"] == 2)), 0)

    def test_no_common_support_is_unknown_not_a_match(self):
        N = 100
        Z = np.zeros((2, N), np.float32)
        VIS = np.zeros((2, N), bool)
        Z[0, :50] = VIS[0, :50] = 1
        Z[1, 50:] = VIS[1, 50:] = 1
        spec = [[(np.arange(50), 1)], [(np.arange(50, 100), 1)]]       # identical descriptors
        table, assoc, votes, inst, reason, origin, info = _run(spec, N, Z, VIS)
        self.assertEqual(len(assoc["edges"]["status"]), 0)           # unknown: neither edge nor cannot-link
        self.assertEqual(assoc["edges"]["unknown_pairs_without_shared_support"], 1)
        self.assertTrue(np.all(inst == -1))                          # single-view clusters: nothing accepted
        self.assertTrue(np.all(reason == 1))

    def test_bridge_never_joins_a_cannot_link(self):
        N = 200
        spec = [[(np.arange(100), 1)], [(np.arange(100, 200), 1)], [(np.arange(40, 160), 1)]]
        Z, VIS = np.ones((3, N), np.float32), np.ones((3, N), bool)
        table, assoc, votes, inst, reason, origin, info = _run(spec, N, Z, VIS)
        c = assoc["cluster"]
        self.assertNotEqual(c[0], c[1])                              # A and C never in one cluster
        self.assertEqual(assoc["transitive_violations"], 0)
        st = assoc["edges"]["status"]
        self.assertEqual(sorted(st.tolist()), [1, 2, 7])             # accepted, cannot-link, blocked
        self.assertTrue(assoc["ambiguous"][2])                       # the bridge region is ambiguous
        self.assertEqual(len(set(inst[inst >= 0])), len(set(inst[:100][inst[:100] >= 0]) | set(
            inst[100:][inst[100:] >= 0])))
        self.assertFalse(set(inst[:100][inst[:100] >= 0]) & set(inst[100:][inst[100:] >= 0]))

    def test_composite_regions_of_touching_fruits_vote_unknown(self):
        """Two fruits merged into one region in most views (consistent false local merge) never join them.

        Without the composite check the 5 pair regions (in A's cluster) outvote B's 3 own views (share 5/8)
        and B's Gaussians join A's object.
        """
        N = 200
        A, B, AB = np.arange(100), np.arange(100, 200), np.arange(200)
        spec = [[(A, 1), (B, 1)]] * 3 + [[(AB, 1)]] * 5
        Z, VIS = np.ones((8, N), np.float32), np.ones((8, N), bool)
        table, assoc, votes, inst, reason, origin, info = _run(spec, N, Z, VIS)
        comp = np.nonzero(table.view >= 3)[0]
        self.assertTrue(np.all(assoc["composite"][comp]) and np.all(assoc["ambiguous"][comp]))
        self.assertFalse(np.any(assoc["composite"][table.view < 3]))
        self.assertNotEqual(assoc["cluster"][0], assoc["cluster"][1])
        ia, ib = set(inst[A][inst[A] >= 0].tolist()), set(inst[B][inst[B] >= 0].tolist())
        self.assertFalse(ia & ib)                                    # no object holds both fruits
        self.assertLessEqual(len(ia), 1)
        self.assertLessEqual(len(ib), 1)

    def test_disjoint_small_subparts_do_not_make_a_composite(self):
        """Small disjoint patches of one fruit (cannot-linked to each other) leave the fruit region intact."""
        N = 100
        spec = [[(np.arange(100), 1)], [(np.arange(100), 1), (np.arange(10), 1)],
                [(np.arange(100), 1), (np.arange(50, 60), 1)]]
        Z, VIS = np.ones((3, N), np.float32), np.ones((3, N), bool)
        table, assoc, votes, inst, reason, origin, info = _run(spec, N, Z, VIS)
        self.assertIn(2, assoc["edges"]["status"].tolist())          # the two patches are cannot-linked
        self.assertFalse(np.any(assoc["composite"]))
        self.assertTrue(np.all(inst == inst[0]) and inst[0] >= 0)

    def test_deterministic_under_view_permutation(self):
        N = 200
        A, B = np.arange(100), np.arange(100, 200)
        spec = [[(A, 1), (B, 1)], [(B, 1), (A, 1)], [(np.arange(60), 1), (np.arange(60, 200), 1)]]
        Z, VIS = np.ones((3, N), np.float32), np.ones((3, N), bool)
        r1 = _run(spec, N, Z, VIS)[3]
        r2 = _run(spec[::-1], N, Z, VIS)[3]
        # the same partition of the Gaussians (ids may be renamed)
        pairs = set(zip(r1.tolist(), r2.tolist()))
        self.assertEqual(len(pairs), len(set(r1.tolist())))


class VotingTests(unittest.TestCase):

    def _table(self, spec, N, V):
        Z, VIS = np.ones((V, N), np.float32), np.ones((V, N), bool)
        mc, sc = _cfg()
        return MI.RegionTable(_views(spec, N), N, Z), Z, VIS, mc, sc

    def test_split_votes_are_ambiguous_and_nonfruit_vetoes(self):
        N = 60
        # two views per cluster: enough support views each, but a 50 / 50 split (low share and margin)
        table, Z, VIS, mc, sc = self._table([[(np.arange(N), 1)]] * 4, N, 4)
        votes = MI.vote(table, Z, VIS, np.array([0, 0, 1, 1]), np.zeros(4, bool), mc)
        self.assertTrue(np.allclose(votes["share"], 0.5))
        self.assertTrue(np.all(votes["support_views"] == 2))
        sem = np.ones(N, np.int64)
        sem[:10] = 2                                                   # confident leaf
        inst, cls, reason, origin, info = MI.decide(votes, sem, np.zeros(N), np.ones(N, bool), np.ones(N),
                                                    {0: [0, 1], 1: [2, 3]}, mc, sc)
        self.assertTrue(np.all(inst == -1))
        self.assertTrue(np.all(reason[10:] == 3) and np.all(reason[:10] == 0))
        self.assertTrue(np.all(cls[:10] == 2))                         # the four-class result is kept

    def test_vote_keys_do_not_overflow_int32(self):
        """(Gaussian, cluster, view) keys reach N * C * V > 2^31 (tree01: 3.1 M x 11 k x 344); the region table's
        int32 CSR indices must not wrap. Here 20 k Gaussians x 150 k cluster ids x 2 views ~ 6e9."""
        N, k = 20000, 150000
        hi = np.arange(N - 50, N)                                      # high Gaussian ids, one region per view
        table, Z, VIS, mc, sc = self._table([[(hi, 1)], [(hi, 1)]], N, 2)
        self.assertEqual(table.F.indices.dtype, np.int32)              # the case that wrapped
        votes = MI.vote(table, Z, VIS, np.array([k, k]), np.zeros(2, bool), mc)
        self.assertTrue(np.all(votes["winner"][hi] == k))
        self.assertTrue(np.all(votes["support_views"][hi] == 2))
        self.assertTrue(np.allclose(votes["cluster_mass"][hi], 2.0))
        self.assertTrue(np.all(votes["winner"][:N - 50] == -1) and np.all(votes["cluster_mass"][:N - 50] == 0))

    def test_unknown_mass_cannot_inflate_and_no_candidates(self):
        N = 60
        spec = [[(np.arange(N), 1)], [(np.arange(N), 1)]] + [[(np.arange(N), -1)]] * 5   # 5 views of unknown
        table, Z, VIS, mc, sc = self._table(spec, N, 7)
        votes = MI.vote(table, Z, VIS, np.array([0, 0, -1, -1, -1, -1, -1]), np.zeros(7, bool), mc)
        self.assertTrue(np.allclose(votes["share"], 1.0))
        self.assertTrue(np.allclose(votes["informative_fraction"], 2 / 7.0))
        inst, cls, reason, origin, info = MI.decide(votes, np.ones(N, np.int64), np.zeros(N), np.ones(N, bool),
                                                    np.ones(N), {0: [0, 1]}, mc, sc)
        self.assertTrue(np.all(inst == -1) and np.all(reason == 1))
        # no target region at all: zero accepted, explicit reason, no fallback
        table, Z, VIS, mc, sc = self._table([[(np.arange(N), 2)], [(np.arange(N), 2)]], N, 2)
        votes = MI.vote(table, Z, VIS, np.array([-1, -1]), np.zeros(2, bool), mc)
        inst, cls, reason, origin, info = MI.decide(votes, np.ones(N, np.int64), np.zeros(N), np.ones(N, bool),
                                                    np.ones(N), {}, mc, sc)
        self.assertTrue(np.all(inst == -1) and np.all(reason == MI.UNRESOLVED_NO_VOTE))

    def test_promotion_only_for_supported_ambiguous_and_small_objects(self):
        N = 60
        table, Z, VIS, mc, sc = self._table([[(np.arange(N), 1)], [(np.arange(N), 1)]], N, 2)
        votes = MI.vote(table, Z, VIS, np.array([0, 0]), np.zeros(2, bool), mc)
        sem = np.ones(N, np.int64)
        sem[:20] = -1
        status = np.zeros(N, np.int64)
        status[:20] = 3                                                # ambiguous margin
        valid = np.ones(N, bool)
        valid[:5] = False                                              # unsupported: never promoted
        p_t = np.ones(N)
        for refine, n_acc in ((False, 40), (True, 55)):
            inst, cls, reason, origin, info = MI.decide(votes, sem, status, valid, p_t, {0: [0, 1]},
                                                        dict(mc, refine_ambiguous=refine), sc)
            self.assertEqual(int((inst >= 0).sum()), n_acc)
            self.assertTrue(np.all(inst[:5] == -1))
        self.assertTrue(np.all(origin[5:20] == 2) and np.all(origin[20:] == 1))
        self.assertTrue(np.all(cls[inst >= 0] == 1))
        inst, cls, reason, origin, info = MI.decide(votes, sem, status, valid, p_t, {0: [0, 1]}, mc,
                                                    dict(sc, min_object_gaussians=50))
        self.assertTrue(np.all(inst == -1))
        self.assertTrue(np.all(reason[20:] == MI.UNRESOLVED_REJECTED_OBJECT))


if __name__ == "__main__":
    unittest.main()


class VectorisedAssociationTests(unittest.TestCase):
    """The vectorised association (pruned cannot-links, CSR union-find) against the pre-2026-12-21 per-pair
    reference kept verbatim in _mcm_reference (SYNTHETIC random scenes; nothing here is a result)."""

    @staticmethod
    def _scene(seed, V=6, K=7, per=40):
        """K fruits of `per` Gaussians plus clutter; each view sees a random subset and splits / merges them."""
        rng = np.random.default_rng(seed)
        N = K * per + 60
        Z = np.where(rng.random((V, N)) < 0.85, 0.2 + rng.random((V, N)), 0.0).astype(np.float32)
        proto = rng.normal(size=(K, 8))
        views = []
        for v in range(V):
            seen = [k for k in range(K) if rng.random() < 0.75]
            rng.shuffle(seen)
            sigs, classes, descs = [], [], []
            used = np.zeros(N, bool)
            while seen:
                k = seen.pop()
                g = np.arange(k * per, (k + 1) * per)
                r = rng.random()
                if r < 0.2 and seen:                              # two touching fruits merged in this view
                    k2 = seen.pop()
                    g = np.concatenate([g, np.arange(k2 * per, (k2 + 1) * per)])
                    parts = [g]
                elif r < 0.4:                                     # fruit split into two pieces
                    parts = [g[:per // 2], g[per // 2:]]
                elif r < 0.5:                                     # small fragment only
                    parts = [g[: per // 4]]
                else:
                    parts = [g]
                for gg in parts:
                    gg = gg[(Z[v, gg] > 0) & ~used[gg]]
                    if len(gg) == 0:
                        continue
                    used[gg] = True
                    sigs.append((gg, Z[v, gg] * 0.9))
                    classes.append(int(rng.choice([1, 1, 1, 1, -1, 2])))
                    d = proto[k] + rng.normal(scale=0.3, size=8)
                    descs.append(d / np.linalg.norm(d))
            views.append({"signatures": sigs, "classes": classes, "descriptors": descs,
                          "purity": [float(rng.choice([1.0, 1.0, 0.3]))] * len(sigs)})
        return views, Z

    def test_matches_reference_on_random_scenes(self):
        import _mcm_reference as REF
        mc, _ = _cfg()
        mc = dict(mc, min_shared_gaussians=2)
        checked = {"cannot_kept": 0, "cannot_dropped": 0, "blocked": 0, "composite": 0}
        for seed in range(12):
            views, Z = self._scene(seed)
            VIS = MI.observed_views(Z, mc["signature_min_fraction"])
            table = MI.RegionTable(views, Z.shape[1], Z)
            new, ref = MI.associate(table, Z, VIS, mc), REF.associate(table, Z, VIS, mc)
            for k in ("cluster", "ambiguous", "composite"):
                np.testing.assert_array_equal(new[k], ref[k], "seed {} {}".format(seed, k))
            self.assertEqual(new["n_clusters"], ref["n_clusters"])
            self.assertEqual(new["cluster_voting_views"], ref["cluster_voting_views"])
            re, ne = ref["edges"], new["edges"]
            self.assertEqual(ne["unknown_pairs_without_shared_support"], re["unknown_pairs_without_shared_support"])
            # expected edges: the reference's, minus cannot-links between positive-edge components
            from scipy.sparse import coo_matrix
            from scipy.sparse.csgraph import connected_components
            p = np.isin(re["status"], (1, 7, 8))
            _, comp = connected_components(coo_matrix((np.ones(int(p.sum())), (re["a"][p], re["b"][p])),
                                                      shape=(table.n, table.n)), directed=False)
            drop = (re["status"] == 2) & (comp[re["a"]] != comp[re["b"]])
            self.assertEqual(ne["cannot_links_between_components"], int(drop.sum()))
            for k in ("a", "b", "status"):
                np.testing.assert_array_equal(ne[k], re[k][~drop], "seed {} {}".format(seed, k))
            for k in MI._EDGE_FLOAT_COLS:
                # cosines are float32 dot products: one matrix product instead of per-pair np.dot rounds
                # differently by <= ~1e-7 (it enters the score); every other cue is computed identically.
                # Diagnostic cues are stored float32 (MI._EDGE_DTYPES): equal to the reference rounded to float32
                self.assertEqual(ne[k].dtype, MI._edge_dtype(k), k)
                exp = re[k][~drop].astype(MI._edge_dtype(k))
                tol = 1e-6 if k in ("cosine", "score") else (1e-12 if ne[k].dtype == np.float64 else 0.0)
                np.testing.assert_allclose(ne[k], exp, rtol=0, atol=tol, equal_nan=True,
                                           err_msg="seed {} {}".format(seed, k))
            checked["cannot_kept"] += int((ne["status"] == 2).sum())
            checked["cannot_dropped"] += int(drop.sum())
            checked["blocked"] += int((ne["status"] == 7).sum())
            checked["composite"] += int(new["composite"].sum())
        # the fixtures exercise every branch that the pruning and the CSR union-find touch
        self.assertTrue(all(v > 0 for v in checked.values()), checked)

    def test_union_find_matches_reference(self):
        import _mcm_reference as REF
        rng = np.random.default_rng(0)
        for _ in range(30):
            n = 40
            E = rng.integers(10, 80)
            a, b = rng.integers(0, n, E), rng.integers(0, n, E)
            m = a != b
            a, b = a[m], b[m]
            score = np.round(rng.random(len(a)), 2)              # ties exercise the (a, b) tie-break
            C = rng.integers(0, 25)
            ca, cb = rng.integers(0, n, C), rng.integers(0, n, C)
            mm = ca != cb
            r1 = MI.constrained_union_find(n, a, b, score, ca[mm], cb[mm], 0.05)
            r0 = REF.constrained_union_find(n, a, b, score, ca[mm], cb[mm], 0.05)
            # same partition (representatives may differ), statuses, ambiguity, blocked edges
            self.assertEqual(len(set(zip(r0[0].tolist(), r1[0].tolist()))), len(set(r0[0].tolist())))
            self.assertEqual(len(set(r0[0].tolist())), len(set(r1[0].tolist())))
            np.testing.assert_array_equal(r0[1], r1[1])
            np.testing.assert_array_equal(r0[2], r1[2])
            self.assertEqual(list(r0[3]), list(r1[3]))
