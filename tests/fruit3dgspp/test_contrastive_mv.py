"""Backend contrastive_mv: pair evidence, signed affinity, partition (spec Multiview_Contrastive_Clustering, sec. 12).

Every input here is SYNTHETIC (hand-made views, points, embeddings and graphs, or the rasterized MCM fixture with
FAKE SAM proposals). The numbers checked are properties of the implementation on fixtures, not results.
"""
import itertools
import os
import unittest

import numpy as np

import _setup  # noqa: F401
from test_mcm_extraction import HAVE_FEATURES, McmFixture

EV = None


def _ev(**kw):
    """contrastive_mv defaults with overrides (a plain dict)."""
    from fruit3dgspp.config import DEFAULTS
    import copy
    ev = copy.deepcopy(DEFAULTS["contrastive_mv"])
    ev.update(kw)
    return ev


def _view(n, entries, n_regions, center=(0.0, 0.0, -10.0), z=None, parents=(), fruit_masks=None, name="v"):
    """SYNTHETIC per-view observation: entries [(node, region, q)], every region fully known fruit unless
    fruit_masks gives the per-mask fruit share; parents [(child region, parent mask)]."""
    node = np.array([e[0] for e in entries], np.int64)
    reg = np.array([e[1] for e in entries], np.int32)
    q = np.array([e[2] for e in entries], np.float32)
    zz = np.ones(n, np.float32) * 10.0 if z is None else np.asarray(z, np.float32)
    R = n_regions
    px = np.full(R, 100, np.int64)
    fr = px.copy() if fruit_masks is None else (np.asarray(fruit_masks) * 100).astype(np.int64)
    pr = np.array([p[0] for p in parents], np.int64)
    pp = np.array([p[1] for p in parents], np.int64)
    o = np.lexsort((pp, pr)) if len(pr) else np.zeros(0, np.int64)
    ptr = np.zeros(R + 1, np.int64)
    np.add.at(ptr, pr[o] + 1, 1)
    return {"z_idx": np.arange(n, dtype=np.int64), "z": zz, "node": node, "region": reg, "q": q,
            "region_px": px, "region_known": px, "region_fruit": fr, "mask_px": px, "mask_known": px,
            "mask_fruit": fr, "quality": np.ones(R, np.float32), "parent_ptr": np.cumsum(ptr),
            "parent_idx": pp[o], "center": np.asarray(center, np.float64), "n_regions": np.int64(R),
            "image_name": np.array(name)}


class EvidenceTests(unittest.TestCase):
    """Exact observations, pair evidence, direction bins and aggregation on SYNTHETIC inputs."""

    def test_observation_matches_brute_force_compositing(self):
        """q from the transpose equals brute-force per-region mass / total; uncovered mass never enters k."""
        from fruit3dgspp.reasoning.instance_pair_evidence import observe_view
        rng = np.random.default_rng(0)
        N, H, W = 5, 6, 7
        beta = rng.random((N, H, W)) * (rng.random((N, H, W)) > 0.4)       # SYNTHETIC contribution weights
        beta[4] = 0.0                                                    # Gaussian 4: occluded everywhere
        lab = rng.integers(-1, 3, (H, W))
        def transpose(T):
            """CPU contributor reference: sum_p beta_i(p) T_c(p)."""
            return np.einsum("nhw,chw->nc", beta, T)
        o = observe_view(transpose, lab, 3, chunk=2)
        z = beta.reshape(N, -1).sum(1)
        self.assertTrue(np.array_equal(o["z_idx"], np.nonzero(z > 0)[0]))
        for a, r, q in zip(o["node"], o["region"], o["q"]):
            m = beta[a][lab == r].sum()
            self.assertAlmostEqual(float(q), m / z[a], places=5)
        k = np.bincount(o["node"], weights=o["q"], minlength=N)
        covered = np.array([beta[a][lab >= 0].sum() / z[a] if z[a] else 0 for a in range(N)])
        self.assertTrue(np.allclose(k, covered, atol=1e-5))
        self.assertTrue(np.all(k <= 1 + 1e-6))
        self.assertNotIn(4, set(o["node"].tolist()))                     # no contribution -> no evidence row

    def test_pair_evidence_same_different_unknown(self):
        """Same proposal -> s; distinct dominant reliable proposals -> d; unobserved / unlabelled -> nothing."""
        from fruit3dgspp.reasoning.instance_pair_evidence import view_pair_evidence
        ev = _ev()
        n = 5
        v = _view(n, [(0, 0, 0.9), (1, 0, 0.8), (2, 1, 0.9), (3, 1, 0.3)], 2,
                  z=[10, 10, 10, 10, 0.1])
        ei, ej = np.array([0, 0, 0, 3]), np.array([1, 2, 4, 2])
        r = view_pair_evidence(v, ei, ej, np.full(n, 10.0), ev, n)
        got = {int(e): (s, d) for e, s, d in zip(r["sel"], r["s"], r["d"])}
        self.assertAlmostEqual(got[0][0], 0.72, places=5)               # 0-1 share proposal 0
        self.assertEqual(got[0][1], 0.0)
        self.assertAlmostEqual(got[1][1], 0.81, places=5)               # 0-2 dominant in different proposals
        self.assertNotIn(2, got)                                         # node 4 not observed (z, omega)
        self.assertNotIn(3, got)                                         # node 3: known coverage 0.3 < 0.5
        for e in got:
            self.assertLessEqual(sum(got[e]), 1.0 + 1e-9)

    def test_shared_fruit_parent_and_canopy_region_give_no_negative_or_positive(self):
        """Fragments under a fruit-supported parent give no negative; a non-fruit region gives no positive."""
        from fruit3dgspp.reasoning.instance_pair_evidence import view_pair_evidence
        ev = _ev()
        n = 4
        # regions 0, 1 fragments of one fruit inside raw mask 2 (fruit-supported); region 3 is canopy (no fruit)
        v = _view(n, [(0, 0, 0.9), (1, 1, 0.9), (2, 3, 0.9), (3, 3, 0.9)], 4, parents=[(0, 2), (1, 2)],
                  fruit_masks=[1.0, 1.0, 1.0, 0.0])
        r = view_pair_evidence(v, np.array([0, 2]), np.array([1, 3]), np.full(n, 10.0), ev, n)
        self.assertEqual(len(r["sel"]), 0)
        self.assertTrue(r["discounted_parent"][0])
        r2 = view_pair_evidence(v, np.array([0]), np.array([1]), np.full(n, 10.0), _ev(negative_parent_rule=False),
                                n)
        self.assertAlmostEqual(float(r2["d"][0]), 0.81, places=5)

    def test_fruit_level_scope_keeps_negatives_under_a_composite_parent(self):
        """SYNTHETIC: two fruit proposals 0, 1 under a raw mask 2 that holds both (composite: >= 2 fruit-supported
        proposals). Scope fruit_supported discounts their negative; fruit_level keeps it (d = 0.81), and still
        discounts under a non-composite parent (mask 2 holding proposal 0 and a non-fruit proposal 3)."""
        from fruit3dgspp.reasoning.instance_pair_evidence import region_reliability, view_pair_evidence
        n = 3
        v = _view(n, [(0, 0, 0.9), (1, 1, 0.9), (2, 2, 0.9)], 3, parents=[(0, 2), (1, 2)])
        self.assertTrue(region_reliability(v, _ev())[2][2])               # mask 2 is composite
        ei, ej, zmax = np.array([0]), np.array([1]), np.full(n, 10.0)
        r_sup = view_pair_evidence(v, ei, ej, zmax, _ev(), n)
        self.assertEqual(len(r_sup["sel"]), 0)
        self.assertTrue(r_sup["discounted_parent"][0])
        r_lvl = view_pair_evidence(v, ei, ej, zmax, _ev(negative_parent_scope="fruit_level"), n)
        self.assertFalse(r_lvl["discounted_parent"][0])
        self.assertAlmostEqual(float(r_lvl["d"][0]), 0.81, places=5)
        # non-composite fruit parent (mask 3 is fruit-supported and holds 0 and 1, where 1 is a non-fruit mask
        # region only for the composite count): build it with proposal 1 not fruit-supported at mask level
        v2 = _view(4, [(0, 0, 0.9), (1, 1, 0.9), (2, 3, 0.9)], 4, parents=[(0, 3), (1, 3)])
        v2["mask_fruit"] = np.array([100, 0, 100, 100], np.int64)        # raw mask 1 itself is not fruit
        rel, msup, comp = region_reliability(v2, _ev())
        self.assertTrue(rel[0] and rel[1] and msup[3] and not comp[3])
        r2 = view_pair_evidence(v2, ei, ej, np.full(4, 10.0), _ev(negative_parent_scope="fruit_level"), 4)
        self.assertTrue(r2["discounted_parent"][0])

    def test_bins_deterministic_duplicates_do_not_inflate_and_order_invariant(self):
        """Duplicate views in one direction bin count once; view order does not change the aggregate."""
        from fruit3dgspp.reasoning.instance_pair_evidence import direction_bins, edge_evidence
        b1, nb = direction_bins(np.array([[0, 0, 1.0], [0, 0, -1.0], [1, 0, 0], [0.0, 1, 0]]), 15)
        b2, _ = direction_bins(np.array([[0, 0, 1.0], [0, 0, -1.0], [1, 0, 0], [0.0, 1, 0]]), 15)
        self.assertTrue(np.array_equal(b1, b2))
        self.assertEqual(len(set(b1.tolist())), 4)
        self.assertTrue(np.all((b1 >= 0) & (b1 < nb)))
        n = 3
        pts = np.array([[0, 0, 0], [0.1, 0, 0], [0.2, 0, 0.0]])
        same = _view(n, [(0, 0, 0.9), (1, 0, 0.9), (2, 1, 0.9)], 2, center=(0, 0, -10))
        ei, ej = np.array([0, 1]), np.array([1, 2])
        ev = _ev()
        one = edge_evidence([same], ei, ej, pts, ev, n, log=lambda *a: None)
        dup = edge_evidence([same] * 5, ei, ej, pts, ev, n, log=lambda *a: None)
        self.assertTrue(np.allclose(one["S_pos_all"], dup["S_pos_all"]))
        self.assertTrue(np.allclose(one["S_neg_all"], dup["S_neg_all"]))
        other = _view(n, [(0, 0, 0.9), (1, 1, 0.9), (2, 1, 0.9)], 2, center=(10, 0, 0))
        side = _view(n, [(0, 0, 0.9), (1, 0, 0.9), (2, 1, 0.9)], 2, center=(0, 10, 0))
        a = edge_evidence([same, other, side], ei, ej, pts, ev, n, log=lambda *a: None)
        b = edge_evidence([side, same, other], ei, ej, pts, ev, n, log=lambda *a: None)
        self.assertTrue(np.allclose(a["S_pos_all"], b["S_pos_all"]) and np.allclose(a["S_neg_all"], b["S_neg_all"]))

    def test_signed_evidence_neutral_and_pseudo_labels(self):
        """No evidence -> A 0.5, R 0, U 0; conflicting evidence is not a hard negative."""
        from fruit3dgspp.reasoning.instance_pair_evidence import pseudo_labels, signed_evidence
        A, R, U, conf = signed_evidence([0.0, 3.0, 0.0, 2.0], [0.0, 0.0, 3.0, 2.0], 1.0, 2.0)
        self.assertEqual((A[0], R[0], U[0]), (0.5, 0.0, 0.0))
        self.assertGreater(U[1], 0)
        self.assertLess(U[2], 0)
        self.assertAlmostEqual(conf[3], 0.5)
        ev = _ev()
        evd = {"S_pos_all": np.array([3.0, 0.0, 2.0, 0.0]), "S_neg_all": np.array([0.0, 3.0, 2.0, 2.0]),
               "pos_bins_all": np.array([3, 0, 2, 0]), "neg_bins_all": np.array([0, 3, 2, 1]),
               "max_pos_bin_all": np.array([0.9, 0.0, 0.9, 0.0]), "observed_views": np.array([3, 3, 3, 1]),
               "discounted_parent_views": np.zeros(4, np.int64)}
        lab, hard, reason = pseudo_labels(evd, "all", ev)
        self.assertEqual(lab.tolist(), [1, -1, 0, 0])
        self.assertEqual(hard.tolist(), [False, True, False, False])
        self.assertEqual(reason[2], 5)                                   # conflicting

    def test_composite_keys_do_not_overflow_at_tree_scale(self):
        """Evidence keys beyond 2^31 group exactly (int64 composite ids)."""
        from fruit3dgspp.reasoning.instance_pair_evidence import _reduce
        keys = np.array([5_000_000_000, 3, 5_000_000_000, 2 ** 40], np.int64)
        k, w, ws, wd, cnt, wmax = _reduce(keys, np.array([1.0, 2, 3, 4]), np.ones(4), np.zeros(4), np.ones(4))
        self.assertEqual(k.tolist(), [3, 5_000_000_000, 2 ** 40])
        self.assertEqual(w.tolist(), [2.0, 4.0, 4.0])
        self.assertEqual(wmax.tolist(), [2.0, 3.0, 4.0])


class GraphTests(unittest.TestCase):
    """Adaptive local graph on SYNTHETIC point sets."""

    def test_scale_invariance_duplicates_and_degenerate_sets(self):
        """d_ij is invariant to isotropic rescaling; duplicates, single and empty sets are handled."""
        from fruit3dgspp.reasoning.instance_pair_evidence import adaptive_graph
        rng = np.random.default_rng(1)
        pts = np.concatenate([rng.normal(0, 0.01, (60, 3)), rng.normal(1, 0.2, (60, 3))])   # two densities
        a = adaptive_graph(pts, 12, 24, 6.0)
        b = adaptive_graph(pts * 37.5, 12, 24, 6.0)
        self.assertTrue(np.array_equal(a["i"], b["i"]) and np.array_equal(a["j"], b["j"]))
        self.assertTrue(np.allclose(a["d"], b["d"]))
        self.assertTrue(np.all(a["i"] < a["j"]))
        dup = adaptive_graph(np.zeros((5, 3)), 3, 4, 6.0)
        self.assertTrue(dup["info"]["spacing"]["degenerate"])
        for m in (0, 1):
            g = adaptive_graph(np.zeros((m, 3)), 3, 4, 6.0)
            self.assertEqual(g["info"]["edges"], 0)


class AffinityTests(unittest.TestCase):
    """Signed affinity model and calibration on SYNTHETIC features."""

    def test_monotone_neutral_and_cost_sign(self):
        """A rises with C and U, falls with D; c = logit(A) has the sign of A - 0.5."""
        from fruit3dgspp.reasoning.signed_affinity import FALLBACK, affinity, signed_cost
        base = affinity(0.5, 2.0, 0.0, FALLBACK)
        self.assertGreater(affinity(0.9, 2.0, 0.0, FALLBACK), base)
        self.assertLess(affinity(0.5, 4.0, 0.0, FALLBACK), base)
        self.assertGreater(affinity(0.5, 2.0, 0.5, FALLBACK), base)
        self.assertLess(affinity(0.5, 2.0, -0.5, FALLBACK), base)
        c = signed_cost(np.array([0.2, 0.5, 0.9]))
        self.assertTrue(c[0] < 0 and abs(c[1]) < 1e-9 and c[2] > 0)
        self.assertTrue(np.isfinite(signed_cost(np.array([0.0, 1.0]))).all())

    def test_fit_recovers_separation_and_respects_disabled_cues(self):
        """The fitted model separates SYNTHETIC classes; a disabled cue keeps weight 0; weights stay >= 0."""
        from fruit3dgspp.reasoning.signed_affinity import auc, affinity, fit_logistic
        rng = np.random.default_rng(2)
        n = 400
        y = rng.random(n) < 0.5
        X = np.stack([np.where(y, 0.8, 0.1) + rng.normal(0, 0.1, n), rng.random(n) * 3,
                      np.where(y, 0.4, -0.4) + rng.normal(0, 0.2, n)], 1)
        coef, _ = fit_logistic(X, y, np.ones(n), 0.01, (True, True, True))
        self.assertGreater(auc(affinity(X[:, 0], X[:, 1], X[:, 2], coef), y), 0.95)
        self.assertTrue(all(coef[k] >= 0 for k in ("w_f", "w_d", "w_v")))
        c2, _ = fit_logistic(X, y, np.ones(n), 0.01, (True, True, False))
        self.assertEqual(c2["w_v"], 0.0)

    def test_insufficient_examples_fall_back(self):
        """Too few pseudo-labelled examples -> declared FALLBACK coefficients with a reason."""
        from fruit3dgspp.reasoning.signed_affinity import calibrate
        E = 6
        z = np.zeros(E)
        evd = {k + s: z for k in ("S_pos_", "S_neg_") for s in ("A", "B")}
        lab = np.array([1, 1, -1, 0, 0, 0], np.int8)
        coef, rec = calibrate(np.arange(E), np.arange(E) + 1, np.random.default_rng(0).random((E + 1, 3)), z, z,
                              evd, ((lab, z + 1), (lab, z + 1)), _ev(), (True, True, True), log=lambda *a: None)
        self.assertEqual(rec["status"], "FALLBACK")
        self.assertIn("too few", rec["reason"])


    def test_em_prior_recovers_a_known_prior_and_fallback_skips_the_shift(self):
        """em_prior recovers the class prior of SYNTHETIC posteriors made by a balanced-calibrated model
        (likelihood ratio fixed, true prior 0.8); apply_cost_prior shifts costs by log(pi/(1-pi)) only when the
        calibration is not the FALLBACK, and rejects an unknown mode."""
        from fruit3dgspp.reasoning.signed_affinity import apply_cost_prior, em_prior, signed_cost
        rng = np.random.default_rng(5)
        n, pi_true = 20000, 0.8
        y = rng.random(n) < pi_true
        x = np.where(y, rng.normal(1.0, 1.0, n), rng.normal(-1.0, 1.0, n))
        A = 1.0 / (1.0 + np.exp(-2.0 * x))  # exact balanced posterior of N(+1,1) vs N(-1,1)
        pi, _, conv = em_prior(A)
        self.assertTrue(conv)
        self.assertAlmostEqual(pi, pi_true, delta=0.02)
        c = signed_cost(A)
        c2, s2, rec, msg = apply_cost_prior(c, A, "em_prior_shift", "OK")
        self.assertEqual(rec["mode"], "em_prior_shift")
        self.assertTrue(np.allclose(c2 - c, np.log(pi / (1 - pi))))
        self.assertTrue(np.allclose(s2, c2 - c))
        self.assertIn("EM prior shift", msg)
        # exempt edges (reliable repulsive) keep logit A; the prior itself is estimated on A_ref unchanged
        ex = np.zeros(n, bool)
        ex[:100] = True
        c5, s5, rec5, _ = apply_cost_prior(c, A, "em_prior_shift", "OK", exempt=ex)
        self.assertTrue(np.array_equal(c5[ex], c[ex]) and np.all(s5[ex] == 0))
        self.assertTrue(np.allclose(c5[~ex], c2[~ex]))
        self.assertEqual(rec5["exempt_edges"], 100)
        self.assertAlmostEqual(rec5["pi_same"], rec["pi_same"])
        with self.assertRaises(ValueError):
            apply_cost_prior(c, A, "em_prior_shift", "OK", exempt=ex[:5])
        c3, s3, rec3, msg3 = apply_cost_prior(c, A, "em_prior_shift", "FALLBACK")
        self.assertTrue(np.array_equal(c3, c) and np.all(s3 == 0))
        self.assertEqual(rec3["mode"], "balanced")
        self.assertIn("skipped", rec3)
        self.assertIn("skipped", msg3)
        c4, _, rec4, msg4 = apply_cost_prior(c, A, "balanced", "OK")
        self.assertTrue(np.array_equal(c4, c) and rec4 == {"mode": "balanced"} and msg4 is None)
        with self.assertRaises(ValueError):
            apply_cost_prior(c, A, "other", "OK")


class PartitionTests(unittest.TestCase):
    """Cores, growth and refinement on SYNTHETIC signed graphs."""

    def test_attach_unsupported_needs_unanimous_neighbours_and_no_hard_link(self):
        """SYNTHETIC path graph: an unsupported node joins an instance only with >= 2 assigned local neighbours
        that all agree and no hard link; attachments propagate over passes; disagreement or a hard link blocks."""
        from fruit3dgspp.reasoning.contrastive_partition import attach_unsupported
        # nodes 0,1 in instance 0; node 2 unsupported touching 0 and 1 -> attaches; node 3 unsupported touching
        # 1 and 2 -> attaches on pass 2; node 4 unsupported touching 0 (inst 0) and 5 (inst 1) -> stays;
        # node 6 unsupported touching 0 and 1 but hard-linked to 0 -> stays; node 7 unsupported, one neighbour
        ei = np.array([0, 1, 1, 2, 0, 5, 0, 1, 0, 9])
        ej = np.array([2, 2, 3, 3, 4, 4, 6, 6, 7, 8])
        lab = np.array([0, 0, -1, -1, -1, 1, -1, -1, -1, -1])
        uns = np.zeros(10, bool)
        uns[[2, 3, 4, 6, 7]] = True
        full = PartitionTests._graph(10, [(int(a), int(b), 1.0, True) for a, b in zip(ei, ej)], hard=[6])
        out, att, passes = attach_unsupported(full, lab, uns, max_passes=5)
        self.assertEqual(out[2], 0)
        self.assertEqual(out[3], 0)
        self.assertEqual(out[4], -1)
        self.assertEqual(out[6], -1)
        self.assertEqual(out[7], -1)
        self.assertTrue(att[2] and att[3] and not att[4] and not att[6] and not att[7])
        self.assertGreaterEqual(passes, 2)
        self.assertTrue(np.array_equal(out[[0, 1, 5]], lab[[0, 1, 5]]))
        once, _, _ = attach_unsupported(full, lab, uns, max_passes=1)
        self.assertEqual(once[2], 0)
        self.assertEqual(once[3], -1)  # needs the second pass

    def test_attachment_checks_lifted_and_same_pass_hard_links_and_verification_retracts(self):
        """SYNTHETIC: a LIFTED hard link to a member blocks the attachment (the old local-only check missed it);
        two unsupported nodes hard-linked to each other, both proposed in the same pass, are not both attached;
        verify_hard retracts the attached endpoint of a remaining violation and refuses a supported one."""
        from fruit3dgspp.reasoning.contrastive_partition import attach_unsupported, verify_hard
        # instance 0 = {0, 1, 2}; node 3 touches 0, 1 (local) and is hard-linked to 2 through a LIFTED edge;
        # nodes 4, 5 both touch 0 and 1 and are hard-linked to each other (local edge)
        edges = [(0, 1, 2.0, True), (1, 2, 2.0, True), (0, 3, 1.0, True), (1, 3, 1.0, True), (2, 3, -3.0, False),
                 (0, 4, 1.0, True), (1, 4, 1.0, True), (0, 5, 1.0, True), (1, 5, 1.0, True), (4, 5, -3.0, True)]
        full = PartitionTests._graph(6, edges, hard=[4, 9])
        lab = np.array([0, 0, 0, -1, -1, -1])
        uns = np.array([False, False, False, True, True, True])
        out, att, _ = attach_unsupported(full, lab, uns, max_passes=3)
        self.assertEqual(out[3], -1)                                      # lifted hard link to member 2
        self.assertEqual(int((out[[4, 5]] == 0).sum()), 1)                # only one of the hard-linked pair
        self.assertEqual(out[4], 0)                                       # node-id order: 4 first
        # verification: force a violation through an attached node, and one between supported nodes
        bad = np.array([0, 0, 0, 0, -1, -1])
        fixed, ret = verify_hard(full, bad, np.array([False, False, False, True, False, False]))
        self.assertEqual(ret, [3])
        self.assertEqual(fixed[3], -1)
        with self.assertRaises(RuntimeError):
            verify_hard(full, bad, np.zeros(6, bool))


    @staticmethod
    def _graph(n, edges, hard=(), rep=(), shift=None):
        """Graph from [(i, j, c, local)]; A = sigmoid(c); rep: DIFFERENT edge indices; shift [E] or None."""
        from fruit3dgspp.reasoning.contrastive_partition import Graph
        ei = np.array([e[0] for e in edges])
        ej = np.array([e[1] for e in edges])
        c = np.array([e[2] for e in edges], float)
        loc = np.array([e[3] for e in edges], bool)
        hd = np.zeros(len(edges), bool)
        hd[list(hard)] = True
        rp = np.zeros(len(edges), bool)
        rp[list(rep)] = True
        A = 1 / (1 + np.exp(-c))
        return Graph(n, ei, ej, c, A, np.ones(len(edges)), np.zeros(len(edges)), np.ones(len(edges)), loc, hd,
                     shift=shift, rep=rp)

    def test_growth_score_adds_the_edge_shift_and_graph_checks_lengths(self):
        """SYNTHETIC: with a per-edge prior shift the growth score is the affinity with the shift added to the
        intercept (minimum over the incident edges into the instance); a wrong attribute length fails."""
        from fruit3dgspp.reasoning.contrastive_partition import _candidate_scores
        from fruit3dgspp.reasoning.signed_affinity import affinity
        edges = [(0, 1, 2.0, True), (2, 0, 1.0, True), (2, 1, 1.0, True)]
        E = np.array([[1.0, 0.0], [1.0, 0.0], [0.6, 0.8]])
        model = {"b": -1.0, "w_f": 2.0, "w_d": 0.0, "w_v": 0.0}
        labels = np.array([0, 0, -1])
        proto = np.array([[1.0, 0.0]])
        g0 = self._graph(3, edges)
        g1 = self._graph(3, edges, shift=np.array([0.0, 3.0, 1.5]))
        a0 = _candidate_scores(g0, 2, labels, E, proto, model)[0][0]
        a1 = _candidate_scores(g1, 2, labels, E, proto, model)[0][0]
        self.assertAlmostEqual(a0, float(affinity(0.6, 1.0, 0.0, model)))
        self.assertAlmostEqual(a1, float(affinity(0.6, 1.0, 0.0, dict(model, b=model["b"] + 1.5))))
        with self.assertRaises(ValueError):
            self._graph(3, edges, shift=np.zeros(2))

    def test_split_on_different_cuts_an_instance_only_when_the_objective_improves(self):
        """SYNTHETIC: two attractive blobs joined by weak positive edges and one DIFFERENT edge of negative cost
        form one instance; refinement splits it only with split_on_different (no hard link, repulsive fraction
        below split_min_repulsive_fraction), and only because the cut lowers the objective."""
        from fruit3dgspp.reasoning.contrastive_partition import objective, refine
        edges = []
        for b in (range(0, 8), range(8, 16)):
            edges += [(i, j, 3.0, True) for i, j in itertools.combinations(b, 2)]
        edges += [(7, 8, 0.2, True), (6, 9, 0.2, True), (0, 15, -2.0, True)]
        g = self._graph(16, edges, rep=[len(edges) - 1])
        lab = np.zeros(16, np.int64)
        E = np.ones((16, 2)) / np.sqrt(2)
        model = {"b": 0.0, "w_f": 0.0, "w_d": 0.0, "w_v": 0.0}
        base = dict(min_core_gaussians=4, core_min_prototype_cosine=-1.0, grow_min_affinity=0.0,
                    split_min_repulsive_fraction=0.5)

        def quiet(*a):
            """Silent log."""
        off = refine(g, lab, np.full(16, 2, np.int8), E, model, _ev(**base), log=quiet)[0]
        self.assertEqual(len(np.unique(off)), 1)
        on = refine(g, lab, np.full(16, 2, np.int8), E, model, _ev(split_on_different=True, **base), log=quiet)[0]
        self.assertNotEqual(on[0], on[15])
        self.assertEqual(len(np.unique(on[:8])), 1)
        self.assertEqual(len(np.unique(on[8:])), 1)
        self.assertLess(objective(g, on)["cost"], objective(g, lab)["cost"])
        # a DIFFERENT edge whose cut would raise the objective is not split
        edges2 = edges[:-1] + [(0, 15, 0.5, True)]
        g2 = self._graph(16, edges2 + [(1, 14, 2.5, True)], rep=[len(edges2) - 1])
        keep = refine(g2, lab, np.full(16, 2, np.int8), E, model, _ev(split_on_different=True, **base),
                      log=quiet)[0]
        self.assertEqual(len(np.unique(keep)), 1)

    def test_objective_equals_brute_force_and_refinement_never_worsens(self):
        """objective() equals a brute-force sum; refinement's cost trace never increases; tiny graph oracle."""
        from fruit3dgspp.reasoning.contrastive_partition import objective, refine
        rng = np.random.default_rng(3)
        n = 6
        edges = [(i, j, float(rng.normal()), True) for i, j in itertools.combinations(range(n), 2)]
        g = self._graph(n, edges)
        lab = np.array([0, 0, 1, 1, 2, 2])
        brute = sum(c for i, j, c, _ in edges if lab[i] != lab[j])
        self.assertAlmostEqual(objective(g, lab)["cost"], brute)
        E = np.ones((n, 4)) / 2.0
        mv = _ev(min_core_gaussians=1, core_min_prototype_cosine=-1.0, core_min_positive_fraction=0.0,
                 grow_min_affinity=0.0, split_min_repulsive_fraction=0.0)
        out, _, _, events, trace = refine(g, lab, np.full(n, 2, np.int8), E, {"b": 0, "w_f": 0, "w_d": 0, "w_v": 0},
                                          mv, log=lambda *a: None)
        costs = [t["cost"] for t in trace]
        self.assertTrue(all(b <= a + 1e-9 for a, b in zip(costs, costs[1:])), costs)
        best = min(sum(c for i, j, c, _ in edges if p[i] != p[j]) for p in itertools.product(range(n), repeat=n))
        self.assertGreaterEqual(objective(g, out)["cost"], best - 1e-9)   # heuristic: never below the optimum

    def test_transitive_chain_with_repulsion_is_not_merged(self):
        """A-B and B-C attract, A-C hard repulsive: thresholded CC connects all, the signed partition does not."""
        from fruit3dgspp.reasoning.contrastive_partition import signed_partition, threshold_components
        # three SYNTHETIC blobs A, B, C (10 nodes each, strong internal attraction); A-B, B-C weakly attractive
        edges, blob = [], {0: range(0, 10), 1: range(10, 20), 2: range(20, 30)}
        for b in blob.values():
            edges += [(i, j, 4.0, True) for i, j in itertools.combinations(b, 2)]
        edges += [(9, 10, 3.0, True), (19, 20, 3.0, True), (0, 29, -6.0, False)]
        g = self._graph(30, edges, hard=[len(edges) - 1])
        cc = threshold_components(30, g.ei, g.ej, g.c > 0, 1)
        self.assertEqual(len(np.unique(cc)), 1)                           # baseline connects A and C
        E = np.zeros((30, 3))
        E[:10, 0] = E[10:20, 1] = E[20:, 2] = 1.0
        mv = _ev(min_core_gaussians=5, min_object_gaussians=5, core_min_affinity=0.9)
        res = signed_partition(g, E, {"b": 0.0, "w_f": 4.0, "w_d": 0.0, "w_v": 0.0}, mv, log=lambda *a: None)
        inst = res["instance"]
        self.assertFalse(inst[0] >= 0 and inst[0] == inst[29], inst)       # no hard contradiction in one object
        self.assertEqual(res["info"]["final_objective"]["hard_violations"], 0)

    def test_growth_deterministic_respects_hard_links_and_margin(self):
        """Growth is invariant to node relabelling order, never crosses a hard link, abstains on ties."""
        from fruit3dgspp.reasoning.contrastive_partition import grow
        # two SYNTHETIC cores {0,1} and {2,3}; node 4 between them (tie), node 5 attached to core 0 but hard-linked
        edges = [(0, 1, 4, True), (2, 3, 4, True), (4, 0, 2, True), (4, 2, 2, True), (5, 1, 3, True),
                 (5, 0, -5, False), (6, 3, 3, True)]
        g = self._graph(7, edges, hard=[5])
        E = np.array([[1, 0], [1, 0], [0, 1], [0, 1], [0.7, 0.7], [1, 0], [0, 1]], float)
        core = np.array([0, 0, 1, 1, -1, -1, -1])
        model = {"b": 0.0, "w_f": 3.0, "w_d": 0.0, "w_v": 0.0}
        mv = _ev(grow_min_affinity=0.6, grow_margin=0.1)
        lab, origin, margin, reason, _ = grow(g, E, core, model, mv, log=lambda *a: None)
        self.assertEqual(lab[4], -1)                                      # ambiguous between the cores
        self.assertEqual(reason[4], 4)
        self.assertEqual(lab[5], -1)                                      # hard cannot-link to core 0
        self.assertEqual(lab[6], 1)
        lab2 = grow(g, E, core, model, mv, log=lambda *a: None)[0]
        self.assertTrue(np.array_equal(lab, lab2))


class SignedRouteTests(unittest.TestCase):
    """contrastive_mv.signed_route from real pair evidence (build_pairs) of SYNTHETIC views: the FITTED route."""

    def test_fitted_route_on_synthetic_evidence(self):
        """SYNTHETIC: two touching spheres of 300 points each, 12 views around them; in each view every
        front-facing point (crude half-space visibility, no occlusion model) falls in its own sphere's proposal
        with q = 0.95. Cross-sphere edges get DIFFERENT evidence, so the calibration is FITTED and the signed
        route runs; each sphere becomes one pure object and no hard cannot-link ends inside an object of the
        complete graph, both with the EM prior shift (all edges or reliable repulsive edges exempt) and balanced."""
        from fruit3dgspp.config import DEFAULTS
        from fruit3dgspp.reasoning import contrastive_mv as CMV
        from fruit3dgspp.reasoning import instance_pair_evidence as PE
        rng = np.random.default_rng(0)
        m = 300
        pts = []
        for c in (np.array([-0.5, 0.0, 0.0]), np.array([0.5, 0.0, 0.0])):
            u = rng.normal(size=(m, 3))
            pts.append(c + 0.5 * u / np.linalg.norm(u, axis=1, keepdims=True))
        pts = np.concatenate(pts)
        own = np.repeat([0, 1], m)
        n = len(pts)
        views = []
        for k in range(12):
            a = 2 * np.pi * k / 12
            ctr = np.array([10 * np.cos(a), 6 * np.sin(a), 8 * np.sin(a)])
            vis = ((pts - pts.mean(0)) @ (ctr / 10)) > -0.2
            ent = [(int(i), int(own[i]), 0.95) for i in np.nonzero(vis)[0]]
            views.append(_view(n, ent, 2, center=ctr, z=np.where(vis, 10.0, 0.0), name="v%02d" % k))

        def quiet(*a):
            """Silent log."""
        cc = DEFAULTS["contrastive_instances"]
        d = 8
        base = rng.normal(size=(2, d))
        E = base[own] / np.linalg.norm(base, axis=1)[own][:, None] + 0.6 * rng.normal(size=(n, d))
        E /= np.linalg.norm(E, axis=1, keepdims=True)
        zsum = sum(v["z"] for v in views).astype(np.float64)
        for extra in ({"cost_prior": "em_prior_shift"},
                      {"cost_prior": "em_prior_shift", "cost_prior_scope": "non_repulsive"},
                      {"cost_prior": "balanced"}):
            mv = _ev(calibration_min_examples=20, calibration_min_anchors=5, **extra)
            pairs = CMV.build_pairs(pts, views, mv, log=quiet)
            evd, ei, ej = pairs["evidence"], pairs["i"], pairs["j"]
            lab, hard, _ = PE.pseudo_labels(evd, "all", mv)
            cross = own[ei] != own[ej]
            self.assertTrue((lab[cross] == -1).any() and not (lab[cross] == 1).any())
            _, R_mv, U_mv, _ = PE.signed_evidence(evd["S_pos_all"], evd["S_neg_all"], mv["evidence_alpha"],
                                                  mv["evidence_kappa"])
            C = (E[ei] * E[ej]).sum(1)
            sr = CMV.signed_route(n, ei, ej, pairs["type"], pts, C, pairs["d"], E, evd, lab, hard, U_mv, R_mv,
                                  zsum, mv, cc, log=quiet)
            info = sr["info"]
            self.assertEqual(info["calibration"]["status"], "FITTED", extra)
            self.assertEqual(info["partition"]["mode"], "signed")
            self.assertEqual(info["partition"]["final_objective_full_graph"]["hard_violations"], 0)
            if extra.get("cost_prior_scope") == "non_repulsive":
                self.assertEqual(info["cost_prior"]["exempt_edges"], int((lab == -1).sum()))
            inst = sr["instance"]
            ks = np.unique(inst[inst >= 0])
            self.assertEqual(len(ks), 2, extra)
            for k in ks:
                o = own[inst == k]
                self.assertGreaterEqual(np.bincount(o).max() / len(o), 0.99)
                self.assertGreaterEqual(len(o), 0.8 * m)


@unittest.skipUnless(HAVE_FEATURES, "needs CUDA and the rebuilt rasterizer")
class ContrastiveMvGpuTests(McmFixture):
    """contrastive_mv end to end on the SYNTHETIC rasterized MCM fixture (FAKE SAM proposals)."""

    def test_pair_loss_attracts_same_and_repels_different(self):
        """Gradient of the pair term pulls a SAME pair together and pushes a DIFFERENT pair apart."""
        import torch
        from fruit3dgspp.reasoning.contrastive_instances import pair_loss
        E = torch.nn.Parameter(torch.tensor([[1.0, 0.0], [0.6, 0.8], [1.0, 0.0], [0.8, 0.6]], device="cuda"))
        gen = torch.Generator(device="cuda")
        gen.manual_seed(0)
        def t(a, dt=torch.long):
            """CUDA tensor of a list."""
            return torch.tensor(a, dtype=dt, device="cuda")
        pt = {"pos_i": t([0]), "pos_j": t([1]), "pos_w": t([1.0], torch.float32), "neg_i": t([2]), "neg_j": t([3]),
              "neg_w": t([1.0], torch.float32), "margin": 0.2, "max_pairs": 10}
        En = torch.nn.functional.normalize(E, dim=1)
        loss, _, _ = pair_loss(En, pt, gen)
        loss.backward()
        with torch.no_grad():
            E2 = torch.nn.functional.normalize(E - 0.1 * E.grad, dim=1)
        self.assertGreater(float(E2[0] @ E2[1]), float(En[0] @ En[1]))
        self.assertLess(float(E2[2] @ E2[3]), float(En[2] @ En[3]))
        self.assertTrue(torch.isfinite(E.grad).all())

    def test_contrastive_mv_end_to_end(self):
        """Arms E1 (radius_cc), E4 (signed) and E5 (train_3d) run on the fixture: frozen geometry, pure objects,
        exports with instance_id, embedding provenance checks, caches reused, resume reuses."""
        from fruit3dgspp import reconstruction as R
        from fruit3dgspp.features.mcm_regions import stage_propose_regions
        from fruit3dgspp.io import read_json
        from fruit3dgspp.object_extraction import stage_object_extract, stage_semantic_fit
        g0 = R.geometry_hash(self.gs)
        s = stage_semantic_fit(self.dataset, self.geometry, self.out, self.cfg)
        p = stage_propose_regions(self.dataset, self.out, self.cfg, s["semantic_id"])
        small = ["contrastive_instances.steps=300", "contrastive_instances.pool=4000",
                 "contrastive_instances.pixels=1024", "mcm.region_id={}".format(p["region_id"])]
        base = stage_object_extract(self.dataset, self.geometry, self.out,
                                    self._cfg("object_segmentation.backend=contrastive", *small), s["semantic_id"])
        self.assertEqual(base["status"], "DONE", base)
        mvset = small + ["object_segmentation.backend=contrastive_mv",
                         "contrastive_mv.embedding_source={}".format(base["object_id"]),
                         "contrastive_mv.min_core_gaussians=4", "contrastive_mv.calibration_min_examples=5",
                         "contrastive_mv.calibration_min_anchors=2"]
        e1 = stage_object_extract(self.dataset, self.geometry, self.out,
                                  self._cfg(*(mvset + ["contrastive_mv.partition_mode=radius_cc"])), s["semantic_id"])
        b_lab = np.load(os.path.join(base["output_dir"], "object_labels.npz"))["instance_id"]
        e1_lab = np.load(os.path.join(e1["output_dir"], "object_labels.npz"))["instance_id"]
        # E1 replays the baseline rule on the saved (float16) features: same number of objects
        self.assertEqual(len(np.unique(b_lab[b_lab >= 0])), len(np.unique(e1_lab[e1_lab >= 0])))
        e4 = stage_object_extract(self.dataset, self.geometry, self.out, self._cfg(*mvset), s["semantic_id"])
        self.assertEqual(e4["status"], "DONE", e4)
        self.assertEqual(e4["mask_files_opened"], [])
        self.assertEqual(R.geometry_hash(self.gs), g0)
        objs, owners, mixed = self._check_objects(e4, "contrastive_mv", strict=False)
        print("\n[synthetic fixture, measured] contrastive_mv E4: {} objects, mixed {}, coverage {}".format(
            objs["predicted_unique_objects"], mixed, {k: round(v[1], 3) for k, v in sorted(owners.items())}))
        for ob in objs["objects"]:
            own = self.owner[np.asarray(ob["gaussian_ids"])]
            self.assertTrue((own >= 0).all(), "non-fruit Gaussians in an object")
            self.assertGreaterEqual((own == np.bincount(own).argmax()).mean(), 0.95)
        odir = e4["output_dir"]
        for f in ("instance_affinity.npz", "partition.npz", "contrastive_features.npz", "fruit_only.ply"):
            self.assertTrue(os.path.isfile(os.path.join(odir, f)), f)
        part = np.load(os.path.join(odir, "partition.npz"))
        lab = np.load(os.path.join(odir, "object_labels.npz"))
        self.assertTrue(np.array_equal(lab["instance_id"][part["gaussian_id"]], part["instance_final"]))
        seg = read_json(os.path.join(odir, "objects.json"))["segmentation"]
        self.assertIn(seg["calibration"]["status"], ("FITTED", "FALLBACK"))
        if seg["calibration"]["status"] == "FALLBACK":
            # the fixture has no DIFFERENT evidence: the declared fallback partition (arm E2) must have run
            self.assertEqual(seg["partition"]["mode"], "adaptive_cc")
            self.assertEqual(seg["partition"]["requested_mode"], "signed")
            # comparator (measured, not asserted pure): the signed partition on the bootstrap coefficients
            sg = stage_object_extract(self.dataset, self.geometry, self.out,
                                      self._cfg(*(mvset + ["contrastive_mv.fallback_partition=signed"])),
                                      s["semantic_id"])
            self.assertEqual(sg["status"], "DONE", sg)
            sobjs, sown, smixed = self._check_objects(sg, "contrastive_mv signed on FALLBACK", strict=False)
            print("[synthetic fixture, measured] contrastive_mv signed on FALLBACK coefficients: {} objects, mixed "
                  "{}, coverage {}".format(sobjs["predicted_unique_objects"], smixed,
                                           {k: round(v[1], 3) for k, v in sorted(sown.items())}))
            sseg = read_json(os.path.join(sg["output_dir"], "objects.json"))["segmentation"]
            self.assertEqual(sseg["partition"]["final_objective"]["hard_violations"], 0)
        else:
            self.assertEqual(seg["partition"]["final_objective"]["hard_violations"], 0)
        # every option of the review arms (B4) on the fixture. MEASURED, not asserted: the fixture still has no
        # DIFFERENT evidence (its cross-fruit edges sit at the contact, where Gaussians straddle both proposals:
        # q_same ~0.36 > negative_share), so the calibration falls back; the FITTED route is covered by
        # test_fitted_route_on_synthetic_evidence
        fl = mvset + ["contrastive_mv.negative_parent_scope=fruit_level", "contrastive_mv.cost_prior=em_prior_shift",
                      "contrastive_mv.cost_prior_scope=non_repulsive", "contrastive_mv.prior_consistency=all_stages",
                      "contrastive_mv.split_on_different=true"]
        b4 = stage_object_extract(self.dataset, self.geometry, self.out, self._cfg(*fl), s["semantic_id"])
        self.assertEqual(b4["status"], "DONE", b4)
        seg4 = read_json(os.path.join(b4["output_dir"], "objects.json"))["segmentation"]
        if seg4["partition"]["mode"] == "signed":
            self.assertEqual(seg4["partition"]["final_objective_full_graph"]["hard_violations"], 0)
        objs4, own4, mixed4 = self._check_objects(b4, "contrastive_mv B4 options", strict=False)
        print("[synthetic fixture, measured] contrastive_mv B4 options: {} objects, mixed {}, coverage {}, DIFFERENT "
              "edges {}, calibration {}".format(
                  objs4["predicted_unique_objects"], mixed4, {k: round(v[1], 3) for k, v in sorted(own4.items())},
                  seg4["evidence"]["different"], seg4["calibration"]["status"]))
        for ob in objs4["objects"]:
            own = self.owner[np.asarray(ob["gaussian_ids"])]
            self.assertTrue((own >= 0).all(), "non-fruit Gaussians in an object")
            self.assertGreaterEqual((own == np.bincount(own).argmax()).mean(), 0.95)
        again = stage_object_extract(self.dataset, self.geometry, self.out, self._cfg(*mvset), s["semantic_id"],
                                     resume=True)
        self.assertTrue(again["reused"])
        # a clustering-only change reuses the observation / pair caches (new object id, same pair file)
        e4b = stage_object_extract(self.dataset, self.geometry, self.out,
                                   self._cfg(*(mvset + ["contrastive_mv.grow=false"])), s["semantic_id"])
        seg_b = read_json(os.path.join(e4b["output_dir"], "objects.json"))["segmentation"]
        self.assertNotEqual(e4b["object_id"], e4["object_id"])
        self.assertEqual(seg_b["pair_evidence_file"]["sha256"], seg["pair_evidence_file"]["sha256"])
        # embedding of another semantic field is refused
        with self.assertRaises(ValueError):
            from fruit3dgspp.reasoning.contrastive_mv import load_embedding
            load_embedding(self.out, base["object_id"], "sem_other", p["region_id"], np.arange(3), "g", "c")
        e5 = stage_object_extract(self.dataset, self.geometry, self.out,
                                  self._cfg(*(mvset[:-3] + ["contrastive_mv.train_3d=true",
                                                            'contrastive_mv.embedding_source=""',
                                                            "contrastive_mv.min_core_gaussians=4",
                                                            "contrastive_mv.calibration_min_examples=5",
                                                            "contrastive_mv.calibration_min_anchors=2"])),
                                  s["semantic_id"])
        self.assertEqual(e5["status"], "DONE", e5)
        self.assertTrue(read_json(os.path.join(e5["output_dir"], "objects.json"))["segmentation"]["embedding"][
            "source"].startswith("emb_"))


class DebugLayerTests(unittest.TestCase):
    """Pure helpers of the contrastive debug layer on SYNTHETIC labels."""

    def test_touching_pairs_ranks_by_shared_local_edges(self):
        """Pairs (a < b) are counted over local edges between distinct assigned instances only, largest first;
        lifted edges, same-instance edges and unassigned endpoints are ignored."""
        from fruit3dgspp.contrastive_debug import scatter, touching_pairs
        inst = np.array([0, 0, 1, 1, 2, -1])
        ei = np.array([0, 1, 1, 0, 2, 3, 4, 0, 1])
        ej = np.array([2, 2, 3, 1, 4, 4, 5, 5, 4])
        local = np.array([1, 1, 1, 1, 1, 1, 1, 1, 0], bool)
        self.assertEqual(touching_pairs(ei, ej, local, inst, 5), [(0, 1, 3), (1, 2, 2)])
        self.assertEqual(touching_pairs(ei, ej, local, inst, 1), [(0, 1, 3)])
        self.assertEqual(touching_pairs(ei[:0], ej[:0], local[:0], inst, 3), [])
        out = scatter(5, np.array([1, 3]), np.array([[1, 2], [3, 4]]), -1)
        self.assertEqual(out.tolist(), [[-1, -1], [1, 2], [-1, -1], [3, 4], [-1, -1]])

    def test_same_embedding_by_provenance_or_closeness(self):
        """Recorded embedding source wins; else same Gaussians and float16-level differences count as the same
        embedding, a real difference or another Gaussian set does not (SYNTHETIC rows)."""
        from fruit3dgspp.contrastive_debug import same_embedding
        rng = np.random.default_rng(0)
        E = rng.normal(size=(6, 4)).astype(np.float32)
        ex = {"E": E, "fidx": np.arange(6)}
        near = {"E": E + 1e-4, "fidx": np.arange(6)}
        far = {"E": E + 0.1, "fidx": np.arange(6)}
        other = {"E": E, "fidx": np.arange(1, 7)}
        rec = {"segmentation": {"embedding": {"source": "obj_b"}}}
        self.assertTrue(same_embedding(rec, "obj_b", ex, far))
        self.assertTrue(same_embedding({}, "obj_b", ex, near))
        self.assertFalse(same_embedding({}, "obj_b", ex, far))
        self.assertFalse(same_embedding({}, "obj_b", ex, other))


class ConfigTests(unittest.TestCase):
    """contrastive_mv settings validation."""

    def test_invalid_settings_fail(self):
        """Unimplemented unknown expansion, inverted shares and an empty signed cue set are refused."""
        from fruit3dgspp.config import load_config
        for bad in (["contrastive_mv.allow_unknown_expansion=true"],
                    ["contrastive_mv.negative_share=0.9"],
                    ["contrastive_mv.use_cosine=false", "contrastive_mv.use_spatial=false",
                     "contrastive_mv.use_multiview=false"],
                    ["contrastive_mv.train_3d=true", "contrastive_mv.embedding_source=obj_x"],
                    ["contrastive_mv.partition_mode=kmeans"]):
            with self.assertRaises(ValueError, msg=bad):
                load_config(None, bad)
        load_config(None, [])


if __name__ == "__main__":
    unittest.main()
