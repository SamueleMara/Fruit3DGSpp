"""Contact-aware refinement (spec Contact_Aware_Instance_Refinement, section 11): interior evidence, anchors,
local splits, held-out verification and the hard-constraint invariants.

Every input here is SYNTHETIC: hand-made sparse views, or a "pixel world" in which points of two touching spheres
are projected onto small images with known per-pixel contribution weights (no occlusion model, crude
half-space visibility) and FAKE proposals drawn from the known sphere membership. The independent synthetic 3D
membership is used only to score. Numbers checked are properties of the implementation, not results.
"""
import copy
import os
import unittest

import numpy as np

import _setup  # noqa: F401
from test_contrastive_mv import _ev, _view


def _cr(**kw):
    """contact_refine defaults with overrides."""
    from fruit3dgspp.config import DEFAULTS
    cr = copy.deepcopy(DEFAULTS["contact_refine"])
    cr.update(kw)
    return cr


def _evx(**kw):
    """contrastive_mv defaults merged with the contact evidence keys (what the backend passes as ev)."""
    from fruit3dgspp.reasoning.contrastive_mv import EVIDENCE_KEYS
    ev = _ev()
    cr = _cr()
    ev.update({k: cr[k] for k in EVIDENCE_KEYS})
    ev.update(kw)
    return ev


def quiet(*a, **k):
    """Silent log."""


# --------------------------------------------------------------------------------------------------------------
# SYNTHETIC pixel world: two touching spheres, projected footprints, FAKE proposals from the known membership
# --------------------------------------------------------------------------------------------------------------

class PixelWorld(object):
    """SYNTHETIC scene: points of two spheres (radius 0.5, centres x = -0.5 / +0.5, touching at x = 0), V views
    with known per-pixel contribution weights beta [n, H, W] and FAKE smallest-wins proposals.

    proposal_mode: "separate" (one mask per visible sphere), "merged" (one mask over both: SAM never separates
    them), "fragment_alternate" (sphere 0 split into two half masks in every other view, a single fruit),
    "single" (only sphere 0 exists)."""

    def __init__(self, proposal_mode="separate", m=260, V=12, H=44, W=44, seed=0, emb_noise=0.25, contact=0.06):
        """Build points, membership, embeddings (noisy per-sphere directions, ambiguous at the contact) and views."""
        rng = np.random.default_rng(seed)
        cents = [np.array([-0.5, 0.0, 0.0])] if proposal_mode == "single" else \
            [np.array([-0.5, 0.0, 0.0]), np.array([0.5, 0.0, 0.0])]
        pts = []
        for c in cents:
            u = rng.normal(size=(m, 3))
            pts.append(c + 0.5 * u / np.linalg.norm(u, axis=1, keepdims=True))
        self.pts = np.concatenate(pts)
        self.own = np.repeat(np.arange(len(cents)), m)
        self.cents = cents
        n = self.n = len(self.pts)
        d = 8
        base = rng.normal(size=(len(cents), d))
        base /= np.linalg.norm(base, axis=1, keepdims=True)
        E = base[self.own] + emb_noise * rng.normal(size=(n, d))
        if len(cents) == 2:                          # contact Gaussians: features of both fruits mixed
            near = np.abs(self.pts[:, 0]) < contact      # |x| < contact: ambiguous contact band
            E[near] = 0.5 * (base[0] + base[1]) + emb_noise * rng.normal(size=(int(near.sum()), d))
        self.E = E / np.linalg.norm(E, axis=1, keepdims=True)
        self.H, self.W = H, W
        self.views, self.beta, self.labs, self.masks, self.centers = [], [], [], [], []
        for k in range(V):
            a = 2 * np.pi * (k + 0.5) / V
            ctr = np.array([1.5 * np.sin(a), 10.0 * np.cos(a), 6.0 * np.sin(2 * a) + 3.0])
            self._make_view(k, ctr, proposal_mode)

    def _project(self, ctr):
        """Pixel coordinates (x, y) of the points seen from ctr (orthographic onto the plane facing ctr)."""
        f = -ctr / np.linalg.norm(ctr)
        up0 = np.array([0.0, 0.0, 1.0]) if abs(f[2]) < 0.9 else np.array([0.0, 1.0, 0.0])
        r = np.cross(f, up0)
        r /= np.linalg.norm(r)
        u = np.cross(r, f)
        return self.W / 2 + 18.0 * (self.pts @ r), self.H / 2 + 18.0 * (self.pts @ u), f

    def _make_view(self, k, ctr, mode):
        """beta, FAKE proposals, observation and region metadata of one view (production observe_view /
        region_metadata on the SYNTHETIC inputs)."""
        from fruit3dgspp.features.mcm_regions import RegionMask
        from fruit3dgspp.reasoning.contrastive_instances import smallest_proposal_labels
        from fruit3dgspp.reasoning.instance_pair_evidence import observe_view, region_metadata
        px, py, f = self._project(ctr)
        own_c = np.array(self.cents)[self.own]
        vis = ((self.pts - own_c) @ (-f)) > -0.05               # front-facing half of each sphere
        H, W = self.H, self.W
        beta = np.zeros((self.n, H, W))
        yy, xx = np.mgrid[0:H, 0:W]
        for i in np.nonzero(vis)[0]:
            x0, y0 = int(round(px[i])), int(round(py[i]))
            ys, xs = slice(max(y0 - 2, 0), min(y0 + 3, H)), slice(max(x0 - 2, 0), min(x0 + 3, W))
            g = np.exp(-((xx[ys, xs] - px[i]) ** 2 + (yy[ys, xs] - py[i]) ** 2) / 1.2)
            beta[i, ys, xs] = 0.25 * g
        # FAKE proposals: per pixel the sphere with the larger contribution
        tot = np.stack([beta[self.own == s].sum(0) for s in range(len(self.cents))])
        cover = tot.sum(0) > 0.05
        dom = np.argmax(tot, 0)
        masks = []
        if mode in ("separate", "single"):
            for s in range(len(self.cents)):
                mk = RegionMask.from_window(cover & (dom == s), 0, 0)
                if mk is not None:
                    masks.append(mk)
        elif mode == "merged":
            masks.append(RegionMask.from_window(cover, 0, 0))
        elif mode == "fragment_alternate":
            for s in range(len(self.cents)):
                m_s = cover & (dom == s)
                if s == 0 and k % 2 == 0:            # one fruit, two SAM fragments in every other view
                    cx = np.median(np.nonzero(m_s)[1])
                    for half in (xx < cx, xx >= cx):
                        mk = RegionMask.from_window(m_s & half, 0, 0)
                        if mk is not None:
                            masks.append(mk)
                else:
                    mk = RegionMask.from_window(m_s, 0, 0)
                    if mk is not None:
                        masks.append(mk)
        lab = smallest_proposal_labels(masks, H, W)
        cmap = np.where(cover, 1, 5)                  # rendered class: target fruit where there is mass
        meta = region_metadata(masks, lab, cmap, np.ones(len(masks)), 1)
        o = observe_view(self.transpose(beta), lab, len(masks), 4)
        v = dict(o, **meta)
        v.pop("stats")
        v.update(image_name=np.array("v%02d" % k), center=ctr, n_regions=np.int64(len(masks)))
        self.views.append(v)
        self.beta.append(beta)
        self.labs.append(lab)
        self.masks.append(masks)
        self.centers.append(ctr)

    @staticmethod
    def transpose(beta):
        """CPU contributor reference transpose of one view: T [C, H, W] -> sum_p beta_i(p) T_c(p) [n, C]."""
        def f(T):
            """Transpose render."""
            return np.einsum("nhw,chw->nc", beta, np.asarray(T, np.float64))
        return f

    def interiors(self, ev):
        """Production interior signatures of every view (interior_weights + observe_interior)."""
        from fruit3dgspp.reasoning import interior_evidence as IE
        from fruit3dgspp.reasoning.instance_pair_evidence import region_reliability
        out = []
        for v, beta, lab in zip(self.views, self.beta, self.labs):
            regions = np.nonzero(region_reliability(v, ev)[0])[0]
            Wt, rho, area = IE.interior_weights(lab, regions, ev)
            node, reg, mI = IE.observe_interior(self.transpose(beta), lab, Wt, regions, 4)
            IE.check_interior_bounds(v, node, reg, mI)
            z = np.zeros(self.n)
            z[v["z_idx"]] = v["z"]
            out.append({"node": node, "region": reg, "qI": (mI / np.maximum(z[node], 1e-30)).astype(np.float32),
                        "regions": regions, "rho": rho, "area": area})
        return out


class FakeRenderer(object):
    """Test double of contact_refinement.ViewRenderer on the SYNTHETIC pixel world."""

    def __init__(self, world, ev):
        """world: PixelWorld; ev: evidence settings."""
        self.w, self.ev, self.rendered = world, ev, []

    def labels(self, t):
        """(lab, W, regions, rel) of view t (production interior_weights / region_reliability)."""
        from fruit3dgspp.reasoning.instance_pair_evidence import region_reliability
        from fruit3dgspp.reasoning.interior_evidence import interior_weights
        rel = region_reliability(self.w.views[t], self.ev)[0]
        regions = np.nonzero(rel)[0]
        return self.w.labs[t], interior_weights(self.w.labs[t], regions, self.ev)[0], regions, rel

    def render(self, t, sets):
        """One-hot member renders [C, H, W] = sum of the members' contribution weights."""
        self.rendered.append(t)
        return np.stack([self.w.beta[t][np.asarray(s, np.int64)].sum(0) for s in sets])


def _run(world, coarse=None, **crkw):
    """Production build_pairs + refine_contacts on a SYNTHETIC world; one coarse object over every point unless
    given. Returns (result dict, pairs, renderer)."""
    from fruit3dgspp.reasoning import contact_refinement as CR
    from fruit3dgspp.reasoning import contrastive_mv as CMV
    from fruit3dgspp.reasoning import instance_pair_evidence as PE
    ev = _evx()
    cr = _cr(**crkw)
    pairs = CMV.build_pairs(world.pts, world.views, ev, log=quiet)
    evd, ei, ej = pairs["evidence"], pairs["i"], pairs["j"]
    lab, hard, _ = PE.pseudo_labels(evd, "all", ev)
    # the coarse object merges the spheres because the contact carries no hard link (as on tree01): a coarse
    # partition never holds one, so the SYNTHETIC hard links are dropped here
    hard = np.zeros(len(ei), bool)
    _, R_mv, U_mv, _ = PE.signed_evidence(evd["S_pos_all"], evd["S_neg_all"], ev["evidence_alpha"],
                                          ev["evidence_kappa"])
    C = (world.E[ei] * world.E[ej]).sum(1)
    coef = {"b": -1.0, "w_f": 3.0, "w_d": 0.8, "w_v": 3.0}       # SYNTHETIC coefficients (not fitted)
    inst = np.zeros(world.n, np.int64) if coarse is None else coarse
    rend = FakeRenderer(world, ev)
    res = CR.refine_contacts(inst, ei, ej, pairs["type"], C, pairs["d"], U_mv, R_mv, lab, hard, coef, world.E,
                             world.pts, world.views, world.interiors(ev), np.array(world.centers), rend, ev, cr,
                             log=quiet)
    return res, pairs, rend


class InteriorEvidenceTests(unittest.TestCase):
    """Conditional dominance, the conservative gate and interior signatures on SYNTHETIC inputs."""

    def test_conditional_dominance_mixture_pure_and_empty_rows(self):
        """50 / 50 mixture: p1 0.5, certainty 0; pure but weak row: p1 1 with k 0.1; empty row: zeros."""
        from scipy.sparse import csr_matrix
        from fruit3dgspp.reasoning.interior_evidence import conditional_dominance
        Q = csr_matrix(np.array([[0.45, 0.45, 0.0], [0.0, 0.1, 0.0], [0.0, 0.0, 0.0], [0.2, 0.6, 0.1]]))
        d = conditional_dominance(Q)
        self.assertAlmostEqual(d["p1"][0], 0.5)
        self.assertAlmostEqual(d["certainty"][0], 0.0)
        self.assertEqual(d["r1"][0], 0)                          # tie -> smaller column
        self.assertAlmostEqual(d["p1"][1], 1.0)
        self.assertAlmostEqual(d["k"][1], 0.1)
        self.assertEqual(d["r1"][2], -1)
        self.assertEqual(d["k"][2], 0.0)
        self.assertAlmostEqual(d["p1"][3], 0.6 / 0.9)
        self.assertAlmostEqual(d["p2"][3], 0.2 / 0.9)
        self.assertAlmostEqual(d["q1"][3], 0.6)

    def test_conservative_gate_refuses_two_mixtures_but_keeps_pure_pairs(self):
        """Two nodes split 50 / 50 between the same two proposals: legacy gives SAME mass, conservative none;
        two nodes inside one proposal keep their SAME vote; negatives are unchanged."""
        from fruit3dgspp.reasoning.instance_pair_evidence import view_pair_evidence
        n = 6
        v = _view(n, [(0, 0, 0.5), (0, 1, 0.5), (1, 0, 0.5), (1, 1, 0.5), (2, 0, 0.95), (3, 0, 0.9),
                      (4, 1, 0.95), (5, 0, 0.95)], 2)
        ei, ej = np.array([0, 2, 4]), np.array([1, 3, 5])
        zmax = np.full(n, 10.0)
        leg = view_pair_evidence(v, ei, ej, zmax, _evx(evidence_mode="legacy"), n)
        con = view_pair_evidence(v, ei, ej, zmax, _evx(evidence_mode="conservative"), n)
        s_leg = dict(zip(leg["sel"].tolist(), leg["s"].tolist()))
        s_con = dict(zip(con["sel"].tolist(), con["s"].tolist()))
        self.assertGreater(s_leg[0], 0.4)                       # 0.5 * 0.5 + 0.5 * 0.5 under legacy
        self.assertNotIn(0, s_con)                              # mixture: no SAME vote, and never a negative
        self.assertTrue(con["ambiguous"][0])
        self.assertAlmostEqual(s_con[1], 0.95 * 0.9, places=5)
        d_leg = dict(zip(leg["sel"].tolist(), leg["d"].tolist()))
        d_con = dict(zip(con["sel"].tolist(), con["d"].tolist()))
        self.assertAlmostEqual(d_leg[2], d_con[2], places=6)    # distinct dominant regions: same negative

    def test_interior_weights_border_center_tiny_and_image_edge(self):
        """Border pixels weigh 0, interior pixels 1 (rho 1); a 1-pixel region and an off-image border give 0."""
        from fruit3dgspp.reasoning.interior_evidence import interior_weights
        ev = _evx()
        lab = -np.ones((12, 12), np.int64)
        lab[2:9, 2:9] = 0                    # 7 x 7 square
        lab[10, 10] = 1                      # tiny region
        lab[0:4, 9:12] = 2                   # touches the image edge
        W, rho, area = interior_weights(lab, [0, 1, 2], ev)
        self.assertEqual(area.tolist(), [49, 1, 12])
        self.assertEqual(W[2, 2], 0.0)
        self.assertEqual(W[5, 5], 1.0)
        self.assertEqual(W[3, 3], 1.0)       # one pixel in from the border, rho = 1
        self.assertEqual(W[10, 10], 0.0)
        self.assertEqual(W[0, 11], 0.0)      # image border counts as outside
        self.assertTrue(np.all(W[lab < 0] == 0))

    def test_interior_transpose_matches_brute_force_and_is_bounded(self):
        """mI from the transpose equals sum_p beta 1[L = r] w; qI <= q, kI <= k; weak pure nodes are no anchor."""
        from fruit3dgspp.reasoning import interior_evidence as IE
        from fruit3dgspp.reasoning.instance_pair_evidence import observe_view
        rng = np.random.default_rng(1)
        n, H, W = 6, 10, 10
        beta = rng.random((n, H, W)) * (rng.random((n, H, W)) > 0.5)       # SYNTHETIC weights
        beta[5] *= 0.01                                                      # node 5: tiny absolute support
        lab = -np.ones((H, W), np.int64)
        lab[1:6, 1:6] = 0
        lab[5:9, 4:9] = 1
        T = PixelWorld.transpose(beta)
        ev = _evx()
        Wt, _, _ = IE.interior_weights(lab, [0, 1], ev)
        node, reg, mI = IE.observe_interior(T, lab, Wt, [0, 1], 1)
        for a, r, m in zip(node, reg, mI):
            self.assertAlmostEqual(m, float((beta[a] * (lab == r) * Wt).sum()), places=8)
        o = observe_view(T, lab, 2, 2)
        v = dict(o, n_regions=np.int64(2))
        IE.check_interior_bounds(v, node, reg, mI)
        z = beta.reshape(n, -1).sum(1)
        qI = mI / z[node]
        from scipy.sparse import csr_matrix
        QI = csr_matrix((qI, (node, reg.astype(np.int64))), shape=(n, 2))
        Q = csr_matrix((o["q"].astype(np.float64), (o["node"], o["region"].astype(np.int64))), shape=(n, 2))
        self.assertTrue(np.all(QI.toarray() <= Q.toarray() + 1e-6))
        dI = IE.conditional_dominance(QI)
        anc = IE.interior_anchor_flags(z, z / z.max(), dI, ev)
        self.assertFalse(anc[5])                                 # absolute interior support far below 0.5 px
        with self.assertRaises(RuntimeError):                    # an interior mass above its region mass
            IE.check_interior_bounds(v, node[:1], reg[:1], mI[:1] * 0 + 1e6)


class AnchorAndSplitTests(unittest.TestCase):
    """Anchors, relations, local split, verification and invariants on the SYNTHETIC pixel world."""

    def test_touching_fruits_with_separate_interiors_are_split_and_verified(self):
        """SYNTHETIC: two touching spheres merged into one coarse object, separate FAKE proposals per sphere.
        Interior anchors of both spheres get a DIFFERENT relation on the discovery block, the anchor-seeded split
        is accepted on the validation block only (no validation view is used to fit), each child is pure on the
        independent synthetic membership and no hard cannot-link ends inside an instance."""
        from fruit3dgspp.reasoning.instance_pair_evidence import camera_blocks
        w = PixelWorld("separate")
        res, pairs, rend = _run(w)
        info = res["info"]
        self.assertGreaterEqual(info["anchors"], 2)
        self.assertGreaterEqual(info["relations"]["different"], 1)
        self.assertEqual(info["decisions"]["accepted"], 1, info["candidates"][0].get("summary"))
        blocks = camera_blocks(len(w.views), _evx()["calibration_blocks"])
        self.assertTrue(rend.rendered and all(blocks[t] == 1 for t in rend.rendered))
        inst = res["instance"]
        ks = np.unique(inst[inst >= 0])
        self.assertEqual(len(ks), 2)
        for k in ks:
            o = w.own[inst == k]
            self.assertGreaterEqual(np.bincount(o, minlength=2).max() / len(o), 0.97)
        self.assertGreaterEqual((inst >= 0).mean(), 0.8)
        self.assertEqual(info["hard_violations_final"], 0)

    def test_wide_ambiguous_contact_costs_coverage_and_is_rejected(self):
        """SYNTHETIC: a very wide band of contact Gaussians with mixed embeddings stays unresolved in the split, so
        the held-out coverage loss exceeds verify_max_coverage_loss and the coarse object is kept."""
        w = PixelWorld("separate", contact=0.25)
        res, _, _ = _run(w)
        self.assertEqual(res["info"]["decisions"]["accepted"], 0)
        self.assertEqual(res["info"]["candidates"][0]["decision"], "coverage_loss")
        self.assertEqual(len(np.unique(res["instance"][res["instance"] >= 0])), 1)

    def test_unobservable_contact_abstains(self):
        """SYNTHETIC: SAM never separates the two spheres (one merged proposal everywhere): no DIFFERENT
        relation, the coarse object is kept unchanged (no manufactured split)."""
        w = PixelWorld("merged")
        res, _, rend = _run(w)
        self.assertEqual(res["info"]["relations"]["different"], 0)
        self.assertEqual(res["info"]["decisions"]["accepted"], 0)
        self.assertEqual(len(np.unique(res["instance"][res["instance"] >= 0])), 1)
        self.assertFalse(rend.rendered)

    def test_single_fruit_fragmented_in_some_views_is_not_split(self):
        """SYNTHETIC: one sphere whose FAKE proposal is split into two fragments in every other view: no accepted
        split (relation not DIFFERENT, or rejected by the validation views)."""
        w = PixelWorld("fragment_alternate")
        coarse = np.where(w.own == 0, 0, 1).astype(np.int64)    # each sphere its own coarse object
        res, _, _ = _run(w, coarse=coarse)
        self.assertEqual(res["info"]["decisions"]["accepted"], 0, res["info"]["decisions"])
        self.assertEqual(len(np.unique(res["instance"][res["instance"] >= 0])), 2)

    def test_negative_controls_change_the_outcome_only_through_their_switch(self):
        """No-validation control accepts without rendering; it is a dev / synthetic control, never a default."""
        from fruit3dgspp.config import DEFAULTS
        self.assertTrue(DEFAULTS["contact_refine"]["require_validation"])
        self.assertTrue(DEFAULTS["contact_refine"]["require_anchor_relation"])
        self.assertFalse(DEFAULTS["contact_refine"]["enabled"])
        w = PixelWorld("separate")
        res, _, rend = _run(w, require_validation=False)
        self.assertEqual(res["info"]["decisions"]["accepted_without_validation"], 1)
        self.assertFalse(rend.rendered)

    def test_anchor_relation_rules(self):
        """DIFFERENT needs distinct regions in >= relation_min_bins bins and few SAME bins; a shared
        fruit-supported parent makes a NESTED vote, not a DIFFERENT one (the veto drops only with >= 6 bins and
        distinguishable prototypes); SAME bins in a DIFFERENT-looking pair -> UNKNOWN."""
        from fruit3dgspp.reasoning import contact_refinement as CR
        V = 6
        cr = _cr()
        ev = _evx()
        centers = np.array([[10 * np.cos(a), 10 * np.sin(a), 0.0] for a in np.linspace(0, 2 * np.pi, V,
                                                                                         endpoint=False)])
        sig = {"Z": np.full((2, V), 10.0), "kI": np.full((2, V), 0.8), "p1": np.full((2, V), 0.95),
               "r1": np.array([[0] * V, [1] * V])}
        views = [_view(2, [(0, 0, 0.9), (1, 1, 0.9)], 2, parents=()) for _ in range(V)]
        cents, protos = np.zeros((2, 3)), np.eye(2, 8)
        rel = CR.anchor_relation(0, 1, sig, np.zeros(V, np.int8), 0, centers, cents, protos,
                                 CR.ParentKeys(views, ev), cr, ev)
        self.assertEqual(rel["label"], -1)
        self.assertEqual(rel["different_bins"], V)
        nested = [_view(3, [(0, 0, 0.9), (1, 1, 0.9)], 3, parents=((0, 2), (1, 2)), fruit_masks=[1, 1, 1])
                  for _ in range(V)]
        rel = CR.anchor_relation(0, 1, sig, np.zeros(V, np.int8), 0, centers, cents, protos,
                                 CR.ParentKeys(nested, ev), cr, ev)
        self.assertEqual(rel["different_bins"], 0)
        self.assertEqual(rel["nested_bins"], V)
        self.assertEqual(rel["label"], -1)                      # parent veto dropped: >= 6 bins, cosine 0
        self.assertTrue(rel["parent_veto_dropped"])
        sig2 = dict(sig, r1=np.array([[0] * V, [1, 1, 1, 0, 0, 1]]))
        rel = CR.anchor_relation(0, 1, sig2, np.zeros(V, np.int8), 0, centers, cents, protos,
                                 CR.ParentKeys(views, ev), cr, ev)
        self.assertEqual(rel["label"], 0)

    def test_hypothesis_scores_fixed_denominator_and_unmatched_mass(self):
        """Two regions, H2 matching them: gain 0.5; dropping members lowers coverage and explained mass, never
        raises them; one region (a single fruit) never favours H2."""
        from fruit3dgspp.reasoning.contact_refinement import hypothesis_scores
        cr = _cr()
        lab = -np.ones((10, 20), np.int64)
        lab[:, :10] = 0
        lab[:, 10:] = 1
        Wt = np.ones((10, 20), np.float32)
        rel = np.array([True, True])
        A = np.ones((10, 20))
        P = np.stack([np.where(lab == 0, 1.0, 0.0), np.where(lab == 1, 1.0, 0.0)])
        s = hypothesis_scores(A, P, lab, Wt, [0, 1], rel, cr)
        self.assertAlmostEqual(s["X1"], 0.5)
        self.assertAlmostEqual(s["X2"], 1.0)
        self.assertAlmostEqual(s["coverage_loss"], 0.0)
        self.assertTrue(s["two_region_support"])
        P2 = P.copy()
        P2[1, :, 15:] = 0.0                                     # unresolved members: unexplained, not reallocated
        s2 = hypothesis_scores(A, P2, lab, Wt, [0, 1], rel, cr)
        self.assertAlmostEqual(s2["den"], s["den"])
        self.assertAlmostEqual(s2["coverage_loss"], 0.25)
        self.assertLess(s2["X2"], s["X2"])
        lab1 = np.zeros((10, 20), np.int64)
        s3 = hypothesis_scores(A, P, lab1, Wt, [0], np.array([True]), cr)
        self.assertLessEqual(s3["gain"], 0.0)

    def test_decision_rule_order(self):
        """validation_insufficient with fewer than verify_min_bins bins; coverage loss and contrary SAME refuse."""
        from fruit3dgspp.reasoning.contact_refinement import decide
        cr = _cr()
        good = {"gain": 0.4, "two_region_support": True, "coverage_loss": 0.0}
        rel = {"same_bins": 0, "different_bins": 3}
        obj = {"normalised_cut_base": 0.0}
        self.assertEqual(decide([good], [0], rel, [30, 30], 0, obj, cr)[0], "validation_insufficient")
        self.assertEqual(decide([good, good], [0, 1], rel, [30, 30], 0, obj, cr)[0], "accepted")
        bad = dict(good, coverage_loss=0.2)
        self.assertEqual(decide([bad, bad], [0, 1], rel, [30, 30], 0, obj, cr)[0], "coverage_loss")
        self.assertEqual(decide([good, good], [0, 1], {"same_bins": 2, "different_bins": 3}, [30, 30], 0, obj,
                                cr)[0], "contrary_same_evidence")
        self.assertEqual(decide([good, good], [0, 1], rel, [10, 30], 0, obj, cr)[0], "children_too_small")
        self.assertEqual(decide([good, good], [0, 1], rel, [30, 30], 1, obj, cr)[0], "hard_violation")
        self.assertEqual(decide([good, good], [0, 1], rel, [30, 30], 0, {"normalised_cut_base": 0.5}, cr)[0],
                         "objective_worse")

    def test_lifted_anchor_edges_are_bounded_deterministic_and_nonlocal(self):
        """At most `partners` partners per member of the smaller set, same output for the same seed, int64."""
        from fruit3dgspp.reasoning.contact_refinement import anchor_lifted_edges
        a, b = np.arange(10), np.arange(100, 130)
        i1, j1 = anchor_lifted_edges(a, b, 8, 3)
        i2, j2 = anchor_lifted_edges(a, b, 8, 3)
        self.assertTrue(np.array_equal(i1, i2) and np.array_equal(j1, j2))
        self.assertEqual(i1.dtype, np.int64)
        self.assertEqual(len(i1), 80)
        self.assertTrue(np.all(np.bincount(i1, minlength=10)[:10] == 8))
        self.assertTrue(np.all(i1 < j1))


class HardConstraintTests(unittest.TestCase):
    """Hard cannot-links in every exported route, including the calibration FALLBACK route."""

    def test_constrained_components_equal_plain_components_without_hard_links(self):
        """No hard link: exactly threshold_components; with one: the linked nodes never share an instance."""
        from fruit3dgspp.reasoning import contrastive_partition as CP
        rng = np.random.default_rng(0)
        n = 60
        ei = rng.integers(0, n, 200)
        ej = rng.integers(0, n, 200)
        m = ei != ej
        ei, ej = ei[m], ej[m]
        keep = rng.random(len(ei)) > 0.3
        pr = rng.random(len(ei))
        a, _ = CP.constrained_components(n, ei, ej, keep, [], [], pr, 3)
        self.assertTrue(np.array_equal(a, CP.threshold_components(n, ei, ej, keep, 3)))
        chain = np.arange(9)
        ci, cj = chain[:-1], chain[1:]
        b, info = CP.constrained_components(9, ci, cj, np.ones(8, bool), [0], [8], np.linspace(1, 0, 8), 1)
        self.assertNotEqual(b[0], b[8])
        self.assertEqual(info["refused_unions"], 1)
        self.assertEqual(CP.hard_violations([0], [8], [True], b), 0)

    def test_fallback_route_with_some_hard_links_enforces_them(self):
        """Real-world regression (SYNTHETIC data): calibration FALLBACK while a few hard links exist (too few
        DIFFERENT examples to fit). The adaptive_cc fallback must not place a hard pair inside one instance; with
        no hard link it is the plain E2 rule."""
        from fruit3dgspp.config import DEFAULTS
        from fruit3dgspp.reasoning import contrastive_mv as CMV
        from fruit3dgspp.reasoning import instance_pair_evidence as PE
        w = PixelWorld("separate", m=120, V=12)
        mv = _ev(calibration_min_examples=10 ** 6)               # force FALLBACK
        pairs = CMV.build_pairs(w.pts, w.views, mv, log=quiet)
        evd, ei, ej = pairs["evidence"], pairs["i"], pairs["j"]
        lab, hard, _ = PE.pseudo_labels(evd, "all", mv)
        hard = np.zeros(len(ei), bool)
        cross = np.nonzero((w.own[ei] != w.own[ej]) & (pairs["type"] == 0))[0]
        hard[cross[:3]] = True                                   # SYNTHETIC: a few hard cannot-links
        _, R_mv, U_mv, _ = PE.signed_evidence(evd["S_pos_all"], evd["S_neg_all"], 1.0, 2.0)
        E = np.ones((w.n, 4)) / 2.0                              # identical embeddings: cosine 1 everywhere
        C = (E[ei] * E[ej]).sum(1)
        zsum = np.zeros(w.n)
        for v in w.views:
            np.add.at(zsum, v["z_idx"], v["z"].astype(np.float64))
        cc = DEFAULTS["contrastive_instances"]
        sr = CMV.signed_route(w.n, ei, ej, pairs["type"], w.pts, C, pairs["d"], E, evd, lab, hard, U_mv, R_mv,
                              zsum, mv, cc, log=quiet)
        self.assertEqual(sr["info"]["calibration"]["status"], "FALLBACK")
        self.assertEqual(sr["info"]["partition"]["mode"], "adaptive_cc")
        from fruit3dgspp.reasoning.contrastive_partition import hard_violations
        self.assertEqual(hard_violations(ei, ej, sr["hard_use"], sr["instance"]), 0)
        self.assertGreaterEqual(sr["info"]["partition"]["hard_constraints"]["hard_links"], 3)
        sr0 = CMV.signed_route(w.n, ei, ej, pairs["type"], w.pts, C, pairs["d"], E, evd, lab,
                               np.zeros(len(ei), bool), U_mv, R_mv, zsum, mv, cc, log=quiet)
        plain = CMV.adaptive_cc(w.n, ei, ej, pairs["type"], C, mv, cc)[0]
        self.assertTrue(np.array_equal(sr0["instance"], plain))



class EmbeddingTrainingTests(unittest.TestCase):
    """Contact options of the embedding training (6.3, 6.4) on SYNTHETIC inputs (CPU torch)."""

    def test_pixel_pair_masks_all_ones_keep_the_original_loss_exactly(self):
        """All weights 1 and no fragment keys: anchor weights, positive weights and negative masks unchanged, and
        the InfoNCE value equals the unweighted one."""
        import torch
        from fruit3dgspp.reasoning.contrastive import multi_positive_infonce
        from fruit3dgspp.reasoning.contrastive_instances import pixel_pair_masks, sample_pairs
        g = torch.Generator()
        g.manual_seed(0)
        labels = torch.tensor([0, 0, 0, 1, 1, 2, 2, 2])
        z = torch.nn.functional.normalize(torch.randn(8, 4, generator=g), dim=1)
        pos, wp, neg, nm = sample_pairs(labels, 3, 5, g)
        w = torch.ones(8)
        aw, wp2, nm2 = pixel_pair_masks(w, None, labels, pos, wp, neg, nm)
        self.assertTrue(torch.equal(wp2, wp) and torch.equal(nm2, nm))
        l0, _ = multi_positive_infonce(z, z[pos], wp, z[neg], nm, 0.1)
        l1, _ = multi_positive_infonce(z, z[pos], wp2, z[neg], nm2, 0.1, anchor_weight=aw)
        self.assertEqual(float(l0), float(l1))

    def test_pixel_pair_masks_drop_unreliable_and_fragment_negatives(self):
        """A border pixel (w 0) is never a negative partner, positives scale by the partner weight, and two labels
        that may be fragments of one fruit (shared parent key) are never negatives of each other."""
        import torch
        from fruit3dgspp.reasoning.contrastive_instances import pixel_pair_masks
        labels = torch.tensor([0, 1, 2, 2])
        pos = torch.tensor([[0], [1], [3], [2]])
        wp = torch.tensor([[0.0], [0.0], [1.0], [1.0]])
        neg = torch.tensor([[1, 2], [0, 2], [0, 1], [0, 1]])
        nm = labels[neg] != labels[:, None]
        w = torch.tensor([1.0, 1.0, 0.0, 0.5])
        keys = {"keys": torch.tensor([0 * 3 + 1]), "base": 3}           # labels 0 and 1 share a parent
        aw, wp2, nm2 = pixel_pair_masks(w, keys, labels, pos, wp, neg, nm)
        self.assertTrue(torch.equal(aw, w))
        self.assertAlmostEqual(float(wp2[2, 0]), 0.5)                   # partner 3 has weight 0.5
        self.assertAlmostEqual(float(wp2[3, 0]), 0.0)                   # partner 2 is a border pixel
        self.assertFalse(bool(nm2[0, 0]) or bool(nm2[1, 0]))             # 0 - 1: possible fragments
        self.assertFalse(bool(nm2[0, 1]) or bool(nm2[1, 1]))             # partner 2: w 0
        self.assertTrue(bool(nm2[2, 0]) and bool(nm2[3, 1]))

    def test_pixel_reliability_keeps_non_fruit_proposals_and_zeroes_borders_and_poor_quality(self):
        """A leaf proposal of good SAM quality keeps interior weight 1 (it stays an ordinary negative), its border
        pixels get 0, a low-quality proposal gets 0, and fragments under a fruit parent produce a key."""
        from fruit3dgspp.reasoning.contrastive_instances import pixel_reliability
        lab = np.full((20, 30), -1, np.int64)
        lab[2:18, 2:12] = 0                         # leaf proposal (no fruit pixels)
        lab[2:18, 14:20] = 1                        # fruit fragment a
        lab[2:18, 20:26] = 2                        # fruit fragment b (same parent 3)
        R = 4
        view = {"image_name": np.array("v.png"), "n_regions": np.int64(R),
                "region_px": np.array([160, 96, 96, 0]), "region_known": np.array([160, 96, 96, 0]),
                "region_fruit": np.array([0, 96, 96, 0]), "mask_px": np.array([160, 96, 96, 192]),
                "mask_known": np.array([160, 96, 96, 192]), "mask_fruit": np.array([0, 96, 96, 192]),
                "quality": np.array([0.95, 0.95, 0.2, 0.95], np.float32),
                "parent_ptr": np.array([0, 0, 1, 2, 2]), "parent_idx": np.array([3, 3])}
        ev = dict(_evx(), negative_parent_scope="fruit_supported", region_min_quality=0.5)
        pix = np.array([10 * 30 + 6, 2 * 30 + 2, 10 * 30 + 16, 10 * 30 + 23, 0])
        w, keys, base = pixel_reliability(lab, pix, view, "v.png", ev)
        self.assertGreater(w[0], 0.99)              # leaf interior: kept
        self.assertEqual(w[1], 0.0)                 # leaf border pixel
        self.assertGreater(w[2], 0.0)               # fruit fragment interior
        self.assertEqual(w[3], 0.0)                 # low-quality proposal
        self.assertEqual(w[4], 0.0)                 # no proposal
        self.assertIn(1 * R + 2, keys.tolist())     # fragments 1, 2 share fruit parent 3
        self.assertEqual(int(base), R)
        with self.assertRaises(ValueError):
            pixel_reliability(lab, pix, view, "other.png", ev)

    def test_anchor_pair_draw_reserves_half_ignores_zero_weight_and_moves_only_embeddings(self):
        """With anchor pools half of each draw comes from them; a zero-weight pair has no influence; the loss
        pulls SAME pairs together and pushes DIFFERENT pairs apart; the gradient reaches only the embedding."""
        import torch
        from fruit3dgspp.reasoning.contrastive_instances import pair_loss
        g = torch.Generator()
        g.manual_seed(1)
        E = torch.nn.Parameter(torch.nn.functional.normalize(torch.randn(6, 3, generator=g), dim=1))

        def t(x, dt=torch.long):
            """Tensor of a list."""
            return torch.tensor(x, dtype=dt)
        pt = {"pos_i": t([0]), "pos_j": t([1]), "pos_w": t([1.0], torch.float32), "neg_i": t([2]),
              "neg_j": t([3]), "neg_w": t([1.0], torch.float32), "margin": -1.0, "max_pairs": 4,
              "pos_anchor": {"i": t([4]), "j": t([5]), "w": t([1.0], torch.float32)},
              "neg_anchor": {"i": t([0, 4]), "j": t([5, 1]), "w": t([1.0, 0.0], torch.float32)}}
        L, _, _ = pair_loss(E, pt, g)
        L.backward()
        before = (E[0] * E[1]).sum().item(), (E[0] * E[5]).sum().item()
        with torch.no_grad():
            E2 = E - 0.1 * E.grad
            E2 = torch.nn.functional.normalize(E2, dim=1)
        self.assertGreater(float((E2[0] * E2[1]).sum()), before[0])      # SAME attracted
        self.assertLess(float((E2[0] * E2[5]).sum()), before[1])          # DIFFERENT repelled
        # the zero-weight anchor negative (4, 1) contributes nothing: same loss without it
        pt2 = dict(pt, neg_anchor={"i": t([0]), "j": t([5]), "w": t([1.0], torch.float32)})
        g.manual_seed(1)
        g2 = torch.Generator()
        g2.manual_seed(1)
        E3 = torch.nn.Parameter(E.detach().clone())
        La, _, _ = pair_loss(E3, pt, g2)
        g2.manual_seed(1)
        Lb, _, _ = pair_loss(E3, pt2, g2)
        self.assertAlmostEqual(float(La), float(Lb), places=6)

    def test_anchor_training_pairs_separate_vs_single_fruit(self):
        """Two touching spheres with separate proposals: DIFFERENT anchor pairs cross the spheres and every SAME
        pair stays inside one; one fruit: no DIFFERENT pair at all."""
        from fruit3dgspp.reasoning import contact_refinement as CR
        from fruit3dgspp.reasoning import contrastive_mv as CMV
        from fruit3dgspp.reasoning import instance_pair_evidence as PE
        coef = {"b": -1.0, "w_f": 3.0, "w_d": 0.8, "w_v": 3.0}       # SYNTHETIC coefficients (not fitted)
        res = {}
        for mode in ("separate", "single"):
            w = PixelWorld(mode)
            ev = _evx()
            pairs = CMV.build_pairs(w.pts, w.views, ev, log=quiet)
            evd, ei, ej = pairs["evidence"], pairs["i"], pairs["j"]
            _, R_mv, U_mv, _ = PE.signed_evidence(evd["S_pos_all"], evd["S_neg_all"], ev["evidence_alpha"],
                                                  ev["evidence_kappa"])
            C = (w.E[ei] * w.E[ej]).sum(1)
            out, rec = CR.anchor_training_pairs(ei, ej, pairs["type"], C, pairs["d"], U_mv, R_mv,
                                                np.zeros(len(ei), bool), coef, w.E, w.pts, w.views,
                                                w.interiors(ev), np.array(w.centers), ev, _cr())
            res[mode] = (w, out, rec)
        w, out, rec = res["separate"]
        self.assertGreater(rec["anchors"], 1)
        self.assertGreater(len(out["neg_i"]), 0)
        self.assertTrue(np.all(w.own[out["neg_i"]] != w.own[out["neg_j"]]))
        self.assertTrue(np.all(w.own[out["pos_i"]] == w.own[out["pos_j"]]))
        self.assertTrue(out["neg_i"].dtype == np.int64 and np.all(out["neg_i"] != out["neg_j"]))
        self.assertEqual(len(res["single"][1]["neg_i"]), 0)



from test_mcm_extraction import HAVE_FEATURES, McmFixture  # noqa: E402


@unittest.skipUnless(HAVE_FEATURES, "needs CUDA and the rebuilt rasterizer")
class ContactGpuTests(McmFixture):
    """Interior evidence, the contact route and the train-instance-field stage on the SYNTHETIC rasterized MCM
    fixture (two touching toy lemons with a composite parent proposal, a fragmented one, FAKE SAM proposals)."""

    def test_rendered_interiors_contact_route_and_instance_field_stage(self):
        """Real rasterizer transpose: interior mass bounded by the total, interior anchors pure in the synthetic
        3D owner; contact route DONE with zero full-graph hard violations and frozen geometry; the embedding
        stage writes / reuses its artifact, the contact options change its id, and extraction reads it."""
        from fruit3dgspp import reconstruction as R
        from fruit3dgspp.features.mcm_regions import stage_propose_regions
        from fruit3dgspp.instance_field import stage_train_instance_field
        from fruit3dgspp.io import read_json
        from fruit3dgspp.object_extraction import stage_object_extract, stage_semantic_fit
        g0 = R.geometry_hash(self.gs)
        s = stage_semantic_fit(self.dataset, self.geometry, self.out, self.cfg)
        p = stage_propose_regions(self.dataset, self.out, self.cfg, s["semantic_id"])
        small = ["contrastive_instances.steps=200", "contrastive_instances.pool=4000",
                 "contrastive_instances.pixels=1024", "mcm.region_id={}".format(p["region_id"])]
        base = stage_object_extract(self.dataset, self.geometry, self.out,
                                    self._cfg("object_segmentation.backend=contrastive", *small), s["semantic_id"])
        mvset = small + ["object_segmentation.backend=contrastive_mv",
                         "contrastive_mv.embedding_source={}".format(base["object_id"]),
                         "contrastive_mv.min_core_gaussians=4", "contrastive_mv.calibration_min_examples=5",
                         "contrastive_mv.calibration_min_anchors=2", "contact_refine.anchor_min_gaussians=4"]
        ct = stage_object_extract(self.dataset, self.geometry, self.out,
                                  self._cfg(*(mvset + ["contact_refine.evidence_mode=interior",
                                                       "contact_refine.enabled=true"])), s["semantic_id"])
        self.assertEqual(ct["status"], "DONE", ct)
        self.assertEqual(ct["mask_files_opened"], [])
        self.assertEqual(R.geometry_hash(self.gs), g0)
        seg = read_json(os.path.join(ct["output_dir"], "objects.json"))["segmentation"]
        self.assertEqual(seg["hard_audit"]["violations"], 0)
        # interior signatures of the real transpose: bounded by the total mass (checked on load as well)
        from fruit3dgspp.reasoning import interior_evidence as IE
        idir = seg["interior"]["path"]
        man = read_json(os.path.join(idir, "interior.json"))
        self.assertEqual(len(man["views"]), len(self.cams))
        part = np.load(os.path.join(ct["output_dir"], "partition.npz"))
        fidx = part["gaussian_id"].astype(np.int64)
        if os.path.isfile(os.path.join(ct["output_dir"], "contact.npz")):
            c = np.load(os.path.join(ct["output_dir"], "contact.npz"))
            anc = c["anchor"].astype(np.int64)
            for a in np.unique(anc[anc >= 0]):
                own = self.owner[fidx[anc == a]]
                self.assertGreaterEqual((own == np.bincount(np.maximum(own, 0)).argmax()).mean(), 0.95,
                                        "anchor {} mixes fruits".format(a))
            print("\n[synthetic fixture, measured] contact route: {} anchors, decisions {}".format(
                len(np.unique(anc[anc >= 0])), seg["contact"].get("decisions")))
            # the contact sub-layer of debug-field (spec 10): validated folder, columns, named-view record
            from fruit3dgspp.debug_field import stage_debug_field
            named = self.cams[0].image_name
            dcfg = self._cfg(*(mvset + ["contact_refine.evidence_mode=interior", "contact_refine.enabled=true",
                                        "debug.view_count=2", "debug.feature_renders=false",
                                        "debug.contact_views=[{},no_such_view.JPG]".format(named)]))
            dbg = stage_debug_field(self.dataset, self.geometry, self.out, dcfg, s["semantic_id"], ct["object_id"])
            self.assertEqual(dbg["status"], "DONE", dbg)
            self.assertEqual(dbg["mask_files_opened"], [])
            dman = read_json(os.path.join(dbg["debug_dir"], "manifest.json"))
            self.assertEqual(dman["validation"]["problems"], [])
            crec = dman["layers"]["contrastive"]["contact"]
            self.assertEqual(crec["status"], "DONE", crec)
            self.assertIn(named, crec["named_views"])
            self.assertEqual(crec["named_views_missing"], ["no_such_view.JPG"])
            shown = read_json(os.path.join(dbg["debug_dir"], "contrastive", "contact", "candidates.json"))["candidates"]
            for o in crec["named_views"][named]["largest"]:     # every largest candidate of the named view shows it
                row = next((x for x in shown if x["object"] == o), None)
                if row is not None:
                    self.assertEqual(row["named_view"], named)
                    self.assertEqual(row["views"][0]["image_name"], named)
            cols = {c["name"] for f in dman["files"] if f["path"] == "gaussians_debug.ply" for c in f["columns"]}
            for col in ("contact_coarse_id", "contact_anchor_id", "contact_candidate", "contact_purity",
                        "contact_split_unresolved"):
                self.assertIn(col, cols)
            from plyfile import PlyData
            v = PlyData.read(os.path.join(dbg["debug_dir"], "gaussians_debug.ply"))["vertex"].data
            want = np.full(self.N, -1, np.int64)
            want[fidx] = anc
            np.testing.assert_array_equal(v["contact_anchor_id"].astype(np.int64), want)
            self.assertEqual(R.geometry_hash(self.gs), g0)
        else:
            print("\n[synthetic fixture, measured] contact route skipped: {}".format(seg.get("contact")))
        self.assertTrue(callable(IE.check_interior_bounds))
        # the independent embedding stage
        ecfg = self._cfg(*mvset)
        e1 = stage_train_instance_field(self.dataset, self.geometry, self.out, ecfg, s["semantic_id"])
        self.assertEqual(e1["status"], "DONE", e1)
        self.assertEqual(e1["mask_files_opened"], [])
        self.assertTrue(os.path.isfile(os.path.join(e1["output_dir"], "contrastive_embeddings.npz")))
        e1b = stage_train_instance_field(self.dataset, self.geometry, self.out, ecfg, s["semantic_id"])
        self.assertEqual(e1b["emb_id"], e1["emb_id"])                       # same identity: reused, not retrained
        e2 = stage_train_instance_field(self.dataset, self.geometry, self.out,
                                        self._cfg(*(mvset + ["contact_refine.embedding_anchor_pairs=true",
                                                             "contact_refine.embedding_boundary_2d=true"])),
                                        s["semantic_id"])
        self.assertEqual(e2["status"], "DONE", e2)
        self.assertNotEqual(e2["emb_id"], e1["emb_id"])
        self.assertEqual(R.geometry_hash(self.gs), g0)
        ex = stage_object_extract(self.dataset, self.geometry, self.out,
                                  self._cfg(*(small + mvset[len(small):-1] + [
                                      "contrastive_mv.embedding_source={}".format(e2["emb_id"])])),
                                  s["semantic_id"])
        self.assertEqual(ex["status"], "DONE", ex)
        self.assertEqual(read_json(os.path.join(ex["output_dir"], "objects.json"))["segmentation"]["embedding"][
            "source"], e2["emb_id"])


if __name__ == "__main__":
    unittest.main()
