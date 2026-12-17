"""Instance reasoning G2-G5 (spec tests 10, 11, 12).

All scenes are SYNTHETIC fixtures: points sampled on unit spheres (and a
plane for foliage), surrounded by 8 virtual camera centres. The "best
observing view" of each point is simulated as the camera most aligned with
its true outward normal (what the lift records on real data). Flat
covariances tangent to the spheres stand in for 3DGS surface Gaussians when
a reliable boundary cue is wanted. These fixtures check the decision logic,
not real-scene accuracy.
"""
import unittest

import numpy as np

import _setup  # noqa: F401
from fruit3dgspp.config import load_config
from fruit3dgspp.geometry.neighbors import radius_knn_edges
from fruit3dgspp.geometry.surface_support import combined_normals, covariance_normals, pca_normals
from fruit3dgspp.reasoning.contrastive import collapsed, mine_pairs, train_embeddings
from fruit3dgspp.reasoning.instance import PROVENANCE_GROWN, PROVENANCE_NOISE
from fruit3dgspp.reasoning.instance_graph import concavity, orient_normals
from fruit3dgspp.reasoning.instances_run import changed_membership, run_instances
from fruit3dgspp.reasoning.region_growing import competitive_growth

CAMS = np.array([[0, 0, 8], [8, 0, 0], [-8, 0, 0], [0, 8, 0], [0, -8, 0], [0, 0, -8], [5, 5, 5], [-5, -5, 5]], float)


def spheres(centres, n=1500, seed=0):
    """Points on unit spheres, without the parts inside another sphere.

    Returns (points, true outward normals, owner sphere index)."""
    rng = np.random.default_rng(seed)
    pts = []
    for c in centres:
        v = rng.normal(size=(n, 3))
        pts.append(np.asarray(c) + v / np.linalg.norm(v, axis=1, keepdims=True))
    pts = np.concatenate(pts)
    keep = np.ones(len(pts), bool)
    for c in centres:
        keep &= np.linalg.norm(pts - np.asarray(c), axis=1) >= 0.999
    pts = pts[keep]
    owner = np.argmin([np.abs(np.linalg.norm(pts - np.asarray(c), axis=1) - 1.0) for c in centres], axis=0)
    nrm = pts - np.asarray(centres)[owner]
    return pts, nrm / np.linalg.norm(nrm, axis=1, keepdims=True), owner


def flat_cov(normals, s_t=0.05, s_n=0.005):
    """Covariances of flat Gaussians tangent to the surface (synthetic 3DGS proxy)."""
    a = np.cross(normals, [0.3, 0.5, 0.81])
    a /= np.linalg.norm(a, axis=1, keepdims=True)
    b = np.cross(normals, a)
    R = np.stack([a, b, normals], axis=2)
    return R @ np.diag([s_t ** 2, s_t ** 2, s_n ** 2]) @ R.transpose(0, 2, 1)


def run(pts, true_n, cand=None, method="boundary_aware_fragments", covariance=True, overrides=(), visual=None,
        color=None, refined=None):
    N = len(pts)
    cand = np.ones(N, bool) if cand is None else cand
    cfg = load_config(None, ["instances.method=" + method] + list(overrides))
    sem = radius_knn_edges(pts, 16, 3.0, False)
    inst = radius_knn_edges(pts, 16, 2.0, True)
    pn, _, prel = pca_normals(pts, inst["knn_idx"], 0.5)
    cn, crel, _ = covariance_normals(flat_cov(true_n), 0.3)
    n, rel, _ = combined_normals(pn, prel, cn if covariance else None, crel if covariance else None)
    d = CAMS[None] - pts[:, None]
    d /= np.linalg.norm(d, axis=2, keepdims=True)
    view = np.argmax(np.einsum("nkd,nd->nk", d, true_n), axis=1)
    on, ok, _ = orient_normals(pts, n, CAMS, view)
    return run_instances(cfg, cand, np.ones(N) if refined is None else refined, pts,
                         np.full((N, 3), 0.5) if color is None else color, sem, inst, visual,
                         None if visual is None else np.ones(N, bool), on, rel & ok, log=lambda m: None)


def purity(labels, owner):
    return [np.bincount(owner[labels == l]).max() / (labels == l).sum() for l in np.unique(labels[labels >= 0])]


class ConcavityTests(unittest.TestCase):

    def test_sphere_is_convex_and_contact_is_concave(self):
        pts, n, owner = spheres([(-1.0, 0, 0), (1.0, 0, 0)])
        i, j = np.array([0]), np.array([1])
        # two points on one sphere: convex (kappa > 0)
        p = np.array([[0, 0, 1.0], [0.1, 0, 0.995]])
        p[1] /= np.linalg.norm(p[1])
        self.assertGreater(concavity(p, p, i, j)[0], 0)
        # either side of the crease between two touching spheres: concave
        a = np.array([-1 + np.sin(1.0), 0, np.cos(1.0)])
        b = np.array([1 - np.sin(1.0), 0, np.cos(1.0)])
        na, nb = a - [-1, 0, 0], b - [1, 0, 0]
        self.assertLess(concavity(np.stack([a, b]), np.stack([na, nb]), i, j)[0], 0)

    def test_orientation_uses_best_view_and_flags_fallback(self):
        pts = np.array([[0, 0, 1.0], [1.0, 0, 0]])
        normals = np.array([[0, 0, -1.0], [-1.0, 0, 0]])           # inward (wrong sign)
        out, ok, info = orient_normals(pts, normals, CAMS, np.array([0, -1]))
        np.testing.assert_allclose(out, [[0, 0, 1], [1, 0, 0]])
        self.assertEqual(info, {"best_observing_view": 1, "nearest_camera_fallback": 1})
        self.assertTrue(ok.all())


class InstanceFixtureTests(unittest.TestCase):

    def test_two_separated_same_class_surfaces(self):
        pts, n, owner = spheres([(-1.6, 0, 0), (1.6, 0, 0)])
        for method in ("boundary_aware_fragments", "ncut", "connected_components"):
            res = run(pts, n, method=method)
            self.assertEqual(len(np.unique(res.labels[res.labels >= 0])), 2, method)
            self.assertTrue(min(purity(res.labels, owner)) == 1.0, method)

    def test_touching_surfaces_with_reliable_boundary_cue_are_split(self):
        pts, n, owner = spheres([(-1.0, 0, 0), (1.0, 0, 0)])
        for method in ("boundary_aware_fragments", "ncut"):
            res = run(pts, n, method=method, covariance=True)
            self.assertEqual(len(np.unique(res.labels[res.labels >= 0])), 2, method)
            self.assertGreater(min(purity(res.labels, owner)), 0.99, method)

    def test_fragmented_continuous_surface_is_one_instance(self):
        pts, n, owner = spheres([(0, 0, 0)])
        res = run(pts, n, method="boundary_aware_fragments")
        self.assertGreater(res.info["fragments"], 10)                 # it was oversegmented ...
        self.assertEqual(len(np.unique(res.labels[res.labels >= 0])), 1)   # ... and merged back
        self.assertEqual(res.ambiguous, [])

    def test_adjacent_foliage_is_not_a_candidate_and_stays_out(self):
        pts, n, owner = spheres([(0, 0, 0)])
        rng = np.random.default_rng(1)
        leaf = np.concatenate([rng.uniform(-2, 2, (1500, 2)), np.full((1500, 1), -1.02)], axis=1)
        all_pts = np.concatenate([pts, leaf])
        all_n = np.concatenate([n, np.tile([0, 0, 1.0], (1500, 1))])
        cand = np.concatenate([np.ones(len(pts), bool), np.zeros(1500, bool)])
        res = run(all_pts, all_n, cand=cand)
        self.assertTrue((res.labels[~cand] == -1).all())
        self.assertEqual(len(np.unique(res.labels[res.labels >= 0])), 1)

    def test_ambiguous_touching_case_is_not_split_but_flagged(self):
        # identical appearance and PCA normals only: at the tangent contact the
        # PCA neighbourhoods mix both spheres, normals are unreliable, so there
        # is NO reliable separating evidence -> one instance, flagged ambiguous
        pts, n, owner = spheres([(-1.0, 0, 0), (1.0, 0, 0)])
        res = run(pts, n, method="boundary_aware_fragments", covariance=False)
        self.assertEqual(len(np.unique(res.labels[res.labels >= 0])), 1)
        self.assertEqual(len(res.ambiguous), 1)

    def test_duplicate_free_stable_ids(self):
        pts, n, owner = spheres([(-1.6, 0, 0), (1.6, 0, 0)])
        a = run(pts, n).labels
        b = run(pts, n).labels
        np.testing.assert_array_equal(a, b)
        self.assertEqual(a.shape, (len(pts),))                         # one label per Gaussian
        self.assertEqual(a[np.argmin(np.where(a >= 0, np.arange(len(a)), len(a)))], 0)  # id 0 holds the smallest id

    def test_seeded_microcluster_adapter_never_crosses_a_gap(self):
        pts, n, owner = spheres([(-1.6, 0, 0), (1.6, 0, 0)])
        res = run(pts, n, method="seeded_microcluster")
        lab = res.labels
        self.assertGreater((lab >= 0).sum(), 0)
        self.assertEqual(min(purity(lab, owner)), 1.0)


class RegionGrowingTests(unittest.TestCase):
    """Line graphs 0-1-2-...; instance cores are given explicitly."""

    def grow(self, labels, edges, w, eligible, visual=None, min_score=0.5, margin=0.1):
        N = len(labels)
        i, j = np.array([e[0] for e in edges]), np.array([e[1] for e in edges])
        vis = np.ones((N, 1)) if visual is None else visual
        protos = {m: np.ones(1) if visual is None else visual[labels == m].mean(0) / np.linalg.norm(visual[labels == m].mean(0))
                  for m in np.unique(labels[labels >= 0])}
        prov = np.where(labels >= 0, 1, 0).astype(np.int8)
        return competitive_growth(labels, prov, i, j, np.asarray(w, float), eligible, vis, np.ones(N, bool),
                                  np.full(N, 0.5), protos, 0.0, 1.0, 0.0, min_score, margin, 50, 0.0)

    def test_grows_along_supported_adjacency_and_stops_at_gap_and_strong_boundary(self):
        labels = np.array([0, 0, -1, -1, -1, -1, -1])
        # 0-1-2-3 strong, 3-4 strong boundary (w = 0.01), 5-6 not connected to the rest (gap)
        edges = [(0, 1), (1, 2), (2, 3), (3, 4), (5, 6)]
        w = [0.9, 0.9, 0.9, 0.01, 0.9]
        eligible = np.array([False, False, True, True, True, True, True])
        lab, prov, it, info = self.grow(labels, edges, w, eligible)
        np.testing.assert_array_equal(lab, [0, 0, 0, 0, -1, -1, -1])
        self.assertTrue((prov[[2, 3]] == PROVENANCE_GROWN).all())
        self.assertTrue((prov[[4, 5, 6]] == PROVENANCE_NOISE).all())
        np.testing.assert_array_equal(it[[2, 3]], [0, 1])

    def test_two_instances_compete_with_margin(self):
        # node 2 is between instance 0 (node 1) and instance 1 (node 3)
        labels = np.array([0, 0, -1, 1, 1])
        edges = [(0, 1), (1, 2), (2, 3), (3, 4)]
        eligible = np.array([False, False, True, False, False])
        lab, _, _, info = self.grow(labels, edges, [0.9, 0.8, 0.8, 0.9], eligible)   # tie -> contested
        self.assertEqual(lab[2], -1)
        self.assertEqual(info["contested_unassigned"], 1)
        lab, _, _, _ = self.grow(labels, edges, [0.9, 0.9, 0.6, 0.9], eligible)      # clear winner
        self.assertEqual(lab[2], 0)

    def test_insufficient_evidence_stays_unassigned(self):
        labels = np.array([0, -1])
        lab, _, _, _ = self.grow(labels, [(0, 1)], [0.3], np.array([False, True]), min_score=0.5)
        self.assertEqual(lab[1], -1)


class ContrastiveTests(unittest.TestCase):

    def test_pair_mining_excludes_contradictory_and_non_core(self):
        frag = np.array([0, 0, 0, 1, 1, 2, 2])
        core = np.array([True, True, False, True, True, True, True])
        group = np.array([0, 1, 1])                       # fragments 1 and 2 ended in one instance
        i = np.array([0, 1, 3, 5, 2])
        j = np.array([1, 2, 4, 6, 3])
        m = mine_pairs(frag, group, core, [(0, 1), (1, 2)], i, j)
        np.testing.assert_array_equal(m["positives"], [[0, 1], [3, 4], [5, 6]])   # (1,2): node 2 not core
        self.assertEqual(m["neg_pairs"], [(0, 1)])
        self.assertEqual(m["contradictory"], 1)                                   # (1,2) excluded
        self.assertEqual(m["anchor_fragments"], [0, 1])

    def test_training_is_stable_and_separates_and_collapse_is_detected(self):
        rng = np.random.default_rng(0)
        X = np.concatenate([rng.normal(-1, 0.1, (50, 4)), rng.normal(1, 0.1, (50, 4))]).astype(np.float32)
        a = rng.integers(0, 50, 200)
        p = rng.integers(0, 50, 200)
        n = rng.integers(50, 100, (200, 8))
        E, hist = train_embeddings(X, a, p, n, dim=4, tau=0.1, steps=200, lr=0.01, seed=0)
        self.assertTrue(np.isfinite(hist["loss_last"]))
        self.assertLess(hist["loss_last"], hist["loss_first"])
        self.assertLess(float(E[:50].mean(0) @ E[50:].mean(0)), 0.5)
        self.assertTrue(collapsed(np.tile([[1.0, 0, 0]], (10, 1)), rng))
        self.assertFalse(collapsed(E, rng))

    def test_bootstrap_skips_without_negatives_and_is_bounded(self):
        pts, n, owner = spheres([(0, 0, 0)])
        res = run(pts, n, overrides=["instances.contrastive_bootstrap=true", "instances.bootstrap_rounds=3"])
        rounds = res.info["contrastive_bootstrap"]["rounds"]
        self.assertEqual(rounds[-1]["status"], "SKIPPED_INSUFFICIENT_PAIRS")
        self.assertLessEqual(len(rounds), 3)

    def test_bootstrap_round_is_accepted_or_rejected_with_reason(self):
        pts, n, owner = spheres([(-1.0, 0, 0), (1.0, 0, 0)])
        res = run(pts, n, overrides=["instances.contrastive_bootstrap=true", "instances.contrastive_steps=100"])
        rounds = res.info["contrastive_bootstrap"]["rounds"]
        self.assertEqual(len(rounds), 1)
        self.assertIn(rounds[0]["status"], ("ACCEPTED", "REJECTED", "SKIPPED_INSUFFICIENT_PAIRS"))
        if rounds[0]["status"] == "REJECTED":
            self.assertTrue(rounds[0]["reason"])
        self.assertEqual(len(np.unique(res.labels[res.labels >= 0])), 2)       # anchors kept apart either way

    def test_changed_membership_ignores_renumbering(self):
        old = np.array([0, 0, 1, 1, -1])
        np.testing.assert_array_equal(changed_membership(old, np.array([1, 1, 0, 0, -1])), [False] * 5)
        np.testing.assert_array_equal(changed_membership(old, np.array([0, 0, 0, 1, 1])),
                                      [False, False, True, False, True])


if __name__ == "__main__":
    unittest.main()
