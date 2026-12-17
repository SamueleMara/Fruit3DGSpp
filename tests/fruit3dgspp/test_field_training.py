"""Contrastive loss, sparse distillation and projector training (spec 13, tests 3 and 6).

All fixtures are SYNTHETIC.
"""
import unittest

import numpy as np

import _setup  # noqa: F401
from fruit3dgspp.config import load_config
from test_lifting import HAVE_FEATURES

try:
    import torch
    HAVE_TORCH = True
except ImportError:
    HAVE_TORCH = False


def brute_force(za, zp, wp, zn, nm, tau):
    """Literal per-anchor formula of spec 7.3 (python loops)."""
    losses = []
    for a in range(za.shape[0]):
        P = [p for p in range(zp.shape[1]) if wp[a, p] > 0]
        M = [m for m in range(zn.shape[1]) if nm[a, m]]
        if not P or not M:
            continue
        cand = [float(za[a] @ zp[a, p]) / tau for p in P] + [float(za[a] @ zn[a, m]) / tau for m in M]
        lse = np.log(np.sum(np.exp(cand)))
        losses.append(-sum(wp[a, p] * (float(za[a] @ zp[a, p]) / tau - lse) for p in P) / sum(wp[a, p] for p in P))
    return float(np.mean(losses)), len(losses)


@unittest.skipUnless(HAVE_TORCH, "needs torch")
class LossTests(unittest.TestCase):

    def _batch(self, seed=0, A=6, P=3, M=4, D=5):
        rng = np.random.default_rng(seed)
        unit = (lambda x: x / np.linalg.norm(x, axis=-1, keepdims=True))
        za, zp, zn = unit(rng.normal(size=(A, D))), unit(rng.normal(size=(A, P, D))), unit(rng.normal(size=(A, M, D)))
        wp = rng.uniform(0.2, 1.0, (A, P)) * (rng.random((A, P)) > 0.3)
        nm = rng.random((A, M)) > 0.3
        wp[0] = 0.0                     # anchor without positives: skipped
        nm[1] = False                   # anchor without negatives: skipped
        return za, zp, wp, zn, nm

    def test_matches_brute_force_and_skips(self):
        from fruit3dgspp.reasoning.contrastive import multi_positive_infonce
        za, zp, wp, zn, nm = self._batch()
        t = lambda x: torch.tensor(x, dtype=torch.float64)  # noqa: E731
        loss, n = multi_positive_infonce(t(za), t(zp), t(wp), t(zn), torch.tensor(nm), 0.1)
        ref, nref = brute_force(za, zp, wp, zn, nm, 0.1)
        self.assertEqual(n, nref)
        self.assertAlmostEqual(float(loss), ref, places=10)

    def test_unknown_candidates_have_no_effect(self):
        from fruit3dgspp.reasoning.contrastive import multi_positive_infonce
        za, zp, wp, zn, nm = self._batch(1)
        t = lambda x: torch.tensor(x, dtype=torch.float64)  # noqa: E731
        base, _ = multi_positive_infonce(t(za), t(zp), t(wp), t(zn), torch.tensor(nm), 0.1)
        rng = np.random.default_rng(9)
        extra = rng.normal(size=(za.shape[0], 5, za.shape[1]))
        zn2 = np.concatenate([zn, extra], 1)
        nm2 = np.concatenate([nm, np.zeros((za.shape[0], 5), bool)], 1)      # unknowns: masked out
        zp2 = np.concatenate([zp, extra[:, :2]], 1)
        wp2 = np.concatenate([wp, np.zeros((za.shape[0], 2))], 1)
        l2, _ = multi_positive_infonce(t(za), t(zp2), t(wp2), t(zn2), torch.tensor(nm2), 0.1)
        self.assertAlmostEqual(float(base), float(l2), places=12)

    def test_auc_and_effective_rank(self):
        from fruit3dgspp.reasoning.contrastive import effective_rank, pair_auc
        self.assertEqual(pair_auc([1, 2, 3], [0, 0.5]), 1.0)
        self.assertEqual(pair_auc([1], [1]), 0.5)
        self.assertIsNone(pair_auc([], [1]))
        rng = np.random.default_rng(0)
        self.assertGreater(effective_rank(rng.normal(size=(500, 8))), 7.0)
        line = rng.normal(size=(100, 1)) * np.array([[1.0, 2.0, 0.5]])         # rank-1 data
        self.assertLess(effective_rank(line), 1.01)


@unittest.skipUnless(HAVE_FEATURES, "needs CUDA and the rebuilt rasterizer")
class DistillationTests(unittest.TestCase):

    def test_sparse_path_equals_renderer_path_loss_and_gradient(self):
        from fruit3dgspp.contracts import FeatureMap
        from fruit3dgspp.features.grid import make_grid_transform, token_validity
        from fruit3dgspp.features.lifting import default_pipe
        from fruit3dgspp.features.optimize import view_loss_and_grad
        from fruit3dgspp.features.patch_contributions import view_patch_contributions
        from fruit3dgspp.training.field_trainer import sparse_view_loss, token_targets
        from test_lifting import _camera, _random_gaussians
        cam = _camera(48, 64)
        gs = _random_gaussians(600, seed=7)
        grid = make_grid_transform(48, 64, 16, fit="pad")
        rng = np.random.default_rng(3)
        F = rng.normal(size=(grid.grid_h, grid.grid_w, 6)).astype(np.float32)
        F /= np.linalg.norm(F, axis=-1, keepdims=True)
        fmap = FeatureMap("synthetic.png", F, token_validity(grid), grid, "s")
        N = 600
        f = torch.nn.functional.normalize(torch.randn(N, 6, generator=torch.Generator().manual_seed(0)), dim=1)
        loss_r, grad_r, st = view_loss_and_grad(cam, gs, default_pipe(), f, fmap, 0.3, channel_chunk=4)
        c = view_patch_contributions(cam, gs, default_pipe(), grid)
        fx = f.cuda().clone().requires_grad_(True)
        loss_s, nt = sparse_view_loss(c, token_targets(F), fx, np.arange(N), 0.3)
        loss_s.backward()
        self.assertEqual(nt, st["supervised_tokens"])
        self.assertAlmostEqual(float(loss_s), loss_r, places=5)
        torch.testing.assert_close(fx.grad, grad_r.cuda(), rtol=1e-3, atol=1e-6)


@unittest.skipUnless(HAVE_FEATURES, "needs CUDA")
class ProjectorTests(unittest.TestCase):

    def _fixture(self, with_negatives=True, n=400, seed=0):
        """Two same-category 'instances': visual = shared base + small instance offset + noise.
        Pairs are defined independently from the instance id (the fixture's ground truth)."""
        rng = np.random.default_rng(seed)
        D = 16
        base = rng.normal(size=D)
        off = rng.normal(size=(2, D)) * 0.25
        inst = np.repeat([0, 1], n // 2)
        X = base + off[inst] + rng.normal(0, 0.35, (n, D))
        X /= np.linalg.norm(X, axis=1, keepdims=True)
        same = [(a, b) for a, b in rng.integers(0, n, (4000, 2)) if a != b and inst[a] == inst[b]]
        diff = [(a, b) for a, b in rng.integers(0, n, (4000, 2)) if inst[a] != inst[b]]
        i = np.array([p[0] for p in same] + ([p[0] for p in diff] if with_negatives else []))
        j = np.array([p[1] for p in same] + ([p[1] for p in diff] if with_negatives else []))
        sign = np.concatenate([np.ones(len(same), np.int8), -np.ones(len(diff) if with_negatives else 0, np.int8)])
        diag = rng.random(len(i)) < 0.2
        pairs = {"i": np.minimum(i, j), "j": np.maximum(i, j), "sign": sign, "diagnostic": diag}
        gamma = np.zeros((n, 2), np.float32)
        return X.astype(np.float32), np.ones(n, bool), gamma, pairs

    def test_ranking_improves_only_projector_trains_and_collapse_detected(self):
        from fruit3dgspp.training.field_trainer import ProjectorTrainer
        X, V, gamma, pairs = self._fixture()
        cfg = load_config(None, ["training.anchors_per_batch=64", "training.steps_per_phase=200",
                                 "training.projector_hidden=32", "training.instance_dim=8"])
        X_before = X.copy()
        tr = ProjectorTrainer([X], [V], gamma, None, pairs, cfg, log=lambda m: None)
        d0 = tr.diagnostics(tr.embed_all(), X)
        ph = tr.run_phase("F4", 200, False, True)
        d1 = tr.diagnostics(tr.embed_all(), X)
        self.assertEqual(ph["status"], "DONE")
        self.assertGreater(d1["auc_embedding"], max(d0["auc_embedding"], d0["auc_raw_visual"]) + 0.05)
        self.assertGreater(d1["auc_embedding"], 0.95)
        self.assertTrue(np.array_equal(X, X_before))                    # the field is never modified
        self.assertTrue(all(p.requires_grad for p in tr.model.parameters()))
        self.assertFalse(d1["collapsed"])
        const = np.tile(np.eye(8)[0], (400, 1)).astype(np.float32)
        self.assertTrue(tr.diagnostics(const, X)["collapsed"])

    def test_no_negatives_is_reported_not_trained(self):
        from fruit3dgspp.training.field_trainer import ProjectorTrainer
        X, V, gamma, pairs = self._fixture(with_negatives=False)
        cfg = load_config(None, ["training.projector_hidden=16", "training.instance_dim=8"])
        tr = ProjectorTrainer([X], [V], gamma, None, pairs, cfg, log=lambda m: None)
        ph = tr.run_phase("F4", 10, True, True)
        self.assertEqual(ph["status"], "SKIPPED")
        self.assertTrue(any("insufficient_contrastive_evidence" in r for r in ph["reasons"]))


if __name__ == "__main__":
    unittest.main()
