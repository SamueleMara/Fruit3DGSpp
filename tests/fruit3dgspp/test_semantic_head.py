"""Semantic head (Phase III) on SYNTHETIC tokens and hand-placed Gaussians.

CPU: partial-label (set) token loss, balance weights, validation blocks, a
token-only fit on separable synthetic features. GPU (CUDA + feature
rasterizer): rendered class mass equals the compositing-weight sum, a
finite-difference check of the rendered loss gradient, zero gradient for
off-image Gaussians and frozen geometry.
"""
import unittest

import numpy as np

import _setup  # noqa: F401
from fruit3dgspp.training import semantic_head as SH

try:
    import torch
    HAVE_TORCH = True
    from test_lifting import HAVE_FEATURES, _beta_maps, _camera, _gaussians
except Exception:  # noqa: BLE001 - any import problem just skips these tests
    HAVE_TORCH = False
    HAVE_FEATURES = False

M = None if not HAVE_TORCH else torch.tensor([[0.0, 1, 0, 0], [1, 0, 1, 1]])     # {fruit}, {bg, leaf, wood}
HC = {"steps": 200, "lr": 0.05, "lambda_token": 1.0, "lambda_render": 0.0, "lambda_prior": 0.0,
      "lambda_reg": 1e-4, "eval_every": 10, "patience": 5, "prior_batch": 64}


@unittest.skipUnless(HAVE_TORCH, "needs torch")
class TokenLossTests(unittest.TestCase):

    def test_partial_label_does_not_split_the_set(self):
        """A non_target label raises P(bg)+P(leaf)+P(wood) without changing their ratios."""
        logits = torch.tensor([[0.3, 1.0, -0.2, 0.5]], requires_grad=True)
        q = torch.tensor([[0.0, 1.0]])
        loss = SH.token_loss(logits, q, torch.ones(1), M)
        loss.backward()
        g = logits.grad[0].numpy()
        p = torch.softmax(logits.detach(), 1)[0].numpy()
        # d(-log sum_{c in s} P_c)/dl_k = P_k - P_k/P_s [k in s]: for k in s it is P_k (1 - 1/P_s),
        # i.e. proportional to P_k -> a gradient step rescales the members together
        ratio = g[[0, 2, 3]] / p[[0, 2, 3]]
        np.testing.assert_allclose(ratio, ratio[0], rtol=1e-5)
        self.assertGreater(g[1], 0)                            # the target logit goes down
        expected = -np.log(p[[0, 2, 3]].sum())
        self.assertAlmostEqual(float(loss), expected, places=6)

    def test_soft_labels_and_zero_weight(self):
        logits = torch.zeros(2, 4)
        q = torch.tensor([[0.5, 0.5], [1.0, 0.0]])
        w = torch.tensor([1.0, 0.0])
        loss = SH.token_loss(logits, q, w, M)
        self.assertAlmostEqual(float(loss), 0.5 * -np.log(0.25) + 0.5 * -np.log(0.75), places=6)

    def test_balance_and_blocks(self):
        w = SH.balance_weights(np.array([0, 0, 0, 1, -1]), 2, 10.0)
        np.testing.assert_allclose(w, [4 / 6, 4 / 6, 4 / 6, 2.0, 0.0])
        w2 = SH.balance_weights(np.array([0] * 99 + [1]), 2, 3.0)
        self.assertAlmostEqual(w2[-1], 3.0)                    # bounded
        bid, val = SH.spatial_blocks(8, 8, 4, 4)
        self.assertEqual(sorted(np.unique(bid)), list(range(16)))
        self.assertEqual(int(val.sum()), 4 * 4)                # blocks 0, 4, 8, 12 of 2x2 pixels
        _, none = SH.spatial_blocks(8, 8, 4, 0)
        self.assertFalse(none.any())

    def test_kl_prior_zero_at_prior(self):
        P = torch.tensor([[0.7, 0.1, 0.1, 0.1]])
        self.assertAlmostEqual(float(SH.kl_prior(P, torch.log(P))), 0.0, places=6)

    def test_token_fit_learns_a_separable_rule_and_starts_at_the_prior(self):
        """Synthetic: fruit tokens along e0, rest along e1; uniform prior. The head starts at zero."""
        g = torch.Generator().manual_seed(0)
        T, D = 200, 8
        y = (torch.rand(T, generator=g) < 0.5).long()
        axis = torch.nn.functional.one_hot(1 - y, D).float()        # fruit (y = 1) along e0, rest along e1
        f = torch.nn.functional.normalize(axis + torch.randn(T, D, generator=g) * 0.1, dim=1)
        q = torch.stack([y.float(), 1.0 - y.float()], 1)          # set 0 = {fruit}, set 1 = non_target
        val = torch.arange(T) % 4 == 0
        data = {"tok_feat": f, "tok_prior": torch.zeros(T, 4), "tok_q": q,
                "tok_w": (~val).float(), "tok_w_val": val.float(), "M": M}
        res = SH.train_semantic_head(data, HC, seed=0, log=lambda *_: None)
        h0 = res["history"][0]
        self.assertAlmostEqual(h0["val_token"], float(SH.token_loss(torch.zeros(T, 4), q, val.float(), M)), places=6)
        self.assertLess(res["best"]["val"], 0.5 * h0["val_token"])
        self.assertEqual(res["trainable_parameters"], 4 * D + 4)
        logits = SH.apply_head(f.numpy(), np.zeros((T, 4)), res["W"], res["b"])
        p = torch.softmax(torch.from_numpy(logits), 1).numpy()
        acc = ((p[:, 1] > 0.5) == (y.numpy() == 1)).mean()
        self.assertGreater(acc, 0.95)


@unittest.skipUnless(HAVE_FEATURES, "needs CUDA and the rebuilt rasterizer with rasterize_gaussian_features")
class RenderLossTests(unittest.TestCase):

    def _scene(self):
        from fruit3dgspp.features.lifting import default_pipe
        # two overlapping layers on the axis + one Gaussian far outside the frustum
        gs = _gaussians(torch.tensor([[0.0, 0.0, 2.0], [0.05, 0.0, 4.0], [40.0, 0.0, 2.0]], device="cuda"),
                        torch.tensor([[0.6], [0.8], [0.9]], device="cuda"),
                        torch.full((3, 3), 0.3, device="cuda"),
                        torch.tensor([[1.0, 0, 0, 0]] * 3, device="cuda"))
        return _camera(21, 21), gs, default_pipe()

    def test_class_mass_is_the_weight_sum(self):
        cam, gs, pipe = self._scene()
        P = torch.tensor([[0.1, 0.7, 0.1, 0.1], [0.4, 0.2, 0.3, 0.1], [0.25] * 4], device="cuda")
        known = torch.tensor([1.0, 0.0, 1.0], device="cuda")
        S, K, A = SH.render_class_mass(cam, gs, pipe, P, known)
        beta = _beta_maps(cam, gs)
        torch.testing.assert_close(S, torch.einsum("nhw,nc->chw", beta, P * known[:, None]), rtol=1e-5, atol=1e-6)
        torch.testing.assert_close(K, torch.einsum("nhw,n->hw", beta, known), rtol=1e-5, atol=1e-6)
        torch.testing.assert_close(A, beta.sum(0), rtol=1e-5, atol=1e-6)

    def test_gradient_matches_finite_differences_and_geometry_is_frozen(self):
        cam, gs, pipe = self._scene()
        xyz0 = gs.get_xyz.clone()
        known = torch.ones(3, device="cuda")
        logits = torch.tensor([[0.2, 0.5, -0.1, 0.0], [0.3, -0.4, 0.2, 0.1], [0.0, 0.0, 0.0, 0.0]],
                              device="cuda", dtype=torch.float64)
        set_idx = torch.zeros(21, 21, device="cuda", dtype=torch.long)       # every pixel labelled {fruit}
        set_idx[:, :10] = 1
        weight = torch.ones(21, 21, device="cuda")

        def f(lg):
            S, K, _ = SH.render_class_mass(cam, gs, pipe, torch.softmax(lg, 1).float(), known)
            w = weight * (K > 0.5)                                       # eligibility from K only
            return SH.render_loss(S, K, set_idx, M.cuda(), w)

        x = logits.clone().requires_grad_(True)
        loss = f(x)
        loss.backward()
        g = x.grad.detach().cpu().numpy()
        eps = 1e-3
        num = np.zeros_like(g)
        for a in range(2):
            for c in range(4):
                d = torch.zeros_like(logits)
                d[a, c] = eps
                num[a, c] = (float(f(logits + d)) - float(f(logits - d))) / (2 * eps)
        np.testing.assert_allclose(g[:2], num[:2], rtol=2e-2, atol=2e-4)
        np.testing.assert_array_equal(g[2], 0.0)                     # off-image Gaussian: no gradient
        self.assertTrue(torch.equal(gs.get_xyz, xyz0))
        self.assertIsNone(getattr(gs.get_xyz, "grad", None))


if __name__ == "__main__":
    unittest.main()
