"""GPU stages on SYNTHETIC Gaussians in front of an identity camera (spec tests 3, 7 and H).

* Stage D: the transpose gradient equals autograd through the differentiable
  feature render; the loss decreases; geometry / camera tensors are unchanged;
  invalid (unsupported) Gaussians receive no update and stay finite.
* robust second pass and best-observing-view bookkeeping of the lift.
* rendered scalar / label maps.
* legacy Camera: measured-depth validity mask only with "valid_from_nonzero".
"""
import copy
import unittest

import numpy as np

import _setup  # noqa: F401
from fruit3dgspp.config import load_config
from fruit3dgspp.contracts import FeatureMap
from fruit3dgspp.features.grid import make_grid_transform, token_validity
from test_lifting import HAVE_FEATURES, _camera, _random_gaussians

if HAVE_FEATURES:
    import torch


def _fixture(seed=7, D=6, H=48, W=64, n=40):
    cam = _camera(H, W)
    gs = _random_gaussians(n, seed=seed)
    grid = make_grid_transform(H, W, 16, fit="pad")
    rng = np.random.default_rng(seed)
    feats = rng.normal(size=(grid.grid_h, grid.grid_w, D)).astype(np.float32)
    feats /= np.linalg.norm(feats, axis=-1, keepdims=True)
    fmap = FeatureMap("synthetic.png", feats, token_validity(grid), grid, "test_space")
    return cam, gs, fmap


@unittest.skipUnless(HAVE_FEATURES, "needs CUDA and the rebuilt rasterizer")
class OptimizeTests(unittest.TestCase):

    def test_transpose_gradient_equals_autograd(self):
        from gaussian_renderer import render_feature_field
        from fruit3dgspp.features.lifting import default_pipe
        from fruit3dgspp.features.optimize import _token_setup, token_loss, view_loss_and_grad
        cam, gs, fmap = _fixture(n=600)          # dense enough that tokens reach the coverage threshold
        N, D = gs.get_xyz.shape[0], fmap.features.shape[-1]
        f = torch.nn.functional.normalize(torch.randn(N, D, generator=torch.Generator().manual_seed(0)), dim=1)
        loss, g, st = view_loss_and_grad(cam, gs, default_pipe(), f, fmap, 0.3, channel_chunk=4)
        self.assertGreater(st["supervised_tokens"], 0)
        # autograd reference through the differentiable render
        fx = f.cuda().clone().requires_grad_(True)
        tok, footprint, F = _token_setup(cam, fmap)
        out = render_feature_field(cam, gs, default_pipe(), fx, detach_geometry=True)["render"].reshape(D, -1)
        A = render_feature_field(cam, gs, default_pipe(), torch.ones((N, 1), device="cuda"),
                                 detach_geometry=True)["render"].reshape(-1)
        use = tok >= 0
        Nt = torch.zeros((F.shape[0], D), device="cuda").index_add(0, tok[use], out[:, use].t())
        Zt = torch.zeros(F.shape[0], device="cuda").index_add(0, tok[use], A[use])
        ref_loss, _, _ = token_loss(Nt, Zt, F, footprint, 0.3)
        ref_loss.backward()
        self.assertAlmostEqual(loss, float(ref_loss.item()), places=5)
        torch.testing.assert_close(g, fx.grad, rtol=1e-3, atol=1e-6)

    def test_loss_decreases_geometry_unchanged_invalid_untouched(self):
        from fruit3dgspp.contracts import GaussianFeatureField
        from fruit3dgspp.features.optimize import optimize_field
        cam, gs, fmap = _fixture(n=600)
        N, D = gs.get_xyz.shape[0], fmap.features.shape[-1]
        rng = np.random.default_rng(1)
        f0 = rng.normal(size=(N, D)).astype(np.float32)
        f0 /= np.linalg.norm(f0, axis=1, keepdims=True)
        valid = np.ones(N, bool)
        valid[:3] = False
        f0[~valid] = 0
        fld = GaussianFeatureField(f0, np.ones(N, np.float32), np.ones(N, np.int32), np.zeros(N, np.float32), valid,
                                   "test_space", "g", "c")
        before = {k: getattr(gs, k).clone() for k in ("get_xyz", "get_opacity", "get_scaling", "get_rotation")}
        cam_before = cam.full_proj_transform.clone()
        cfg = load_config(None, ["optimize.epochs=40", "optimize.lr=0.05", "optimize.val_every=0",
                                 "optimize.min_coverage=0.3", "lifting.channel_chunk=4"])
        out, hist = optimize_field([cam], gs, fld, lambda name: fmap, cfg, log=lambda m: None)
        losses = [e["train_loss"] for e in hist["epochs"][1:]]
        self.assertLess(losses[-1], 0.5 * losses[0])
        for k, v in before.items():
            self.assertTrue(torch.equal(getattr(gs, k), v), k)
        self.assertTrue(torch.equal(cam.full_proj_transform, cam_before))
        self.assertTrue(np.all(out.features[~valid] == 0) and np.all(np.isfinite(out.features)))
        np.testing.assert_allclose(np.linalg.norm(out.features[valid], axis=1), 1.0, atol=1e-5)
        self.assertTrue(out.meta["optimized"])

    def test_validation_split_selects_best_epoch(self):
        from fruit3dgspp.features.optimize import split_views
        tr, va = split_views(list(range(10)), 5)
        self.assertEqual(va, [4, 9])
        self.assertEqual(len(tr), 8)
        self.assertEqual(split_views([1, 2], 0), ([1, 2], []))


@unittest.skipUnless(HAVE_FEATURES, "needs CUDA and the rebuilt rasterizer")
class LiftExtrasTests(unittest.TestCase):

    def test_robust_weights_and_best_view(self):
        from fruit3dgspp.features.lifting import FieldAccumulator, _robust_view_weights
        acc = FieldAccumulator(2, 2, 0.0)
        acc.add_view(np.array([0, 1]), np.array([[1.0, 0], [0, 1.0]]), np.array([1.0, 3.0]), view_index=0)
        acc.add_view(np.array([0]), np.array([[2.0, 0]]), np.array([2.0]), view_index=1)
        f = acc.finalize("s", "g", "c", 0.1, 1)
        np.testing.assert_array_equal(f.best_view, [1, 0])
        w, c = _robust_view_weights(np.array([0, 1]), np.array([[1.0, 0], [-1.0, 0]]),
                                    np.array([[1.0, 0], [1.0, 0]]), np.array([True, True]), 1.0, 0.0)
        np.testing.assert_allclose(w, [1.0, 0.0])            # a disagreeing view is dropped

    def test_pixel_weight_scales_support(self):
        from fruit3dgspp.features.lifting import default_pipe, lift_view
        cam, gs, fmap = _fixture()
        ids, S, Z, _ = lift_view(cam, gs, default_pipe(), fmap, 4)
        ids2, S2, Z2, _ = lift_view(cam, gs, default_pipe(), fmap, 4,
                                    pixel_weight=np.full((48, 64), 0.5, np.float32))
        np.testing.assert_array_equal(ids, ids2)
        np.testing.assert_allclose(Z2, 0.5 * Z, rtol=1e-5)
        with self.assertRaises(ValueError):
            lift_view(cam, gs, default_pipe(), fmap, 4, pixel_weight=np.full((48, 64), -1.0, np.float32))

    def test_render_helpers(self):
        from fruit3dgspp.features.lifting import default_pipe
        from fruit3dgspp.visualization import render_label_map, render_scalar
        cam, gs, _ = _fixture()
        N = gs.get_xyz.shape[0]
        V, kc, uc = render_scalar(cam, gs, default_pipe(), np.full(N, 0.7), np.ones(N, bool))
        np.testing.assert_allclose(V[np.isfinite(V)], 0.7, atol=1e-5)
        self.assertTrue(np.allclose(uc, 0))
        lab = render_label_map(cam, gs, default_pipe(), np.zeros(N, dtype=np.int64), min_weight=0.5)
        self.assertTrue(set(np.unique(lab)) <= {-1, 0})
        np.testing.assert_array_equal(lab == 0, kc >= 0.5)


@unittest.skipUnless(HAVE_FEATURES, "needs CUDA")
class CameraDepthMaskTests(unittest.TestCase):

    def _cam(self, params):
        from PIL import Image
        from scene.cameras import Camera
        inv = np.full((8, 10), 0.5, np.float32)
        inv[0, :] = 0.0
        img = Image.fromarray(np.zeros((8, 10, 3), np.uint8))
        return Camera((10, 8), 0, np.eye(3), np.zeros(3), 1.0, 1.0, params, img, inv, "a.png", 0, data_device="cpu")

    def test_mask_only_with_flag(self):
        base = {"scale": 1.0, "offset": 0.0, "med_scale": 1.0}
        legacy = self._cam(copy.deepcopy(base))
        self.assertTrue(bool((legacy.depth_mask == 1).all()))                 # unchanged behaviour
        measured = self._cam(dict(base, valid_from_nonzero=True))
        np.testing.assert_array_equal(measured.depth_mask[0].numpy()[0], 0)
        np.testing.assert_array_equal(measured.depth_mask[0].numpy()[1:], 1)


if __name__ == "__main__":
    unittest.main()
