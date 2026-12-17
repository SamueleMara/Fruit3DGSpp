"""Lifting (spec tests 3, 4): CPU reference and the exact renderer-transpose lift.

All scenes are SYNTHETIC fixtures (hand-placed or random Gaussians in front of
an identity camera); they check algebra, not dataset results. GPU tests run
only with CUDA and the rebuilt rasterizer (rasterize_gaussian_features).
"""
import math
import types
import unittest

import numpy as np

import _setup  # noqa: F401
from fruit3dgspp.contracts import FeatureMap
from fruit3dgspp.features.grid import make_grid_transform, pixel_token_index, token_validity
from fruit3dgspp.features.lifting import FieldAccumulator, lift_reference_cpu

try:
    import torch
    import torch.nn.functional as F
    CUDA = torch.cuda.is_available()
    HAVE_FEATURES = CUDA and hasattr(__import__("diff_gaussian_rasterization")._C, "rasterize_gaussian_features")
except Exception:  # noqa: BLE001 - any import problem just skips the GPU tests
    HAVE_FEATURES = False

TAN = math.tan(math.radians(30))


class CpuReferenceTests(unittest.TestCase):

    def test_repeated_ids_invalid_pixels_and_zero_support(self):
        ids = np.array([[0, 0, -1], [1, 0, 2], [2, -1, -1]])
        w = np.array([[0.2, 0.3, 9.0], [0.5, 0.1, 0.4], [0.7, 9.0, 9.0]])
        F_ = np.array([[1.0, 0.0], [0.0, 1.0], [5.0, 5.0]])
        valid = np.array([True, True, False])
        S, Z = lift_reference_cpu(ids, w, F_, valid, 4)
        np.testing.assert_allclose(Z, [0.2 + 0.3 + 0.1, 0.5, 0.4, 0.0])
        np.testing.assert_allclose(S[0], [0.5, 0.1])
        np.testing.assert_allclose(S[2], [0.0, 0.4])        # pixel 2 is invalid: no contribution
        np.testing.assert_allclose(S[3], [0.0, 0.0])        # never observed

    def test_accumulator_counts_views_and_marks_unsupported_invalid(self):
        acc = FieldAccumulator(3, 2, min_view_support=0.1, view_balanced=True)
        acc.add_view(np.array([0, 1]), np.array([[1.0, 0.0], [0.05, 0.0]]), np.array([1.0, 0.05]))
        acc.add_view(np.array([0]), np.array([[0.0, 2.0]]), np.array([2.0]))
        f = acc.finalize("s", "g", "c", min_support=0.5, min_views=1)
        np.testing.assert_array_equal(f.n_views, [2, 0, 0])
        np.testing.assert_array_equal(f.valid, [True, False, False])
        np.testing.assert_allclose(f.features[0], np.array([1.0, 2.0]) / math.sqrt(5), rtol=1e-6)
        np.testing.assert_array_equal(f.features[1], 0)     # invalid -> zero row AND valid=False
        # view-balanced: mean of per-view unit vectors (1,0) and (0,1)
        np.testing.assert_allclose(f.view_balanced[0], [1 / math.sqrt(2)] * 2, rtol=1e-6)
        # dispersion = 1 - |S|/Z = 1 - sqrt(5)/3
        self.assertAlmostEqual(float(f.dispersion[0]), 1 - math.sqrt(5) / 3, places=6)


def _camera(H, W):
    zn, zf = 0.01, 100.0
    view = torch.eye(4, device="cuda")
    proj = torch.zeros(4, 4, device="cuda")
    proj[0, 0] = proj[1, 1] = 1 / TAN
    proj[3, 2] = 1.0
    proj[2, 2] = zf / (zf - zn)
    proj[2, 3] = -(zf * zn) / (zf - zn)
    full = view.unsqueeze(0).bmm(proj.T.unsqueeze(0)).squeeze(0)
    fov = 2 * math.atan(TAN)
    return types.SimpleNamespace(image_height=H, image_width=W, FoVx=fov, FoVy=fov, world_view_transform=view,
                                 full_proj_transform=full, camera_center=torch.zeros(3, device="cuda"),
                                 image_name="synthetic.png")


def _gaussians(means, opac, scales, rots):
    return types.SimpleNamespace(get_xyz=means, get_opacity=opac, get_scaling=scales, get_rotation=rots,
                                 active_sh_degree=0)


def _random_gaussians(n, seed):
    g = torch.Generator(device="cpu").manual_seed(seed)
    means = torch.cat([(torch.rand(n, 2, generator=g) - 0.5) * 2.0, 2.0 + torch.rand(n, 1, generator=g) * 3.0], 1)
    return _gaussians(means.cuda(), (torch.rand(n, 1, generator=g) * 0.7 + 0.1).cuda(),
                      (torch.rand(n, 3, generator=g) * 0.08 + 0.02).cuda(),
                      F.normalize(torch.randn(n, 4, generator=g), dim=1).cuda())


def _beta_maps(cam, gs):
    """[N, H, W] compositing weights, rendered with one-hot features (reference)."""
    from gaussian_renderer import render_feature_field
    from fruit3dgspp.features.lifting import default_pipe
    N = gs.get_xyz.shape[0]
    eye = torch.eye(N, device="cuda")
    return render_feature_field(cam, gs, default_pipe(), eye, detach_geometry=True)["render"]


@unittest.skipUnless(HAVE_FEATURES, "needs CUDA and the rebuilt rasterizer with rasterize_gaussian_features")
class RendererTransposeTests(unittest.TestCase):

    def test_two_occluding_gaussians_weights_are_final_contributions(self):
        """Centre pixel: front weight = alpha1, back = (1 - alpha1) * alpha2 (no
        second transmittance factor)."""
        H = W = 33
        cam = _camera(H, W)
        o1, o2 = 0.6, 0.5
        gs = _gaussians(torch.tensor([[0.0, 0.0, 2.0], [0.0, 0.0, 4.0]], device="cuda"),
                        torch.tensor([[o1], [o2]], device="cuda"),
                        torch.full((2, 3), 0.3, device="cuda"),
                        torch.tensor([[1.0, 0, 0, 0]] * 2, device="cuda"))
        beta = _beta_maps(cam, gs)
        c = H // 2
        # the centre pixel is ~0.5 px from the projected centre: alpha within 1e-3 of the opacity
        self.assertAlmostEqual(float(beta[0, c, c]), o1, delta=2e-3)
        self.assertAlmostEqual(float(beta[1, c, c]), (1 - o1) * o2, delta=2e-3)
        # transpose with G = 1 at the centre pixel returns exactly those weights
        from fruit3dgspp.features.lifting import default_pipe, transpose_render
        G = torch.zeros(1, H, W, device="cuda")
        G[0, c, c] = 1.0
        z = transpose_render(cam, gs, default_pipe(), G)[:, 0]
        torch.testing.assert_close(z, beta[:, c, c], rtol=1e-5, atol=1e-7)

    def test_transpose_equals_weighted_sum_over_all_pixels(self):
        from fruit3dgspp.features.lifting import default_pipe, transpose_render
        H, W = 40, 52
        cam = _camera(H, W)
        gs = _random_gaussians(25, seed=3)
        beta = _beta_maps(cam, gs)                           # [N, H, W]
        G = torch.randn(4, H, W, device="cuda", generator=torch.Generator(device="cuda").manual_seed(1))
        expected = torch.einsum("nhw,chw->nc", beta, G)
        got = transpose_render(cam, gs, default_pipe(), G)
        torch.testing.assert_close(got, expected, rtol=1e-4, atol=1e-5)

    def test_lift_view_matches_cpu_reference_and_chunking(self):
        from fruit3dgspp.features.lifting import default_pipe, lift_view
        H, W = 48, 64
        cam = _camera(H, W)
        gs = _random_gaussians(30, seed=7)
        beta = _beta_maps(cam, gs).cpu().numpy()            # [N, H, W]
        grid = make_grid_transform(H, W, 16, fit="pad")     # 3 x 4 tokens, exact
        rng = np.random.default_rng(0)
        feats = rng.normal(size=(grid.grid_h, grid.grid_w, 10)).astype(np.float32)
        feats /= np.linalg.norm(feats, axis=-1, keepdims=True)
        valid = token_validity(grid).copy()
        valid[0, 0] = False                                  # one invalid token
        fmap = FeatureMap("synthetic.png", feats, valid, grid, "test_space")
        # CPU reference: every Gaussian is a contributor of every pixel with weight beta
        tok = pixel_token_index(grid, H, W).reshape(-1)
        ok = (tok >= 0) & valid.reshape(-1)[np.maximum(tok, 0)]
        N = beta.shape[0]
        ids = np.tile(np.arange(N), (H * W, 1))
        w = beta.reshape(N, -1).T
        S_ref, Z_ref = lift_reference_cpu(ids, w, feats.reshape(-1, 10)[np.maximum(tok, 0)], ok, N)
        for chunk in (3, 64):
            got_ids, S, Z, _ = lift_view(cam, gs, default_pipe(), fmap, channel_chunk=chunk)
            S_full, Z_full = np.zeros_like(S_ref), np.zeros_like(Z_ref)
            S_full[got_ids], Z_full[got_ids] = S, Z
            np.testing.assert_allclose(Z_full, Z_ref, rtol=1e-4, atol=1e-5)
            np.testing.assert_allclose(S_full, S_ref, rtol=1e-4, atol=1e-5)
            self.assertTrue(set(got_ids.tolist()) == set(np.nonzero(Z_ref > 0)[0].tolist()))


if __name__ == "__main__":
    unittest.main()
