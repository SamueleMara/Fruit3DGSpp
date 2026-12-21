"""Sparse patch contributions A[q, i] vs a dense beta-map reference (spec M2 / test 2).

SYNTHETIC Gaussians in front of an identity camera. Small residue periods force
every resolution path (period levels and the one-hot fallback).
"""
import unittest

import numpy as np

import _setup  # noqa: F401
from fruit3dgspp.features.grid import make_grid_transform, pixel_token_index
from test_lifting import HAVE_FEATURES, _beta_maps, _camera, _random_gaussians


def dense_reference(cam, gs, grid, pixel_weight=None):
    """A_ref [T, N] = sum_p a(p) beta_i(p) [token(p) = q] from explicit beta maps."""
    H, W = cam.image_height, cam.image_width
    beta = _beta_maps(cam, gs).reshape(gs.get_xyz.shape[0], -1).cpu().numpy().astype(np.float64)
    tok = pixel_token_index(grid, H, W).reshape(-1)
    a = (tok >= 0).astype(np.float64)
    if pixel_weight is not None:
        a = a * pixel_weight.reshape(-1)
    T = grid.grid_h * grid.grid_w
    A = np.zeros((T, beta.shape[0]))
    ok = tok >= 0
    np.add.at(A, tok[ok], (beta[:, ok] * a[ok]).T)
    return A


@unittest.skipUnless(HAVE_FEATURES, "needs CUDA and the rebuilt rasterizer")
class PatchContributionTests(unittest.TestCase):

    def _check(self, periods, fit="stretch", patch=4, pixel_weight=None, H=48, W=64):
        from fruit3dgspp.features.lifting import default_pipe
        from fruit3dgspp.features.patch_contributions import view_patch_contributions
        cam = _camera(H, W)
        gs = _random_gaussians(60, seed=3)
        grid = make_grid_transform(H, W, patch, fit=fit)
        A_ref = dense_reference(cam, gs, grid, pixel_weight)
        c = view_patch_contributions(cam, gs, default_pipe(), grid, pixel_weight=pixel_weight, periods=periods)
        A = np.zeros_like(A_ref)
        np.add.at(A, (c["token"], c["gaussian"]), c["value"])
        np.testing.assert_allclose(A, A_ref, rtol=1e-4, atol=1e-6 * A_ref.max())
        np.testing.assert_allclose(c["b"], A_ref.sum(1), rtol=1e-4, atol=1e-6 * A_ref.max())
        self.assertEqual(len(set(zip(c["token"].tolist(), c["gaussian"].tolist()))), c["token"].size)  # no dups
        return c

    def test_exact_with_every_resolution_path(self):
        c = self._check(periods=(16,), H=96, W=128)
        used = [p["gaussians"] for p in c["stats"]["periods"]]
        self.assertTrue(used[0] > 0 and c["stats"]["one_hot_gaussians"] > 0, c["stats"])

    def test_exact_default_periods_pad_fit_and_pixel_weight(self):
        w = np.random.default_rng(0).uniform(0, 2, (48, 64)).astype(np.float32)
        self._check(periods=(8, 16, 32), fit="pad", patch=5, pixel_weight=w)

    def test_view_sums_equal_renderer_lift(self):
        from fruit3dgspp.contracts import FeatureMap
        from fruit3dgspp.features.grid import token_validity
        from fruit3dgspp.features.lifting import default_pipe, lift_view
        from fruit3dgspp.features.patch_contributions import check_against_lift, view_patch_contributions
        cam = _camera(48, 64)
        gs = _random_gaussians(60, seed=5)
        grid = make_grid_transform(48, 64, 8, fit="stretch")
        F = np.random.default_rng(1).normal(size=(grid.grid_h, grid.grid_w, 6)).astype(np.float32)
        F /= np.linalg.norm(F, axis=-1, keepdims=True)
        fmap = FeatureMap("synthetic.png", F, token_validity(grid), grid, "s")
        ids, S, Z, _ = lift_view(cam, gs, default_pipe(), fmap, 4)
        c = view_patch_contributions(cam, gs, default_pipe(), grid)
        chk = check_against_lift(c, F, ids, S, Z)
        self.assertEqual((chk["only_in_A"], chk["only_in_lift"]), (0, 0))
        self.assertLess(chk["max_rel_Z"], 1e-4)
        self.assertGreater(chk["min_cos_S"], 1 - 1e-5)

    def test_observation_records_reproduce_direct_lift(self):
        """Two views; with min_view_support 0 every observation is retained and
        sum_k m_ik v_ik reproduces the direct lift exactly (cosine 1)."""
        import shutil
        import tempfile
        import types
        from fruit3dgspp.config import load_config
        from fruit3dgspp.contracts import FeatureMap
        from fruit3dgspp.features.grid import token_validity
        from fruit3dgspp.features.lifting import lift_scene
        from fruit3dgspp.features.observations import Observations, observe_space
        from fruit3dgspp.io import write_feature_map, write_lifted_field
        tmp = tempfile.mkdtemp()
        try:
            gs = _random_gaussians(80, seed=11)
            cams = []
            rng = np.random.default_rng(2)
            grid = make_grid_transform(48, 64, 8, fit="stretch")
            for k in range(2):
                c = _camera(48, 64)
                cams.append(types.SimpleNamespace(**dict(vars(c), image_name="v{}.png".format(k))))
                F = rng.normal(size=(grid.grid_h, grid.grid_w, 5)).astype(np.float32)
                F /= np.linalg.norm(F, axis=-1, keepdims=True)
                write_feature_map(tmp, FeatureMap("v{}.png".format(k), F, token_validity(grid), grid, "s"),
                                  "sha", {}, "float32")
            cfg = load_config(None, ["lifting.min_view_support=0.0", "lifting.channel_chunk=2"])
            fld = lift_scene(cams, gs, tmp, "s", cfg, "g", "c", log=lambda m: None)
            write_lifted_field(tmp, fld)
            summ = observe_space(cams, gs, tmp, "s", cfg, "g", "c", log=lambda m: None, verify_views=2)
            self.assertGreater(summ["aggregate_vs_direct_lift"]["min_cos"], 1 - 1e-5)
            for chk in summ["lift_checks"]:
                self.assertLess(chk["max_rel_Z"], 1e-4)
            obs = Observations(tmp, "s", "g", "c")
            self.assertEqual(obs.count().sum(), summ["retained_observations"])
            i = int(np.argmax(obs.count()))
            v, r = obs.of(i)
            f = obs.features(v, r)
            np.testing.assert_allclose(np.linalg.norm(f, axis=1), 1.0, atol=1e-3)
            m, resp = obs.scalars(v, r)
            self.assertTrue(np.all(m > 0) and np.all((resp > 0) & (resp <= 1 + 1e-6)))
            with self.assertRaises(ValueError):
                Observations(tmp, "s", "other_geometry", "c")
        finally:
            shutil.rmtree(tmp)


class ViewRecordsChunkingTests(unittest.TestCase):

    def test_gaussian_blocks_equal_one_block(self):
        """view_records with tiny GPU row blocks equals one block (synthetic contributions, CPU tensors)."""
        from fruit3dgspp.features.observations import view_records
        rng = np.random.default_rng(2)
        T, D, M = 30, 16, 4000
        contrib = {"token": rng.integers(0, T, M), "gaussian": rng.integers(0, 700, M) * 3,
                   "value": rng.random(M).astype(np.float32), "b": rng.random(T) + 0.5}
        tok = rng.normal(size=(5, 6, D)).astype(np.float32)
        a = view_records(contrib, tok, 0.3, device="cpu")
        b = view_records(contrib, tok, 0.3, device="cpu", gpu_rows_bytes=4 * D * 3 * 17)   # 17 Gaussians / block
        self.assertGreater(len(a["gaussian"]), 100)
        for k in ("gaussian", "mass", "resp", "all_ids", "all_mass"):
            np.testing.assert_array_equal(a[k], b[k], k)
        np.testing.assert_allclose(b["features"], a["features"], rtol=1e-5, atol=1e-6)
        np.testing.assert_allclose(b["norm"], a["norm"], rtol=1e-5)


class WeightedRowSumTests(unittest.TestCase):

    def test_chunked_equals_one_shot_value_and_gradient(self):
        try:
            import torch
        except ImportError:
            self.skipTest("needs torch")
        from fruit3dgspp.features.patch_contributions import weighted_row_sum
        g = torch.Generator().manual_seed(0)
        rows = torch.randn(40, 7, generator=g, dtype=torch.float64, requires_grad=True)
        out_idx = torch.randint(0, 9, (500,), generator=g)
        row_idx = torch.randint(0, 40, (500,), generator=g)
        w = torch.rand(500, generator=g, dtype=torch.float64)
        ref = torch.zeros(9, 7, dtype=torch.float64).index_add(0, out_idx, w[:, None] * rows[row_idx])
        got = weighted_row_sum(9, out_idx, w, rows, row_idx, chunk_bytes=4 * 7 * 13)   # 13-entry chunks
        torch.testing.assert_close(got, ref)
        (gr,) = torch.autograd.grad((ref ** 2).sum(), rows)
        (gg,) = torch.autograd.grad((got ** 2).sum(), rows)
        torch.testing.assert_close(gg, gr)


if __name__ == "__main__":
    unittest.main()
