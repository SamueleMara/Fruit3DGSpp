"""Depth conventions (spec test 2), tiled extraction (B2) and PCA compression (test 6).

SYNTHETIC inputs only: analytic depth images, a context-free toy "encoder"
(patch means) and random feature fields.
"""
import json
import os
import shutil
import tempfile
import unittest

import numpy as np

import _setup  # noqa: F401
from fruit3dgspp.contracts import BlockedError
from fruit3dgspp.depth import depth_for_render, load_manifest, metric_depth, ray_to_z, write_trainer_dataset
from fruit3dgspp.features.compression import (compression_quality, decode, encode, fit_pca, latent_cosine,
                                              latent_pair_cosine)
from fruit3dgspp.features.field_access import FieldView
from fruit3dgspp.features.tiling import compare_to_coarse, encode_tiled, taper_weights, tile_layout, tile_starts


class DepthTests(unittest.TestCase):

    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.H, self.W = 30, 40
        self.K = {"fx": 50.0, "fy": 50.0, "cx": 20.0, "cy": 15.0, "width": self.W, "height": self.H}
        # fronto-parallel plane at Z = 2 m, stored as ray distance in mm (uint16 png)
        u = (np.arange(self.W) + 0.5 - 20.0) / 50.0
        v = (np.arange(self.H) + 0.5 - 15.0) / 50.0
        ray_m = 2.0 * np.sqrt(1 + u[None] ** 2 + v[:, None] ** 2)
        raw = np.round(ray_m * 1000).astype(np.uint16)
        raw[0, 0] = 0                                       # invalid
        import cv2
        os.makedirs(os.path.join(self.tmp, "depth"))
        cv2.imwrite(os.path.join(self.tmp, "depth", "a.png"), raw)
        self.man = {"schema": "fruit3dgspp.depth/1", "units": "mm", "depth_type": "ray", "registration": "rgb",
                    "intrinsics": self.K, "invalid_values": [0], "scene_units_per_meter": 0.5,
                    "images": {"a.jpg": {"path": "depth/a.png"}, "b.jpg": {"available": False}}}
        self.path = os.path.join(self.tmp, "manifest.json")
        self.write(self.man)

    def tearDown(self):
        shutil.rmtree(self.tmp)

    def write(self, man):
        with open(self.path, "w") as f:
            json.dump(man, f)

    def test_ray_to_z_and_units_and_invalid(self):
        m = load_manifest(self.path)
        z, valid = metric_depth(m, "a.jpg")
        self.assertFalse(valid[0, 0])
        self.assertTrue(np.isnan(z[0, 0]))
        np.testing.assert_allclose(z[valid], 2.0, atol=1e-3)        # mm rounding
        self.assertIsNone(metric_depth(m, "b.jpg"))                  # unavailable, not zeros
        self.assertIsNone(metric_depth(m, "c.jpg"))                  # no entry
        np.testing.assert_allclose(ray_to_z(np.full((2, 2), 5.0), 1e9, 1e9, 1, 1), 5.0)

    def test_render_resampling_scene_units(self):
        m = load_manifest(self.path)
        d, valid = depth_for_render(m, "a.jpg", 15, 20, 300, 400)
        self.assertEqual(d.shape, (15, 20))
        np.testing.assert_allclose(d[valid], 1.0, atol=1e-3)         # 2 m * 0.5 scene units / m
        with self.assertRaises(ValueError):
            depth_for_render(m, "a.jpg", 15, 20, 300, 300)            # aspect mismatch

    def test_never_guessed(self):
        bad = dict(self.man)
        del bad["units"]
        self.write(bad)
        with self.assertRaises(ValueError):
            load_manifest(self.path)
        bad = dict(self.man, scene_units_per_meter=None)
        self.write(bad)
        with self.assertRaises(BlockedError):
            load_manifest(self.path)
        bad = dict(self.man, registration="depth_camera")
        self.write(bad)
        with self.assertRaises(ValueError):
            load_manifest(self.path)

    def test_trainer_dataset_round_trip(self):
        import cv2
        ds = os.path.join(self.tmp, "ds")
        os.makedirs(os.path.join(ds, "sparse", "0"))
        os.makedirs(os.path.join(ds, "images"))
        open(os.path.join(ds, "sparse", "0", "cameras.txt"), "w").close()
        out = os.path.join(self.tmp, "rgbd")
        summary = write_trainer_dataset(load_manifest(self.path), ds, out)
        self.assertEqual(summary["images_with_depth"], 1)
        with open(os.path.join(out, "sparse", "0", "depth_params.json")) as f:
            params = json.load(f)
        self.assertTrue(params["a"]["valid_from_nonzero"])
        q = cv2.imread(os.path.join(out, "depths", "a.png"), -1).astype(np.float32)
        inv = q / float(2 ** 16) * params["a"]["scale"] + params["a"]["offset"]   # trainer convention
        self.assertEqual(inv[0, 0], 0.0)                                           # invalid stays 0
        np.testing.assert_allclose(inv[1:, 1:], 1.0, atol=2e-3)                   # 1 / (2 m * 0.5)
        self.assertFalse(os.path.exists(os.path.join(ds, "sparse", "0", "depth_params.json")))  # source untouched


class TilingTests(unittest.TestCase):

    def test_layout_covers_and_tapers_inside_only(self):
        self.assertEqual(tile_starts(10, 4, 1), [0, 3, 6])
        self.assertEqual(tile_starts(3, 4, 1), [0])
        boxes = tile_layout(10, 13, 4, 1)
        cover = np.zeros((10, 13), int)
        for r0, c0, r1, c1 in boxes:
            cover[r0:r1, c0:c1] += 1
        self.assertTrue((cover >= 1).all())
        w = taper_weights((0, 0, 4, 4), 10, 13, 2)
        self.assertEqual(w[0, 0], 1.0)                      # image border: not tapered
        self.assertLess(w[3, 3], 1.0)                       # internal edge: tapered
        self.assertTrue((w > 0).all())

    def test_context_free_encoder_tiles_equal_full_frame(self):
        rng = np.random.default_rng(0)
        p = 4
        x = rng.normal(size=(1, 3, 10 * p, 13 * p))

        def enc(crop):                                      # token = mean colour of its patch (no context)
            gh, gw = crop.shape[2] // p, crop.shape[3] // p
            t = crop[0].reshape(3, gh, p, gw, p).mean(axis=(2, 4)).transpose(1, 2, 0)
            return [t]
        full = enc(x)[0]
        full = full / np.linalg.norm(full, axis=-1, keepdims=True)
        maps, info = encode_tiled(enc, x, p, 10, 13, 4, 2)
        self.assertGreater(info["tiles"], 1)
        np.testing.assert_allclose(maps[0], full, atol=1e-6)

    def test_compare_to_coarse(self):
        rng = np.random.default_rng(1)
        coarse = rng.normal(size=(3, 4, 5))
        fine = np.repeat(np.repeat(coarse, 2, axis=0), 2, axis=1)
        r = compare_to_coarse(fine, np.ones((6, 8), bool), coarse, np.ones((3, 4), bool))
        self.assertEqual(r["ratio"], 2)
        self.assertAlmostEqual(r["mean_cos"], 1.0, places=6)


class ScaleTests(unittest.TestCase):

    def test_scale_grids_space_ids_and_token_step(self):
        from fruit3dgspp.config import load_config
        from fruit3dgspp.features.encoders import make_input_grid, scale_space_id, space_scale
        cfg = load_config(None)
        g1 = make_input_grid((720, 1280), 16, cfg, 1)
        g4 = make_input_grid((720, 1280), 16, cfg, 4)
        self.assertEqual((g1.grid_h, g1.grid_w), (45, 80))
        self.assertEqual((g4.grid_h, g4.grid_w), (180, 320))           # 4x the global sampling
        self.assertAlmostEqual(g4.orig_w / g4.grid_w, 4.0)             # 4 original px per token step
        self.assertEqual(scale_space_id("v", 1), "v")
        self.assertEqual(space_scale(scale_space_id("v", 4)), ("v", 4))
        for bad in ([2], [1, 1], [1, 0]):
            with self.assertRaises(ValueError):
                load_config(None, ["features.scales={}".format(bad)])

    def test_backbone_language_space_is_the_visual_space(self):
        """dino.txt backbone patch tokens are the raw DINOv3 tokens: one space, every scale."""
        from fruit3dgspp.features.encoders import VISUAL_SPACE_ID, language_space_id, scale_space_id
        for s in (1, 2, 4):
            self.assertEqual(language_space_id("backbone", s), scale_space_id(VISUAL_SPACE_ID, s))
            self.assertNotEqual(language_space_id("head", s), scale_space_id(VISUAL_SPACE_ID, s))


class CompressionTests(unittest.TestCase):

    def setUp(self):
        rng = np.random.default_rng(0)
        F = rng.normal(size=(500, 16)) + 2.0 * rng.normal(size=(1, 16))     # non-zero mean
        self.F = (F / np.linalg.norm(F, axis=1, keepdims=True)).astype(np.float32)
        self.valid = np.ones(500, bool)
        self.valid[:10] = False
        self.T = rng.normal(size=(3, 16))
        self.T /= np.linalg.norm(self.T, axis=1, keepdims=True)

    def test_latent_cosines_equal_explicit_decode(self):
        m = fit_pca(self.F, self.valid, 6, "s", seed=0)
        Z = encode(m, self.F, self.valid)
        G = decode(m, Z[10:]).astype(np.float64)
        explicit = (G @ self.T.T) / (np.linalg.norm(G, axis=1, keepdims=True) * np.linalg.norm(self.T, axis=1))
        np.testing.assert_allclose(latent_cosine(m, Z[10:], self.T), explicit, atol=1e-5)
        Gi, Gj = G[:100], G[100:200]
        expl = np.einsum("nd,nd->n", Gi, Gj) / (np.linalg.norm(Gi, axis=1) * np.linalg.norm(Gj, axis=1))
        np.testing.assert_allclose(latent_pair_cosine(m, Z[10:110], Z[110:210]), expl, atol=1e-5)

    def test_full_dimension_is_lossless_and_provenance_recorded(self):
        m = fit_pca(self.F, self.valid, 16, "s", max_samples=300, seed=3)
        Z = encode(m, self.F, self.valid)
        q = compression_quality(m, self.F, self.valid, Z)
        self.assertGreater(q["mean_cos_reconstruction"], 0.9999)
        self.assertEqual(m.provenance["fit_rows"], 300)
        np.testing.assert_allclose(m.basis.T @ m.basis, np.eye(16), atol=1e-5)
        with self.assertRaises(ValueError):
            fit_pca(self.F, self.valid, 17, "s")

    def test_field_view_pca_matches_decoded(self):
        m = fit_pca(self.F, self.valid, 6, "s", seed=0)
        Z = encode(m, self.F, self.valid)
        fv = FieldView("s", self.valid, None, None, None, {}, model=m, latents=Z)
        cos = fv.text_cos(self.T)
        self.assertTrue(np.isnan(cos[:10]).all())
        rows = fv.rows(np.arange(10, 20)).astype(np.float64)
        np.testing.assert_allclose(cos[10:20], rows @ self.T.T, atol=1e-5)
        full = FieldView("s", self.valid, None, None, None, {}, features=self.F)
        np.testing.assert_allclose(full.edge_cos(np.array([10]), np.array([11])),
                                   [float(self.F[10].astype(np.float64) @ self.F[11])], atol=1e-6)


if __name__ == "__main__":
    unittest.main()
