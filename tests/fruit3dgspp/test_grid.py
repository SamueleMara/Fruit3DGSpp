"""Image <-> feature-grid transforms (spec test 2, 5). SYNTHETIC sizes only."""
import unittest

import numpy as np

import _setup  # noqa: F401
from fruit3dgspp.features.grid import (footprint_counts, make_grid_transform, pixel_token_index,
                                       token_validity)
from fruit3dgspp.features.lifting import lift_reference_cpu


class GridTransformTests(unittest.TestCase):

    def test_stretch_covers_image_without_padding(self):
        g = make_grid_transform(720, 1280, 16)            # 45 x 80 tokens, exact multiple
        self.assertEqual((g.grid_h, g.grid_w, g.resized_h, g.resized_w), (45, 80, 720, 1280))
        g = make_grid_transform(1000, 1500, 16)           # non-multiple: stretched to 1008 x 1504
        self.assertEqual((g.grid_h, g.grid_w), (63, 94))
        self.assertAlmostEqual(g.scale_y, 1008 / 1000.0)
        self.assertTrue(token_validity(g).all())

    def test_pad_marks_padding_tokens_invalid(self):
        g = make_grid_transform(1000, 1500, 16, fit="pad")  # 1000 = 62.5 tokens -> 63 rows
        self.assertEqual((g.pad_bottom, g.pad_right), (8, 4))
        v = token_validity(g)
        # last row centre at 62*16+8 = 1000 -> outside 1000 rows: invalid
        self.assertFalse(v[-1].any())
        self.assertTrue(v[:-1].all())

    def test_pixel_centres_map_to_containing_token_non_square(self):
        g = make_grid_transform(32, 48, 16)              # 2 x 3 tokens, native resolution
        idx = pixel_token_index(g, 32, 48)
        self.assertEqual(idx[0, 0], 0)
        self.assertEqual(idx[15, 15], 0)
        self.assertEqual(idx[15, 16], 1)                 # patch boundary at x = 16
        self.assertEqual(idx[16, 47], 5)
        # every token footprint is exactly 16 x 16 pixels
        np.testing.assert_array_equal(footprint_counts(idx, 6), 256)

    def test_render_at_other_resolution_uses_pixel_centres(self):
        g = make_grid_transform(32, 48, 16)
        idx = pixel_token_index(g, 4, 6)                 # 8x downscaled render
        # render pixel (0, 0) centre -> original (4, 4) -> token 0; (0, 2) -> x = 20 -> token 1
        self.assertEqual(idx[0, 0], 0)
        self.assertEqual(idx[0, 2], 1)
        np.testing.assert_array_equal(footprint_counts(idx, 6), 4)

    def test_mostly_padding_tokens_and_their_pixels_are_invalid(self):
        g = make_grid_transform(20, 20, 16, fit="pad")   # 2 x 2 tokens over a 32 x 32 input
        v = token_validity(g)
        # token centres at 8 and 24: only token (0, 0) has its centre on the image
        np.testing.assert_array_equal(v, [[True, False], [False, False]])
        idx = pixel_token_index(g, 20, 20)
        # real pixels on a mostly-padding token get no feature (invalid), never a padded one
        expected = np.full((20, 20), -1)
        expected[:16, :16] = 0
        np.testing.assert_array_equal(idx, expected)


class PatchAreaPoolingTests(unittest.TestCase):

    def test_pixel_lift_equals_token_pooling(self):
        """Lifting per pixel with the token feature == associating each token
        once with the summed weights of its footprint (no repeated-token
        inflation of the independent-view count)."""
        rng = np.random.default_rng(0)
        g = make_grid_transform(32, 48, 16)
        idx = pixel_token_index(g, 32, 48).reshape(-1)
        tokens = rng.normal(size=(6, 5))
        P, N, K = idx.size, 7, 3
        ids = rng.integers(-1, N, size=(P, K))
        w = rng.random((P, K))
        S, Z = lift_reference_cpu(ids, w, tokens[idx], np.ones(P, bool), N)
        # token pooling: per (token, gaussian) weight sums, then one association
        W_tok = np.zeros((6, N))
        for k in range(K):
            ok = ids[:, k] >= 0
            np.add.at(W_tok, (idx[ok], ids[ok, k]), w[ok, k])
        np.testing.assert_allclose(S, W_tok.T @ tokens, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(Z, W_tok.sum(0), rtol=1e-12)


if __name__ == "__main__":
    unittest.main()
