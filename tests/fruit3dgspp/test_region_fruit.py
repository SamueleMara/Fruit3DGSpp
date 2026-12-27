"""Unit tests of reasoning.region_fruit on small SYNTHETIC arrays (hand-made fixtures, not real data)."""

import unittest

import numpy as np

from fruit3dgspp.features.mcm_regions import RegionMask
from fruit3dgspp.reasoning import region_fruit as RF


def _box(x0, y0, x1, y1):
    return RegionMask((x0, y0, x1, y1), np.ones((y1 - y0 + 1, x1 - x0 + 1), bool))


class RegionEvidenceTests(unittest.TestCase):
    def test_pixel_weighted_token_pooling(self):
        # 4x4 pixel image, 2x2 pixel tokens -> 2x2 token grid; region = left column of tokens (8 pixels)
        tok = np.array([[0, 0, 1, 1], [0, 0, 1, 1], [2, 2, 3, 3], [2, 2, 3, 3]])
        F = np.eye(4, dtype=np.float32)
        lp = np.log(np.array([[0.1, 0.7, 0.1, 0.1], [0.7, 0.1, 0.1, 0.1],
                              [0.1, 0.1, 0.7, 0.1], [0.25, 0.25, 0.25, 0.25]]))
        m = _box(0, 0, 1, 3)                       # tokens 0 and 2, 4 pixels each
        P, desc, n_px = RF.region_token_evidence([m], tok, F, lp)
        self.assertEqual(int(n_px[0]), 8)
        # equal pixel weights -> descriptor along e0 + e2, normalised
        np.testing.assert_allclose(desc[0], np.array([1, 0, 1, 0]) / np.sqrt(2), atol=1e-6)
        mean_lp = 0.5 * (lp[0] + lp[2])            # pixel-mean log-probabilities
        e = np.exp(mean_lp - mean_lp.max())
        np.testing.assert_allclose(P[0], e / e.sum(), atol=1e-12)

    def test_region_without_valid_token(self):
        tok = -np.ones((2, 2), np.int64)
        P, desc, n_px = RF.region_token_evidence([_box(0, 0, 1, 1)], tok, np.eye(2, dtype=np.float32),
                                                 np.zeros((2, 4)))
        self.assertTrue(np.all(np.isnan(P[0])))
        self.assertEqual(float(np.abs(desc[0]).sum()), 0.0)
        self.assertEqual(int(n_px[0]), 0)


class PseudoLabelTests(unittest.TestCase):
    def test_positive_negative_and_foreground_first(self):
        # classes: background, fruit, leaf, wood
        P = np.array([[0.05, 0.90, 0.03, 0.02],     # confident fruit -> positive
                      [0.10, 0.10, 0.70, 0.10],     # confident non-fruit foreground -> negative
                      [0.85, 0.05, 0.05, 0.05],     # background -> negative only without foreground_first
                      [0.10, 0.50, 0.30, 0.10],     # uncertain -> neither
                      [np.nan] * 4])                # unscored -> neither
        pos, neg = RF.pseudo_labels(P, 0.8, 0.2, foreground_first=False)
        self.assertEqual(pos.tolist(), [True, False, False, False, False])
        self.assertEqual(neg.tolist(), [False, True, True, False, False])
        pos, neg = RF.pseudo_labels(P, 0.8, 0.2, foreground_first=True)
        self.assertEqual(pos.tolist(), [True, False, False, False, False])
        self.assertEqual(neg.tolist(), [False, True, False, False, False])
        self.assertEqual(RF.foreground(P).tolist(), [True, True, False, True, False])


class LogisticTests(unittest.TestCase):
    def test_separable_data_and_gradient_convention(self):
        rs = np.random.RandomState(0)
        X = np.vstack([rs.normal(1.0, 0.3, (60, 3)), rs.normal(-1.0, 0.3, (20, 3))])
        y = np.r_[np.ones(60, bool), np.zeros(20, bool)]
        w, b, info = RF.fit_logistic(X, y, C=1.0)
        self.assertTrue(info["converged"])
        p = RF.predict_logistic(X, w, b)
        self.assertTrue(np.all(p[:60] > 0.5) and np.all(p[60:] < 0.5))
        try:
            from sklearn.linear_model import LogisticRegression
        except ImportError:
            return
        ref = LogisticRegression(C=1.0, class_weight="balanced", max_iter=5000, tol=1e-10).fit(X, y)
        np.testing.assert_allclose(w, ref.coef_[0], rtol=1e-3, atol=1e-4)
        self.assertAlmostEqual(b, float(ref.intercept_[0]), places=3)

    def test_needs_both_classes(self):
        with self.assertRaises(ValueError):
            RF.fit_logistic(np.zeros((3, 2)), np.ones(3, bool), C=1.0)


class PaintAndMergeTests(unittest.TestCase):
    def test_small_region_wins(self):
        big, small = _box(0, 0, 3, 3), _box(1, 1, 2, 2)
        lab = RF.paint_regions([small, big], np.array([1.0, 0.0]), 5, 5, fill=-1.0)
        self.assertEqual(lab[1, 1], 1.0)           # inside the small region
        self.assertEqual(lab[0, 0], 0.0)           # only the big region
        self.assertEqual(lab[4, 4], -1.0)          # no region

    def test_merge_fruit_probabilities(self):
        P = np.array([[0.2, 0.6, 0.15, 0.05], [0.1, 0.5, 0.4, 0.0], [0.0, 1.0, 0.0, 0.0], [np.nan] * 4])
        q = np.array([0.25, np.nan, 0.9, 0.5])
        cov = np.array([True, False, True, True])
        out = RF.merge_fruit_probabilities(P, q, cov)
        np.testing.assert_allclose(out[0], [0.75 * 0.5, 0.25, 0.75 * 0.375, 0.75 * 0.125])
        np.testing.assert_allclose(out[1], [0.2, 0.0, 0.8, 0.0])          # uncovered: fruit mass removed
        np.testing.assert_allclose(out[2], [0.1 / 3, 0.9, 0.1 / 3, 0.1 / 3])   # all-fruit source: uniform rest
        self.assertTrue(np.all(np.isnan(out[3])))
        np.testing.assert_allclose(np.nansum(out[:3], axis=1), 1.0)


class MCMRegionClassTests(unittest.TestCase):
    def test_2d_fruit_share_decides_the_target_class(self):
        from fruit3dgspp.features.mcm_regions import region_class
        mc = {"region_min_known": 0.35, "region_min_target": 0.5, "region_fruit_min_share": 0.5}

        def st(winner, f2=None):
            q = np.full(4, 0.1)
            q[winner] = 0.7
            d = {"winner": winner, "known_frac": 0.9, "q": q, "margin": 0.6}
            if f2 is not None:
                d["fruit_2d"] = f2
            return d
        self.assertEqual(region_class(st(2, 0.6), mc, 0.05), 1)       # 2D fruit beats a rendered leaf
        self.assertEqual(region_class(st(1, 0.2), mc, 0.05), -1)      # rendered fruit, 2D says not: no class
        self.assertEqual(region_class(st(2, 0.2), mc, 0.05), 2)       # non-fruit: the rendered rule
        self.assertEqual(region_class(st(1, float("nan")), mc, 0.05), 1)   # no 2D decision: rendered rule
        self.assertEqual(region_class(st(1), mc, 0.05), 1)            # baseline mode (no fruit_2d)


if __name__ == "__main__":
    unittest.main()
