"""Reference-view fruit / leaf / wood detection (reasoning.reference_detection) on SYNTHETIC arrays.

Every weight, feature and score below is a hand-written or seeded random fixture that exercises one rule of the
module; none is a measurement of a real scene.
"""

import unittest

import numpy as np

from fruit3dgspp.config import identity_section, load_config
from fruit3dgspp.reasoning import reference_detection as RD
from fruit3dgspp.reasoning import semantic_classes as SC
from fruit3dgspp.reasoning import threshold_detection as TD

FRUIT_ONLY, NON_TARGET = (SC.CLASS_IDS["target_fruit"],), (0, 2, 3)
BIN_SETS = [FRUIT_ONLY, NON_TARGET]


class ReferenceLabelTests(unittest.TestCase):
    def test_lifting_labels_visibility_and_folds(self):
        # rows: fruit, non-fruit, mixed, barely visible, on void pixels, invalid feature
        z = np.array([4.0, 4.0, 4.0, 0.2, 4.0, 4.0])
        zs = np.array([[3.9, 0.1], [0.1, 3.9], [2.0, 2.0], [0.2, 0.0], [0.0, 0.0], [4.0, 0.0]])
        zf = np.array([[4.0, 0.0], [1.0, 3.0], [2.0, 2.0], [0.2, 0.0], [4.0, 0.0], [0.0, 4.0]])
        valid = np.array([True, True, True, True, True, False])
        r = RD.reference_gaussian_labels(z, zs, zf, BIN_SETS, valid, 0.5, 0.9)
        self.assertEqual(r["visible"].tolist(), [True, True, True, False, True, False])
        self.assertEqual(r["label"].tolist(), [1, 0, -1, -1, -1, -1])
        self.assertEqual(r["fold"].tolist(), [0, 1, 0, -1, 0, -1])      # 2 / 4 = half -> the argmax fold
        with self.assertRaises(ValueError):
            RD.reference_gaussian_labels(z, zs, zf, BIN_SETS, valid, 0.5, 0.5)

    def test_share_threshold_keeps_the_top_share(self):
        s = np.arange(100, dtype=float)
        t = RD.share_threshold(s, 0.1)
        self.assertEqual(int((s >= t).sum()), 10)
        self.assertEqual(int((s >= RD.share_threshold(s, 1e-6)).sum()), 1)

    def test_nonfruit_labels_prefer_reference_singletons(self):
        sets = [FRUIT_ONLY, (SC.CLASS_IDS["wood"],), NON_TARGET]
        share = np.array([[0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [0.0, 0.0, 1.0], [1.0, 0.0, 0.0]])
        label = np.array([0, 0, 0, 1])
        fallback = np.array([SC.CLASS_IDS["leaf"], SC.CLASS_IDS["leaf"], SC.UNKNOWN, SC.CLASS_IDS["leaf"]])
        y = RD.nonfruit_training_labels(share, sets, label, fallback, 0.9)
        self.assertEqual(y.tolist(), [SC.CLASS_IDS["wood"], SC.CLASS_IDS["leaf"], -1, -1])

    def test_nonfruit_probabilities_map_fitted_classes(self):
        # binary fit of leaf (2) vs wood (3): one log-odds column of classes[1]
        P = RD.nonfruit_probabilities(np.array([[0.0], [10.0]]), np.array([2, 3]))
        np.testing.assert_allclose(P[0], [0.0, 0.5, 0.5])
        self.assertGreater(P[1, 2], 0.99)
        self.assertEqual(float(P[1, 0]), 0.0)                       # background never fitted -> never detected
        P3 = RD.nonfruit_probabilities(np.array([[np.nan, 0, 0]]), np.array([0, 2, 3]))
        self.assertTrue(np.isnan(P3).all())


class CrossValidationTests(unittest.TestCase):
    def test_cv_selects_the_true_fruit_share(self):
        # seeded synthetic features: 60 fruit rows around one direction, 540 non-fruit rows around another;
        # "rendering" is the identity (one pixel per row), so the pooled IoU is the row-level IoU
        rng = np.random.default_rng(0)
        D = 16
        a, b = np.eye(D)[0], np.eye(D)[1]
        X = np.concatenate([a + 0.3 * rng.standard_normal((60, D)), b + 0.3 * rng.standard_normal((540, D))])
        X /= np.linalg.norm(X, axis=1, keepdims=True)
        y = np.r_[np.ones(60, int), np.zeros(540, int)]
        fold = np.arange(600) % 4
        fg = np.ones(600, bool)

        def counts(cols, f):
            m = fold == f
            return np.array([[(c & m & (y == 1)).sum(), (c & m & (y == 0)).sum(), (~c & m & (y == 1)).sum()]
                             for c in cols.T])

        shares = [0.05, 0.1, 0.2, 0.4]
        r = RD.select_fruit_detector(X, y, fold, fg, [0.1, 1.0], shares, 4, counts, 10000, 0)
        self.assertEqual(r["share"], 0.1)                          # 60 / 600
        self.assertGreater(r["cv_iou"], 0.9)
        self.assertEqual(set(r["curves"]), {0.1, 1.0})
        with self.assertRaises(ValueError):
            RD.select_fruit_detector(X, np.zeros(600, int), fold, fg, [1.0], shares, 4, counts, 10000, 0)


class CombineTests(unittest.TestCase):
    def test_fruit_by_reference_threshold_rest_by_probability(self):
        bg, fr, lf, wd = (SC.CLASS_IDS[n] for n in ("background", "target_fruit", "leaf", "wood"))
        # step 1 (text): rows 0-3 foreground, row 4 background, row 5 undecided
        n = 6
        step1 = {"class": np.array([lf, SC.UNKNOWN, fr, lf, bg, SC.UNKNOWN], np.int8),
                 "status": np.array([0, TD.STATUS_NOT_DETECTED, 0, 0, 0, TD.STATUS_UNDECIDED_FOREGROUND], np.int8),
                 "margin": np.zeros(n), "P": np.full((n, 4), 0.25)}
        score = np.array([2.0, -1.0, -3.0, -1.0, 5.0, 5.0])
        pn = np.array([[0.0, 0.95, 0.05], [0.05, 0.05, 0.9], [0.4, 0.3, 0.3], [0.1, 0.8, 0.1],
                       [1.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
        r = RD.combine(step1, score, 0.5, pn, 0.9)
        self.assertEqual(r["class"].tolist(), [fr, wd, SC.UNKNOWN, SC.UNKNOWN, bg, SC.UNKNOWN])
        self.assertEqual(r["status"].tolist(), [0, 0, TD.STATUS_NOT_DETECTED, TD.STATUS_NOT_DETECTED, 0,
                                                TD.STATUS_UNDECIDED_FOREGROUND])
        # P_fruit >= 0.5 exactly on the fruit detections; rows sum to one; step-1 rows unchanged
        self.assertEqual((r["P"][:4, fr] >= 0.5).tolist(), [True, False, False, False])
        np.testing.assert_allclose(r["P"][:4].sum(axis=1), 1.0)
        np.testing.assert_allclose(r["P"][4:], 0.25)
        self.assertAlmostEqual(float(r["margin"][0]), 1.5)
        with self.assertRaises(ValueError):
            RD.combine(step1, score, 0.5, pn, 0.4)


class ConfigTests(unittest.TestCase):
    def test_defaults_keep_semantic_ids_and_reference_needs_no_head(self):
        c = load_config(None, [])
        self.assertNotIn("detection", identity_section(c, "semantic_field"))
        c = load_config(None, ["semantic_field.decision=threshold", "semantic_field.detection.fruit_source=reference"])
        self.assertEqual(c["semantic_field"]["detection"]["fruit_source"], "reference")
        with self.assertRaises(ValueError):
            load_config(None, ["semantic_field.decision=threshold", "semantic_field.detection.fruit_source=reference",
                               "semantic_field.reference.mode=registered_view", "semantic_field.head.mode=token"])
        with self.assertRaises(ValueError):
            load_config(None, ["semantic_field.decision=threshold", "semantic_field.reference.mode=registered_view"])
        # the reference detectors fit on the lifted field, so a finer token scale is allowed (prototypes: not)
        on4 = ["features.scales=[1,4]", "semantic_field.feature_scale=4",
               "semantic_field.reference.mode=registered_view", "semantic_field.reference.source=synthetic fixture"]
        load_config(None, on4 + ["semantic_field.decision=threshold",
                                 "semantic_field.detection.fruit_source=reference"])
        with self.assertRaises(ValueError):
            load_config(None, on4)
        with self.assertRaises(ValueError):
            load_config(None, ["semantic_field.decision=threshold", "semantic_field.detection.fruit_source=reference",
                               "semantic_field.detection.reference_fit.shares=[0.0]"])


if __name__ == "__main__":
    unittest.main()
