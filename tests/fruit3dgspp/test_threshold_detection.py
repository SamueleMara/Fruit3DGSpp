"""Hierarchical threshold detection (reasoning.threshold_detection) on SYNTHETIC similarity arrays.

Every score below is a hand-written fixture that exercises one rule of the detector; none is a measurement.
"""

import unittest

import numpy as np

from fruit3dgspp.reasoning import semantic_classes as SC
from fruit3dgspp.reasoning import threshold_detection as TD

TAU = 0.01
THR = {"target_fruit": 0.99, "leaf": 0.9, "wood": 0.9}


def run(S4, S_fg, valid=None, n_views=None, fg=0.5, bg=0.5, thr=THR):
    n = len(S4)
    return TD.detect(np.asarray(S4, float), np.asarray(S_fg, float), TAU, fg, bg, thr,
                     np.ones(n, bool) if valid is None else valid, np.full(n, 5) if n_views is None else n_views, 2)


class ThresholdDetectionTests(unittest.TestCase):
    def test_foreground_then_fruit_by_threshold_not_argmax(self):
        # columns: background, fruit, leaf, wood (cosine units)
        S4 = [[0.10, 0.20, 0.13, 0.10],    # foreground, fruit beats leaf by 0.07 -> detected fruit
              [0.10, 0.20, 0.19, 0.10],    # foreground, fruit is the argmax by only 0.01 -> NOT detected
              [0.30, 0.25, 0.10, 0.10],    # background wins the foreground test -> background
              [0.10, 0.12, 0.16, 0.10]]    # foreground, leaf beats fruit + wood by >= margin(0.9) -> leaf
        S_fg = [0.20, 0.20, 0.10, 0.20]
        r = run(S4, S_fg)
        self.assertEqual(r["class"].tolist(), [SC.CLASS_IDS["target_fruit"], SC.UNKNOWN, SC.CLASS_IDS["background"],
                                               SC.CLASS_IDS["leaf"]])
        self.assertEqual(int(r["status"][1]), TD.STATUS_NOT_DETECTED)
        # the argmax of the written probabilities agrees with every detection
        for i in (0, 2, 3):
            self.assertEqual(int(np.argmax(r["P"][i])), int(r["class"][i]))
        np.testing.assert_allclose(np.nansum(r["P"], axis=1), 1.0)

    def test_undecided_foreground_band(self):
        # c_fg = sigmoid(0.005 / 0.01) = 0.62: foreground at 0.5, undecided with both thresholds at 0.8
        r = run([[0.10, 0.20, 0.10, 0.10]], [0.105], fg=0.8, bg=0.8)
        self.assertEqual(int(r["class"][0]), SC.UNKNOWN)
        self.assertEqual(int(r["status"][0]), TD.STATUS_UNDECIDED_FOREGROUND)
        self.assertEqual(int(run([[0.10, 0.20, 0.10, 0.10]], [0.105])["class"][0]), SC.CLASS_IDS["target_fruit"])

    def test_invalid_and_low_support_rows_stay_unknown(self):
        S4 = [[np.nan] * 4, [0.10, 0.20, 0.10, 0.10]]
        r = run(S4, [np.nan, 0.2], valid=np.array([False, True]), n_views=np.array([5, 1]))
        self.assertEqual(r["class"].tolist(), [SC.UNKNOWN, SC.UNKNOWN])
        self.assertEqual(r["status"].tolist(), [1, 2])

    def test_one_vs_rest_is_exclusive_and_matches_margin(self):
        rng = np.random.default_rng(0)
        S = rng.normal(0.15, 0.03, size=(2000, 3))
        c = TD.one_vs_rest_confidence(S, TAU)
        self.assertTrue(((c >= 0.5).sum(axis=1) <= 1).all())
        # confidence threshold t <-> similarity margin tau * logit(t) against the log-sum-exp of the rest
        m = TD.margin_of(0.99, TAU)
        rest = TAU * np.logaddexp(S[:, 1] / TAU, S[:, 2] / TAU)
        np.testing.assert_array_equal(c[:, 0] >= 0.99, S[:, 0] - rest >= m - 1e-12)

    def test_thresholds_below_half_are_refused(self):
        with self.assertRaises(ValueError):
            TD.check_thresholds(0.5, 0.5, {"target_fruit": 0.4, "leaf": 0.9, "wood": 0.9})
        with self.assertRaises(ValueError):
            TD.check_thresholds(0.5, 0.5, {"target_fruit": 0.9, "leaf": 0.9})

    def test_foreground_prompts_filled_per_species(self):
        self.assertEqual(TD.fill_foreground_prompts(["{fruit} tree", "tree"], "lemon,peach"),
                         ["lemon tree", "peach tree", "tree"])
        sf = {"prompts": {"target_fruit": ["{fruit}"], "leaf": ["leaf"], "wood": ["bark"], "background": ["sky"]},
              "background_subclasses": [], "fruit_type": "apple", "decision": "threshold",
              "detection": {"foreground_prompts": ["{fruit} tree", "leaf"]}}
        self.assertEqual(TD.scoring_prompts(sf), ["sky", "apple", "leaf", "bark", "apple tree"])
        sf["decision"] = "argmax"
        self.assertEqual(TD.scoring_prompts(sf), ["sky", "apple", "leaf", "bark"])


if __name__ == "__main__":
    unittest.main()
