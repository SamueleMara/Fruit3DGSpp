"""Evaluation metrics (Section 14) on SYNTHETIC label arrays with hand-checked values."""
import json
import os
import shutil
import tempfile
import unittest

import numpy as np

import _setup  # noqa: F401
from fruit3dgspp import evaluation as E


class EvaluationTests(unittest.TestCase):

    def test_semantic(self):
        gt = np.array([1, 1, 0, 0, -1])
        fg = np.array([True, False, True, False, True])
        known = np.array([True, True, True, False, True])
        m = E.semantic_metrics(fg, known, gt)
        self.assertEqual((m["tp"], m["fp"], m["fn"]), (1, 1, 1))
        self.assertAlmostEqual(m["iou"], 1 / 3)
        self.assertAlmostEqual(m["unknown_fraction_of_labelled"], 0.25)

    def test_instances_matching_merge_split_count(self):
        gt = np.array([0, 0, 0, 0, 1, 1, 1, 1, 2, 2, -1, -1])
        # pred 0 = GT 0 exactly; pred 1 covers all of GT1 + GT2 (a merge); GT element 3 unassigned
        pred = np.array([0, 0, 0, -1, 1, 1, 1, 1, 1, 1, -1, -1])
        m = E.instance_metrics(pred, gt)
        self.assertEqual((m["tp"], m["fp"], m["fn"]), (2, 0, 1))      # pred1 vs GT1: IoU 4/6 >= 0.5
        self.assertEqual(m["merges"], 1)
        self.assertEqual(m["splits"], 0)
        self.assertEqual(m["count_abs_error"], 1)
        self.assertAlmostEqual(m["noise_fraction_of_gt_instance_elements"], 0.1)
        self.assertAlmostEqual(m["sq"], (3 / 4 + 4 / 6) / 2)
        split = E.instance_metrics(np.array([0, 0, 1, 1]), np.array([0, 0, 0, 0]))
        self.assertEqual(split["splits"], 1)

    def test_ap_perfect_and_empty(self):
        gt = np.array([0, 0, 1, 1])
        self.assertAlmostEqual(E.instance_metrics(gt.copy(), gt)["ap"], 1.0)
        self.assertAlmostEqual(E.instance_metrics(np.full(4, -1), gt)["ap"], 0.0)

    def test_localization_and_units(self):
        m = E.localization_metrics([[0, 0, 0], [1, 0, 0]], [[0, 0, 0.01], [5, 0, 0]], (0.02, 1.0), metric=False)
        self.assertEqual(m["units"], "reconstruction units (NOT metric)")
        self.assertEqual(m["at_tolerance"]["0.02"]["tp"], 1)

    def test_boundary_f_and_coverage_accuracy(self):
        a = np.zeros((20, 20), bool)
        a[5:15, 5:15] = True
        self.assertAlmostEqual(E.boundary_f_score(a, a)["f"], 1.0)
        b = np.roll(a, 5, axis=1)
        self.assertLess(E.boundary_f_score(a, b, 1)["f"], 0.8)
        ca = E.coverage_accuracy([0.9, 0.8, 0.1, 0.05], [True, True, False, False], (0.5, 1.0))
        self.assertEqual(ca, {"0.5": 1.0, "1.0": 0.5})

    def test_gt_requires_provenance(self):
        d = tempfile.mkdtemp()
        try:
            with self.assertRaises(ValueError):
                E.load_gt(d)
            with open(os.path.join(d, "provenance.json"), "w") as f:
                json.dump({"source": "synthetic", "evaluation_only": True}, f)
            self.assertEqual(E.load_gt(d)["provenance"]["source"], "synthetic")
        finally:
            shutil.rmtree(d)


if __name__ == "__main__":
    unittest.main()
