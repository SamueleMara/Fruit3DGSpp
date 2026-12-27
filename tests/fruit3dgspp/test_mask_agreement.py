"""Tests of the renderer-free parts of fruit3dgspp.mask_agreement on SYNTHETIC fixtures (hand-made, not real data)."""

import os
import shutil
import tempfile
import unittest

import numpy as np

from fruit3dgspp import mask_agreement as MA


class SelectAndPoolTests(unittest.TestCase):
    def test_select_views(self):
        names = ["v{:02d}.png".format(i) for i in range(10)]
        self.assertEqual(MA.select_views(names, 4, 1), ["v01.png", "v05.png", "v09.png"])
        self.assertEqual(MA.select_views(names, 4, 1, exclude=["v05.png"]), ["v01.png", "v09.png"])
        self.assertEqual(MA.select_views(names, explicit=["v03.png"]), ["v03.png"])
        with self.assertRaises(ValueError):
            MA.select_views(names, explicit=["nope.png"])

    def test_rates_and_pool(self):
        self.assertEqual(MA.rates(0, 0, 0)["iou"], None)
        a = {"semantic": MA.rates(3, 1, 0), "instances": {"tp": 1, "fp": 1, "fn": 0, "pred_instances": 2,
                                                          "gt_instances": 1, "merges": 0, "splits": 0}}
        b = {"semantic": MA.rates(1, 0, 3), "instances": {"tp": 0, "fp": 0, "fn": 2, "pred_instances": 0,
                                                          "gt_instances": 2, "merges": None, "splits": 1}}
        p = MA.pool([a, b])
        self.assertEqual((p["semantic"]["tp"], p["semantic"]["fp"], p["semantic"]["fn"]), (4, 1, 3))
        self.assertAlmostEqual(p["semantic"]["iou"], 4 / 8.0)
        self.assertAlmostEqual(p["instances"]["precision"], 0.5)
        self.assertAlmostEqual(p["instances"]["recall"], 1 / 3.0)
        self.assertAlmostEqual(p["instances"]["f1"], 2 * 1 / 5.0)
        self.assertEqual(p["instances"]["splits"], 1)


class ReferenceInstanceTests(unittest.TestCase):
    def setUp(self):
        self.d = tempfile.mkdtemp()

    def tearDown(self):
        shutil.rmtree(self.d)

    def test_smaller_instance_wins_overlap(self):
        from PIL import Image
        big = np.zeros((6, 6), np.uint8)
        big[0:4, 0:4] = 255
        small = np.zeros((6, 6), np.uint8)
        small[2:5, 2:5] = 255
        Image.fromarray(big).save(os.path.join(self.d, "img_instance_1.png"))
        Image.fromarray(small).save(os.path.join(self.d, "img_instance_7.png"))
        Image.fromarray(small).save(os.path.join(self.d, "other_instance_1.png"))
        lab = MA.reference_instances(self.d, "img", (6, 6))
        self.assertEqual(lab[0, 0], 1)
        self.assertEqual(lab[3, 3], 7)             # overlap -> the smaller instance
        self.assertEqual(lab[5, 5], -1)
        self.assertEqual(sorted(np.unique(lab).tolist()), [-1, 1, 7])


if __name__ == "__main__":
    unittest.main()
