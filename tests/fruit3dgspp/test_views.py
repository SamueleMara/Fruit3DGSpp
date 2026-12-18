"""Held-out view split (fruit3dgspp.views), its wiring into the stages, and view pooling.

SYNTHETIC inputs only: camera stand-ins with an image_name, hand-written
per-view metric records.
"""
import re
import types
import unittest

import _setup  # noqa: F401
from fruit3dgspp import pipeline as P
from fruit3dgspp.config import load_config
from fruit3dgspp.evaluation import pool_view_metrics
from fruit3dgspp.views import heldout_names, split_cameras

NAMES = ["rgb_{:03d}.png".format(i) for i in (0, 1, 2, 3, 4, 5, 6, 8, 9, 10, 11, 12, 13, 14)]


def cams(names):
    """Camera stand-ins (only image_name is read by the split)."""
    return [types.SimpleNamespace(image_name=n) for n in names]


class HeldoutRuleTests(unittest.TestCase):

    def test_rule_on_sorted_names_independent_of_input_order(self):
        rule = {"holdout": [], "holdout_every": 4, "holdout_offset": 2}
        self.assertEqual(heldout_names(NAMES, rule), ["rgb_002.png", "rgb_006.png", "rgb_011.png"])
        self.assertEqual(heldout_names(list(reversed(NAMES)), rule), heldout_names(NAMES, rule))

    def test_explicit_union_rule_and_errors(self):
        self.assertEqual(heldout_names(NAMES, {"holdout": ["rgb_013.png"], "holdout_every": 0}), ["rgb_013.png"])
        both = heldout_names(NAMES, {"holdout": ["rgb_013.png"], "holdout_every": 7, "holdout_offset": 0})
        self.assertEqual(both, ["rgb_000.png", "rgb_008.png", "rgb_013.png"])   # sorted index 7 = rgb_008
        self.assertEqual(heldout_names(NAMES, {"holdout": [], "holdout_every": 0}), [])
        with self.assertRaises(ValueError):
            heldout_names(NAMES, {"holdout": ["rgb_007.png"]})                 # not registered
        with self.assertRaises(ValueError):
            heldout_names(NAMES, {"holdout": [], "holdout_every": 1, "holdout_offset": 0})  # nothing left
        with self.assertRaises(ValueError):
            heldout_names(NAMES, {"holdout": [], "holdout_every": 3, "holdout_offset": 3})

    def test_split_keeps_order_and_partitions(self):
        feat, held, info = split_cameras(cams(NAMES), {"holdout": [], "holdout_every": 4, "holdout_offset": 2})
        self.assertEqual(sorted([c.image_name for c in feat] + [c.image_name for c in held]), sorted(NAMES))
        self.assertFalse({c.image_name for c in feat} & set(info["heldout"]))
        self.assertEqual([c.image_name for c in feat], [n for n in NAMES if n not in info["heldout"]])
        self.assertEqual((info["n_feature_views"], info["n_heldout_views"]), (11, 3))

    def test_config_validation(self):
        cfg = load_config(None, ["views.holdout_every=4", "views.holdout_offset=2"])
        self.assertEqual(cfg["views"]["holdout_every"], 4)
        for bad in (["views.holdout_every=-1"], ["views.holdout_every=3", "views.holdout_offset=3"],
                    ["views.holdout=[3]"]):
            with self.assertRaises(ValueError):
                load_config(None, bad)


class LoadGeometrySplitTests(unittest.TestCase):
    """_load_geometry returns the requested split; the camera hash follows the list."""

    def setUp(self):
        import fruit3dgspp.reconstruction as R
        self.R = R
        self.saved = {k: getattr(R, k) for k in ("load_frozen_scene", "scene_cameras", "cameras_hash", "geometry_hash")}
        all_cams = cams(NAMES)
        R.load_frozen_scene = lambda d, g, it, res: ("scene", "gaussians", all_cams)
        R.scene_cameras = lambda scene: all_cams
        R.cameras_hash = lambda cs: "|".join(c.image_name for c in cs)
        R.geometry_hash = lambda g: "g"

    def tearDown(self):
        for k, v in self.saved.items():
            setattr(self.R, k, v)

    def test_feature_split_excludes_heldout_and_records_it(self):
        cfg = load_config(None, ["views.holdout_every=4", "views.holdout_offset=2"])
        entry = {}
        _, _, feat, _, ch = P._load_geometry("D", "G", cfg, entry=entry)
        held = entry["views"]["heldout"]
        self.assertEqual(held, ["rgb_002.png", "rgb_006.png", "rgb_011.png"])
        self.assertFalse({c.image_name for c in feat} & set(held))
        _, _, allc, _, ch_all = P._load_geometry("D", "G", cfg, split="all")
        self.assertNotEqual(ch, ch_all)                 # held-out outputs can never pass a full-view hash check
        _, _, hc, _, _ = P._load_geometry("D", "G", cfg, split="heldout")
        self.assertEqual([c.image_name for c in hc], held)

    def test_no_holdout_is_backward_compatible(self):
        cfg = load_config(None)
        _, _, feat, _, ch = P._load_geometry("D", "G", cfg)
        _, _, allc, _, ch_all = P._load_geometry("D", "G", cfg, split="all")
        self.assertEqual(ch, ch_all)
        self.assertEqual(len(feat), len(NAMES))

    def test_every_stage_loads_cameras_through_the_split(self):
        """No stage may bypass _load_geometry (which applies the hold-out)."""
        src = open(P.__file__).read()
        self.assertEqual(re.findall(r"load_frozen_scene\(", src), ["load_frozen_scene("])   # only inside _load_geometry
        self.assertNotIn("getTrainCameras", src)


class PoolViewMetricsTests(unittest.TestCase):

    def test_pooled_counts_not_mean_of_ratios(self):
        def sem(tp, fp, fn):
            return {"tp": tp, "fp": fp, "fn": fn}

        def ins(tp, fp, fn, pq, merges=0, splits=0):
            return {"tp": tp, "fp": fp, "fn": fn, "pq": pq, "pred_instances": tp + fp, "gt_instances": tp + fn,
                    "merges": merges, "splits": splits}
        views = [{"split": "lifted", "semantic_2d_raw": sem(90, 10, 0), "instances_2d": ins(1, 1, 0, 0.4, splits=1)},
                 {"split": "heldout", "semantic_2d_raw": sem(10, 0, 90), "instances_2d": ins(0, 0, 2, 0.0, merges=1)}]
        a = pool_view_metrics(views)
        self.assertAlmostEqual(a["semantic_2d_raw"]["iou_pooled"], 100 / 200)
        self.assertAlmostEqual(a["semantic_2d_raw"]["precision_pooled"], 100 / 110)
        self.assertNotIn("semantic_2d_refined", a)
        i = a["instances_2d"]
        self.assertEqual((i["tp"], i["fp"], i["fn"], i["merges"], i["splits"]), (1, 1, 2, 1, 1))
        self.assertEqual((i["pred_detections_2d_pooled"], i["reference_detections_2d_pooled"]), (2, 3))
        self.assertAlmostEqual(i["f1_pooled"], 2 * 0.5 * (1 / 3) / (0.5 + 1 / 3))
        self.assertAlmostEqual(i["pq_mean_over_views"], 0.2)
        held = pool_view_metrics([v for v in views if v["split"] == "heldout"])
        self.assertAlmostEqual(held["semantic_2d_raw"]["recall_pooled"], 0.1)


if __name__ == "__main__":
    unittest.main()
