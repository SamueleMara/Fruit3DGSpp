"""Configuration files and tool planning (no execution, no model, no data)."""
import os
import sys
import types
import unittest

import _setup  # noqa: F401
from fruit3dgspp.config import load_config

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "tools"))
import run_ablations as RA  # noqa: E402

CFG = os.path.join(ROOT, "configs", "fruit3dgspp")


class ConfigFileTests(unittest.TestCase):

    def test_default_yaml_valid(self):
        cfg = load_config(os.path.join(CFG, "default.yaml"))
        self.assertEqual(cfg["lifting"]["contributor_mode"], "full")

    def test_contrastive_field_yaml_valid(self):
        cfg = load_config(os.path.join(CFG, "contrastive_field.yaml"))
        self.assertEqual(cfg["features"]["scales"], [1, 2, 4])
        self.assertEqual(cfg["instances"]["method"], "signed_fragment_merge")
        self.assertEqual(cfg["query"]["score_mode"], "margin_sigmoid")
        self.assertEqual(cfg["lifting"]["contributor_mode"], "full")

    def test_run_ablation_sh_overrides_are_valid(self):
        import re
        path = os.path.join(ROOT, "experiments", "fruit3dgspp", "run_ablation.sh")
        text = open(path).read()
        sets = re.findall(r'"([a-z_]+\.[a-z_]+=[^"$]+)"', text)
        self.assertGreater(len(sets), 10)
        self.assertFalse([x for x in sets if "topk" in x.lower() or "top_k" in x.lower()])
        for o in sets:
            load_config(os.path.join(CFG, "contrastive_field.yaml"), [o])   # raises on an invalid override

    def test_every_ablation_arm_is_a_valid_config(self):
        arms = RA.load_arms(os.path.join(CFG, "ablations.yaml"))
        self.assertFalse([n for n in arms if "topk" in n.lower() or "top_k" in n.lower()])
        for name, arm in arms.items():
            sets = arm["set"] + ["{}=x.npy".format(k) if k.endswith("labels") else "{}=m.json".format(k)
                                 for k in arm["needs"]]
            load_config(os.path.join(CFG, "default.yaml"), sets)        # raises on an invalid arm

    def test_plan_scopes_and_needs(self):
        arms = RA.load_arms(os.path.join(CFG, "ablations.yaml"))
        args = types.SimpleNamespace(config=os.path.join(CFG, "default.yaml"), set=[], dataset="D", geometry="M",
                                     out="R", prompt=["lemon"], negative_prompts=["leaf"], views=0,
                                     python_legacy="PYL", python_modern="PYM")
        p = RA.plan_arm("D_diffusion_spatial", arms["D_diffusion_spatial"], args, "q")
        self.assertEqual(p["run_dir"], "R")
        self.assertEqual([s[1][2] for s in p["steps"]], ["query", "instances"])
        p = RA.plan_arm("lift_view_balanced", arms["lift_view_balanced"], args, "q")
        self.assertEqual([s[0] for s in p["steps"]], ["link", "link", "cmd", "cmd", "cmd"])
        self.assertEqual(p["run_dir"], os.path.join("R", "ablations", "lift_view_balanced"))
        p = RA.plan_arm("tiled_extraction", arms["tiled_extraction"], args, "q")
        self.assertEqual(p["steps"][1][1][:3], ["PYM", RA.CLI, "extract"])
        with self.assertRaises(ValueError):
            RA.plan_arm("H_hybrid_legacy_instances", arms["H_hybrid_legacy_instances"], args, "q")


if __name__ == "__main__":
    unittest.main()


class ReferenceAnnotationTests(unittest.TestCase):
    """tools/build_reference_annotations.py on SYNTHETIC masks (written here)."""

    def test_layout_labels_overlap_and_provenance(self):
        import tempfile
        import numpy as np
        from PIL import Image
        import build_reference_annotations as BR
        from fruit3dgspp.evaluation import load_gt, read_label_png
        with tempfile.TemporaryDirectory() as tmp:
            md, idir, out = (os.path.join(tmp, d) for d in ("masks", "inst", "ref"))
            os.makedirs(md), os.makedirs(idir)
            sem = np.zeros((8, 8), np.uint8)
            sem[1:4, 1:4] = 255
            sem[5:7, 5:7] = 255
            Image.fromarray(sem).save(os.path.join(md, "v0.png"))
            a = np.zeros((8, 8), np.uint8)
            a[1:4, 1:4] = 255
            b = np.zeros((8, 8), np.uint8)
            b[3:7, 3:7] = 255           # overlaps a on one pixel (3, 3)
            Image.fromarray(a).save(os.path.join(idir, "v0_instance_0.png"))
            Image.fromarray(b).save(os.path.join(idir, "v0_instance_1.png"))
            prov = BR.build(md, idir, out, "synthetic test masks", verified=False)
            self.assertEqual(prov["stats"]["instance_overlap_pixels"], 1)
            gt = load_gt(out)       # accepted by the evaluate stage's loader
            self.assertFalse(gt["provenance"]["verified"])
            s = read_label_png(gt["semantic_2d"]["v0"])
            self.assertEqual(int(s.sum()), 9 + 4)
            lab = read_label_png(gt["instance_2d"]["v0"])
            self.assertEqual(int(lab[2, 2]), 1)
            self.assertEqual(int(lab[3, 3]), 2)         # later index wins
            self.assertEqual(int((lab == 0).sum()), 64 - 9 - 16 + 1)


class CliOverrideTests(unittest.TestCase):
    """--set is repeatable (the ablation launcher adds GLOBAL_SET as a second --set)."""

    def test_repeated_set_groups_are_all_kept_in_order(self):
        sys.path.insert(0, ROOT)
        import run_fruit3dgspp as R
        a = R.parse_args(["lift", "--dataset", "D", "--geometry", "G", "--out", "O",
                          "--set", "a.b=1", "c.d=2", "--set", "views.holdout_every=4"])
        self.assertEqual([o for g in a.set for o in g], ["a.b=1", "c.d=2", "views.holdout_every=4"])
        self.assertEqual(R.parse_args(["lift", "--dataset", "D", "--geometry", "G", "--out", "O"]).set, [])
