"""train_fruit3dgspp.py / fruit3dgspp.scene_runner on SYNTHETIC arguments (no stage is executed: dry runs and
fake interpreters only)."""
import json
import os
import sys
import tempfile
import unittest

import _setup  # noqa: F401

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


class SceneRunnerTests(unittest.TestCase):
    """train_fruit3dgspp.py dry runs: step chaining, defaults, reuse of existing artifacts."""

    def _args(self, d, *extra):
        """Parsed dry-run arguments for a fake scene in folder d, plus extra flags."""
        sys.path.insert(0, ROOT)
        import train_fruit3dgspp as T
        py = sys.executable
        return T.parse_args(["--scene", "s", "--dataset", d, "--geometry", os.path.join(d, "g"), "--out",
                             os.path.join(d, "out"), "--fruit-type", "lemon,apricot", "--python-gs", py,
                             "--python-dino", py, "--python-sam", py, "--dry-run"] + list(extra))

    def test_dry_run_chains_steps_and_options(self):
        """Each planned step gets the ids and options of the steps before it."""
        from fruit3dgspp.scene_runner import STEP_ENV, run_scene
        with tempfile.TemporaryDirectory() as d:
            a = self._args(d, "--feature-scales", "1,4", "--semantic-scale", "4", "--debug", "--steps",
                           "geometry,extract,encode,lift,semantic,proposals,regionfruit,mcm,grow")
            res = run_scene(a, os.path.join(d, "log.txt"))
            self.assertEqual(res["status"], "DRY_RUN")
            steps = [r["step"] for r in res["steps"]]
            self.assertEqual(steps, ["geometry", "extract", "encode", "lift", "semantic", "proposals", "regionfruit",
                                     "mcm", "grow"])
            cmd = {r["step"]: r["command"] for r in res["steps"]}
            # region-fruit reads the text field and proposals; mcm / grow then use the field region-fruit makes
            def arg(s, flag):
                """Value following flag in step s's planned command."""
                return cmd[s][cmd[s].index(flag) + 1]
            self.assertEqual(arg("regionfruit", "--semantic-id"), "<semantic_id from semantic>")
            self.assertEqual(arg("regionfruit", "--region-id"), "<region_id from proposals>")
            self.assertEqual(arg("proposals", "--semantic-id"), "<semantic_id from semantic>")
            self.assertEqual(arg("mcm", "--semantic-id"), "<semantic_id from regionfruit>")
            self.assertEqual(arg("grow", "--semantic-id"), "<semantic_id from regionfruit>")
            self.assertIn("train_clean_rgb.py", cmd["geometry"][1])                   # untrained geometry is trained
            for s in ("extract", "lift", "semantic", "proposals", "regionfruit", "mcm", "grow"):
                self.assertIn("--resume", cmd[s], s)
                self.assertIn("features.scales=[1,4]", cmd[s], s)
                self.assertIn("semantic_field.feature_scale=4", cmd[s], s)
            self.assertIn("--debug", cmd["mcm"])
            self.assertNotIn("--debug", cmd["extract"])
            self.assertEqual(cmd["encode"][cmd["encode"].index("--fruit-type") + 1], "lemon,apricot")
            self.assertTrue(all(STEP_ENV[r["step"]] for r in res["steps"]))
            with open(os.path.join(d, "log.txt.json")) as f:
                self.assertEqual(json.load(f)["status"], "DRY_RUN")

    def test_default_steps_end_with_contrastive_instances(self):
        """Without --steps the plan ends with the contrastive instances step."""
        from fruit3dgspp.scene_runner import DEFAULT_STEPS, run_scene
        with tempfile.TemporaryDirectory() as d:
            res = run_scene(self._args(d), os.path.join(d, "log.txt"))
            self.assertEqual([r["step"] for r in res["steps"]], list(DEFAULT_STEPS))
            self.assertEqual(DEFAULT_STEPS[-2:], ("proposals", "instances"))
            cmd = {r["step"]: r["command"] for r in res["steps"]}["instances"]
            self.assertEqual(cmd[cmd.index("--backend") + 1], "contrastive")
            self.assertEqual(cmd[cmd.index("--semantic-id") + 1], "<semantic_id from semantic>")
            self.assertEqual(cmd[cmd.index("--region-id") + 1], "<region_id from proposals>")
            self.assertIn("--resume", cmd)

    def test_existing_semantic_field_skips_its_steps_and_bad_steps_refused(self):
        """--semantic-id skips the field steps; unknown step names are refused."""
        from fruit3dgspp.scene_runner import run_scene
        with tempfile.TemporaryDirectory() as d:
            a = self._args(d, "--semantic-id", "sem_x", "--steps", "encode,semantic,proposals,mcm")
            res = run_scene(a, os.path.join(d, "log.txt"))
            self.assertEqual([r["step"] for r in res["steps"]], ["proposals", "mcm"])
            cmd = res["steps"][0]["command"]
            self.assertEqual(cmd[cmd.index("--semantic-id") + 1], "sem_x")
            with self.assertRaises(SystemExit):
                self._args(d, "--steps", "mcm,nope")


if __name__ == "__main__":
    unittest.main()
