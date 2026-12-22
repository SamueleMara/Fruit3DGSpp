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

    def _args(self, d, *extra):
        sys.path.insert(0, ROOT)
        import train_fruit3dgspp as T
        py = sys.executable
        return T.parse_args(["--scene", "s", "--dataset", d, "--geometry", os.path.join(d, "g"), "--out",
                             os.path.join(d, "out"), "--fruit-type", "lemon,apricot", "--python-gs", py,
                             "--python-dino", py, "--python-sam", py, "--dry-run"] + list(extra))

    def test_dry_run_chains_steps_and_options(self):
        from fruit3dgspp.scene_runner import STEP_ENV, run_scene
        with tempfile.TemporaryDirectory() as d:
            a = self._args(d, "--feature-scales", "1,4", "--semantic-scale", "4", "--debug")
            res = run_scene(a, os.path.join(d, "log.txt"))
            self.assertEqual(res["status"], "DRY_RUN")
            steps = [r["step"] for r in res["steps"]]
            self.assertEqual(steps, ["geometry", "extract", "encode", "lift", "semantic", "proposals", "mcm", "grow"])
            cmd = {r["step"]: r["command"] for r in res["steps"]}
            self.assertIn("train_clean_rgb.py", cmd["geometry"][1])                   # untrained geometry is trained
            for s in ("extract", "lift", "semantic", "proposals", "mcm", "grow"):
                self.assertIn("--resume", cmd[s], s)
                self.assertIn("features.scales=[1,4]", cmd[s], s)
                self.assertIn("semantic_field.feature_scale=4", cmd[s], s)
            self.assertIn("--debug", cmd["mcm"])
            self.assertNotIn("--debug", cmd["extract"])
            self.assertEqual(cmd["encode"][cmd["encode"].index("--fruit-type") + 1], "lemon,apricot")
            self.assertTrue(all(STEP_ENV[r["step"]] for r in res["steps"]))
            with open(os.path.join(d, "log.txt.json")) as f:
                self.assertEqual(json.load(f)["status"], "DRY_RUN")

    def test_existing_semantic_field_skips_its_steps_and_bad_steps_refused(self):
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
