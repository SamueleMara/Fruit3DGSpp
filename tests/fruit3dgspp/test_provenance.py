"""Identity / provenance helpers and the matched-baseline refusal of the prompt summary tool.

All files are SYNTHETIC fixtures written into a temporary folder.
"""
import os
import sys
import tempfile
import unittest

import _setup  # noqa: F401
from fruit3dgspp import provenance as PV

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def _write(path, data):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "wb") as f:
        f.write(data)


class IdentityTests(unittest.TestCase):

    def test_images_identified_by_bytes_not_names(self):
        with tempfile.TemporaryDirectory() as d:
            _write(os.path.join(d, "images", "a.png"), b"one")
            _write(os.path.join(d, "images", "b.png"), b"two")
            _write(os.path.join(d, "images", "copy_of_a.png"), b"one")
            hashes, dups = PV.image_identity(d, ["a.png", "b.png", "copy_of_a.png", "missing.png"])
            self.assertIsNone(hashes["missing.png"])
            self.assertEqual(dups, [["a.png", "copy_of_a.png"]])
            # a prompt file elsewhere with a.png's bytes is BOTH registered views holding those bytes
            _write(os.path.join(d, "elsewhere", "prompt.png"), b"one")
            from fruit3dgspp.io import sha256_file
            self.assertEqual(PV.views_by_hash(hashes, [sha256_file(os.path.join(d, "elsewhere", "prompt.png"))]),
                             ["a.png", "copy_of_a.png"])

    def test_reconstruction_views_from_training_arguments(self):
        names = ["v{}.png".format(k) for k in range(10)]
        with tempfile.TemporaryDirectory() as d:
            tv, rec = PV.reconstruction_views(d, names)
            self.assertIsNone(tv)
            self.assertIn("UNKNOWN", rec["status"])
            with open(os.path.join(d, "cfg_args"), "w") as f:
                f.write("Namespace(data_device='cuda', eval=False, images='images', sh_degree=3)")
            tv, rec = PV.reconstruction_views(d, names)
            self.assertEqual(tv, sorted(names))                     # eval false: every view trained it
            with open(os.path.join(d, "cfg_args"), "w") as f:
                f.write("Namespace(eval=True, images='images')")
            tv, _ = PV.reconstruction_views(d, names)
            self.assertEqual(tv, [n for k, n in enumerate(sorted(names)) if k % 8 != 0])
            with open(os.path.join(d, "cfg_args"), "w") as f:
                f.write("__import__('os').system('false')")        # never evaluated, just unparsed
            tv, rec = PV.reconstruction_views(d, names)
            self.assertIsNone(tv)

    def test_view_roles_and_fingerprint_memo(self):
        r = PV.view_roles(["a", "b", "c"], ["a", "b"], ["c"], ["b"], None)
        self.assertEqual(r["b"], {"features": True, "heldout": False, "reference_or_prompt": True,
                                  "reconstruction_training": None})
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "w.bin")
            _write(p, b"weights")
            memo = os.path.join(d, "memo", "m.json")
            h1 = PV.file_fingerprint(p, memo)
            self.assertTrue(os.path.exists(memo))
            self.assertEqual(PV.file_fingerprint(p, memo), h1)
            self.assertIsNone(PV.file_fingerprint(os.path.join(d, "none"), memo))


class MatchedBaselineTests(unittest.TestCase):

    def setUp(self):
        sys.path.insert(0, os.path.join(ROOT, "tools"))
        import summarize_prompt_runs as S
        self.S = S

    @staticmethod
    def _qm(names, prompt=None):
        views = [{"image_name": n, "split": "prompt" if n == prompt else "lifted",
                  "semantic_2d_raw": {"tp": 1, "fp": 0, "fn": 0, "known_pixels": 1, "pixels": 1}} for n in names]
        return {"2d": {"views": views}}

    def test_refuses_other_geometry_and_missing_views(self):
        names = ["v0", "v1", "v2", "v3"]
        prompt = self._qm(names, prompt="v1")
        with self.assertRaises(ValueError):
            self.S.matched_baseline(prompt, self._qm(names), {"geometry_hash": "g", "camera_hash": "c"},
                                    {"geometry_hash": "OTHER", "camera_hash": "c"})
        with self.assertRaises(ValueError):
            self.S.matched_baseline(prompt, self._qm(["v0", "v2"]))        # v3 has no baseline record
        # the prompt view itself may be missing from the baseline: it is excluded on both sides
        self.S.matched_baseline(prompt, self._qm(["v0", "v2", "v3"]))


if __name__ == "__main__":
    unittest.main()
