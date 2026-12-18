"""`latest` artifact-id resolution (fruit3dgspp.run_ids) and its CLI wiring, on hand-made run folders (fixtures)."""
import json
import os
import tempfile
import time
import unittest

import _setup  # noqa: F401
from fruit3dgspp import run_ids


def _write(out, kind, aid, rec, age):
    """Write a FIXTURE record <out>/<kind>/<aid>/<record file> with an mtime `age` seconds in the past."""
    d = os.path.join(out, kind, aid)
    os.makedirs(d, exist_ok=True)
    path = os.path.join(d, run_ids.RECORD[kind])
    with open(path, "w") as f:
        json.dump(rec, f)
    t = time.time() - age
    os.utime(path, (t, t))


def _roles(views):
    return {"view_roles": {v: {"features": True, "heldout": False} for v in views}}


class ResolveTests(unittest.TestCase):

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        out = self.out = self.tmp.name
        _write(out, "semantics", "sem_old", _roles(["a", "b"]), 300)
        _write(out, "semantics", "sem_new", _roles(["a", "b", "c"]), 100)
        os.makedirs(os.path.join(out, "semantics", "sem_crashed"))                    # no record: unfinished
        _write(out, "regions", "reg_ab", {"complete": True, "views": {"a": {}, "b": {}}}, 50)
        _write(out, "regions", "reg_abc", {"complete": True, "views": {"a": {}, "b": {}, "c": {}}}, 200)
        _write(out, "regions", "reg_part", {"complete": False, "views": {"a": {}, "b": {}, "c": {}}}, 10)
        _write(out, "objects", "obj_mcm", {"semantic_id": "sem_new", "backend": "mcm"}, 40)
        _write(out, "objects", "obj_joint", {"semantic_id": "sem_new", "backend": "joint"}, 30)
        _write(out, "objects", "obj_old", {"semantic_id": "sem_old", "backend": "mcm"}, 20)

    def tearDown(self):
        self.tmp.cleanup()

    def test_latest_semantics_skips_unfinished(self):
        self.assertEqual(run_ids.resolve(self.out, "semantics", "latest"), "sem_new")

    def test_regions_must_be_complete_and_cover_the_feature_views(self):
        self.assertEqual(run_ids.resolve(self.out, "regions", "latest", semantic_id="sem_new"), "reg_abc")
        self.assertEqual(run_ids.resolve(self.out, "regions", "latest", semantic_id="sem_old"), "reg_ab")
        self.assertEqual(run_ids.resolve(self.out, "regions", "latest"), "reg_ab")       # unconstrained: newest

    def test_objects_filters(self):
        self.assertEqual(run_ids.resolve(self.out, "objects", "latest"), "obj_old")
        self.assertEqual(run_ids.resolve(self.out, "objects", "latest", semantic_id="sem_new"), "obj_joint")
        self.assertEqual(run_ids.resolve(self.out, "objects", "latest", semantic_id="sem_new", backend="mcm"),
                         "obj_mcm")

    def test_explicit_ids_and_failures(self):
        self.assertEqual(run_ids.resolve(self.out, "objects", "obj_mcm"), "obj_mcm")
        with self.assertRaises(ValueError):
            run_ids.resolve(self.out, "semantics", "sem_crashed")
        with self.assertRaises(ValueError):
            run_ids.resolve(self.out, "objects", "latest", backend="graph_cut")
        with self.assertRaises(ValueError):
            run_ids.resolve(self.out, "regions", "latest", semantic_id="sem_missing")

    def test_cli_wiring(self):
        import run_fruit3dgspp as R
        a = R.parse_args(["object-extract", "--out", self.out, "--semantic-id", "latest", "--region-id", "latest",
                          "--backend", "mcm"])
        extra = R.resolve_ids(a)
        self.assertEqual((a.semantic_id, a.region_id), ("sem_new", "reg_abc"))
        self.assertEqual(extra, ["mcm.region_id=reg_abc", "object_segmentation.backend=mcm"])
        a = R.parse_args(["evaluate-3d", "--out", self.out, "--object-id", "latest", "--backend", "joint"])
        R.resolve_ids(a)
        self.assertEqual(a.object_id, "obj_joint")
        for argv, msg in ((["semantic-fit", "--out", self.out, "--semantic-id", "latest"], "latest"),
                          (["object-extract", "--out", self.out, "--object-id", "latest"], "latest"),
                          (["propose-regions", "--out", self.out, "--region-id", "latest"], "--region-id"),
                          (["object-extract", "--out", self.out, "--semantic-id", "sem_nope"], "sem_nope")):
            with self.assertRaises(SystemExit) as e:
                R.resolve_ids(R.parse_args(argv))
            self.assertIn(msg, str(e.exception))
        # --region-id with a non-mcm backend is refused after the config is loaded
        with self.assertRaises(SystemExit) as e:
            R.main(["object-extract", "--dataset", self.out, "--geometry", self.out, "--out", self.out,
                    "--semantic-id", "latest", "--region-id", "latest", "--backend", "joint", "--dry-run"])
        self.assertIn("backend mcm", str(e.exception))


if __name__ == "__main__":
    unittest.main()
