"""Export round trip (spec test 13). SYNTHETIC checkpoint-like PLY."""
import json
import os
import shutil
import tempfile
import unittest

import numpy as np

import _setup  # noqa: F401

try:
    import open3d  # noqa: F401
    from plyfile import PlyData, PlyElement
    HAVE_DEPS = True
except ImportError:
    HAVE_DEPS = False


@unittest.skipUnless(HAVE_DEPS, "needs plyfile and open3d (legacy environment)")
class ExportTests(unittest.TestCase):

    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        rng = np.random.default_rng(0)
        a = rng.normal(size=(200, 3)) * [0.3, 0.2, 0.1]
        b = rng.normal(size=(200, 3)) * [0.1, 0.1, 0.1] + [3, 0, 0]
        bg = rng.uniform(-5, 5, size=(100, 3))
        self.means = np.concatenate([a, b, bg])
        n = len(self.means)
        v = np.zeros(n, dtype=[("x", "f4"), ("y", "f4"), ("z", "f4"), ("opacity", "f4")])
        v["x"], v["y"], v["z"] = self.means.T
        v["opacity"] = np.arange(n)
        self.ply = os.path.join(self.tmp, "point_cloud.ply")
        PlyData([PlyElement.describe(v, "vertex")]).write(self.ply)
        self.labels = np.concatenate([np.zeros(200), np.ones(200), -np.ones(100)]).astype(np.int64)

    def tearDown(self):
        shutil.rmtree(self.tmp)

    def test_light_subsets_keep_original_records_only(self):
        from fruit3dgspp.export import write_gaussian_subsets
        fruit, fg = self.labels == 1, self.labels >= 0
        r = write_gaussian_subsets(self.ply, self.tmp, [("fruit_only.ply", fruit), ("foreground_only.ply", fg)])
        src = PlyData.read(self.ply).elements[0].data
        for name, m in (("fruit_only.ply", fruit), ("foreground_only.ply", fg)):
            got = PlyData.read(r[name]["path"]).elements[0].data
            self.assertEqual(got.dtype.names, src.dtype.names)              # no appended properties
            np.testing.assert_array_equal(got, src[m])                       # same records, checkpoint order
            self.assertEqual(r[name]["gaussians"], int(m.sum()))
        with self.assertRaises(ValueError):
            write_gaussian_subsets(self.ply, self.tmp, [("bad.ply", fruit[:10])])

    def test_instance_ply_members_ids_and_colours(self):
        """SYNTHETIC SH checkpoint: members only, int32 ids, one colour per instance, flat SH colour."""
        from fruit3dgspp.export import SH_C0, write_instance_ply
        n = 12
        dt = [(c, "f4") for c in ("x", "y", "z", "f_dc_0", "f_dc_1", "f_dc_2", "f_rest_0", "f_rest_1", "opacity")]
        v = np.zeros(n, dtype=dt)
        v["x"] = np.arange(n)
        v["f_rest_0"], v["f_rest_1"], v["opacity"] = 0.3, -0.2, 0.7
        ply = os.path.join(self.tmp, "sh.ply")
        PlyData([PlyElement.describe(v, "vertex")]).write(ply)
        ids = np.array([-1, 0, 0, 3, -1, 3, 3, 7, -1, -1, 0, 7])
        r = write_instance_ply(ply, os.path.join(self.tmp, "fruit_instances.ply"), ids)
        got = PlyData.read(r["path"]).elements[0].data
        self.assertEqual((r["gaussians"], r["instances"]), (8, 3))
        self.assertEqual(got["instance_id"].dtype, np.int32)
        np.testing.assert_array_equal(got["instance_id"], ids[ids >= 0])            # checkpoint order kept
        np.testing.assert_array_equal(got["x"], v["x"][ids >= 0])
        np.testing.assert_array_equal(got["opacity"], v["opacity"][ids >= 0])       # geometry unchanged
        rgb = np.stack([got["red"], got["green"], got["blue"]], 1).astype(int)
        per = {k: {tuple(c) for c in rgb[got["instance_id"] == k]} for k in (0, 3, 7)}
        self.assertTrue(all(len(s) == 1 for s in per.values()))                     # one colour per instance
        self.assertEqual(len(set().union(*per.values())), 3)                        # distinct instances
        shown = 0.5 + SH_C0 * np.stack([got["f_dc_{}".format(c)] for c in range(3)], 1)
        np.testing.assert_allclose(shown * 255.0, rgb, atol=1e-3)                    # 3DGS shows the same colour
        self.assertTrue((got["f_rest_0"] == 0).all() and (got["f_rest_1"] == 0).all())
        with self.assertRaises(ValueError):
            write_instance_ply(ply, os.path.join(self.tmp, "bad.ply"), ids[:5])

    def test_full_scene_kept_in_order_with_ids_and_boxes(self):
        from fruit3dgspp.export import instance_records, write_instances_json, write_labeled_plys
        n = len(self.means)
        refined = np.where(self.labels >= 0, 0.9, 0.1)
        state = (self.labels >= 0).astype(np.int8)
        p_full, p_inst = write_labeled_plys(self.ply, self.tmp, refined, refined, state, self.labels)
        full = PlyData.read(p_full).elements[0].data
        self.assertEqual(len(full), n)                                    # background kept
        np.testing.assert_array_equal(full["gaussian_id"], np.arange(n))
        np.testing.assert_array_equal(full["opacity"], np.arange(n))      # original attributes, original order
        np.testing.assert_array_equal(full["instance_id"], self.labels)
        inst = PlyData.read(p_inst).elements[0].data
        self.assertEqual(len(inst), 400)
        recs = instance_records(self.means, self.labels, refined, np.ones(n), np.ones(n, int),
                                {"targets": ["x"]}, metric=False, frame="test",
                                obb_json_path=os.path.join(self.tmp, "obb.json"))
        self.assertEqual([r["instance_id"] for r in recs], [0, 1])
        for r in recs:
            e = np.asarray(r["obb"]["extent"])
            self.assertTrue(np.all(e > 0) and np.all(np.diff(e) <= 0))   # sorted, positive full lengths
            R = np.asarray(r["obb"]["rotation_matrix"])
            np.testing.assert_allclose(R.T @ R, np.eye(3), atol=1e-8)
            self.assertAlmostEqual(np.linalg.det(R), 1.0, places=8)
            self.assertIn("non_metric", r["flags"])                      # cannot pass as a metric asset
        self.assertIn("near_symmetric_axes_1_2", recs[1]["flags"])       # isotropic blob: ill-conditioned axes
        write_instances_json(os.path.join(self.tmp, "instances.json"), recs, 0, {"metric": False})
        with open(os.path.join(self.tmp, "instances.json")) as f:
            self.assertEqual(json.load(f)["instances"][0]["gaussian_ids"], list(range(200)))

    def test_provenance_ambiguity_and_boundary_fraction(self):
        from fruit3dgspp.export import boundary_unassigned_fraction, instance_records, write_labeled_plys
        from fruit3dgspp.reasoning.instance import PROVENANCE_CLUSTER, PROVENANCE_GROWN, PROVENANCE_NONE
        n = len(self.means)
        prov = np.where(self.labels >= 0, PROVENANCE_CLUSTER, PROVENANCE_NONE).astype(np.int8)
        prov[150:200] = PROVENANCE_GROWN
        refined = np.where(self.labels >= 0, 0.9, 0.1)
        p_full, _ = write_labeled_plys(self.ply, self.tmp, refined, refined, (self.labels >= 0).astype(np.int8),
                                       self.labels, instance_provenance=prov)
        np.testing.assert_array_equal(PlyData.read(p_full).elements[0].data["instance_provenance"], prov)
        # graph: instance 0 touches one unassigned candidate (400) and one assigned node of instance 1 (200)
        i, j = np.array([0, 1, 199]), np.array([400, 200, 198])
        cand = np.zeros(n, bool)
        cand[400] = True
        frac = boundary_unassigned_fraction(self.labels, cand, i, j)
        self.assertEqual(frac, {0: 0.5, 1: 0.0})
        recs = instance_records(self.means, self.labels, refined, np.ones(n), np.ones(n, int), {}, metric=False,
                                frame="test", obb_json_path=os.path.join(self.tmp, "obb.json"), ambiguous=[1],
                                provenance=prov, boundary_unassigned=frac)
        self.assertEqual(recs[0]["provenance_counts"], {"cluster": 150, "grown": 50})
        self.assertNotIn("ambiguous_may_contain_several_fruits", recs[0]["flags"])
        self.assertIn("ambiguous_may_contain_several_fruits", recs[1]["flags"])
        self.assertEqual(recs[0]["boundary_unassigned_fraction"], 0.5)


if __name__ == "__main__":
    unittest.main()
