"""End-to-end smoke test of the opt-in modes and the visual debugger on the SYNTHETIC rasterized MCM fixture.

Reuses test_mcm_extraction.McmExtractionTests.setUp (three toy lemons, leaf plane, branch, toy 8-d features,
FAKE SAM proposals): every input is a fixture and nothing here is a result. Checks that the new switches run
through the production stages, keep the fixture's objects pure, preserve parent cores, write their artifacts,
and that debug-field produces a validated folder (PNG / PLY parse, ids, palette) and replaces, never mixes,
its output on a rerun.
"""
import json
import os
import unittest

import numpy as np

import _setup  # noqa: F401
from test_mcm_extraction import HAVE_FEATURES, McmExtractionTests


@unittest.skipUnless(HAVE_FEATURES, "needs CUDA and the rebuilt rasterizer")
class MultiscaleAffinityGpuTests(McmExtractionTests):

    @unittest.skip("inherited baseline test: run in test_mcm_extraction")
    def test_mcm_backend_end_to_end_and_comparators(self):
        pass

    def test_new_modes_and_debug_field(self):
        from fruit3dgspp import reconstruction as R
        from fruit3dgspp.debug_field import stage_debug_field
        from fruit3dgspp.features.mcm_regions import stage_propose_regions
        from fruit3dgspp.io import read_json
        from fruit3dgspp.object_extraction import stage_object_extract, stage_semantic_fit
        g0 = R.geometry_hash(self.gs)
        s = stage_semantic_fit(self.dataset, self.geometry, self.out,
                               self._cfg("semantic_field.feature_scales=[1]",
                                         "semantic_field.view_evidence_fusion=true"))
        self.assertEqual(s["status"], "DONE", s)
        srec = read_json(os.path.join(self.out, "semantics", s["semantic_id"], "semantic.json"))
        self.assertIn("fusion", srec)
        p = stage_propose_regions(self.dataset, self.out, self.cfg, s["semantic_id"])
        self.assertEqual(p["status"], "DONE", p)
        mcm_set = ["object_segmentation.backend=mcm", "mcm.region_id={}".format(p["region_id"]),
                   "mcm.proposal_score_mode=direct_and_rendered", "mcm.association_mode=relation_evidence",
                   "mcm.visibility_aware_voting=true", "mcm.instance_affinity=true"]
        o = stage_object_extract(self.dataset, self.geometry, self.out, self._cfg(*mcm_set), s["semantic_id"])
        self.assertEqual(o["status"], "DONE", o)
        self.assertEqual(o["mask_files_opened"], [])
        objs, owners, mixed = self._check_objects(o, "relation+affinity")
        print("\n[synthetic fixture, measured] relation+affinity objects {}, coverage {}".format(
            objs["predicted_unique_objects"], {k: round(v[1], 3) for k, v in sorted(owners.items())}))
        rg = read_json(os.path.join(o["output_dir"], "mcm", "regions_global.json"))
        info = rg["info"]
        self.assertEqual(info["transitive_violations"], 0)
        self.assertEqual(info["association_mode"], "relation_evidence")
        self.assertLess(info["vote_mass_check"]["max_rel_error"], 1e-3)
        self.assertIsNotNone(info["instance_affinity"])
        regs = [r for v in rg["views"] for r in v["regions"]]
        self.assertTrue(all("composite_association" in r for r in regs))
        self.assertTrue(any("q_direct" in r for r in regs))
        ia = np.load(os.path.join(o["output_dir"], "mcm", "instance_affinity.npz"))
        self.assertTrue(np.all((ia["affinity"] > 0) & (ia["affinity"] < 1)))
        g = stage_object_extract(self.dataset, self.geometry, self.out, self._cfg(
            "object_segmentation.backend=mcm_grow", "region_growth.seed_object_id={}".format(o["object_id"]),
            "region_growth.instance_affinity_enabled=true", "region_growth.reconcile_cores=true",
            "region_growth.grow_supported_unknown=true", "region_growth.discover_seedless=true"), s["semantic_id"])
        self.assertEqual(g["status"], "DONE", g)
        lab = np.load(os.path.join(o["output_dir"], "object_labels.npz"))
        glab = np.load(os.path.join(g["output_dir"], "object_labels.npz"))
        core = lab["instance_id"] >= 0
        gl = np.load(os.path.join(g["output_dir"], "growth", "labels.npz"))
        merged = gl["growth_origin"] == 4
        np.testing.assert_array_equal((glab["instance_id"] >= 0)[core], True)       # no core is lost
        np.testing.assert_array_equal(glab["instance_id"][core & ~merged], lab["instance_id"][core & ~merged])
        self._check_objects(g, "grow+affinity")
        self.assertTrue(os.path.isfile(os.path.join(g["output_dir"], "growth", "reconciliation.json")))
        self.assertEqual(R.geometry_hash(self.gs), g0)
        # visual debugger on the grown extraction
        e = stage_debug_field(self.dataset, self.geometry, self.out, self._cfg("debug.view_count=3",
                                                                                 "debug.problem_views=1"),
                              s["semantic_id"], g["object_id"])
        d = e["debug_dir"]
        man = read_json(os.path.join(d, "manifest.json"))
        self.assertEqual(man["validation"]["problems"], [])
        self.assertEqual(e["status"], "DONE")
        self.assertEqual(e["mask_files_opened"], [])
        for rel in ("index.html", "summary.md", "palette.json", "pca_visualization.json", "gaussians_debug.ply",
                    "association/region_evidence.jsonl", "association/diagnostics.json",
                    "instances/instance_affinity_edges.ply"):
            self.assertTrue(os.path.isfile(os.path.join(d, rel)), rel)
        # one 3DGS PLY holds every per-Gaussian layer; no other Gaussian point PLY is written
        plys = sorted(os.path.relpath(os.path.join(r, f), d) for r, _, fs in os.walk(d) for f in fs if f.endswith(".ply"))
        self.assertEqual([x for x in plys if x not in ("gaussians_debug.ply", "instances/instance_affinity_edges.ply",
                                                         "instances/obb_boxes.ply", "instances/obb_centers.ply")], [])
        grec = [f for f in man["files"] if f["path"] == "gaussians_debug.ply"][0]
        names = {c["name"] for c in grec["columns"]}
        for c in ("field_s1_full_pca", "field_n_views", "field_dispersion", "sem_fused_class", "sem_p_fruit",
                  "sem_class_changed", "inst_parent_core", "inst_final", "inst_growth_origin"):
            self.assertIn(c, names)
        from plyfile import PlyData
        v = PlyData.read(os.path.join(d, "gaussians_debug.ply"))["vertex"].data
        self.assertEqual(len(v), self.N)
        np.testing.assert_array_equal(v["inst_final"], glab["instance_id"])
        self.assertIn("opacity", v.dtype.names)                                      # 3DGS properties kept
        self.assertEqual(sum(w["role"] == "feature" for w in man["views"]), 4)      # 3 spaced + 1 problem view
        self.assertEqual(sum(w["role"] == "heldout" for w in man["views"]), 0)      # debug.heldout_views 0
        self.assertTrue(any(v["reason"].startswith("problem view") for v in man["views"]))
        m = man["field_view_metrics"]
        self.assertTrue(m and all(r["covered_tokens"] > 0 for r in m))
        with open(os.path.join(d, "association", "region_evidence.jsonl")) as f:
            self.assertEqual(sum(1 for _ in f), len(regs))
        panels = [f for f in man["files"] if f["path"].startswith("association/views/")]
        self.assertTrue(panels and all(f["matches_stored_extraction"] for f in panels))
        # rerun: same inputs -> same id, folder replaced (no stale files mixed in)
        stale = os.path.join(d, "stale_marker.txt")
        with open(stale, "w") as f:
            json.dump({"stale": True}, f)
        e2 = stage_debug_field(self.dataset, self.geometry, self.out, self._cfg("debug.view_count=3",
                                                                                  "debug.problem_views=1"),
                               s["semantic_id"], g["object_id"])
        self.assertEqual(e2["debug_id"], e["debug_id"])
        self.assertFalse(os.path.exists(stale))

    def test_view_checkpoint_resume_and_default_outputs(self):
        """An extraction killed during the per-view stage resumes from its checkpoint: only the unfinished views
        are computed again and the result equals an uninterrupted run; without --debug no debug file is written."""
        from fruit3dgspp.features.mcm_regions import stage_propose_regions
        from fruit3dgspp.io import read_json
        from fruit3dgspp.object_extraction import stage_object_extract, stage_semantic_fit
        from fruit3dgspp.reasoning import mcm_instances as MI
        s = stage_semantic_fit(self.dataset, self.geometry, self.out, self._cfg())
        p = stage_propose_regions(self.dataset, self.out, self.cfg, s["semantic_id"])

        def cfg():
            return self._cfg("object_segmentation.backend=mcm", "mcm.region_id={}".format(p["region_id"]),
                             "execution.debug=false")
        real, calls = MI._view_record, []

        def counted(limit=None):
            def f(*a, **k):
                if limit is not None and len(calls) >= limit:
                    raise RuntimeError("simulated kill during the view stage (synthetic test)")
                calls.append(a[0].image_name)
                return real(*a, **k)
            return f
        ck = MI.view_checkpoint_dir(self.out, "obj_resumed")
        try:
            MI._view_record = counted(limit=3)
            with self.assertRaises(RuntimeError):
                stage_object_extract(self.dataset, self.geometry, self.out, cfg(), s["semantic_id"], "obj_resumed")
            self.assertEqual(sorted(f for f in os.listdir(ck) if f.endswith(".pkl")),
                             ["view_0000{}.pkl".format(k) for k in range(3)])
            del calls[:]
            MI._view_record = counted()
            r = stage_object_extract(self.dataset, self.geometry, self.out, cfg(), s["semantic_id"], "obj_resumed")
            self.assertEqual(calls, [c.image_name for c in self.cams[3:]])           # finished views not redone
        finally:
            MI._view_record = real
        self.assertEqual(r["status"], "DONE", r)
        self.assertFalse(os.path.exists(ck))                                         # removed after success
        f = stage_object_extract(self.dataset, self.geometry, self.out, cfg(), s["semantic_id"], "obj_fresh")
        again = stage_object_extract(self.dataset, self.geometry, self.out, cfg(), s["semantic_id"], "obj_fresh",
                                     resume=True)
        self.assertTrue(again.get("reused"))                                         # --resume: same digest reused
        self.assertTrue(stage_semantic_fit(self.dataset, self.geometry, self.out, self._cfg(), resume=True)["reused"])
        a, b = r["output_dir"], f["output_dir"]
        np.testing.assert_array_equal(np.load(os.path.join(a, "object_labels.npz"))["instance_id"],
                                      np.load(os.path.join(b, "object_labels.npz"))["instance_id"])
        ea, eb = (np.load(os.path.join(x, "mcm", "association_edges.npz")) for x in (a, b))
        for k in ("a", "b", "status"):
            np.testing.assert_array_equal(ea[k], eb[k], k)
        ga, gb = (read_json(os.path.join(x, "mcm", "regions_global.json")) for x in (a, b))
        self.assertEqual([[g["class"] for g in w["regions"]] for w in ga["views"]],
                         [[g["class"] for g in w["regions"]] for w in gb["views"]])
        for rel in ("mcm/views", "views", "graph/roi_edges.ply"):                    # debug outputs: --debug only
            self.assertFalse(os.path.exists(os.path.join(a, rel)), rel)
        for rel in ("objects.json", "object_labels.npz", "fruit_only.ply", "foreground_only.ply"):
            self.assertTrue(os.path.exists(os.path.join(a, rel)), rel)


if __name__ == "__main__":
    unittest.main()
