"""Mask-free stage regression (spec tests 1, 13, 14) on a SYNTHETIC run folder.

The dataset folder contains masks/ and mask_instances/ files; the stages run
with the strict mask-access audit, so opening any of them would raise. The
geometry loader is replaced by a synthetic one (two spheres = "fruit", a
plane = "leaf"); the lifted fields and text embeddings are hand-made
fixtures in a toy 3-d "aligned" space. This exercises the real query /
instance / export code paths, not real-scene accuracy.
"""
import os
import shutil
import tempfile
import types
import unittest

import numpy as np

import _setup  # noqa: F401
from fruit3dgspp import pipeline as P
from fruit3dgspp.config import load_config
from fruit3dgspp.contracts import GaussianFeatureField
from fruit3dgspp.features.encoders import VISUAL_SPACE_ID, language_space_id
from fruit3dgspp.io import lifted_paths, read_json, write_json, write_lifted_field
from test_instances import flat_cov, spheres


def _read_bytes(path):
    """Return the raw bytes of ``path`` (closes the file)."""
    with open(path, "rb") as f:
        return f.read()


class StageRegressionTests(unittest.TestCase):

    def setUp(self):
        import torch
        self.tmp = tempfile.mkdtemp()
        self.dataset = os.path.join(self.tmp, "dataset")
        for d in ("masks", "mask_instances", "images", "sparse/0"):
            os.makedirs(os.path.join(self.dataset, d))
        for d in ("masks", "mask_instances"):
            with open(os.path.join(self.dataset, d, "IMG_0001.png"), "w") as f:
                f.write("must never be opened")
        pts, n, owner = spheres([(-1.6, 0, 0), (1.6, 0, 0)], n=600)
        rng = np.random.default_rng(0)
        leaf = np.concatenate([rng.uniform(-3, 3, (800, 2)), np.full((800, 1), -1.05)], axis=1)
        self.means = np.concatenate([pts, leaf])
        self.normals = np.concatenate([n, np.tile([0, 0, 1.0], (800, 1))])
        self.is_fruit = np.concatenate([np.ones(len(pts), bool), np.zeros(800, bool)])
        N = len(self.means)
        self.N = N
        # checkpoint PLY (only what the exporter reads)
        from plyfile import PlyData, PlyElement
        self.geometry = os.path.join(self.tmp, "model")
        os.makedirs(os.path.join(self.geometry, "point_cloud", "iteration_1"))
        v = np.zeros(N, dtype=[("x", "f4"), ("y", "f4"), ("z", "f4"), ("opacity", "f4")])
        v["x"], v["y"], v["z"] = self.means.T
        PlyData([PlyElement.describe(v, "vertex")]).write(
            os.path.join(self.geometry, "point_cloud", "iteration_1", "point_cloud.ply"))
        cams = [types.SimpleNamespace(image_name="IMG_000{}.JPG".format(k), camera_center=torch.tensor(c, dtype=torch.float32))
                for k, c in enumerate([[0, 0, 8.0], [8, 0, 0], [-8, 0, 0], [0, 8, 0], [0, -8, 0], [5, 5, 5]])]
        self.cams = cams
        geo = {"means": self.means, "color": np.full((N, 3), 0.5), "covariance": flat_cov(self.normals),
               "gaussian_ids": np.arange(N)}
        self.patches = [(P, "_load_geometry", lambda d, g, c, split="features", entry=None: (None, None, cams, "g", "c")),
                        (P, "_check_unchanged", lambda *a: {"geometry_hash_after": "g", "camera_hash_after": "c"})]
        import fruit3dgspp.reconstruction as R
        self.patches.append((R, "scene_geometry_arrays", lambda gaussians: geo))
        self.saved = [(m, k, getattr(m, k)) for m, k, _ in self.patches]
        for m, k, f in self.patches:
            setattr(m, k, f)
        # lifted fields: toy aligned space (fruit ~ e0, leaf ~ e1) and a visual field
        self.out = os.path.join(self.tmp, "run")
        cfg = load_config(None)
        lang = np.where(self.is_fruit[:, None], [1.0, 0.1, 0.0], [0.1, 1.0, 0.0]).astype(np.float32)
        lang += rng.normal(0, 0.05, lang.shape).astype(np.float32)
        lang /= np.linalg.norm(lang, axis=1, keepdims=True)
        valid = np.ones(N, bool)
        valid[::97] = False                                   # some unsupported Gaussians
        lang[~valid] = 0
        best_view = np.argmax(np.einsum("nkd,nd->nk", np.stack([c.camera_center.numpy() for c in cams])[None]
                                        - self.means[:, None], self.normals), axis=1)
        meta = {"camera_order": [c.image_name for c in cams]}
        for space, F in ((language_space_id(cfg["features"]["language_patch_source"]), lang),
                         (VISUAL_SPACE_ID, lang.copy())):
            write_lifted_field(self.out, GaussianFeatureField(F, np.full(N, 3.0, np.float32), np.full(N, 3, np.int32),
                                                              np.zeros(N, np.float32), valid, space, "g", "c",
                                                              meta=dict(meta), best_view=best_view))
            idx_dir = os.path.join(self.out, "features", space.replace("/", "_"))
            os.makedirs(idx_dir, exist_ok=True)
            write_json(os.path.join(idx_dir, "index.json"), {"space_id": space})
        tdir = os.path.join(self.out, "text")
        os.makedirs(tdir)
        space = language_space_id(cfg["features"]["language_patch_source"])
        np.savez(os.path.join(tdir, "t.npz"), vectors=np.eye(3, dtype=np.float32))
        write_json(os.path.join(tdir, "t.json"), {"labels": ["lemon", "leaf", "branch"], "space_id": space,
                                                  "prompts": {}})

    def tearDown(self):
        for m, k, f in self.saved:
            setattr(m, k, f)
        shutil.rmtree(self.tmp)

    def test_mask_free_query_reuse_and_export(self):
        cfg = load_config(None, ["instances.method=boundary_aware_fragments", "instances.min_cluster_size=20"])
        lp = lifted_paths(self.out, language_space_id("head"))[0]
        before = (os.path.getmtime(lp), _read_bytes(lp))
        r1 = P.stage_query(self.dataset, self.geometry, self.out, cfg, ["lemon"], ["leaf", "branch"])
        r2 = P.stage_query(self.dataset, self.geometry, self.out, cfg, ["lemon"], ["leaf"], query_id="lemon_vs_leaf")
        self.assertEqual((r1["status"], r2["status"]), ("DONE", "DONE"))
        self.assertEqual(r1["mask_files_opened"], [])
        self.assertEqual(before, (os.path.getmtime(lp), _read_bytes(lp)))   # same cache, untouched
        ri = P.stage_instances(self.dataset, self.geometry, self.out, cfg, r1["query_id"])
        self.assertEqual(ri["status"], "DONE")
        self.assertEqual(ri["mask_files_opened"], [])
        qdir = os.path.join(self.out, "queries", r1["query_id"])
        lab = np.load(os.path.join(qdir, "instance_labels.npz"))["instance_id"]
        self.assertTrue((lab[~self.is_fruit] == -1).all())
        self.assertEqual(len(np.unique(lab[lab >= 0])), 2)
        from plyfile import PlyData
        full = PlyData.read(os.path.join(qdir, "full_scene_labeled.ply")).elements[0].data
        self.assertEqual(len(full), self.N)                                    # background kept
        np.testing.assert_array_equal(full["gaussian_id"], np.arange(self.N))  # order kept
        np.testing.assert_array_equal(full["instance_id"], lab)
        np.testing.assert_allclose(full["x"], self.means[:, 0].astype(np.float32))
        recs = read_json(os.path.join(qdir, "instances.json"))
        self.assertFalse(recs["metric"])
        self.assertFalse(recs["manipulation_ready"])
        for r in recs["instances"]:
            self.assertIn("non_metric", r["flags"])
            self.assertTrue(all(e > 0 for e in r["obb"]["extent"]))
            R = np.asarray(r["obb"]["rotation_matrix"])
            np.testing.assert_allclose(R.T @ R, np.eye(3), atol=1e-6)
        man = read_json(os.path.join(self.out, "manifest.json"))
        self.assertIn("instances/" + r1["query_id"], man["stages"])
        self.assertTrue(os.path.exists(os.path.join(self.out, "timing.json")))

    def test_strict_audit_raises_on_mask_access(self):
        from fruit3dgspp.io import MaskAccessError, mask_access_audit
        with self.assertRaises(MaskAccessError):
            with mask_access_audit(strict=True):
                open(os.path.join(self.dataset, "masks", "IMG_0001.png")).close()

    def test_geometry_mismatch_invalidates_cached_field(self):
        from fruit3dgspp.io import read_lifted_field
        with self.assertRaises(ValueError):
            read_lifted_field(self.out, VISUAL_SPACE_ID, "other_geometry", "c")
        with self.assertRaises(ValueError):
            read_lifted_field(self.out, VISUAL_SPACE_ID, "g", "other_cameras")


if __name__ == "__main__":
    unittest.main()
