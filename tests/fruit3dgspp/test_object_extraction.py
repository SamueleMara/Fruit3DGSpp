"""semantic-fit -> object-extract -> evaluate-3d on a SYNTHETIC renderable scene (fixture, not results).

The scene is a real GaussianModel loaded from a PLY written here: two orange
spheres ("lemons", radius 0.5, centres x = -0.8 / +0.8) above a green plane
("leaf"), seen by six look-at cameras built with the production Camera class.
Only load_frozen_scene is replaced (no COLMAP folder); hashes, geometry arrays,
rendering, build-graph, the head's rendered loss, visibility and free-space
checks run through production code. Lifted features, text vectors, cached
reference tokens and the reference label image are hand-made in a toy 8-d space
(fruit ~ e0, leaf ~ e1, background ~ e2, wood ~ e3); the reference labels are a
rendering of the fixture's own classes (a perfect synthetic annotation).
"""
import math
import os
import shutil
import tempfile
import types
import unittest

import numpy as np

import _setup  # noqa: F401
from test_lifting import HAVE_FEATURES

C0 = 0.28209479177387814
CENTERS = np.array([[-0.8, 0.0, 0.0], [0.8, 0.0, 0.0]])
RADIUS = 0.5
H, W = 96, 128


def _look_at_camera(center, name, uid):
    """Production Camera looking at the origin from `center` (COLMAP convention: x right, y down, z forward)."""
    from PIL import Image
    from scene.cameras import Camera
    c = np.asarray(center, float)
    f = -c / np.linalg.norm(c)
    up = np.array([0.0, 0.0, 1.0]) if abs(f[2]) < 0.95 else np.array([0.0, 1.0, 0.0])
    r = np.cross(f, up)
    r /= np.linalg.norm(r)
    d = np.cross(f, r)
    Rw = np.stack([r, d, f])                        # world -> camera rotation (rows = camera axes)
    T = -Rw @ c
    fovx = math.radians(55.0)
    fovy = 2 * math.atan(math.tan(fovx / 2) * H / W)
    img = Image.fromarray(np.zeros((H, W, 3), np.uint8))
    return Camera((W, H), uid, Rw.T, T, fovx, fovy, None, img, None, name, uid, data_device="cuda")


def _scene_arrays(seed=0):
    """(means, rgb, is_fruit, owner sphere [-1 leaf]) of the synthetic scene."""
    rng = np.random.default_rng(seed)
    pts, owner = [], []
    for k, c in enumerate(CENTERS):
        v = rng.normal(size=(600, 3))
        v /= np.linalg.norm(v, axis=1, keepdims=True)
        pts.append(c + RADIUS * v)
        owner.append(np.full(600, k))
    leaf = np.c_[rng.uniform(-1.8, 1.8, (900, 2)), np.full(900, -0.6)]
    means = np.concatenate(pts + [leaf])
    owner = np.concatenate(owner + [np.full(900, -1)])
    is_fruit = owner >= 0
    rgb = np.where(is_fruit[:, None], [1.0, 0.65, 0.0], [0.15, 0.6, 0.2])
    return means, rgb, is_fruit, owner


def _write_ply(path, means, rgb, scale=0.045, opacity=0.95):
    from plyfile import PlyData, PlyElement
    N = len(means)
    names = ["x", "y", "z", "nx", "ny", "nz", "f_dc_0", "f_dc_1", "f_dc_2", "opacity",
             "scale_0", "scale_1", "scale_2", "rot_0", "rot_1", "rot_2", "rot_3"]
    v = np.zeros(N, dtype=[(n, "f4") for n in names])
    v["x"], v["y"], v["z"] = means.T
    dc = (rgb - 0.5) / C0
    v["f_dc_0"], v["f_dc_1"], v["f_dc_2"] = dc.T
    v["opacity"] = math.log(opacity / (1 - opacity))
    for k in range(3):
        v["scale_{}".format(k)] = math.log(scale)
    v["rot_0"] = 1.0
    os.makedirs(os.path.dirname(path), exist_ok=True)
    PlyData([PlyElement.describe(v, "vertex")]).write(path)


@unittest.skipUnless(HAVE_FEATURES, "needs CUDA and the rebuilt rasterizer")
class ObjectExtractionStageTests(unittest.TestCase):

    def setUp(self):
        import torch
        from scene.gaussian_model import GaussianModel
        from fruit3dgspp import reconstruction as R
        from fruit3dgspp.config import load_config
        from fruit3dgspp.contracts import FeatureMap, GaussianFeatureField
        from fruit3dgspp.features.encoders import VISUAL_SPACE_ID
        from fruit3dgspp.features.extract import preprocessing_record
        from fruit3dgspp.features.grid import make_grid_transform, token_validity
        from fruit3dgspp.features.lifting import default_pipe
        from fruit3dgspp.features.visual_prompt import token_class_coverage
        from fruit3dgspp.io import sha256_file, write_feature_map, write_json, write_lifted_field
        from fruit3dgspp.reasoning import semantic_classes as SC
        from fruit3dgspp.visualization import render_label_map
        self.tmp = tempfile.mkdtemp()
        self.dataset = os.path.join(self.tmp, "dataset")
        self.geometry = os.path.join(self.tmp, "model")
        self.out = os.path.join(self.tmp, "run")
        for d in ("images", "masks", "sparse/0"):
            os.makedirs(os.path.join(self.dataset, d))
        with open(os.path.join(self.dataset, "masks", "IMG_0000.png"), "w") as f:
            f.write("must never be opened")
        self.means, rgb, self.is_fruit, self.owner = _scene_arrays()
        self.N = len(self.means)
        ply = os.path.join(self.geometry, "point_cloud", "iteration_1", "point_cloud.ply")
        _write_ply(ply, self.means, rgb)
        gs = GaussianModel(0)
        gs.load_ply(ply)
        self.gs = gs
        dirs = [[0, -3.0, 2.6], [3.0, -1.5, 2.2], [-3.0, -1.5, 2.2], [0, 3.0, 2.6], [2.0, 2.0, 3.0], [0.3, -0.5, 4.0]]
        self.cams = [_look_at_camera(c, "IMG_{:04d}.png".format(k), k) for k, c in enumerate(dirs)]
        cams = self.cams
        self.saved = [(R, "load_frozen_scene", R.load_frozen_scene)]
        scene = types.SimpleNamespace(getTrainCameras=lambda scale=1.0: list(cams),
                                      getTestCameras=lambda scale=1.0: [])
        R.load_frozen_scene = lambda dataset, model_dir, iteration=-1, resolution=-1, sh_degree=3: (scene, gs, cams)
        self.cfg_overrides = ["semantic_field.fruit_type=lemon", "features.language_patch_source=backbone",
                              "features.scales=[1]", "semantic_field.view_voting=false",
                              "semantic_field.head.steps=30", "semantic_field.head.eval_every=5",
                              "objects.export_views=2", "object_segmentation.min_object_gaussians=30",
                              "execution.debug=true"]                     # views / roi_edges.ply checked
        cfg = load_config(None, self.cfg_overrides)
        self.cfg = cfg
        g_hash, c_hash = R.geometry_hash(gs), R.cameras_hash(cams)
        # toy lifted field (fruit ~ e0, leaf ~ e1), some unsupported Gaussians
        D = 8
        rng = np.random.default_rng(1)
        F = np.zeros((self.N, D), np.float32)
        F[self.is_fruit, 0] = 1.0
        F[~self.is_fruit, 1] = 1.0
        F += rng.normal(0, 0.05, F.shape).astype(np.float32)
        F /= np.linalg.norm(F, axis=1, keepdims=True)
        valid = np.ones(self.N, bool)
        valid[::53] = False
        F[~valid] = 0
        meta = {"camera_order": [c.image_name for c in cams]}
        write_lifted_field(self.out, GaussianFeatureField(F, np.full(self.N, 3.0, np.float32),
                                                          np.full(self.N, 3, np.int32), np.zeros(self.N, np.float32),
                                                          valid, VISUAL_SPACE_ID, g_hash, c_hash, meta=meta,
                                                          best_view=np.zeros(self.N, np.int64)))
        self.valid = valid
        # verbatim four-class text vectors (synthetic): fruit prompts ~ e0, leaf ~ e1, background ~ e2, wood ~ e3
        fam = SC.fill_prompts(cfg["semantic_field"]["prompts"], "lemon")
        prompts = SC.all_prompts(fam)
        T = np.zeros((len(prompts), D), np.float32)
        for c, axis in (("target_fruit", 0), ("leaf", 1), ("background", 2), ("wood", 3)):
            for p in fam[c]:
                T[prompts.index(p), axis] = 1.0
        T += rng.normal(0, 0.02, T.shape).astype(np.float32)
        T /= np.linalg.norm(T, axis=1, keepdims=True)
        tdir = os.path.join(self.out, "text")
        os.makedirs(tdir)
        np.savez(os.path.join(tdir, "classes.npz"), vectors=T)
        write_json(os.path.join(tdir, "classes.json"), {"labels": prompts, "space_id": VISUAL_SPACE_ID,
                                                         "prompts": {p: [p] for p in prompts},
                                                         "logit_scale_exp": 50.0})
        # images, cached tokens (registered views) and the reference annotation of view 0 (rendered classes)
        pipe = default_pipe()
        cls_true = np.where(self.is_fruit, SC.TARGET, SC.CLASS_IDS["leaf"])
        grid = make_grid_transform(H, W, 16)
        pre = dict(preprocessing_record(cfg), scale=1)
        from PIL import Image
        for k, cam in enumerate(cams):
            img = os.path.join(self.dataset, "images", cam.image_name)
            Image.fromarray(np.full((H, W, 3), 40 + 10 * k, np.uint8)).save(img)
            lab = render_label_map(cam, gs, pipe, cls_true, min_weight=0.5)
            lab = np.where(lab < 0, SC.CLASS_IDS["background"], lab)
            cov, _ = token_class_coverage(lab, 4, grid)
            tok = np.zeros((grid.grid_h * grid.grid_w, D), np.float32)
            axis_of_class = np.array([2, 0, 1, 3])            # class id -> toy axis (bg e2, fruit e0, leaf e1, wood e3)
            tok[np.arange(len(tok)), axis_of_class[np.argmax(cov, axis=1)]] = 1.0
            tok += rng.normal(0, 0.03, tok.shape).astype(np.float32)
            tok /= np.linalg.norm(tok, axis=1, keepdims=True)
            write_feature_map(self.out, FeatureMap(cam.image_name, tok.reshape(grid.grid_h, grid.grid_w, D),
                                                   token_validity(grid), grid, VISUAL_SPACE_ID,
                                                   {"backend": "synthetic"}), sha256_file(img), pre)
            if k == 0:
                self.ref_image = img
                self.ref_label = os.path.join(self.dataset, "masks", "reference_labels.png")
                Image.fromarray(lab.astype(np.uint8)).save(self.ref_label)
        write_json(os.path.join(self.out, "features", VISUAL_SPACE_ID.replace("/", "_"), "index.json"),
                   {"space_id": VISUAL_SPACE_ID, "encoder": {"backend": "synthetic", "arch": "synthetic_toy",
                                                              "weights": ""}})
        self.torch = torch

    def tearDown(self):
        for m, k, f in self.saved:
            setattr(m, k, f)
        shutil.rmtree(self.tmp)

    def _cfg(self, *extra):
        from fruit3dgspp.config import load_config
        return load_config(None, self.cfg_overrides + list(extra))

    def _one_shot(self, head="token_render"):
        import json
        return self._cfg("semantic_field.reference.mode=registered_view",
                         "semantic_field.reference.image_path={}".format(json.dumps(self.ref_image)),
                         "semantic_field.reference.label_path={}".format(json.dumps(self.ref_label)),
                         "semantic_field.reference.source=synthetic fixture rendering",
                         "semantic_field.head.mode={}".format(head))

    def test_zero_shot_field_and_blocked_without_text(self):
        from fruit3dgspp.object_extraction import load_semantic, stage_semantic_fit
        r = stage_semantic_fit(self.dataset, self.geometry, self.out, self.cfg)
        self.assertEqual(r["status"], "DONE", r)
        self.assertEqual(r["mask_files_opened"], [])
        sem, rec = load_semantic(self.out, r["semantic_id"])
        cls = sem["class"]
        ok = self.valid
        self.assertGreater(np.mean(cls[ok & self.is_fruit] == 1), 0.95)
        self.assertGreater(np.mean(cls[ok & ~self.is_fruit] == 2), 0.95)
        self.assertTrue(np.all(cls[~ok] == -1))                         # unsupported stays unknown
        self.assertEqual(rec["tau_source"], "dino.txt trained logit scale")
        self.assertIsNone(rec["reference"])
        # same id with other settings is refused; missing text blocks explicitly
        with self.assertRaises(ValueError):
            stage_semantic_fit(self.dataset, self.geometry, self.out, self._cfg("semantic_field.min_margin=0.2"),
                               r["semantic_id"])
        shutil.rmtree(os.path.join(self.out, "text"))
        b = stage_semantic_fit(self.dataset, self.geometry, self.out, self.cfg)
        self.assertEqual(b["status"], "BLOCKED")
        self.assertIn("encode-classes --class-set semantic_field", b["reason"])

    def test_zero_shot_on_a_finer_feature_scale(self):
        """semantic_field.feature_scale=2 scores the ".local2" lifted field with the (scale-free) text vectors."""
        from fruit3dgspp import reconstruction as R
        from fruit3dgspp.contracts import GaussianFeatureField
        from fruit3dgspp.features.encoders import VISUAL_SPACE_ID, scale_space_id
        from fruit3dgspp.io import read_lifted_field, write_lifted_field
        from fruit3dgspp.object_extraction import load_semantic, stage_semantic_fit
        g_hash, c_hash = R.geometry_hash(self.gs), R.cameras_hash(self.cams)
        base = read_lifted_field(self.out, VISUAL_SPACE_ID)
        F2 = np.array(base.features, np.float32)[:, [1, 0] + list(range(2, base.features.shape[1]))]  # fruit <-> leaf
        local = scale_space_id(VISUAL_SPACE_ID, 2)
        write_lifted_field(self.out, GaussianFeatureField(F2, base.support, base.n_views, base.dispersion, base.valid,
                                                          local, g_hash, c_hash, meta=dict(base.meta),
                                                          best_view=base.best_view))
        r = stage_semantic_fit(self.dataset, self.geometry, self.out,
                               self._cfg("features.scales=[1,2]", "semantic_field.feature_scale=2"))
        self.assertEqual(r["status"], "DONE", r)
        sem, rec = load_semantic(self.out, r["semantic_id"])
        self.assertEqual(rec["space_id"], local)
        ok = self.valid
        # the swapped local field decides: fruit Gaussians come out leaf, leaf Gaussians fruit
        self.assertGreater(np.mean(sem["class"][ok & self.is_fruit] == 2), 0.95)
        self.assertGreater(np.mean(sem["class"][ok & ~self.is_fruit] == 1), 0.95)
        g = stage_semantic_fit(self.dataset, self.geometry, self.out, self._cfg("features.scales=[1,2]"))
        self.assertEqual(load_semantic(self.out, g["semantic_id"])[1]["space_id"], VISUAL_SPACE_ID)
        self.assertNotEqual(g["semantic_id"], r["semantic_id"])

    def test_one_shot_head_render_loss_and_objects(self):
        from fruit3dgspp import reconstruction as R
        from fruit3dgspp.object_extraction import load_semantic, stage_evaluate_3d, stage_object_extract, \
            stage_semantic_fit
        from fruit3dgspp.io import read_json
        g0 = R.geometry_hash(self.gs)
        cfg = self._one_shot()
        r = stage_semantic_fit(self.dataset, self.geometry, self.out, cfg)
        self.assertEqual(r["status"], "DONE", r)
        self.assertEqual(r["mask_files_opened"], [])                        # strict audit inside the stage
        self.assertEqual(r["reference_label_files_opened"], [self.ref_label])   # the declared exception
        sem, rec = load_semantic(self.out, r["semantic_id"])
        self.assertEqual(rec["reference"]["camera"], self.cams[0].image_name)  # identified by image bytes
        self.assertFalse(rec["reference"]["verified"])
        head = rec["head"]
        self.assertEqual(head["trainable_parameters"], 4 * 8 + 4)
        self.assertGreater(head["render_support"]["eligible_pixels"], 0)
        self.assertGreater(int(sem["directly_supervised"].sum()), 0)
        self.assertTrue(all("val_render" in h for h in head["history"]))
        self.assertEqual(R.geometry_hash(self.gs), g0)                     # frozen geometry
        self.assertGreater(np.mean(sem["class"][self.valid & self.is_fruit] == 1), 0.95)
        # every backend on the same field
        results = {}
        for backend in ("legacy_cc", "boundary_cc", "graph_cut", "joint"):
            o = stage_object_extract(self.dataset, self.geometry, self.out, self._cfg_backend(backend),
                                     r["semantic_id"])
            self.assertEqual(o["status"], "DONE", (backend, o))
            self.assertEqual(o["mask_files_opened"], [])
            results[backend] = o
        oj = results["joint"]
        self.assertEqual(oj["predicted_unique_objects"], 2)
        odir = oj["output_dir"]
        objs = read_json(os.path.join(odir, "objects.json"))
        self.assertIn("NOT validated", objs["units"])
        lab = np.load(os.path.join(odir, "object_labels.npz"))["instance_id"]
        self.assertTrue(np.all(lab[~self.is_fruit] == -1))
        for ob in objs["objects"]:
            ids = np.asarray(ob["gaussian_ids"])
            owners = np.unique(self.owner[ids])
            self.assertEqual(len(owners), 1)                                # one physical sphere per object
            c = np.asarray(ob["physical_center_estimate"])
            self.assertLess(np.linalg.norm(c - CENTERS[owners[0]]), 0.05)
            self.assertIn("non_metric", ob["flags"])
            self.assertIsNotNone(ob["free_space"])
            self.assertEqual(set(ob["visibility_per_camera"]), {c.image_name for c in self.cams})
            from plyfile import PlyData
            self.assertEqual(len(PlyData.read(ob["fruit_ply"]).elements[0].data), len(ids))
        from plyfile import PlyData
        full = PlyData.read(os.path.join(odir, "scene_labeled.ply")).elements[0].data
        self.assertEqual(len(full), self.N)                                  # background kept
        np.testing.assert_array_equal(full["instance_id"], lab)
        self.assertTrue(os.path.exists(os.path.join(odir, "graph", "roi_edges.ply")))
        hyp = read_json(os.path.join(odir, "hypotheses.json"))
        self.assertGreaterEqual(len(hyp["initial_hypotheses"]), len(hyp["final_hypotheses"]))   # alternatives kept
        z = np.load(os.path.join(odir, "object_labels.npz"))
        self.assertTrue(np.all(z["fragment"][lab >= 0] >= 0))
        self._viewer_check(odir, objs)
        self.assertEqual(len(os.listdir(os.path.join(odir, "views"))), 2)
        for b in ("legacy_cc", "boundary_cc", "graph_cut"):
            self.assertEqual(results[b]["predicted_unique_objects"], 2, b)
        # evaluate-3d: NOT_EVALUATED without a reference; agreement with a synthetic 3D reference otherwise
        e = stage_evaluate_3d(self.out, self.cfg, oj["object_id"])
        m = read_json(os.path.join(odir, "metrics_3d.json"))
        self.assertEqual((e["status"], m["status"]), ("DONE", "NOT_EVALUATED"))
        gt = os.path.join(self.tmp, "gt3d")
        os.makedirs(gt)
        from fruit3dgspp.io import write_json
        write_json(os.path.join(gt, "provenance.json"), {"evaluation_only": True, "verified": False,
                                                          "source": "synthetic fixture"})
        np.savez(os.path.join(gt, "gt_3d.npz"), instance=self.owner, geometry_hash=objs["geometry_hash"])
        write_json(os.path.join(gt, "gt_centers.json"), {"centers": CENTERS.tolist(), "metric": False})
        stage_evaluate_3d(self.out, self.cfg, oj["object_id"], gt)
        m = read_json(os.path.join(odir, "metrics_3d.json"))
        self.assertEqual(m["status"], "EVALUATED")
        self.assertIn("UNVERIFIED", m["reference_status"])
        self.assertEqual(m["instances_3d"]["tp"], 2)
        self.assertEqual(m["centers_fitted"]["matched"], 2)
        self.assertEqual(m["centers_fitted"]["at_tolerance"]["0.05"]["tp"], 2)

    def _viewer_check(self, odir, objs):
        """tools/view_objects.py without a window: load, colour every mode, build the boxes."""
        import sys
        sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(
            os.path.abspath(__file__)))), "tools"))
        import view_objects as VO
        from fruit3dgspp.visualization import OBJECT_VIEW_MODES, object_point_colors
        data, rec = VO.load_scene(odir)
        self.assertEqual(len(data["xyz"]), self.N)
        for mode in OBJECT_VIEW_MODES:
            c = object_point_colors(mode, data, np.zeros((4, 3), np.uint8), [255, 0, 255])
            self.assertEqual(c.shape, (self.N, 3))
            self.assertTrue(np.all((c >= 0) & (c <= 1)))
        self.assertEqual(len(VO.box_linesets(rec["objects"], "observed_surface_obb", lambda k: (1, 0, 0))), 2)
        self.assertEqual(len(VO.box_linesets(rec["objects"], "inferred_shape_box", lambda k: (1, 1, 1))),
                         sum(o["inferred_shape_box"] is not None for o in objs["objects"]))

    def _cfg_backend(self, backend):
        return self._cfg("object_segmentation.backend={}".format(backend))


if __name__ == "__main__":
    unittest.main()
