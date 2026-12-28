"""propose-regions -> object-extract --backend mcm on a SYNTHETIC rasterized scene (fixture, not results).

Scene (reconstruction units): three same-species "lemons" (radius 0.35; two almost touching at x = -/+0.36,
gap 0.02, one apart at y = 1.1), a green "leaf" plane below and a brown "wood" branch in front, as a real
GaussianModel loaded from a PLY written here and seen by eight production Camera look-at views. Only
load_frozen_scene is replaced. Lifted features, text vectors and cached tokens are hand-made in a toy 8-d
space (fruit ~ e0, leaf ~ e1, background ~ e2, wood ~ e3). The camera images are the scene's own RGB
renders (so LoG edges exist). SAM is replaced by a FAKE generator returning, per image, masks rendered from
the fixture's own instance labels, plus a nested parent over the two touching fruits, a tiny sub-part and
(in one view) one fruit split into two fragments: injected proposals, never real SAM output.
"""
import os
import shutil
import tempfile
import types
import unittest

import numpy as np

import _setup  # noqa: F401
from test_lifting import HAVE_FEATURES

R_FRUIT = 0.35
CENTERS = np.array([[-0.36, 0.0, 0.0], [0.36, 0.0, 0.0], [0.0, 1.1, 0.0]])
H, W = 96, 128


def _scene(seed=0):
    """(means, rgb, owner: fruit k >= 0, -1 leaf, -2 wood) of the synthetic scene."""
    rng = np.random.default_rng(seed)
    pts, owner = [], []
    for k, c in enumerate(CENTERS):
        v = rng.normal(size=(500, 3))
        v /= np.linalg.norm(v, axis=1, keepdims=True)
        pts.append(c + R_FRUIT * v)
        owner.append(np.full(500, k))
    leaf = np.c_[rng.uniform(-1.8, 1.8, 1200), rng.uniform(-1.3, 2.3, 1200), np.full(1200, -0.6)]
    t = rng.uniform(-1.6, 1.6, 300)
    a = rng.uniform(0, 2 * np.pi, 300)
    wood = np.c_[t, -0.75 + 0.05 * np.cos(a), 0.45 + 0.05 * np.sin(a)]
    means = np.concatenate(pts + [leaf, wood])
    owner = np.concatenate(owner + [np.full(1200, -1), np.full(300, -2)])
    rgb = np.where((owner >= 0)[:, None], [1.0, 0.85, 0.1],
                   np.where((owner == -1)[:, None], [0.15, 0.6, 0.2], [0.45, 0.3, 0.15]))
    return means, rgb, owner


class FakeSam(object):
    """FAKE SAM (synthetic): proposals looked up by the image bytes they were rendered for."""

    def __init__(self, table):
        self.table = table

    def generate(self, rgb):
        import hashlib
        return [{"segmentation": m, "predicted_iou": 0.95, "stability_score": 0.97, "crop_box": [0, 0, W, H],
                 "point_coords": [[0.0, 0.0]]} for m in self.table[hashlib.sha1(rgb.tobytes()).hexdigest()]]


@unittest.skipUnless(HAVE_FEATURES, "needs CUDA and the rebuilt rasterizer")
class McmFixture(unittest.TestCase):
    """SYNTHETIC rasterized scene shared by the GPU extraction tests (no test of its own): three toy lemons,
    two touching, a leaf plane, a branch, toy 8-d features and FAKE SAM proposals."""

    def setUp(self):
        """Build the synthetic scene, cameras, features and fake SAM table in a temporary folder."""
        import hashlib
        import torch
        from PIL import Image
        from scene.gaussian_model import GaussianModel
        from test_object_extraction import _look_at_camera, _write_ply
        from fruit3dgspp import reconstruction as R
        from fruit3dgspp import visualization as Vz
        from fruit3dgspp.config import load_config
        from fruit3dgspp.contracts import FeatureMap, GaussianFeatureField
        from fruit3dgspp.features import mcm_regions as MR
        from fruit3dgspp.features.encoders import VISUAL_SPACE_ID
        from fruit3dgspp.features.extract import preprocessing_record
        from fruit3dgspp.features.grid import make_grid_transform, token_validity
        from fruit3dgspp.features.lifting import default_pipe
        from fruit3dgspp.features.visual_prompt import token_class_coverage
        from fruit3dgspp.io import sha256_file, write_feature_map, write_json, write_lifted_field
        from fruit3dgspp.reasoning import semantic_classes as SC
        self.tmp = tempfile.mkdtemp()
        self.dataset, self.geometry = os.path.join(self.tmp, "dataset"), os.path.join(self.tmp, "model")
        self.out = os.path.join(self.tmp, "run")
        for d in ("images", "masks", "sparse/0"):
            os.makedirs(os.path.join(self.dataset, d))
        with open(os.path.join(self.dataset, "masks", "IMG_0000.png"), "w") as f:
            f.write("must never be opened")
        self.means, rgb, self.owner = _scene()
        self.N = len(self.means)
        ply = os.path.join(self.geometry, "point_cloud", "iteration_1", "point_cloud.ply")
        _write_ply(ply, self.means, rgb)
        gs = GaussianModel(0)
        gs.load_ply(ply)
        self.gs = gs
        dirs = [[0, -3.2, 2.4], [3.0, -1.6, 2.2], [-3.0, -1.6, 2.2], [0, 3.6, 2.6], [2.2, 2.6, 2.8],
                [-2.2, 2.6, 2.8], [0.3, 0.4, 4.0], [1.5, -2.8, 3.0]]
        cams = [_look_at_camera(np.array(c) + [0, 0.4, 0], "IMG_{:04d}.png".format(k), k) for k, c in enumerate(dirs)]
        self.cams = cams
        self.saved = [(R, "load_frozen_scene", R.load_frozen_scene), (MR, "import_sam", MR.import_sam),
                      (MR, "sam_generator", MR.sam_generator)]
        scene = types.SimpleNamespace(getTrainCameras=lambda scale=1.0: list(cams),
                                      getTestCameras=lambda scale=1.0: [])
        R.load_frozen_scene = lambda dataset, model_dir, iteration=-1, resolution=-1, sh_degree=3: (scene, gs, cams)
        pipe = default_pipe()
        self.ckpt = os.path.join(self.tmp, "fake_sam.pth")
        with open(self.ckpt, "wb") as f:
            f.write(b"FAKE checkpoint (synthetic test)")
        self.cfg_overrides = ["semantic_field.fruit_type=lemon", "features.language_patch_source=backbone",
                              "features.scales=[1]", "semantic_field.view_voting=false", "objects.export_views=2",
                              "object_segmentation.min_object_gaussians=30", "mcm.export_views=2",
                              "execution.debug=true",                     # panels / views / debug PLYs checked
                              "mcm.sam_checkpoint={}".format(self.ckpt), "mcm.sam_repo=\"\""]
        cfg = load_config(None, self.cfg_overrides)
        self.cfg = cfg
        # camera images = the scene's RGB renders; proposals = renders of the fixture's own labels
        cls_true = np.where(self.owner >= 0, SC.TARGET, np.where(self.owner == -1, SC.CLASS_IDS["leaf"],
                                                                  SC.CLASS_IDS["wood"]))
        inst_lab = np.where(self.owner >= 0, self.owner, np.where(self.owner == -1, 3, 4))
        grid = make_grid_transform(H, W, 16)
        pre = dict(preprocessing_record(cfg), scale=1)
        D = 8
        rng = np.random.default_rng(1)
        table = {}
        self.split_view = cams[6].image_name
        for k, cam in enumerate(cams):
            img = Vz.render_rgb(cam, gs, pipe, bg=(0.55, 0.7, 0.9))
            cam.original_image = torch.from_numpy(img).permute(2, 0, 1).float().cuda() / 255.0
            path = os.path.join(self.dataset, "images", cam.image_name)
            Image.fromarray(img).save(path)
            with Image.open(path) as im:
                key = hashlib.sha1(np.asarray(im.convert("RGB")).tobytes()).hexdigest()
            lab = Vz.render_label_map(cam, gs, pipe, inst_lab, min_weight=0.5)
            masks = [lab == v for v in range(5) if (lab == v).sum() >= 32]
            f0, f1, f2 = (lab == 0), (lab == 1), (lab == 2)
            if f0.sum() >= 32 and f1.sum() >= 32:
                masks.append(f0 | f1)                                     # nested parent of the touching pair
            if f2.sum() >= 120:
                ys, xs = np.nonzero(f2)
                tiny = np.zeros_like(f2)
                cy, cx = int(np.median(ys)), int(np.median(xs))
                tiny[cy - 3:cy + 3, cx - 3:cx + 3] = True
                masks.append(tiny & f2)                                   # tiny sub-part
                if cam.image_name == self.split_view:                     # one fruit as two fragments
                    masks = [m for m in masks if not np.array_equal(m, f2)]
                    masks += [f2 & (np.arange(W)[None] < cx), f2 & (np.arange(W)[None] >= cx)]
            table[key] = masks
            cl = Vz.render_label_map(cam, gs, pipe, cls_true, min_weight=0.5)
            cl = np.where(cl < 0, SC.CLASS_IDS["background"], cl)
            cov, _ = token_class_coverage(cl, 4, grid)
            tok = np.zeros((grid.grid_h * grid.grid_w, D), np.float32)
            tok[np.arange(len(tok)), np.array([2, 0, 1, 3])[np.argmax(cov, axis=1)]] = 1.0
            tok += rng.normal(0, 0.03, tok.shape).astype(np.float32)
            tok /= np.linalg.norm(tok, axis=1, keepdims=True)
            write_feature_map(self.out, FeatureMap(cam.image_name, tok.reshape(grid.grid_h, grid.grid_w, D),
                                                   token_validity(grid), grid, VISUAL_SPACE_ID,
                                                   {"backend": "synthetic"}), sha256_file(path), pre)
        write_json(os.path.join(self.out, "features", VISUAL_SPACE_ID.replace("/", "_"), "index.json"),
                   {"space_id": VISUAL_SPACE_ID, "encoder": {"backend": "synthetic", "arch": "synthetic_toy",
                                                              "weights": ""}})
        self.fake = FakeSam(table)
        pkg = os.path.join(self.tmp, "fake_segment_anything")
        os.makedirs(pkg)
        with open(os.path.join(pkg, "__init__.py"), "w") as f:
            f.write("# fake (synthetic test)\n")
        MR.import_sam = lambda repo="": (None, pkg)
        MR.sam_generator = lambda mc: self.fake
        # registered images for propose-regions (a tiny COLMAP text model)
        from utils.read_write_model import Camera as CCam, Image as CImage, write_model
        ims = {k + 1: CImage(id=k + 1, qvec=np.array([1.0, 0, 0, 0]), tvec=np.zeros(3), camera_id=1,
                             name=c.image_name, xys=np.zeros((0, 2)), point3D_ids=np.zeros(0, np.int64))
               for k, c in enumerate(cams)}
        write_model({1: CCam(1, "PINHOLE", W, H, np.array([100.0, 100.0, W / 2, H / 2]))}, ims, {},
                    os.path.join(self.dataset, "sparse", "0"), ext=".txt")
        # lifted toy field and verbatim four-class text vectors
        g_hash, c_hash = R.geometry_hash(gs), R.cameras_hash(cams)
        F = np.zeros((self.N, D), np.float32)
        F[np.arange(self.N), np.array([2, 0, 1, 3])[cls_true]] = 1.0          # class id -> toy axis (as tokens)
        F += rng.normal(0, 0.05, F.shape).astype(np.float32)
        F /= np.linalg.norm(F, axis=1, keepdims=True)
        write_lifted_field(self.out, GaussianFeatureField(
            F, np.full(self.N, 3.0, np.float32), np.full(self.N, 3, np.int32), np.zeros(self.N, np.float32),
            np.ones(self.N, bool), VISUAL_SPACE_ID, g_hash, c_hash, meta={"camera_order": [c.image_name for c in cams]},
            best_view=np.zeros(self.N, np.int64)))
        fam = SC.fill_prompts(cfg["semantic_field"]["prompts"], "lemon")
        prompts = SC.all_prompts(fam)
        T = np.zeros((len(prompts), D), np.float32)
        for c, axis in (("target_fruit", 0), ("leaf", 1), ("background", 2), ("wood", 3)):
            for p in fam[c]:
                T[prompts.index(p), axis] = 1.0
        T += rng.normal(0, 0.02, T.shape).astype(np.float32)
        T /= np.linalg.norm(T, axis=1, keepdims=True)
        os.makedirs(os.path.join(self.out, "text"))
        np.savez(os.path.join(self.out, "text", "classes.npz"), vectors=T)
        write_json(os.path.join(self.out, "text", "classes.json"), {"labels": prompts, "space_id": VISUAL_SPACE_ID,
                                                                     "prompts": {p: [p] for p in prompts},
                                                                     "logit_scale_exp": 50.0})

    def tearDown(self):
        """Restore the patched functions and delete the temporary folder."""
        for m, k, f in self.saved:
            setattr(m, k, f)
        shutil.rmtree(self.tmp)

    def _cfg(self, *extra):
        """Default config with the fixture overrides plus extra KEY=VALUE overrides."""
        from fruit3dgspp.config import load_config
        return load_config(None, self.cfg_overrides + list(extra))

    def _check_objects(self, o, label, strict=True):
        """Object purity against the fixture owners -> (objects.json, {owner: (object, coverage)}, mixed list).

        strict (the mcm arms): assert every object holds Gaussians of exactly one fruit and every fruit is
        at most one object. strict=False (comparators): measure only; a comparator's false merge is a result.
        """
        from fruit3dgspp.io import read_json
        objs = read_json(os.path.join(o["output_dir"], "objects.json"))
        owners, mixed = {}, []
        for ob in objs["objects"]:
            ids = np.asarray(ob["gaussian_ids"])
            own, cnt = np.unique(self.owner[ids], return_counts=True)
            if len(own) != 1 or own[0] < 0:
                mixed.append({int(a): int(b) for a, b in zip(own, cnt)})
            if strict:
                self.assertEqual(len(own), 1, (label, "object mixes", own))
                self.assertGreaterEqual(own[0], 0, (label, "non-fruit Gaussians in an object"))
                self.assertNotIn(int(own[0]), owners, (label, "fruit split into several objects"))
            if len(own) == 1:
                owners[int(own[0])] = (ob, len(ids) / float((self.owner == own[0]).sum()))
        return objs, owners, mixed


class McmExtractionTests(McmFixture):
    """MCM backend end to end on the synthetic fixture, with its comparator backends."""

    def test_mcm_backend_end_to_end_and_comparators(self):
        from fruit3dgspp import reconstruction as R
        from fruit3dgspp.features.mcm_regions import stage_propose_regions
        from fruit3dgspp.io import read_json
        from fruit3dgspp.object_extraction import stage_object_extract, stage_semantic_fit
        g0 = R.geometry_hash(self.gs)
        s = stage_semantic_fit(self.dataset, self.geometry, self.out, self.cfg)
        self.assertEqual(s["status"], "DONE", s)
        p = stage_propose_regions(self.dataset, self.out, self.cfg, s["semantic_id"])
        self.assertEqual(p["status"], "DONE", p)
        self.assertEqual(p["mask_files_opened"], [])
        rid = p["region_id"]
        results = {}
        for arm, extra in (("M2", ["mcm.local_merge=true"]), ("M1", ["mcm.local_merge=false"]),
                           ("M3", ["mcm.local_merge=true", "mcm.refine_ambiguous=true"])):
            o = stage_object_extract(self.dataset, self.geometry, self.out,
                                     self._cfg("object_segmentation.backend=mcm", "mcm.region_id={}".format(rid),
                                               *extra), s["semantic_id"])
            self.assertEqual(o["status"], "DONE", (arm, o))
            self.assertEqual(o["mask_files_opened"], [])
            self.assertEqual(len(o["generated_region_files_opened"]), len(self.cams))
            self.assertTrue(all(len(f["sha256"]) == 64 for f in o["generated_region_files_opened"]))
            results[arm] = o
        j = stage_object_extract(self.dataset, self.geometry, self.out,
                                 self._cfg("object_segmentation.backend=joint"), s["semantic_id"])
        self.assertEqual(R.geometry_hash(self.gs), g0)                           # frozen geometry
        measured = {}
        for arm, o in list(results.items()) + [("M0_joint", j)]:
            objs, owners, mixed = self._check_objects(o, arm, strict=arm.startswith("M") and arm != "M0_joint")
            measured[arm] = {"objects": objs["predicted_unique_objects"], "mixed_objects": mixed,
                             "coverage": {k: round(v[1], 3) for k, v in sorted(owners.items())}}
        print("\n[synthetic fixture, measured] {}".format(measured))
        # main arm: one object per physical fruit (touching pair separated, split fragments joined)
        o = results["M2"]
        objs, owners, _ = self._check_objects(o, "M2")
        self.assertEqual(sorted(owners), [0, 1, 2])
        # the isolated fruit keeps its visible surface; the touching pair loses the Gaussians whose only other
        # support was a composite (pair-covering) region, which votes unknown by design: purity first
        self.assertGreater(owners[2][1], 0.3)
        for k, (ob, cov) in owners.items():
            self.assertGreaterEqual(len(ob["gaussian_ids"]), 30, k)            # min_object_gaussians
            if ob["physical_center_estimate"] is not None:
                self.assertLess(np.linalg.norm(np.asarray(ob["physical_center_estimate"]) - CENTERS[k]), 0.05)
        odir = o["output_dir"]
        lab = np.load(os.path.join(odir, "object_labels.npz"))
        self.assertTrue(np.all(lab["instance_id"][self.owner < 0] == -1))
        self.assertTrue(np.all(lab["semantic_class"][lab["instance_id"] >= 0] == 1))
        # default light 3DGS exports: checkpoint records of the fruit / foreground classes only
        from plyfile import PlyData
        subs = read_json(os.path.join(odir, "objects.json"))["gaussian_subsets"]
        for name, sel in (("fruit_only.ply", lab["semantic_class"] == 1),
                          ("foreground_only.ply", np.isin(lab["semantic_class"], (1, 2, 3)))):
            v = PlyData.read(os.path.join(odir, name)).elements[0].data
            self.assertEqual(len(v), int(sel.sum()), name)
            self.assertEqual(subs[name]["gaussians"], int(sel.sum()))
            self.assertNotIn("gaussian_id", v.dtype.names)                  # original properties only
        rg = read_json(os.path.join(odir, "mcm", "regions_global.json"))
        self.assertEqual(rg["info"]["transitive_violations"], 0)
        self.assertIn("proposal-assisted", rg["info"]["note"])
        for c in rg["clusters"].values():
            if c["object_id"] is not None:
                self.assertGreaterEqual(len(c["voting_views"]), 2)                # multi-view objects only
        split = [v for v in rg["views"] if v["view"] == self.split_view][0]
        frag = [r for r in split["regions"] if r["class"] == 1 and r["object_id"] is not None]
        e = np.load(os.path.join(odir, "mcm", "association_edges.npz"))
        self.assertGreater(int((e["status"] == 1).sum()), 0)
        self.assertGreater(int((e["status"] == 2).sum()), 0)                      # touching / identical fruits
        v = np.load(os.path.join(odir, "mcm", "votes.npz"))
        self.assertEqual(len(v["instance_id"]), self.N)
        self.assertEqual(len(os.listdir(os.path.join(odir, "mcm", "views"))), 2)
        self.assertTrue(frag)
        # competitive region growing (backend mcm_grow) from the finished M2 extraction: parent cores are kept;
        # geodesic arms: objects stay pure and every fruit's coverage may only grow. The local arm is the
        # max-edge comparator of the spec: the touching pair has no hard (status 2) contact edge in this fixture,
        # so its purity is measured and printed, not asserted (a local leak is a comparator result)
        grown = {}
        for arm, extra in (("G_geodesic", ["region_growth.mode=geodesic"]), ("G_local", ["region_growth.mode=local"]),
                           ("G_geodesic_proto_prior", ["region_growth.prototype_count=1",
                                                       "region_growth.use_mcm_prior=true",
                                                       "region_growth.discover_seedless=true"])):
            g = stage_object_extract(self.dataset, self.geometry, self.out,
                                     self._cfg("object_segmentation.backend=mcm_grow",
                                               "region_growth.seed_object_id={}".format(o["object_id"]), *extra),
                                     s["semantic_id"])
            self.assertEqual(g["status"], "DONE", (arm, g))
            self.assertEqual(g["mask_files_opened"], [])
            self.assertEqual(g["parent_object_id"], o["object_id"])
            glab = np.load(os.path.join(g["output_dir"], "object_labels.npz"))
            core = lab["instance_id"] >= 0
            np.testing.assert_array_equal(glab["instance_id"][core], lab["instance_id"][core])
            strict = arm != "G_local"
            _, gown, gmixed = self._check_objects(g, arm, strict=strict)
            if strict:
                self.assertEqual(sorted(gown), [0, 1, 2])
                for k in owners:
                    self.assertGreaterEqual(gown[k][1], owners[k][1] - 1e-9, (arm, k))
            ge = np.load(os.path.join(g["output_dir"], "growth", "graph_edges.npz"))
            fin = glab["instance_id"]
            same = (fin[ge["i"]] >= 0) & (fin[ge["i"]] == fin[ge["j"]])
            self.assertFalse(np.any(same & (ge["status"] == 2) & ~(core[ge["i"]] & core[ge["j"]])), arm)
            gl = np.load(os.path.join(g["output_dir"], "growth", "labels.npz"))
            self.assertTrue(np.all(gl["final_instance"] == glab["instance_id"]))
            man = read_json(os.path.join(g["output_dir"], "growth", "manifest.json"))
            self.assertEqual(man["info"]["seedless_candidates_counted"], 0)
            grown[arm] = {"coverage": {k: round(v[1], 3) for k, v in sorted(gown.items())}, "mixed_objects": gmixed}
        print("[synthetic fixture, measured] parent M2 coverage {} -> grown {}".format(
            {k: round(v[1], 3) for k, v in sorted(owners.items())}, grown))
        with self.assertRaises(ValueError):                                       # a non-mcm parent is refused
            stage_object_extract(self.dataset, self.geometry, self.out,
                                 self._cfg("object_segmentation.backend=mcm_grow",
                                           "region_growth.seed_object_id={}".format(j["object_id"])),
                                 s["semantic_id"])
        # the old viewer loads the export unchanged
        import sys
        sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(
            os.path.abspath(__file__)))), "tools"))
        import view_objects as VO
        data, rec = VO.load_scene(odir)
        self.assertEqual(len(data["xyz"]), self.N)
        self.assertEqual(len(VO.box_linesets(rec["objects"], "observed_surface_obb", lambda k: (1, 0, 0))), 3)
        # stale inputs are refused: changed image bytes after propose-regions
        with open(os.path.join(self.dataset, "images", self.cams[0].image_name), "ab") as f:
            f.write(b"0")
        with self.assertRaises(ValueError):
            stage_object_extract(self.dataset, self.geometry, self.out,
                                 self._cfg("object_segmentation.backend=mcm", "mcm.region_id={}".format(rid),
                                           "mcm.min_overlap=0.3"), s["semantic_id"])


if __name__ == "__main__":
    unittest.main()
