"""Labelled-image prompts on SYNTHETIC inputs (fixtures, not real results).

* label image decoding: class values, rest label, ignore values, refused inputs;
* token class coverage against a brute-force footprint count (stretch and pad grids);
* sample selection (purity, strict majority, invalid tokens);
* spherical k-means: determinism, recovery of separated clusters, small-n cases;
* prototypes: prefixed labels, target / competitor split, explicit failures;
* margin_scores with query.target_reduce max vs mean;
* config validation and CLI wiring;
* stage integration on the synthetic run folder of test_stages: encode-image-prompt
  (label file recorded, strict audit otherwise), query --image-prompt, instances, and
  evaluate scoring the prompt view in its own split, excluded from the aggregate.
"""
import os
import tempfile
import unittest

import numpy as np

import _setup  # noqa: F401
from fruit3dgspp.config import load_config
from fruit3dgspp.features import visual_prompt as VP
from fruit3dgspp.features.grid import make_grid_transform, pixel_token_index


def _png(path, a, mode=None):
    """Write array `a` as a PNG (optionally forcing a PIL mode)."""
    from PIL import Image
    os.makedirs(os.path.dirname(path), exist_ok=True)
    (Image.fromarray(a, mode) if mode else Image.fromarray(a)).save(path)


class LabelImageTests(unittest.TestCase):

    def test_values_rest_ignore_and_refusals(self):
        a = np.array([[0, 255, 7], [255, 3, 0]], np.uint8)
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "l.png")
            _png(p, a)
            lab, names = VP.read_label_image(p, {"fruit": [1, 255], "leaf": [3]}, "background", [7])
            self.assertEqual(names, ["fruit", "leaf", "background"])
            np.testing.assert_array_equal(lab, [[2, 0, -1], [0, 1, 2]])
            lab, names = VP.read_label_image(p, {"fruit": [255]}, "", [])
            self.assertEqual(names, ["fruit"])
            np.testing.assert_array_equal(lab, [[-1, 0, -1], [0, -1, -1]])
            with self.assertRaises(ValueError):
                VP.read_label_image(p, {"fruit": [255], "leaf": [255]}, "background")
            with self.assertRaises(ValueError):
                VP.read_label_image(p, {"fruit": [255]}, "fruit")
            rgb = os.path.join(d, "rgb.png")
            _png(rgb, np.zeros((2, 3, 3), np.uint8))
            with self.assertRaises(ValueError):
                VP.read_label_image(rgb, {"fruit": [255]}, "background")


class CoverageTests(unittest.TestCase):

    def _brute(self, labels, grid, C):
        idx = pixel_token_index(grid, *labels.shape)
        T = grid.grid_h * grid.grid_w
        cov = np.zeros((T, C))
        for t in range(T):
            m = idx == t
            for c in range(C):
                cov[t, c] = (labels[m] == c).sum() / max(m.sum(), 1)
        return cov

    def test_matches_brute_force(self):
        rng = np.random.default_rng(1)
        for (h, w, fit, long_side) in ((48, 64, "stretch", 0), (50, 70, "stretch", 64), (50, 70, "pad", 64)):
            grid = make_grid_transform(h, w, 16, long_side=long_side, fit=fit)
            labels = rng.integers(-1, 3, (h, w))
            cov, count = VP.token_class_coverage(labels, 3, grid)
            np.testing.assert_allclose(cov, self._brute(labels, grid, 3))
            self.assertEqual(int(count.sum()), int((pixel_token_index(grid, h, w) >= 0).sum()))

    def test_shape_mismatch_refused(self):
        grid = make_grid_transform(32, 32, 16)
        with self.assertRaises(ValueError):
            VP.token_class_coverage(np.zeros((16, 32), np.int64), 2, grid)

    def test_assign_purity_majority_valid(self):
        cov = np.array([[0.9, 0.1], [0.5, 0.5], [0.4, 0.3], [0.2, 0.8], [1.0, 0.0]])
        valid = np.array([True, True, True, True, False])
        np.testing.assert_array_equal(VP.assign_tokens(cov, valid, 0.5), [0, -1, -1, 1, -1])
        np.testing.assert_array_equal(VP.assign_tokens(cov, valid, 0.85), [0, -1, -1, -1, -1])
        with self.assertRaises(ValueError):
            VP.assign_tokens(cov, valid, 0.0)
        # per-class purity: competitors (class 1) only from tokens without any class-0 pixel
        cov2 = np.array([[0.0, 1.0], [0.3, 0.7], [0.6, 0.4]])
        np.testing.assert_array_equal(VP.assign_tokens(cov2, np.ones(3, bool), [0.5, 1.0]), [1, -1, 0])
        # target precedence: a 30 % target token becomes a target sample
        np.testing.assert_array_equal(VP.assign_tokens(cov2, np.array([True, True, False]), [0.25, 1.0], 0),
                                      [1, 0, -1])


class KMeansPrototypeTests(unittest.TestCase):

    def test_kmeans_recovers_clusters_deterministically(self):
        rng = np.random.default_rng(0)
        centres = np.eye(6)[:3]
        x = np.concatenate([c + rng.normal(0, 0.05, (40, 6)) for c in centres])
        C1, a1, s1 = VP.spherical_kmeans(x, 3, seed=5)
        C2, a2, _ = VP.spherical_kmeans(x, 3, seed=5)
        np.testing.assert_array_equal(a1, a2)
        np.testing.assert_allclose(C1, C2)
        self.assertEqual(sorted(s1.tolist()), [40, 40, 40])
        self.assertTrue(np.all(np.max(C1 @ centres.T, axis=0) > 0.99))
        np.testing.assert_allclose(np.linalg.norm(C1, axis=1), 1.0)

    def test_small_cases(self):
        x = np.array([[1.0, 0, 0], [0, 2.0, 0]])
        C, a, s = VP.spherical_kmeans(x, 5, seed=0)
        np.testing.assert_allclose(C, [[1, 0, 0], [0, 1, 0]])
        C, _, s = VP.spherical_kmeans(x, 1, seed=0)
        np.testing.assert_allclose(C, [[2 ** -0.5, 2 ** -0.5, 0]])
        with self.assertRaises(ValueError):
            VP.spherical_kmeans(np.zeros((0, 3)), 2, seed=0)

    def test_build_prototypes_labels_and_failures(self):
        rng = np.random.default_rng(2)
        samples = {"fruit": rng.normal(size=(10, 4)), "background": rng.normal(size=(30, 4))}
        p = VP.build_prototypes(samples, ["fruit", "background"], "fruit", 1, 3, seed=0, prefix="vp_x")
        self.assertEqual(p["targets"], ["vp_x/fruit.0"])
        self.assertEqual(p["competitors"], ["vp_x/background.{}".format(j) for j in range(3)])
        self.assertEqual(p["vectors"].shape, (4, 4))
        self.assertEqual(p["classes"]["background"]["samples"], 30)
        with self.assertRaises(ValueError):
            VP.build_prototypes({"fruit": np.zeros((0, 4)), "background": samples["background"]},
                                ["fruit", "background"], "fruit", 1, 3, seed=0)
        with self.assertRaises(ValueError):
            VP.build_prototypes({"fruit": samples["fruit"]}, ["fruit", "background"], "fruit", 1, 3, seed=0)
        self.assertNotEqual(VP.make_prompt_id(["a"], ["b"], {"k": 1}), VP.make_prompt_id(["a"], ["b"], {"k": 2}))


class QueryReduceConfigCliTests(unittest.TestCase):

    def test_margin_target_reduce(self):
        from fruit3dgspp.features.query import margin_scores
        cos = np.array([[0.9, 0.1, 0.5], [0.2, 0.6, 0.5]], np.float32)
        q = dict(load_config(None)["query"], margin_temperature=0.1)
        mean = margin_scores(cos, np.ones(2, bool), np.full(2, 3), [0, 1], [2], q)
        mx = margin_scores(cos, np.ones(2, bool), np.full(2, 3), [0, 1], [2], dict(q, target_reduce="max"))
        np.testing.assert_allclose(mean["margin"], [0.0, -0.1], atol=1e-6)
        np.testing.assert_allclose(mx["margin"], [0.4, 0.1], atol=1e-6)

    def test_config_validation(self):
        c = load_config(None)
        self.assertEqual(c["query"]["target_reduce"], "mean")
        self.assertEqual(c["visual_prompt"]["classes"], [{"name": "fruit", "values": [1, 255]}])
        for bad in ("query.target_reduce=median", "visual_prompt.min_purity=0", "visual_prompt.target=leaf",
                    "visual_prompt.classes=[{name: fruit}]", "visual_prompt.rest_label=fruit",
                    "visual_prompt.other_prototypes=0", "visual_prompt.other_min_purity=1.5"):
            with self.assertRaises(ValueError, msg=bad):
                load_config(None, [bad])
        load_config(None, ["visual_prompt.target=background"])
        root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        c = load_config(os.path.join(root, "configs", "fruit3dgspp", "visual_prompt.yaml"))
        self.assertEqual((c["query"]["target_reduce"], c["features"]["scales"]), ("max", [1]))

    def test_cli(self):
        import run_fruit3dgspp as R
        a = R.parse_args(["encode-image-prompt", "--out", "O", "--prompt-image", "a.png", "b.png",
                          "--prompt-mask", "ma.png", "mb.png"])
        self.assertEqual((a.prompt_image, a.prompt_mask), (["a.png", "b.png"], ["ma.png", "mb.png"]))
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaises(SystemExit) as e:
                R.main(["query", "--dataset", d, "--geometry", d, "--out", d])
            self.assertIn("--image-prompt", str(e.exception))
            with self.assertRaises(SystemExit) as e:
                R.main(["query", "--dataset", d, "--geometry", d, "--out", d, "--image-prompt", "vp_1",
                        "--prompt", "lemon"])
            self.assertIn("not both", str(e.exception))
            with self.assertRaises(SystemExit):
                R.main(["encode-image-prompt", "--out", d, "--prompt-image", "a.png"])


class StageTests(unittest.TestCase):
    """encode-image-prompt -> query -> instances -> evaluate on the synthetic run folder of
    test_stages (lifted toy space: fruit ~ e0, leaf ~ e1). The prompt image's cached tokens
    are synthetic too: fruit-labelled tokens ~ e0, the rest ~ e1 (+ noise)."""

    def setUp(self):
        try:
            import plyfile  # noqa: F401
            import torch  # noqa: F401
        except ImportError:
            self.skipTest("legacy env")
        from test_stages import StageRegressionTests
        StageRegressionTests.setUp(self)
        from fruit3dgspp import pipeline as P
        from fruit3dgspp.contracts import FeatureMap
        from fruit3dgspp.features.encoders import VISUAL_SPACE_ID
        from fruit3dgspp.features.extract import preprocessing_record
        from fruit3dgspp.io import sha256_file, write_feature_map
        cams = self.cams
        for c in cams:
            c.image_height, c.image_width = 32, 48
        self.saved.append((P, "_view_split", P._view_split))
        P._view_split = lambda scene, cfg: (cams, [], {"heldout": []})
        self.cfg = load_config(None, ["features.language_patch_source=backbone", "query.score_mode=margin_sigmoid",
                                      "query.target_reduce=max", "query.positive_margin=0.0",
                                      "semantic.diffusion=false", "instances.method=connected_components",
                                      "instances.min_cluster_size=20", "visual_prompt.other_prototypes=2"])
        # prompt = the first camera's image (a "registered view": cached tokens are reused)
        self.prompt_name = cams[0].image_name
        img = os.path.join(self.dataset, "images", self.prompt_name)
        _png(img, np.full((32, 48, 3), 100, np.uint8), "RGB")
        lab = np.zeros((32, 48), np.uint8)
        lab[:16, :32] = 255                                    # two fruit tokens (grid 2 x 3, patch 16)
        self.mask = os.path.join(self.dataset, "masks", "prompt_labels.png")
        _png(self.mask, lab)
        grid = make_grid_transform(32, 48, 16)
        rng = np.random.default_rng(3)
        tok = np.tile(np.array([0.1, 1.0, 0.0], np.float32), (2, 3, 1))
        tok[0, :2] = [1.0, 0.1, 0.0]
        tok += rng.normal(0, 0.02, tok.shape).astype(np.float32)
        tok /= np.linalg.norm(tok, axis=-1, keepdims=True)
        write_feature_map(self.out, FeatureMap(self.prompt_name, tok, np.ones((2, 3), bool), grid, VISUAL_SPACE_ID,
                                               {"backend": "synthetic"}),
                          sha256_file(img), dict(preprocessing_record(self.cfg), scale=1))
        self.img = img

    def tearDown(self):
        from test_stages import StageRegressionTests
        StageRegressionTests.tearDown(self)

    def test_prompt_query_instances_evaluate(self):
        from fruit3dgspp import pipeline as P
        r = P.stage_encode_image_prompt(self.out, self.cfg, [self.img], [self.mask])
        self.assertEqual(r["status"], "DONE", r)
        self.assertEqual(r["mask_files_opened"], [])                     # strict audit around the features
        self.assertEqual(r["prompt_label_files_opened"], [self.mask])     # the declared label input, recorded
        self.assertEqual(r["feature_sources"], ["cache"])
        pid = r["prompt_id"]
        self.assertEqual(len(r["targets"]), 1)
        self.assertEqual(len(r["competitors"]), 2)
        rec = P.load_image_prompt(self.out, pid)
        self.assertEqual(rec["images"][0]["samples"], {"fruit": 2, "background": 4})
        self.assertEqual(rec["images"][0]["fit_on_prompt_tokens"]["iou"], 1.0)
        self.assertTrue(os.path.exists(os.path.join(self.out, "prompts", pid, os.path.splitext(self.prompt_name)[0]
                                                    + "_prompt.png")))
        # same inputs and settings -> same id; other settings -> other id
        r2 = P.stage_encode_image_prompt(self.out, self.cfg, [self.img], [self.mask])
        self.assertEqual(r2["prompt_id"], pid)
        # an explicit id already holding another prompt is refused (no stale prototypes under a reused name)
        other = load_config(None, ["features.language_patch_source=backbone", "visual_prompt.other_prototypes=1"])
        with self.assertRaises(ValueError):
            P.stage_encode_image_prompt(self.out, other, [self.img], [self.mask], prompt_id=pid)
        q = P.stage_query(self.dataset, self.geometry, self.out, self.cfg, [], [], image_prompt=pid)
        self.assertEqual(q["status"], "DONE", q)
        self.assertEqual(q["query_id"], pid)
        self.assertEqual(q["mask_files_opened"], [])
        qj = P.read_json(os.path.join(self.out, "queries", pid, "query.json"))
        self.assertEqual((qj["prompt_source"], qj["prompt_images"]), (VP.PROMPT_SOURCE, [self.prompt_name]))
        raw = np.load(os.path.join(self.out, "queries", pid, "raw_relevance.npz"))
        ok = np.isfinite(raw["margin"])
        np.testing.assert_array_equal(raw["margin"][ok] >= 0, self.is_fruit[ok])   # nearest prototype
        ri = P.stage_instances(self.dataset, self.geometry, self.out, self.cfg, pid)
        self.assertEqual(ri["status"], "DONE", ri)
        lab = np.load(os.path.join(self.out, "queries", pid, "instance_labels.npz"))["instance_id"]
        self.assertTrue((lab[~self.is_fruit] == -1).all())
        self.assertEqual(len(np.unique(lab[lab >= 0])), 2)
        # evaluate: rendering replaced by fixed maps (GT = left half fruit; prediction = left half)
        import fruit3dgspp.visualization as V
        import fruit3dgspp.features.lifting as L
        gt = os.path.join(self.tmp, "gt")
        for c in self.cams:
            g = np.zeros((32, 48), np.uint8)
            g[:, :24] = 1
            _png(os.path.join(gt, "semantic", os.path.splitext(c.image_name)[0] + ".png"), g)
        P.write_json(os.path.join(gt, "provenance.json"), {"evaluation_only": True, "verified": False})
        pred = np.zeros((32, 48), np.float32)
        pred[:, :24] = 1
        saved = [(V, "render_scalar", V.render_scalar), (L, "default_pipe", L.default_pipe)]
        V.render_scalar = lambda cam, g, pipe, v, k, min_known=0.05: (pred.copy(), None, None)
        L.default_pipe = lambda: None
        try:
            os.remove(os.path.join(self.out, "queries", pid, "instance_labels.npz"))   # semantic metrics only
            e = P.stage_evaluate(self.dataset, self.geometry, self.out, self.cfg, pid, gt)
        finally:
            for m, k, f in saved:
                setattr(m, k, f)
        self.assertEqual(e["status"], "DONE")
        self.assertFalse(os.path.exists(os.path.join(self.out, "metrics.json")))    # version-1 file untouched
        mall = P.read_json(P.metrics_path(self.out))["queries"][pid]
        self.assertEqual(mall["evaluation_version"], "2")
        self.assertEqual(mall["view_identity"]["prompt_views_by_hash"], [self.prompt_name])
        m2 = mall["2d"]
        splits = {v["image_name"]: v["split"] for v in m2["views"]}
        self.assertEqual(splits[self.prompt_name], "prompt")
        self.assertEqual(sum(s == "prompt" for s in splits.values()), 1)
        self.assertEqual(m2["aggregate"]["semantic_2d_raw"]["views"], len(self.cams) - 1)
        self.assertEqual(m2["aggregate_by_split"]["prompt"]["semantic_2d_raw"]["views"], 1)
        self.assertAlmostEqual(m2["aggregate"]["semantic_2d_raw"]["iou_pooled"], 1.0)

    def test_query_refuses_unsupported_settings(self):
        from fruit3dgspp import pipeline as P
        pid = P.stage_encode_image_prompt(self.out, load_config(None, [
            "visual_prompt.target_prototypes=2", "features.language_patch_source=backbone"]),
            [self.img], [self.mask])["prompt_id"]
        for bad in (["query.target_reduce=mean"], ["features.scales=[1,2]", "query.target_reduce=max"],
                    ["query.score_mode=softmax", "query.target_reduce=max"]):
            cfg = load_config(None, ["query.score_mode=margin_sigmoid"] + bad)
            with self.assertRaises(ValueError, msg=bad):
                P.stage_query(self.dataset, self.geometry, self.out, cfg, [], [], image_prompt=pid)
        with self.assertRaises(ValueError):
            P.stage_query(self.dataset, self.geometry, self.out, self.cfg, ["lemon"], [], image_prompt=pid)
        with self.assertRaises(FileNotFoundError):
            P.stage_query(self.dataset, self.geometry, self.out, self.cfg, [], [], image_prompt="vp_missing")


if __name__ == "__main__":
    unittest.main()
