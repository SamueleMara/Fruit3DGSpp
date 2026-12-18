"""3-class semantic debugger on SYNTHETIC inputs (fixtures, not real results).

* class embeddings: normalised mean of normalised verbatim prompt embeddings;
  template-encoded or missing prompts are refused.
* probabilities / confidence / entropy against direct formulas; unsupported rows.
* temperature resolution (configured vs dino.txt logit scale).
* streaming view consistency against a hand-computed example.
* summaries, NPZ / CSV / PLY exports (every field, one vertex per Gaussian).
* render_channels: rerendered probabilities are a convex combination (sum 1)
  and equal per-channel render_scalar (GPU).
* config validation, CLI wiring, verbatim filtering of _load_text.
"""
import csv
import json
import math
import os
import tempfile
import unittest

import numpy as np

import _setup  # noqa: F401
from fruit3dgspp.config import load_config
from fruit3dgspp.contracts import TextEmbeddings
from fruit3dgspp.io import read_json
from fruit3dgspp.reasoning import semantic_debug as SD
from test_lifting import HAVE_FEATURES, _camera, _random_gaussians

FAM = {"fruit": ["fruit", "lemon fruit"], "leaf": ["leaf"], "branch": ["branch", "tree branch", "woody branch"]}


def _text(rng, D=8, labels=None, prompts=None):
    """Synthetic TextEmbeddings over every FAM prompt (unnormalised on purpose)."""
    labels = labels or SD.all_prompts(FAM)
    vec = rng.normal(size=(len(labels), D)).astype(np.float32) * 3.0
    return TextEmbeddings(labels, vec, "s", prompts if prompts is not None else {l: [l] for l in labels})


class ClassEmbeddingTests(unittest.TestCase):

    def test_normalised_mean_of_normalised_prompts(self):
        rng = np.random.default_rng(0)
        t = _text(rng)
        T, fam = SD.class_embeddings(t, FAM)
        self.assertEqual(T.shape, (3, 8))
        np.testing.assert_allclose(np.linalg.norm(T, axis=1), 1.0, atol=1e-6)
        e = {l: t.vectors[i] / np.linalg.norm(t.vectors[i]) for i, l in enumerate(t.labels)}
        ref = np.mean([e[p] for p in FAM["branch"]], axis=0)
        np.testing.assert_allclose(T[2], ref / np.linalg.norm(ref), atol=1e-6)
        np.testing.assert_allclose(T[1], e["leaf"], atol=1e-6)
        self.assertEqual(fam["fruit"], FAM["fruit"])

    def test_refuses_templates_and_missing(self):
        rng = np.random.default_rng(1)
        labels = SD.all_prompts(FAM)
        pr = {l: [l] for l in labels}
        pr["leaf"] = ["a photo of a leaf."]
        with self.assertRaises(ValueError):
            SD.class_embeddings(_text(rng, labels=labels, prompts=pr), FAM)
        with self.assertRaises(ValueError):
            SD.class_embeddings(_text(rng, labels=labels[:-1]), FAM)

    def test_all_prompts_order_and_dedup(self):
        fam = {"fruit": ["a", "b"], "leaf": ["b", "c"], "branch": ["d"]}
        self.assertEqual(SD.all_prompts(fam), ["a", "b", "c", "d"])


class ProbabilityTests(unittest.TestCase):

    def test_formulas_and_unsupported(self):
        cos = np.array([[0.30, 0.20, 0.10], [0.1, 0.1, 0.1], [np.nan, np.nan, np.nan], [0.0, 0.05, 0.2]])
        tau = 0.02
        r = SD.class_probabilities(cos, tau)
        z = np.exp(cos[0] / tau - np.max(cos[0] / tau))
        p0 = z / z.sum()
        np.testing.assert_allclose(r["prob"][0], p0, rtol=1e-10)
        np.testing.assert_allclose(r["prob"][[0, 1, 3]].sum(axis=1), 1.0, atol=1e-12)
        self.assertEqual(r["predicted_class"].tolist(), [0, 0, -1, 2])
        self.assertAlmostEqual(r["confidence"][0], p0.max())
        self.assertAlmostEqual(r["entropy"][0], -np.sum(p0 * np.log(p0)))
        one_hot = SD.class_probabilities(np.array([[1.0, 0.0, 0.0]]), 0.001)
        self.assertEqual(one_hot["entropy"][0], 0.0)                         # never negative
        self.assertAlmostEqual(r["entropy"][1], math.log(3.0), places=9)      # uniform: max entropy
        self.assertAlmostEqual(r["confidence"][1], 1.0 / 3.0)
        self.assertTrue(np.all(np.isnan(r["prob"][2])) and np.isnan(r["entropy"][2]))
        self.assertEqual(r["supported"].tolist(), [True, True, False, True])

    def test_temperature(self):
        self.assertEqual(SD.resolve_temperature(0.5, 100.0)[0], 0.5)
        self.assertAlmostEqual(SD.resolve_temperature(0.0, 50.0)[0], 0.02)
        with self.assertRaises(ValueError):
            SD.resolve_temperature(0.0, None)


class ConsistencyTests(unittest.TestCase):

    def test_hand_computed_example(self):
        tau = 1.0
        pred = np.array([0, 1, -1, 2], dtype=np.int8)
        acc = SD.ViewConsistency(pred, tau)
        # view 1 observes Gaussians 0, 1; view 2 observes 0, 2
        c1 = np.array([[2.0, 0.0, 0.0], [2.0, 0.0, 0.0]])
        c2 = np.array([[0.0, 1.0, 0.0], [0.0, 0.0, 3.0]])
        acc.add([0, 1], c1, [1.0, 2.0])
        acc.add([0, 2], c2, [3.0, 1.0])
        r = acc.result()
        p1 = SD.softmax_rows(c1)
        p2 = SD.softmax_rows(c2)
        m1, m2 = SD.top2_margin(p1), SD.top2_margin(p2)
        self.assertEqual(r["num_views"].tolist(), [2, 1, 1, 0])
        # Gaussian 0 (fruit): view 1 agrees (argmax fruit), view 2 does not (leaf)
        self.assertAlmostEqual(r["agreement_rate"][0], 0.5)
        self.assertAlmostEqual(r["weighted_agreement_rate"][0], 1.0 / 4.0)     # masses 1 (agree) / 3
        self.assertAlmostEqual(r["agreement_rate"][1], 0.0)                     # leaf Gaussian, fruit view
        self.assertTrue(np.isnan(r["agreement_rate"][2]))                       # unsupported
        self.assertTrue(np.isnan(r["agreement_rate"][3]) and np.isnan(r["mean_margin"][3]))  # no view
        self.assertAlmostEqual(r["mean_margin"][0], (m1[0] + m2[0]) / 2)
        self.assertAlmostEqual(r["var_margin"][0], np.var([m1[0], m2[0]]))
        np.testing.assert_allclose(r["prob_var"][0], np.var(np.stack([p1[0], p2[0]]), axis=0), atol=1e-12)
        self.assertAlmostEqual(r["var_margin"][1], 0.0)

    def test_summary_counts(self):
        sem = SD.class_probabilities(np.array([[1, 0, 0], [0, 1, 0], [0, 1, 0], [np.nan] * 3]) * 1.0, 0.1)
        acc = SD.ViewConsistency(sem["predicted_class"], 0.1)
        acc.add([0, 1], np.array([[1.0, 0, 0], [1.0, 0, 0]]), [1, 1])
        hist, cs = SD.summary_statistics(sem, acc.result(), 3)
        self.assertEqual(hist["unsupported"], 1)
        self.assertEqual([hist["classes"][c]["count"] for c in SD.CLASS_NAMES], [1, 2, 0])
        self.assertEqual(hist["classes"]["leaf"]["views_histogram"], [1, 1, 0, 0])
        self.assertEqual(cs["all_supported"]["supported_without_retained_view"], 1)
        self.assertEqual(hist["classes"]["branch"]["confidence"]["count"], 0)
        json.dumps(hist), json.dumps(cs)


class _Field:
    """Minimal stand-in for FieldView (support / n_views only)."""

    def __init__(self, n):
        self.support = np.linspace(0, 1, n)
        self.n_views = np.arange(n)


class ExportTests(unittest.TestCase):

    def _cols(self):
        from fruit3dgspp.semantic_debugger import per_gaussian_table
        cos = np.array([[0.3, 0.1, 0.0], [np.nan] * 3, [0.0, 0.1, 0.4]])
        sem = SD.class_probabilities(cos, 0.05)
        acc = SD.ViewConsistency(sem["predicted_class"], 0.05)
        acc.add([0, 2], cos[[0, 2]], [1.0, 1.0])
        means = np.arange(9, dtype=np.float64).reshape(3, 3)
        return per_gaussian_table(means, cos, sem, acc.result(), _Field(3))

    def test_table_columns_and_csv(self):
        from fruit3dgspp.semantic_debugger import write_table
        cols = self._cols()
        required = ["gaussian_id", "x", "y", "z", "score_fruit", "score_leaf", "score_branch", "prob_fruit",
                    "prob_leaf", "prob_branch", "predicted_class", "confidence", "entropy", "num_views",
                    "agreement_rate", "mean_margin", "var_margin"]
        for k in required:
            self.assertIn(k, cols)
        with tempfile.TemporaryDirectory() as d:
            write_table(cols, d, True)
            z = np.load(os.path.join(d, "gaussian_semantics.npz"))
            self.assertEqual(z["predicted_class"].tolist(), [0, -1, 2])
            with open(os.path.join(d, "gaussian_semantics.csv")) as f:
                rows = list(csv.DictReader(f))
            self.assertEqual([r["predicted_class"] for r in rows], ["fruit", "unsupported", "branch"])
            self.assertEqual(rows[2]["x"], "6")
            self.assertEqual(rows[1]["num_views"], "0")

    def test_plys(self):
        try:
            from plyfile import PlyData
        except ImportError:
            self.skipTest("plyfile (legacy env)")
        from fruit3dgspp.semantic_debugger import _class_colors, write_plys
        cols = self._cols()
        sd = load_config(None)["semantic_debugger"]
        with tempfile.TemporaryDirectory() as d:
            paths = write_plys(cols, d, _class_colors(sd), 2)
            self.assertEqual(sorted(os.path.basename(p) for p in paths),
                             ["confidence_3d.ply", "consistency_3d.ply", "entropy_3d.ply", "hard_labels_3d.ply",
                              "view_support_3d.ply"])
            v = PlyData.read(os.path.join(d, "3d", "hard_labels_3d.ply"))["vertex"]
            self.assertEqual(v.count, 3)
            self.assertEqual(list(v["gaussian_id"]), [0, 1, 2])
            self.assertEqual((v["red"][0], v["green"][0], v["blue"][0]), tuple(sd["colors"]["fruit"]))
            self.assertEqual((v["red"][1], v["green"][1], v["blue"][1]), tuple(sd["colors"]["unsupported"]))
            self.assertIn("agreement_rate", v.data.dtype.names)

    def test_view_images(self):
        from fruit3dgspp.semantic_debugger import _class_colors, panel, view_images
        H, W = 12, 16
        P = np.full((3, H, W), np.nan, np.float32)
        P[:, :, :8] = np.array([0.6, 0.3, 0.1])[:, None, None]
        hard = np.where(np.isfinite(P[0]), 0, -1)
        maps = {"P": P, "hard": hard, "confidence": np.where(hard >= 0, 0.6, np.nan),
                "entropy": np.where(hard >= 0, 0.9, np.nan)}
        photo = np.full((H, W, 3), 200, np.uint8)
        sd = load_config(None)["semantic_debugger"]
        imgs = view_images(maps, photo, _class_colors(sd), 0.5)
        self.assertEqual(set(imgs), {"semantic_overlay", "semantic_hard_labels", "fruit_prob", "leaf_prob",
                                     "branch_prob", "confidence", "entropy"})
        self.assertEqual(tuple(imgs["semantic_hard_labels"][0, 0]), tuple(sd["colors"]["fruit"]))
        self.assertEqual(tuple(imgs["semantic_hard_labels"][0, -1]), (0, 0, 0))   # no data
        self.assertEqual(imgs["fruit_prob"].shape, (H, W, 3))
        self.assertEqual(panel(photo, imgs, "t").ndim, 3)


@unittest.skipUnless(HAVE_FEATURES, "needs CUDA and the rebuilt rasterizer")
class RenderTests(unittest.TestCase):

    def test_rendered_probabilities_are_convex_and_match_render_scalar(self):
        from fruit3dgspp.features.lifting import default_pipe
        from fruit3dgspp.semantic_debugger import render_view_maps
        from fruit3dgspp.visualization import render_scalar
        cam = _camera(48, 64)
        gs = _random_gaussians(300, seed=3)
        N = gs.get_xyz.shape[0]
        rng = np.random.default_rng(0)
        cos = rng.normal(size=(N, 3)) * 0.1
        cos[::5] = np.nan                                    # unsupported Gaussians
        sem = SD.class_probabilities(cos, 0.05)
        m = render_view_maps(cam, gs, default_pipe(), sem, 0.05)
        cov = np.isfinite(m["P"][0])
        self.assertGreater(cov.sum(), 0)
        np.testing.assert_allclose(m["P"][:, cov].sum(axis=0), 1.0, atol=1e-4)
        for k in range(3):
            Vk = render_scalar(cam, gs, default_pipe(), sem["prob"][:, k], sem["supported"], 0.05)[0]
            np.testing.assert_allclose(np.nan_to_num(Vk, nan=-1), np.nan_to_num(m["P"][k], nan=-1), atol=1e-5)
        self.assertTrue(np.all(m["hard"][~cov] == -1))
        self.assertTrue(np.all(m["entropy"][cov] <= math.log(3) + 1e-6))


class ConfigCliTests(unittest.TestCase):

    def test_config_defaults_and_validation(self):
        cfg = load_config(None)
        self.assertEqual(sorted(cfg["semantic_debugger"]["prompts"]), ["branch", "fruit", "leaf"])
        root = _setup.ROOT
        cfg = load_config(os.path.join(root, "configs", "fruit3dgspp", "semantic_debugger.yaml"))
        self.assertEqual(cfg["semantic_debugger"]["prompts"]["fruit"],
                         ["fruit", "lemon fruit", "a fruit growing on a tree"])
        self.assertEqual(cfg["features"]["scales"], [1])
        with self.assertRaises(ValueError):
            load_config(None, ["semantic_debugger.temperature=-1"])
        with self.assertRaises(ValueError):
            load_config(None, ["semantic_debugger.consistency_source=maybe"])

    def test_cli_commands_and_field_id(self):
        import run_fruit3dgspp as R
        a = R.parse_args(["semantic-debug", "--dataset", "D", "--geometry", "G", "--out", "O", "--field-id", "direct"])
        self.assertEqual(a.command, "semantic-debug")
        self.assertIn("encode-classes", R.COMMANDS)
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaises(SystemExit) as e:
                R.main(["semantic-debug", "--dataset", d, "--geometry", d, "--out", d, "--field-id", "abc123"])
            self.assertIn("direct, optimized, distilled", str(e.exception))

    def test_load_text_verbatim_filter(self):
        from fruit3dgspp import pipeline as P
        from fruit3dgspp.contracts import BlockedError
        with tempfile.TemporaryDirectory() as d:
            os.makedirs(os.path.join(d, "text"))
            for name, prompts in (("a_templated", {"leaf": ["a photo of a leaf."]}), ("b_verbatim", {"leaf": ["leaf"]})):
                with open(os.path.join(d, "text", name + ".json"), "w") as f:
                    json.dump({"labels": ["leaf"], "space_id": "s", "prompts": prompts, "logit_scale_exp": 100.0}, f)
                np.savez(os.path.join(d, "text", name + ".npz"), vectors=np.ones((1, 4), np.float32))
            emb, meta = P._load_text(d, "s", ["leaf"], verbatim=True, with_meta=True)
            self.assertEqual(emb.prompts["leaf"], ["leaf"])
            self.assertEqual(meta["logit_scale_exp"], 100.0)
            self.assertEqual(P._load_text(d, "s", ["leaf"]).prompts["leaf"], ["a photo of a leaf."])
            with self.assertRaises(BlockedError):
                P._load_text(d, "s", ["branch"], verbatim=True)


class StageTests(unittest.TestCase):
    """stage_semantic_debug on the synthetic run folder of test_stages (strict mask audit active).

    Rendering is off (no real rasterizable scene); the per-view observations
    are a synthetic generator standing in for consistency_views.
    """

    def setUp(self):
        try:
            import plyfile  # noqa: F401
            import torch  # noqa: F401
        except ImportError:
            self.skipTest("legacy env")
        from test_stages import StageRegressionTests
        StageRegressionTests.setUp(self)
        from fruit3dgspp import pipeline as P
        cams = self.cams
        self.saved.append((P, "_view_split", P._view_split))      # restored by tearDown
        P._view_split = lambda scene, cfg: (cams, [], {"heldout": []})
        from fruit3dgspp.features.encoders import language_space_id
        cfg = load_config(None)
        labels = SD.all_prompts(cfg["semantic_debugger"]["prompts"])
        cls = {p: c for c in SD.CLASS_NAMES for p in cfg["semantic_debugger"]["prompts"][c]}
        vec = np.stack([np.eye(3)[SD.CLASS_NAMES.index(cls[p])] for p in labels]).astype(np.float32)
        tdir = os.path.join(self.out, "text")
        np.savez(os.path.join(tdir, "classes.npz"), vectors=vec)
        with open(os.path.join(tdir, "classes.json"), "w") as f:
            json.dump({"labels": labels, "space_id": language_space_id(cfg["features"]["language_patch_source"]),
                       "prompts": {p: [p] for p in labels}, "logit_scale_exp": 100.0}, f)

    def tearDown(self):
        from test_stages import StageRegressionTests
        StageRegressionTests.tearDown(self)

    def test_stage_outputs(self):
        import fruit3dgspp.semantic_debugger as M
        N = self.N
        lift = np.where(self.is_fruit, 0, 1)

        def fake_views(out, space, gh, ch, cams, gaussians, cfg, source, log):
            # view 0 agrees with the lifted class everywhere, view 1 says "branch" for every leaf Gaussian
            ids = np.arange(0, N, 2)
            for k in range(2):
                f = np.eye(3)[np.where((k == 1) & (lift[ids] == 1), 2, lift[ids])].astype(np.float32)
                yield "v{}".format(k), ids, np.ones(len(ids)), f
        saved = M.consistency_views
        M.consistency_views = fake_views
        try:
            cfg = load_config(None, ["semantic_debugger.export_views=false"])
            r = M.stage_semantic_debug(self.dataset, self.geometry, self.out, cfg)
        finally:
            M.consistency_views = saved
        self.assertEqual(r["status"], "DONE", r)
        self.assertEqual(r["mask_files_opened"], [])
        self.assertAlmostEqual(r["tau"], 0.01)
        d = os.path.join(self.out, "semantic_debugger")
        for f in ("config_used.yaml", "gaussian_semantics.npz", "gaussian_semantics.csv", "3d/hard_labels_3d.ply",
                  "3d/view_support_3d.ply", "summary/class_histogram.json", "summary/consistency_stats.json",
                  "summary/README.md"):
            self.assertTrue(os.path.exists(os.path.join(d, f)), f)
        z = np.load(os.path.join(d, "gaussian_semantics.npz"))
        valid = np.ones(N, bool)
        valid[::97] = False
        np.testing.assert_array_equal(z["predicted_class"][valid], lift[valid])
        self.assertTrue(np.all(z["predicted_class"][~valid] == -1))
        even = np.zeros(N, bool)
        even[::2] = True
        np.testing.assert_array_equal(z["num_views"], np.where(even, 2, 0))
        sel = even & valid
        np.testing.assert_allclose(z["agreement_rate"][sel], np.where(self.is_fruit[sel], 1.0, 0.5))
        self.assertTrue(np.all(np.isnan(z["agreement_rate"][~even])))
        hist = read_json(os.path.join(d, "summary", "class_histogram.json"))
        self.assertEqual(hist["unsupported"], int((~valid).sum()))
        self.assertEqual(hist["classes"]["branch"]["count"], 0)
        self.assertIn("semantic_debug", read_json(os.path.join(self.out, "manifest.json"))["stages"])

    def test_blocked_without_class_embeddings(self):
        os.remove(os.path.join(self.out, "text", "classes.json"))
        from fruit3dgspp.semantic_debugger import stage_semantic_debug
        r = stage_semantic_debug(self.dataset, self.geometry, self.out, load_config(None))
        self.assertEqual(r["status"], "BLOCKED")
        self.assertIn("encode-classes", r["reason"])


class ReferenceDiagnosticTests(unittest.TestCase):

    def test_fruit_agreement_and_unverified_label(self):
        from PIL import Image
        from fruit3dgspp.semantic_debugger import reference_diagnostics
        with tempfile.TemporaryDirectory() as d:
            os.makedirs(os.path.join(d, "semantic"))
            os.makedirs(os.path.join(d, "ignore"))
            with open(os.path.join(d, "provenance.json"), "w") as f:
                json.dump({"evaluation_only": True, "verified": False, "source": "synthetic fixture"}, f)
            ref = np.zeros((4, 6), np.uint8)
            ref[:, :3] = 1                                    # reference fruit: left half
            Image.fromarray(ref).save(os.path.join(d, "semantic", "a.png"))
            ign = np.zeros((4, 6), np.uint8)
            ign[0, :] = 1                                     # top row ignored
            Image.fromarray(ign).save(os.path.join(d, "ignore", "a.png"))
            hard = np.full((4, 6), 1)
            hard[:, :2] = 0                                   # predicted fruit: 2 of 3 fruit columns
            hard[:, 5] = -1                                   # no data
            r = reference_diagnostics({"a.jpg": ("lifted", hard)}, d)
        self.assertIn("UNVERIFIED", r["status"])
        # 3 labelled rows: tp 6, fn 3, fp 0
        self.assertAlmostEqual(r["pooled"]["fruit_iou"], 6 / 9)
        self.assertAlmostEqual(r["pooled"]["fruit_precision"], 1.0)
        self.assertEqual(r["views"][0]["reference_fruit_pixels"], 9)
        self.assertAlmostEqual(r["rendered_class_on_reference_fruit_pixels"]["leaf"], 3 / 9)


if __name__ == "__main__":
    unittest.main()
