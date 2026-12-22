"""Four-class semantic field helpers on SYNTHETIC arrays and label images.

Covers prompt filling, count-normalised text pooling, prototype fusion that
keeps classes absent from the reference, unknown status, the reference label
contract (class map, legacy binary as partial labels, void, unlisted values,
size handling) and soft token labels.
"""
import os
import shutil
import tempfile
import unittest

import numpy as np
from PIL import Image

import _setup  # noqa: F401
from fruit3dgspp.features import reference_labels as RL
from fruit3dgspp.reasoning import semantic_classes as SC

FAMILIES = {"background": ["sky", "soil"], "target_fruit": ["a {fruit}"], "leaf": ["a leaf"], "wood": ["a branch"]}
FOUR_CLASS_MAP = [{"value": 0, "class": "background"}, {"value": 1, "class": "target_fruit"},
                  {"value": 2, "class": "leaf"}, {"value": 3, "class": "wood"}, {"value": 255, "class": "ignore"}]
BINARY_MAP = [{"value": 255, "class": "target_fruit"}, {"value": 0, "class": "non_target"}]


class PromptAndPoolingTests(unittest.TestCase):

    def test_fill_prompts_requires_a_species(self):
        f = SC.fill_prompts(FAMILIES, "lemon")
        self.assertEqual(f["target_fruit"], ["a lemon"])
        for bad in ("", "fruit", " Fruits "):
            with self.assertRaises(ValueError):
                SC.fill_prompts(FAMILIES, bad)
        with self.assertRaises(ValueError):
            SC.fill_prompts({k: v for k, v in FAMILIES.items() if k != "wood"}, "lemon")

    def test_multi_species_prompts_and_grouped_pooling(self):
        """Several named species: one prompt group each; the target score is the best species' score."""
        fam = {"background": ["sky"], "target_fruit": ["a {fruit}", "{fruit} fruit"], "leaf": ["a leaf"],
               "wood": ["a branch"]}
        self.assertEqual(SC.fruit_species("lemon, apricot,lemon"), ["lemon", "apricot"])
        self.assertEqual(SC.fruit_species(["mango", "avocado"]), ["mango", "avocado"])
        self.assertEqual(SC.species_slug("lemon,apricot"), "lemon-apricot")
        for bad in ("lemon,fruit", ",", None):
            with self.assertRaises(ValueError):
                SC.fruit_species(bad)
        flat = SC.fill_prompts(fam, "lemon,apricot")
        self.assertEqual(flat["target_fruit"], ["a lemon", "lemon fruit", "a apricot", "apricot fruit"])
        prompts = SC.all_prompts(flat)
        idx = SC.family_index(fam, "lemon,apricot", prompts)
        self.assertEqual(len(idx["target_fruit"]), 2)
        self.assertEqual(len(idx["leaf"]), 1)
        # a token matching only the apricot prompts: grouped target = apricot group's pooled score,
        # a flat pool over all four target prompts would be lower by tau * log 2
        cos = np.zeros((1, len(prompts)))
        cos[0, [prompts.index("a apricot"), prompts.index("apricot fruit")]] = 0.3
        S, _, _ = SC.text_probabilities(cos, idx, 0.05)
        S_flat, _, _ = SC.text_probabilities(cos, {c: sum(idx[c], []) for c in SC.CLASS_NAMES}, 0.05)
        self.assertAlmostEqual(S[0, 1], 0.3, places=9)
        self.assertAlmostEqual(S_flat[0, 1], 0.3 + 0.05 * np.log((2 + 2 * np.exp(-0.3 / 0.05)) / 4), places=9)

    def test_feature_scale_must_be_extracted_and_zero_shot(self):
        from fruit3dgspp.config import load_config
        self.assertEqual(load_config(None, [])["semantic_field"]["feature_scale"], 1)
        c = load_config(None, ["features.scales=[1,4]", "semantic_field.feature_scale=4"])
        self.assertEqual(c["semantic_field"]["feature_scale"], 4)
        with self.assertRaises(ValueError):          # scale not extracted
            load_config(None, ["semantic_field.feature_scale=4"])
        with self.assertRaises(ValueError):          # a reference is scored on the global tokens only
            load_config(None, ["features.scales=[1,4]", "semantic_field.feature_scale=4",
                               "semantic_field.reference.mode=registered_view",
                               "semantic_field.reference.source=x"])

    def test_single_species_grouping_is_unchanged(self):
        """One species: grouped index gives bit-identical scores to the flat index (ids/results unchanged)."""
        rng = np.random.RandomState(0)
        flat = SC.fill_prompts(FAMILIES, "lemon")
        prompts = SC.all_prompts(flat)
        cos = rng.uniform(-0.2, 0.4, (50, len(prompts)))
        grouped = SC.family_index(FAMILIES, "lemon", prompts)
        plain = {c: [prompts.index(p) for p in flat[c]] for c in SC.CLASS_NAMES}
        for a, b in zip(SC.text_probabilities(cos, grouped, 0.01), SC.text_probabilities(cos, plain, 0.01)):
            np.testing.assert_array_equal(a, b)

    def test_background_subclasses_fold_into_background(self):
        """Sub-class families (ground / floor, sky / roof) compete in the softmax, then add their mass to background."""
        fam = dict(FAMILIES, ground_floor=["floor", "ground", "grass"], sky_roof=["sky", "roof"])
        fam["background"] = ["soil"]
        sf = {"prompts": fam, "background_subclasses": ["ground_floor", "sky_roof"]}
        act = SC.active_families(sf)
        self.assertEqual(list(act), list(SC.CLASS_NAMES) + ["ground_floor", "sky_roof"])
        self.assertEqual(list(SC.active_families(dict(sf, background_subclasses=[]))), list(SC.CLASS_NAMES))
        for bad in (["leaf"], ["nope"], ["sky_roof", "sky_roof"]):
            with self.assertRaises(ValueError):
                SC.active_families(dict(sf, background_subclasses=bad))
        flat = SC.fill_prompts(act, "lemon")
        prompts = SC.all_prompts(flat)
        self.assertEqual(prompts[-5:], ["floor", "ground", "grass", "sky", "roof"])
        idx = SC.family_index(act, "lemon", prompts)
        rng = np.random.RandomState(1)
        cos = rng.uniform(-0.2, 0.4, (40, len(prompts)))
        cos[0] = np.nan                                                   # invalid row stays NaN
        tau = 0.02
        S, L, P = SC.text_probabilities(cos, idx, tau)
        self.assertEqual(P.shape, (40, 4))
        self.assertTrue(np.all(np.isnan(P[0])))
        # reference: softmax over the six families, then sub-class mass added to background
        names, S6 = SC.family_scores(cos, idx, "logmeanexp", tau)
        P6 = SC.softmax(S6 / tau)
        want = P6[:, :4].copy()
        want[:, 0] += P6[:, 4] + P6[:, 5]
        np.testing.assert_allclose(P[1:], want[1:], rtol=1e-12)
        np.testing.assert_allclose(S[1:, 1:], S6[1:, 1:4])                  # other classes: plain pooled scores
        # a token on the ground: without the sub-class it is not background, with it it is
        g = np.full((1, len(prompts)), 0.0)
        g[0, prompts.index("ground")] = 0.35
        g[0, prompts.index("a leaf")] = 0.2
        four = SC.family_index(SC.active_families(dict(sf, background_subclasses=[])), "lemon", prompts)
        self.assertEqual(int(np.argmax(SC.text_probabilities(g, four, tau)[2])), SC.CLASS_IDS["leaf"])
        self.assertEqual(int(np.argmax(SC.text_probabilities(g, idx, tau)[2])), SC.CLASS_IDS["background"])
        self.assertEqual(SC.background_subclass_winners(g, idx, tau),
                         {"background": 0, "ground_floor": 1, "sky_roof": 0})
        self.assertEqual(SC.background_subclass_winners(g, four, tau), {})

    def test_default_background_subclasses(self):
        from fruit3dgspp.config import load_config
        sf = load_config(None, [])["semantic_field"]
        act = SC.active_families(sf)
        self.assertEqual(act["ground_floor"], ["floor", "ground", "grass"])
        self.assertEqual(act["sky_roof"], ["sky", "roof"])
        self.assertNotIn("floor", act["background"])                     # one family per prompt
        self.assertEqual(list(SC.active_families(load_config(None, ["semantic_field.background_subclasses=[]"])
                                                 ["semantic_field"])), list(SC.CLASS_NAMES))
        with self.assertRaises(ValueError):
            load_config(None, ["semantic_field.background_subclasses=[grass]"])

    def test_logmeanexp_is_count_normalised(self):
        """Duplicating a prompt does not change its class score (a sum-pool would grow by log 2)."""
        cos = np.array([[0.3, 0.1, 0.2]])
        one = SC.pooled_scores(cos, [[0], [1, 2]], "logmeanexp", 0.05)
        dup = SC.pooled_scores(cos[:, [0, 0, 1, 2]], [[0, 1], [2, 3]], "logmeanexp", 0.05)
        np.testing.assert_allclose(one, dup)
        self.assertTrue(np.isnan(SC.pooled_scores(cos, [[0], []])[0, 1]))       # no vector: no evidence
        # logmeanexp lies between mean and max
        lme = SC.pooled_scores(cos, [[1, 2]], "logmeanexp", 0.05)[0, 0]
        self.assertTrue(0.15 <= lme <= 0.2)

    def test_softmax_nan_columns_and_rows(self):
        p = SC.softmax(np.array([[1.0, np.nan, 1.0], [np.nan, np.nan, np.nan]]))
        np.testing.assert_allclose(p[0], [0.5, 0.0, 0.5])
        self.assertTrue(np.all(np.isnan(p[1])))


class FusionTests(unittest.TestCase):

    def test_missing_class_keeps_its_text_probability(self):
        """Reference without wood: wood keeps P_text; supported classes share the rest by prototypes."""
        p_text = np.array([[0.1, 0.4, 0.2, 0.3], [0.25, 0.25, 0.25, 0.25]])
        s = np.array([[0.1, 0.9, 0.2, np.nan], [np.nan, np.nan, np.nan, np.nan]])
        P, sup = SC.fuse_prototypes(p_text, s, 0.05)
        np.testing.assert_array_equal(sup, [True, True, True, False])
        self.assertAlmostEqual(P[0, 3], 0.3)                          # unchanged absent class
        self.assertAlmostEqual(P[0].sum(), 1.0)
        self.assertGreater(P[0, 1], 0.6)                                # fruit prototype wins the supported mass
        np.testing.assert_allclose(P[1], p_text[1])                     # invalid feature row untouched

    def test_no_prototypes_is_identity(self):
        p = np.full((2, 4), 0.25)
        P, sup = SC.fuse_prototypes(p, np.full((2, 4), np.nan), 0.05)
        np.testing.assert_allclose(P, p)
        self.assertFalse(sup.any())

    def test_status(self):
        P = np.array([[0.7, 0.1, 0.1, 0.1], [0.4, 0.38, 0.1, 0.12], [0.9, 0.05, 0.03, 0.02],
                      [np.nan] * 4])
        cls, st, m = SC.class_status(P, [True, True, True, True], np.array([3, 3, 1, 3]), 2, 0.05)
        np.testing.assert_array_equal(st, [0, 3, 2, 1])
        np.testing.assert_array_equal(cls, [0, -1, -1, -1])
        self.assertAlmostEqual(m[0], 0.6)
        self.assertTrue(np.isnan(m[3]))

    def test_confusion_skips_void(self):
        c = SC.confusion(np.array([1, -1, 0, 2]), np.array([1, 1, -1, 3]))
        self.assertEqual(c[1, 1], 1)
        self.assertEqual(c[1, 4], 1)          # predicted unknown
        self.assertEqual(c[3, 2], 1)
        self.assertEqual(c.sum(), 3)


class ReferenceLabelTests(unittest.TestCase):

    def setUp(self):
        self.tmp = tempfile.mkdtemp()

    def tearDown(self):
        shutil.rmtree(self.tmp)

    def _png(self, a, mode="L"):
        p = os.path.join(self.tmp, "lab_{}.png".format(len(os.listdir(self.tmp))))
        Image.fromarray(np.asarray(a, np.uint8), mode=mode).save(p)
        return p

    def test_four_class_map_and_void(self):
        a = np.array([[0, 1], [2, 255]])
        lab, sets, names, hist = RL.read_reference_labels(self._png(a), FOUR_CLASS_MAP)
        self.assertEqual(names, ["background", "target_fruit", "leaf", "wood"])
        np.testing.assert_array_equal(lab, [[0, 1], [2, -1]])
        self.assertEqual(hist, {0: 1, 1: 1, 2: 1, 255: 1})

    def test_legacy_binary_is_partial(self):
        """0/255 masks only say target vs NOT target: the rest is the set {background, leaf, wood}."""
        lab, sets, names, _ = RL.read_reference_labels(self._png([[0, 255]]), BINARY_MAP)
        self.assertEqual(names, ["target_fruit", "non_target"])
        self.assertEqual(sets, [(1,), (0, 2, 3)])
        M = RL.set_membership(sets)
        np.testing.assert_array_equal(M, [[0, 1, 0, 0], [1, 0, 1, 1]])

    def test_unlisted_value_and_bad_maps_fail(self):
        with self.assertRaises(ValueError):
            RL.read_reference_labels(self._png([[0, 7]]), FOUR_CLASS_MAP)
        with self.assertRaises(ValueError):
            RL.label_sets_from_map([{"value": 0, "class": "fruit"}])                  # not a class name
        with self.assertRaises(ValueError):
            RL.label_sets_from_map([{"value": 0, "class": "leaf"}, {"value": 0, "class": "wood"}])
        with self.assertRaises(ValueError):
            RL.label_sets_from_map([{"value": 0, "class": "ignore"}])
        rgb = os.path.join(self.tmp, "rgb.png")
        Image.fromarray(np.zeros((2, 2, 3), np.uint8)).save(rgb)
        with self.assertRaises(ValueError):
            RL.read_reference_labels(rgb, FOUR_CLASS_MAP)

    def test_labels_to_size(self):
        lab = np.arange(16).reshape(4, 4)
        np.testing.assert_array_equal(RL.labels_to_size(lab, 4, 4), lab)
        np.testing.assert_array_equal(RL.labels_to_size(lab, 2, 2), [[5, 7], [13, 15]])
        self.assertEqual(RL.labels_to_size(lab, 8, 8).shape, (8, 8))
        with self.assertRaises(ValueError):
            RL.labels_to_size(lab, 3, 3)
        with self.assertRaises(ValueError):
            RL.labels_to_size(lab, 2, 4)

    def test_prototype_samples_need_purity_and_singleton_sets(self):
        soft = {"cov": np.array([[1.0, 0.0], [0.6, 0.4], [0.0, 1.0]])}
        out = RL.prototype_samples(soft, [(1,), (0, 2, 3)], [True, True, True], 0.9)
        self.assertEqual(list(out), [1])                       # partial set gives no prototype
        np.testing.assert_array_equal(out[1], [0])


class ConfigCliTests(unittest.TestCase):

    def test_object_extraction_yaml_and_validation(self):
        from fruit3dgspp.config import load_config
        root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        c = load_config(os.path.join(root, "configs", "fruit3dgspp", "object_extraction.yaml"),
                        ["semantic_field.fruit_type=lemon"])
        self.assertEqual((c["features"]["language_patch_source"], c["features"]["scales"]), ("backbone", [1]))
        self.assertEqual(c["object_segmentation"]["backend"], "joint")
        with self.assertRaises(ValueError):                           # no direct render for an external image
            load_config(None, ["semantic_field.reference.mode=external_prototypes",
                               "semantic_field.reference.source=x", "semantic_field.head.mode=token_render"])
        for bad in ("semantic_field.head.mode=token",                 # a head needs a reference
                    "object_segmentation.backend=magic",
                    "semantic_field.reference.class_map=[{value: 0, class: fruit}]"):
            with self.assertRaises(ValueError, msg=bad):
                load_config(None, [bad])

    def test_cli_new_commands(self):
        import run_fruit3dgspp as R
        a = R.parse_args(["encode-classes", "--out", "O", "--class-set", "semantic_field", "--fruit-type", "lemon"])
        self.assertEqual((a.class_set, a.fruit_type), ("semantic_field", "lemon"))
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaises(SystemExit) as e:
                R.main(["semantic-fit", "--dataset", d, "--geometry", d, "--out", d, "--mode", "one-shot",
                        "--fruit-type", "lemon"])
            self.assertIn("--reference-image", str(e.exception))
            # regression: the one-shot mode must be in the overrides BEFORE validation (token_render needs it)
            from fruit3dgspp.config import load_config
            a = R.parse_args(["semantic-fit", "--out", d, "--mode", "one-shot", "--fruit-type", "lemon",
                              "--reference-image", "i.png", "--reference-label", "l.png", "--reference-source", "s"])
            c = load_config(None, R.semantic_fit_overrides(a, ["semantic_field.fruit_type=lemon",
                                                               "semantic_field.head.mode=token_render"]))
            self.assertEqual((c["semantic_field"]["reference"]["mode"], c["semantic_field"]["head"]["mode"]),
                             ("registered_view", "token_render"))
            ext = R.semantic_fit_overrides(a, ["semantic_field.reference.mode=external_prototypes"])
            self.assertEqual(load_config(None, ext + ["semantic_field.fruit_type=lemon"])["semantic_field"][
                "reference"]["mode"], "external_prototypes")
            z = R.parse_args(["semantic-fit", "--out", d, "--mode", "zero-shot"])
            self.assertEqual(load_config(None, R.semantic_fit_overrides(z, []))["semantic_field"]["reference"]["mode"],
                             "none")
            with self.assertRaises(SystemExit) as e:
                R.main(["object-extract", "--dataset", d, "--geometry", d, "--out", d])
            self.assertIn("--semantic-id", str(e.exception))
            with self.assertRaises(SystemExit) as e:
                R.main(["evaluate-3d", "--out", d])
            self.assertIn("--object-id", str(e.exception))


if __name__ == "__main__":
    unittest.main()
