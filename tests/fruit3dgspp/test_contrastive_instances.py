"""reasoning.contrastive_instances (object-extract backend contrastive).

Unit tests on SYNTHETIC arrays, and an end-to-end run on the SYNTHETIC rasterized MCM fixture
(test_mcm_extraction: three toy lemons, two of them touching, leaf plane, branch, FAKE SAM proposals). Every input is
a fixture: the numbers checked here are properties of the method on the fixture, not results.
"""
import os
import unittest

import numpy as np

import _setup  # noqa: F401
from test_mcm_extraction import HAVE_FEATURES, McmFixture


class ContrastiveUnitTests(unittest.TestCase):
    """Pixel labels, sampling, clustering and config ranges on SYNTHETIC arrays."""

    def test_smallest_proposal_wins(self):
        """A pixel covered by nested proposals takes the smallest one."""
        from fruit3dgspp.features.mcm_regions import RegionMask
        from fruit3dgspp.reasoning.contrastive_instances import smallest_proposal_labels
        big = np.zeros((8, 10), bool)
        big[1:7, 1:9] = True
        small = np.zeros((8, 10), bool)
        small[2:4, 2:4] = True
        lab = smallest_proposal_labels([RegionMask.from_full(small), RegionMask.from_full(big)], 8, 10)
        self.assertTrue((lab[2:4, 2:4] == 0).all())                     # the small proposal wins inside the big
        self.assertEqual(int((lab == 1).sum()), int(big.sum() - small.sum()))
        self.assertTrue((lab[~big] == -1).all())                         # uncovered pixels unlabelled

    def test_pixel_pool_share_and_labels(self):
        """The sampled pool keeps the requested fruit share and only labelled pixels."""
        from fruit3dgspp.reasoning.contrastive_instances import sample_pixel_pool
        lab = np.full((20, 20), -1)
        lab[:10] = 3
        lab[10:15] = 5
        fruit = np.zeros((20, 20), bool)
        fruit[:10] = True
        idx, got = sample_pixel_pool(lab, fruit, 100, 0.7, np.random.default_rng(0))
        self.assertEqual(len(idx), 100)
        self.assertEqual(int(fruit.reshape(-1)[idx].sum()), 70)
        np.testing.assert_array_equal(got, lab.reshape(-1)[idx])
        self.assertTrue((got >= 0).all())
        self.assertEqual(len(np.unique(idx)), 100)                      # without replacement

    def test_pairs_respect_labels(self):
        """Positives share the anchor's proposal, negatives never do."""
        import torch
        from fruit3dgspp.reasoning.contrastive_instances import sample_pairs
        labels = torch.tensor([0, 0, 0, 1, 1, 2])
        gen = torch.Generator()
        gen.manual_seed(0)
        pos, wp, neg, nmask = sample_pairs(labels, 4, 6, gen)
        ok = wp > 0
        self.assertTrue(bool((labels[pos][ok] == labels[:, None].expand_as(pos)[ok]).all()))
        self.assertTrue(bool((pos[ok] != torch.arange(6)[:, None].expand_as(pos)[ok]).all()))
        self.assertFalse(bool(ok[5].any()))                                # a singleton label has no positive
        self.assertTrue(bool((labels[neg][nmask] != labels[:, None].expand_as(neg)[nmask]).all()))

    def test_cluster_splits_touching_by_feature_and_drops_small(self):
        """Touching blobs with different features split; blobs under the minimum size are dropped."""
        from fruit3dgspp.reasoning.contrastive_instances import cluster_instances
        rng = np.random.default_rng(0)
        a = rng.normal(size=(200, 3)) * 0.05
        b = rng.normal(size=(200, 3)) * 0.05 + [0.12, 0, 0]             # touches a in 3D
        c = rng.normal(size=(5, 3)) * 0.01 + [3, 0, 0]                    # tiny far blob
        bg = rng.normal(size=(50, 3)) + [0, 5, 0]
        means = np.concatenate([a, b, c, bg])
        fruit = np.r_[np.ones(405, bool), np.zeros(50, bool)]
        E = np.zeros((len(means), 2))
        E[:200, 0] = 1
        E[200:405, 1] = 1
        inst, info = cluster_instances(means, fruit, E, 5.0, 0.7, 20)
        self.assertEqual(info["objects"], 2)
        ia, ib = inst[:200], inst[200:400]
        self.assertEqual(len(np.unique(ia[ia >= 0])), 1)                  # each blob is one object ...
        self.assertEqual(len(np.unique(ib[ib >= 0])), 1)
        self.assertGreater(min((ia >= 0).mean(), (ib >= 0).mean()), 0.9)  # ... (sparse outliers may stay out)
        self.assertNotEqual(ia[ia >= 0][0], ib[ib >= 0][0])
        self.assertTrue((inst[400:] == -1).all())                         # small blob and non-fruit
        same, _ = cluster_instances(means, fruit, E[fruit], 5.0, -1.0, 20)  # no feature test: the pair merges
        sa, sb = same[:200], same[200:400]
        self.assertEqual(np.bincount(sa[sa >= 0]).argmax(), np.bincount(sb[sb >= 0]).argmax())

    def test_config_defaults_and_ranges(self):
        """Defaults validate; out-of-range values are refused."""
        from fruit3dgspp.config import load_config
        cfg = load_config(None, [])
        self.assertEqual(cfg["contrastive_instances"]["min_cos"], 0.7)
        load_config(None, ["object_segmentation.backend=contrastive"])
        for bad in ("contrastive_instances.steps=0", "contrastive_instances.min_cos=1.5",
                    "contrastive_instances.fruit_share=2", "contrastive_instances.pixels=1",
                    "contrastive_instances.tau=0"):
            with self.assertRaises(ValueError, msg=bad):
                load_config(None, [bad])


@unittest.skipUnless(HAVE_FEATURES, "needs CUDA and the rebuilt rasterizer")
class ContrastiveBackendGpuTests(McmFixture):
    """Contrastive backend end to end on the synthetic MCM fixture."""

    def test_contrastive_backend_end_to_end(self):
        """Objects are fruit-pure (>= 98 % one fruit), features unit-norm, loss falls, --resume reuses."""
        from fruit3dgspp import reconstruction as R
        from fruit3dgspp.features.mcm_regions import stage_propose_regions
        from fruit3dgspp.io import read_json
        from fruit3dgspp.object_extraction import stage_object_extract, stage_semantic_fit
        g0 = R.geometry_hash(self.gs)
        s = stage_semantic_fit(self.dataset, self.geometry, self.out, self.cfg)
        self.assertEqual(s["status"], "DONE", s)
        p = stage_propose_regions(self.dataset, self.out, self.cfg, s["semantic_id"])
        self.assertEqual(p["status"], "DONE", p)
        cfg = self._cfg("object_segmentation.backend=contrastive", "mcm.region_id={}".format(p["region_id"]),
                        "contrastive_instances.steps=300", "contrastive_instances.pool=4000",
                        "contrastive_instances.pixels=1024")
        o = stage_object_extract(self.dataset, self.geometry, self.out, cfg, s["semantic_id"])
        self.assertEqual(o["status"], "DONE", o)
        self.assertTrue(o["object_id"].startswith("obj_contrastive_"))
        self.assertEqual(o["mask_files_opened"], [])
        self.assertEqual(len(o["generated_region_files_opened"]), len(self.cams))
        self.assertEqual(R.geometry_hash(self.gs), g0)                     # frozen geometry
        objs, owners, mixed = self._check_objects(o, "contrastive", strict=False)
        print("\n[synthetic fixture, measured] contrastive: {} objects, mixed {}, coverage {}".format(
            objs["predicted_unique_objects"], mixed, {k: round(v[1], 3) for k, v in sorted(owners.items())}))
        # one object per toy fruit (the touching pair separated); features blend at the contact, so an object may
        # hold a few Gaussians of its neighbour: each object's majority fruit must hold >= 98 % of it, no leaf / wood
        major = {}
        for ob in objs["objects"]:
            own = self.owner[np.asarray(ob["gaussian_ids"])]
            self.assertTrue((own >= 0).all(), "non-fruit Gaussians in an object")
            k = int(np.bincount(own).argmax())
            self.assertGreaterEqual((own == k).mean(), 0.98, ob["object_id"] if "object_id" in ob else k)
            self.assertNotIn(k, major, "fruit split into several objects")
            major[k] = ob
        self.assertEqual(sorted(major), [0, 1, 2])
        odir = o["output_dir"]
        z = np.load(os.path.join(odir, "contrastive_features.npz"))
        lab = np.load(os.path.join(odir, "object_labels.npz"))
        self.assertEqual(len(z["gaussian_id"]), int((lab["semantic_class"] == 1).sum()))
        self.assertTrue(np.allclose(np.linalg.norm(z["features"].astype(np.float32), axis=1), 1, atol=1e-2))
        info = objs["segmentation"]
        self.assertLess(info["training"]["loss_last_tenth"], info["training"]["loss_first_tenth"])
        o2 = stage_object_extract(self.dataset, self.geometry, self.out, cfg, s["semantic_id"], resume=True)
        self.assertTrue(o2["reused"])
        self.assertEqual(o2["object_id"], o["object_id"])
        self.assertEqual(read_json(os.path.join(odir, "objects.json"))["backend"], "contrastive")


if __name__ == "__main__":
    unittest.main()
