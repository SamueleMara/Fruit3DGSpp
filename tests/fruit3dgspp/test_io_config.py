"""Configuration, cache format, hashing and the mask-access audit (spec tests 1, 6, 14).

SYNTHETIC data only.
"""
import os
import shutil
import tempfile
import unittest

import numpy as np

import _setup  # noqa: F401
from fruit3dgspp.config import load_config, validate
from fruit3dgspp.contracts import FeatureMap
from fruit3dgspp.features.grid import make_grid_transform, token_validity
from fruit3dgspp.io import (MaskAccessError, camera_hash, mask_access_audit, read_feature_map, sha256_arrays,
                            write_feature_map)


class ConfigTests(unittest.TestCase):

    def test_defaults_valid_and_overrides_apply(self):
        cfg = load_config(None, ["semantic.lambda_graph=2.5", "instances.method=hdbscan_spatial"])
        self.assertEqual(cfg["semantic"]["lambda_graph"], 2.5)
        self.assertEqual(cfg["instances"]["method"], "hdbscan_spatial")

    def test_unknown_key_wrong_type_and_unsupported_fail(self):
        with self.assertRaises(ValueError):
            load_config(None, ["semantic.lamda=1"])                  # typo
        with self.assertRaises(ValueError):
            load_config(None, ["semantic.lambda_graph=abc"])         # wrong type
        with self.assertRaises(ValueError):
            load_config(None, ["lifting.contributor_mode=topk"])     # removed: only the exact full lift
        with self.assertRaises(ValueError):
            load_config(None, ["geometry.camera_frozen=false"])      # frozen-camera contract
        with self.assertRaises(ValueError):
            load_config(None, ["instances.method=hybrid_legacy"])    # hybrid arm needs pipeline: hybrid
        with self.assertRaises(ValueError):
            load_config(None, ["pipeline=hybrid"])                   # and vice versa
        cfg = load_config(None, ["pipeline=hybrid", "instances.method=hybrid_legacy"])
        self.assertEqual(cfg["pipeline"], "hybrid")

    def test_repository_default_yaml_is_valid(self):
        root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        validate(load_config(os.path.join(root, "configs", "fruit3dgspp", "default.yaml")))


class CacheAndHashTests(unittest.TestCase):

    def setUp(self):
        self.tmp = tempfile.mkdtemp()

    def tearDown(self):
        shutil.rmtree(self.tmp)

    def test_feature_cache_round_trip_and_space_check(self):
        g = make_grid_transform(40, 60, 16, fit="pad")
        f = np.random.default_rng(0).normal(size=(g.grid_h, g.grid_w, 8)).astype(np.float32)
        f /= np.linalg.norm(f, axis=-1, keepdims=True)
        fm = FeatureMap("img_01.png", f, token_validity(g), g, "space_a", {"backend": "synthetic"})
        write_feature_map(self.tmp, fm, "deadbeef", {"fit": "pad"})
        back, meta = read_feature_map(self.tmp, "space_a", "img_01.png")
        np.testing.assert_allclose(back.features, f, atol=2e-3)       # float16 storage
        np.testing.assert_array_equal(back.valid, fm.valid)
        self.assertEqual(back.grid, g)
        self.assertEqual(meta["image_sha256"], "deadbeef")
        with self.assertRaises(FileNotFoundError):
            read_feature_map(self.tmp, "space_b", "img_01.png")      # other space: no entry

    def test_hashes_change_with_order_values_and_cameras(self):
        a, b = np.arange(6.0).reshape(2, 3), np.ones((2, 1))
        h = sha256_arrays([a, b])
        self.assertNotEqual(h, sha256_arrays([a[::-1], b]))            # Gaussian order
        a2 = a.copy()
        a2[0, 0] += 1e-6
        self.assertNotEqual(h, sha256_arrays([a2, b]))                 # value
        cam = {"image_name": "x.png", "R": np.eye(3), "T": np.zeros(3), "fovx": 1.0, "fovy": 0.8,
               "width": 64, "height": 48}
        cam2 = dict(cam, T=np.array([0, 0, 1e-9]))
        self.assertNotEqual(camera_hash([cam]), camera_hash([cam2]))
        self.assertNotEqual(camera_hash([cam, dict(cam, image_name="y.png")]),
                            camera_hash([dict(cam, image_name="y.png"), cam]))


class MaskAuditTests(unittest.TestCase):

    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        for d in ("images", "masks", "mask_instances"):
            os.makedirs(os.path.join(self.tmp, d))
            with open(os.path.join(self.tmp, d, "a.png"), "wb") as f:
                f.write(b"x")

    def tearDown(self):
        shutil.rmtree(self.tmp)

    def test_mask_files_are_refused_images_allowed(self):
        with mask_access_audit(strict=True) as hits:
            with open(os.path.join(self.tmp, "images", "a.png"), "rb"):
                pass
            for d in ("masks", "mask_instances"):
                with self.assertRaises(MaskAccessError):
                    open(os.path.join(self.tmp, d, "a.png"), "rb")
        self.assertEqual(len(hits), 2)

    def test_pil_and_numpy_go_through_the_audit(self):
        from PIL import Image
        Image.fromarray(np.zeros((2, 2), np.uint8)).save(os.path.join(self.tmp, "masks", "m.png"))
        np.save(os.path.join(self.tmp, "masks", "m.npy"), np.zeros(2))
        with mask_access_audit(strict=True):
            with self.assertRaises(MaskAccessError):
                Image.open(os.path.join(self.tmp, "masks", "m.png"))
            with self.assertRaises(MaskAccessError):
                np.load(os.path.join(self.tmp, "masks", "m.npy"))

    def test_audit_restores_open(self):
        import builtins
        before = builtins.open
        with mask_access_audit(strict=False):
            pass
        self.assertIs(builtins.open, before)


if __name__ == "__main__":
    unittest.main()
