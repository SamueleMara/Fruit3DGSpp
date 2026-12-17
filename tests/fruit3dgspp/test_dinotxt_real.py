"""dino.txt loading: explicit BLOCKED on missing assets, and an opt-in REAL-model smoke test.

The first class needs no model and always runs. The second loads the actual
dino.txt checkpoint and is opt-in: it runs only with FRUIT3DGSPP_REAL_DINOTXT=1,
in an environment that can import the DINOv3 source (the modern `loopmap`
env), with the files named in configs/fruit3dgspp/contrastive_field.yaml;
otherwise it reports SKIPPED with the reason. It never mocks inference. Its
image input is a SYNTHETIC deterministic gradient (shape / finiteness /
space identity only, no semantic claim).

  FRUIT3DGSPP_REAL_DINOTXT=1 PYTHONPATH=.:src ~/miniconda3/envs/loopmap/bin/python \
      -m unittest tests.fruit3dgspp.test_dinotxt_real -v
"""
import os
import sys
import tempfile
import unittest

import numpy as np

import _setup  # noqa: F401
from fruit3dgspp.config import load_config
from fruit3dgspp.contracts import BlockedError

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
CFG = os.path.join(ROOT, "configs", "fruit3dgspp", "contrastive_field.yaml")


class MissingAssetTests(unittest.TestCase):
    """load_language_model must refuse (BlockedError), never fall back, when files are absent."""

    def _cfg(self, **features):
        tmp = tempfile.mkdtemp()
        os.makedirs(os.path.join(tmp, "dinov3"))          # passes the repo check, imports nothing
        cfg = load_config(None)
        cfg["features"].update(dinov3_repo=tmp, **features)
        return cfg

    def test_missing_text_weights_blocked(self):
        from fruit3dgspp.features.encoders import load_language_model
        with self.assertRaises(BlockedError) as cm:
            load_language_model(self._cfg(language_weights="/nonexistent/dinotxt.pth"))
        self.assertIn("language_weights", str(cm.exception))

    def test_missing_vocabulary_blocked(self):
        from fruit3dgspp.features.encoders import load_language_model
        with tempfile.NamedTemporaryFile(suffix=".pth") as f:
            with self.assertRaises(BlockedError) as cm:
                load_language_model(self._cfg(language_weights=f.name, bpe_vocab=""))
        self.assertIn("bpe_vocab", str(cm.exception))


def _real_skip_reason():
    """None when the real-model test can run, else why it is skipped."""
    if os.environ.get("FRUIT3DGSPP_REAL_DINOTXT") != "1":
        return "opt-in: set FRUIT3DGSPP_REAL_DINOTXT=1"
    if sys.version_info < (3, 10):
        return "DINOv3 source needs Python >= 3.10 (use the loopmap env)"
    f = load_config(CFG)["features"]
    for key in ("language_weights", "bpe_vocab", "visual_weights"):
        if not f[key] or not os.path.isfile(f[key]):
            return "BLOCKED: features.{} not available ({!r})".format(key, f[key])
    return None


@unittest.skipIf(_real_skip_reason() is not None, str(_real_skip_reason()))
class RealDinoTxtSmokeTests(unittest.TestCase):
    """Actual checkpoint, actual inference (opt-in)."""

    @classmethod
    def setUpClass(cls):
        from fruit3dgspp.features.encoders import load_language_model
        cls.cfg = load_config(CFG)
        cls.model, cls.tokenizer, cls.ident = load_language_model(cls.cfg)   # raises on key mismatch

    def test_text_embeddings_finite_unit_distinct(self):
        from fruit3dgspp.features.encoders import encode_text
        labels = ["lemon", "leaf", "wall", "electrical outlet"]
        emb = encode_text(self.model, self.tokenizer, self.ident, labels, self.cfg["query"]["prompt_templates"], self.cfg)
        V = np.asarray(emb.vectors, dtype=np.float64)
        self.assertEqual(V.shape, (4, 1024))
        self.assertTrue(np.isfinite(V).all())
        np.testing.assert_allclose(np.linalg.norm(V, axis=1), 1.0, atol=1e-5)
        C = V @ V.T
        self.assertTrue((C[~np.eye(4, dtype=bool)] < 0.999).all())       # distinct prompts differ

    def test_dense_maps_shapes_and_backbone_space_identity(self):
        from fruit3dgspp.features.encoders import VISUAL_SPACE_ID, extract_language_features, language_space_id
        h, w = 96, 160
        yy, xx = np.mgrid[0:h, 0:w]
        img = np.stack([xx * 255 // (w - 1), yy * 255 // (h - 1), (xx + yy) * 255 // (w + h - 2)], -1).astype(np.uint8)
        cfg = dict(self.cfg, features=dict(self.cfg["features"], language_patch_source="head"))
        head, raw = extract_language_features(self.model, dict(self.ident, patch_source="head"), img, "synthetic", cfg, 1)
        self.assertEqual(head.features.shape, (6, 10, 1024))
        self.assertTrue(np.isfinite(head.features).all() and np.isfinite(raw.features).all())
        self.assertEqual(raw.space_id, VISUAL_SPACE_ID)
        self.assertNotEqual(head.space_id, VISUAL_SPACE_ID)
        cos = (head.features * raw.features).sum(-1)
        self.assertLess(float(np.median(cos)), 0.99)                    # head tokens are a different space
        cfg_b = dict(self.cfg, features=dict(self.cfg["features"], language_patch_source="backbone"))
        al, raw_b = extract_language_features(self.model, self.ident, img, "synthetic", cfg_b, 1)
        self.assertEqual(al.space_id, language_space_id("backbone"))
        self.assertEqual(al.space_id, VISUAL_SPACE_ID)
        np.testing.assert_allclose(al.features, raw_b.features, atol=1e-6)   # one space, identical tokens


if __name__ == "__main__":
    unittest.main()
