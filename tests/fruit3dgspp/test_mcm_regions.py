"""MCM integration, Stage A (proposal cache) and Stage B (local regions) on SYNTHETIC inputs (CPU, no SAM weights).

The SAM generator is replaced by a FAKE one (fixed square / full-image / tiny masks per image); images, the
COLMAP model, semantic.json and feature-cache entries are hand-made fixtures. Nothing here is a result.
"""
import os
import shutil
import tempfile
import unittest

import numpy as np

import _setup  # noqa: F401

from fruit3dgspp.features import mcm_regions as MR


def _masks_equal(a, b, H, W):
    return all(np.array_equal(x.full(H, W), y.full(H, W)) for x, y in zip(a, b)) and len(a) == len(b)


class CroppedMaskTests(unittest.TestCase):

    def test_pack_roundtrip_window_union(self):
        rng = np.random.default_rng(0)
        H, W = 37, 53
        masks = []
        for _ in range(6):
            full = np.zeros((H, W), bool)
            y0, x0 = rng.integers(0, H - 5), rng.integers(0, W - 5)
            full[y0:y0 + rng.integers(1, 12), x0:x0 + rng.integers(1, 15)] = rng.random() > -1
            full &= rng.random((H, W)) > 0.2
            m = MR.RegionMask.from_full(full)
            if m is not None:
                masks.append(m)
                np.testing.assert_array_equal(m.full(H, W), full)
        back = MR.unpack_masks(**MR.pack_masks(masks))
        self.assertTrue(_masks_equal(masks, back, H, W))                 # lossless
        u = MR.union_masks(masks[0], masks[1])
        np.testing.assert_array_equal(u.full(H, W), masks[0].full(H, W) | masks[1].full(H, W))
        self.assertEqual(MR.unpack_masks(**MR.pack_masks([])), [])

    def test_nearest_mapping_is_discrete_and_checks_aspect(self):
        full = np.zeros((40, 60), bool)
        full[10:20, 30:33] = True
        full[0, 0] = True
        m = MR.RegionMask.from_full(full)
        same, kept = MR.map_masks_nearest([m], 40, 60, 40, 60)
        np.testing.assert_array_equal(same[0].full(40, 60), full)
        half, kept = MR.map_masks_nearest([m], 40, 60, 20, 30)
        ref = full[MR.nearest_index(40, 20)][:, MR.nearest_index(60, 30)]
        np.testing.assert_array_equal(half[0].full(20, 30), ref)        # exactly the nearest source pixels
        with self.assertRaises(ValueError):
            MR.map_masks_nearest([m], 40, 60, 40, 40)                   # aspect ratio differs


class FakeGenerator(object):
    """FAKE SAM (synthetic): the bright square, the whole image, and a 2 x 2 blob below min_area_px."""

    def generate(self, rgb):
        bright = rgb.sum(-1) > 600
        tiny = np.zeros(bright.shape, bool)
        tiny[0:2, 0:2] = True
        out = []
        for k, seg in enumerate((bright, np.ones(bright.shape, bool), tiny)):
            out.append({"segmentation": seg, "predicted_iou": 0.9 + 0.01 * k, "stability_score": 0.97,
                        "crop_box": [0, 0, rgb.shape[1], rgb.shape[0]], "point_coords": [[1.0, 2.0]]})
        return out


class ProposalStageTests(unittest.TestCase):

    def setUp(self):
        from PIL import Image
        from utils.read_write_model import Camera, Image as CImage, write_model
        from fruit3dgspp.io import feature_dir, sha256_file, write_json
        self.tmp = tempfile.mkdtemp()
        self.dataset, self.out = os.path.join(self.tmp, "ds"), os.path.join(self.tmp, "run")
        for d in ("images", "masks", "sparse/0"):
            os.makedirs(os.path.join(self.dataset, d))
        with open(os.path.join(self.dataset, "masks", "decoy.png"), "w") as f:
            f.write("must never be opened")
        self.names = ["v0.png", "v1.png", "v2.png"]
        images = {}
        self.space = "toy_space"
        for k, n in enumerate(self.names):
            img = np.zeros((24, 32, 3), np.uint8)
            img[4 + k:14 + k, 6:18] = 255
            Image.fromarray(img).save(os.path.join(self.dataset, "images", n))
            images[k + 1] = CImage(id=k + 1, qvec=np.array([1.0, 0, 0, 0]), tvec=np.zeros(3), camera_id=1, name=n,
                                   xys=np.zeros((0, 2)), point3D_ids=np.zeros(0, np.int64))
            meta = os.path.join(feature_dir(self.out, self.space), os.path.splitext(n)[0] + ".json")
            os.makedirs(os.path.dirname(meta), exist_ok=True)
            write_json(meta, {"image_sha256": sha256_file(os.path.join(self.dataset, "images", n))})
        write_model({1: Camera(1, "PINHOLE", 32, 24, np.array([30.0, 30.0, 16.0, 12.0]))}, images, {},
                    os.path.join(self.dataset, "sparse", "0"), ext=".txt")
        roles = {n: {"features": n != "v2.png", "heldout": n == "v2.png"} for n in self.names}   # v2 held out
        self.sid = "sem_toy"
        write_json(os.path.join(self.out, "semantics", self.sid, "semantic.json"),
                   {"view_roles": roles, "space_id": self.space, "input_digest": "x", "geometry_hash": "g",
                    "camera_hash": "c"})
        self.ckpt = os.path.join(self.tmp, "fake_sam.pth")
        with open(self.ckpt, "wb") as f:
            f.write(b"FAKE checkpoint bytes (synthetic test)")
        self.pkg = os.path.join(self.tmp, "fake_pkg")
        os.makedirs(self.pkg)
        with open(os.path.join(self.pkg, "__init__.py"), "w") as f:
            f.write("# fake segment_anything source (synthetic test)\n")
        self.saved = (MR.import_sam, MR.sam_generator)
        MR.import_sam = lambda repo="": (None, self.pkg)
        MR.sam_generator = lambda mc: FakeGenerator()

    def tearDown(self):
        MR.import_sam, MR.sam_generator = self.saved
        shutil.rmtree(self.tmp)

    def _cfg(self, *extra):
        from fruit3dgspp.config import load_config
        return load_config(None, ["mcm.sam_checkpoint={}".format(self.ckpt)] + list(extra))

    def test_cache_identity_resume_and_audit(self):
        from fruit3dgspp.io import sha256_file
        r = MR.stage_propose_regions(self.dataset, self.out, self._cfg(), self.sid)
        self.assertEqual(r["status"], "DONE", r)
        self.assertEqual(r["mask_files_opened"], [])
        self.assertEqual((r["views"], r["computed"], r["proposals_total"]), (2, 2, 4))   # tiny blob dropped
        rdir, man = MR.load_regions(self.out, r["region_id"])
        self.assertEqual(sorted(man["views"]), ["v0.png", "v1.png"])                     # held-out view excluded
        self.assertTrue(man["complete"])
        self.assertEqual(man["views"]["v0.png"]["image_sha256"],
                         sha256_file(os.path.join(self.dataset, "images", "v0.png")))
        self.assertEqual(man["payload"]["checkpoint_sha256"], sha256_file(self.ckpt))
        masks, info, (H0, W0), frec = MR.read_view_proposals(rdir, man, "v1.png")
        self.assertEqual((H0, W0, len(masks)), (24, 32, 2))
        self.assertEqual(masks[0].bbox, (6, 5, 17, 14))
        self.assertEqual(masks[0].area, 120)
        self.assertAlmostEqual(float(info["predicted_iou"][1]), 0.91, places=5)
        # resume skips; same settings -> same id; other settings -> another id
        r2 = MR.stage_propose_regions(self.dataset, self.out, self._cfg(), self.sid, resume=True)
        self.assertEqual((r2["region_id"], r2["computed"], r2["skipped"]), (r["region_id"], 0, 2))
        r3 = MR.stage_propose_regions(self.dataset, self.out, self._cfg("mcm.points_per_side=32"), self.sid)
        self.assertNotEqual(r3["region_id"], r["region_id"])
        # validation against the semantic field and the dataset
        from fruit3dgspp.io import read_json
        srec = read_json(os.path.join(self.out, "semantics", self.sid, "semantic.json"))
        self.assertEqual(sorted(MR.check_regions(man, srec, ["v1.png", "v0.png"], self.dataset)), ["v0.png", "v1.png"])
        with self.assertRaises(ValueError):
            MR.check_regions(man, srec, ["v0.png"], self.dataset)                          # cameras differ
        with open(os.path.join(self.dataset, "images", "v0.png"), "ab") as f:
            f.write(b"0")
        with self.assertRaises(ValueError):
            MR.check_regions(man, srec, ["v0.png", "v1.png"], self.dataset)                # image bytes changed

    def test_blocked_and_refused_inputs(self):
        b = MR.stage_propose_regions(self.dataset, self.out, self._cfg("mcm.sam_checkpoint=/nonexistent.pth"),
                                     self.sid)
        self.assertEqual(b["status"], "BLOCKED")
        self.assertIn("sam_checkpoint", b["reason"])
        MR.import_sam = self.saved[0]                    # the real import, with a repo lacking the package
        b = MR.stage_propose_regions(self.dataset, self.out, self._cfg("mcm.sam_repo={}".format(self.tmp)), self.sid)
        self.assertEqual(b["status"], "BLOCKED")
        MR.import_sam = lambda repo="": (None, self.pkg)
        from fruit3dgspp.io import write_json
        meta = os.path.join(self.out, "features", self.space, "v1.json")
        write_json(meta, {"image_sha256": "0" * 64})
        with self.assertRaises(ValueError):                                                # cache of other bytes
            MR.stage_propose_regions(self.dataset, self.out, self._cfg(), self.sid)

    def test_corrupt_or_foreign_artifacts_are_refused(self):
        r = MR.stage_propose_regions(self.dataset, self.out, self._cfg(), self.sid)
        rdir, man = MR.load_regions(self.out, r["region_id"])
        f = os.path.join(rdir, man["views"]["v0.png"]["file"])
        with open(f, "ab") as fh:
            fh.write(b"x")
        with self.assertRaises(ValueError):
            MR.read_view_proposals(rdir, man, "v0.png")                                    # sha256 changed
        os.remove(f)
        os.symlink(os.path.join(self.dataset, "masks", "decoy.png"), f)
        with self.assertRaises(ValueError):
            MR.read_view_proposals(rdir, man, "v0.png")                                    # resolves into masks/
        man["payload"]["settings"]["points_per_side"] = 1
        from fruit3dgspp.io import write_json
        write_json(os.path.join(rdir, "regions.json"), man)
        with self.assertRaises(ValueError):
            MR.load_regions(self.out, r["region_id"])                                      # edited manifest


def _evidence(cls_map, feats=None, edge=None, depth=None, known=None):
    """Synthetic ViewEvidence: one-hot class probabilities from a class map, unit tokens per pixel (grid = pixels)."""
    H, W = cls_map.shape
    num = np.zeros((4, H, W), np.float32)
    K = np.ones((H, W), np.float32) if known is None else known.astype(np.float32)
    for c in range(4):
        num[c] = (cls_map == c) * K
    tok = np.arange(H * W).reshape(H, W)
    F = feats if feats is not None else np.eye(8, dtype=np.float32)[np.clip(cls_map, 0, 7)].reshape(H * W, 8)
    edge = np.zeros((H, W), np.float32) if edge is None else edge
    grad = None
    if depth is not None:
        from fruit3dgspp.third_party.mcm.merge import depth_gradients
        grad = depth_gradients(depth, 1.0)
    return MR.ViewEvidence(num, K, 1.0 - K, tok, F, edge, depth, grad)


def _box(H, W, y0, y1, x0, x1):
    m = np.zeros((H, W), bool)
    m[y0:y1, x0:x1] = True
    return MR.RegionMask.from_full(m)


class LocalRegionTests(unittest.TestCase):

    def setUp(self):
        from fruit3dgspp.config import load_config
        self.mc = load_config(None)["mcm"]

    def test_region_scores_pooling_and_purity(self):
        from fruit3dgspp.features.grid import make_grid_transform, pixel_token_index
        H, W = 20, 30
        cls_map = np.full((H, W), 2)
        cls_map[5:15, 5:15] = 1
        known = np.ones((H, W))
        known[:, 25:] = 0.0                                       # unknown part of the image
        ev = _evidence(cls_map, known=known)
        st = MR.region_stats(_box(H, W, 5, 15, 5, 15), ev)
        np.testing.assert_allclose(st["q"], [0, 1, 0, 0])
        self.assertTrue(MR.confident(st, self.mc, 0.05))
        mixed = MR.region_stats(_box(H, W, 0, 20, 20, 30), ev)   # half unknown -> known_frac 0.5
        self.assertAlmostEqual(mixed["known_frac"], 0.5)
        lowcov = MR.region_stats(_box(H, W, 0, 20, 26, 30), ev)  # fully unknown: no class, not confident
        self.assertEqual(lowcov["winner"], -1)
        self.assertFalse(MR.confident(lowcov, self.mc, 0.05))
        # token grid coarser than the render + invalid tokens: descriptor ignores them, purity < 1
        g = make_grid_transform(H, W, 10)
        tok = pixel_token_index(g, H, W)
        F = np.eye(8, dtype=np.float32)[np.arange(g.grid_h * g.grid_w) % 8]
        F[0] = np.nan                                            # an invalid token must never be read
        tok = np.where(tok == 0, -1, tok)
        ev2 = MR.ViewEvidence(ev.num, ev.K, ev.U, tok, F, ev.edge)
        st2 = MR.region_stats(_box(H, W, 12, 16, 12, 16), ev2)
        self.assertTrue(np.all(np.isfinite(st2["descriptor"])))
        self.assertAlmostEqual(float(np.linalg.norm(st2["descriptor"])), 1.0, places=5)
        self.assertLess(st2["token_purity"], 0.5)                # a tiny region inside big tokens

    def test_arbitration_tiny_nested_ambiguous_and_disjoint(self):
        H, W = 40, 60
        cls_map = np.full((H, W), 2)
        cls_map[5:15, 5:15] = 1
        cls_map[5:15, 16:26] = 1
        cls_map[30:36, 40:46] = 1                                # tiny fruit (36 px)
        ev = _evidence(cls_map)
        a, b = _box(H, W, 5, 15, 5, 15), _box(H, W, 5, 15, 16, 26)
        parent = _box(H, W, 4, 16, 4, 27)                        # contains both fruits (mostly fruit)
        tiny = _box(H, W, 30, 36, 40, 46)
        leaf = _box(H, W, 0, 40, 0, 60)
        # different-class, non-nested overlap: a target box and a leaf box crossing it
        cross_t, cross_l = _box(H, W, 20, 30, 0, 10), _box(H, W, 25, 35, 5, 20)
        cls_map2 = cls_map.copy()
        cls_map2[20:30, 0:10] = 1
        ev = _evidence(cls_map2)
        masks = [parent, a, b, tiny, leaf, cross_t, cross_l]
        st = [MR.region_stats(m, ev) for m in masks]
        cls = np.array([MR.region_class(s, self.mc, 0.05) for s in st])
        self.assertEqual(list(cls), [1, 1, 1, 1, 2, 1, 2])
        label, pieces, rep = MR.arbitrate(masks, cls, np.ones(len(masks)), H, W, 0.9, 16)
        src = [s for _, s in pieces]
        self.assertIn(3, src)                                    # tiny fruit survives
        piece_of = {s: [m for m, ss in pieces if ss == s] for s in set(src)}
        np.testing.assert_array_equal(piece_of[1][0].full(H, W), a.full(H, W))   # children keep their pixels
        np.testing.assert_array_equal(piece_of[2][0].full(H, W), b.full(H, W))
        self.assertGreater(rep["ambiguous_pixels"], 0)           # target x leaf crossing, not nested
        self.assertTrue(np.all(label[25:30, 5:10] == -1))
        cover = np.zeros((H, W), int)
        for m, _ in pieces:
            cover += m.full(H, W)
        self.assertLessEqual(cover.max(), 1)                     # disjoint
        np.testing.assert_array_equal(cover > 0, label >= 0)

    def test_merge_gates(self):
        H, W = 30, 60
        cls_map = np.full((H, W), 2)
        cls_map[5:25, 5:25] = 1
        cls_map[5:25, 25:45] = 1
        ev = _evidence(cls_map)
        mk = lambda rid, m, src: MR.Region(rid, m, [src], MR.region_stats(m, ev),  # noqa: E731
                                           MR.region_class(MR.region_stats(m, ev), self.mc, 0.05), 0.9)
        left, right = _box(H, W, 5, 25, 5, 25), _box(H, W, 5, 25, 25, 45)
        # identical fruit features, no edge, flat depth: the two target halves merge
        regs, rep = MR.merge_regions([mk(0, left, 0), mk(1, right, 1)], ev, self.mc, 0.05)
        self.assertEqual((len(regs), rep["num_merges"]), (1, 1))
        self.assertEqual(sorted(regs[0].sources), [0, 1])
        self.assertEqual(regs[0].stats["area"], 800)             # statistics of the union, not a sum of copies
        # a strong image edge on their shared boundary vetoes (legacy MCM rule)
        edge = np.zeros((H, W), np.float32)
        edge[:, 23:27] = 1.0
        ev_e = _evidence(cls_map, edge=edge)
        regs, rep = MR.merge_regions([MR.Region(0, left, [0], MR.region_stats(left, ev_e), 1, 0.9),
                                      MR.Region(1, right, [1], MR.region_stats(right, ev_e), 1, 0.9)],
                                     ev_e, self.mc, 0.05)
        self.assertEqual(len(regs), 2)
        self.assertEqual(rep["rejected_by_reason"], {"legacy_rule": 1})
        # a rendered depth step between two target regions vetoes
        depth = np.full((H, W), 0.2, np.float32)
        depth[:, 25:] = 0.9
        ev_d = _evidence(cls_map, depth=depth)
        regs, rep = MR.merge_regions([MR.Region(0, left, [0], MR.region_stats(left, ev_d), 1, 0.9),
                                      MR.Region(1, right, [1], MR.region_stats(right, ev_d), 1, 0.9)],
                                     ev_d, self.mc, 0.05)
        self.assertEqual(len(regs), 2)
        # identical features but confidently different classes never merge; target + unknown never merge
        f_same = np.tile(np.eye(8, dtype=np.float32)[0], (H * W, 1))
        cls2 = cls_map.copy()
        cls2[5:25, 25:45] = 2
        ev_c = _evidence(cls2, feats=f_same)
        r0 = MR.Region(0, left, [0], MR.region_stats(left, ev_c), 1, 0.9)
        r1 = MR.Region(1, right, [1], MR.region_stats(right, ev_c), 2, 0.9)
        r2 = MR.Region(1, right, [1], MR.region_stats(right, ev_c), -1, 0.9)
        self.assertEqual(len(MR.merge_regions([r0, r1], ev_c, self.mc, 0.05)[0]), 2)
        self.assertEqual(len(MR.merge_regions([r0, r2], ev_c, self.mc, 0.05)[0]), 2)
        self.assertEqual(MR.class_gate(r0, r1), "class_conflict")
        self.assertEqual(MR.class_gate(r0, r2), "target_needs_confident_target_partner")

    def test_build_view_regions_without_and_with_merge(self):
        H, W = 30, 60
        cls_map = np.full((H, W), 2)
        cls_map[5:25, 5:45] = 1
        ev = _evidence(cls_map)
        masks = [_box(H, W, 5, 25, 5, 25), _box(H, W, 5, 25, 25, 45), _box(H, W, 0, 30, 0, 60)]
        for merge, n in ((False, 3), (True, 2)):
            mc = dict(self.mc, local_merge=merge)
            res = MR.build_view_regions(masks, np.ones(3), ev, mc, 0.05, 8)
            self.assertEqual(len(res["regions"]), n)
            self.assertEqual(sorted(np.unique(res["label"])), list(range(n)))
            self.assertEqual(sorted(r.cls for r in res["regions"]), sorted([1, 1, 2][:n] if not merge else [1, 2]))


if __name__ == "__main__":
    unittest.main()
