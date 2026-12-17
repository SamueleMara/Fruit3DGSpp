"""Partitioned training: scene split (utils/colmap_partition.py) and model merge
(utils/partition_merge.py).

All scenes here are SYNTHETIC fixtures built in the tests (a ring of cameras
around a sphere of SfM points); they check the bookkeeping, not reconstruction
quality.
"""
import json
import os
import shutil
import sys
import tempfile
import unittest
from argparse import ArgumentParser, Namespace

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from arguments import ModelParams, write_cfg_args  # noqa: E402
from utils.colmap_partition import (in_cell, layout_frame, load_partition,  # noqa: E402
                                    partition_scene, scene_extent, split_cells, to_local)
from utils.partition_merge import (merge_partitioned_models, read_cfg_args, read_vertices,  # noqa: E402
                                   write_vertices)
from utils.read_write_model import Camera, Image, Point3D, read_model, write_model  # noqa: E402


def synthetic_ring_scene(n_cams=12, n_points=600, radius=5.0, seed=0):
    """SYNTHETIC COLMAP model: cameras on a horizontal ring around a unit sphere
    of points; each camera observes the points on the hemisphere facing it."""
    rng = np.random.default_rng(seed)
    cameras = {1: Camera(id=1, model="PINHOLE", width=100, height=80, params=np.array([90.0, 90.0, 50.0, 40.0]))}
    pts = rng.normal(size=(n_points, 3))
    pts /= np.linalg.norm(pts, axis=1, keepdims=True)
    angles = np.linspace(0, 2 * np.pi, n_cams, endpoint=False)
    centers = np.stack([radius * np.cos(angles), radius * np.sin(angles), 0.3 * np.sin(3 * angles)], axis=1)
    images, tracks = {}, {p: [] for p in range(n_points)}
    for k, c in enumerate(centers):
        image_id = k + 1
        seen = np.nonzero(pts @ c > 0.2 * radius)[0]
        for j, p in enumerate(seen):
            tracks[int(p)].append((image_id, j))
        # identity rotation: centre C = -t
        images[image_id] = Image(id=image_id, qvec=np.array([1.0, 0, 0, 0]), tvec=-c, camera_id=1,
                                 name="img_{:03d}.jpg".format(k), xys=np.zeros((len(seen), 2)),
                                 point3D_ids=seen.astype(np.int64) + 1)
    points3D = {}
    for p in range(n_points):
        if tracks[p]:
            ids, idx = zip(*tracks[p])
            points3D[p + 1] = Point3D(id=p + 1, xyz=pts[p], rgb=np.array([10, 20, 30]), error=0.0,
                                      image_ids=np.array(ids), point2D_idxs=np.array(idx))
    return cameras, images, points3D


class SplitCellsTests(unittest.TestCase):

    def test_cells_tile_space_and_balance_points(self):
        rng = np.random.default_rng(1)
        cams = rng.normal(size=(40, 3)) * [5, 3, 0.5]
        probe = rng.normal(size=(5000, 3)) * 10
        for n in (1, 2, 3, 4, 5):
            cells = split_cells(cams, n)
            self.assertEqual(len(cells), n)
            owners = np.stack([in_cell(probe, lo, hi) for lo, hi in cells]).sum(axis=0)
            np.testing.assert_array_equal(owners, 1)  # every point in exactly one cell
            counts = [int(in_cell(cams, lo, hi).sum()) for lo, hi in cells]
            self.assertEqual(sum(counts), 40)
            self.assertLessEqual(max(counts), 2 * min(counts) + 1)

    def test_point_on_a_cut_belongs_to_one_cell(self):
        cams = np.array([[0.0, 0, 0], [1, 0, 0], [2, 0, 0], [3, 0, 0]])
        cells = split_cells(cams, 2)
        owners = sum(in_cell(cams, lo, hi).astype(int) for lo, hi in cells)
        np.testing.assert_array_equal(owners, 1)

    def test_too_many_parts_raises(self):
        with self.assertRaises(ValueError):
            split_cells(np.zeros((1, 3)), 2)


class PartitionSceneTests(unittest.TestCase):

    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.src = os.path.join(self.tmp, "scene")
        os.makedirs(os.path.join(self.src, "sparse", "0"))
        os.makedirs(os.path.join(self.src, "images"))
        self.model = synthetic_ring_scene()
        write_model(*self.model, os.path.join(self.src, "sparse", "0"), ext=".bin")
        self.out = os.path.join(self.tmp, "out")

    def tearDown(self):
        shutil.rmtree(self.tmp)

    def test_parts_are_valid_colmap_subsets(self):
        cameras, images, points3D = self.model
        manifest = partition_scene(self.src, self.out, 4)
        self.assertEqual(len(manifest["parts"]), 4)
        covered = set()
        for part in manifest["parts"]:
            sub_cams, sub_imgs, sub_pts = read_model(os.path.join(part["dataset"], "sparse", "0"))
            self.assertTrue(os.path.islink(os.path.join(part["dataset"], "images")))
            self.assertTrue(os.path.exists(os.path.join(part["dataset"], "sparse", "0", "points3D.ply")))
            ids = set(sub_imgs)
            covered |= ids
            self.assertLess(len(ids), len(images))  # a part does not need every image
            # exactly the points observed by the part's images, tracks cut to them
            expected = {p for p, pt in points3D.items() if ids & set(pt.image_ids.tolist())}
            self.assertEqual(set(sub_pts), expected)
            for pt in sub_pts.values():
                self.assertTrue(set(pt.image_ids.tolist()) <= ids)
            self.assertEqual(part["num_images"], len(ids))
        self.assertEqual(covered, set(images))  # no image dropped

    def test_manifest_keeps_full_scene_extent_and_frame(self):
        manifest = partition_scene(self.src, self.out, 2)
        self.assertAlmostEqual(manifest["scene_extent"], scene_extent(self.model[1]))
        _, origin, axes, cells = load_partition(self.out)
        o, a = layout_frame(np.stack([p.xyz for _, p in sorted(self.model[2].items())]))
        np.testing.assert_allclose(origin, o)
        np.testing.assert_allclose(axes, a)
        self.assertEqual(len(cells), 2)


class MergeTests(unittest.TestCase):
    """Fake part models whose Gaussians are the same SYNTHETIC grid in every part."""

    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        src = os.path.join(self.tmp, "scene")
        os.makedirs(os.path.join(src, "sparse", "0"))
        os.makedirs(os.path.join(src, "images"))
        write_model(*synthetic_ring_scene(), os.path.join(src, "sparse", "0"), ext=".bin")
        self.out = os.path.join(self.tmp, "out")
        self.manifest = partition_scene(src, self.out, 3)
        g = np.linspace(-6, 6, 13)
        xyz = np.stack(np.meshgrid(g, g, g, indexing="ij"), axis=-1).reshape(-1, 3)
        self.xyz = xyz
        for k, part in enumerate(self.manifest["parts"]):
            self._fake_model(part["name"], k, iterations=(7000, 30000))

    def tearDown(self):
        shutil.rmtree(self.tmp)

    def _fake_model(self, name, k, iterations, extra_attr=False):
        model = os.path.join(self.out, "models", name)
        fields = [("x", "f4"), ("y", "f4"), ("z", "f4"), ("opacity", "f4"), ("semantics", "f4")]
        if extra_attr:
            fields.append(("extra", "f4"))
        v = np.zeros(len(self.xyz), dtype=fields)
        v["x"], v["y"], v["z"] = self.xyz.T
        v["opacity"] = k  # tells which part a merged Gaussian came from
        for it in iterations:
            write_vertices(os.path.join(model, "point_cloud", "iteration_{}".format(it), "point_cloud.ply"), v)
        write_cfg_args(model, Namespace(source_path="/part/{}".format(name), model_path=model, sh_degree=3))
        with open(os.path.join(model, "cameras.json"), "w") as f:
            json.dump([{"id": 0, "img_name": "img_{:03d}".format(k)}, {"id": 1, "img_name": "shared"}], f)

    def test_every_location_kept_once_by_its_cell(self):
        report = merge_partitioned_models(self.out)
        self.assertEqual(report["iteration"], 30000)
        merged = read_vertices(os.path.join(self.out, "merged", "point_cloud", "iteration_30000", "point_cloud.ply"))
        self.assertEqual(len(merged), len(self.xyz))  # no duplicate, no loss
        got = np.stack([merged["x"], merged["y"], merged["z"]], axis=1)
        self.assertEqual(len(np.unique(got.round(4), axis=0)), len(self.xyz))
        _, origin, axes, cells = load_partition(self.out)
        local = to_local(got, origin, axes)
        for k, (lo, hi) in enumerate(cells):
            np.testing.assert_array_equal(in_cell(local, lo, hi), merged["opacity"] == k)

    def test_metadata_points_to_full_dataset(self):
        merge_partitioned_models(self.out)
        merged_dir = os.path.join(self.out, "merged")
        cfg = read_cfg_args(merged_dir)
        self.assertEqual(cfg.source_path, self.manifest["source_path"])
        self.assertEqual(cfg.model_path, os.path.abspath(merged_dir))
        with open(os.path.join(merged_dir, "cameras.json")) as f:
            cams = json.load(f)
        self.assertEqual(sorted(c["img_name"] for c in cams), ["img_000", "img_001", "img_002", "shared"])
        self.assertEqual([c["id"] for c in cams], list(range(4)))

    def test_iteration_missing_in_a_part_raises(self):
        self._fake_model(self.manifest["parts"][0]["name"], 0, iterations=(7000,))
        shutil.rmtree(os.path.join(self.out, "models", self.manifest["parts"][1]["name"], "point_cloud",
                                   "iteration_30000"))
        with self.assertRaises(FileNotFoundError):
            merge_partitioned_models(self.out, iteration=30000)
        self.assertEqual(merge_partitioned_models(self.out)["iteration"], 7000)

    def test_different_ply_layouts_raise(self):
        shutil.rmtree(os.path.join(self.out, "models", self.manifest["parts"][0]["name"]))
        self._fake_model(self.manifest["parts"][0]["name"], 0, iterations=(30000,), extra_attr=True)
        with self.assertRaises(ValueError):
            merge_partitioned_models(self.out, iteration=30000)


class SceneExtentOptionTests(unittest.TestCase):

    def test_option_default_and_parse(self):
        parser = ArgumentParser()
        mp = ModelParams(parser)
        self.assertEqual(mp.extract(parser.parse_args(["-s", "/x"])).scene_extent, 0.0)
        self.assertEqual(mp.extract(parser.parse_args(["-s", "/x", "--scene_extent", "2.5"])).scene_extent, 2.5)


if __name__ == "__main__":
    unittest.main()
