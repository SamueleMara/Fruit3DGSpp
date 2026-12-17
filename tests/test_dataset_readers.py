"""Seed point cloud reading (scene.dataset_readers.fetchPly)."""
import os
import shutil
import sys
import tempfile
import unittest

import numpy as np
from plyfile import PlyData, PlyElement

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from scene.dataset_readers import fetchPly, storePly  # noqa: E402


class FetchPlyTests(unittest.TestCase):

    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.xyz = np.array([[0, 0, 0], [1, 2, 3]], dtype=np.float32)
        self.rgb = np.array([[255, 0, 0], [0, 128, 255]], dtype=np.uint8)

    def tearDown(self):
        shutil.rmtree(self.tmp)

    def test_ply_without_normals_reads_with_zero_normals(self):
        # x, y, z, red, green, blue only (as written by COLMAP / other SfM tools)
        dtype = [('x', 'f4'), ('y', 'f4'), ('z', 'f4'), ('red', 'u1'), ('green', 'u1'), ('blue', 'u1')]
        v = np.empty(2, dtype=dtype)
        v['x'], v['y'], v['z'] = self.xyz.T
        v['red'], v['green'], v['blue'] = self.rgb.T
        path = os.path.join(self.tmp, "points3D.ply")
        PlyData([PlyElement.describe(v, 'vertex')]).write(path)
        pcd = fetchPly(path)
        np.testing.assert_allclose(pcd.points, self.xyz)
        np.testing.assert_allclose(pcd.colors, self.rgb / 255.0)
        np.testing.assert_array_equal(pcd.normals, np.zeros((2, 3)))

    def test_ply_written_by_storePly_round_trips(self):
        path = os.path.join(self.tmp, "points3D.ply")
        storePly(path, self.xyz, self.rgb)
        pcd = fetchPly(path)
        np.testing.assert_allclose(pcd.points, self.xyz)
        np.testing.assert_allclose(pcd.colors, self.rgb / 255.0)


if __name__ == "__main__":
    unittest.main()
