"""Surface graph, multi-view boundary evidence and pair mining (spec 13, tests 4 and 5).

All scenes are SYNTHETIC: flat opaque strips / a sphere cap made of small
Gaussians in front of a background plane, seen by pinhole cameras.
"""
import types
import unittest

import numpy as np

import _setup  # noqa: F401
from fruit3dgspp.config import load_config
from fruit3dgspp.geometry.surface_graph import build_surface_graph
from fruit3dgspp.reasoning.pair_mining import (BOUNDARY, LOCAL, constrained_fragments, cue_thresholds,
                                               mine_pairs)
from test_lifting import HAVE_FEATURES, TAN

if HAVE_FEATURES:
    import torch
    import torch.nn.functional as F


def plane_points(x0, x1, y0, y1, z, step):
    xs, ys = np.arange(x0, x1 + 1e-9, step), np.arange(y0, y1 + 1e-9, step)
    X, Y = np.meshgrid(xs, ys)
    return np.stack([X.ravel(), Y.ravel(), np.full(X.size, z)], 1)


def camera(H, W, t=(0.0, 0.0, 0.0), name="c.png"):
    """Pinhole camera at position t looking along +z (60 deg FoV)."""
    zn, zf = 0.01, 100.0
    view = torch.eye(4, device="cuda")
    view[3, :3] = -torch.tensor(t, dtype=torch.float32, device="cuda")      # row-vector world->view
    proj = torch.zeros(4, 4, device="cuda")
    proj[0, 0] = proj[1, 1] = 1 / TAN
    proj[3, 2] = 1.0
    proj[2, 2] = zf / (zf - zn)
    proj[2, 3] = -(zf * zn) / (zf - zn)
    full = view.unsqueeze(0).bmm(proj.T.unsqueeze(0)).squeeze(0)
    import math
    fov = 2 * math.atan(TAN)
    return types.SimpleNamespace(image_height=H, image_width=W, FoVx=fov, FoVy=fov, world_view_transform=view,
                                 full_proj_transform=full, camera_center=torch.tensor(t, dtype=torch.float32, device="cuda"),
                                 image_name=name)


def flat_gaussians(points, scale_xy, scale_z, opacity=0.99):
    n = len(points)
    s = np.tile([scale_xy, scale_xy, scale_z], (n, 1))
    return types.SimpleNamespace(
        get_xyz=torch.tensor(points, dtype=torch.float32, device="cuda"),
        get_opacity=torch.full((n, 1), opacity, device="cuda"),
        get_scaling=torch.tensor(s, dtype=torch.float32, device="cuda"),
        get_rotation=F.normalize(torch.tensor(np.tile([1.0, 0, 0, 0], (n, 1)), dtype=torch.float32,
                                              device="cuda"), dim=1),
        active_sh_degree=0)


def strips_scene(gap=0.08, background=True, step=0.04):
    a = plane_points(-0.9, -gap / 2, -0.6, 0.6, 3.0, step)
    b = plane_points(gap / 2, 0.9, -0.6, 0.6, 3.0, step)
    parts = [a, b]
    owner = [np.zeros(len(a), int), np.ones(len(b), int)]
    if background:
        bg = plane_points(-3.0, 3.0, -2.2, 2.2, 6.0, 0.04)
        parts.append(bg)
        owner.append(np.full(len(bg), 2))
    return np.concatenate(parts), np.concatenate(owner)


class GraphCPUTests(unittest.TestCase):

    def test_symmetric_bounded_duplicates_isolated_and_invalid_normals(self):
        rng = np.random.default_rng(0)
        pts = np.concatenate([plane_points(0, 1, 0, 1, 0, 0.05), [[0.5, 0.5, 0.0]],     # duplicate centre
                              [[50.0, 50, 50]], rng.normal(size=(300, 3)) * 0.2 + [5, 5, 5]])
        cfg = load_config(None)["graph"]
        g = build_surface_graph(pts, np.zeros_like(pts), np.ones(len(pts), bool), cfg)
        self.assertTrue(np.all(g["i"] < g["j"]))
        self.assertEqual(len(set(zip(g["i"].tolist(), g["j"].tolist()))), len(g["i"]))
        h = g["node_h"]
        d = np.linalg.norm(pts[g["i"]] - pts[g["j"]], axis=1)
        self.assertTrue(np.all(d <= cfg["radius_relative"] * np.sqrt(h[g["i"]] * h[g["j"]]) + 1e-12))
        self.assertGreaterEqual(g["diagnostics"]["duplicate_centre_edges"], 1)
        far = len(pts) - 301
        self.assertEqual(g["node_degree"][far], 0)                       # isolated, not forced into the graph
        self.assertTrue(g["node_reliable"][:441].mean() > 0.9)           # plane: reliable normals
        self.assertLess(g["node_reliable"][-300:].mean(), 0.5)           # isotropic blob: mostly unreliable
        self.assertTrue(np.all(np.isnan(g["normal"][~g["normal_valid"]])))


class PairMiningCPUTests(unittest.TestCase):

    def _graph(self):
        """Hand-built graph: chain 0-1-2-3 smooth, edge 3-4 a supported boundary."""
        i = np.array([0, 1, 2, 3, 0])
        j = np.array([1, 2, 3, 4, 2])
        n = len(i)
        g = {"i": i, "j": j, "x": np.array([1.0, 1, 1, 1, 1.5]), "v": np.array([0.0, 0, 0, 0.9, 0.0]),
             "plane": np.array([0.01, 0.02, 0.01, 0.5, 0.03]), "normal": np.array([0.0, 0.01, 0.02, 0.8, 0.01]),
             "rgb": np.zeros(n),
             "x_valid": np.ones(n, bool), "v_valid": np.ones(n, bool), "plane_valid": np.ones(n, bool),
             "normal_valid": np.ones(n, bool), "rgb_valid": np.ones(n, bool),
             "shared_front": np.array([2, 2, 2, 2, 2]), "free": np.array([0, 0, 0, 3, 0]),
             "continuous": np.array([2, 2, 2, 0, 0]), "occluded": np.zeros(n, int),
             "node_h": np.ones(5)}
        return g

    def test_signs_provenance_unknown_and_no_prompt(self):
        cfg = load_config(None, ["pairs.min_cue_samples=1", "pairs.positive_quantile=0.8",
                                 "pairs.discontinuity_quantile=0.9"])["pairs"]
        g = self._graph()
        means = np.arange(15, dtype=float).reshape(5, 3)
        vis = np.eye(5)
        p = mine_pairs(g, means, vis, np.ones(5, bool), np.array([3, 1, 0, 2, 2]), cfg, 0)
        self.assertTrue(np.all(p["i"] < p["j"]))
        pairs = {(a, b): (s, src) for a, b, s, src in zip(p["i"], p["j"], p["sign"], p["source"])}
        self.assertEqual(pairs[(3, 4)], (-1, BOUNDARY))
        self.assertEqual(pairs[(0, 1)], (1, LOCAL))
        # edge 0-2 has no continuous view: still LOCAL only if continuous >= occluded (0 >= 0) -> allowed;
        # an edge with free space but no corroborating cue would be UNKNOWN:
        g2 = self._graph()
        g2["normal"][3] = 0.0
        g2["v"][3] = 0.0
        g2["plane"][3] = 0.0
        p2 = mine_pairs(g2, means, vis, np.ones(5, bool), np.zeros(5, int), cfg, 0)
        self.assertNotIn((3, 4), set(zip(p2["i"].tolist(), p2["j"].tolist())))
        self.assertEqual(p["stats"]["view_plus_gaussians"], 3)
        import inspect
        self.assertNotIn("text", " ".join(inspect.signature(mine_pairs).parameters))   # no prompt input

    def test_fragments_never_cross_cannot_link_even_transitively(self):
        # chain 0-1-2-3 all positive, cannot-link 0-3: the last union must be refused
        lab, st = constrained_fragments(4, np.array([0, 1, 2]), np.array([1, 2, 3]), np.array([3.0, 2, 1]),
                                        np.array([0]), np.array([3]), 100)
        self.assertNotEqual(lab[0], lab[3])
        self.assertEqual(st["blocked_by_cannot_link"], 1)
        lab, st = constrained_fragments(4, np.array([0, 1, 2]), np.array([1, 2, 3]), np.ones(3), [], [], 2)
        self.assertEqual(lab.max() + 1, 2)                                 # size bound
        self.assertEqual(st["blocked_by_size"], 1)

    def test_degenerate_cue_abstains(self):
        g = self._graph()
        g["rgb"] = np.zeros(5)
        th = cue_thresholds(g, load_config(None, ["pairs.min_cue_samples=1"])["pairs"])
        self.assertTrue(th["rgb"]["abstain"])
        th = cue_thresholds(g, load_config(None)["pairs"])               # 5 < 1000 samples
        self.assertTrue(all(t["abstain"] for t in th.values()))


@unittest.skipUnless(HAVE_FEATURES, "needs CUDA and the rebuilt rasterizer")
class ViewEvidenceTests(unittest.TestCase):

    def _evidence(self, pts, pairs, h, cams):
        from fruit3dgspp.geometry.surface_graph import view_boundary_evidence
        gs = flat_gaussians(pts, 0.025, 0.004)
        cfg = load_config(None)["graph"]
        i, j = np.array([p[0] for p in pairs]), np.array([p[1] for p in pairs])
        return view_boundary_evidence(cams, gs, i, j, np.full(len(pts), h), cfg, log=lambda m: None)

    def test_gap_is_free_surface_is_continuous_missing_background_is_not_free(self):
        pts, owner = strips_scene(gap=0.3)
        a = np.nonzero(owner == 0)[0]
        b = np.nonzero(owner == 1)[0]
        # nearest pair across the gap (same row), and a pair inside strip a
        ia = a[np.argmax(pts[a, 0] - np.abs(pts[a, 1]))]
        ib = b[np.argmin(np.abs(pts[b, 0] - (-pts[ia, 0])) + np.abs(pts[b, 1] - pts[ia, 1]))]
        ia2 = a[np.argmin(np.linalg.norm(pts[a] - (pts[ia] - [0.12, 0, 0]), axis=1))]
        cams = [camera(192, 256, (0, 0, 0), "a.png"), camera(192, 256, (0.3, 0.1, 0), "b.png")]
        ev = self._evidence(pts, [(ia, ib), (ia2, ia)], 0.04, cams)
        self.assertEqual(ev["free"][0], 2)                       # observed through the gap in both views
        self.assertEqual(ev["continuous"][1], 2)
        self.assertEqual(ev["free"][1], 0)
        pts2, _ = strips_scene(gap=0.3, background=False)
        ev2 = self._evidence(pts2, [(ia, ib)], 0.04, cams)       # nothing behind the gap: unknown, not free
        self.assertEqual(ev2["free"][0], 0)

    def test_curved_surface_never_yields_free_space(self):
        rng = np.random.default_rng(0)
        d = rng.normal(size=(6000, 3))
        d /= np.linalg.norm(d, axis=1, keepdims=True)
        d = d[d[:, 2] < -0.2]                                    # front cap facing the camera
        sph = d * 0.7 + [0, 0, 3.5]
        bg = plane_points(-3, 3, -2.2, 2.2, 6.0, 0.04)
        pts = np.concatenate([sph, bg])
        g = build_surface_graph(pts, np.zeros_like(pts), np.ones(len(pts), bool), load_config(None)["graph"])
        on = (g["i"] < len(sph)) & (g["j"] < len(sph))
        from fruit3dgspp.geometry.surface_graph import view_boundary_evidence
        gs = flat_gaussians(pts, 0.03, 0.03)
        cams = [camera(192, 256, (0, 0, 0)), camera(192, 256, (0.4, 0, 0))]
        ev = view_boundary_evidence(cams, gs, g["i"][on], g["j"][on], g["node_h"], load_config(None)["graph"],
                                    log=lambda m: None)
        self.assertGreater(int((ev["resolved"] > 0).sum()), 50)
        self.assertLess(float((ev["free"] >= 2).mean()), 0.01)

    def test_end_to_end_boundary_only_across_the_gap(self):
        from fruit3dgspp.geometry.surface_graph import view_boundary_evidence
        pts, owner = strips_scene(gap=0.08)
        cfg = load_config(None, ["pairs.min_cue_samples=10"])
        g = build_surface_graph(pts, np.zeros_like(pts), np.ones(len(pts), bool), cfg["graph"])
        rng = np.random.default_rng(1)
        vis = np.where(owner[:, None] == 0, [1.0, 0, 0], np.where(owner[:, None] == 1, [0, 1.0, 0], [0, 0, 1.0]))
        vis = vis + rng.normal(0, 0.02, vis.shape)
        vis /= np.linalg.norm(vis, axis=1, keepdims=True)
        g["v"] = 1 - np.einsum("ed,ed->e", vis[g["i"]], vis[g["j"]])
        g["v_valid"] = np.ones(len(g["i"]), bool)
        cams = [camera(192, 256, (0, 0, 0)), camera(192, 256, (0.3, 0.1, 0))]
        g.update(view_boundary_evidence(cams, flat_gaussians(pts, 0.025, 0.004), g["i"], g["j"], g["node_h"],
                                        cfg["graph"], log=lambda m: None))
        p = mine_pairs(g, pts, vis, np.ones(len(pts), bool), np.zeros(len(pts), int), cfg["pairs"], 0)
        neg = p["sign"] < 0
        cross = owner[p["i"]] != owner[p["j"]]
        self.assertGreater(int(neg.sum()), 0)
        self.assertTrue(np.all(cross[neg] | (owner[p["i"]][neg] == 2)))     # negatives only between surfaces
        strip_pairs = (owner[p["i"]] < 2) & (owner[p["j"]] < 2)
        self.assertFalse(np.any(neg & strip_pairs & ~cross))                # never inside one strip
        self.assertTrue(np.all(~cross[p["sign"] > 0]))                      # positives never across the gap


if __name__ == "__main__":
    unittest.main()
