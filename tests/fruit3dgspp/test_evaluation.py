"""Evaluation metrics (Section 14) on SYNTHETIC label arrays with hand-checked values."""
import json
import os
import shutil
import tempfile
import unittest

import numpy as np

import _setup  # noqa: F401
from fruit3dgspp import evaluation as E


class EvaluationTests(unittest.TestCase):

    def test_semantic(self):
        gt = np.array([1, 1, 0, 0, -1])
        fg = np.array([True, False, True, False, True])
        known = np.array([True, True, True, False, True])
        m = E.semantic_metrics(fg, known, gt)
        self.assertEqual((m["tp"], m["fp"], m["fn"]), (1, 1, 1))
        self.assertAlmostEqual(m["iou"], 1 / 3)
        self.assertAlmostEqual(m["unknown_fraction_of_labelled"], 0.25)

    def test_instances_matching_merge_split_count(self):
        gt = np.array([0, 0, 0, 0, 1, 1, 1, 1, 2, 2, -1, -1])
        # pred 0 = GT 0 exactly; pred 1 covers all of GT1 + GT2 (a merge); GT element 3 unassigned
        pred = np.array([0, 0, 0, -1, 1, 1, 1, 1, 1, 1, -1, -1])
        m = E.instance_metrics(pred, gt)
        self.assertEqual((m["tp"], m["fp"], m["fn"]), (2, 0, 1))      # pred1 vs GT1: IoU 4/6 >= 0.5
        self.assertEqual(m["merges"], 1)
        self.assertEqual(m["splits"], 0)
        self.assertEqual(m["count_abs_error"], 1)
        self.assertAlmostEqual(m["noise_fraction_of_gt_instance_elements"], 0.1)
        self.assertAlmostEqual(m["sq"], (3 / 4 + 4 / 6) / 2)
        split = E.instance_metrics(np.array([0, 0, 1, 1]), np.array([0, 0, 0, 0]))
        self.assertEqual(split["splits"], 1)

    def test_ap_perfect_and_empty(self):
        gt = np.array([0, 0, 1, 1])
        self.assertAlmostEqual(E.instance_metrics(gt.copy(), gt)["ap"], 1.0)
        self.assertAlmostEqual(E.instance_metrics(np.full(4, -1), gt)["ap"], 0.0)

    def test_localization_and_units(self):
        m = E.localization_metrics([[0, 0, 0], [1, 0, 0]], [[0, 0, 0.01], [5, 0, 0]], (0.02, 1.0), metric=False)
        self.assertEqual(m["units"], "reconstruction units (NOT metric)")
        self.assertEqual(m["at_tolerance"]["0.02"]["tp"], 1)

    def test_constrained_matching_beats_raw_iou_sum(self):
        """Spec example: maximising the raw IoU sum picks two inadmissible pairs; the right answer is 1 TP."""
        iou = np.array([[0.51, 0.32], [25 / 76, 0.0]])
        pairs = E.constrained_assignment(iou, iou >= 0.5)
        self.assertEqual(pairs, [(0, 0)])
        # the historical rule (Hungarian on all IoUs, then filter) loses the admissible pair
        r, c = E._hungarian(-iou)
        self.assertEqual(sum(iou[a, b] >= 0.5 for a, b in zip(r, c)), 0)

    def test_constrained_matching_equals_exhaustive(self):
        import itertools
        rng = np.random.default_rng(3)
        for _ in range(300):
            P, G = int(rng.integers(1, 5)), int(rng.integers(1, 5))
            w = rng.random((P, G))
            ok = w >= rng.choice([0.2, 0.5, 0.7])
            for maximize in (True, False):
                best = None
                for perm in itertools.permutations(range(G), min(P, G)) if P <= G else \
                        ([tuple(p) for p in itertools.permutations(range(P), G)]):
                    pairs = list(zip(range(P), perm)) if P <= G else list(zip(perm, range(G)))
                    pairs = [(a, b) for a, b in pairs if ok[a, b]]
                    key = (len(pairs), sum(w[a, b] for a, b in pairs) * (1 if maximize else -1))
                    best = key if best is None or key > best else best
                got = E.constrained_assignment(w, ok, maximize)
                key = (len(got), sum(w[a, b] for a, b in got) * (1 if maximize else -1))
                self.assertEqual(key[0], best[0])
                self.assertAlmostEqual(key[1], best[1])

    def test_no_reference_instances_all_false_positives(self):
        m = E.instance_metrics(np.array([0, 0, 1, -1]), np.full(4, -1))
        self.assertEqual((m["tp"], m["fp"], m["fn"], m["status"]), (0, 2, 0, "NO_GT_INSTANCES"))
        self.assertIsNone(m["recall"])
        self.assertIsNone(m["pq"])
        e = E.instance_metrics(np.full(3, -1), np.full(3, -1))
        self.assertEqual((e["tp"], e["fp"], e["fn"], e["status"]), (0, 0, 0, "EMPTY_EMPTY"))
        self.assertIsNone(e["precision"])
        self.assertIsNone(e["f1"])                       # never an artificial perfect score
        pooled = E.pool_view_metrics([{"instances_2d": m}, {"instances_2d": e},
                                      {"instances_2d": E.instance_metrics(np.array([0, 0]), np.array([0, 0]))}])
        i = pooled["instances_2d"]
        self.assertEqual((i["tp"], i["fp"], i["fn"]), (1, 2, 0))
        self.assertEqual(i["views_without_reference_instances"], 2)
        self.assertAlmostEqual(i["pq_mean_over_views"], 1.0)    # only views where PQ is defined
        # a version-1 record without counts still pools its predictions as false positives
        v1 = {"pred_instances": 3, "gt_instances": 0, "status": "NO_GT_INSTANCES"}
        self.assertEqual(E.pool_view_metrics([{"instances_2d": v1}])["instances_2d"]["fp"], 3)

    def test_all_void_and_empty_splits(self):
        m = E.semantic_metrics(np.ones(4, bool), np.ones(4, bool), np.full(4, -1))
        self.assertEqual(m["labelled"], 0)
        self.assertIsNone(m["iou"])
        self.assertEqual(E.pool_view_metrics([]), {})
        s = E.pool_view_metrics([{"semantic_2d_raw": {"tp": 0, "fp": 0, "fn": 0}}])["semantic_2d_raw"]
        self.assertIsNone(s["iou_pooled"])

    def test_localization_constrained_per_tolerance(self):
        # Hungarian on raw distances pairs p0-g1 and p1-g0 (total 1.75 < 1.95) so neither is within 0.15;
        # the constrained matching keeps the admissible pair p0-g0 (distance 0.1)
        P = [[0, 0, 0], [1.0, 0, 0]]
        G = [[0.1, 0, 0], [-0.85, 0, 0]]
        D = np.linalg.norm(np.array(P)[:, None] - np.array(G)[None], axis=2)
        r, c = E._hungarian(D)
        self.assertEqual(sum(D[a, b] <= 0.15 for a, b in zip(r, c)), 0)
        m = E.localization_metrics(P, G, (0.15, 1.0), metric=False)
        self.assertEqual(m["at_tolerance"]["0.15"]["tp"], 1)
        self.assertEqual(m["at_tolerance"]["1.0"]["tp"], 2)
        self.assertEqual(E.localization_metrics([], G, (0.1,), False)["at_tolerance"]["0.1"]["precision"], None)

    def test_boundary_f_and_coverage_accuracy(self):
        a = np.zeros((20, 20), bool)
        a[5:15, 5:15] = True
        self.assertAlmostEqual(E.boundary_f_score(a, a)["f"], 1.0)
        b = np.roll(a, 5, axis=1)
        self.assertLess(E.boundary_f_score(a, b, 1)["f"], 0.8)
        ca = E.coverage_accuracy([0.9, 0.8, 0.1, 0.05], [True, True, False, False], (0.5, 1.0))
        self.assertEqual(ca, {"0.5": 1.0, "1.0": 0.5})

    def test_gt_requires_provenance(self):
        d = tempfile.mkdtemp()
        try:
            with self.assertRaises(ValueError):
                E.load_gt(d)
            with open(os.path.join(d, "provenance.json"), "w") as f:
                json.dump({"source": "synthetic", "evaluation_only": True}, f)
            self.assertEqual(E.load_gt(d)["provenance"]["source"], "synthetic")
        finally:
            shutil.rmtree(d)


if __name__ == "__main__":
    unittest.main()
