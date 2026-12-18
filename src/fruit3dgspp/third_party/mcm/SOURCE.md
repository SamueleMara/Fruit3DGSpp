# Vendored extract: Multi-Cue Merging (MCM)

Upstream: https://github.com/hjpark83/Consistent-Scene-Understanding-in-3DGS-via-MCM
Pinned commit: `4725f5eab6964a089b6559584e33ea8e6379988a`
License: MIT, Copyright (c) 2026 Hyunjoon Park, Donghyeon Cho (see `LICENSE` in this folder).

Only small region / edge / merge primitives were copied; nothing else of the
upstream repository (DINOv2, Depth Anything, CLIP scoring, training, its
3DGS fork, mask completion, PLY scripts) is used or required.

| This file (`merge.py`) | Upstream origin | Change |
|---|---|---|
| `LoGEdgeDetector` | `segmentation/edge_utils.py` `LoGEdgeDetector` | unchanged logic; no `from __future__` typing |
| `binary_dilation` | `segmentation/mask_feature_pipeline.py` `binary_dilation` / `_binary_dilate_once` | `cv2.dilate` (same 3x3 square element, zero border) when OpenCV exists, upstream numpy loop otherwise |
| `compute_bbox`, `bbox_gap`, `bboxes_overlap` | `_compute_bbox`, `HierarchicalMaskMerger._bbox_gap`, `_bboxes_overlap` | unchanged |
| `MergeEvidence` | `MergeEvidence` (L637+) | language fields dropped (no language scoring here) |
| `legacy_should_merge` | `HierarchicalMaskMerger._legacy_should_merge` | parameters passed explicitly instead of via `self` |
| `depth_score_from_difference` | `HierarchicalMaskMerger._compute_depth_score_from_difference` | unchanged |
| `depth_gradients` | `MaskFeaturePipeline._compute_depth_gradients` | NaN (unreliable) pixels are filled with the median before smoothing; they and every pixel whose blur / Sobel support reaches them are returned as NaN |

Adapted (re-written, not copied) in Fruit3DGS++ modules, see their docstrings:

* `features/mcm_regions.py`: the region list / best-pair greedy merge loop of
  `HierarchicalMaskMerger.merge` (cropped masks, cached pair evidence, class gates,
  union-recomputed statistics), the SAM automatic mask generator wrapper of
  `segmentation/sam_refiner.py` (no auto-tuning, quality scores kept).
* `reasoning/mcm_instances.py`: the descending-score union-find of
  `utils/feature_lifting.py:build_cross_view_matching_graph` (exact alpha-weighted
  signatures instead of centre-projected z-buffer sets, component-level cannot-link
  checks instead of same-view exclusivity, no semantic-only fallback, no bridge edges,
  no top-k / one-to-one pruning) and the winner-share / margin vote of
  `lift_feature_field_masks_to_gaussians`.
