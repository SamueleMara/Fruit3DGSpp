# Multi-view contrastive clustering (`contrastive_mv`): experiment report

Date: 2026-12-28. Spec: `Fruit3DGSpp_CODEX_Multiview_Contrastive_Clustering.md` (repo root, untracked).
Working tree: HEAD `1120d77` + uncommitted changes (listed at the end). Nothing committed.

**What the numbers are.** Every score below is agreement with the loopmap / dataset **Grounded-SAM 2 masks**
(another model's output, unverified), rendered from the 3D objects with the production `tools/mask_agreement.py`.
They are a 2D proxy, not true 3D accuracy: no independent 3D ground truth exists for these scenes.
Instance F1 = one-to-one matches at mask IoU >= 0.5; union IoU = all-fruit pixels; merges = predicted objects
covering >= 2 reference instances; splits = reference instances covered by >= 2 predicted objects.

## 1. What was built

Backend `object_segmentation.backend: contrastive_mv` (opt-in; the runner default is still `instances` =
backend `contrastive`). Inputs: the frozen 3DGS geometry and cameras, the semantic field, the cached SAM
proposals and a saved 16-D instance embedding. Grounded-SAM masks are opened only by the scorer.

| module | role |
|---|---|
| `reasoning/instance_pair_evidence.py` | adaptive local graph (k-NN distance in units of the local spacing h_i), lifted candidate edges, exact per-view Gaussian signatures over SAM regions (all contributors, alpha-compositing weights), per-edge SAME / DIFFERENT evidence in view-direction bins, hard cannot-links, cross-fitted A/B camera blocks, pseudo-labels |
| `reasoning/signed_affinity.py` | A = sigmoid(b + w_f C - w_d D + w_v U), cost c = logit(A); class-balanced L-BFGS-B fit on the pseudo-labels, spatial 2-fold validation, declared FALLBACK coefficients; `em_prior` + `apply_cost_prior` (EM prior shift) |
| `reasoning/contrastive_partition.py` | conservative signed cores, competitive growth (margin, hard partners), refinement (merge / reassign / split, retraction of hard contradictions), attachment of embedding-unsupported nodes |
| `reasoning/contrastive_mv.py` | orchestration, arms E0-E5, embedding provenance, E5 training with the verified pair term |
| `contrastive_debug.py` | `debug-field` layer `contrastive/` (section 10 of the spec) |
| `configs/fruit3dgspp/contrastive_mv.yaml` | backend config with the dev-selected settings |

Arms: E0 proximity CC (no cosine), E1 cosine 0.7 CC on the saved embedding (= the baseline rule), E2 adaptive
graph + cosine CC, E3a signed without multi-view, E3b signed without growth, E4 full signed, E5 = E4 on an
embedding retrained with the multi-view pair loss. E6 (unknown expansion) not implemented (optional).

**Check:** E1 reproduces the baseline exactly on multifruit2 (F1 0.712 / IoU 0.771) and lemons (0.636 / 0.642).

## 2. Deviations from the spec (all declared)

1. **Embedding support gate** (`embedding_min_support: 5.0`): Gaussians whose total rendering contribution over
   the feature views is < 5 keep a near-random embedding (multifruit2 diagnostic: inside-object edges with
   support < 5 have cosine median 0.26-0.45, >= 5 have 0.89-0.94). They are kept out of calibration, cores,
   growth and refinement, and attached afterwards only when all >= 2 assigned local neighbours agree and no hard
   link exists. Value chosen on a multifruit2 dev diagnostic.
2. **EM prior shift** (`cost_prior: em_prior_shift`): the spec's class-balanced fit puts the decision boundary
   at cosine ~0.43, which cuts fruits where the embedding drifts. The shift adds log(pi / (1 - pi)) to every cost,
   pi = the EM (Saerens et al. 2002) SAME prior of the supported local edges. Skipped when calibration falls back
   (EM assumes calibrated posteriors; on lemons it drove every edge repulsive -> 0 objects).
3. **Fallback partition** (`fallback_partition: adaptive_cc`): with no DIFFERENT pseudo-labels the signed model
   runs on uncalibrated bootstrap coefficients and cuts fruits apart (lemons dev F1 0.393; synthetic fixture 10
   objects for 3 toy fruits). The run then partitions with arm E2 on the same graph and records it
   (`partition.mode = adaptive_cc`, `requested_mode = signed`). `fallback_partition: signed` keeps the old route.
4. `core_min_prototype_cosine: 0.3` (spec 0.7), dev-selected.
5. Module name `signed_affinity.py` (`instance_affinity.py` already exists for MCM).

Settings 2-4 were chosen on dev views by the rule in section 4; test views were scored once afterwards.

## 3. Evidence per scene

| scene | fruit Gaussians | graph edges (local / lifted) | SAME | DIFFERENT | hard | calibration |
|---|---|---|---|---|---|---|
| tree01 (344 views) | 34,480 | 513,935 / 108,718 | 374,739 | 2,939 | 1,765 | fitted; held-out fold AUC 0.963 / 0.943 (cosine alone 0.841 / 0.849) |
| multifruit2 (20 views) | 9,080 | 167,225 total | 93,866 | 336 | 80 | fitted |
| lemons (14 views) | 2,620 | 40,073 / 8,429 | 24,378 | 0 | 0 | FALLBACK (no negatives) -> adaptive_cc |

## 4. Selection rule (declared 2026-12-28 19:35, before the matched tree01 arms were scored)

Highest mean dev instance F1 over tree01, multifruit2 and lemons; union IoU >= baseline - 0.02 on every scene;
ties (< 0.01) by fewer merges. Test views scored once, for the pick and the baseline only.

## 5. Dev ablation (same code for every row; dev views: tree01 every 8th from 0 excl. frame_00182, multifruit2 / lemons even views, lemons excl. rgb_008)

Instance F1 / union IoU:

| arm | tree01 (43 views) | multifruit2 (10) | lemons (7) | mean F1 |
|---|---|---|---|---|
| E1 = baseline `contrastive` | 0.270 / 0.480 | 0.712 / 0.771 | 0.636 / 0.642 | 0.539 |
| E0 proximity CC | 0.260 / 0.499 | 0.453 / 0.774 | **0.872** / 0.752 | 0.528 |
| E2 adaptive CC | 0.271 / 0.515 | 0.588 / 0.756 | 0.821 / 0.703 | 0.560 |
| E4 balanced (spec defaults + support gate) | 0.341 / 0.495 | 0.473 / 0.763 | 0.821 / 0.703 | 0.545 |
| E4 balanced, pc 0.3 | 0.325 / 0.489 | 0.494 / 0.768 | 0.821 / 0.703 | 0.547 |
| E4 EM shift | **0.357** / 0.505 | 0.559 / 0.763 | 0.821 / 0.703 | 0.579 |
| **E4 EM shift, pc 0.3 (pick)** | 0.327 / 0.512 | **0.833** / 0.765 | 0.821 / 0.703 | **0.660** |
| E3a pick without multi-view | not run | 0.691 / 0.738 | 0.821 / 0.703 | - |
| E3b pick without growth | not run | 0.778 / 0.762 | 0.821 / 0.703 | - |
| E5 (pair-loss embedding) + EM, pc 0.3 | not run | 0.769 / 0.810 | pair term OFF (no negatives) | - |

Merges / splits / objects per view of the pick on dev: tree01 170 / 11 / 39 (reference 56), multifruit2 2 / 0
/ 10 (8), lemons 0 / 0 / 3 (3). Baseline tree01: 163 / 0 / 34.

Observations:
- On **lemons** every calibrated-route arm falls back (no DIFFERENT evidence); the lemons are spatially well
  separated and plain proximity (E0) is best. The embedding only adds false cuts there.
- On **multifruit2** multi-view evidence (E3a -> E4: +0.14) and growth (E3b -> E4: +0.055) both help; without
  the EM shift the balanced costs over-segment (17-21 objects per view against 8).
- On **tree01** the pick is not the best arm: EM with the spec gate 0.7 gets 0.357. The EM shift is strong
  there (SAME prior 0.992, +4.80 log-odds) and doubles merges against balanced (170 vs 88). Touching apples
  remain the main error: recall 0.28 at 39 objects per view against 56 reference instances.
- **E5** was run only on multifruit2: the pair term trains (held-out SAME cosine 0.83, DIFFERENT -0.09;
  cosine-only held-out AUC 0.88 / 0.97 against 0.61 / 0.79 for the baseline embedding), but downstream F1 with the
  pick's settings is lower than E4 on the baseline embedding (0.769 vs 0.833). Not run on tree01 (cost).

## 6. Test views (scored once, after the pick)

| scene | views | baseline F1 / IoU | pick F1 / IoU | objects per view (ref) | merges / splits (pick) |
|---|---|---|---|---|---|
| tree01 (every 8th from 4) | 43 | 0.270 / 0.476 | **0.322** / 0.509 | 32 -> 39 (52) | 174 / 15 |
| multifruit2 (odd) | 10 | 0.684 / 0.750 | **0.763** / 0.731 | 11 -> 10 (8) | 1 / 0 |
| lemons (odd) | 6 | 0.632 / 0.648 | **0.909** / 0.696 | 4 -> 3 (3) | 0 / 0 |

Union IoU drops by 0.019 on multifruit2 test (within the declared tolerance, still a drop). lemons and
multifruit2 have few views: one more or fewer match moves F1 by ~0.05-0.1.

## 7. Artifacts and commands

Result folders (each holds `object_labels.npz`, `partition.npz`, `instance_affinity.npz`,
`contrastive_features.npz`, PLYs with `instance_id`):
- tree01: `/media/samuelemara/Extreme SSD/Fruit3DGSpp_results/tree01_hires/objects/obj_contrastive_mv_99574c9bb8`
  (observation cache `instance_evidence/obs_*`, reusable by any clustering change)
- multifruit2: `results/multifruit2/semdebug_clean/objects/obj_contrastive_mv_357881c25b`
- lemons: `results/lemons/semdebug_clean/objects/obj_contrastive_mv_b9aefa44ab`

Command (tree01; the YAML now carries the selected settings):
```bash
PYTHONPATH=.:src:submodules/diff-gaussian-rasterization OMP_NUM_THREADS=1 ~/miniconda3/envs/gaussian_splatting/bin/python \
  run_fruit3dgspp.py object-extract --config configs/fruit3dgspp/contrastive_mv.yaml --backend contrastive_mv \
  --dataset /home/samuelemara/loopmap/runs/tree_01_filtered_scaled/sift_flexglue1024strict --geometry output/tree01_rgbonly \
  --out "/media/samuelemara/Extreme SSD/Fruit3DGSpp_results/tree01_hires" --semantic-id sem_registered_view_apple_c0b2a22748 \
  --region-id reg_2f0adac61a --resume --set semantic_field.view_voting=false mcm.local_merge=false 'features.scales=[1,4]' \
  semantic_field.feature_scale=4 semantic_field.decision=threshold semantic_field.detection.fruit_source=reference \
  contrastive_mv.embedding_source=obj_contrastive_64fe2331b1
```
Through the runner: `train_fruit3dgspp.py ... --steps instances,instances_mv` (needs the `instances` object).

Visual debug: `debug-field --object-id <pick> --compare-object-id <baseline>` writes `contrastive/` under
`<out>/debug/dbg_<id>/` (index.html, gaussians_debug.ply with the inst_* columns, signed_edges.ply,
embedding_pca_centres.ply, pairs/, views/). 3D: `python tools/view_debug.py <debug folder>`.

Debug folders made (pick vs baseline, 3 evenly spaced + 2 difficult views, 3 touching pairs each):
- tree01: `/media/samuelemara/Extreme SSD/Fruit3DGSpp_results/tree01_hires/debug/dbg_a11e19ffb1` (signed edges capped
  at 200,000 of 622,653, hard first then R_mv; 64 min, mostly the scale-4 field renders)
- lemons: `results/lemons/semdebug_clean/debug/dbg_cbac64940d`
- multifruit2 (earlier E4 run `obj_contrastive_mv_6e0c954c1b`, same settings as the pick): `results/multifruit2/semdebug_clean/debug/dbg_9ff69e3d29`
What they show: tree01 pair 12/17 (frame_00261) is a cluster of ~5 touching apples that SAM separates but the
final ids merge two of; several apples visible in frame_00184 get no instance in either arm because they are
not in the fruit set of the semantic field; multifruit2 pair 3/11 is a correct split of two stacked fruits
despite 483 SAME edges between them; a wall patch above the multifruit2 tree labelled fruit is grown into an object.

Cost: tree01 observation pass ~1.5 h for 344 views (GPU shared with other runs; resumable cache), each later
clustering run ~10 min; multifruit2 / lemons runs 1-3 min; E5 training on multifruit2 660 s.

## 8. Tests

`tests/fruit3dgspp/test_contrastive_mv.py` (synthetic only): 20 tests, all pass, including the GPU end-to-end run
on the rasterized fixture. Full suite: 368 tests OK, 2 skipped. On the fixture the default route (calibration
falls back: no DIFFERENT evidence) gives 3 objects for the 3 toy fruits (>= 99 % pure); the old
signed-on-fallback route, kept as a measured comparator, gives 10 objects.
Not covered end to end: the signed route with a FITTED calibration (the fixture produces no negatives); its parts
are covered by the CPU tests.

## 9. Limitations and what still fails

- tree01 touching apples: 170 merges on dev; F1 0.32 is far from the 2D reference.
- Settings were selected on three dev scenes only; lemons and multifruit2 have 6-10 views per split.
- False fruit from the semantic field (e.g. wall Gaussians above the multifruit2 tree) is grown into objects:
  the clustering cannot fix semantic errors.
- No independent 3D accuracy; all numbers are 2D agreement with Grounded-SAM masks.
- E6 not implemented; E5 not run on tree01; seeds 1 / 2 not run.

## 10. Recommendation

The pick improves instance F1 over the baseline on all three test sets (tree01 +0.05, multifruit2 +0.08,
lemons +0.28). It is a candidate for the runner default, but the change of default is the user's decision.

## Changed files

Modified: `run_fruit3dgspp.py` (`--compare-object-id`, region id for contrastive_mv), `src/fruit3dgspp/config.py`,
`src/fruit3dgspp/debug_field.py`, `src/fruit3dgspp/object_extraction.py`,
`src/fruit3dgspp/reasoning/contrastive_instances.py` (pair term, `label_pools`, `fruit_knn`),
`src/fruit3dgspp/scene_runner.py` (step `instances_mv`).
New: `configs/fruit3dgspp/contrastive_mv.yaml`, `src/fruit3dgspp/contrastive_debug.py`,
`src/fruit3dgspp/reasoning/{contrastive_mv,contrastive_partition,instance_pair_evidence,signed_affinity}.py`,
`tests/fruit3dgspp/test_contrastive_mv.py`, this report.

## 11. Follow-up to the external review of commit 14f32dd (2026-12-29)

### 11.1 Review claims checked against the code (all five hold)

| claim | verdict | measured on tree01 (`obj_contrastive_mv_99574c9bb8`) |
|---|---|---|
| EM shift is large | yes | pi 0.992, +4.80 log-odds; DIFFERENT edges with c < 0: 95 % before, 23 % after; hard: 98 % -> 27 % |
| shared-parent rule suppresses negatives under composite parents | yes (the code only checked fruit-supported, not fruit-level as spec 5.2 asks) | 50,932 edges lost negative views to it, 25,769 of them all; 69,198 edges kept any negative bin |
| stages read different models | yes | cores: unshifted A for strong edges, shifted c for merges; growth: unshifted coefficients for A, shifted c for support |
| attachment ignores lifted hard links | yes (correctness gap) | 0 hard links inside a final instance on tree01, so not the cause of the merges |
| `instances_mv` needs the `instances` embedding | yes | `scene_runner.py` passes `embedding_source=<instances object>` |

One reading of the review was not supported by its own table: the EM shift raised tree01 dev F1 at prototype
threshold 0.7 (0.341 -> 0.357); the pick's lower tree01 score came from threshold 0.3, which multifruit2 needed.

### 11.2 Changes (code; defaults keep the previous behaviour unless stated)

- Attachment fix (always on, `PARTITION_VERSION` 2): `attach_unsupported` checks every hard link of the complete
  graph (local and lifted) against the members at commit time (node-id order, so nodes attached in one pass are
  checked against each other); `verify_hard` then retracts any remaining violation's attached endpoint on the
  complete graph; `final_objective_full_graph` is recorded next to `final_objective`.
- `contrastive_mv.negative_parent_scope`: `fruit_supported` (previous) | `fruit_level` (composite parents no
  longer discount; pair-evidence cache key only, the observation cache is kept).
- `contrastive_mv.cost_prior_scope`: `all_edges` (previous) | `non_repulsive` (DIFFERENT edges keep logit A).
- `contrastive_mv.prior_consistency`: `cost_only` (previous) | `all_stages` (A = sigmoid(shifted c) in every stage;
  growth adds the minimum incident edge shift to the intercept).
- `contrastive_mv.split_on_different`: refinement also tries objective-improving splits on internal DIFFERENT edges.
- `contrastive_mv.signed_route`: the signed branch of the backend as one function (calibration, prior, partition),
  so it is testable without the renderer.

### 11.3 Arms (selection rule declared before any arm was implemented or scored)

Rule: highest mean dev instance F1 over the three scenes, union IoU >= B0 - 0.02 everywhere, ties (< 0.01) by
fewer merges; test views once for the pick and B0. Dev instance F1 / union IoU:

| arm | tree01 (43) | multifruit2 (10) | lemons (7) | mean F1 |
|---|---|---|---|---|
| B0 previous pick + attachment fix | 0.327 / 0.512 | 0.833 / 0.765 | 0.821 / 0.703 | 0.660 |
| B1 + fruit-level parent scope | 0.337 / 0.509 | 0.724 / 0.772 | 0.821 / 0.703 | 0.627 |
| B2 B1 + repulsive edges exempt from the shift | 0.337 / 0.509 | 0.724 / 0.772 | 0.821 / 0.703 | 0.627 |
| B3 B2 + shifted model in every stage | 0.335 / 0.514 | 0.601 / 0.759 | 0.821 / 0.703 | 0.586 |
| B4 B3 + DIFFERENT-driven splits | 0.335 / 0.514 | 0.601 / 0.759 | 0.821 / 0.703 | 0.586 |
| S2 B0 + repulsive edges exempt only | 0.328 / 0.512 | 0.833 / 0.765 | 0.821 / 0.703 | 0.661 |
| S3 B0 + shifted model in every stage only | 0.321 / 0.516 | 0.631 / 0.776 | 0.821 / 0.703 | 0.591 |
| S4 B0 + DIFFERENT-driven splits only | 0.327 / 0.512 | 0.833 / 0.765 | 0.821 / 0.703 | 0.660 |

- B0 reproduces the previous pick exactly (the attachment fix changes no score).
- B1 raises DIFFERENT edges (tree01 2,939 -> 4,731; multifruit2 336 -> 709) and cuts tree01 merges 170 -> 137, but
  splits multifruit2 fruits (9 split references): SAM fragments of one fruit now give negatives.
- Exempting DIFFERENT edges from the shift changes no partition on any scene (B1 = B2, B0 ~ S2).
- The shifted model in every stage over-segments multifruit2 (15-16 objects per view against 8).
- DIFFERENT-driven splits are never accepted: in B4, 223 DIFFERENT edges sit inside 41 instances, but every cut
  crosses boundary edges made strongly attractive by the shift, so the objective rises.
- lemons: identical in every arm (no DIFFERENT evidence -> calibration FALLBACK -> adaptive_cc).

Pick by the rule: S2 (tie with B0 within 0.01, 170 against 172 merges). Test views (once):

| scene | B0 F1 / IoU | S2 F1 / IoU |
|---|---|---|
| tree01 | 0.322 / 0.509 | 0.323 / 0.509 |
| multifruit2 | 0.763 / 0.731 | 0.763 / 0.731 |
| lemons | 0.909 / 0.696 | 0.909 / 0.696 |

S2 is not an improvement in any meaningful sense; it is the rule's tie-break.

### 11.4 Where the tree01 merges come from (dev diagnostic, evaluation only)

Proxy edge labels from the Grounded-SAM instance masks of the 43 dev views (an edge is reference-DIFFERENT when its
endpoints hold >= 80 % of their compositing weight in distinct instances in >= 2 views and >= 80 % of the
co-assigned views; unverified masks, so proxy labels). On B0, 448 reference-DIFFERENT edges end inside one object:

| their pseudo-label | edges |
|---|---|
| UNKNOWN (insufficient 211, conflicting 122, observed without reliable region 43, parent discount 0) | 376 (84 %) |
| SAME (wrong evidence) | 57 (13 %) |
| DIFFERENT (ignored by the partition) | 15 (3 %) |

97.8 % of them have a positive cost (median +4.59), almost all of it the +4.80 shift. The pseudo-labels that exist
agree with the reference: of 884 DIFFERENT edges with a reference label 864 are reference-DIFFERENT; of 228,253
SAME edges 66 are reference-DIFFERENT.

Cues on the proxy-labelled local edges: balanced A medians 0.857 (same apple) / 0.405 (two apples) / 0.523 (merge
edges), AUC 0.95; cosine 0.737 / 0.240 / 0.392. A calibration on cosine + distance only (production `calibrate`,
U disabled) is no better (merge edges below 0.5: 43 % against 47 %). The EM prior per evidence stratum degenerates
(SAME 1.000, DIFFERENT 0.000) and stays positive on the UNKNOWN strata (+2.2 / +0.7 / -0.2), so it was not run.

Conclusion: on tree01 the bottleneck is evidence and features at the contacts, not the partition. Touching
apples' contact edges carry no reliable multi-view evidence (their Gaussians straddle both SAM proposals; the same
holds on the synthetic fixture, q_same ~0.36 on its cross-fruit edges) and the embedding barely separates them,
while the per-edge prior shift (counted once per edge, so k times along a boundary of k edges) makes them attractive.

### 11.5 Tests

New: fruit-level scope (composite parent keeps the negative, non-composite parent still discounts), per-edge
exemption of the prior shift, attachment over lifted and same-pass hard links plus `verify_hard`, growth score
with the edge shift, DIFFERENT-driven split only when the objective improves, and `test_fitted_route_on_synthetic_evidence`
(two touching SYNTHETIC spheres, real `build_pairs` evidence: calibration FITTED, 2 pure objects, 0 hard violations
on the complete graph, with the shift on all edges, with exemption, and balanced). The GPU fixture runs the B4
options as a measured check: still no DIFFERENT evidence there, so the FITTED route is covered by the CPU test.

### 11.6 Not done

B5 (multi-view-trained embedding on tree01) not run; runner default unchanged; embedding training still lives in
the `instances` step, so `instances_mv` cannot replace it without moving that training into its own step.
