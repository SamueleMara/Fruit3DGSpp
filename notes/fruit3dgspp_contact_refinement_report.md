# Contact-aware instance refinement: report

Spec: `Fruit3DGSpp_CODEX_Contact_Aware_Instance_Refinement.md` (repo root, untracked). Base commit: `2f971dd`.
Date of the runs: 2026-12-29. Everything below is uncommitted working-tree code on top of that commit.

**Evaluation basis.** Every score here is agreement with Grounded-SAM 2 masks (tree01: loopmap masks; multifruit2:
loopmap masks; lemons: the dataset masks). Those masks are another model's output, not ground truth. No real 3D
instance labels exist for these scenes, so true 3D metrics are NOT_EVALUATED. Selection used the dev views only
(tree01: every 8th view from offset 0, frame_00182 excluded; multifruit2 / lemons: even views, rgb_008 excluded
on lemons). The test views were already seen in earlier iterations, so they are a frozen regression benchmark,
not a fresh test (spec 9). No fresh test set exists.

## 1. What was implemented

All new behaviour is opt-in. With the defaults, every existing artifact id and output is unchanged
(`contact_refine.evidence_mode=legacy`, `enabled=false`, `embedding_anchor_pairs=false`,
`embedding_boundary_2d=false`; the two embedding keys are registered in `INTRODUCED_DEFAULTS`). The runner's
default steps are unchanged.

| spec | what | where |
|---|---|---|
| M0 (3) | contact diagnosis table of an extraction; evaluation-only proxy edge labels from reference instance masks | `contact_diagnosis.py`, `tools/contact_diagnosis.py`, `mask_agreement.node_reference_instances` / `reference_edge_counts` / `reference_edge_labels`, `tools/edge_reference_labels.py` |
| M1 4.1 | conservative SAME gate: a SAME vote only when both nodes are dominated by the same reliable region (conditional p1, p1 - p2) | `instance_pair_evidence.view_pair_evidence` (`evidence_mode=conservative`), `interior_evidence.conditional_dominance` / `positive_gate` |
| M1 4.2 | interior weights w = clip((EDT - 1) / rho, 0, 1) per proposal, exact interior masses via the frozen rasterizer transpose, cached per view; interior anchors raise SAME / DIFFERENT votes | `interior_evidence.py` (`evidence_mode=interior`) |
| M1 4.3 | rendered GPU test on the MCM fixture (real transpose, composite parent, fragmented fruit) | `test_contact_refinement.ContactGpuTests` |
| M2 5 | interior anchor microcores, anchor signatures, SAME / NESTED / DIFFERENT relations per direction bin, lifted anchor edges, discovery / validation camera blocks | `contact_refinement.py` |
| M3 6.1 | independent stage `train-instance-field` -> `<out>/instance_embeddings/emb_<id>/` (npz + embedding.json + diagnostics.json); the `train_3d` route writes the same artifact through one shared function | `instance_field.py`, `contrastive_mv.embedding_artifact`, `run_fruit3dgspp.py train-instance-field`, optional runner step `instance_field` |
| M3 6.3 | boundary-aware 2D InfoNCE: pixel reliability = interior weight of the pixel's reliable proposal, negatives omitted for unreliable partners and for possible fragments (shared discounting parent); exactly the old loss when all weights are 1 | `contrastive_instances.pixel_pair_masks` / `pixel_reliability` (`embedding_boundary_2d`) |
| M3 6.4 | verified anchor pairs (discovery block) in the 3D pair term, half of each draw reserved for them | `contact_refinement.anchor_training_pairs`, `contrastive_instances.pair_loss` (`embedding_anchor_pairs`) |
| M3 6.5 | embedding diagnostics: cosine medians and AUC on SAME / DIFFERENT pseudo-label edges, effective rank, against the baseline embedding | `instance_field.embedding_diagnostics` |
| M4 7.1-7.3 | local contact split of coarse objects: locked anchor seeds, competitive growth over local edges, exact-delta reassignment, C0 (balanced cost) / C1 (selective SAME shift <= 2.0); held-out analysis-by-synthesis check on the validation block with a fixed denominator and one-to-one matching; frozen acceptance rule | `contact_refinement.refine_contacts`, `propose_split`, `hypothesis_scores`, `decide`, `ViewRenderer` (`contact_refine.enabled`) |
| 8.1 | hard links in the fallback route: hard-constrained union-find instead of plain connected components | `contrastive_partition.constrained_components`, `contrastive_mv.adaptive_cc(hard=...)` |
| 8.2-8.3 | full-graph hard audit on every route, failing closed; interior cache and embedding ids digest their inputs; atomic embedding write | `contrastive_mv.extract_contrastive_mv_instances`, `embedding_artifact` |
| 10 | contact debug sub-layer of `debug-field`: base and effective edge-cost PLYs, anchor-relation PLY, candidate crops (RGB, SAM labels, interior weights, coarse object, anchors, final ids), `gaussians_debug.ply` columns; `debug.contact_views` forces named views | `contrastive_debug.contact_layer` |

Not implemented (declared): the optional soft ownership arm R9 (7.4); the contact-focused 25 % batch sampling
ablation of 6.3; the density-normalisation ablation of 7.1; the path-distance compatibility term of 7.2 (the
existing local-edge candidate scoring is used instead, as the spec allows).

Declared deviations:
- The calibration coefficients, the coarse partition and the 2D embedding use all views. Only the anchor
  relations used for a split (discovery block) and its verification (validation block) are split by camera
  block. So the validation block is independent of the split proposal, but not of every upstream input.
- `ambiguous_views` is absent from legacy pair caches (computed only for the new evidence modes).
- The embedding artifact's held-out AUC is on hashed edges of the same views: agreement with the training
  evidence, not an independent view or object test (the diagnostics say so).

## 2. M0: why touching apples merge (tree01, coarse partition = R0)

Source: `objects/obj_contrastive_mv_427b0b77e9/contact_diagnosis_coarse.json` (coarse partition of R4L, identical
to R0 `obj_contrastive_mv_b0cc48a59e`), proxy edge labels from the dev views.

- 37 coarse objects merge two or more reference apples. 448 graph edges join two different reference apples
  inside one object.
- Their evidence: 57 SAME, 15 DIFFERENT, 376 UNKNOWN (211 insufficient bins or mass, 122 conflicting, 43 without a
  reliable region).
- Their balanced base cost is negative on 59.4 % of them; after the global EM prior (+4.80) only 2.2 % stay
  negative. Over all edges the same-vs-different AUC is 0.833 for the cosine and 0.951 for the base cost.
- The contact is observable through fruit interiors: 79.7 % of the merge edges have a view where both endpoints
  are interior anchors of distinct proposals, against 9.5 % of within-fruit edges; 46 % of merged objects carry a
  DIFFERENT anchor relation, against 3.7 % of the other objects.

So the contact edges themselves carry no reliable evidence, but the fruit interiors next to them do. That is
what the anchor route uses.

## 3. Results: tree01 dev (43 views)

Same semantic field (`sem_registered_view_apple_c0b2a22748`), proposals (`reg_2f0adac61a`), geometry and
scoring cameras for every arm. Embedding: `obj_contrastive_64fe2331b1` unless stated.

| arm | evidence | embedding | partition | object id | F1 | P | R | union IoU | merges | splits | per view (ref 56) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| R0 | legacy | baseline | B0 | `b0cc48a59e` | 0.327 | 0.398 | 0.277 | 0.512 | 170 | 11 | 39 |
| R2 | conservative | baseline | B0 | `1b18c2e365` | 0.346 | 0.415 | 0.297 | 0.510 | 137 | 12 | 41 |
| R3 | interior | baseline | B0 | `5a6bceed70` | 0.346 | 0.416 | 0.297 | 0.510 | 138 | 13 | 41 |
| R4L | legacy | baseline | B0 + split C0 | `427b0b77e9` | 0.346 | 0.409 | 0.299 | 0.511 | 138 | 12 | 41 |
| R5L | legacy | baseline | B0 + split C1 | `dd6da00297` | 0.340 | 0.405 | 0.293 | 0.510 | 144 | 8 | 39 |
| **R4** | interior | baseline | B0 + split C0 | `8e87127147` | **0.355** | 0.420 | 0.308 | 0.509 | **119** | 11 | 41 |
| R5 | interior | baseline | B0 + split C1 | `6a09448f5e` | 0.355 | 0.420 | 0.308 | 0.509 | 119 | 11 | 41 |
| ctrl: no validation | legacy | baseline | split, no check | `2b2c29b4ba` | 0.339 | 0.397 | 0.297 | 0.503 | 125 | 12 | 40 |
| ctrl: no anchor relation | legacy | baseline | split, 2 largest anchors | `fa6af9e87d` | 0.352 | 0.412 | 0.306 | 0.511 | 127 | 13 | 41 |

(object ids are `obj_contrastive_mv_<id>`.)

Split decisions:
- R4L: 72 candidates; accepted 12, no anchor pair 46, validation insufficient 2, gain below minimum 4, too few
  supporting bins 1, coverage loss 5, contrary SAME evidence 2. Objects 255 -> 267.
- R4: 66 candidates; accepted 7, no anchor pair 50, children too small 1, gain below minimum 2, too few bins 2,
  coverage loss 2, contrary SAME 2. Objects 247 -> 254.
- No-validation control: 17 splits accepted without any check; IoU -0.008 and fewer correct matches than R4L.
- No-relation control: 15 accepted; 23 rejected for contrary SAME evidence, 19 for children too small.

Reading:
- The evidence change alone (R2, R3) already gives most of the gain: F1 +0.019, merges -19 %. The conservative
  gate keeps mixed-footprint nodes from voting SAME, which removes false bridges in the coarse partition.
- R4 (interior evidence + verified split, balanced cost) is the best arm: F1 +0.028, merges -30 %, IoU -0.003.
- C1 (selective SAME shift, delta 2.0) never helps: with legacy evidence it accepts fewer splits (9 against 12)
  and scores lower; with interior evidence it scores the same as C0.
- The held-out verification matters: without it, 17 unverified splits lower the IoU and the F1.

Against the targets fixed in advance (spec 9: +0.03 F1, >= 15 % fewer merges, IoU >= R0 - 0.02): R4 meets the
merge and IoU targets and misses the F1 target by 0.002. By the rule, the target is not met.

## 4. Guards (dev)

| scene | arm | object id | F1 | union IoU | merges | splits | note |
|---|---|---|---|---|---|---|---|
| multifruit2 | R0 | `c94ab8efae` | 0.833 | 0.765 | 2 | 0 | |
| multifruit2 | R4L | `2b27839acf` | 0.833 | 0.765 | 2 | 0 | 7 candidates, all "no anchor pair" |
| multifruit2 | R3 | `6eb8dd1f60` | 0.823 | 0.766 | 2 | 0 | interior evidence only |
| multifruit2 | R4 | `cbf98d2574` | 0.823 | 0.766 | 2 | 0 | |
| lemons | R0 | `85dcf76a45` | 0.821 | 0.703 | 0 | 0 | |
| lemons | R4L / R3 / R4 | `99a00dd570` / `ab964342b1` / `e9cf1cbf89` | 0.821 | 0.703 | 0 | 0 | calibration FALLBACK: refinement skipped |

Both guards hold for R4: multifruit2 F1 -0.010 (limit 0.03), IoU +0.001; lemons unchanged. No false split was
accepted on multifruit2.

Guards of the embedding arms (each scene's own embedding trained by `train-instance-field`, R4 settings):

| scene | arm | emb id | object id | F1 | P | union IoU | merges | per view (ref) | guard |
|---|---|---|---|---|---|---|---|---|---|
| multifruit2 | R6 (B5) | `emb_f8837f2812` | `77a2566e79` | 0.828 | 0.774 | 0.818 | 2 | 10 (8) | pass (F1 -0.005) |
| multifruit2 | R7 (anchor pairs) | `emb_78f31e7b4a` | `eea16246f3` | 0.783 | 0.699 | 0.783 | 2 | 11 (8) | **fail** (F1 -0.050) |
| lemons | R6 | `emb_671a93d55e` | `563e208c5e` | 0.821 | 0.800 | 0.703 | 0 | 3 (3) | pass (unchanged) |
| lemons | R7 | `emb_bd34bb7024` | `2259360b94` | 0.821 | 0.800 | 0.703 | 0 | 3 (3) | pass (unchanged; anchor pairs OFF: calibration FALLBACK) |

On multifruit2 the anchor-supervised embedding over-segments (11 objects per view against 8): its 3 DIFFERENT
anchor relations push apart parts that the reference treats as one fruit.

**Selection by the predeclared rule (tree01 targets + guards):** R6 (B5 embedding + interior evidence + verified
local split, balanced cost C0) is the only arm that meets every tree01 target and passes every guard. R7 meets
the tree01 targets but fails the multifruit2 guard; R4 and R8b miss the tree01 F1 target; R8a is a flawed
variant.

## 5. Embedding training (M3), tree01

All embeddings come from `train-instance-field` (4000 steps, 16-D, lambda_mv 0.1, margin 0.2, the same pair
cache `pairs_0bba7a2785`). The extraction arms use exactly the R4 settings (interior evidence, local split C0);
the `_B0` arms use exactly the R0 settings (no contact route), so each pair isolates the embedding.

| embedding | emb id | training | train s | pseudo-label AUC (local) | SAME / DIFF cos median |
|---|---|---|---|---|---|
| baseline | `obj_contrastive_64fe2331b1` | 2D InfoNCE only | 891 | 0.851 | 0.713 / 0.181 |
| B5 | `emb_2e28ccbdc8` | + verified pair term | 1178 | 0.992 | 0.956 / 0.105 |
| R7 | `emb_bb46d7965d` | + anchor pairs (half of each draw) | 1188 | 0.965 | 0.923 / 0.115 |
| R8a | `emb_be39accf72` | R7 + boundary 2D, rule 1 (flawed, see below) | 1192 | 0.985 | 0.948 / 0.110 |
| R8b | `emb_d63bc77777` | R7 + boundary 2D, rule 2 | 1319 | 0.970 | 0.937 / 0.110 |

The pseudo-label AUC uses the evidence the training also used: it is agreement with the training signal, not
an independent test. Peak GPU 3.1 GB, peak RAM 14.8 GB for every training.

Anchor supervision (R7): 316 anchors on the discovery block; 238 candidate anchor pairs, 104 DIFFERENT, 60 SAME,
74 UNKNOWN; 40,672 negative and 24,640 positive member pairs.

R8a used a flawed reliability rule: weight only in reliable FRUIT proposals, so 58 % of the pooled pixels (all
leaf, wood and background pixels) dropped out of the 2D loss as anchors and as negatives, against spec 6.3
("keep ordinary robust negatives outside contact ROIs"). Rule 2 (R8b) weights every proposal of adequate SAM
quality by its interior weight: 90 % of pooled pixels keep a weight (mean 0.83). R8a is reported as a failed
variant, not a candidate.

| arm | embedding | partition | object id | F1 | P | R | union IoU | merges | splits |
|---|---|---|---|---|---|---|---|---|---|
| R0 | baseline | B0 | `b0cc48a59e` | 0.3268 | 0.398 | 0.277 | 0.5122 | 170 | 11 |
| R6_B0 | B5 | B0 | `00d6307add` | 0.3326 | 0.414 | 0.278 | 0.5070 | 161 | 10 |
| R7_B0 | R7 | B0 | `4f6ab14124` | 0.3320 | 0.407 | 0.281 | 0.5085 | 150 | 9 |
| R8b_B0 | R8b | B0 | `817b305f91` | 0.3377 | 0.409 | 0.288 | 0.5068 | 142 | 4 |
| R4 | baseline | R4 | `8e87127147` | 0.3553 | 0.420 | 0.308 | 0.5086 | 119 | 11 |
| R6 | B5 | R4 | `99c447ab19` | 0.3580 | 0.435 | 0.304 | 0.4953 | 111 | 8 |
| R7 | R7 | R4 | `9b1bd31d0e` | 0.3578 | 0.428 | 0.308 | 0.5003 | 110 | 10 |
| R8a | R8a (flawed) | R4 | `e14138886e` | 0.3572 | 0.429 | 0.306 | 0.4989 | 108 | 9 |
| R8b | R8b | R4 | `621135c573` | 0.3531 | 0.428 | 0.301 | 0.4952 | 108 | 5 |

Split decisions: R6 45 candidates, 6 accepted (225 -> 231 objects); R7 38 candidates, 4 accepted; R8b 42
candidates, 4 accepted.

Reading:
- The retrained embeddings alone (the `_B0` rows) change little: F1 +0.005 to +0.011, merges -9 to -28.
- Over R4, B5 / R7 add about +0.003 F1 and cost 0.008-0.013 IoU. R6, R7 and R8a differ by less than 0.001 F1,
  which is one or two matched apples out of about 2,500 reference instances: no difference among them can be
  claimed. R8b is slightly lower (-0.005 F1 against R7).
- R6, R7 and R8a meet the three tree01 targets (+0.03 F1, >= 15 % fewer merges, IoU >= R0 - 0.02); R6 sits
  0.003 above its IoU limit. R4 and R8b miss the F1 target (+0.028, +0.026).
- B5 learns from pseudo-labels that include false SAME pairs at contacts: on the merge edges that remain, its
  cosine median is 0.65 against 0.37 for the baseline (section 5.1). Anchor supervision lowers that to 0.57.

### 5.1 Merge decomposition with proxy edge labels (dev views, final partitions)

Proxy labels: `agreement/edge_reference__dev__obj_contrastive_mv_8e87127147.npz` (production tool, identical to
the scratch labels of M0; every arm has the same 622,653-edge list).

| arm | merged objects | merged edges | of them SAME / DIFF / UNKNOWN | base cost < 0 | cosine median | split edges | reference-DIFFERENT edges labelled DIFFERENT / hard |
|---|---|---|---|---|---|---|---|
| R0 | 37 | 448 | 57 / 15 / 376 | 59 % | 0.37 | 481 | 864 / 500 |
| R4 | 33 | 221 | 24 / 4 / 193 | 62 % | 0.38 | 953 | 1105 / 793 |
| R6 | 25 | 188 | 39 / 4 / 145 | 47 % | 0.65 | 513 | 1105 / 793 |
| R7 | 30 | 198 | 30 / 10 / 158 | 54 % | 0.57 | 886 | 1105 / 793 |

- Interior evidence recovers negative evidence at contacts: 864 -> 1,105 reference-DIFFERENT edges labelled
  DIFFERENT, 500 -> 793 hard.
- R4 halves the merged edges but doubles the edges cut inside one reference apple (481 -> 953): part of that is
  the proxy (a reference mask that covers one apple seen as two SAM fragments), part are real false splits (see
  candidate 80 in section 6).

## 6. Visual debug (spec 10)

Command (tree01, R4 against R0; the same with `--object-id` / `--compare-object-id` swapped for other arms):

```bash
PYTHONPATH=.:src:submodules/diff-gaussian-rasterization OMP_NUM_THREADS=1 python run_fruit3dgspp.py debug-field \
  --config configs/fruit3dgspp/contrastive_mv.yaml --out "<tree01 out>" --dataset <tree01 dataset> \
  --geometry output/tree01_rgbonly --semantic-id sem_registered_view_apple_c0b2a22748 \
  --object-id obj_contrastive_mv_8e87127147 --compare-object-id obj_contrastive_mv_b0cc48a59e --debug-scales 1 \
  --set semantic_field.view_voting=false 'features.scales=[1,4]' semantic_field.feature_scale=4 \
  'debug.contact_views=[frame_00261.JPG]'
```

`--debug-scales 1` because the scale-4 feature renders take about 910 s per view on tree01.

| scene, objects | debug folder | files | validation problems |
|---|---|---|---|
| tree01 R4 vs R0 | `tree01_hires/debug/dbg_6a417bba4f` | 174 | 0 |
| tree01 R7 vs R4 | `tree01_hires/debug/dbg_eacd69456c` | 146 | 0 |
| tree01 R6 vs R0 (selected arm) | `tree01_hires/debug/dbg_767823469e` | 147 | 0 |
| multifruit2 R4 | `results/multifruit2/semdebug_clean/debug/dbg_67739fb4aa` | 141 | 0 |
| lemons R4 | `results/lemons/semdebug_clean/debug/dbg_f1a289d61a` | 134 | 0 (no contact layer: calibration FALLBACK) |

Each candidate crop shows RGB, the SAM labels, the interior weights, the coarse object, the anchors and the final
ids, around the rendered pixels of the coarse object. What the crops show (my reading of the images, not a
measured quantity):

- tree01 R4, candidates 4 and 13: correct splits of two touching apples.
- tree01 R4, candidate 80: a false split, children of 83 and 23 Gaussians of one apple.
- tree01 R4, candidate 0: correctly rejected (`contrary_same_evidence`).
- tree01 R7, candidate 7: correct split of two touching apples.
- tree01 R7, candidate 81: two anchors on either side of a leaf; the crops do not show whether they are one apple.
- tree01 R7, candidate 4: a missed split. The coarse object covers two clearly separate apples with one anchor
  each, rejected as `gain_below_minimum`. Coarse ids differ between arms, so R7 candidate 4 is not R4 candidate 4.
- tree01 R7, candidate 2: one apple, `no_anchor_pair`, correctly left whole.
- tree01 R6, frame_00261 (the five-apple cluster): its three largest candidates (4, 5, 29) are accepted splits.
  Candidate 4 joined two apples of the cluster and is split into them; candidate 5 is split into two distinct
  apples. R6 decisions: 45 candidates, 6 accepted, 33 no anchor pair, 3 contrary SAME, 1 gain below minimum,
  1 too few bins, 1 coverage loss.

Fixed during the debug runs: the first crops used projected centres, which ignore occlusion (a frame_00261 crop
showed foliage only). Named-view candidates are now chosen by rendered area and crops come from rendered pixels;
views where the object has no visible pixel are recorded as not visible. The manifest records what each
`debug.contact_views` view rendered (`named_views`, plus `named_views_missing` for names that are no camera),
and a named view is also added to the crops of a candidate that was already selected (in the first R6 run the
three largest frame_00261 candidates were already selected as accepted splits, so the view was never shown).

## 7. Resources

- Interior signatures, tree01, 344 views: about 1.3 views/s, cached under
  `instance_evidence/obs_*/int_*` (the whole `instance_evidence/` folder is 1.3 GB).
- One tree01 contact extraction with cached evidence: 311 s (R4), peak GPU 1.6 GB, peak RAM 27 GB. The contact
  step itself takes 28-38 s.
- B5 embedding training on tree01: 1178 s, peak GPU 3.1 GB, peak RAM 14.8 GB.

## 8. Tests

`PYTHONPATH=.:src:submodules/diff-gaussian-rasterization OMP_NUM_THREADS=1 python -m unittest discover -s
tests/fruit3dgspp`: 394 tests, OK, 2 skipped (opt-in real dino.txt smoke tests). New: 21 tests in
`test_contact_refinement.py`, all on SYNTHETIC data (pixel world of two touching spheres, and the rasterized MCM
fixture with the real transpose, which also runs `debug-field` and checks the contact sub-layer: validated folder, contact columns, anchor ids equal to `contact.npz`, named-view record).

Known gaps:
- The rendered MCM fixture produces no accepted split (its coarse partition already separates the lemons); the
  accept path is covered by the pixel-world tests with a FakeRenderer.
- No test fixture has real 3D instance labels beyond the synthetic owners.

## 9. Frozen test-view benchmark (regression check only)

Scored once, after the selection, with the same production tool and the test views of each scene (tree01: every
8th view from offset 4, 43 views; multifruit2: odd views, 10; lemons: odd views, 6). These views were seen in
earlier iterations of the project, so this is a regression check, not a fresh test; nothing below changed any
setting.

| scene | arm | object id | F1 | P | R | union IoU | merges | splits |
|---|---|---|---|---|---|---|---|---|
| tree01 | R0 | `b0cc48a59e` | 0.3217 | 0.394 | 0.272 | 0.5095 | 174 | 15 |
| tree01 | R4 | `8e87127147` | 0.3410 | 0.406 | 0.294 | 0.5052 | 123 | 15 |
| tree01 | R6 | `99c447ab19` | 0.3454 | 0.420 | 0.293 | 0.4952 | 123 | 16 |
| multifruit2 | R0 | `c94ab8efae` | 0.7630 | 0.710 | 0.825 | 0.7309 | 1 | 0 |
| multifruit2 | R4 | `cbf98d2574` | 0.7500 | 0.688 | 0.825 | 0.7328 | 1 | 0 |
| multifruit2 | R6 | `77a2566e79` | 0.7458 | 0.680 | 0.825 | 0.7937 | 1 | 0 |
| lemons | R0 / R4 / R6 | `85dcf76a45` / `e9cf1cbf89` / `563e208c5e` | 0.9091 | 0.882 | 0.938 | 0.6959 | 0 | 0 |

- tree01: the same direction as on dev. R6 gains +0.024 F1 (dev +0.031) and has 29 % fewer merges; its IoU is
  0.014 lower (within the 0.02 limit). R4 gains +0.019 F1 with a smaller IoU cost (-0.004).
- multifruit2: both arms lose about 0.013-0.017 F1 (one extra unmatched object per view, precision 0.71 ->
  0.68-0.69), within the 0.03 guard; R6 raises the IoU by +0.063.
- lemons: unchanged; the refinement is skipped (calibration FALLBACK, no DIFFERENT evidence).

## 10. Caveats

- Every score is agreement with Grounded-SAM 2 masks, not ground truth (see the top of this report).
- The differences among R6, R7 and R8a on tree01 dev (< 0.001 F1) are one or two matched apples; only the
  difference to R0 is large enough to discuss. There is one run per arm and no seed repetition.
- Three ids in this report were made while the two new embedding keys were not yet registered in
  `INTRODUCED_DEFAULTS`, so their digest includes those keys at their default: multifruit2 R4L `2b27839acf`,
  multifruit2 R5L `d2e2aaf6e5`, tree01 control `fa6af9e87d`. A rerun of multifruit2 R4L with the final code gives
  the canonical id `03b848a22b` with identical labels (checked); the other two were not rerun.
- The multifruit2 B5 embedding was retrained (`emb_f8837f2812`, not the earlier `emb_c7e3a8d69e`): commit
  `2f971dd` added `negative_parent_scope` to the pair identity, so the pair digest changed. Intended behaviour.
- R8a is a failed variant (section 5), kept only as a record.
- tree01 is still far below the 2D masks: recall is about 0.30, so about 70 % of the reference apple instances
  are not matched by any object. The split stage accepts 4-12 splits among about 250 objects per arm; most
  candidates are rejected for having no anchor pair (46 of 72 in R4L, 50 of 66 in R4). How the unmatched apples divide between
  merged, fragmented and missing objects was not measured here.

## 11. Recommendation

- By the predeclared rule, R6 (B5 embedding from `train-instance-field`, `contact_refine.evidence_mode=interior`,
  `contact_refine.enabled=true`, cost C0) is the selected arm. The frozen test views agree in direction.
- The gain is modest (+0.03 F1 on tree01, at a cost of 0.01-0.02 IoU) and close to the size of the differences
  between neighbouring arms. I do not recommend making it the default from this evidence alone; all options stay
  opt-in and the runner default (B0) is unchanged.
- If a simpler arm is preferred: R4 (interior evidence + verified split, no retraining) gives +0.028 dev /
  +0.019 test F1 with almost no IoU cost and no 20-minute embedding training.
- The visual debug shows a missed split of two clearly separate apples (`gain_below_minimum`), so the frozen
  acceptance thresholds are conservative; changing them would need a new predeclared rule, not tuning on dev.

Commands of the selected arm on tree01, as run (the embedding stage, then the extraction):

```bash
cd ~/Fruit3DGSpp
export PYTHONPATH=.:src:submodules/diff-gaussian-rasterization OMP_NUM_THREADS=1
O="/media/samuelemara/Extreme SSD/Fruit3DGSpp_results/tree01_hires"
D=/home/samuelemara/loopmap/runs/tree_01_filtered_scaled/sift_flexglue1024strict
SETS=(semantic_field.view_voting=false mcm.local_merge=false 'features.scales=[1,4]' semantic_field.feature_scale=4
      semantic_field.decision=threshold semantic_field.detection.fruit_source=reference)
python run_fruit3dgspp.py train-instance-field --config configs/fruit3dgspp/contrastive_mv.yaml --out "$O" \
  --dataset $D --geometry output/tree01_rgbonly --semantic-id sem_registered_view_apple_c0b2a22748 \
  --region-id reg_2f0adac61a --resume --set "${SETS[@]}" contrastive_mv.embedding_source=obj_contrastive_64fe2331b1
# -> emb_2e28ccbdc8
python run_fruit3dgspp.py object-extract --config configs/fruit3dgspp/contrastive_mv.yaml --out "$O" \
  --dataset $D --geometry output/tree01_rgbonly --backend contrastive_mv \
  --semantic-id sem_registered_view_apple_c0b2a22748 --region-id reg_2f0adac61a --resume --set "${SETS[@]}" \
  contrastive_mv.embedding_source=emb_2e28ccbdc8 contact_refine.evidence_mode=interior contact_refine.enabled=true
# -> obj_contrastive_mv_99c447ab19
```
