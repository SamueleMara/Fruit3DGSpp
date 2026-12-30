# Fruit3DGS++ (mask-free) — implementation status

Specification: `Fruit3DGSpp_MaskFree_3D_Reasoning_Codex.md`. Last update: 2026-12-16.
Nothing here is a performance claim. Nothing has been committed.

## M0 — audit

| item | value |
|---|---|
| Git revision | `038f3bd77889d5e42701bb520c518265a7e16afb` (dirty: earlier uncommitted work, listed by `git status`) |
| rasterizer submodule | `c0b9518` (full-contributor feature rasterizer) |
| legacy env | `gaussian_splatting`: Python 3.7.12, torch 1.13.1 / CUDA 11.7, scipy 1.7.3, hdbscan, open3d 0.17.0, plyfile |
| modern env (extraction) | `loopmap`: Python 3.12.16, torch 2.8.0 / CUDA 12.8 (no torchvision, no transformers) |
| DINOv3 code | official repo at `/home/samuelemara/loopmap/submodules/dinov3`, commit `31703e4` (not pip-installed; imported from the clone) |
| DINOv3 ViT-L/16 LVD-1689M weights | `/home/samuelemara/ForceArtGS/checkpoints/dinov3/dinov3_vitl16_pretrain_lvd1689m-8aa4cbdd.pth` (official file name/hash suffix) |
| dino.txt head + text encoder | **not on this machine** → language backend **BLOCKED** |
| GPU used for tests | NVIDIA RTX 4070 Laptop, 8 GB |

Integration points actually used:
- `scene.Scene` + `GaussianModel.load_ply` (checkpoint loading, `mask_dir=None`); the camera list is sorted by `image_name`.
- `gaussian_renderer.render_feature_field`: full-contributor feature compositing; its backward pass is the exact lifting operator (see C1).
- `utils.read_write_model` (COLMAP model), `utils.visualize_clusters.save_cluster_obbs_json` (legacy OBB format), `arguments.ModelParams` defaults.
- PLY parameterisation (from `scene/gaussian_model.py`): log-scale, quaternion (w,x,y,z), opacity logit, SH degree 3; physical values are read only through the model's accessors (`get_scaling`, `get_opacity`, `get_covariance`).
- Gaussian ID = row of the checkpoint PLY; pinned by a SHA-256 over all geometry tensors in order.

## Decisions

- **Two environments, one on-disk format.** Extraction runs in the modern env, everything else in the legacy env. They exchange `.npy`/`.npz` and JSON with a schema version (`fruit3dgspp/1`). Code shared by both is Python 3.7 compatible.
- **Exact full-contributor lifting with no CUDA change.** The feature rasterizer renders `out = Σ_i x_i β_i(p)`, which is linear in `x`. So the gradient of `Σ_p G(p)·out(p)` with respect to `x_i` is exactly `Σ_p β_i(p) G(p)`. With `G = w·F` this gives S_i, with `G = w` it gives Z_i, over all contributors. β already includes transmittance, which is never applied twice.
- **Feature channels in chunks** of 64 per pass. Nothing of size [H,W,K,D] or [N,H,W] is materialised.
- **`patch_area` association.** A render pixel takes the token whose footprint contains its centre (pixel-centre convention), which is exactly patch-area pooling.
- **Invalid tokens.** A token whose footprint centre falls in padding is invalid. Its pixels are excluded from both S and Z; they are not treated as background.
- **Top-K lifting is not implemented.** The exact lift is cheap enough here. Requesting `contributor_mode: topk` fails explicitly.
- **Text only at query time.** Raw DINOv3 and text are never compared: query refuses a feature/text `space_id` mismatch.
- **Unknown is kept as unknown.** Invalid Gaussians have zero feature rows with `valid=False`. Graph components without an anchor stay NaN after diffusion.
- **Mask audit.** Every stage runs inside `io.mask_access_audit`, which wraps `open`, `io.open` and `os.open` and raises on any path under `masks/`, `mask_instances/`, `masked_images/` or `rgb_mask*/`. The number of mask files opened is recorded in the manifest.
- **Hash checks.** Every legacy-env stage records the geometry and camera hashes before and after it runs, and fails if they changed.

## Implemented

| stage | module | state |
|---|---|---|
| A1–A3 contracts, adapter, hashes | `contracts.py`, `reconstruction.py`, `io.py` | done; RGB-D adapter **not** implemented (no depth data used) |
| B1 encoders | `features/encoders.py` | DINOv3 visual: done. dino.txt: code written to the official API, **BLOCKED** (weights absent, never executed) |
| B2 grid alignment | `features/grid.py` | done (stretch / pad, pixel centres, render-resolution mapping). Tiling/multiscale **not** implemented |
| B3 cache | `io.py`, `features/extract.py` | done (float16 storage, float32 normalisation, per-image metadata + hashes) |
| C1–C2 lifting | `features/lifting.py` | done: exact full lift, pixel-weighted and view-balanced, support, n_views, dispersion. Robust second-pass aggregation **not** implemented |
| C3 compression | — | **not** implemented (`none` only) |
| D feature optimisation | — | **not** implemented |
| E query | `features/query.py` | done (cosine, softmax τ, margin, seeds, unknown, NO_SEEDS status); untested on real data (BLOCKED by dino.txt) |
| F1 graph | `geometry/neighbors.py`, `geometry/surface_support.py`, `reasoning/graph.py` | done (radius-limited kNN with local spacing, optional mutual, geometry/DINO/colour/PCA-normal cues, missing cue = factor 1) |
| F2 diffusion | `reasoning/semantic.py` | done (hard seeds eliminated, CG with residual check, unanchored components unknown, graph-off = identity) |
| G1 instance baselines | `reasoning/instance.py` | done (connected components, spatial HDBSCAN, joint HDBSCAN with PCA'd DINO) |
| G2–G5 | — | **not** implemented (boundary-aware fragments, merging, competitive growth, contrastive bootstrap) |
| H export | `export.py` | done (full labelled PLY in checkpoint order, instance PLY, legacy-format OBB JSON + versioned sidecar with flags) |
| CLI | `run_fruit3dgspp.py`, `pipeline.py`, `configs/fruit3dgspp/` | inspect / extract / encode-text / lift / query / instances / run; `optimize-features` and `evaluate` print NOT IMPLEMENTED |
| diagnostics | `features/diagnostics.py`, `tools/inspect_gaussian_features.py` | re-render agreement + PCA images |

## Tests actually executed (2026-12-16)

- `tests/fruit3dgspp`: **33 run, 33 passed**. These cover:
  - grid transforms;
  - patch-area pooling;
  - the CPU lifting reference;
  - GPU: β of two occluding Gaussians equals α₁ and (1−α₁)α₂; the transpose equals the explicit Σβ·G; `lift_view` matches the CPU reference for channel chunks of 3 and 64;
  - configuration, the cache round trip, hashes and the mask audit;
  - query, graph, diffusion, instance and export fixtures.

  Command: `PYTHONPATH=.:submodules/diff-gaussian-rasterization ~/miniconda3/envs/gaussian_splatting/bin/python -m unittest discover -s tests/fruit3dgspp`
- Legacy suite: `python -m unittest discover -s tests`, **74 run, 74 passed**. No legacy file was changed by this work.
- All fixtures are synthetic. They test invariants and maths, not real-scene quality.

## Real data actually run (exploratory replay, NOT a clean mask-free run)

Lemon scene `lemons_2026-02-19_positions` (14 registered images, 1280×720) with geometry `output/sig30k_fixmask/sig_cov_r1`, iteration 30000. That checkpoint was trained with mask-supervised semantics, so this is a legacy-checkpoint replay. Outputs are in `results/lemons/replay_sig30k/`.

| stage | result |
|---|---|
| inspect | 344,142 Gaussians, 14 cameras; geometry hash `539fdd94…`, camera hash `1f4e30dd…`; mask files opened: 0 (`masks/` and `mask_instances/` exist in the dataset) |
| extract (DINOv3) | 14 images, 13.1 s extraction (20.8 s stage incl. model load), peak GPU 1333 MB; 45×80×1024 tokens per image; cache 99 MB; dino.txt BLOCKED |
| lift (DINOv3) | 296,287 / 344,142 Gaussians valid; median 6 views; 93 s; peak GPU 1161 MB; hashes unchanged; mask files opened: 0 |
| re-render agreement (held-in) | mean per-pixel cosine 0.866 between the re-rendered lifted field and the 2D tokens, against 0.498 for the mean-token baseline; 95–99 % of pixels evaluated (`diagnostics/.../agreement.json`, PCA images) |

Observation: the visible lemons are about 20–30 px across, i.e. about 2×2 DINOv3 tokens at native resolution. Small-fruit support is therefore a concrete risk. Tiled or upscaled extraction (`long_side`, tiles) is the planned mitigation; tiles are not implemented.

## Blockers and open issues

1. **dino.txt weights** (`dinov3_vitl16_dinotxt_vision_head_and_text_encoder-a442d8f5.pth`) and the BPE vocabulary are missing. They come from Meta's official DINOv3 distribution and have not been downloaded without your authorization. Until then, `encode-text`, `query`, `instances` and `run` are BLOCKED on real data, and spec gate 15 is BLOCKED.
2. **dino.txt patch source:** the official code and the official notebook disagree.
   - The model's `get_class_and_patch_tokens` returns (head class token, head patches, backbone patches), and training aligns text with the mean of the **head** patches.
   - The official segmentation notebook compares text with the third output (**backbone** patches).
   - Config `features.language_patch_source` is `head` by default. Decide on real data once the weights are available.
3. **Clean mask-free geometry:** a checkpoint trained without semantic loss or mask pruning is needed. Command: `python train.py -s <dataset> -m <out> --iterations 30000` with no `--mask_dir`, which uses no masks.
4. **Not implemented:** RGB-D, tiling, top-K, PCA compression, Stage D, G2–G5, evaluation (Section 14), visualisation of queries.
5. **Peak RAM:** lifting ViT-L features over 344k Gaussians needs a lot of RAM: 13.8 GB with the earlier float64 accumulators; 11.7 GB RSS measured with float32 in the diagnostics-tool run, because the [N, 1024] sums are kept on the CPU. It scales with N × D.

---

## Follow-up 2026-12-17 — mask-free completion and query-independent contrastive feature field

Specifications: `Fruit3DGSpp_MaskFree_3D_Reasoning_Codex.md` (completion round) and
`Fruit3DGSpp_Contrastive_3D_Feature_Field_Implementation.md` (M0–M8). The sections above are the
historical round-1 record (2026-12-16) and are kept unchanged; several "not implemented" items there are
now implemented (see below). Nothing has been committed or pushed. No accuracy claim is made anywhere:
no independent ground truth exists for these runs.

Status words: IMPLEMENTED (code exists), EXECUTED (ran on real data), VALIDATED (named test or real
check passed), BLOCKED (external dependency), NOT_RUN.

### What changed since round 1

| item | status | where |
|---|---|---|
| Top-K contributor lifting | removed for good: full-contributor lifting is the only mode | config validation rejects anything else |
| Robust second-pass lift (`lifting.robust: view_cosine`) | IMPLEMENTED, EXECUTED, VALIDATED (tests) | `features/lifting.py` |
| PCA compression + latent-space queries | IMPLEMENTED, EXECUTED, VALIDATED | `features/compression.py`, `field_access.py`, CLI `compress` |
| Stage D feature-only optimisation (held-out views, train-view-only init, anchor) | IMPLEMENTED, EXECUTED, VALIDATED | `features/optimize.py`, CLI `optimize-features` |
| G2–G5 (boundary fragments, ncut, seeded microclusters, growth, bootstrap) | IMPLEMENTED, VALIDATED on synthetic fixtures; not executed on real data (needs text) | `reasoning/fragments.py`, `region_growing.py`, `instances_run.py` |
| Evaluation (section 14) | IMPLEMENTED, VALIDATED (fixtures); NOT_RUN on real data (no GT) | `evaluation.py`, CLI `evaluate` |
| Visualisation | IMPLEMENTED, EXECUTED | `visualization.py`, CLI `visualize`, `tools/visualize_3d_reasoning.py` |
| M1 multi-scale tiled extraction (global / local2 / local4) | IMPLEMENTED, EXECUTED, VALIDATED | `features/encoders.py`, `extract.py`, `tools/extract_dense_features.py` |
| M2 exact sparse patch contributions A + retained per-view observations | IMPLEMENTED, EXECUTED, VALIDATED | `features/patch_contributions.py`, `observations.py`, CLI `observe` |
| M3 surface graph + multi-view free-space evidence + PairTable | IMPLEMENTED, EXECUTED, VALIDATED | `geometry/surface_graph.py`, `reasoning/pair_mining.py`, CLI `build-graph`, `mine-pairs` |
| M4 F2 sparse distillation, F3 view InfoNCE, F4 + 3D pair loss, immutable field export | IMPLEMENTED, EXECUTED, VALIDATED | `training/field_trainer.py`, `features/instance_projector.py`, `reasoning/contrastive.py`, CLI `train-field` |
| F5 bootstrap | NOT implemented (`training.bootstrap_rounds` accepts only 0) | — |
| M5 margin/sigmoid text scores, per-scale fusion over valid scales, `no_supported_target` | IMPLEMENTED, VALIDATED (fixtures); BLOCKED on real data (dino.txt) | `features/query.py` (`query.score_mode: margin_sigmoid`) |
| M6 signed partition: edge evidence, bounded microfragments, constrained greedy RAG merge, exhaustive reference, unresolved regions, signed competitive growth, state enum | IMPLEMENTED, VALIDATED (fixtures), EXECUTED category-independently on real data | `reasoning/signed_partition.py`, CLI `partition`, `instances` with `instances.method: signed_fragment_merge` and `--field-id` |
| Joint clustering with / without e_i (spec 9.1 control) | IMPLEMENTED | `instances.joint_features: visual | embedding` |
| Config, ablation launcher, pair inspector | IMPLEMENTED (`bash -n` and config validation tested); launcher NOT_RUN end to end (text BLOCKED) | `configs/fruit3dgspp/contrastive_field.yaml`, `experiments/fruit3dgspp/run_ablation.sh`, `tools/inspect_pair_evidence.py` |
| Clean RGB checkpoint wrapper (strict mask audit, provenance) | IMPLEMENTED; see "Clean RGB" below | `tools/train_clean_rgb.py` |

Engineering fixes found on real data (each reproduced first, then fixed in the shared function):
- **CUDA OOM in `observe` and F2** (views with ~0.6–0.9 M contribution entries × 1024 channels).
  - All A-weighted sums now go through one byte-bounded helper, `patch_contributions.weighted_row_sum`.
  - Its custom backward accumulates into one buffer; plain autograd allocated an 844 MB zero buffer per chunk.
  - Edge cosines go through the byte-bounded `field_access.pair_cosine`.
  - Regression tests: chunked = one-shot, value and gradient.
- **Microfragment percolation.** On a degree-19 kNN graph, unbounded unions over the top-50 % affinity edges produced one fragment spanning walls and plant (seen in the rendered panels). Microfragments now have the structural bound `signed.fragment_max_size` (300, the same value as the pair-mining fragments). The unbounded runs are kept as `partitions/*_unbounded_fragments`.
- **Affinity calibration.** A first version scaled cues by their medians, so typical edges had a ≈ 0.05 and nothing could merge (synthetic test). Cues now use the same label-free quantiles as pair mining: t = 0 at the LOCAL+ level, t = 1 at the discontinuity level.
- **Observe scope.** `observations.spaces: training` (default) records only the scales `train-field` reads. Local4 observations would have cost ~45 GPU-minutes for data nothing uses.

### Real runs (lemon replay, legacy mask-trained geometry `output/sig30k_fixmask/sig_cov_r1`)

This is a replay of a mask-trained checkpoint, NOT an end-to-end mask-free result. Every stage below opened
0 mask files, and the geometry hash `539fdd94…` and camera hash `1f4e30dd…` were unchanged after every stage.
GPU: RTX 4070 Laptop 8 GB.

Round-2 results (`results/lemons/replay_sig30k_v2`, same features as round 1):

| measurement | value |
|---|---|
| re-lift reproducibility | features within 6e-7 of round 1; 97.5 s; peak GPU 1162 MB |
| robust `view_cosine` lift | 604 / 2,376,448 observations rejected; per-Gaussian cosine to direct lift: median 0.9998, 1 % quantile 0.991, min 0.965; 210 s |
| PCA 32 / 64 / 128 / 256 | mean cosine 0.938 / 0.968 / 0.985 / 0.994; 5 % quantile 0.877 / 0.934 / 0.967 / 0.986; explained variance 0.826 / 0.908 / 0.956 / 0.981; 44 / 88 / 176 / 352 MB vs 1.41 GB full |
| Stage D first attempt | val loss 0.126 → 0.197 → 0.177: WORSE. Causes found: the initial lift had seen the validation views (leak) and lr 0.01 was too large |
| Stage D corrected (train-view init, lr 1e-3, anchor 0.1) | held-out val loss 0.1882 → 0.1847 → 0.1797 → 0.1757 (epoch 3 selected); 442 s; peak GPU 2.5 GB |

Contrastive-field run (`results/lemons/contrastive_field_replay`, config `configs/fruit3dgspp/contrastive_field.yaml`):

| stage | time | peak GPU / RSS | result |
|---|---|---|---|
| extract, scales [1, 2, 4] (modern env) | 369 s | 1.67 GB / 3.1 GB | token step 16 / 8 / 4 px; 1 / 28 / 104 tiles per image; cache 99 MB / 395 MB / 1.6 GB. Mean cosine of local tokens to the global map (pooled): local2 0.638, local4 0.452 — the local scales carry different evidence, not a copy of the global map |
| lift, 3 scales | 311 s | 1.37 GB / 11.7 GB | 296,287 / 344,142 Gaussians valid at every scale; median 6 views |
| observe (global) | 406 s | 1.75 GB / 13.2 GB | 2,027,832 retained observations; 292,203 Gaussians with ≥ 2. Exact check on rgb_000: sparse A equals the renderer lift (same 112,726 Gaussians, max rel. Z error 2e-4, min cosine 0.99999999). Retained-only aggregate vs direct lift: p01 cosine 0.997, min 0.733 (weak views are excluded by design) |
| build-graph | 36 s | 0.41 GB / 5.5 GB | 296,287 nodes, 2,653,380 edges, median degree 19, 562 components, 338 isolated; median spacing 0.125; reliable normals (l3/l2 ≤ 0.2) on only 15.9 % of nodes (median l3/l2 0.42); edges with a shared front-visible view 340,923, continuous view 218,070, free space in ≥ 2 views 8,409 |
| mine-pairs | 3 s | — / 2.1 GB | **LOCAL+ 426, FRAGMENT+ 0, BOUNDARY- 294** (22 hard); 99.97 % of edges UNKNOWN; 0 sign conflicts; only 7 Gaussians have both signs |
| train-field (F2 + F3 + F4) | 224 s | 5.9 GB / 15.8 GB | field `5f6b4c4fd32202c4`; F2 held-out val loss 0.1882 → 0.1846 → 0.1797 → 0.1758 (identical to the renderer-based Stage D: independent real check of the sparse path); anchors: view 383, instance 5 |
| partition P0 (direct DINO, no e_i, bounded fragments) | 32 s | — / 2.8 GB | 10,599 microfragments, 3,640 merges, **600 confirmed proposals** (median 25 Gaussians, max 601) covering 11.6 % of supported nodes; 4,226 unresolved interfaces |
| partition P1 (with e_i of `5f6b4c4fd32202c4`) | 35 s | — / 2.9 GB | 427 confirmed proposals covering 8.6 %; 5,912 unresolved interfaces |

Projector diagnostics on the held-out spatial-block split (37 positive / 35 negative pairs: a weak proxy, not instance GT):

| embedding | pair AUC | effective rank | mean random-pair cos |
|---|---|---|---|
| raw DINOv3 | 0.959 | — | — |
| untrained projector | 0.947 | 14.2 | 0.44 |
| after F3 (view InfoNCE) | 0.857 | 7.2 | 0.07 |
| after F4 (+ 3D pair loss) | 0.828 | 6.7 | 0.06 |

**Negative results (measured, not hidden):**
1. *Pair evidence is too scarce.* Under the spec's pre-registered rules, this RGB-only replay yields too few verified pairs to train instance discrimination.
   - LOCAL+ needs reliable smooth-surface evidence at both endpoints. Requiring reliable normals cuts the 37,468 otherwise-eligible edges to 2,210. Gaussian centres are not locally planar at the 12-NN scale.
   - BOUNDARY- needs free space in ≥ 2 views plus an independent cue. 8,409 edges show the free space; only 294 have the cue.
   - Following the spec, the rules were not relaxed to raise the counts.
2. *Training made held-out pair ranking worse.* AUC 0.947 → 0.828, below raw DINOv3 at 0.959. The 5 instance anchors were memorised (instance loss ~1e-6). The embedding did not collapse, but its effective rank halved. Instance discrimination is **not** supported by this run.
3. *The category-independent partition mostly abstains.* Between bounded fragments with ≥ 10 nodes:
   - the median interface score is +0.035, inside the ±0.05 margin;
   - cross-fragment affinity has median 0.57, against 0.76 inside fragments;
   - repulsive evidence exists on only 3.3 % of cross edges.

   The solver therefore leaves most of the scene as instance-count-unresolved instead of asserting objects.

   Adding e_i lowered coverage further (11.6 % → 8.6 %). The rendered panels (`partitions/direct/visualizations/`) show confirmed proposals on wall, box and leaf pieces; no lemon appears as a proposal. Without GT this is an observation, not a metric.
4. *Front-visibility is low per view.* 3–14 % of in-image Gaussians are front-visible in a view (|z − D| ≤ 2h). Measured: the median Gaussian lies 7–24 spacings behind the rendered surface (occluded in that view), and 92–97 % land on pixels with A ≥ 0.9. This is not a coverage bug.

### Clean RGB-only geometry (gate D)

Checkpoint `output/lemons_rgbonly`:
- **Training:** produced by `tools/train_clean_rgb.py -s <lemons> -m output/lemons_rgbonly --iterations 30000 --disable_viewer`. It runs the unchanged `train.training` with `mask_dir=None` inside the strict mask audit: 0 mask files opened, 1,497 s, train PSNR 39.99 at 30k.
- **Provenance:** `output/lemons_rgbonly/provenance_fruit3dgspp.json` (`geometry_kind: clean_rgb_geometry`). The default argument `semantic_init: sfm_mask` is inert without a mask directory: `Scene._initial_semantics` returns None, so semantics start at the constant 0.5. `train.py` has no semantic loss.
- **Geometry:** 321,426 Gaussians, geometry hash `8aa98036…`, camera hash `1f4e30dd…` (same cameras as the replay).

Same config and stages as the replay (`results/lemons/contrastive_field_clean`, DINOv3 features shared by symlink: they depend on the images only). Every stage DONE with 0 mask files:

| stage | result |
|---|---|
| lift | 282,017 / 321,426 valid (median 6 views). Note: `lift` lifts every cached feature space and ignores `features.scales` |
| observe | 2,031,064 retained observations; exact check on rgb_000: same 116,524 Gaussians, max rel. Z 1.2e-4; aggregate p01 cosine 0.997 |
| build-graph | 2,531,299 edges, median degree 19, 486 components; reliable normals 15.4 %; free space in ≥ 2 views on 5,927 edges |
| mine-pairs | LOCAL+ 318, FRAGMENT+ 0, BOUNDARY- 256 (13 hard); 5 Gaussians with both signs |
| train-field `5139ca70794c06e5` | F2 held-out val 0.206 → 0.203 → 0.199 → 0.195; anchors view 337, instance 5; pair AUC (45+/35−): raw 0.989, untrained 0.940, after F3 0.804, after F4 0.829; effective rank 14.2 → 6.1; not collapsed |
| partition P0 / P1 | 567 / 412 confirmed proposals, 10.2 % / 6.9 % of supported nodes; 3,899 / 5,677 unresolved interfaces |

The clean geometry reproduces all three replay findings, so they are not artefacts of the mask-trained checkpoint:
- scarce verified pairs under the spec's evidence rules;
- projector training that lowers held-out pair ranking below raw DINOv3;
- a partition that mostly abstains.

Pair inspection (`tools/inspect_pair_evidence.py`, `graph/pair_evidence/samples.json`) shows that LOCAL+ is mostly satisfied by endpoints that are front-visible in a shared view but too close in pixels for a resolved segment (continuous = resolved = 0), i.e. the "corroborated by shared views" branch.

### Tests (2026-12-17)

- `tests/fruit3dgspp`: **111 run, 111 passed, 0 skipped**, run as `OMP_NUM_THREADS=1 PYTHONPATH=.:submodules/diff-gaussian-rasterization ~/miniconda3/envs/gaussian_splatting/bin/python -m unittest discover -s tests/fruit3dgspp`.
- Without `OMP_NUM_THREADS=1`, `test_instances.ContrastiveTests` fails intermittently (2 of 3 full runs passed; 1 of 6 runs of the `test_export` + `ContrastiveTests` pair failed).
  - Root cause, measured: Open3D's binding links the system `libgomp.so.1`, while PyTorch loads its own OpenMP runtime.
  - After Open3D's parallel OBB code has run, torch's multithreaded CPU backward intermittently returns non-finite values (inputs and initial weights verified finite; first failure at step 1).
  - With one OpenMP thread: 8/8 and 2/2 full runs pass.
  - This is a pre-existing environment conflict. The environment was not modified, and the trainer raises `FloatingPointError` instead of continuing on NaN.
- Legacy suite (`python -m unittest discover -s tests`): **74 run, 74 passed**.
- New test files this round:
  - `test_patch_contributions` — exact sparse A vs a dense β reference; view sums; records; chunked sums with gradient;
  - `test_graph_pairs` — graph invariants; mutex fragments; free space vs occlusion; a curved cap does not become negative;
  - `test_field_training` — InfoNCE vs brute force; unknown candidates have no effect; sparse distillation loss and gradient equal the renderer path; ranking improves on a synthetic fixture; collapse detection; no-negative SKIPPED status;
  - `test_signed_partition` — boundary separates same-category patches; no-evidence patches merge; a chain never overrides a cannot-link; greedy ≤ exhaustive optimum; disconnected regions never merge; determinism; unresolved / small handling; growth mutex and abstention;
  - `test_gpu_stages`, `test_stages`, `test_tools`, plus M5 margin / fusion tests in `test_reasoning`.
- All fixtures are synthetic and labelled as such.

### Blockers and open items

1. **dino.txt weights — BLOCKED.**
   - The official URL `https://dl.fbaipublicfiles.com/dinov3/dinov3_vitl16/dinov3_vitl16_dinotxt_vision_head_and_text_encoder-a442d8f5.pth` answers HTTP 403: it is gated by Meta's DINOv3 access form. Only unofficial Hugging Face mirrors exist; they were not used.
   - The BPE vocabulary was downloaded from the official URL: sha256 `924691ac…804a`, gzip OK, tokenizer smoke test passed.
   - Consequence: `encode-text`, `query`, `instances`, the text arms E1–E9 and gates A (language part) and C are BLOCKED on real data.
2. The query cache is keyed by the query id (prompts plus a label hash). The field variant, scales and config are recorded in `query.json` but are not part of the id; the ablation launcher therefore uses one query id per arm.
3. There is no independent 3D or 2D instance GT for this scene, so no IoU, AP, PQ or count accuracy is reported.
4. Only one scene (lemons) was run, so this shows single-scene feasibility, not generalisation.

## Follow-up 2026-12-17 (b): dino.txt unblocked, text-dependent arms run and evaluated

### Assets and loading
- **dino.txt weights:** `dinov3_vitl16_dinotxt_vision_head_and_text_encoder-a442d8f5.pth`.
  - Downloaded by the user through the signed link from Meta's DINOv3 access form (`dinov3.llamameta.net`). It is not on Hugging Face: all 58 `facebook` "dino" repos were listed and none holds it.
  - Size 2,253,936,683 bytes; sha256 prefix `a442d8f5`, matching the torch-hub suffix.
  - Stored at `~/.cache/torch/hub/checkpoints/`.
  - Configured in `configs/fruit3dgspp/contrastive_field.yaml` (`features.language_weights`).
- **Other assets:** the backbone (`dinov3_vitl16_pretrain_lvd1689m-8aa4cbdd.pth`) and the BPE vocabulary were already local and were reused.
- **Load check:** all 302 file keys load into the model, with 0 shape mismatches and 563,457,537 parameters.
- **Smoke test:** opt-in, `tests/fruit3dgspp/test_dinotxt_real.py`, run in the `loopmap` env with `FRUIT3DGSPP_REAL_DINOTXT=1`: 4/4 OK.
  - Text vectors for lemon, leaf, wall and electrical outlet are 1024-d, finite, unit-norm and distinct.
  - Dense maps have the expected shape.
  - In the legacy env the real-model tests report SKIPPED (opt-in), and missing assets raise BlockedError (tested).

### Patch source (`features.language_patch_source`)
- **What the upstream code does:**
  - `visual_model.get_class_and_patch_tokens` returns (head CLS, head patches, backbone patches).
  - The official notebook (`dinotxt_segmentation_inference.ipynb`, `encode_image`) compares text with the third output, the backbone patches.
- **Choice: `backbone`,** on that upstream basis.
- **Same space as the raw visual features.** The third output is `get_intermediate_layers(n=1, norm=True)` of the same backbone weights. That is exactly the raw visual field.
  - Measured per-token cosine 1.00000 at scales 1 and 2 against the cached replay features.
  - `language_space_id("backbone", s)` now returns the visual space id, so nothing is extracted or lifted twice (regression test added). The unblock spec assumed raw DINO features could not be queried with text; the upstream notebook does exactly that.
- **Parity with the notebook's preprocessing:** median per-patch cosine 0.9984 (head) and 0.9990 (backbone). Top-class agreement 0.954 and 0.975, at the notebook's 512 short side, over 24 images.
- **Disclosure:** before setting the option, head and backbone were also compared against the dataset's Grounded SAM 2 masks. Those masks are predictions, not verified ground truth, and were used for this diagnostic only (`tools/check_language_model.py`). Global scale, 14 images with lemon tokens:

| tokens | per-image margin AUC, median / min | pooled AUC | top-class lemon recall / precision (median) |
|---|---|---|---|
| head | 0.9985 / 0.950 | 0.9938 | 0.97 / 0.25 |
| backbone | 0.9998 / 0.994 | 0.9988 | 1.00 / 0.51 |

### Seed threshold
- **The spec's starting value is unreachable.** The spec margin `query.positive_margin = 0.10` gives `no_supported_target` (0 seeds) for E1, E2, E3, E5 and E8D on both geometries.
  - Replay, global scale, over 296,287 valid Gaussians: 3D margin p50 −0.052, p99 0.011, max 0.081.
- **Second setting, tagged `_argmax`:** every arm was also run with `query.positive_margin = 0.0`, i.e. lemon beats every competitor prompt.
  - This is the official notebook's top-class decision rule. It was not tuned on any reference.
  - P = sigmoid(m/0.1) ≥ 0.5 is the same rule, so `semantic.foreground_threshold = 0.5` is consistent with it.
- Prompts: target "lemon"; competitors leaf, branch, stem, background; templates `a photo of a {}.` and `{}`.

### Arms
- Run through `experiments/fruit3dgspp/run_ablation.sh` with the new options `text`, `QTAG`, `EXTRA_SET`, `REUSE_E7` and `VIEWS`, plus a visualize step after every arm.
- Outputs (`queries/<arm>[_argmax]`, `fields/contrastive/<id>`, `lifted/*.optimized`) were added inside the existing run folders `results/lemons/contrastive_field_{replay,clean}`. Earlier outputs were not changed, with one exception:
  - The `lifted/*.distilled.npz` file is rewritten by every `train-field` run (the filename is not keyed by field id). The E6/E6U runs rewrote it with the same F2 trajectory as before (replay validation loss 0.1882 → 0.1758; clean 0.2060 → 0.1951).
- E7 reused the earlier default fields: replay `5f6b4c4fd32202c4`, clean `5139ca70794c06e5`.
- All `_argmax` arms exit 0 on both geometries. E10 is NOT_RUN (no bootstrap).

### Evaluation against the Grounded SAM 2 reference
- **Reference:** `tools/build_reference_annotations.py` → `results/lemons/reference_gsam2`, with `verified: false`. These numbers measure **agreement with Grounded SAM 2, not accuracy**.
- **2D only:** visible-mask metrics in the 14 registered views. These are the same views the features were lifted from, so they are not held out.
- Instance counts are summed over views (38 reference instances in total).

| arm (`_argmax`) | replay: semantic IoU raw / refined | replay: instance F1@0.5 (P/R), PQ | clean: semantic IoU raw / refined | clean: instance F1@0.5 (P/R), PQ |
|---|---|---|---|---|
| E1 global, no diffusion, CC | 0.765 / 0.765 | 0.739 (0.630/0.895), 0.533 | 0.761 / 0.761 | 0.707 (0.574/0.921), 0.514 |
| E2 + multiscale fusion | 0.737 / 0.737 | 0.625 (0.473/0.921), 0.459 | 0.753 / 0.753 | 0.609 (0.455/0.921), 0.459 |
| E3 + graph diffusion | 0.737 / 0.316 | 0.406 (0.284/0.711), 0.250 | 0.753 / 0.294 | 0.329 (0.225/0.605), 0.212 |
| E4 Stage D optimised field | 0.656 / 0.206 | 0.375, 0.240 | 0.666 / 0.175 | 0.323, 0.203 |
| E5 joint HDBSCAN (raw DINO) | 0.737 / 0.316 | 0.397, 0.248 | 0.753 / 0.294 | 0.299, 0.197 |
| E6 / E6U / E7 (embedding) | same as E5 | 0.397, 0.248 | same as E5 | 0.299, 0.197 |
| E8D signed partition (direct) | 0.737 / 0.316 | 0.231, 0.142 | 0.753 / 0.294 | 0.236, 0.144 |
| E8 signed + E7 field | 0.737 / 0.316 | 0.198, 0.127 | 0.753 / 0.294 | 0.210, 0.145 |
| E9 + competitive growth | 0.737 / 0.316 | 0.023, 0.017 | 0.753 / 0.294 | 0.000, 0.000 |

### Findings
- **Direct lifting works best.** The global-scale direct lift (E1) agrees best with the reference on both geometries. The clean RGB-only geometry is within about 0.03 of the mask-trained replay.
- **Multiscale fusion trades precision for recall:** semantic precision 0.89 → 0.80 (replay) and 0.91 → 0.82 (clean).
- **Diffusion over-expands the foreground (negative result).** With argmax seeds, the refined foreground doubles (replay 5,473 → 10,317 Gaussians) and its precision drops to about 0.3, with recall about 0.98. With the spec's seeds (background only) diffusion is harmless: refined IoU 0.746 / 0.752.
- **Stage D feature optimisation lowers agreement:** raw IoU 0.656 / 0.666.
- **Joint clustering ignores the embedding.** E5, E6, E6U and E7 give the same instances: 99.9% label agreement on replay. In `hdbscan_instances`, positions are in units of median Gaussian spacing (fruit boxes span 11–19 units), while the PCA'd features are scaled to unit RMS. So features contribute about one spacing unit and clustering is almost purely spatial. The comparison cannot test the embedding as implemented. The weighting was not re-tuned after seeing these results.
- **The signed partition is worse than connected components.** Unassigned fruit candidates are 0.39–0.66 of the total. Competitive growth (E9) produces large merged regions with almost no matches.
- Visualizations per arm: `queries/<arm>_argmax/visualizations/*_panels.png` (raw relevance and refined semantics use a scene-wide 1–99.9 percentile colour range, stated in the caption; instances + OBBs). 2D zero-shot heatmaps: `results/lemons/contrastive_field_text/language_check/`.

### Remaining limitations
- **Reference:** Grounded SAM 2 predictions, not verified ground truth. Evaluation is on training views only, and there is no 3D ground truth. Single scene. The replay geometry is mask-trained and is not evidence of a clean pipeline; the clean RGB-only geometry is.
- **Threshold:** the spec's 0.10 seed margin yields no supported target in this feature space. The `_argmax` setting is a documented deviation.
- **Code issues:**
  - The distilled field filename is not keyed by field id.
  - The joint feature weight makes embeddings nearly inert.
  - F5 bootstrap is still not implemented.
- **Tests:** fruit3dgspp 117 (115 OK, 2 opt-in skipped) with `OMP_NUM_THREADS=1`; real-model 4/4 OK in loopmap; legacy 74/74 OK. Nothing committed or pushed.

## Follow-up 2026-12-17 (c): registration audit, per-checkpoint reports, held-out views

### Why the checkpoints have 14 of 24 views
- `tools/inspect_registration.py` → `results/lemons/registration_report/report.md` (per-image thumbnails, exposure statistics, matching and reconstruction evidence).
- **It is COLMAP registration, not loader filtering:**
  - `sparse/0` holds 14 images, and so do the two models in the matching folder (`reconstruction/0`, `0_rot`).
  - Both checkpoints were trained with `eval=False`, and the 3DGS loader reads every image in `sparse/0`. Both `cameras.json` files list exactly those 14.
- **The matching graph is disconnected.** Every image has 2048 SuperPoint keypoints, but the verified view graph splits into four groups:
  - 14 images: the registered ones.
  - 6 images: `rgb_018`–`023`.
  - 3 images: `rgb_015`–`017`.
  - 1 image: `rgb_007`, which has no candidate pair at all.
- **No candidate pairs to the registered set.** None of the 10 excluded images has a candidate pair with a registered image in `pairs.txt` (deep-image-matching `matching_lowres` pre-selection).
- **Exposure does not separate them.** Luminance mean 108–138 vs 110–142, saturation ≤ 0.16 vs ≤ 0.19, Laplacian variance 69–196 vs 80–224.
- **Visual observation (not tested):**
  - All registered views are upside down (180° roll).
  - `rgb_007` and `rgb_015`–`017` are upright; `rgb_018`–`023` are rotated 90°.
  - `rgb_015`–`017` show a different background.
  - The matcher ran with `upright: null` and no rotation handling. A plausible cause is roll-dependent matching failure and/or a moved tree. Not verified (it would need re-matching with rotated inputs).

### Per-checkpoint reports
- `tools/summarize_evaluation.py` → `results/lemons/evaluation_reports/{clean_rgbonly,replay_masktrained}.md`.
- For each checkpoint and each of its 16 configurations:
  - The configuration as recorded in the manifest.
  - Raw and refined semantic IoU, precision and recall.
  - Predicted 3D instances and 2D instance counts (predicted vs reference).
  - TP/FP/FN, instance precision, recall and F1, PQ, merges and splits.
  - The full per-view table.
- Pooling uses the new `fruit3dgspp.evaluation.pool_view_metrics`, which `evaluate` now also writes.
- `evaluate` writes `reference_status`: the Grounded SAM 2 reference is labelled "UNVERIFIED diagnostic reference, not ground truth".
- These reports were generated from the run folders while those were in the desktop trash (see the incident below).

### Held-out view evaluation (implemented, not yet run on real data)
- **Rule:** `views.holdout` (explicit names) and `views.holdout_every` / `holdout_offset`, a rule on sorted registered names fixed before results. Module: `src/fruit3dgspp/views.py`.
- **Enforcement:** `_load_geometry(..., split="features")` is the only camera source of every stage (a test checks that no stage bypasses it). It returns only the non-held-out cameras. So lift, observe, build-graph free-space evidence, mine-pairs, train-field (including F2 validation views), optimize-features and query seeds never see held-out views.
- **No mixing:** the camera hash is that of the feature list, so a held-out run's fields can never pass a full-view run's hash check. With no hold-out the hash is unchanged, so earlier runs stay valid.
- **Evaluate and visualize:** `evaluate` scores lifted and held-out views and writes `aggregate_by_split`; `visualize` also renders every held-out view (`*_heldout_panels.png`).
- **Thresholds are not selected on data:** argmax margin 0, foreground 0.5.
- **The geometry is not held out:** the frozen Gaussians were optimised on all 14 views (the replay also used their masks). Held-out means held out from the feature pipeline only.
- **Launcher:** `GLOBAL_SET` applies overrides to every stage. `--set` is now repeatable: previously a second `--set` silently replaced the first.
- **Proposed split:** `views.holdout_every=4 views.holdout_offset=2` holds out `rgb_002`, `rgb_006` and `rgb_011` (11 feature views).
- **Not run yet:** it needs about 10–14 GB per checkpoint, and 7.6 GB is free.

### Incident: run folders in the trash
- `Fruit3DGS/results` was moved to the desktop trash at 2026-12-17 22:49:47 (trashinfo `DeletionDate`). This was not a command of this session.
- The trashed copy is complete (38 GB): both contrastive runs, the text check, `reference_gsam2`, `replay_sig30k`, `replay_sig30k_v2`.
- The current `results/lemons/` holds only the registration and evaluation reports written afterwards. Nothing was restored or deleted.

### Tests
- fruit3dgspp 126 (124 OK, 2 opt-in skipped) with `OMP_NUM_THREADS=1`.
- New: `test_views.py` (rule, split, hash separation, no-bypass guard, pooling) and a CLI repeated `--set` test.

## Follow-up 2026-12-17 (d): 3-class semantic debugger (implemented, not yet run on real data)
Spec: `notes/specs/Fruit3DGSpp_3Class_Semantic_Debugger_Spec.md`.
- **Question:** does the lifted field carry 3D-consistent fruit / leaf / branch semantics? No instance reasoning, training, masks or geometry change.

### Commands and modules
- **New commands:**
  - `encode-classes` (modern env): the 9 prompts encoded verbatim through `encode_queries`, which also records dino.txt's trained `logit_scale_exp`.
  - `semantic-debug` (legacy env): `--field-id direct|optimized|distilled` selects the lifted variant. A contrastive field id is refused, because it is not in the text space.
- **Config and launcher:** config `configs/fruit3dgspp/semantic_debugger.yaml`; launcher `experiments/fruit3dgspp/run_semantic_debugger.sh` (extract → encode-classes → lift → semantic-debug).
- **Computation:** `src/fruit3dgspp/reasoning/semantic_debug.py` (numpy only):
  - class embedding t_c = normalize(mean of normalized prompt embeddings);
  - p = softmax(cos/τ), confidence = max p, entropy −Σ p log max(p, ε);
  - streaming per-view consistency: views, agreement, mass-weighted agreement, top-2 probability margin mean/variance, per-class probability variance;
  - summaries.
- **Orchestration, rendering and exports:** `src/fruit3dgspp/semantic_debugger.py`.

### Temperature
- τ = 1 / exp(logit_scale) of dino.txt by default, i.e. the model's own trained temperature.
- It was not chosen on any data; `semantic_debugger.temperature > 0` overrides it.

### Consistency source
- The stored `observations/<space>` when present (new `Observations.view(k)` accessor).
- Otherwise streamed per feature view with the production `view_patch_contributions` + `view_records` (threshold `lifting.min_view_support`); only 3 cosines per observation are kept.
- Agreement compares each view's argmax with the Gaussian's lifted-field argmax.

### Rendering
- New `visualization.render_channels`: coverage-normalised multi-channel render over supported Gaussians, in one feature-field pass. `render_scalar` now delegates to it with the same maths.
- Rerendered probabilities are convex combinations and sum to 1 (GPU test).
- Fixed colour ranges: probabilities [0,1], confidence [1/3,1], entropy [0, ln 3].

### Reference diagnostic
- Optional `semantic_debugger.reference_dir`: fruit IoU, precision and recall of the rerendered hard maps, plus the class distribution on reference-fruit pixels.
- Labelled "DIAGNOSTIC ONLY" and, when not verified, "UNVERIFIED reference".
- Nothing is tuned on it.

### Other changes
- `_load_text(verbatim=, with_meta=)`.

### Tests
- `tests/fruit3dgspp/test_semantic_debugger.py`, 17 tests:
  - formulas, consistency against a hand-computed example, exports, view images;
  - GPU render check;
  - config and CLI;
  - stage integration on the synthetic run folder with the strict mask audit;
  - BLOCKED without encode-classes;
  - reference diagnostic with an ignore mask.
- fruit3dgspp suite: 143 (141 OK, 2 opt-in skipped).

### Not run yet
- The real run was not executed: the user runs experiments.
- Disk estimate for `output/lemons_rgbonly` (321,426 Gaussians, 14 views): features 0.10 GB + lifted field 1.32 GB + outputs about 0.4 GB.

## Follow-up 2026-12-18 (e): labelled-image prompt (parallel pipeline to the text prompt)

Request: let a labelled image replace the text prompt of the 3D segmentation, keep the rest of the
pipeline unchanged, and test it on the lemons until it works generally.

### What was implemented
- **`encode-image-prompt`** (`src/fruit3dgspp/features/visual_prompt.py`, `pipeline.stage_encode_image_prompt`):
  - label image (single channel; `visual_prompt.classes` maps pixel values to classes, `rest_label` names
    every other pixel, `ignore_values` are never used);
  - per-token class coverage with the production pixel -> token association (`pixel_token_index`);
  - a token is a sample of a class when that class is its strict majority and covers at least
    `min_purity` (target) / `other_min_purity` (other classes) of its footprint;
  - per class, spherical k-means prototypes (`target_prototypes`, `other_prototypes`; seeded k-means++);
  - written with the text-embedding contract (`io.write_text_embeddings`, shared with `encode-text`), labels
    prefixed with the prompt id, plus `<out>/prompts/<id>/` (prompt.json with hashes and sample counts, a fit
    check on the prompt's own tokens labelled as training data, diagnostic panels).
  - Prompt-image features come from the run's cache when the same image bytes and preprocessing were
    encoded (registered view), otherwise from the production DINOv3 extractor (modern env).
- **Mask audit:** the label images are the declared input of this stage. They are read outside the strict
  audit and recorded (`prompt_label_files_opened` + sha256). The prompt-image features, query, instances
  and every other stage stay under the strict audit (0 mask files).
- **`query --image-prompt <id>`:** targets / competitors / space come from the prompt record. It needs
  `score_mode margin_sigmoid`, `features.scales [1]` and, with several target prototypes,
  `query.target_reduce max` (new key; default `mean` keeps the text behaviour). Anything else fails explicitly.
  `query.json` records `prompt_source`, `prompt_id` and `prompt_images`.
- **`evaluate`:** a view whose labels were the prompt is scored in split `prompt` and excluded from `aggregate`.
- `instances` reads support / views from the space the query used (was: the language space id).
- Config `configs/fruit3dgspp/visual_prompt.yaml` (E1_argmax settings: global direct lift, margin 0,
  no diffusion, connected components); launcher `experiments/fruit3dgspp/run_visual_prompt.sh`;
  report `tools/summarize_prompt_runs.py` (pooled metrics over fixed view subsets).
- Tests: `tests/fruit3dgspp/test_visual_prompt.py` (synthetic fixtures, incl. the stage chain with the strict
  audit and the prompt split in evaluate).

### Protocol (fixed before any test result)
- Geometry `output/lemons_rgbonly` (clean RGB-only), the global DINOv3 lift of the semantic-debugger run
  (same lift settings as E1), copied to the external SSD run folder
  `/media/samuelemara/Extreme SSD/Fruit3DGSpp_results/lemons/visual_prompt_clean` (local disk: 1.9 GB free).
- Reference: Grounded SAM 2 masks (`reference_gsam2`, read from the trash, read-only). UNVERIFIED: every
  number is agreement with it, not accuracy. The prompt labels are the dataset's `masks/` (the same
  Grounded SAM 2 source).
- Baseline: the E1 text query (lemon | leaf, branch, stem, background) re-run on the same field and settings.
- Prompt images: the 10 views COLMAP did not register (rgb_007, rgb_015-023) are disjoint from the
  reconstruction and from all 14 evaluation views.
  - Development: prompts rgb_015 and rgb_018; decisions use the even positions of the sorted evaluation
    views only (rgb_000, 002, 004, 006, 009, 011, 013).
  - Test: the other 8 unregistered prompts on all 14 views (odd positions reported separately), and
    leave-one-out prompts from each registered view (that view excluded from the pooled metrics).
- Decision rule fixed: nearest prototype (margin >= 0); no threshold is tuned on any reference.

### Development results (prompts rgb_015 / rgb_018, even views only; text baseline IoU 0.762, instance F1 0.694)
| variant | settings changed from v0 | IoU 015 / 018 | instance F1 015 / 018 |
|---|---|---|---|
| v0 | target 1, other 8 prototypes, purity 0.5 / 0.5 | 0.684 / 0.728 | 0.750 / 0.850 |
| v1 | other_prototypes 1 | **0.048 / 0.049** (background forced into one mean: fails) | 0 / 0 |
| v2 | other_prototypes 16 | 0.692 / 0.734 | 0.750 / 0.850 |
| v3 | target_prototypes 3 | 0.709 / 0.725 | 0.829 / 0.850 |
| v4 | other_min_purity 1.0 | 0.696 / 0.736 | 0.750 / 0.850 |
| v5 | min_purity 0.25 | identical to v0 (with two classes the strict majority already needs > 0.5) | |
| v6 | v2 + v3 + v4 | 0.723 / 0.738 | 0.829 / 0.850 |
| v7 | v6 + target_precedence, min_purity 0.25 | 0.721 / 0.786 (recall 0.91 / 0.87, precision 0.78 / 0.89) | 0.773 / 0.850 |

v6 and v7 disagree between IoU and instance F1, and no single selection metric had been written down
before development, so BOTH are frozen as test candidates (no choice after seeing test results).

### "Works generally" criterion (written before any test run)
Per frozen variant, over the test prompts (8 unregistered single-image prompts on all 14 views; 14
leave-one-out registered prompts on the other 13 views), each compared with the text baseline pooled over
exactly the same views:
1. every prompt yields a supported target (query status OK);
2. median IoU difference (prompt - text) >= -0.05;
3. worst IoU difference >= -0.15;
4. median instance-F1 difference >= 0.

### Test results (frozen v6 / v7; text baseline pooled over exactly the same views)
Reports: `<run>/reports/test_v6.md|json`, `test_v7.md|json` (tools/summarize_prompt_runs.py --baseline text_E1).
All 44 test queries returned a supported target. Text baseline on all 14 views: IoU 0.761, instance F1 0.707.

| variant | prompts | IoU median [min, max] | dIoU median / worst | d instance-F1 median / worst |
|---|---|---|---|---|
| v6 | 8 unregistered | 0.724 [0.680, 0.767] | -0.037 / -0.081 | +0.155 / +0.022 |
| v6 | 14 leave-one-out | 0.746 [0.616, 0.787] | -0.012 / -0.151 | +0.101 / -0.275 |
| v6 | all 22 | 0.742 [0.616, 0.787] | -0.022 / **-0.151** | +0.129 / -0.275 |
| v7 | all 22 | 0.715 [0.433, 0.780] | -0.045 / -0.334 | -0.021 / -0.303 |

Criterion verdict:
- **v6: NOT met, narrowly.** Conditions 1, 2 and 4 hold; condition 3 (worst dIoU >= -0.15) fails by 0.001
  (leave-one-out prompt rgb_001: -0.151; rgb_003: -0.096). On the 8 unregistered prompts alone every
  condition holds.
- **v7: NOT met** (worst -0.334; median instance-F1 difference -0.021): its recall gain brings too many false
  positives on most leave-one-out prompts.
- Pattern: image prompts give higher instance F1 than text on most prompts (fewer over-segmented / spurious
  instances: e.g. 21 vs 30-31 predicted 2D instances for 19 reference), with semantic IoU slightly below text.
- Failure mode (rgb_001, rgb_003; prompt panels): lemons of about 2 x 2 tokens, so the fruit samples carry leaf
  context; the fit on the prompt itself already marks leaves next to the lemons as fruit, and with
  other_min_purity 1.0 no background prototype represents "leaf next to a lemon". The 16 px token
  resolution limit found in the text analysis, not a code fault.

### Exploratory arms run AFTER the test (not held-out evidence)
- **v8 = v6 with other_min_purity 0.5** (mixed lemon-border tokens may be background samples; tests the
  failure-mode explanation). On the 22 test prompts: IoU median 0.751 [min 0.630], dIoU median -0.010,
  worst -0.136; d instance-F1 median +0.154, worst -0.261. rgb_003 goes -0.096 -> +0.020; rgb_001 stays the worst
  (-0.136). It would satisfy the criterion, but it was chosen after seeing test results, so this is NOT a held-out
  pass. On the development prompts v8 is slightly below v6 (0.716 / 0.732 vs 0.723 / 0.738): the two development
  prompts (large lemons) could not reveal the small-lemon failure mode.
- **Two-image prompt rgb_015 + rgb_018 (v6 settings):** IoU 0.736 (between the single prompts 0.722 / 0.737),
  instance F1 0.764 (below 0.829 / 0.850). Pooling two labelled images did not help here.
- `configs/fruit3dgspp/visual_prompt.yaml` carries the held-out-tested design v6; v8 is one override away
  (`--set visual_prompt.other_min_purity=0.5`).

### Limitations
- One scene, one geometry (clean RGB-only); the mask-trained replay field is in the trash and was not used.
- The reference and the prompt labels are both Grounded SAM 2 predictions (unverified): agreement, not accuracy;
  a prompt labelled by the same model as the reference may favour the image prompt.
- 2D visible-mask metrics on the 14 registered views only; no 3D ground truth.
- Leave-one-out prompts share the scene and the lifted Gaussians with the evaluation views (only the prompt view
  itself is excluded); the 10 unregistered prompts are the stronger test.
- Image prototypes are global-scale only (features.scales [1]); multi-scale prompts are not implemented.

## Follow-up 2026-12-18 (f): physical object extraction (spec `FRUIT3DGSpp_CODEX_NEXT_STEPS_AFTER_VISUAL_PROMPT.md`)

**Status: implemented and tested on SYNTHETIC fixtures only. No real-data run was launched (runs are
launched by the user; commands below). Numeric 3D accuracy: NOT_EVALUATED (no independent 3D reference
exists). Nothing here is a real-scene result.** Base commit 51225f8; working tree not committed.

### Files
New:
- `src/fruit3dgspp/native/maxflow.c`, `native/__init__.py`: exact Dinic max-flow in C (double capacities),
  compiled on first use with gcc into `~/.cache/fruit3dgspp/native/maxflow_<sha1>.so` (source sha256
  13bb62579557e2bc…); quantised scipy fallback (scipy 1.7's Edmonds-Karp was unusably slow).
- `src/fruit3dgspp/reasoning/graph_cut.py`: exact binary submodular cut (Kolmogorov-Zabih construction, the
  cut value is checked against the energy), Potts alpha-expansion (energy may never increase: checked),
  finite seed clamping, local flip margin.
- `src/fruit3dgspp/reasoning/semantic_classes.py`: four-class contract (0 background, 1 target_fruit, 2 leaf,
  3 wood; -1 unknown; 255 annotation void), species prompts (a generic "fruit" is refused), count-normalised
  log-mean-exp prompt pooling, prototype fusion that keeps P_text for classes absent from the reference,
  status (known / unsupported / low view support / ambiguous).
- `src/fruit3dgspp/features/reference_labels.py`: explicit pixel value -> class map (unlisted values fail,
  no colour decoding), partial label sets (legacy 0/255 masks = {target_fruit} vs non_target {bg, leaf,
  wood}), exact-integer resizing only, soft token labels, prototype samples.
- `src/fruit3dgspp/training/semantic_head.py`: zero-initialised residual linear head on frozen features
  (4 x D + 4 parameters), set-valued token loss, rendered-probability reference loss through the frozen
  full-contributor renderer (eligibility from K(p) only), prior KL on invisible confident Gaussians,
  spatial-block early stopping inside the reference image.
- `src/fruit3dgspp/geometry/object_graph.py`: capped-covariance Mahalanobis gap, cues m / v / rgb / plane /
  k (concavity) / free space, median-scaled affinity, boundary status (hard = >= 2 independent cues; colour
  never a cut; missing normals are missing, not negative), reference-label boundary flags on label sets.
- `src/fruit3dgspp/reasoning/object_segmentation.py`: P6a boundary-filtered CC; P6b seeded four-class Potts
  on an ROI (fixed outside neighbours folded into unaries) with explicit unresolved reasons.
- `src/fruit3dgspp/reasoning/fruit_objects.py`: Felzenszwalb fragments, robust sphere / ellipsoid fits,
  inward-normal votes + mean shift, joint fragment assignment (alpha-expansion) with refit / removal / split
  proposals accepted only when the fixed objective decreases (trace recorded).
- `src/fruit3dgspp/object_extraction.py`: stages `semantic-fit`, `object-extract`, `evaluate-3d`.
- `src/fruit3dgspp/provenance.py`: images identified by bytes, duplicates, reconstruction-training views
  from cfg_args (regex, never eval), view roles, memoised weight fingerprints.
- `configs/fruit3dgspp/object_extraction.yaml`; `tools/view_objects.py` (interactive Open3D viewer).
- Tests: `test_graph_cut.py`, `test_semantic_field.py`, `test_semantic_head.py`, `test_object_graph.py`,
  `test_fruit_objects.py`, `test_object_extraction.py`, `test_provenance.py`.
Modified: `run_fruit3dgspp.py` (commands + `encode-classes --class-set`), `config.py` (sections
semantic_field / object_graph / object_segmentation / objects + validation), `evaluation.py` (v2),
`pipeline.py` (evaluate v2 + identity checks, encoder identity, class sets), `export.py` (object PLYs, edge
PLY, observed / inferred boxes), `visualization.py` (object colours), `geometry/surface_graph.py`
(`front_visibility` factored out, reused), `reasoning/semantic_debug.py` (`add_prob`),
`tools/summarize_prompt_runs.py` / `summarize_evaluation.py` (v2 keys, matched-baseline refusal), tests
`test_evaluation.py`, `test_views.py`, `test_visual_prompt.py`.

### Phase I: evaluation version 2
- Threshold-constrained lexicographic matching: max cardinality of admissible pairs (IoU >= threshold, or
  distance <= tolerance), then max IoU / min distance; Hungarian on BIG +/- w with BIG = 2 min(P,G) max|w| + 1
  (`evaluation.constrained_assignment`). The spec example [[0.51, 0.32], [25/76, 0]] gives one TP; checked
  against exhaustive enumeration on 300 random cases.
- G = 0: status NO_GT_INSTANCES (all predictions FP) or EMPTY_EMPTY; recall / F1 / PQ / AP None (never 0 or 1
  by convention). Pooled 2D detections are named `pred_/reference_detections_2d_pooled` (not a fruit count);
  `unique_3d_instances_predicted` reported separately.
- `evaluate` writes `metrics.v2.json`; version-1 `metrics.json` files are never rewritten. Prompt views are
  identified by image bytes; geometry / camera hashes of the instances and query are checked (raise).

### Arms -> commands
| Arm | Semantic route | Backend | How |
|---|---|---|---|
| P0 / P1 | text E1 / v6 image prompt | legacy CC | unchanged `query` / `instances` (now evaluated v2) |
| P2 | `semantic-fit --mode zero-shot` (P2-text) or `--mode one-shot` with head none (P2-prototypes) | legacy CC on target | `object-extract --set object_segmentation.backend=legacy_cc` |
| P3 | one-shot, `semantic_field.head.mode=token` | same | |
| P4 | multiscale / robust lift | | **NOT IMPLEMENTED** (optional; single-scale `features.scales [1]`) |
| P5 | one-shot registered view, `head.mode=token_render` | same | |
| P6a | P2 zero-shot / P5 | `boundary_cc` | |
| P6b | same | `graph_cut` | |
| P7 | same | `joint` (default of the config) | |
| P8 | contrastive refinement | | **SKIPPED**: no validated P7 on real data, no independent same-object pairs |

### Decisions not fixed by the spec (all defaults set BEFORE any real-data result; none tuned on real data)
- Text temperature: dino.txt's trained logit scale (1 / exp(logit_scale)); pooling log-mean-exp at the same
  temperature. min_views 2, min_margin 0.05 for "known".
- Head: Adam lr 0.01, 300 steps, eval every 10, patience 5, lambdas token 1 / render 1 / prior 0.1 /
  reg 1e-3, 4 x 4 blocks with every 4th validation, min_known_mass 0.5, balance ratio <= 10.
- Graph: covariances capped to [0.05 h, 1.0 h]; hard boundary = 2 cues among free space (>= 2 views), DINO
  (strictly above its 0.9 quantile), concavity (kappa <= -0.2), gap (d_M >= 3), reference cut.
- Segmentation: lambda 1, reliability n / (n + 2), seeds P >= 0.7 with >= 2 views, ROI P(target) >= 0.2
  dilated 3 hops, ambiguity margin 0.05, minimum object 30 Gaussians (smaller: unresolved, never deleted).
- Objects: Felzenszwalb scale 0.5; truncated Huber residual at 0.1 x mean axis; unresolved cost 0.4 x
  outlier cost; model cost 20; ellipsoid accepted only if (centre, axes) are well conditioned with the
  rotation profiled out (a sphere's rotation is unidentifiable), axis rel. std <= 0.2, BIC prefers it over
  the sphere, and direction coverage >= 0.5. **min_coverage_ellipsoid 0.5 was set from SYNTHETIC caps of a
  1.25:1 spheroid (1% noise): at coverage 0.39 an elongated shifted ellipsoid fits better than the truth
  (RSS 0.0832 vs 0.0868: not identifiable); at 0.52 the axes were recovered within ~2%.**
- Free-space check: an inferred surface sample with the rendered surface (alpha >= 0.9) more than 5% of the
  mean axis behind it is "seen through"; > 20% violations downgrade the shape to observed_only.

### Bugs found by the new tests (fixed)
- DINO boundary cue used `v >= quantile(v)`: with ties (constant cue) EVERY edge was flagged; now strictly
  above (regression test).
- `transpose_render` was called under `torch.no_grad()` in the head setup (it differentiates internally):
  failed on the first GPU run.
- Split proposals initialised the second half with an old hypothesis index.
- Ellipsoid conditioning used the full 9-parameter Jacobian (singular for any sphere); then a partial-cap
  bias (see BIC / coverage above).
- Gaussians without a valid feature were reported "outside_roi_unknown"; they are not nodes of the
  build-graph surface graph (supported Gaussians only), now "insufficient_support".
- An invalid `reference.class_map` was accepted when no reference was active; now always validated.
- `semantic-fit --mode one-shot` set the registered-view mode only after the first config validation, so
  `head.mode=token_render` was refused (found by a dry run); now `semantic_fit_overrides` (tested).

### Tests (legacy env, OMP_NUM_THREADS=1)
- `tests/fruit3dgspp`: **227 tests OK, 2 skipped** (opt-in real dino.txt smoke tests). The GPU tests ran
  (CUDA + feature rasterizer present).
- legacy `tests/`: 74 OK. ruff: no findings in new code (9 pre-existing E741 / E731 in pipeline.py /
  export.py / instance.py unchanged).

### Synthetic results (fixtures, NOT evidence about lemons)
- Max-flow: 0 mismatches vs brute force on 300 random submodular energies; alpha-expansion within factor 2
  and exact for 2 labels. Timing (native Dinic): 100k nodes / 1M edges 86 s for 2 sweeps; 300k / 3M 2501 s
  -> graph cuts run on an ROI.
- Phase V on noisy (1%) synthetic surfaces: two separate / touching / overlapping spheres -> 2 objects,
  centres within 0.002 of the truth; two disconnected caps of one sphere -> 1 object; a plane -> 0 objects
  (all unresolved); a 1.3 / 1.0 / 0.8 ellipsoid recovered; 10:1 unequal density -> centre within 0.001.
- End to end (two spheres over a plane, 6 rendered views, 8-d toy features): zero-shot and one-shot
  (render loss) fields, every backend -> 2 objects; fitted centres exact, observed centroids biased toward
  the visible side (expected; reported separately); free-space violations ~4%; strict audit: no mask file
  opened except the declared reference label.

### Re-check (same day, before any real run)
- Read-only check against the real inputs with `object_extraction.yaml`: 14 cameras at 1280 x 720, geometry /
  camera hashes 8aa98036 / 1f4e30dd equal to the stored lifted field of `semdebug_clean` (321,426 Gaussians,
  282,017 with a valid feature = 39k unsupported), camera order matches, `rgb_010` tokens served from the cache
  (one-shot needs no encoder in the legacy env), four-class text BLOCKED until `encode-classes`, no mask file
  opened. features / lifting / views settings equal to those the run folder was built with.
- Free-space check: `rendered_depth` is alpha-normalised camera-axis depth, the same quantity as the projected
  z it is compared with (not inverse depth).
- Joint backend scale (SYNTHETIC): 30 partially visible 1.1:1 spheroids, some touching, 22,616 points, 1,143
  fragments, 62 initial hypotheses -> 30 / 30 objects, every centre within 0.05, 51 s (CPU).
- `object_labels.npz` no longer duplicates the edge list (~40 MB per run on the real graph); edge status /
  affinity follow the edge order of `graph/surface_graph.npz`.
- Tests rerun: 227 OK, 2 skipped.

### Limitations / blockers
- **No real run yet.** The SSD (`visual_prompt_clean` run, v6 prompt labels, text E1 baseline) is not
  mounted; P0 / P1 re-evaluation under v2 needs it. The local run folder `~/Fruit3DGS/results/lemons/
  semdebug_clean` has features (14 registered views) and the lifted field but no graph and no four-class text.
- No four-class human annotation exists; the dataset's 0/255 masks are usable only as PARTIAL, UNVERIFIED
  labels (`binary_target`), which give a target prototype but no leaf / wood / background prototypes.
- Gaussians without own feature are not in the build-graph surface graph, so membership code 2 ("member
  without feature, graph-supported") cannot occur with it; they stay unresolved (insufficient support).
- The reconstruction was trained on all 14 registered views (eval=false): no registered view is novel to the
  geometry; a registered reference is excluded from labels only.
- Observed centroids and OBBs describe the visible surface; physical centres / sizes are INFERRED from fits
  and reconstruction units are not metric.
- Disk: ~2.8 GB free; the graph (~0.4 GB est.) and ~0.1 GB per object-extract run must fit.
- P4 not implemented, P8 skipped (see table). The viewer needs a display (`--check` works headless).

### Commands (to be launched by the user)
```bash
cd ~/Fruit3DGSpp
D=/home/samuelemara/deep-image-matching/samuele/lemons_2026-02-19_positions
G=/home/samuelemara/Fruit3DGS/output/lemons_rgbonly
OUT=/home/samuelemara/Fruit3DGS/results/lemons/semdebug_clean
CFG=configs/fruit3dgspp/object_extraction.yaml
PYM=~/miniconda3/envs/loopmap/bin/python
PYL="env PYTHONPATH=.:src:submodules/diff-gaussian-rasterization OMP_NUM_THREADS=1 $HOME/miniconda3/envs/gaussian_splatting/bin/python"
$PYM run_fruit3dgspp.py encode-classes --class-set semantic_field --fruit-type lemon --config $CFG --out $OUT
$PYL run_fruit3dgspp.py semantic-fit --config $CFG --dataset $D --geometry $G --out $OUT --mode zero-shot --fruit-type lemon
# one-shot P5 with a PARTIAL, UNVERIFIED binary reference (registered view rgb_010; state the mask's real source)
$PYL run_fruit3dgspp.py semantic-fit --config $CFG --dataset $D --geometry $G --out $OUT --mode one-shot \
    --fruit-type lemon --reference-image $D/images/rgb_010.png --reference-label $D/masks/rgb_010.png \
    --reference-source "<who / what produced masks/rgb_010.png>" \
    --set semantic_field.reference.label_format=binary_target \
    'semantic_field.reference.class_map=[{value: 255, class: target_fruit}, {value: 0, class: non_target}]' \
    semantic_field.head.mode=token_render
$PYL run_fruit3dgspp.py object-extract --config $CFG --dataset $D --geometry $G --out $OUT --semantic-id <SEM_ID>
# other backends on the same field: --set object_segmentation.backend=legacy_cc | boundary_cc | graph_cut
$PYL run_fruit3dgspp.py evaluate-3d --config $CFG --out $OUT --object-id <OBJ_ID>      # -> NOT_EVALUATED
$PYL tools/view_objects.py --out $OUT --object-id <OBJ_ID>
```

## Follow-up 2026-12-18 (g): MCM integration (spec `Fruit3DGSpp_CODEX_MCM_Integration.md`)

Base: c4e0567 (uncommitted on top). **Proposal-assisted, annotation-free** (automatic SAM1 proposals on RGB);
not a pure mask-free mode. Opt-in backend `object_segmentation.backend=mcm`; the default backend, the other
backends, legacy code and the shared `UNRESOLVED_REASONS` are unchanged. **No real run yet**: every number below
is from SYNTHETIC fixtures.

### What was added
- `src/fruit3dgspp/third_party/mcm/` — vendored MCM pieces (MIT, upstream commit 4725f5e, `LICENSE`,
  `SOURCE.md` per-function mapping): LoG edges, adjacency / bbox gap, `legacy_should_merge` (edge / contact /
  depth rule) without language fields; depth gradients mark pixels near unreliable depth as NaN.
- `features/mcm_regions.py` — Stage A `propose-regions` (SAM1 automatic mask generator, one image at a time,
  no auto-tune / device fallback; packed masks per view in `<out>/regions/<reg_id>/views/*.npz`; region id from
  image bytes + SAM settings + checkpoint sha256 + SAM source hash, **not** the semantic id, so one proposal cache
  serves zero-shot and one-shot fields with the same feature views); Stage B per-view regions: overlap
  arbitration (confident first, smaller first) **before** the MCM merge (documented deviation: nested parents
  would otherwise absorb children), class-gated legacy merge on rendered alpha-weighted depth (no depth network).
- `reasoning/mcm_instances.py` — Stage C/D: exact per-view Gaussian signatures via `transpose_render`
  (mass-conservation checked), pair cues (overlap gate, weighted Jaccard, shared support, co-observed fractions),
  cannot-link evidence, descending-score constrained union-find, voting (cluster / non-fruit / unknown buckets),
  semantic gate (+ optional `refine_ambiguous` promotion), objects need >= `min_vote_views` voting views.
  Edge score = (1-w)·cosine + w·weighted Jaccard (overlap O stays the gate; with O as score, containment edges
  were accepted before mutual ones and chained a touching pair).
  **Composite regions**: a region that contains (>= `min_overlap` of the inner region's co-observed support,
  inner explaining >= `min_overlap` of it) regions of two final clusters with cannot-link evidence between them
  is ambiguous and votes unknown (spec: A-B-C joins with negative A-C evidence). Found on the synthetic fixture:
  a pair region merged in 4 of 8 views formed its own same-surface cluster and absorbed one fruit's regions.
- `object_extraction.py` (mcm branch, mcm-only input digest via `_mcm_payload`, additive `mcm/` diagnostics:
  `regions_global.json`, `association_edges.npz`, `votes.npz`, `views/`), `config.py` (`mcm` section +
  `_validate_mcm`), `run_fruit3dgspp.py` (`propose-regions`), `configs/fruit3dgspp/mcm.yaml`.
- MCM features disabled per spec: semantic-only fallback, frame-gap matching, unconditional bridge edges, strict
  same-view exclusivity, language merge cues. Unresolved reason codes 5 (no vote) / 6 (rejected object) live in
  `mcm_instances.UNRESOLVED_REASONS` only.

### Environments / SAM availability (checked)
- `propose-regions`: `~/miniconda3/envs/grounded-sam2` (py3.10, torch 2.8+cu128, torchvision 0.23); SAM1 sources
  via `mcm.sam_repo` = FruitNeRF Grounded-Segment-Anything copy (commit fe24c03, no content changes in
  `segment_anything/`; `vit_h` builds the plain SAM1 decoder). `import_sam` verified in that env; `--dry-run`
  passes (14 registered images). Checkpoint `~/.cache/autodistill/segment_anything/sam_vit_h_4b8939.pth`,
  md5 4b8939a88964f0f4ff5f5b2642c598a6 (matches the official name). No install, no download.
- encode-classes needs loopmap (DINOv3, PEP 604); semantic-fit / object-extract / tests need gaussian_splatting.
- Not measured: SAM vit_h runtime / VRAM on the 8 GB laptop GPU with points_per_side 64 + crop_n_layers 1. If it
  runs out of memory, lower `mcm.points_per_batch` (changes nothing in the masks, only batching) — record it.

### Tests (synthetic only)
- `test_mcm_regions.py` (9, CPU, fake SAM), `test_mcm_instances.py` (12, CPU), `test_mcm_extraction.py`
  (1, GPU, rasterized toy scene: 3 same-species fruits, two touching, leaf plane, wood branch; injected proposals
  rendered from the fixture's own labels + nested pair parent + tiny sub-part + one split fruit).
- Full suite: 249 OK (2 skipped, as before); legacy `tests/`: 74 OK. ruff clean on new files.
- The composite test fails its purity claim without the check (verified by disabling it: A and B join one object).
- GPU fixture, measured (coverage = accepted / 500 Gaussians per fruit; synthetic, not evidence about real data):

| arm | objects | mixed objects | coverage f0 / f1 / f2 |
|---|---|---|---|
| M2 mcm main (local_merge) | 3 | none | 0.298 / 0.282 / 0.746 |
| M1 local_merge=false | 3 | none | 0.560 / 0.532 / 0.742 |
| M3 refine_ambiguous | 3 | none | = M2 (no ambiguous semantics in the fixture) |
| M0 joint | 3 | 2 (f0 468 + f1 29; f0 32 + f1 471) | f2 1.0 |

  On flat-coloured renders the local merge has no LoG edge / depth step at the contact and joins the touching
  pair in 4 of 8 views; those composite regions vote unknown, so M2 loses coverage on the pair versus M1. The
  test asserts > 0.3 coverage only for the isolated fruit (the earlier 0.3 guess for all fruits was never met
  after the composite check; purity, one object per fruit, >= 30 Gaussians and centre error < 0.05 are asserted).

### Limitations
- Cannot-link (disjoint co-observed supports) has a SPLIT bias: disjoint parts of one fruit look like two fruits;
  the composite share test (inner >= `min_overlap` of the container) keeps small sub-parts from triggering it,
  but a region covering many fruits each < `min_overlap` of it is not flagged.
- Composite / ambiguous regions vote unknown: purity over coverage (informative fraction can drop below 0.5).
- "Jointly observable" uses `front_visibility` (graph depth tolerance), because occluded Gaussians still get z > 0.
- Descriptor purity threshold 0.5 is a fixed constant; arbitration before merging is a deviation from MCM.
- 3D accuracy stays NOT_EVALUATED without an independent 3D reference.

### First real run (lemons, user-launched 2026-12-18) and the observability fix
Measured (zero-shot field `sem_zeroshot_lemon_4a4c4c6194`, proposals `reg_ba9c6f5cf5`, points_per_side 64 +
crop_n_layers 1, ~90 s/view for SAM):
- M2 `obj_mcm_f2e86c89c6`, M1 `obj_mcm_33a8776242`, M3 `obj_mcm_892f4793d7`: **1 object each** (~225-229
  Gaussians, centroid (-1.90, 1.00, 6.00)); 3,138-3,142 of 3,367 target Gaussians unresolved. M0 joint
  `obj_joint_938bdb7b3e`: 9 objects, 249 unresolved. No reference: correctness of either is NOT_EVALUATED.
- Per view the regions are right (panel rgb_001: both visible lemons are separate target regions), 42 target
  regions of 1,028 in 14 views. The loss is cross-view: of 170 recorded target pairs 105 were "insufficient
  common support" (median overlap O 0.88 but common fraction c 0.09 < 0.20), 48 "insufficient shared support";
  votes: median support views 0, 987 target Gaussians without any proposal vote.
- Cause (read-only diagnostic with the production renderer functions): target Gaussians contribute
  (omega >= 0.05) in a median 9 of 14 views but pass front_visibility in 1 (10-90%: 0-3); centre-to-rendered
  depth residual median 7.7 x local spacing (tolerance 2). Mass-weighted share within tolerance 2/4/8/16
  spacings: 0.36/0.54/0.74/0.91. front_visibility gated both association (J, c) and vote support.
- Fix: `mcm.observability: contribution` (default; `front_depth` = previous behaviour for comparison):
  observed in a view when omega >= signature_min_fraction, the renderer's own compositing weight (no new
  threshold, nothing tuned on these data). Synthetic GPU fixture after the fix (synthetic, not evidence about
  real data): M2 3 pure objects, coverage 0.54 / 0.57 / 0.99; M1 0.93 / 0.84 / 0.99; M3 = M2; M0 unchanged
  (2 mixed). Real-data effect not measured yet (rerun object-extract; proposals are reused).

### Commands (to be launched by the user)
Ids resolve with `latest` (newest finished artifact in $OUT, printed to stderr; `fruit3dgspp/run_ids.py`):
no placeholders to copy. Zero-shot field already done on 2026-12-18: `sem_zeroshot_lemon_4a4c4c6194`
(target_fruit 3367 of 320,723 Gaussians, unknown 50,703 — measured by semantic-fit).
```bash
cd ~/Fruit3DGSpp
D=/home/samuelemara/deep-image-matching/samuele/lemons_2026-02-19_positions
G=/home/samuelemara/Fruit3DGS/output/lemons_rgbonly
OUT=/home/samuelemara/Fruit3DGS/results/lemons/semdebug_clean
CFG=configs/fruit3dgspp/mcm.yaml
PYL="env PYTHONPATH=.:src:submodules/diff-gaussian-rasterization OMP_NUM_THREADS=1 $HOME/miniconda3/envs/gaussian_splatting/bin/python"
PYS="env PYTHONPATH=.:src $HOME/miniconda3/envs/grounded-sam2/bin/python"
X="--config $CFG --dataset $D --geometry $G --out $OUT --semantic-id latest"
$PYS run_fruit3dgspp.py propose-regions --config $CFG --dataset $D --out $OUT --semantic-id latest --resume
$PYL run_fruit3dgspp.py object-extract $X --region-id latest                                  # M2 main
$PYL run_fruit3dgspp.py object-extract $X --region-id latest --set mcm.local_merge=false      # M1
$PYL run_fruit3dgspp.py object-extract $X --region-id latest --set mcm.refine_ambiguous=true  # M3
$PYL run_fruit3dgspp.py object-extract $X --backend joint                                     # M0
$PYL tools/view_objects.py --out $OUT --backend mcm            # newest mcm extraction (--object-id <id> for another)
$PYL run_fruit3dgspp.py evaluate-3d --config $CFG --out $OUT --object-id latest --backend mcm  # -> NOT_EVALUATED
```
M4 (one-shot field) needs a four-class reference, which does not exist: record BLOCKED, or run the partial binary
reference of (f) as a separate unverified diagnostic; the same proposal cache is reused (`--region-id latest`
picks a complete cache covering that field's feature views).

## 2026-12-18 — Competitive region growing from MCM cores (backend `mcm_grow`, uncommitted)
Spec: `Fruit3DGSpp_CODEX_Competitive_Region_Growing.md`. Motivation (measured on the real lemons, M1
obj_mcm_3e40d44e8d): the user judged objects 1 and 2 partial and object 0 right. Unassigned fruit Gaussians
next to the objects mostly had the correct winner cluster but were outvoted by nonfruit mass coming from
views where they are hidden behind the visible surface.
- `reasoning/seeded_region_growth.py` (new), `object_extraction.py` (`elif backend == "mcm_grow"`,
  `_grow_payload`), `config.py` (`region_growth` section + validator; backend `mcm_grow`),
  `run_fruit3dgspp.py` (`--seed-object-id`, accepts `latest` = newest mcm extraction of --semantic-id),
  `configs/fruit3dgspp/region_growth.yaml` (= mcm.yaml + backend mcm_grow + region_growth section).
- Parent: one finished mcm extraction, verified (backend, semantic id, geometry / camera hash, row count,
  votes vs labels, object ids / sizes, object_to_cluster); its accepted members are immutable cores. Its five
  consumed files are sha256-logged (`parent_files_opened`) and enter the input digest. A non-mcm parent and
  known-nonfruit cores are refused. Both real lemon parents (obj_mcm_3e40d44e8d, obj_mcm_ef5dbe70c5) pass the
  validator (read-only check, no extraction run).
- Graph: the stored build-graph edges restricted to eligible nodes (valid, finite P, class target), never
  rebuilt. Edge cost L = mean of the enabled, available cues (relative gap, DINO v, capped-covariance d_M,
  plane) + weak-boundary penalty. A missing cue is omitted, never treated as favourable. a = exp(-L);
  traversable if relative gap <= 1.2 and a >= 0.15. Status-2 edges are vetoes when respect_boundaries.
- local: synchronous frontier competition (best_two). geodesic: per-label Dijkstra (SciPy) with step cost
  max(d, 0.05)(1 + L), budget D_max 30. It may not transit other labels' cores, and it blocks nodes with a hard
  edge to the label's cores. J = cost / D_max + optional prototype term + optional MCM prior. Ties within the
  margin stay unresolved. After growth, ownership pruning removes islands not connected to their own core and
  endpoints of intra-label hard edges.
- Reason codes 7-15 added (0-6 keep the parent meanings; parent reason kept in growth/labels.npz). Outputs:
  growth/manifest.json, labels.npz, graph_edges.npz, candidates.json, roi_growth.ply, candidates.ply.
  RG6 discovery only reports candidates (never counted); promote_seedless and shape_refinement are refused
  (not implemented).
- Tests: `test_seeded_region_growth.py` (13 CPU tests: edge model, tiny-core growth without leaf leaks,
  touching fruits with a hard cut, symmetric tie unresolved, path budget, geodesic costs / predecessors /
  bottleneck vs a SciPy reference, no transit through another core, island pruning, determinism under edge
  order, prototypes, MCM prior neutrality, seedless candidates, parent validation). GPU fixture arm in
  `test_mcm_extraction.py`. Full suite 268 OK (2 skipped), legacy 74 OK.
- Synthetic GPU fixture (synthetic, not evidence about real data), parent M2 coverage 0.54 / 0.57 / 0.99:
  geodesic 0.866 / 0.876 / 0.994, pure; geodesic + prototype + MCM prior 0.88 / 0.882 / 0.994, pure.
  local 0.994 on the isolated fruit, but it MIXES the touching pair: 2 + 3 Gaussians cross. The pair has 263
  contact edges and none is hard (status 2); 47 of them are traversable with same-body affinities, so the
  local max-edge rule cannot separate it. Measured and printed, not asserted (local is the comparator).
- Real lemons: NOT RUN. No real result exists for mcm_grow yet.

## 2026-12-18 — Progress / interpretability and bounded memory for tree-scale scenes (uncommitted)
Motivation: tree_01 (3,150,232 Gaussians, 344 views, DINOv3 1024-d; 8 GB GPU, 62 GB RAM).
- `progress.py`: shared `progress` (tqdm with live postfixes), `phase` (start / done / FAILED with elapsed
  time, RAM current + peak, GPU current + peak) and `memory_note`. `make_logger` gained `log.file` (file-only
  detail lines, so per-view lines do not break the bars).
- Progress bars with live numbers: extract (encoded / cached), lift (support per view, covered Gaussians,
  memory), build-graph (multi-view evidence), semantic-fit (view votes), propose-regions (proposals per view),
  object-extract mcm (regions per view, association view pairs), free-space / visibility, and mcm_grow
  (geodesic searches). Phase summaries: classes, edge counts, boundary status, association edge statuses,
  decision, per-object growth.
- Memory fixes. Before / after numbers are allocation sizes at tree_01 scale, computed from the array shapes;
  they are not profiled runs.
  - lift: before, the accumulator (12.9 GB) plus a per-view [n, 1024] copy (astype), the fancy-index
    temporaries, a second [N, D] in finalize and a full [N, D] temporary in np.linalg.norm: well over 26 GB.
    After: channel chunks go straight into the accumulator (lift_view sink), adds in row chunks, finalize
    normalises in place in row chunks, and write_lifted_field writes without astype copies.
  - Lifted field read through a read-only memory map of the uncompressed npz member (io.npz_member_memmap;
    zip64 checked on a 4.8 GB member) in semantic-fit, build-graph and object-extract. Before, these loaded
    12.9 GB each. The legacy query / instances paths are unchanged (mmap is opt-in).
  - semantic-fit view votes: view_records builds per-view features in Gaussian blocks of at most 1 GB on the
    GPU (before: [n_view, 1024] buffers on the 8 GB GPU); scoring in 200k-row chunks.
  - mcm: no [V, N] arrays (each float64 one was 8.7 GB at 344 x 3.15 M). ViewContributions keeps sparse
    per-view z (float32, support only) spilled to <out>/.mcm_contributions_* (deleted afterwards). Regions are
    turned into CSR blocks as each view is rendered, so the raw signatures are dropped. M holds target rows
    only. Association runs on the columns that target regions touch. Votes stream view by view.
  - mcm_grow geodesic: per-component edge and node ranges plus core-adjacent hard edges are precomputed once
    (before: a full-graph scan per component and per label).
- Unchanged results. Scratch comparisons of the old vs new code, exact equality:
  - mcm association + votes: 48 random cases, both observability modes, dense and streamed + spilled.
  - geodesic_candidates: 80 random graphs.
  - GPU synthetic fixture reproduces M2 / M1 / M3 / joint / mcm_grow coverage exactly.
  New tests: bounded lift accumulation and in-place finalize (bit-identical); lift_view sink (two renderer
  calls differ by ~2e-6 relative, since atomic adds in the transpose are not reproducible, hence a
  tolerance); npz memory map (read-only, compressed fallback); view_records blocks; streamed vs dense MCM.
  Suite 272 OK (2 skipped), legacy 74 OK.
- Not measured: actual tree_01 peak memory, time per stage, and SAM / MCM nnz on tree_01. The run will show
  them in the phase lines.

## 2026-12-18 — Default light 3DGS exports (uncommitted)
Every object-extract (any backend) now also writes `objects/<id>/fruit_only.ply` (final class target_fruit:
object members + unassigned known fruit) and `foreground_only.ply` (target_fruit, leaf, wood). Both hold the
checkpoint's own vertex records, original 3DGS properties only, in checkpoint order, so they load in any 3DGS
viewer. Background and unknown (-1) are excluded. `export.write_gaussian_subsets`; paths, counts and
definitions are in objects.json `gaussian_subsets`. No config key was added, so artifact ids are unchanged.
Tests: export round trip and the GPU fixture. Suite 273 OK (2 skipped), legacy 74 OK.

Note 2026-12-18: the lemons run folder moved to /home/samuelemara/Fruit3DGSpp/results/lemons/semdebug_clean
(earlier entries cite ~/Fruit3DGS/results/lemons/...). Artifact ids are unchanged: input digests hash file
contents, not paths. Absolute paths inside the old records (objects.json fruit_ply, manifest.json) still name
the old folder; they are records only. Checked read-only at the new location: viewer, `latest` resolution and
mcm_grow parent validation. Lemon geometry is /home/samuelemara/Fruit3DGSpp/output/lemons_rgbonly.

## 2026-12-19: six indoor datasets checked; multi-species targets; MCM part-proposal failures

Real runs (results/<scene>/semdebug_clean, geometry output/<scene>_rgbonly, clean RGB training).
I inspected the panels and compared against the loopmap Grounded-SAM masks, which are another model's
output, NOT ground truth. Fruit counts come from looking at the images.

- 2D zero-shot semantics are sound on apricot / avocado / mango / peach. Fruit share of non-mask
  tokens is 0.5–1.7%, AUC 0.95–0.996.
- multifruit2/3 stopped after extract: `--fruit-type fruit` is refused by design (generic prompt).
  Fixed by multi-species targets: `semantic_field.fruit_type` accepts `lemon,apricot,peach` (or a YAML
  list).
  - `fill_prompts` fills every `{fruit}` template once per species.
  - `family_index` gives one prompt group per species. `text_probabilities` pools within a group and
    takes the best group, so a token of one species is not penalised by tau·log(J/J_match) for the
    other species' prompts.
  - One species is bit-identical to before (test), so existing semantic ids are unchanged.
  - Semantic id slug: `species_slug` (`lemon-apricot-peach`); `semantic.json` records `fruit_species`.
  - 2D check (dino.txt text encoded in a scratch folder): multifruit2 (lemon, apricot, peach) finds
    99.6% of mask tokens, with 3.6% of non-mask tokens called fruit. That is about the union of the
    single-species runs (1.0 / 1.3 / 2.3%), mostly over-exposed wall/ceiling.
  - multifruit3 (mango, avocado): 88% of mask tokens found, 1.3% of non-mask.
- Split fruits (peach 1 fruit → 2 objects, mango upper fruit → 2 objects, avocado 1 → 6):
  - The fake fruits are tied with strings and SAM cuts them along the string.
  - With `mcm.local_merge=false` (used in the run commands, copied from the lemons M1 parent) the two
    halves associate consistently across views. They are co-observed with no overlap, so they get a
    `cannot_link` and become two objects.
  - With the default `local_merge=true` (scratch reruns, results not kept): peach 1 object,
    apricot 2/2, mango 1 of 2, avocado 4 objects for 1 fruit (one far from the tree).
- Lower mango lost even with local merge:
  - A partly occluded piece of the same mango (views 4 / 12, own cluster) has a `cannot_link` to the
    view-1 region. The evidence is thin: c_a = 0.20, exactly min_common_fraction.
  - `composite_regions` then marks every region of the mango's cluster ambiguous, so it gets no votes.
  - Not fixed (rule change pending a decision).
- Avocado: dark, mostly under the canopy, little fruit-class coverage. Local merge folds it into the
  leaf region in some views. Not fixed.
- Two growth ids for one apricot input (a7ad09cfbe / ac9f84dc90) come from rerunning the parent under
  the same id. The renderer transpose is not bit-reproducible (~1e-9 differences), so the parent file
  hashes, and with them the child id, change. The results were identical.

## 2026-12-19: `semantic_field.feature_scale` (semantic-fit on the tiled high-res token field)

- Before: semantic-fit always scored the global (scale 1, 16 px tokens) field; `features.scales` > 1 were extracted and lifted but unused by the four-class field.
- New key `semantic_field.feature_scale` (default 1, must be in `features.scales`, zero-shot only). With s > 1 semantic-fit scores the `.local<s>` lifted field with the same text vectors (one frozen token space); `semantic.json` records that `space_id`, so MCM view evidence reads the same maps and `mcm_grow` loads that field. A default of 1 is left out of the semantic digest: existing ids are unchanged.
- Tests: `test_zero_shot_on_a_finer_feature_scale` (synthetic: a swapped `.local2` field decides the classes), `test_feature_scale_must_be_extracted_and_zero_shot`; suite 277 OK (2 skipped). Not yet run on real data.
- Planned real run: tree01, new clean geometry `output/tree01_rgbonly`, `features.scales=[1,4]`, `feature_scale=4`, OUT `/media/samuelemara/Extreme SSD/Fruit3DGSpp_results/tree01_hires`. Prior 4-view diagnostic (Grounded-SAM masks as a reference, not GT): non-mask tokens called apple 64% (s1) -> 32% (s4), AUC 0.935 -> 0.915: expect fewer false apples, not a solved scene.

## 2026-12-20/21: tree01 high-res run failures (drive drop, then OOM in MCM association) and fixes

- 2026-12-20 04:23: the USB results SSD disconnected during the second semantic-fit (kernel: `usb 3-6: USB disconnect`, I/O errors, `lost async page write`). Files written at 04:19 were left 0 bytes (manifest.json, timing.json, provenance/file_sha256.json, a semantic.json). Both lifted fields passed a full zip CRC check. Fix: `io.write_json` is now atomic (temp file + fsync + rename); test `test_write_json_is_atomic`. The SSD dropped 4 times between 2026-12-18 and 2026-12-20, always on port 3-6 at USB 2 speed.
- Semantic fields of the rerun (real, tree01, zero-shot apple, no reference to judge accuracy): 16 px `sem_zeroshot_apple_e4f93e9621` target_fruit 1,513,218 Gaussians; 4 px `sem_zeroshot_apple_e943c6acfa` target_fruit 620,515 (of 3,120,429).
- 2026-12-21 05:26: object-extract (mcm) was OOM-killed (44.5 GB anon RSS) in cross-view association: 144,561 regions, 48,427 confident target regions (~141 / view, ~59k view pairs). `pair_cues` looped over every cross-view region pair in Python and stored every cannot-link as Python floats; `constrained_union_find` / `composite_regions` held them in Python sets.
- Fix (same decisions): `_pair_block` classifies all pairs of a view pair with numpy (rule order of `_classify_pair`); cannot-links are kept only inside connected components of the positive-edge graph (a merge, a composite flag or a transitive violation can only involve such pairs; the dropped count is reported as `cannot_links_between_components`); union-find uses a CSR cannot-link adjacency. The only numeric difference: region-descriptor cosines come from a float32 matrix product, <= ~1e-7 from per-pair `np.dot`.
- Tests: the pre-fix implementation is kept verbatim in `tests/fruit3dgspp/_mcm_reference.py`; `VectorisedAssociationTests` checks equal clusters / ambiguity / composites / edge statuses on 12 random synthetic scenes (kept and dropped cannot-links, blocked edges and composites all occur) and the union-find on 30 random graphs. Suite 280 OK (2 skipped).
- Synthetic benchmark (scratch, not a result): 30 views x 150 target regions, chained worst case (identical descriptors, merged regions): 14 s, 0.6 GB peak, 2.6M cannot-links of which 122k kept. Extrapolated to tree01's view pairs: ~0.5 h. The real run is still pending.

## 2026-12-21 — Multi-scale semantics, relation association, instance affinity, visual debugger (spec `Fruit3DGSpp_CODEX_Multiscale_Semantics_Instance_Affinity_Visual_Debug.md`, uncommitted, base 829806e)

Every new switch is opt-in; defaults reproduce the earlier behaviour and `config.identity_section` leaves a new key at its earlier value out of artifact digests (`INTRODUCED_DEFAULTS`), so existing semantic / object ids are unchanged. Combined opt-in config: `configs/fruit3dgspp/multiscale_affinity.yaml` (copy of region_growth.yaml + new keys); arms launcher: `experiments/fruit3dgspp/run_multiscale_affinity.sh` (not run).

Implemented
- M1 `reasoning/multiscale_semantics.py` + semantic-fit: `semantic_field.feature_scales` (several lifted scales scored with the same text scorer), `fusion_mode` equal | reliability, `view_evidence_fusion` (streamed per-view token evidence as one more source), convex log pool of class-centred logits (sources share tokens: never a product of likelihoods); no evidence -> NaN, never a fake probability. Additive arrays `p_s<s>`, `class_s<s>`, `reliability_*`, `view_*`, `fusion_share`; `semantic.json.fusion` records class changes primary -> fused. Zero-shot only.
- M2 `pipeline.graph_feature_cues`: graph DINO cue over `graph.visual_feature_scales` and `graph.visual_feature_variant` (full | pca<d>, exact latent cosine), cached under `graph/feature_cues/`; ([1], full) = the stored cue. `stage_compress` reads the lifted field memory-mapped; `compression_quality` reports cos quantiles.
- M3 `mcm.proposal_score_mode=direct_and_rendered`: region class = confidence-weighted log pool of the region's own token evidence (purity- and pure-token-count-weighted) and the rendered field; q_rendered / q_direct / disagreement stored per region. `roi_feature_refinement=true` is refused (not implemented).
- M4 `mcm.association_mode=relation_evidence`: kept cannot-links are reclassified DIFFERENT_HARD (2: direct graph contact with a boundary cue share >= hard_boundary_fraction, or not reachable within hard_adjacency_hops), DIFFERENT_SOFT (9: 3D-continuous / thin gap; never vetoes) or negative UNKNOWN (10: weak support). Only status 2 constrains union-find and composites. Known limitation (tested): touching fruits WITHOUT any boundary cue are SOFT, so a composite region can join them (baseline would keep them apart). `mcm.visibility_aware_voting`: non-fruit observations with omega < vote_min_omega vote UNKNOWN; votes now store second cluster, top1 / top2, omega_total, mass_total; `vote_mass_check` in regions_global info.
- M5 `reasoning/instance_affinity.py`: co-membership on stored graph edges from reliable object regions (same_v = sum_k min(m_ik, m_jk); diff_v only over verified (hard) different clusters; unlabelled / ambiguous masks are never negative); a_inst = (S+ + alpha)/(S+ + S- + 2 alpha), r_inst saturating; `mcm.instance_affinity` writes `mcm/instance_affinity.npz`. mcm_grow: `instance_affinity_enabled` (L += lambda r (-log a), hard instance boundary veto = EDGE_CAUSE 6; lambda 0 = parity), `reconcile_cores` (adjacent cores, no verified hard cannot-link, low hard-boundary share, positive pooled evidence, identifiable union shape; no transitive merge across a hard pair; `growth/reconciliation.json`), `grow_supported_unknown` (UNKNOWN Gaussians with fruit argmax + margin, parent non-fruit votes not dominant, one adjacent label, positive instance evidence when enabled; recovered -> target_fruit, origin 3). `growth_origin` codes 0-4 in labels.npz. Seedless candidates stay reported only.
- Section 10 visual debugger: `debug-field` (run_fruit3dgspp.py), `src/fruit3dgspp/debug_field.py` (stage, reuses `mcm_instances.view_regions`, `view_patch_contributions`, `render_channels`), `src/fruit3dgspp/visual_debug.py` (palette, fixed PCA basis with deterministic sign and p1/p99 ranges + hash, binary PLYs, validation, index.html / summary.md), `tools/view_debug.py` (Open3D layers, `--check`). Output written to a partial folder and moved in place only on success (failure -> `<id>.FAILED`); same inputs -> same id, folder replaced.
- Not implemented: M6 contrastive instance field, ROI crop feature refinement, tiled reference, sparse inverted-list candidate generation (E4), localized per-Gaussian composite votes (composites still vote UNKNOWN as a whole), stratified PCA sampling. E8 / E9 not in the launcher.

Tests (2026-12-21): `test_multiscale_affinity.py` (27 CPU tests on synthetic fixtures: fusion parity / missing evidence, view-evidence stats, identity parity, baseline ignores the graph, relation classes, relation mode on a touching pair with composite views (hard vs soft, documented limitation), visibility voting + mass conservation, co-membership same / different / missing / unverified, reconciliation merge / hard block / no transitive merge, lambda_inst=0 parity + veto, unknown recovery vs non-fruit veto and two-label ambiguity, PCA determinism, PLY / PNG validation, view selection); `test_multiscale_affinity_gpu.py` (GPU smoke on the synthetic MCM fixture: all new switches end to end, objects pure, cores kept, debug-field validated and replaced on rerun). Full suite 310 OK (3 skipped: 2 earlier + the inherited baseline test in the GPU subclass). Synthetic only; nothing here measures real accuracy.

Real data actually run
- lemons E0 baseline visuals (2026-12-21, debug-field, memory-capped next to the user's tree01 run): `results/lemons/semdebug_clean/debug/dbg_3b2ca2f733/` (index.html, summary.md), semantic `sem_zeroshot_lemon_4a4c4c6194`, objects `obj_mcm_grow_3d5dacf862` (parent `obj_mcm_3e40d44e8d`). Status DONE, 285 files, 0 validation problems, 353 s, peak 1.2 GB GPU / 5.2 GB RSS. Views: 8 evenly spaced + problem views rgb_001 (direct-vs-rendered disagreement 0.054), rgb_009 (0.048). Rendered-vs-2D token cosine (full field, scale 1): median 0.86-0.89 per view, p10 0.76-0.80, every token covered. Scale 4 and pca128 absent on lemons (reported, not rendered). All point PLYs load in Open3D (`tools/view_debug.py --check`); native fruit / leaf / wood / foreground subsets reload with the checkpoint's properties.
- Looked at (rgb_004): the rendered 3D token PCA reproduces the 2D DINOv3 layout; low cosine / coverage at thin structures (trunk edges, door frame) and the shelf at the image border. Lemons are NOT separated from leaves in the top-3 PCA colours (canopy uniformly teal): feature PCA is no evidence of fruit separability. Fused classes = global (single-scale field). Direct 2D token evidence agrees with the rendered field on the visible lemons. Instances: 3 objects with observed OBBs; the middle lemon's parent core is a small patch extended by growth.
- Bug found and fixed on this run: association panels of extractions whose recorded config predates the new keys took the current yaml's `proposal_score_mode` (captions said "direct+rendered"; the drawn classes were the stored ones, all views matched). Missing keys now take INTRODUCED_DEFAULTS; the lemons folder was regenerated.
- 3D accuracy: NOT_EVALUATED (no independent 3D reference). None of the arms E1-E7 has been run on real data yet; tree01 debug-field not run (the user's tree01 MCM extraction was still running).

### 2026-12-21 (evening): tree01_hires MCM killed after association pass 2 -> association edge memory fix (uncommitted)
- Run `obj_mcm_0ba7ea2024` (mcm.yaml, scales [1,4], field sem_zeroshot_apple_e943c6acfa, regions reg_2f0adac61a; code of 829806e): 344 views in 3 h 49 min, 144,561 regions (48,427 target), 7.42 M edges + 79.39 M kept cannot-links (8.87 M dropped between components), pass 1 30 min, pass 2 25 min, then global OOM kill at 16:17:56 (python anon-rss 40.3 GB; kernel log). No debug run overlapped (debug-field finished 14:39).
- Cause: after pass 2 the 79 M cannot-links' 14 int64 / float64 columns (112 B per edge) existed as per-pair lists, as their concatenation and again concatenated with pass 1, then once more when sorted.
- Fix (mcm_instances.pair_cues / associate / constrained_union_find / write_mcm_diagnostics): pass 2 writes into preallocated final columns; one column at a time is permuted; storage dtypes a / b int32, status int8, score / frac_a / frac_b float64 (read by decisions), other cues float32 (diagnostics only); union-find CSR int32; cannot-link endpoints gathered once; association_edges.npz view / local ids int32.
- Verified: full suite 310 OK (3 skipped); reference parity test now also checks dtypes (float32 cues equal the reference rounded to float32, decisions exact). Synthetic probe (scratchpad, not a result; 2.57 M edges, 2.56 M kept cannot-links): associate peak traced memory 1.01 GB (committed code) -> 0.32 GB, cluster / ambiguous / composite / a / b / status / score identical; union-find on 10 M random cannot-links 0.80 -> 0.40 GB. Linear extrapolation to 87 M edges (estimate, not measured): ~34 GB -> ~11 GB above the 23 GB the run held before association.
- The 3 h 49 min view stage is not resumable (only the per-view contributions spill); a rerun repeats it.

### 2026-12-21 (evening): resumable MCM view stage, debug outputs only with --debug, one debug 3DGS PLY (uncommitted)
- Resumable view stage (mcm_instances: `_view_record`, `open/save/load_view_checkpoint`, `view_checkpoint_dir`, `ViewContributions.add_support / support`): every finished view (records, sparse signature block, contribution support) is pickled atomically to `<out>/objects/.<object_id>.views/view_<v>.pkl`, keyed by the object extraction's input digest (+ MCM_VERSION, camera order, N; other inputs -> folder discarded). A rerun of the same command loads finished views and computes only the rest; the folder is removed when the extraction succeeds. Panel views (--debug) are always recomputed (images not checkpointed). The tree01 run killed on 2026-12-21 ran the old code: it left no checkpoint, so its next run still renders all 344 views once.
- `--debug` (execution.debug, never in an id): without it object-extract writes no mcm/views panels, no objects views/*.png, no graph/roi_edges.ply, no growth graph_edges.npz / PLYs, and semantic-fit no reference token panel. With it, 3 views by default (mcm.export_views / objects.export_views 3). Output-only keys (mcm.export_views, objects.export_views, region_growth.export_debug) are hashed at their earlier values (config.PRESENTATION_KEYS): existing ids unchanged. Launcher: DEBUG=1 passes --debug and runs the E0 / debug arms (DEBUG_VIEWS default 3), otherwise they are skipped.
- debug-field: defaults 3 feature views, 0 held-out (new debug.heldout_views), 0 problem views. ONE `gaussians_debug.ply` = checkpoint 3DGS records unchanged + compact debug columns (field_s<s>_<var>_pca rgb uchar, field_*_compression_err, field_n_views / support / dispersion / fruit_roi, sem_<arr>_class char, sem_p_fruit / status / margin / reliability / class_changed, inst_parent_core / reconciled_core / final / growth_origin / roi / seedless_candidate / score_margin / final_reason) replaces the ~25 per-layer point PLYs; native subsets off by default (debug.native_gaussian_subsets); only line sets stay separate (OBB boxes / centres, affinity edges). Validation reloads it: checkpoint properties equal (NaN-aware), every column equal to its source. tools/view_debug.py colours the centres by any column (N/P column, L layer, B boxes, --column, --check).
- Tests: 313 OK (3 skipped). New: GPU resume test (killed after 3 of 8 views -> rerun computes exactly views 3-7; instance ids, association a / b / status and region classes equal an uninterrupted run; checkpoint removed; no debug files without --debug); CPU tests of the combined PLY (round trip, change detected, out-of-range refused, name clash refused) and of presentation-key digests. Real-data check of the new debug-field not run by me (the user's lemons debug-field was running on the same folder).

### 2026-12-21 (night): per-scene entry point train_fruit3dgspp.py + launchers (uncommitted)
- `train_fruit3dgspp.py` (root, thin; steps in `src/fruit3dgspp/scene_runner.py`): geometry (tools/train_clean_rgb.py when untrained) -> extract -> encode -> lift -> semantic -> proposals -> mcm -> grow, each step a run_fruit3dgspp.py process in its env (loopmap / grounded-sam2 / gaussian_splatting), ids read from the stage's `--result-json`, every step `--resume`; options --steps, --semantic-id, --feature-scales, --semantic-scale, --set, --debug, --images-on-cpu, --dry-run. Log + JSON summary in <out>/logs/train_<scene>_<time>.log(.json). (`train.py` stays the original 3DGS trainer used by the geometry step.)
- New stage `--resume` for semantic-fit and object-extract: a finished artifact with the same input digest is reused, nothing rewritten.
- No launcher scripts: each scene is one explicit `train_fruit3dgspp.py` command (tree01: --feature-scales 1,4 --semantic-scale 4 --semantic-id sem_zeroshot_apple_e943c6acfa --steps proposals,mcm,grow; region cache reg_2f0adac61a reused: its digest depends only on SAM settings, checkpoint and images).
- Why multifruit2/3 had only features: the 2026-12-18 loop gave `--fruit-type fruit`, refused by semantic_classes.fruit_species (error on the terminal only); the 2026-12-19 rerun loop with species lists was never run (all object folders still from 2026-12-18/19 with local_merge=false).
- Checked: dry runs of every scene command; real apricot extract..proposals run (all reused: sem_zeroshot_apricot_1315997631, reg_d308bd9a74); failure path (fruit-type fruit -> encode FAILED, exit 1, error in the log). Tests 315 OK (3 skipped), incl. test_scene_runner.py and resume reuse in the GPU test.

## Background sub-classes ground_floor / sky_roof (2026-12-22, uncommitted)
- `semantic_field.prompts` gains two families, `ground_floor` = [floor, ground, grass] and `sky_roof` = [sky, roof]
  (real orchard: ground / grass / sky; lab: floor / roof). `semantic_field.background_subclasses` (default
  [ground_floor, sky_roof]; [] = the four families only) selects them. "floor" moved out of the background family.
- `reasoning.semantic_classes`: a sub-class is pooled like a class and competes in the same text softmax, then its mass
  is folded into background (background logit = logsumexp of background and sub-class logits). The field and every
  downstream stage stay four-class. Without sub-classes the scores are bit-identical to before.
- semantic-fit logs and records `background_family_text_winners` (per-family text argmax counts) and `background_subclasses`.
- New defaults change every semantic id (prompts are in the digest): encode-classes + semantic-fit must be rerun.
- Real check, apricot (`sem_zeroshot_apricot_1315997631` old vs `sem_zeroshot_apricot_d259609a11` new):
  - Text argmax winners: background 118965, ground_floor 83285, sky_roof 22657.
  - Old to new, Gaussians that became background: 660 leaf, 237 wood, 16 target, 992 unknown.
  - A further 52 target, 571 leaf and 93 wood became unknown. No Gaussian left background.
  - target_fruit 642 -> 574. No ground truth, so whether this is better is not measured.

## 2026-12-24: tree01 MCM returned 0 objects. Cause: int32 overflow in vote() (fixed, uncommitted)
- Run: `obj_mcm_45cfc9c332` / `obj_mcm_grow_530a65096d` on `sem_zeroshot_apple_67084a7cac`, region cache `reg_2f0adac61a`.
  - Time: 8 h 51 min (views 6.2 h, association + voting 2.1 h). No OOM.
  - 144,247 regions, 48,197 of them target (~140 per view; loopmap Grounded-SAM has a median of 54 apple instances per view).
  - 10,990 candidate clusters: 65% single-view, 26% in >= 3 views.
- The decision accepted nothing. Only 446 Gaussians had support_views >= 2 (median 0), even for clusters seen in 61 views.
- Root cause: the region-table CSR indices are int32 (829806e memory change). `vote()` built the keys `ids * C + k`
  and `(ids * C + k) * V + v` in int32; numpy 1.21 keeps int32 when multiplying by a Python int. tree01 has
  N * C * V ~ 3.1e6 * 1.1e4 * 344 ~ 1e13, so the keys wrapped and every cluster vote / support count was scrambled.
- Other scenes: N * C * V <= ~2e8 < 2^31, so they are unaffected.
- Fix: `ids` cast to int64 in `vote()`. Defensive int64 casts in `seeded_region_growth.local_growth`
  (node * K exceeds int32 beyond ~690 objects on 3.1 M Gaussians) and `fruit_objects.fragment_graph`.
  MCM_VERSION "1" -> "2", so no wrapped artifact is reused; every mcm id changes.
- Regression test `test_vote_keys_do_not_overflow_int32`: fails without the cast, passes with it. Suite: 318 OK (3 skipped).
- Vote-derived numbers of the tree01 run (winners, vetoes, unresolved reasons) are invalid. Region and association
  counts come before the vote and stand.

## 2026-12-26: tree01 dispersed apple label -> region-fruit stage (self-trained SAM-region classifier), uncommitted
Reference everywhere below: loopmap Grounded-SAM 2 "apple" masks (`D/masks`, `D/mask_instances`): ANOTHER MODEL'S
OUTPUT, used only to score (user decision 2026-12-26: reference only, never an input). Numbers = agreement with it.

### 2D diagnosis (exploration scripts, scale-4 tokens, cached SAM proposals reg_2f0adac61a)
- Dev views (used to choose settings): frame_00002, 00059, 00125, 00183, 00243, 00301 (sorted index 0, 57, ... 285).
  Test views (checked once, after freezing): frame_00030, 00092, 00153, 00211, 00272, 00329.
- Pixel fruit agreement on dev views:

  | rule | IoU | precision | recall |
  |---|---|---|---|
  | per-token 4-class text argmax (production) | 0.113 | 0.115 | 0.870 |
  | per-token, foreground first (fg vs background, then fruit vs leaf+wood) | 0.115 | 0.117 | 0.870 |
  | SAM region, mean token log-prob, argmax | 0.244 | 0.256 | 0.839 |
  | SAM region, foreground first | 0.248 | 0.260 | 0.839 |
  | dino.txt image embedding of the region crop WITH context (1.5x / 3x) | 0.04-0.05 | ~0.05 | ~0.9 |
  | dino.txt embedding of the MASKED crop (outside grey), argmax / foreground first | 0.299 / 0.326 | 0.415 / 0.491 | 0.516 / 0.493 |
  | masked crop AND region tokens agree | 0.439 | 0.813 | 0.489 |
  | oracle: region labelled by its reference overlap >= 0.5 (proposal upper bound) | 0.864 | 0.959 | 0.897 |

  The proposals are not the bottleneck (oracle 0.86; 93.6% of reference fruit pixels lie in some proposal):
  the region classification is.
- Self-training (logistic regression, class-balanced, L2 C, on region descriptors = pixel-mean token features;
  pseudo labels from the text only):
  - pseudo labels "crop AND token" -> dev IoU 0.687 (P 0.928, R 0.726) at C 0.1, accept 0.8; frozen; test 0.690
    (P 0.912, R 0.739).
  - pseudo labels from tokens only (positive P_fruit >= 0.8, negative <= 0.2), same C / accept: dev 0.664, test
    0.690 (P 0.863, R 0.775). Less stable across C / threshold (e.g. accept 0.5: 0.31 / 0.38) than with crops.
  - foreground first inside the token-only self-training (background regions neither trained on nor called
    fruit): dev 0.668, test 0.693 (+0.004 / +0.003). Small because the text calls only ~3% of tree01 regions
    background; the confusion is fruit vs leaf. Kept on (region_fruit.foreground_first).
  - Built: token-only variant (no extra encoder pass; the crop variant would need ~1 h of dino.txt crops on
    344 views in the loopmap env).

### region-fruit stage (production) and 3D results
- Code: `src/fruit3dgspp/reasoning/region_fruit.py` (region evidence, pseudo labels, class-balanced L2 logistic
  regression on scipy L-BFGS (coefficients equal scikit-learn's in a unit test), smallest-wins painting, probability
  merge), `src/fruit3dgspp/region_semantics.py` (stage), command `run_fruit3dgspp.py region-fruit --semantic-id
  <text field> --region-id <proposals>`, scene-runner step `regionfruit` (after proposals; mcm / grow use the new
  field), config section `region_fruit`. Per-view region evidence cached under
  `semantics/<source>/region_evidence/<region_id>/` (pass 1 on tree01: 33 min, then reused).
- Regularisation per region (`l2_per_region` 3.45e-3 = C 0.1 at the 2899 dev regions): the first production run with a
  FIXED C on 145,722 training regions had ~50x weaker L2 and dropped 2D dev IoU to 0.408 (thr 0.8); per-region L2
  restores dev 0.672 / test 0.690 (2D, 6+6 views).
- 3D agreement (`tools/mask_agreement.py`, hard class render; dev = every 8th view from 0 (43); test = every 8th
  from 4 minus the 6 dev exploration views (42)):

  | field | split | precision | recall | IoU |
  |---|---|---|---|---|
  | sem_zeroshot_apple_67084a7cac (text, 612k fruit Gaussians) | test | 0.127 | 0.863 | 0.124 |
  | sem_regionfruit_apple_153fda8d63 (41k fruit Gaussians) | dev | 0.821 | 0.606 | 0.535 |
  | sem_regionfruit_apple_153fda8d63 | test | 0.842 | 0.589 | 0.530 |

  Old objects obj_mcm_grow_0fcac1226a on test: union IoU 0.106 (P 0.54, R 0.12); instances P 0.17 R 0.06 F1 0.09
  (reference median 52.5 instances per view, prediction 19).
- Lifting ceiling (DIAGNOSTIC ONLY, reference masks lifted with the same transpose and rendered back, dev views):
  IoU 0.592 / 0.552 / 0.484 at rendered share >= 0.3 / 0.4 / 0.5. The region-fruit field (0.535; 0.559 at rendered
  q >= 0.4) is close to it: lift + render of this 3DGS (or the reference's own cross-view inconsistency) limits the
  rendered agreement, not the 2D decisions.
- Tried, not adopted (dev views only): lifting classifier probabilities (best IoU 0.455); size-gated votes (big regions
  cast no vote: 0.520-0.527); second self-training round from the lifted multi-view consensus (2D dev 0.672 -> 0.69-0.70,
  but 3D dev 0.530 vs 0.535; kept as region_fruit.self_training_rounds, default 1).
- MCM with the rendered region-fruit field classified only 9-14 target regions per view (dev views; reference ~54
  apples). New `mcm.proposal_score_mode region_fruit`: the target class of an MCM region comes from the 2D region-fruit
  decisions (share of fruit-decided pixels >= mcm.region_fruit_min_share 0.5). On 3 dev views, 2D instance agreement of
  the MCM target regions: rendered P 0.714 R 0.248 F1 0.368; region_fruit P 0.569 R 0.406 F1 0.474; region_fruit
  without local_merge P 0.533 R 0.485 F1 0.508. The region-fruit decisions painted smallest-wins as instances give F1
  0.543 on the 6 dev views (largest-fruit-wins 0.467).
- Lemons check (settings frozen from tree01; lemons dataset masks, provenance unknown, unverified; the 14
  registered = feature views, no held-out view exists):

  | lemons | semantic P / R / IoU | objects union IoU | instances P / R / F1 |
  |---|---|---|---|
  | text field sem_zeroshot_lemon_3faf360a07, objects obj_mcm_grow_217e859aa0 (rendered) | 0.857 / 0.847 / 0.742 | 0.659 | 0.52 / 0.68 / 0.59 |
  | sem_regionfruit_lemon_8c11909b93, objects obj_mcm_grow_909e385370 (rendered) | 0.964 / 0.763 / 0.742 | 0.648 | 0.49 / 0.63 / 0.55 |
  | sem_regionfruit_lemon_8c11909b93, obj_mcm_grow_e1b5000478 (mcm.proposal_score_mode region_fruit) | same | 0.641 | 0.46 / 0.61 / 0.52 |

  4 objects in all three; 38 reference instance-views, so the F1 differences are 2-3 matches. region-fruit does not
  hurt lemon pixels (same IoU, more precise); mcm region_fruit mode stays opt-in (tree01 only).

## 2026-12-26 (later): hierarchical threshold detection (`semantic_field.decision: threshold`)

User design: Grounded-SAM logic in 3D on the lifted feature field: foreground first ("{fruit} tree", "fruit tree",
"tree", "plant" against background + ground/floor + sky/roof), then on the foreground each plant class detected
where its own one-vs-rest confidence passes its own threshold; nothing detected -> unknown (no best-fit labelling).
Code: `reasoning/threshold_detection.py` (pure; tests `test_threshold_detection.py`, synthetic fixtures),
`semantic-fit` branch in `object_extraction.py`, config `semantic_field.decision` / `semantic_field.detection`
(defaults keep the old argmax ids: INTRODUCED_DEFAULTS). Confidence c = sigmoid(margin / tau), tau = 1/100 (dino.txt),
so t = 0.99 is a similarity margin of 0.046. Opt-in; default stays argmax.

All numbers: agreement with the loopmap Grounded-SAM masks (another model's output, not ground truth).

- Gaussian level, tree01 (lifted reference, all views, in-sample diagnostic): fruit - max(leaf, wood) AUC 0.986 (raw
  apple cosine 0.846); reference-apple p10 margin 0.049, non-apple p99 0.021; argmax (margin 0) labels ~10 % of the
  2.2 M non-apple Gaussians apple -> the dispersed label.
- tree01 field `sem_zeroshot_apple_03b3b3222d` (fg 0.5, fruit 0.99, leaf/wood 0.9): 43,423 fruit, 553,523 background,
  526,646 leaf, 22,856 wood, 1.97 M unknown. Rendered, 20 dev views: P 0.771 R 0.613 IoU 0.519 (argmax 0.124,
  region-fruit 0.535 on 43 dev views; lift ceiling 0.48-0.59). Sweep fruit 0.9/0.95/0.98/0.99/0.995/0.997:
  IoU 0.398/0.467/0.512/0.519/0.516/0.501. Foreground step: no effect on fruit (0.519 with and without; fg 0.8-0.95:
  0.518), it removes 554 k background Gaussians.
- lemons field `sem_zeroshot_lemon_9083f85d09` (14 views, all): fruit 0.5/0.6/0.7/0.8/0.9/0.95/0.98/0.99 -> IoU
  0.553/0.629/0.696/0.712/0.710/0.676/0.604/0.521; argmax text field 0.742. A fixed threshold does not transfer:
  dino.txt similarities are not calibrated across scenes (tree01 best 0.99, lemons best 0.8). A per-scene 1D Gaussian
  mixture on the margin does not give usable thresholds (fruit mode ~1.5 % of the foreground).
- 2D MCM target regions on 3 dev views (instance F1): threshold field rendered 0.421, rendered + no local merge 0.484
  (region_fruit mode 0.508); region_min_known 0.2/0.1/0.05: 0.492/0.469/0.408; SAM regions by detected-fruit share
  0.40-0.45. ORACLE (SAM proposals classified by the reference itself, diagnostic): F1 0.647-0.673 -> the automatic
  SAM proposals bound any region-based instance step on these views.

### tree01 objects (43 dev views, every 8th from 0)

| objects | union IoU (P / R) | instance P / R / F1 | pred / ref per view |
|---|---|---|---|
| old `obj_mcm_grow_0fcac1226a` (text argmax) | 0.115 (0.51 / 0.13) | 0.15 / 0.06 / 0.087 | 21 / 56 |
| `obj_mcm_90478af6e6` (region-fruit, region_fruit mode, no local merge) | 0.149 (0.92 / 0.15) | 0.41 / 0.10 / 0.158 | 13 / 56 |
| `obj_mcm_grow_cb4a03c765` (+ grow) | 0.195 (0.90 / 0.20) | 0.42 / 0.11 / 0.174 | 13 / 56 |

MCM bottleneck: 20,921 target regions -> 4,898 clusters -> 139 objects; of 41 k fruit Gaussians 23.6 k unresolved
"insufficient support" (median informative vote fraction 0.43 < min_vote_informative 0.5). Re-deciding the stored
votes (production `decide`, dev): informative 0.3/0.2/0.1/0.0 -> F1 0.187/0.196/0.202/0.200, union IoU
0.188/0.203/0.223/0.231 (no setting adopted yet). The association, not the decision, is the larger limit (~200
clusters with >= 30 Gaussians and >= 2 voting views).

Threshold-field objects, finished (`obj_mcm_a38aa34099` -> grow `obj_mcm_grow_d843e2c34a`, rendered mode, local merge
off; 43 dev views): union IoU 0.185 (P 0.907 R 0.188), instances P 0.401 R 0.097 F1 0.157, 13 / 56 per view: no
better than region-fruit (same MCM bottleneck).

## 2026-12-27: one labelled reference view drives fruit / leaf / wood detection (`detection.fruit_source: reference`)

User request: use the fruit positions of ONE view as the reference for fruit, leaf and trunk finding. No human
annotation exists for tree01; the reference is the loopmap Grounded-SAM 2 mask of one view (unverified model output),
lemons the dataset's own mask (provenance unknown). The reference view is never scored.

Method (`reasoning/reference_detection.py`, stage `object_extraction._reference_detection`, pure parts tested in
`test_reference_detection.py` on synthetic fixtures): the mask is lifted onto the Gaussians with the exact transpose
render (visible: weight >= 0.5 px; fruit / non-fruit: >= 0.9 of the weight on fruit / non-fruit pixels). Fruit
detector = class-balanced logistic regression on the lifted unit features; its C and its fruit share rho (of the
reference-visible foreground) chosen by 4-fold block cross-validation (8x8 blocks, fold = id % 4) of the RENDERED
decision against the mask, on the reference view only; refit on all; threshold = same share. Leaf / wood /
background = 3-class logistic regression on reference non-fruit Gaussians labelled by the text threshold detector
(singleton reference labels win where present); detected at p >= 0.9, else unknown. Foreground step = text (as
before). Opt-in: `train_fruit3dgspp.py --reference-image I --reference-label L --reference-source S`.

Scratch exploration first (same production functions; tree01 scale-4 field, 43 dev views, reference left out):
- prototypes (k-means) are much weaker than the logistic regression (IoU 0.31 vs 0.54 on frame_00182).
- threshold from one view's validation blocks (Gaussian level) is unstable: frame_00182 / 00044 / 00314 -> IoU
  0.542 / 0.400 / 0.483; with the right threshold (diagnostic dev sweep) 00044 reaches 0.540: the features are fine,
  the one-view calibration is the problem. frame_00044's validation blocks hold only 4,159 apple pixels.
- rendered calibration on held-out blocks fixed the threshold but not the C choice (00044 picked C 10 -> 0.352).
- 4-fold block CV of the rendered decision (adopted): tree01 frame_00182 / 00044 / 00314 -> IoU 0.538 / 0.533 /
  0.535 (all chose C 0.01-0.1, share 0.025-0.035); text threshold field 0.521, region-fruit 0.535, text argmax 0.12.
  lemons rgb_008 (13 other views) -> 0.757; region-fruit 0.731, text threshold (0.99) 0.501, text argmax 0.742.
- Production run, lemons (`sem_registered_view_lemon_fe7082b794`, tools/mask_agreement.py, 13 views without rgb_008):
  P 0.877 R 0.852 IoU 0.761 (C 0.01, share 0.050, CV IoU 0.821, 2,620 fruit Gaussians).
- Production run, tree01 (`sem_registered_view_apple_c0b2a22748`, reference frame_00182, 43 dev views): P 0.831
  R 0.605 IoU 0.538 (C 0.1, share 0.030, CV IoU 0.637, 34,480 fruit / 1.79 M leaf / 42 k wood / 567 k background /
  686 k unknown Gaussians). MCM + grow on it launched 2026-12-27 01:20 (rendered mode, local merge off).
- No leaf / wood reference exists: their detections are not evaluated.

- Objects on the reference-view field (tree01, `sem_registered_view_apple_c0b2a22748` -> MCM `obj_mcm_315c2e028e`
  -> grow `obj_mcm_grow_735e31df34`, mcm.local_merge=false; 100 objects). Dev, 43 views, frame_00182 excluded
  (`agreement/dev__obj_mcm_grow_735e31df34.json`): union P 0.901 / R 0.266 / IoU 0.259; instances P 0.462 /
  R 0.138 / F1 0.212, 16 objects per view (reference 56), 58 merges, 2 splits. Best objects so far (region-fruit
  + grow 0.195 / 0.174, text threshold 0.185 / 0.157) but recall is still the limit.

## 2026-12-27: contrastive instance backend (replaces MCM association by default)

Problem (viewer, user): most fruit Gaussians end in no object. tree01 MCM: 9,860 confident fruit regions over 344
views but only 9,036 accepted cross-view links (~342k pairs "unknown" for too little shared support, 42,754 blocked
by cannot-links) -> 100 objects; multifruit2: 508 positive links blocked by cannot-links vs 136 accepted -> 2 objects.

Method (`reasoning/contrastive_instances.py`, object-extract `--backend contrastive`, settings
`contrastive_instances`): one unit 16-d feature per Gaussian, rendered with the full-contributor feature rasterizer
and trained with multi-positive InfoNCE on pixels labelled by the smallest cached SAM proposal covering them (fruit
pixels oversampled 70 %); then target-fruit Gaussians linked within 5 x their median NN distance when
cos >= 0.7, components >= 20 Gaussians. Optional 3D kNN term (`lambda_3d`, default 0, not yet evaluated).
Features saved as `contrastive_features.npz`. Runner step `instances`; DEFAULT steps of train_fruit3dgspp.py are now
geometry, extract, encode, lift, semantic, proposals, instances (regionfruit / mcm / grow opt-in via --steps).

Dev results (scratch scripts, agreement with Grounded-SAM masks, not ground truth):
- multifruit2 (dev = even views, 10): MCM+grow F1 0.396 / union IoU 0.328 (2 objects); proximity only (radius 5x)
  0.466 / 0.764; contrastive (4000 steps) radius 5x cos 0.7: F1 0.829 / IoU 0.772 (10 objects, 3 merges).
  Average-linkage agglomerative on the features: best F1 0.372 (over-splits), rejected.
- tree01 (43 dev views): MCM+grow 0.212 / 0.259 (100 objects); proximity only r=0.01: 0.262 / 0.492;
  contrastive (2064 steps) radius 5x cos 0.7: 0.279 / 0.482 (225 objects, 164 merges). Touching apples still merge
  on tree01; longer training not yet measured (the default 4000 steps run is the full-run result).
- Test views not scored yet (tree01 test, multifruit2 odd views).
Full run of all 8 scenes launched 2026-12-27 ~14:30 with the default steps.

### 2026-12-27: full run of all 8 scenes (default steps, contrastive instances), all DONE

| scene | object id | objects | fruit Gaussians assigned |
|---|---|---|---|
| apricot | obj_contrastive_2889849bdd | 2 | 472 / 574 |
| avocado | obj_contrastive_d607e08510 | 18 | 2,994 / 4,816 |
| mango | obj_contrastive_c465098669 | 3 | 1,686 / 2,467 |
| peach | obj_contrastive_e0b56802d0 | 1 | 984 / 1,512 |
| multifruit2 | obj_contrastive_dcae69d40d | 15 | 6,012 / 9,080 |
| multifruit3 | obj_contrastive_9ac41a2cac | 11 | 4,829 / 7,248 |
| lemons (reference rgb_008) | obj_contrastive_29f2a2c164 | 5 | 1,709 / 2,620 |
| tree01 (reference frame_00182) | obj_contrastive_64fe2331b1 | 219 | 26,342 / 34,480 |

Scores (agreement with Grounded-SAM masks):
- tree01 dev: F1 0.270 / union IoU 0.480 (MCM+grow 0.212 / 0.259), 163 merges; same as the prototype.
- multifruit2 (refit semantic field with ground/sky prompts, 76b75426ab): dev F1 0.712 / IoU 0.771, test (odd
  views) F1 0.684 / IoU 0.750 (MCM+grow test 0.340 / 0.307). On the old field 05a660f1f3 the production step gives
  dev 0.749 / 0.776 (15 objects), so the field change costs ~0.04.
- CORRECTION: the prototype's 0.829 was the best cell of a 15-setting dev grid whose neighbours were 0.50-0.71
  (r5 cos 0.5: 0.50, cos 0.8: 0.67); it overstated the method. Rerun with the same settings gives ~0.75. The F1 is
  sensitive to min_cos: the clustering rule is fragile and is the next thing to fix (also tree01 merges).

## 2026-12-28: multi-view contrastive clustering backend `contrastive_mv` (opt-in, uncommitted)

Spec `Fruit3DGSpp_CODEX_Multiview_Contrastive_Clustering.md`; full report with every arm, command and id:
`notes/fruit3dgspp_multiview_clustering_report.md`.

- New backend: adaptive local graph + exact multi-view SAM pair evidence + calibrated signed affinity
  (cosine, adaptive distance, multi-view) -> signed cores, competitive growth, refinement. Arms E0-E5; E1
  reproduces the `contrastive` baseline exactly. Debug: `debug-field --object-id X --compare-object-id Y`
  adds the `contrastive/` layer.
- Declared deviations (dev-selected): embedding support gate 5, EM prior shift of the costs (skipped when
  calibration falls back), `fallback_partition: adaptive_cc` when there is no DIFFERENT evidence (lemons,
  synthetic fixture), core prototype gate 0.3. Selection rule fixed before the matched tree01 arms were scored.
- Test views (Grounded-SAM masks, proxy only), baseline -> pick: tree01 F1 0.270 -> 0.322 (IoU 0.476 -> 0.509),
  multifruit2 0.684 -> 0.763 (IoU 0.750 -> 0.731), lemons 0.632 -> 0.909 (IoU 0.648 -> 0.696).
- tree01 still merges touching apples (170 merges on dev); on tree01 alone EM with gate 0.7 was better (0.357
  vs 0.327 dev). E5 only on multifruit2 (0.769, below E4 0.833); E6 not implemented.
- Runner default unchanged (`instances`); step `instances_mv` runs the new backend. Tests: 368 OK, 2 skipped.

## 2026-12-29: review of 14f32dd (contrastive_mv) checked, fixes measured (uncommitted)

All five review claims hold in the code (details and numbers: `notes/fruit3dgspp_multiview_clustering_report.md`
section 11). Added: attachment over lifted / same-pass hard links with full-graph verification (always on), and
opt-in `negative_parent_scope`, `cost_prior_scope`, `prior_consistency`, `split_on_different`, plus
`contrastive_mv.signed_route` (CPU-testable signed branch). Arms B0-B4 / S2-S4 on dev (rule declared first): none
improves the mean; fruit-level parent scope helps tree01 (+0.010) but splits multifruit2 fruits (-0.109); the
shifted model everywhere over-segments multifruit2. Pick by the rule: S2 (tie with B0); test identical to the
previous pick (tree01 0.323, multifruit2 0.763, lemons 0.909). Dev diagnostic with proxy edge labels from the
reference masks: 84 % of tree01 merge edges carry no reliable pair evidence and the embedding barely separates
touching apples (merge-edge cosine median 0.39), so the bottleneck is evidence / features at contacts, not the
partition. B5 (multi-view embedding on tree01) not run.

## 2026-12-29 (later): contact-aware instance refinement (opt-in, uncommitted)

Spec `Fruit3DGSpp_CODEX_Contact_Aware_Instance_Refinement.md`; full report with every id, table and command:
`notes/fruit3dgspp_contact_refinement_report.md`. Scores are agreement with Grounded-SAM masks (not ground truth).

- New, all opt-in (defaults keep every artifact id): conservative / interior pair evidence
  (`contact_refine.evidence_mode`), interior anchors and a verified local contact split (`contact_refine.enabled`),
  an independent embedding stage `run_fruit3dgspp.py train-instance-field` (optional runner step `instance_field`),
  anchor pairs and boundary-aware 2D negatives in embedding training, hard-constrained fallback components, a
  full-graph hard audit on every route, a contact debug sub-layer in `debug-field`, `tools/contact_diagnosis.py`
  and `tools/edge_reference_labels.py` (evaluation only).
- M0 (tree01): 84 % of the edges joining two touching apples carry no reliable evidence, but 80 % have a view where
  both sides are interior anchors of distinct SAM proposals.
- tree01 dev F1 / IoU / merges: R0 0.327 / 0.512 / 170; R4 (interior evidence + split) 0.355 / 0.509 / 119;
  R6 (R4 + B5 embedding) 0.358 / 0.495 / 111. R6 is the only arm meeting the predeclared tree01 targets and the
  multifruit2 / lemons guards; R7 (anchor-pair embedding) fails the multifruit2 F1 guard (-0.050).
- Frozen test views (regression only): tree01 R0 0.322 -> R6 0.345 F1 (IoU 0.510 -> 0.495, merges 174 -> 123);
  multifruit2 F1 -0.017, IoU +0.063; lemons unchanged (refinement skipped, calibration FALLBACK).
- The gain is modest and near the differences between arms; runner default unchanged (B0).
