# Handoff: context and memory of the Fruit3DGS++ session (2026-12-17)

For a new Claude session working in `/home/samuelemara/Fruit3DGS`. Read this first, then
`docs/fruit3dgspp_implementation_status.md`, which is the detailed log of all Fruit3DGS++ work,
with follow-ups (b), (c) and (d) from this session.

## 1. Standing rules from the user (mandatory)

1. **Don't launch runs; give the commands.** The user runs training, experiments, measurement tools and git themselves. Write the exact command (env, PYTHONPATH, paths) and stop.
   - Allowed without asking: quick read-only checks, unit tests, `--dry-run`.
   - An explicit "run …" authorises that run only.
2. **Never list Claude or any AI as an author.** No co-author, committer, trailer or session link in git. Never bypass hooks, never rewrite history, never force-push.
3. **Do not commit or push** unless the user explicitly asks.
4. **No top-K contributors.** Only full-contributor rendering and lifting (`render_feature_field` / renderer transpose). Drop any top-K arm a spec lists, and say it was removed by user decision.
5. **Debug from evidence.** "Do not fuck around. Run a debug test, without hypothesis": reproduce, then look at the actual values.
6. **Scientific integrity** (global CLAUDE.md):
   - no fabricated, cherry-picked or tuned-on-evaluation results;
   - report negative results;
   - keep synthetic and real evidence apart;
   - no threshold tuning on evaluation or reference masks.
7. **Leave `instance_embedding_clustering.py` alone** (user work in progress). Keep the default densification strategies.
8. **Don't move or restore the trashed results without the user's approval** (see §5).
9. **Code style** (global CLAUDE.md):
   - docstrings everywhere;
   - reuse existing functions;
   - thin entry points, with the implementation in `src/`;
   - diagnostics go in `tools/` and `tests/`.
10. **Use they/them for the user. Keep their email private.** Never log or share signed download URLs (Meta dino.txt links are temporary credentials).
11. **The user writes tersely and with typos.** Infer intent; they get angry when work is redone or launched without being asked.

## 2. Persistent memory notes (`~/.claude/projects/-home-samuelemara-Fruit3DGS/memory/`)

- **give-commands-not-run:** rule 1 above (set 2026-12-09).
- **no-topk-contributors:** rule 4 above (set 2026-12-16).
- **openmp-open3d-torch-conflict:** in the `gaussian_splatting` env, Open3D's libgomp and torch's OpenMP clash, which intermittently gives NaN in torch CPU backward after the export tests. Always run the suite with `OMP_NUM_THREADS=1`. Not an algorithm bug.
- **semantic-densification-edge-only:** semantic edge splitting (`--densify_sem_threshold`) was tried and removed on 2026-12-11.
  - It made IoU worse at every threshold (0.714 / 0.769 / 0.747 vs a 0.803 baseline).
  - Don't re-propose it.
  - Don't propose multi-view agreement filtering either: the user rejected it.

## 3. Environments and commands

- **Legacy env** (`~/miniconda3/envs/gaussian_splatting/bin/python`, py3.7, torch 1.13): rendering, lift, observe, query, instances, visualize, evaluate, semantic-debug. Needs `PYTHONPATH=.:src:submodules/diff-gaussian-rasterization`.
- **Modern env** (`~/miniconda3/envs/loopmap/bin/python`, py3.12, torch 2.8): DINOv3 / dino.txt for `extract`, `encode-text` and `encode-classes`. It has no plyfile and no torchvision.
- **Tests:**
  ```bash
  OMP_NUM_THREADS=1 PYTHONPATH=.:src:submodules/diff-gaussian-rasterization \
    ~/miniconda3/envs/gaussian_splatting/bin/python -m unittest discover -s tests/fruit3dgspp
  ```
  - Last result: 143 tests, 141 OK, 2 opt-in skipped.
  - The real dino.txt tests run only with `FRUIT3DGSPP_REAL_DINOTXT=1` in loopmap.
  - Legacy suite: `-s tests -p "test_*.py"` (74 OK last time).
- **Lint:** `~/miniconda3/bin/ruff check --select F --target-version py37 src tools run_fruit3dgspp.py tests/fruit3dgspp`.
- **Entry point:** `run_fruit3dgspp.py <command>`, with one stage per command; the docstring lists the commands and which env each needs.
  - `--set a.b=v` is repeatable.
  - `--dry-run` validates the config and paths and executes nothing.
- **Data:**
  - Dataset `D=/home/samuelemara/deep-image-matching/samuele/lemons_2026-02-19_positions`.
  - Checkpoints: `output/lemons_rgbonly` (clean RGB-only, 321,426 Gaussians) and the mask-trained replay.
- **dino.txt assets:**
  - Weights: `~/.cache/torch/hub/checkpoints/dinov3_vitl16_dinotxt_vision_head_and_text_encoder-a442d8f5.pth`, verified.
  - BPE vocabulary: `~/.cache/fruit3dgspp/dinov3/bpe_simple_vocab_16e6.txt.gz`.
  - `language_patch_source: backbone` is identical to the raw DINOv3 visual space (cosine 1.00000), so text queries read the lifted visual field.
- **Disk:** the local disk is nearly full (about 5.8 GB free). The external SSD `/media/samuelemara/Extreme SSD` is exFAT (no symlinks) with about 1.4 TB free.

## 4. Work done this session (details in the status doc)

- **dino.txt unblocked:**
  - weights downloaded and checked;
  - `tools/check_language_model.py`, with parity against the official notebook of 0.998 / 0.999.
- **Ablation arms run on both checkpoints, with evaluation.** Reference = Grounded SAM 2 masks, UNVERIFIED, 2D on the 14 training views.
  - Best: E1_argmax (global scale, no diffusion, connected components).
    - Semantic IoU: 0.765 (replay) / 0.761 (clean).
    - Instance F1: 0.739 / 0.707.
  - At the spec margin of 0.10, E1 finds no seeds. That is a negative result; the margin peaks at 0.081.
  - Diffusion with argmax seeds over-expands: refined IoU ≈ 0.3.
  - E5–E7 are identical. The signed partition is worse.
- **Registration audit** (`tools/inspect_registration.py` → `results/lemons/registration_report/`):
  - Only 14 of the 24 images are in COLMAP `sparse/0`. That is a registration failure, not loader filtering.
  - View-graph components: 14 / 6 / 3 / 1.
  - Visual observation, not tested: registered views are upside down; excluded ones are upright or rotated 90°; the matcher had `upright: null`.
- **Per-checkpoint reports:** `tools/summarize_evaluation.py` → `results/lemons/evaluation_reports/{clean_rgbonly,replay_masktrained}.md`, 16 configurations each.
- **Held-out view evaluation implemented, not run:**
  - `src/fruit3dgspp/views.py`; config keys `views.holdout` / `holdout_every` / `holdout_offset`; `_load_geometry(split=...)`.
  - Proposed split: `views.holdout_every=4 views.holdout_offset=2`, which holds out rgb_002, rgb_006 and rgb_011.
  - It needs about 10–14 GB per checkpoint.
- **3-class semantic debugger** (spec `Fruit3DGSpp_3Class_Semantic_Debugger_Spec.md`): implemented and tested on synthetic fixtures. NOT YET RUN on real data.
  - Files:
    - `src/fruit3dgspp/reasoning/semantic_debug.py`;
    - `src/fruit3dgspp/semantic_debugger.py`;
    - `configs/fruit3dgspp/semantic_debugger.yaml`;
    - `experiments/fruit3dgspp/run_semantic_debugger.sh`;
    - `tests/fruit3dgspp/test_semantic_debugger.py`.
  - Commands: `encode-classes` (modern env) and `semantic-debug` (legacy env, `--field-id direct|optimized|distilled`).
  - τ defaults to dino.txt's trained temperature, 1/exp(logit_scale).
  - Command the user was given:
    ```bash
    D=/home/samuelemara/deep-image-matching/samuele/lemons_2026-02-19_positions \
    G=output/lemons_rgbonly OUT=results/lemons/semdebug_clean \
    bash experiments/fruit3dgspp/run_semantic_debugger.sh
    ```
    About 1.8 GB on disk; logs in `$OUT/logs_semantic_debugger/`.

## 5. Open items and decisions waiting on the user

1. **Semantic debugger results.** After the user's run:
   - read `results/lemons/semdebug_clean/semantic_debugger/summary/` (README.md, class_histogram.json, consistency_stats.json, view_stats.json) and the `views/*/panel.png` images;
   - then report as the spec's "Final deliverables" section asks: coherence per class, failure modes, and an explicit answer to *"Does the lifted feature field look 3D-consistent enough to proceed to instance-level reasoning?"*
2. **Trash incident.**
   - `Fruit3DGS/results` was moved to the desktop trash at 2026-12-17 22:49:47 by a desktop or editor delete, not by Claude.
   - It is at `~/.local/share/Trash/files/results` (38 GB): contrastive_field_replay, contrastive_field_clean, contrastive_field_text, reference_gsam2, replay_sig30k, replay_sig30k_v2.
   - The user has NOT yet said whether to restore it. Don't restore or delete it without approval.
   - The Grounded SAM 2 reference (`reference_gsam2`) is in there; the debugger's optional `REF=` needs it.
3. **Held-out runs.** Not run; they need disk space (the SSD is possible) and the user's go-ahead.
4. **Known limitation:** the E6 / E6U runs rewrote the distilled field with an identical trajectory; this is documented in the status doc.

## 6. Git state

- Nothing from this work is committed. Untracked: `src/`, `configs/`, `experiments/`, `tests/fruit3dgspp/`, `tools/*`, `run_fruit3dgspp.py`, `docs/fruit3dgspp_implementation_status.md`, the spec .md files, `results/`.
- The modified legacy files (`scene/*`, `arguments/__init__.py`, `filter.py`, `utils/rgb_masking.py`, `instance_embedding_clustering.py`, …) predate this session or are the user's work. Don't touch or commit them unasked.
