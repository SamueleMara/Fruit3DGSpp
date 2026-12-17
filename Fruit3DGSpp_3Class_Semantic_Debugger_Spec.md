# Fruit3DGS++ — 3-Class 3D Semantic Debugger (Codex Implementation Spec)

## Objective

Implement a **3-class semantic debugging pipeline** to visually verify that the lifted DINO/DINOv3 Gaussian feature field is **3D-consistent** before any instance-level reasoning.

The three semantic classes are:

- **fruit**
- **leaf**
- **branch**

This debugger must answer the following question:

> After projecting image features onto the 3D Gaussians, do the Gaussians carry semantically meaningful and cross-view consistent information in 3D?

This task is **strictly before** instance discovery, OBB refinement, grasp reasoning, or advanced contrastive learning.

---

## Binding constraints

Codex must follow these constraints.

1. **Use the existing LoopMap-based RGB-only pipeline assumptions.**
   - unordered RGB images
   - estimated and then frozen cameras
   - no measured depth
   - no 2D masks for training

2. **Do not modify or break existing working Fruit3DGS++ stages.**
   Reuse the current codebase and outputs whenever possible.

3. **Do not implement instance separation in this task.**
   The goal is semantic debugging only.

4. **Do not fine-tune DINO/DINOv3 foundation models.**
   Use the already available extracted/lifted features.

5. **Do not require manual annotations for the core debugger.**
   If evaluation-only references already exist, they may be used only as optional diagnostics.

6. **Do not commit or push anything.**

---

## What this task must produce

Codex must implement a **3-class semantic debugger** that:

1. computes per-Gaussian semantic scores for **fruit / leaf / branch**;
2. renders these semantics back into all available views;
3. exports 3D visualizations and 2D overlays;
4. computes cross-view semantic consistency diagnostics per Gaussian;
5. provides easy-to-inspect outputs for visual debugging.

---

## High-level pipeline

```text
existing lifted Gaussian features
    ↓
text prompt encoding for fruit / leaf / branch
    ↓
per-Gaussian 3-class scores
    ↓
3D semantic field diagnostics
    ↓
2D rerendered semantic overlays
    ↓
cross-view consistency analysis
    ↓
visual and numeric debugging outputs
```

---

## Reuse existing code

Codex must inspect the current Fruit3DGS++ implementation and **reuse** the following if already implemented:

- feature extraction
- lifted Gaussian features
- per-view Gaussian observations, if available
- text encoder loading
- query infrastructure
- Gaussian rerendering utilities
- experiment/config launcher

Do **not** rewrite those components unless necessary.

---

## Semantic classes and prompts

Implement support for exactly three classes.

### Class 1 — fruit
Use a prompt ensemble such as:

- `fruit`
- `lemon fruit`
- `a fruit growing on a tree`

### Class 2 — leaf
Use a prompt ensemble such as:

- `leaf`
- `a green leaf`
- `tree leaf`

### Class 3 — branch
Use a prompt ensemble such as:

- `branch`
- `tree branch`
- `woody branch`

Codex may add minor prompt variants only if done consistently and documented.

For each class, aggregate the prompt family into a single normalized class embedding.

If the current code already supports prompt ensembles, reuse that implementation.

---

## Core computations

## 1. Per-Gaussian semantic scores

For each Gaussian `i`, using its lifted feature vector `f_i`, compute cosine similarity against the class text embeddings.

For classes `c in {fruit, leaf, branch}`:

\[
s_i^c = \cos(f_i, t_c)
\]

Then compute normalized 3-class probabilities:

\[
p_i^c = \frac{\exp(s_i^c / \tau)}{\sum_{c'} \exp(s_i^{c'} / \tau)}
\]

Requirements:

- make temperature `tau` configurable;
- save raw cosine scores and normalized probabilities;
- save the winning class per Gaussian.

Outputs per Gaussian:

- `score_fruit`
- `score_leaf`
- `score_branch`
- `prob_fruit`
- `prob_leaf`
- `prob_branch`
- `predicted_class`

---

## 2. Per-Gaussian confidence and entropy

Compute:

### Confidence
\[
q_i = \max_c p_i^c
\]

### Entropy
\[
H_i = -\sum_c p_i^c \log(p_i^c + \epsilon)
\]

These must be exported and visualized.

---

## 3. Per-view semantic observation consistency

If per-view Gaussian observations already exist, reuse them.
If not, Codex must add a lightweight mechanism to evaluate semantics per Gaussian observation from each image.

For Gaussian `i` and supporting image/view `k`, compute observation-level class probabilities:

\[
p_{ik}^c
\]

Then compute:

### Class agreement rate
Let the Gaussian-level class label be:

\[
\hat c_i = \arg\max_c p_i^c
\]

Then:

\[
A_i = \frac{1}{|V_i|} \sum_{k \in V_i} \mathbf{1}[\arg\max_c p_{ik}^c = \hat c_i]
\]

### View count
`num_views_i = |V_i|`

### Margin per view
Compute winning-minus-second-best margin per observation.
Also compute mean and variance of that margin across views.

Required exported diagnostics per Gaussian:

- `num_views`
- `agreement_rate`
- `mean_margin`
- `var_margin`

Optional but recommended:

- per-class variance across views
- weighted agreement using observation weights

---

## 4. Rerender semantic field into 2D views

For every available camera/view, rerender the 3-class semantic field from the Gaussians back into the image.

For each pixel `p` in image `k`, compute class probabilities:

\[
\hat P_k^c(p) = \sum_i \beta_{ki}(p) p_i^c
\]

Also compute:

- hard class map
- confidence map
- entropy map

Required outputs per image:

1. `semantic_overlay.png`
2. `semantic_hard_labels.png`
3. `fruit_prob.png`
4. `leaf_prob.png`
5. `branch_prob.png`
6. `confidence.png`
7. `entropy.png`

The overlay should be easy to inspect visually.

Suggested class colors:

- fruit: yellow/orange
- leaf: green
- branch: brown

Use a **scene-wide fixed color range** for continuous maps, not per-image rescaling.

---

## 5. 3D visualization exports

Codex must export easy-to-open 3D debug files.

At minimum create:

1. `hard_labels_3d.ply`
   - Gaussians/points colored by winning class.

2. `confidence_3d.ply`
   - colored by confidence.

3. `entropy_3d.ply`
   - colored by uncertainty.

4. `consistency_3d.ply`
   - colored by agreement rate across views.

5. `view_support_3d.ply`
   - colored by number of supporting views.

If direct Gaussian export is difficult in PLY, use Gaussian centers as points while preserving per-Gaussian IDs and attributes.
Document exactly what is exported.

---

## 6. Numeric debug table

Export a machine-readable table for all Gaussians.

Preferred formats:

- `.csv` for easy inspection
- `.npz` or `.pt` for full precision arrays

Required columns/fields:

- `gaussian_id`
- `x, y, z`
- `score_fruit, score_leaf, score_branch`
- `prob_fruit, prob_leaf, prob_branch`
- `predicted_class`
- `confidence`
- `entropy`
- `num_views`
- `agreement_rate`
- `mean_margin`
- `var_margin`

Optional:

- support weights
- feature norm
- per-view semantic agreement list

---

## Visual debugging requirements

Codex must make the outputs usable for quick manual inspection.

### Required 3D checks

A human must be able to inspect whether:

- fruits are grouped as fruit;
- leaves are grouped as leaf;
- branches are grouped as branch;
- boundaries are uncertain rather than randomly flipped;
- consistency is high on stable surfaces.

### Required 2D checks

A human must be able to inspect whether:

- the rerendered fruit regions land on visible fruits;
- leaves are not overwhelmingly confused with branches;
- branch structure is semantically distinguishable from foliage;
- confidence is low at ambiguous boundaries rather than inside clean semantic regions.

---

## CLI and configs

Codex must add a dedicated semantic debug stage instead of overloading unrelated commands.

Preferred options:

### Option A — new command
```bash
python run_fruit3dgspp.py semantic-debug \
  --dataset <dataset_path> \
  --geometry <geometry_path> \
  --field-id <field_or_query_source> \
  --out <output_dir>
```

### Option B — new arm under `query`
Only if the existing structure strongly prefers this.

The command must:

1. load lifted Gaussian features;
2. encode the 3 class prompt families;
3. compute the per-Gaussian semantic field;
4. export 3D debug files;
5. rerender and save per-image 2D outputs;
6. export numeric diagnostics.

Add a dedicated config file, for example:

```text
configs/fruit3dgspp/semantic_debugger.yaml
```

This config must include:

- class prompt families;
- temperature;
- output toggles;
- whether to compute per-view consistency;
- color settings if needed;
- visualization settings.

---

## Expected output structure

Use a structured output directory such as:

```text
results/<scene>/semantic_debugger/
├── config_used.yaml
├── gaussian_semantics.csv
├── gaussian_semantics.npz
├── 3d/
│   ├── hard_labels_3d.ply
│   ├── confidence_3d.ply
│   ├── entropy_3d.ply
│   ├── consistency_3d.ply
│   └── view_support_3d.ply
├── views/
│   ├── rgb_000/
│   │   ├── semantic_overlay.png
│   │   ├── semantic_hard_labels.png
│   │   ├── fruit_prob.png
│   │   ├── leaf_prob.png
│   │   ├── branch_prob.png
│   │   ├── confidence.png
│   │   └── entropy.png
│   └── ...
└── summary/
    ├── class_histogram.json
    ├── consistency_stats.json
    └── README.md
```

---

## Minimal summary statistics

Codex must compute and save summary statistics such as:

- number of Gaussians assigned to each class;
- mean and median confidence per class;
- mean and median entropy per class;
- mean and median agreement rate per class;
- histogram of supporting views per class.

Also save a short markdown summary with the most important counts.

---

## Optional evaluation-only diagnostics

If an evaluation-only reference folder already exists, it may be used **only as optional diagnostics**.

Possible optional diagnostics:

- compare rerendered 2D class maps against available reference masks;
- compute per-view fruit IoU or class IoU;
- save metrics clearly labeled as **diagnostic only**;
- do not tune thresholds on those references.

This debugger is primarily for **visual and semantic-field validation**, not benchmarking.

---

## Acceptance criteria

This task is successful only if all the following are satisfied.

### Functional success
1. The new semantic debugger runs end-to-end on an existing scene.
2. It produces 3D outputs and 2D rerendered semantic outputs.
3. It exports per-Gaussian semantic diagnostics.
4. It computes per-view semantic consistency metrics.

### Visual success
A human can visually confirm whether the semantic field is meaningful for:

- fruits
- leaves
- branches

### Engineering success
1. Existing pipelines remain functional.
2. No legacy core component is broken.
3. Tests pass.
4. No commits or pushes are performed.

---

## Implementation order

Codex must implement in the following order.

### M1 — class prompting and Gaussian semantics
- add 3-class prompt families;
- compute per-Gaussian class scores and probabilities;
- export numeric table.

### M2 — 3D exports
- export hard labels, confidence, entropy, consistency, support.

### M3 — 2D rerendering
- rerender semantic maps and overlays into all available views.

### M4 — consistency diagnostics
- compute per-view class agreement and margin stability.

### M5 — summary and optional evaluation
- export summary stats and optional diagnostic metrics.

Do **not** start instance reasoning in this task.

---

## What not to do

Codex must **not** do the following in this task:

- no instance clustering;
- no microcluster merging;
- no OBB refinement;
- no contrastive retraining unless absolutely necessary for plumbing reuse;
- no architectural redesign of the whole pipeline;
- no new camera estimation experiments;
- no measured depth assumptions;
- no changes to the frozen geometry used for debugging.

---

## Final deliverables

When finished, Codex must report:

1. which files were added or modified;
2. which command runs the semantic debugger;
3. where the outputs are stored;
4. screenshots or summaries of the main visual debugging outputs;
5. whether the 3D semantic field appears coherent for fruit / leaf / branch;
6. any observed failure modes.

Codex must explicitly answer:

> Does the lifted feature field look 3D-consistent enough to proceed to instance-level reasoning?

