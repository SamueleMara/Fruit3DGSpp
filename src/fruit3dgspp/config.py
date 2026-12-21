"""Configuration: defaults, YAML loading, overrides and schema validation.

Every option has a documented default in DEFAULTS; a YAML file may set any
subset. Unknown keys, wrong types and unsupported values raise ValueError (no
silent fallback). Frozen-camera / frozen-geometry / frozen-encoder contracts
are options that only accept true, so a config cannot switch them off. Numerical values are initial experimental settings, not
established optima. The resolved configuration is stored with every output.
"""

import copy

import yaml

# Allowed values for enumerated options. Unsupported values raise with the
# list of allowed ones.
CHOICES = {
    ("pipeline",): ("mask_free", "hybrid"),
    ("geometry", "camera_frozen"): (True,),
    ("geometry", "gaussian_frozen_during_features"): (True,),
    ("features", "visual_backend"): ("dinov3",),
    ("features", "language_backend"): ("dino_txt", "none"),
    ("features", "freeze_encoders"): (True,),
    ("features", "fit"): ("stretch", "pad"),
    ("features", "cache_dtype"): ("float16", "float32"),
    ("features", "accumulation_dtype"): ("float32",),
    ("features", "language_patch_source"): ("head", "backbone"),
    ("features", "compression"): ("none", "pca"),
    # Only the exact full-contributor lift exists: top-K contributor lifting
    # was removed on purpose (truncated weights are not used anywhere).
    ("lifting", "contributor_mode"): ("full",),
    ("lifting", "aggregation"): ("pixel_weighted", "view_balanced"),
    ("lifting", "feature_grid_mode"): ("patch_area",),
    ("lifting", "robust"): ("none", "view_cosine"),
    ("optimize", "param_device"): ("cpu", "cuda"),
    ("observations", "spaces"): ("training", "visual", "all"),
    ("graph", "visual_space"): ("global",),
    ("training", "instance_input"): ("direct", "distilled"),
    ("training", "detach_visual_for_instance"): (True,),
    ("training", "bootstrap_rounds"): (0,),
    ("pairs", "allow_unknown_negatives"): (False,),
    ("query", "field_variant"): ("direct", "optimized", "distilled"),
    ("semantic_debugger", "consistency_source"): ("auto", "stored", "stream"),
    ("query", "score_mode"): ("softmax", "margin_sigmoid"),
    ("query", "target_reduce"): ("mean", "max"),
    ("instances", "joint_features"): ("visual", "embedding"),
    ("semantic", "affinity"): ("geometry", "geometry_visual", "geometry_visual_color",
                               "geometry_visual_color_surface", "off"),
    ("semantic", "radius_policy"): ("local_spacing",),
    ("semantic", "confidence_policy"): ("multi_view_support",),
    ("instances", "normal_source"): ("pca", "pca_covariance_fallback"),
    ("semantic_field", "text_pooling"): ("logmeanexp", "mean", "max"),
    ("semantic_field", "reference", "mode"): ("none", "registered_view", "external_prototypes"),
    ("semantic_field", "reference", "label_format"): ("indexed_png", "binary_target"),
    ("semantic_field", "prototypes", "reduce"): ("logmeanexp", "max", "mean"),
    ("semantic_field", "head", "mode"): ("none", "token", "token_render"),
    ("object_segmentation", "backend"): ("legacy_cc", "boundary_cc", "graph_cut", "joint", "mcm", "mcm_grow"),
    ("region_growth", "mode"): ("local", "geodesic"),
    ("mcm", "sam_model_type"): ("vit_h", "vit_l", "vit_b"),
    ("mcm", "observability"): ("contribution", "front_depth"),
    ("instances", "method"): ("connected_components", "hdbscan_spatial", "hdbscan_joint",
                              "boundary_aware_fragments", "ncut", "seeded_microcluster", "hybrid_legacy",
                              "signed_fragment_merge"),
}

DEFAULTS = {
    "pipeline": "mask_free",          # "hybrid" only together with instances.method hybrid_legacy (arm H)
    "geometry": {
        "iteration": -1,              # checkpoint iteration; -1 = latest
        "resolution": -1,             # render resolution flag of the legacy loader
        "camera_frozen": True,        # contract: cameras are never optimised (must stay true)
        "gaussian_frozen_during_features": True,  # contract: base Gaussians never change (must stay true)
        "allow_nonmetric": True,      # perception evaluation only
        "metric_validated": False,    # set true only for a reconstruction with a validated metric scale
        "depth_manifest": "",         # optional RGB-D depth manifest (fruit3dgspp.depth); "" = no depth
    },
    # Held-out views (fruit3dgspp.views): excluded from every feature stage (lift, observe,
    # build-graph, mine-pairs, train-field, optimize-features, query), used only by evaluate /
    # visualize. A rule on sorted image names fixed before results are seen; empty = no hold-out.
    "views": {
        "holdout": [],                # explicit image names
        "holdout_every": 0,           # k > 0: every k-th sorted registered name, from holdout_offset
        "holdout_offset": 0,
    },
    "features": {
        "visual_backend": "dinov3",
        "language_backend": "dino_txt",
        "freeze_encoders": True,
        "dinov3_repo": "",            # local clone of facebookresearch/dinov3
        "visual_weights": "",         # DINOv3 ViT-L/16 backbone .pth
        "language_weights": "",       # dino.txt vision head + text encoder .pth
        "bpe_vocab": "",              # dino.txt BPE vocabulary (bpe_simple_vocab_16e6.txt.gz)
        # Which dino.txt patch tokens are compared with text. "head": patch
        # tokens after the dino.txt vision head blocks (the ones whose mean is
        # trained against the text embedding); "backbone": the frozen DINOv3
        # backbone patch tokens, as the official segmentation notebook does.
        # OPEN ISSUE: the official notebook and model code disagree; to be
        # settled on real data once the dino.txt weights are available.
        "language_patch_source": "head",
        "long_side": 0,               # resize so the long side has this many px; 0 = original size
        "fit": "stretch",             # stretch (official dino.txt notebook) or pad to a patch multiple
        # Extraction scales. 1 = "global" full frame (the reference); s > 1 =
        # "local<s>": the image is resampled at s x the global input sampling,
        # cut into overlapping tiles of tile_tokens x tile_tokens tokens (constant
        # activation memory: a larger s gives more tiles), every tile encoded on
        # its own and blended with a positive tapered partition of unity on the
        # shared token grid (fruit3dgspp.features.tiling). Every scale is its own
        # feature space (space id suffix ".local<s>"), lifted separately.
        "scales": [1],
        "tile_tokens": 32,
        "tile_overlap_tokens": 8,
        "cache_dtype": "float16",
        "accumulation_dtype": "float32",
        "compression": "none",        # none | pca (fruit3dgspp.features.compression)
        "compression_dim": 64,
        "compression_max_samples": 200000,  # Gaussians sampled (seeded) to fit the PCA
        "device": "cuda",
    },
    "lifting": {
        "contributor_mode": "full",
        "aggregation": "pixel_weighted",
        "feature_grid_mode": "patch_area",
        "channel_chunk": 64,          # feature channels rendered per pass
        "min_view_support": 0.05,     # per-view compositing weight (pixel units) to count a view
        "min_support": 0.5,           # total support for a Gaussian to be valid
        "min_views": 1,               # independent views for a Gaussian to be valid
        # robust second pass (ablation): "view_cosine" re-weights each view's
        # contribution to Gaussian i by max(0, cos(view mean, first-pass mean))^power,
        # dropping views below robust_min_cos.
        "robust": "none",
        "robust_power": 1.0,
        "robust_min_cos": 0.0,
        # measured-depth consistency weight (needs geometry.depth_manifest):
        # w(p) = exp(-|z_render(p) - z_meas(p)| / (depth_sigma_rel * z_meas(p)))
        "depth_confidence": False,
        "depth_sigma_rel": 0.05,
        "optimize": False,            # run Stage D in `run` (optimize-features command)
    },
    "observations": {                 # M2: sparse patch contributions + per-view observations
        "periods": [8, 16, 32],       # residue-colouring periods (exactness does not depend on them, speed does)
        "verify_views": 1,            # views re-lifted with the renderer to check the sparse sums
        # which lifted spaces get observation records: "training" = the visual
        # scales of training.visual_scales (what train-field reads), "visual" =
        # every visual scale, "all" = + aligned language spaces
        "spaces": "training",
    },
    "graph": {                        # M3: query-independent surface graph (geometry.surface_graph)
        "spacing_k": 12,              # neighbours for the local spacing h_i
        "k_neighbors": 24,            # mutual kNN candidates
        "radius_relative": 3.0,       # edge kept if d <= r sqrt(h_i h_j)
        "mutual": True,
        "normal_max_ratio": 0.2,      # PCA normal reliable when l3 / l2 <= this
        "depth_tol": 2.0,             # depth agreement tolerance in units of the local spacing
        "acc_min": 0.9,               # accumulated alpha for a pixel to count as observed surface
        "samples": 5,                 # interior samples of an edge segment per view
        "min_samples": 2,             # evidential samples for a view to count
        "min_pixel_separation": 2.0,  # endpoints closer than this (px) are unresolvable in that view
        "visual_space": "global",     # visual field for the v cue: global (scale 1)
    },
    "pairs": {                        # M3: pair mining (reasoning.pair_mining)
        "positive_quantile": 0.25,
        "discontinuity_quantile": 0.90,
        "min_independent_views": 2,   # views with observed free space for BOUNDARY-
        "min_shared_views": 1,        # common front-visible views for LOCAL+
        "allow_unknown_negatives": False,  # contract: unknown pairs are never negatives
        "min_cue_samples": 1000,
        "tolerance": 1e-6,
        "fragment_max_size": 300,     # bounded microfragments (nodes)
        "min_interface_support": 3,
        "fragment_pairs_per_interface": 8,
        "block_factor": 50.0,         # spatial block = factor x median spacing (train/diagnostic split)
        "diagnostic_every": 5,        # 1 in n blocks is diagnostic (held out from training)
    },
    "training": {                     # M4: query-independent field training (training.field_trainer)
        "optimize_visual": True,      # F2 sparse distillation of the global visual field
        "distill_epochs": 3,
        "feature_lr": 0.001,
        "instance_input": "distilled",  # visual field fed to the projector: direct | distilled
        "visual_scales": [1],         # lifted visual scales concatenated into the projector input
        "projector_hidden": 128,
        "instance_dim": 64,
        "projector_lr": 0.001,
        "projector_weight_decay": 0.0001,
        "temperature": 0.1,
        "anchors_per_batch": 256,
        "max_positives": 4,
        "max_negatives": 16,
        "steps_per_phase": 1000,      # F3 (views) and F4 (+ 3D pairs) each
        "lambda_view": 1.0,
        "lambda_instance": 1.0,
        "detach_visual_for_instance": True,   # contract: instance losses never update the feature field
        "bootstrap_rounds": 0,        # F5 (optional) not implemented: only 0
    },
    "signed": {                       # M6: signed partition (reasoning.signed_partition)
        "core_threshold": 0.7,        # refined y >= core: semantic core (instance nodes)
        "candidate_threshold": 0.4,   # candidate <= y < core: band eligible for growth only
        "lambda_e": 1.0, "lambda_v": 1.0, "lambda_x": 1.0, "lambda_g": 1.0,   # a_ij cue weights (robustly scaled)
        "fragment_affinity_quantile": 0.5,   # microfragments join edges with a >= this quantile of a
        "fragment_max_size": 300,     # node bound of a microfragment (same value as pairs.fragment_max_size)
        "merge_neutral": 0.5,         # per-edge signed score s = a - b - neutral
        "merge_margin": 0.05,         # merge only with mean interface score > margin
        "min_interface_support": 3,   # interface edges required to merge
        "min_interface_nodes": 2,     # distinct nodes on EACH side (no merge on one isolated node)
        "min_component_support": 10,  # smaller components are unresolved (not dropped)
        "exhaustive_max_fragments": 8,   # exact reference / objective gap when K <= this
        "growth": True,
        "growth_weight_e": 1.0, "growth_weight_v": 1.0, "growth_weight_g": 1.0, "growth_weight_s": 1.0,
        "growth_weight_boundary": 1.0,
        "growth_min_score": 0.6,
        "growth_margin": 0.1,
        "growth_max_iters": 10,
    },
    "optimize": {                     # Stage D: feature-only optimisation
        "epochs": 5,
        "lr": 0.001,                  # Adam step on u (unit rows: a 1024-d coordinate is ~0.03)
        "anchor_weight": 0.1,         # weight of mean_valid (1 - cos(f, f_init)); 0 = no anchor
        "val_every": 5,               # every n-th camera (sorted) is a feature-supervision validation view; 0 = none
        "min_coverage": 0.5,          # mean accumulated opacity over a token footprint to supervise it
        "param_device": "cpu",        # where the [N, D] parameters and Adam state live
    },
    "query": {
        "temperature": 0.07,
        "seed_margin": 0.02,          # cosine margin over the best competitor for a seed
        "prompt_templates": ["a photo of a {}.", "{}"],
        "field_variant": "direct",    # direct lift, Stage D optimised or F2 distilled field
        # "softmax" (round-1 mode, global scale) or "margin_sigmoid" (spec M5:
        # s+ mean over target descriptions, s- max over competitors, per-scale
        # fusion over valid scales, P = sigmoid(m / margin_temperature))
        "score_mode": "softmax",
        "margin_temperature": 0.1,
        "positive_margin": 0.10,
        "negative_margin": -0.10,
        "min_seed_views": 2,
        # margin_sigmoid s+ over the target labels: "mean" (equivalent text descriptions of one
        # category) or "max" (several prototypes of one class, e.g. image prompts: nearest prototype)
        "target_reduce": "mean",
    },
    "semantic": {
        "diffusion": True,
        "affinity": "geometry_visual_color_surface",
        "k_neighbors": 16,
        "mutual": False,
        "radius_policy": "local_spacing",
        "radius_factor": 3.0,         # edge kept if distance <= factor * sqrt(s_i s_j)
        "sigma_feature": 0.1,
        "sigma_color": 0.1,
        "sigma_normal": 0.2,
        "normal_min_planarity": 0.5,
        "lambda_graph": 1.0,
        "confidence_policy": "multi_view_support",
        "confidence_half_views": 2.0, # c_i = n_views / (n_views + this), 0 when invalid
        "cg_tol": 1e-6,
        "cg_maxiter": 2000,
        "foreground_threshold": 0.5,
    },
    "instances": {
        "method": "connected_components",
        "min_cluster_size": 30,       # generic minimum support (Gaussians) of an instance
        "joint_feature_dims": 8,
        "joint_feature_weight": 1.0,
        # per-Gaussian features of the instance graph / joint clustering: "visual"
        # (raw lifted DINO) or "embedding" (learned e_i of --field-id; spec 9.1
        # control "joint clustering with / without e_i")
        "joint_features": "visual",
        # instance graph (separate from the semantic graph, boundary sensitive)
        "k_neighbors": 16,
        "radius_factor": 2.0,
        "mutual": True,
        "sigma_feature": 0.05,
        "sigma_color": 0.08,
        "sigma_concavity": 0.1,       # penalty scale of concave (contact) edges, in (1 - cos) units
        "use_concavity": True,
        # normals for the concavity cue: PCA of centres, and where unreliable the
        # Gaussian's own smallest covariance axis if it is flat (flagged proxy)
        "normal_source": "pca_covariance_fallback",
        "covariance_flatness_max": 0.3,
        # G2 fragments (Felzenszwalb-Huttenlocher graph segmentation on 1 - w)
        "fragment_scale": 0.5,
        "fragment_min_size": 8,
        # G3 merging: score in [0, 1] relative to the median graph affinity;
        # >= merge_threshold merges (continuity),
        # < separate_threshold is separating evidence, in between merges with
        # an "ambiguous" flag (never a fabricated split)
        "merge_threshold": 0.5,
        "separate_threshold": 0.2,
        "ncut_threshold": 0.3,        # accept a normalised-cut split only when the boundary contrast
                                      # (mean cut affinity / mean inside affinity) is below this
        "ncut_max_depth": 4,
        "microcluster_min_samples": 10,
        "microcluster_iou": 0.3,
        # G4 competitive region growing
        "region_growing": False,
        "growth_candidate_threshold": 0.3,   # refined relevance a Gaussian needs to be grown into
        "growth_weight_feature": 1.0,
        "growth_weight_graph": 1.0,
        "growth_weight_semantic": 1.0,
        "growth_min_score": 1.5,
        "growth_margin": 0.1,
        "growth_max_iters": 100,
        # G5 3D contrastive bootstrapping
        "contrastive_bootstrap": False,
        "bootstrap_rounds": 1,
        "contrastive_dim": 16,
        "contrastive_tau": 0.1,
        "contrastive_steps": 300,
        "contrastive_lr": 0.01,
        "contrastive_pairs": 4096,
        "core_quantile": 0.5,         # fraction of each fragment (most interior) used as core
        "hybrid_labels": "",          # arm H: per-Gaussian legacy instance ids (.npy or cluster PLY)
    },
    # 3-class semantic debugger (fruit3dgspp.reasoning.semantic_debug, command semantic-debug):
    # per-Gaussian fruit / leaf / branch semantics of the lifted (text-aligned) field, rerendered
    # into the views, with per-view consistency. Semantic debugging only: no instances.
    "semantic_debugger": {
        "prompts": {                  # exactly three classes; each prompt is encoded verbatim (encode-classes)
            "fruit": ["fruit", "lemon fruit", "a fruit growing on a tree"],
            "leaf": ["leaf", "a green leaf", "tree leaf"],
            "branch": ["branch", "tree branch", "woody branch"],
        },
        "temperature": 0.0,           # softmax tau; 0 = dino.txt's trained logit scale (tau = 1 / exp(logit_scale))
        "consistency": True,          # per-view class agreement / margin statistics
        "consistency_source": "auto",  # stored observations if present, else streamed (same production functions)
        "views": 0,                   # rendered cameras; 0 = every camera (feature views, then held-out views)
        "min_known": 0.05,            # rendered coverage of supported Gaussians below which a pixel is "no data"
        "overlay_alpha": 0.55,
        "colors": {"fruit": [255, 170, 0], "leaf": [40, 170, 60], "branch": [130, 82, 45],
                   "unsupported": [110, 110, 110]},
        "export_ply": True,
        "export_csv": True,
        "export_views": True,
        "reference_dir": "",          # optional evaluation-only reference (diagnostic metrics only)
    },
    # Labelled-image prompt (fruit3dgspp.features.visual_prompt, command encode-image-prompt):
    # class prototypes pooled from the DINOv3 tokens of annotated prompt images replace the
    # text vectors of a query; query / instances / evaluate then run unchanged (--image-prompt).
    "visual_prompt": {
        "classes": [{"name": "fruit", "values": [1, 255]}],   # label-image pixel values of each class
        "rest_label": "background",   # class of every other (non-ignored) pixel; "" = ignore them
        "ignore_values": [],          # pixel values never used
        "target": "fruit",            # class queried as foreground (a class name or rest_label)
        "min_purity": 0.5,            # a token is a target sample when the target covers >= this share of
                                      # its footprint (and more than any other class); mixed tokens are unused
        "other_min_purity": 0.5,      # the same for every other class (1.0: no target pixel in the token)
        "target_precedence": False,   # true: target coverage >= min_purity makes a target sample even when
                                      # the target is not the token's majority (small objects' border tokens)
        "target_prototypes": 1,       # spherical k-means prototypes of the target class
        "other_prototypes": 8,        # ... of every other class (the background is multi-modal)
        "kmeans_iters": 100,
    },
    # Four-class semantic field (reasoning.semantic_classes, command semantic-fit; Phase II / III of the
    # object-extraction plan). Separate from the binary query and the 3-class debugger; never a default of
    # any other stage. Class ids: background 0, target_fruit 1, leaf 2, wood 3; prediction unknown -1.
    "semantic_field": {
        "fruit_type": "",             # species (required, e.g. lemon; several: lemon,apricot,peach); fills "{fruit}"
        "prompts": {                  # encoded verbatim (encode-classes --class-set semantic_field)
            "target_fruit": ["{fruit}", "{fruit} fruit", "{fruit} growing on a tree"],
            "leaf": ["plant leaf", "green tree foliage", "leaf surface"],
            "wood": ["tree trunk", "woody branch", "bark", "twig"],
            "background": ["background", "wall", "floor", "soil", "plant pot", "support structure"],
        },
        "temperature": 0.0,           # class softmax tau; 0 = dino.txt's trained logit scale
        "text_pooling": "logmeanexp",  # per-class pooling of prompt cosines: logmeanexp | mean | max
        "pooling_temperature": 0.0,   # log-mean-exp tau_p; 0 = the class temperature
        "min_views": 2,               # fewer supporting views -> status "low view support" (unknown)
        "min_margin": 0.05,           # top-2 probability margin below which the status is "ambiguous"
        "reference": {
            "mode": "none",           # none (zero-shot) | registered_view | external_prototypes
            "image_name": "",         # registered view name (registered_view)
            "image_path": "",
            "label_path": "",
            "label_format": "indexed_png",   # indexed_png (4 classes) | binary_target (partial labels)
            # explicit pixel value -> class map: background / target_fruit / leaf / wood / non_target
            # (partial: one of background, leaf, wood) / ignore. Every pixel value must be listed.
            "class_map": [{"value": 0, "class": "background"}, {"value": 1, "class": "target_fruit"},
                          {"value": 2, "class": "leaf"}, {"value": 3, "class": "wood"},
                          {"value": 255, "class": "ignore"}],
            "verified": False,        # true only for checked human annotations
            "source": "",             # who / what produced the labels (required with a reference)
        },
        "prototypes": {
            "enabled": True,          # reference prototypes (arm P2 subarm; also the head's prior)
            "min_purity": 0.9,        # a token is a prototype sample when one class covers >= this of it
            "per_class": 8,           # spherical k-means prototypes per class (fewer with fewer samples)
            "reduce": "logmeanexp",   # pooling over a class's prototypes: logmeanexp | max | mean
            "temperature": 0.05,      # prototype softmax / pooling temperature (cosine units)
            "kmeans_iters": 100,
        },
        "head": {
            "mode": "none",           # none | token (arm P3) | token_render (arm P5, registered reference only)
            "steps": 300,
            "lr": 0.01,
            "lambda_token": 1.0,
            "lambda_render": 1.0,
            "lambda_prior": 0.1,
            "lambda_reg": 0.001,
            "prior_min_confidence": 0.6,  # prior-preservation Gaussians: max P_prior >= this, not in the reference
            "prior_batch": 4096,
            "balance_max_ratio": 10.0,    # bound of the class-imbalance weights
            "min_known_mass": 0.5,        # eligible pixel: K(p) = sum_i a_i(p) k_i >= this
            "blocks": 4,                  # reference split into blocks x blocks spatial blocks
            "val_every": 4,               # every n-th block is a validation block (0 = none)
            "eval_every": 10,
            "patience": 5,                # evaluations without improvement before stopping
        },
        "view_voting": True,          # per-view class votes of the retained observations
        # Extraction scale of the dino.txt-aligned token field that is scored against the text (must be in
        # features.scales). 1 = the global 16 px tokens; s > 1 = the tiled ".local<s>" field (16/s px tokens,
        # same frozen token space, so the same text vectors apply). Zero-shot only (a reference needs 1).
        "feature_scale": 1,
        "colors": {"background": [150, 150, 150], "target_fruit": [255, 170, 0], "leaf": [40, 170, 60],
                   "wood": [130, 82, 45], "unknown": [230, 0, 230]},
    },
    # Class-agnostic boundary graph (geometry.object_graph) on top of the surface graph ("graph" section).
    "object_graph": {
        "build_if_missing": True,     # run build-graph (view evidence included) when <out>/graph is absent
        "cov_min_rel": 0.05,          # capped covariance: principal std-devs clipped to [min, max] x h_i
        "cov_max_rel": 1.0,
        "affinity_weights": {"m": 1.0, "v": 1.0, "rgb": 0.5, "plane": 0.5, "k": 1.0},
        "min_free_views": 2,          # free-space boundary cue: observed gap in >= this many views
        "v_boundary_quantile": 0.9,   # DINO-dissimilarity boundary cue threshold (quantile over edges)
        "kappa_boundary": 0.2,        # concave crease cue: kappa <= -this
        "m_boundary": 3.0,            # covariance-aware gap cue: d_M >= this
        "min_hard_cues": 2,           # independent cues needed for a hard boundary
        "reference_boundary": True,   # registered reference labels add the "ref" cue on reference-visible edges
    },
    "object_segmentation": {
        "backend": "graph_cut",       # legacy_cc | boundary_cc (P6a) | graph_cut (P6b) | joint (P7) | mcm / mcm_grow (opt-in)
        "lambda": 1.0,                # Potts weight on the affinity
        "half_views": 2.0,            # reliability r = n / (n + half_views)
        "p_floor": 1e-4,
        "seed_min_prob": 0.7,
        "seed_min_views": 2,
        "roi_min_target_prob": 0.2,
        "roi_hops": 3,
        "max_sweeps": 5,
        "ambiguity_margin": 0.05,     # best single-node label change cheaper than this -> unresolved
        "min_object_gaussians": 30,   # components / objects with fewer Gaussians are unresolved (not dropped)
        "legacy_k_neighbors": 16,     # legacy_cc graph (semantic-graph settings of the old baseline)
        "legacy_radius_factor": 3.0,
    },
    # Competitive region growing from a finished mcm extraction (reasoning.seeded_region_growth,
    # object-extract backend mcm_grow). Initial hypotheses, not calibrated thresholds.
    "region_growth": {
        "seed_object_id": "",         # parent obj_mcm_* (or latest: newest mcm extraction of the same field)
        "mode": "geodesic",           # local (synchronous frontier) | geodesic (per-label Dijkstra)
        "max_relative_gap": 1.2,      # d_ij = ||mu_i - mu_j|| / min(h_i, h_j) gate
        "min_edge_affinity": 0.15,    # a = exp(-L) below this: not traversable
        "sigma_spatial": 1.0,
        "use_dino": True,             # C_f from the stored graph cue v = 1 - cos(DINOv3)
        "sigma_dino": 0.20,
        "use_covariance": True,       # C_m from the capped-covariance gap d_M
        "sigma_mahalanobis": 3.0,
        "use_plane": True,
        "sigma_plane": 1.0,
        "respect_boundaries": True,   # hard (status 2) edges are vetoes, weak (1) add weak_boundary_penalty
        "weak_boundary_penalty": 0.5,
        "local_min_score": 0.25,
        "local_margin": 0.10,
        "max_rounds": 100,
        "max_path_cost": 30.0,        # geodesic budget D_max (local-spacing units x (1 + L))
        "geodesic_margin": 0.10,
        "geodesic_max_score": 1.0,
        "prototype_count": 1,         # 0 disables; up to 4 spherical k-means centroids of the seed features
        "prototype_weight": 0.25,
        "use_mcm_prior": False,
        "mcm_prior_weight": 0.15,
        "shape_refinement": False,    # RG5c: not implemented in this version (true is refused)
        "discover_seedless": False,   # RG6 candidate discovery (reported, never counted)
        "promote_seedless": False,    # not implemented in this version (true is refused)
        "export_debug": True,         # growth/graph_edges.npz and growth PLYs
    },
    "objects": {                      # Phase V (reasoning.fruit_objects)
        "fragment_scale": 0.5,
        "fragment_min_size": 8,
        "min_fragment_points": 20,
        "normal_votes": True,
        "min_votes": 30,
        "dedupe_rel": 0.5,
        "fit_f_scale_rel": 0.05,      # Huber scale of the fits relative to the object size
        "coverage_angle_deg": 30.0,
        "min_coverage_sphere": 0.1,
        # set on SYNTHETIC caps of a 1.25:1 spheroid (1% noise, tests/fruit3dgspp/test_fruit_objects.py):
        # coverage 0.39 gave a biased ellipsoid that fits better than the truth (not identifiable),
        # 0.52 recovered the axes within ~2%; no real data was used
        "min_coverage_ellipsoid": 0.5,
        "max_condition": 10000.0,
        "max_axis_rel_std": 0.2,
        "ellipsoid": True,
        "residual_scale_rel": 0.1,
        "outlier_cost": 2.5,
        "unresolved_factor": 0.4,
        "lambda_boundary": 1.0,
        "model_cost": 20.0,
        "max_sweeps": 5,
        "max_outer_iters": 10,
        "free_space_samples": 400,    # inferred-surface samples checked against the rendered map
        "free_space_tol_rel": 0.05,   # depth tolerance relative to the fitted mean axis
        "max_free_space_violation": 0.2,
        "export_views": 4,            # supporting 2D overlays (0 = none)
    },
    # Opt-in MCM integration (features.mcm_regions, reasoning.mcm_instances): class-agnostic SAM proposals,
    # MCM local merging, exact alpha-weighted proposal signatures, constrained cross-view association and
    # per-Gaussian voting. Used only by propose-regions and object_segmentation.backend mcm. Every value is
    # an initial setting fixed before any evaluation (upstream defaults where they exist), not a tuned one.
    "mcm": {
        "region_id": "",              # proposal cache <out>/regions/<id>; required by backend mcm
        # propose-regions: SAM1 automatic mask generator (SAM-capable environment)
        "sam_checkpoint": "",         # official SAM1 checkpoint (.pth); "" -> BLOCKED, never downloaded
        "sam_model_type": "vit_h",
        "sam_repo": "",               # folder containing the segment_anything package ("" = installed package)
        "sam_device": "cuda",
        "points_per_side": 64,        # dense prompts: small fruits (upstream 32)
        "points_per_batch": 64,
        "crop_n_layers": 1,
        "pred_iou_thresh": 0.88,      # upstream quality gates (SAM's own estimates, not a measured IoU)
        "stability_score_thresh": 0.95,
        "box_nms_thresh": 0.7,        # segment_anything default (upstream wrapper 0.2 suppressed nested masks)
        "min_mask_region_area": 0,    # SAM small hole / island post-processing (0 = off)
        "min_area_px": 32,            # proposals / pieces below this many ORIGINAL-image pixels are dropped
        # local regions (object-extract)
        "local_merge": True,
        "region_min_known": 0.35,     # known coverage / alpha coverage of a region for a confident class
        "region_min_target": 0.5,     # winner probability of a confident region (every class)
        "containment": 0.9,           # overlap / smaller area above which a proposal is nested in another
        "depth_min_alpha": 0.9,       # rendered depth is evidence only where the accumulated alpha >= this
        "merge": {                    # upstream MaskFeatureConfig defaults (legacy merge rule)
            "feature_sim_threshold": 0.75,
            "feature_margin": 0.10,
            "feature_weight": 1.0,
            "edge_strength_threshold": 0.25,
            "edge_penalty": 0.8,
            "log_sigma": 2.0,
            "laplacian_ksize": 3,
            "adjacency_dilation": 2,
            "min_contact_ratio": 0.01,
            "max_bbox_gap": 4,
            "max_merge_iterations": 500,
            "depth_diff_threshold": 0.15,     # on the per-view robust [0, 1] rendered-depth normalisation
            "depth_boundary_threshold": 0.25,
            "depth_weight": 0.5,
            "depth_boundary_weight": 1.0,
            "depth_gradient_sigma": 1.0,
        },
        # exact signatures and cross-view association
        "signature_chunk": 8,         # region masks per transpose render
        "signature_min_fraction": 0.05,   # f_vri below this does not count as region support
        "observability": "contribution",  # observed in a view: omega = z / max z >= signature_min_fraction;
                                          # front_depth = graph depth test (measured too strict on real 3DGS)
        "min_overlap": 0.25,          # also the composite-region threshold (share explained by another cluster)
        "min_shared_gaussians": 8,
        "min_common_fraction": 0.20,
        "min_cosine": 0.60,
        "geometry_weight": 0.35,      # upstream weight: edge score (1 - w) cos + w weighted-Jaccard, after the gates
        "conflict_max_overlap": 0.05, # co-observed signatures overlapping at most this -> cannot-link
        "association_margin": 0.05,   # a conflict-blocked edge within this of the accepted one -> ambiguous
        # per-Gaussian voting
        "min_vote_views": 2,
        "min_vote_share": 0.60,
        "min_vote_margin": 0.15,
        "min_vote_informative": 0.5,  # informative / (informative + unknown) vote mass needed to decide
        "refine_ambiguous": False,    # also accept supported, not confidently non-fruit, unknown-class Gaussians
        "export_views": 4,            # diagnostic panels under objects/<id>/mcm/views (0 = none)
    },
    "execution": {
        "seed": 42,
        "device": "cuda",
        "fail_on_camera_change": True,
        "fail_on_geometry_change": True,
        "require_no_mask_access": True,
    },
}


def _merge(base, update, path=()):
    """Deep-merge `update` into a copy of `base`; unknown keys raise."""
    out = copy.deepcopy(base)
    for k, v in update.items():
        if k not in base:
            raise ValueError("unknown config key: {}".format(".".join(path + (k,))))
        if isinstance(base[k], dict):
            if not isinstance(v, dict):
                raise ValueError("config key {} must be a mapping".format(".".join(path + (k,))))
            out[k] = _merge(base[k], v, path + (k,))
        else:
            out[k] = v
    return out


def _check_types(cfg, ref, path=()):
    for k, v in cfg.items():
        r = ref[k]
        p = ".".join(path + (k,))
        if isinstance(r, dict):
            _check_types(v, r, path + (k,))
        elif isinstance(r, bool):
            if not isinstance(v, bool):
                raise ValueError("{} must be true/false, got {!r}".format(p, v))
        elif isinstance(r, (int, float)) and not isinstance(r, bool):
            if isinstance(v, bool) or not isinstance(v, (int, float)):
                raise ValueError("{} must be a number, got {!r}".format(p, v))
        elif isinstance(r, list):
            if not isinstance(v, list):
                raise ValueError("{} must be a list, got {!r}".format(p, v))
        elif isinstance(r, str) and not isinstance(v, str):
            raise ValueError("{} must be a string, got {!r}".format(p, v))


def _get(cfg, key):
    for k in key:
        cfg = cfg[k]
    return cfg


def validate(cfg):
    """Raise ValueError on wrong types, unsupported or unimplemented values."""
    _check_types(cfg, DEFAULTS)
    for key, allowed in CHOICES.items():
        v = _get(cfg, key)
        if v not in allowed:
            raise ValueError("{} = {!r} is not supported (allowed: {})".format(".".join(key), v, allowed))
    hybrid_method = cfg["instances"]["method"] == "hybrid_legacy"
    if hybrid_method != (cfg["pipeline"] == "hybrid"):
        raise ValueError("instances.method hybrid_legacy (mask-trained legacy instances, arm H) requires "
                         "pipeline: hybrid, and pipeline: hybrid requires it; the mask-free pipeline never uses it")
    sc = cfg["features"]["scales"]
    if not sc or 1 not in sc or any(not isinstance(s, int) or isinstance(s, bool) or s < 1 for s in sc) \
            or len(set(sc)) != len(sc):
        raise ValueError("features.scales must be distinct integers >= 1 and include 1 (the global reference), "
                         "got {!r}".format(sc))
    sd = cfg["semantic_debugger"]
    if list(sd["prompts"]) != ["fruit", "leaf", "branch"] or any(
            not isinstance(v, list) or not v or not all(isinstance(t, str) and t.strip() for t in v)
            for v in sd["prompts"].values()):
        raise ValueError("semantic_debugger.prompts must give non-empty prompt lists for exactly fruit, leaf, branch")
    if sd["temperature"] < 0:
        raise ValueError("semantic_debugger.temperature must be > 0, or 0 for the dino.txt logit scale")
    vw = cfg["views"]
    if any(not isinstance(n, str) for n in vw["holdout"]) or not isinstance(vw["holdout_every"], int) \
            or not isinstance(vw["holdout_offset"], int) or vw["holdout_every"] < 0 \
            or (vw["holdout_every"] > 0 and not 0 <= vw["holdout_offset"] < vw["holdout_every"]):
        raise ValueError("views: holdout must list image names; holdout_every an int >= 0 with "
                         "0 <= holdout_offset < holdout_every")
    vp = cfg["visual_prompt"]
    names = []
    for c in vp["classes"]:
        if not isinstance(c, dict) or set(c) != {"name", "values"} or not isinstance(c["name"], str) \
                or not c["name"].strip() or not isinstance(c["values"], list) or not c["values"] \
                or any(isinstance(v, bool) or not isinstance(v, int) for v in c["values"]):
            raise ValueError("visual_prompt.classes entries must be {{name: <str>, values: [<int>, ...]}}, got "
                             "{!r}".format(c))
        names.append(c["name"])
    if not names or len(set(names)) != len(names) or vp["rest_label"] in names:
        raise ValueError("visual_prompt.classes need distinct names (rest_label not among them)")
    if vp["target"] not in names + ([vp["rest_label"]] if vp["rest_label"] else []):
        raise ValueError("visual_prompt.target {!r} is not a class".format(vp["target"]))
    if not 0.0 < vp["min_purity"] <= 1.0 or not 0.0 < vp["other_min_purity"] <= 1.0 or vp["target_prototypes"] < 1 or vp["other_prototypes"] < 1 \
            or vp["kmeans_iters"] < 1 or any(isinstance(v, bool) or not isinstance(v, int) for v in vp["ignore_values"]):
        raise ValueError("visual_prompt: min_purity in (0, 1], prototype counts and kmeans_iters >= 1, "
                         "ignore_values integers")
    sf = cfg["semantic_field"]
    if set(sf["prompts"]) != {"background", "target_fruit", "leaf", "wood"} or any(
            not isinstance(v, list) or not v or not all(isinstance(t, str) and t.strip() for t in v)
            for v in sf["prompts"].values()):
        raise ValueError("semantic_field.prompts must give non-empty prompt lists for exactly background, "
                         "target_fruit, leaf, wood")
    ref = sf["reference"]
    from fruit3dgspp.features.reference_labels import label_sets_from_map
    _, sets, names = label_sets_from_map(ref["class_map"])        # always validated, used or not
    if ref["mode"] != "none":
        if ref["label_format"] == "binary_target" and set(names) - {"target_fruit", "non_target"}:
            raise ValueError("reference.label_format binary_target maps only target_fruit / non_target / ignore")
        if not ref["source"].strip():
            raise ValueError("semantic_field.reference.source must say who / what produced the labels")
    if sf["head"]["mode"] == "token_render" and ref["mode"] != "registered_view":
        raise ValueError("semantic_field.head.mode token_render needs a registered_view reference "
                         "(an external image never enters a rendered loss)")
    if sf["head"]["mode"] != "none" and ref["mode"] == "none":
        raise ValueError("semantic_field.head needs a reference (mode registered_view or external_prototypes)")
    if sf["feature_scale"] not in cfg["features"]["scales"]:
        raise ValueError("semantic_field.feature_scale {} must be one of features.scales {}".format(
            sf["feature_scale"], cfg["features"]["scales"]))
    if sf["feature_scale"] != 1 and ref["mode"] != "none":
        raise ValueError("semantic_field.feature_scale > 1 is zero-shot only: a reference is scored on the "
                         "global (scale 1) tokens")
    if sf["temperature"] < 0 or sf["pooling_temperature"] < 0 or sf["prototypes"]["temperature"] <= 0:
        raise ValueError("semantic_field temperatures must be >= 0 (prototype temperature > 0)")
    if set(cfg["object_graph"]["affinity_weights"]) - {"m", "v", "rgb", "plane", "k"}:
        raise ValueError("object_graph.affinity_weights keys must be among m, v, rgb, plane, k")
    _validate_mcm(cfg["mcm"])
    _validate_region_growth(cfg["region_growth"])
    if cfg["features"]["compression"] == "pca" and cfg["features"]["compression_dim"] < 1:
        raise ValueError("features.compression_dim must be >= 1 for PCA")
    return cfg


def _validate_region_growth(rg):
    """Ranges of the region_growth section; switches not implemented in this version are refused."""
    def is_int(v):
        return isinstance(v, int) and not isinstance(v, bool)
    bad = [k for k in ("max_relative_gap", "sigma_spatial", "sigma_dino", "sigma_mahalanobis", "sigma_plane",
                       "max_path_cost", "geodesic_max_score") if not rg[k] > 0]
    bad += [k for k in ("min_edge_affinity", "local_min_score") if not 0.0 <= rg[k] <= 1.0]
    bad += [k for k in ("weak_boundary_penalty", "local_margin", "geodesic_margin", "prototype_weight",
                        "mcm_prior_weight") if not rg[k] >= 0]
    if not is_int(rg["max_rounds"]) or rg["max_rounds"] < 1:
        bad.append("max_rounds")
    if not is_int(rg["prototype_count"]) or not 0 <= rg["prototype_count"] <= 4:
        bad.append("prototype_count (0..4)")
    if bad:
        raise ValueError("region_growth settings out of range: {}".format(", ".join(bad)))
    for k in ("shape_refinement", "promote_seedless"):
        if rg[k]:
            raise ValueError("region_growth.{} is not implemented in this version".format(k))


def _validate_mcm(mc):
    """Numeric ranges of the mcm section (types are checked by _check_types)."""
    def is_int(v):
        return isinstance(v, int) and not isinstance(v, bool)
    fractions = ("pred_iou_thresh", "stability_score_thresh", "box_nms_thresh", "region_min_known",
                 "region_min_target", "containment", "depth_min_alpha", "signature_min_fraction", "min_overlap",
                 "min_common_fraction", "geometry_weight", "conflict_max_overlap", "min_vote_share",
                 "min_vote_margin", "min_vote_informative")
    bad = [k for k in fractions if not 0.0 <= mc[k] <= 1.0]
    if not -1.0 <= mc["min_cosine"] <= 1.0:
        bad.append("min_cosine")
    if not 0.0 <= mc["association_margin"] <= 1.0:
        bad.append("association_margin")
    counts = {"points_per_side": 1, "points_per_batch": 1, "crop_n_layers": 0, "min_mask_region_area": 0,
              "min_area_px": 1, "signature_chunk": 1, "min_shared_gaussians": 1, "min_vote_views": 1,
              "export_views": 0}
    bad += [k for k, lo in counts.items() if not is_int(mc[k]) or mc[k] < lo]
    if is_int(mc["signature_chunk"]) and mc["signature_chunk"] > 64:
        bad.append("signature_chunk (<= 64)")
    mg = mc["merge"]
    ints = {"laplacian_ksize": 1, "adjacency_dilation": 1, "max_bbox_gap": 0, "max_merge_iterations": 0}
    bad += ["merge." + k for k, lo in ints.items() if not is_int(mg[k]) or mg[k] < lo]
    bad += ["merge." + k for k in ("feature_margin", "feature_weight", "edge_strength_threshold", "edge_penalty",
                                   "log_sigma", "min_contact_ratio", "depth_diff_threshold",
                                   "depth_boundary_threshold", "depth_weight", "depth_boundary_weight",
                                   "depth_gradient_sigma") if mg[k] < 0]
    if not -1.0 <= mg["feature_sim_threshold"] <= 1.0:
        bad.append("merge.feature_sim_threshold")
    if bad:
        raise ValueError("mcm settings out of range: {}".format(", ".join(bad)))


def parse_override(text):
    """'a.b=value' -> {'a': {'b': value}} with the value parsed as YAML."""
    if "=" not in text:
        raise ValueError("override must be key=value, got {!r}".format(text))
    key, value = text.split("=", 1)
    out = cur = {}
    parts = key.strip().split(".")
    for p in parts[:-1]:
        cur[p] = {}
        cur = cur[p]
    cur[parts[-1]] = yaml.safe_load(value)
    return out


def load_config(path=None, overrides=()):
    """Defaults <- YAML file <- overrides; validated.

    Args:
        path: YAML file or None.
        overrides: iterable of 'a.b=value' strings.
    """
    cfg = copy.deepcopy(DEFAULTS)
    if path:
        with open(path) as f:
            data = yaml.safe_load(f) or {}
        cfg = _merge(cfg, data)
    for o in overrides:
        cfg = _merge(cfg, parse_override(o))
    return validate(cfg)
