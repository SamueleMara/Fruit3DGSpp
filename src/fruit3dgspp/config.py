"""Configuration: defaults, YAML loading, overrides and schema validation.

Every option has a documented default in DEFAULTS; a YAML file may set any
subset. Unknown keys, wrong types and unsupported values raise ValueError (no
silent fallback). Frozen-camera / frozen-geometry / frozen-encoder contracts
are options that only accept true, so a config cannot switch them off. Numerical values are initial experimental
settings, not established optima. The resolved configuration is stored with every output.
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
    ("object_segmentation", "backend"): ("legacy_cc", "boundary_cc", "graph_cut", "joint", "mcm", "mcm_grow",
                                         "contrastive", "contrastive_mv"),
    ("contrastive_mv", "partition_mode"): ("radius_cc", "adaptive_cc", "signed"),
    ("contact_refine", "evidence_mode"): ("legacy", "conservative", "interior"),
    ("contact_refine", "cost_mode"): ("C0", "C1"),
    ("contrastive_mv", "cost_prior"): ("balanced", "em_prior_shift"),
    ("contrastive_mv", "fallback_partition"): ("adaptive_cc", "signed"),
    ("contrastive_mv", "negative_parent_scope"): ("fruit_supported", "fruit_level"),
    ("contrastive_mv", "cost_prior_scope"): ("all_edges", "non_repulsive"),
    ("contrastive_mv", "prior_consistency"): ("cost_only", "all_stages"),
    ("contrastive_mv", "allow_unknown_expansion"): (False,),
    ("region_growth", "mode"): ("local", "geodesic"),
    ("mcm", "sam_model_type"): ("vit_h", "vit_l", "vit_b"),
    ("mcm", "observability"): ("contribution", "front_depth"),
    ("mcm", "proposal_score_mode"): ("rendered", "direct_and_rendered", "region_fruit"),
    ("mcm", "association_mode"): ("baseline", "relation_evidence"),
    ("semantic_field", "fusion_mode"): ("equal", "reliability"),
    ("semantic_field", "decision"): ("argmax", "threshold"),
    ("semantic_field", "detection", "fruit_source"): ("text", "reference"),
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
        # DINO edge cue v of object-extract (opt-in; the stored build-graph cue is the default [1] / full): the
        # reliability-weighted mean of (1 - cos) over the listed scales valid at both endpoints, from the full
        # lifted field ("full") or a compressed one ("pca<d>", exact decoded cosine). Cached under
        # <out>/graph/feature_cues/<digest> with source hashes; topology and view evidence are never rebuilt.
        "visual_feature_scales": [1],
        "visual_feature_variant": "full",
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
            "background": ["background", "wall", "soil", "plant pot", "support structure"],
            # background sub-classes (used when listed in background_subclasses): scored as classes of their
            # own, then folded into background (reasoning.semantic_classes); each covers the real (orchard)
            # and the lab version of the surface: ground / grass outdoors, floor in the lab; sky outdoors,
            # roof (ceiling) in the lab
            "ground_floor": ["floor", "ground", "grass"],
            "sky_roof": ["sky", "roof"],
        },
        "background_subclasses": ["ground_floor", "sky_roof"],   # [] = four prompt families only
        # Class decision (reasoning.threshold_detection): "argmax" = best-fit labelling (every Gaussian gets its most
        # similar class; ambiguous only below min_margin); "threshold" = hierarchical detection as in Grounded-SAM's
        # detector: foreground (detection.foreground_prompts against background + sub-classes) first, then each
        # plant class detected on the foreground only where its own one-vs-rest confidence passes its own
        # threshold; nothing detected -> unknown. Zero-shot single-scale only.
        "decision": "argmax",
        "detection": {
            "foreground_prompts": ["{fruit} tree", "fruit tree", "tree", "plant"],
            "foreground_threshold": 0.5,      # c_fg >= this -> foreground (c_fg = sigmoid((S_fg - S_bg) / tau))
            "background_threshold": 0.5,      # 1 - c_fg >= this -> background; between the two -> unknown
            # one-vs-rest confidences on the foreground (>= 0.5 keeps them exclusive); t <-> similarity margin
            # tau * logit(t), with tau = 0.01: 0.9 -> 0.022, 0.99 -> 0.046, 0.995 -> 0.053
            "class_thresholds": {"target_fruit": 0.99, "leaf": 0.9, "wood": 0.9},
            # text: fruit / leaf / wood by the text one-vs-rest confidences above. reference: by detectors fit on
            # ONE labelled registered view (semantic_field.reference, mode registered_view; e.g. a binary fruit
            # mask), their fruit threshold chosen by block cross-validation on that view (reasoning.
            # reference_detection); the foreground step stays the text one
            "fruit_source": "text",
            "reference_fit": {
                "min_contribution": 0.5,  # visible in the reference view: compositing weight sum >= this (pixels)
                "inside": 0.9,            # labelled Gaussian: >= this share of its weight on fruit / non-fruit pixels
                "blocks": 8,              # blocks x blocks image grid ...
                "folds": 4,               # ... fold = block id % folds (cross-validation)
                "C": [0.01, 0.1, 1.0, 10.0],          # logistic-regression inverse L2 strengths tried
                # candidate fruit shares of the reference-visible foreground Gaussians
                "shares": [0.005, 0.01, 0.015, 0.02, 0.025, 0.03, 0.035, 0.04, 0.045, 0.05, 0.075, 0.1, 0.125,
                           0.15, 0.175, 0.2, 0.225, 0.25, 0.275, 0.3],
                "max_negatives": 120000,  # non-fruit rows per fit (random, seeded)
                "nonfruit_C": 1.0,        # leaf / wood / background classifier strength
                "nonfruit_threshold": 0.9,  # its probability needed for a detection (else unknown)
                "max_iter": 3000,
            },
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
        # Multi-scale fusion (reasoning.multiscale_semantics; opt-in, zero-shot only). [] = the single-scale path of
        # feature_scale (bit-identical). Otherwise every listed scale is scored with the same text scorer and the
        # class-centred log-probabilities are pooled with per-Gaussian reliability weights (convex log pool, not
        # independent Bayesian evidence); feature_scale must be one of them (its space id is the artifact's
        # space_id, used downstream for region descriptors / growth prototypes).
        "feature_scales": [],
        "fusion_mode": "reliability",     # equal (weight 1 per valid scale) | reliability (bounded weights below)
        "view_evidence_fusion": False,    # add the pooled per-view observation scores as one more (shared) witness
        "view_evidence_scale": 1,         # extraction scale of those per-view observations (must be in features.scales)
        "lambda_view": 1.0,               # weight multiplier of the per-view witness
        "reliability": {                  # initial, documented values (not calibrated)
            "support_half": 1.0,          # lift support s -> s / (s + support_half)
            "views_half": 2.0,            # supporting views n -> n / (n + views_half)
            "dispersion_weight": 1.0,     # x (1 - dispersion_weight * clip(lift dispersion, 0, 1))
            "view_mass_half": 1.0,        # per-view observation mass W -> W / (W + view_mass_half)
        },
        "min_effective_views": 0,         # fused status "low view support" below this effective view count (0 = off)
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
        # legacy_cc | boundary_cc (P6a) | graph_cut (P6b) | joint (P7) | mcm / mcm_grow / contrastive (opt-in)
        "backend": "graph_cut",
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
        "export_debug": True,         # growth/graph_edges.npz and growth PLYs (written only with --debug)
        # --- opt-in variants (multi-scale / instance-affinity spec) ---
        "instance_affinity_enabled": False,  # L += lambda_inst r_inst (-log a_inst) from the parent's
                                             # mcm/instance_affinity.npz (mcm.instance_affinity); hard instance
                                             # boundaries are vetoes; lambda_inst 0 reproduces the baseline
        "lambda_inst": 1.0,
        "reconcile_cores": False,     # merge adjacent parent cores with positive instance evidence (derived seeds)
        "reconcile_min_edges": 3,     # stored graph edges between the two cores
        "reconcile_min_affinity": 0.6,  # pooled a_inst over those edges
        "reconcile_max_hard_fraction": 0.2,  # share of those edges with a hard boundary status
        "reconcile_require_shape": True,  # the union must admit an identifiable shape fit (fruit_objects.fit_shape)
        "grow_supported_unknown": False,  # one-hop recovery of supported UNKNOWN Gaussians next to grown objects
        "unknown_min_views": 2,
        "unknown_target_margin": 0.05,    # max_c P - P(target) at most this (target top or near-top)
        "unknown_max_hops": 1,            # recovery rounds (each only from known members of the previous rounds)
    },
    # 3D contrastive instance features from the SAM proposal cache (reasoning.contrastive_instances, object-extract
    # backend contrastive; proposals: mcm.region_id). Settings chosen on dev views of tree01 / multifruit2.
    "contrastive_instances": {
        "dim": 16,                    # feature dimension D of the per-Gaussian unit vector
        "steps": 4000,                # optimisation steps, one random feature view each
        "lr": 0.01,                   # Adam learning rate
        "tau": 0.1,                   # InfoNCE temperature
        "pixels": 4096,               # sampled pixels per step
        "positives": 8,               # same-proposal partners per pixel
        "negatives": 256,             # other-proposal partners per pixel
        "pool": 60000,                # labelled pixels pre-sampled per view
        "fruit_share": 0.7,           # share of the pool on pixels rendered as target fruit
        "lambda_3d": 0.0,             # weight of the 3D k-NN feature agreement of fruit Gaussians (0 = off)
        "knn": 6,                     # neighbours of the 3D term
        "radius_nn_multiple": 5.0,    # link radius = this x median nearest-neighbour distance of fruit Gaussians
        "min_cos": 0.7,               # feature agreement a link needs
        "min_object_gaussians": 20,   # smaller components stay unresolved
        "seed": 0,
    },
    # Object-extract backend contrastive_mv (reasoning.contrastive_mv; spec
    # Fruit3DGSpp_CODEX_Multiview_Contrastive_Clustering.md). Initial settings, not established optima.
    "contrastive_mv": {
        "seed": 0,
        "embedding_source": "",       # obj_contrastive_* / emb_* artifact of the same field + proposals (train_3d off)
        "train_3d": False,            # E5: train a new embedding with the verified multi-view pair term
        "partition_mode": "signed",   # radius_cc (E0 / E1) | adaptive_cc (E2) | signed (E3 / E4 / E5)
        "grow": True,                 # competitive growth from the cores (E4); false = cores + refinement (E3b)
        "use_cosine": True,           # cues of the affinity (ablations fit a calibrator on the enabled cues only)
        "use_spatial": True,
        "use_multiview": True,        # also the hard cannot-links (they come from the multi-view evidence)
        "lambda_mv": 0.1,             # weight of the pair term (train_3d)
        "negative_margin": 0.2,       # m_neg of the DIFFERENT term
        "mv_warmup": 0.2,             # share of the steps with the pair term off ...
        "mv_ramp": 0.2,               # ... then a linear ramp over this share
        "max_pairs_per_step": 4096,   # pairs of each sign drawn per step
        "max_pairs_per_node": 32,     # cap of training pairs per node
        "spacing_k": 12,              # neighbours of the local spacing h_i
        "graph_k": 24,                # neighbours of the local candidate graph
        "max_local_distance": 6.0,    # candidate cutoff on d_ij (scale-free); not a classification threshold
        "mutual_graph": False,        # diagnostic: mutual k-NN only
        "lifted_edges": True,         # nonlocal pairs co-observed in reliable proposals
        "lifted_search_k": 48,        # neighbours searched for lifted candidates
        "max_lifted_per_node": 8,
        "max_lifted_distance": 12.0,
        "signature_chunk": 32,        # proposal masks per transpose render
        "observation_min_mass": 0.5,  # z_iv in pixel-equivalent compositing weight
        "observation_min_omega": 0.05,
        "observation_min_known": 0.5,
        "region_min_known": 0.35,     # rendered known coverage of a reliable proposal
        "region_min_fruit_share": 0.5,
        "region_min_quality": 0.0,    # SAM predicted_iou x stability gate (0 = off)
        "dominant_region_min": 0.6,
        "negative_parent_rule": True, # no negative evidence between proposals sharing a fruit-supported parent
        "negative_parent_scope": "fruit_supported",  # parents that discount negatives: fruit_supported (any
                                      # fruit-supported raw mask, composite ones included) | fruit_level (only
                                      # non-composite parents: a mask holding >= 2 fruit-supported proposals is a
                                      # cluster of several fruits and must not veto their separation; spec 5.2)
        "view_bin_degrees": 15.0,
        "evidence_alpha": 1.0,
        "evidence_kappa": 2.0,
        "positive_share": 0.85,       # SAME pseudo-label
        "negative_share": 0.15,       # DIFFERENT pseudo-label
        "min_evidence_bins": 2,
        "min_informative_mass": 1.0,
        "hard_min_bins": 3,           # hard cannot-link
        "hard_max_share": 0.05,
        "hard_max_positive_bin": 0.5,
        "calibrate": True,
        "calibration_l2": 0.01,
        "cost_prior": "balanced",     # balanced (spec: class-balanced fit, c = logit A) | em_prior_shift (declared
                                      # variant: c + log(pi / (1 - pi)) with pi the EM edge prior of the scene)
        "cost_prior_scope": "all_edges",  # edges the EM prior shift applies to: all_edges | non_repulsive (edges
                                      # with a DIFFERENT pseudo-label keep the class-balanced cost logit A)
        "prior_consistency": "cost_only",  # cost_only: the shift enters the signed costs only, cores / growth
                                      # thresholds read the unshifted A | all_stages: every stage reads the shifted
                                      # model (A = sigmoid(shifted cost); growth adds the edge shift to the intercept)
        "split_on_different": False,  # refinement also tries an objective-improving split of an instance holding an
                                      # internal edge with a DIFFERENT pseudo-label (anchors: hard, then DIFFERENT)
        "fallback_partition": "adaptive_cc",  # partition when calibration falls back (no DIFFERENT pseudo-labels):
                                      # adaptive_cc (arm E2 on the same graph) | signed (bootstrap coefficients);
                                      # chosen on lemons dev + the synthetic fixture, where signed cut fruits apart
        "calibration_blocks": 8,      # contiguous runs of sorted views alternating between the A / B blocks
        "calibration_min_examples": 50,
        "calibration_min_anchors": 10,
        "calibration_max_examples_per_node": 20,
        "core_min_affinity": 0.85,
        "core_min_positive_fraction": 0.8,
        "core_min_prototype_cosine": 0.7,
        "min_core_gaussians": 8,
        "grow_min_affinity": 0.65,
        "grow_margin": 0.10,
        "grow_max_passes": 20,
        "refine_max_sweeps": 5,
        "split_min_repulsive_fraction": 0.10,
        "min_object_gaussians": 20,
        "embedding_min_support": 5.0, # sum_v z_iv below this: cosine unknown (node attached after the partition)
        "allow_unknown_expansion": False,   # E6: not implemented (only false is accepted)
    },
    # Contact-aware refinement of backend contrastive_mv (reasoning.interior_evidence, reasoning.contact_refinement;
    # spec Fruit3DGSpp_CODEX_Contact_Aware_Instance_Refinement.md). Opt-in: with evidence_mode legacy and enabled
    # false the backend is unchanged and this section is not part of any artifact id. Initial design settings
    # fixed before any evaluation (spec values where it gives them), not established optima.
    "contact_refine": {
        "evidence_mode": "legacy",       # pair evidence: legacy | conservative (4.1 SAME gate) | interior (4.1 + 4.2)
        "positive_gate_p1": 0.75,        # 4.1: conditional dominant share of both nodes of a SAME vote
        "positive_gate_margin": 0.35,    # 4.1: conditional p1 - p2 of both nodes of a SAME vote
        "interior_rho_scale": 0.1,       # 4.2: rho_r = clip(scale sqrt(area_r / pi), rho_min, rho_max) pixels
        "interior_rho_min": 1.0,
        "interior_rho_max": 3.0,
        "interior_min_mass": 0.5,        # interior anchor: z kI in pixel-equivalent weight
        "interior_min_fraction": 0.35,   # interior anchor: kI
        "interior_min_p1": 0.85,         # interior anchor: conditional p1 of the interior response
        "interior_min_certainty": 0.5,   # interior anchor: conditional p1 - p2
        "enabled": False,                # M4: anchor-seeded local splits of the coarse partition, verified on the
                                         # validation camera block
        "anchor_min_node_views": 2,      # interior-anchor discovery views of a microcore node
        "anchor_edge_min_bins": 2,       # direction bins of SAME interior votes of a microcore edge
        "anchor_min_gaussians": 8,
        "anchor_min_cosine": 0.7,        # prototype merge cosine and mean member-to-prototype cosine
        "anchor_min_view_mass": 2.0,     # sum z of the anchor members in a view (co-visibility)
        "anchor_min_interior": 0.25,     # aggregate interior fraction kI of the anchor in a view
        "anchor_min_p1": 0.8,            # aggregate conditional dominance of the anchor in a view
        "relation_min_bins": 3,          # direction bins of a SAME / DIFFERENT anchor relation
        "relation_max_same_share": 0.2,  # contradictory bins allowed per supporting bin
        "relation_parent_drop_bins": 6,  # distinct + nested bins that drop the shared-parent veto ...
        "relation_parent_drop_max_cosine": 0.5,  # ... only for feature-distinguishable anchors
        "relation_hard_min_bins": 6,     # hard anchor relation: DIFFERENT bins, no SAME / NESTED bin
        "lifted_partners": 8,            # sampled lifted partners per anchor member
        "anchor_negative_affinity": 0.1, # affinity of a lifted pair between members of DIFFERENT anchors
        "anchor_positive_affinity": 0.9, # affinity of a lifted pair between members of SAME anchors
        "max_candidates": 5000,          # compute budget: coarse objects processed (not an expected fruit count)
        "max_pairs_per_object": 45,      # anchor pairs evaluated per object
        "cost_mode": "C0",               # C0 balanced base costs | C1 selective SAME-support shift (spec 7.1)
        "selective_shift_max": 2.0,      # C1: delta = clip(EM log-odds of the base affinity, 0, this)
        "split_reassign_sweeps": 3,
        "split_min_gaussians": 20,       # both children (spec: the minimum object size)
        "split_objective_tolerance": 0.05,  # normalised base cut cost of an accepted split
        "max_rounds": 4,                 # repeated splits per object
        "require_anchor_relation": True, # negative control (dev / synthetic only): false = two largest anchors
        "require_validation": True,      # negative control (dev / synthetic only): false = no held-out check
        "verify_max_views": 12,          # validation views rendered per candidate
        "verify_min_region_overlap": 0.3,   # interior-weighted mean coarse-object render over an eligible region
        "verify_min_child_share": 0.1,   # matched mass of each child (share of the denominator)
        "verify_min_gain": 0.05,         # mean bin gain X_H2 - X_H1
        "verify_min_bins": 2,            # qualified and supporting validation bins
        "verify_max_coverage_loss": 0.02,
        "verify_max_same_bins": 1,       # validation SAME bins of the anchor pair
        # embedding stage train-instance-field / contrastive_mv.train_3d (6.3, 6.4); both false = B5 / E5 exactly
        "embedding_anchor_pairs": False,  # R7: verified anchor pairs (discovery block) get half of each pair draw
        "embedding_boundary_2d": False,   # R8: 2D InfoNCE pixel reliability + omitted fragment negatives
    },
    # Visual debugger (command debug-field, fruit3dgspp.debug_field). Never part of an artifact id.
    "debug": {
        "view_count": 3,              # evenly spaced feature views (sorted names); `--debug-views all` / names
        "heldout_views": 0,           # + evenly spaced held-out views (not trained on)
        "problem_views": 0,           # + feature views with the largest direct-vs-rendered class disagreement
                                      #   (zero-shot semantic field; scanned over every feature view)
        "scales": [],                 # feature scales to show; [] = semantic field scales or features.scales
        "variants": [],               # lifted variants ("full", "pca<d>"); [] = full + every stored pca variant
        "pca_samples": 200000,        # tokens sampled (seeded) to fit the shared 3-component colour basis
        "crop_count": 3,              # close-ups per view: lowest rendered-vs-2D cosine tokens (fruit first)
        "min_known": 0.05,            # rendered coverage below which a pixel is "no observed valid mass"
        "feature_renders": True,
        "semantic_renders": True,
        "association_renders": True,
        "instance_renders": True,
        "contrastive_pairs": 3,       # contrastive layer: touching final-instance pairs (most local edges) shown
        "instance_problem_views": 2,  # contrastive layer: + views with the most unresolved fruit centres in view
        "contact_candidates": 8,      # contact sub-layer: accepted, then rejected candidates shown (crops)
        "contact_views": [],          # contact sub-layer: image names whose candidates are always shown
        "gaussian_ply": True,         # gaussians_debug.ply: checkpoint 3DGS records + one column per debug layer
        "native_gaussian_subsets": False,  # also fruit / leaf / wood / foreground 3DGS subsets (storage)
        "palette": {"target_fruit": [255, 200, 0], "leaf": [0, 180, 70], "wood": [145, 85, 40],
                    "background": [70, 85, 105], "unknown": [255, 0, 200], "no_mass": [0, 0, 0]},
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
        "export_views": 3,            # supporting 2D overlays, written only with --debug (0 = none)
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
        "export_views": 3,            # diagnostic panels under objects/<id>/mcm/views, only with --debug
        # --- opt-in variants (Fruit3DGSpp_CODEX_Multiscale_Semantics_Instance_Affinity_Visual_Debug.md) ---
        # region class evidence: "rendered" (3D field only, baseline) or "direct_and_rendered" (+ the same text
        # scorer on the view's own DINO tokens pooled in the region, confidence-weighted log pool; zero-shot only)
        # or "region_fruit" (the target class from the 2D self-trained proposal decisions of a region-fruit
        # semantic field: share of fruit-decided pixels >= region_fruit_min_share; other classes rendered)
        "proposal_score_mode": "rendered",
        "region_fruit_min_share": 0.5,
        "direct_token_half": 4.0,     # effective pure tokens n -> n / (n + direct_token_half) (direct confidence)
        "roi_feature_refinement": False,  # high-res ROI re-encoding: NOT implemented (needs the DINO env); refused
        # association: "baseline" (every co-observed disjoint pair is a cannot-link) or "relation_evidence"
        # (cannot-links split into DIFFERENT_HARD / DIFFERENT_SOFT / unknown by support and 3D boundary evidence;
        # only hard ones constrain unions and composites)
        "association_mode": "baseline",
        "hard_min_common_fraction": 0.5,  # both surfaces this observable in both views for a hard negative
        "hard_min_shared_gaussians": 16,  # co-observed participation on each side for a hard negative
        "hard_boundary_fraction": 0.5,    # share of direct 3D edges between the supports with a boundary cue
        "hard_adjacency_hops": 2,         # supports connected within this many graph hops count as adjacent
        "visibility_aware_voting": False,  # non-fruit votes of weakly contributing observations count as unknown
        "vote_min_omega": 0.25,           # omega = z_v / max z below this: weak observation
        "instance_affinity": False,       # export per-edge co-membership evidence (mcm/instance_affinity.npz)
        "instance_alpha": 1.0,            # a_inst = (S+ + alpha) / (S+ + S- + 2 alpha)
        "instance_reliability_half": 1.0,  # r_inst = (S / (S + half)) (n / (n + 2)) over evidential views n
        "instance_hard_min_views": 2,     # hard instance boundary: >= views with verified-different evidence
        "instance_hard_min_mass": 1.0,    # ... S- at least this
        "instance_hard_max_affinity": 0.2,  # ... and a_inst at most this
    },
    # region-fruit stage (fruit3dgspp.region_semantics): fruit evidence of a semantic field from SAM regions
    # classified by a scene-specific logistic regression self-trained on the field's own text scores
    # (pseudo labels; no annotation). Values chosen on tree01 dev views against an UNVERIFIED Grounded-SAM
    # reference (notes/fruit3dgspp_implementation_status.md, 2026-12-26), then checked on separate test views.
    "region_fruit": {
        "pseudo_positive_min": 0.8,   # pseudo positive: region text P(fruit) >= this (and fruit > leaf + wood)
        "pseudo_negative_max": 0.2,   # pseudo negative: region text P(fruit) <= this
        "foreground_first": True,     # foreground (fruit + leaf + wood > background) before fruit: background
                                      # regions are neither trained on nor called fruit
        "l2_per_region": 3.45e-3,     # L2 strength per training region: min mean_i s_i loss_i + l2/2 |w|^2
                                      # (independent of how many regions are trained on; 1 / (C n) of the
                                      # sum-of-losses convention: C 0.1 at n = 2899 dev regions)
        "accept": 0.8,                # region is fruit when the classifier probability >= this
        "max_training_regions": 200000,  # seeded subsample of the pseudo-labelled regions above this
        "max_iterations": 500,        # L-BFGS iterations
        "min_view_weight": 1e-6,      # a view counts for a Gaussian when its covered render weight exceeds this
        "self_training_rounds": 1,    # rounds > 1: pseudo labels from the previous round's lifted multi-view consensus
        "consensus_positive_min": 0.5,   # ... positive: mean rendered lifted fruit share over the region >= this
        "consensus_negative_max": 0.1,   # ... negative: <= this (foreground regions with foreground_first)
    },
    "execution": {
        "seed": 42,
        "device": "cuda",
        "fail_on_camera_change": True,
        "fail_on_geometry_change": True,
        "require_no_mask_access": True,
        # visual debug outputs of the stages (run_fruit3dgspp.py --debug): mcm/views panels, objects views/*.png,
        # graph/roi_edges.ply, growth debug PLYs / edge arrays, the one-shot reference token panel. Off: none
        # are written. Never part of an artifact id (outputs only).
        "debug": False,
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
    """Raise when a value's type differs from the default's at the same key (recursing into sections)."""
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
    """Value at the nested key tuple, e.g. ('mcm', 'region_id')."""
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
    if not 0.0 < vp["min_purity"] <= 1.0 or not 0.0 < vp["other_min_purity"] <= 1.0 \
            or vp["target_prototypes"] < 1 or vp["other_prototypes"] < 1 or vp["kmeans_iters"] < 1 \
            or any(not _is_int(v) for v in vp["ignore_values"]):
        raise ValueError("visual_prompt: min_purity in (0, 1], prototype counts and kmeans_iters >= 1, "
                         "ignore_values integers")
    sf = cfg["semantic_field"]
    if not {"background", "target_fruit", "leaf", "wood"} <= set(sf["prompts"]) or any(
            not isinstance(v, list) or not v or not all(isinstance(t, str) and t.strip() for t in v)
            for v in sf["prompts"].values()):
        raise ValueError("semantic_field.prompts must give non-empty prompt lists for background, target_fruit, "
                         "leaf, wood (plus optional background sub-class families)")
    from fruit3dgspp.reasoning.semantic_classes import active_families
    active_families(sf)               # background_subclasses name distinct extra families of semantic_field.prompts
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
    # reference prototypes / head are scored on the reference image's global (scale 1) tokens; the reference fruit
    # source of the threshold decision fits on the lifted field itself, at any scale
    ref_detectors = sf["decision"] == "threshold" and sf["detection"]["fruit_source"] == "reference"
    if sf["feature_scale"] != 1 and ref["mode"] != "none" and not ref_detectors:
        raise ValueError("semantic_field.feature_scale > 1 is zero-shot only: a reference is scored on the "
                         "global (scale 1) tokens (detection.fruit_source reference excepted)")
    if sf["temperature"] < 0 or sf["pooling_temperature"] < 0 or sf["prototypes"]["temperature"] <= 0:
        raise ValueError("semantic_field temperatures must be >= 0 (prototype temperature > 0)")
    _validate_fusion(cfg)
    if sf["decision"] == "threshold":
        _validate_detection(cfg)
    g = cfg["graph"]
    gsc = g["visual_feature_scales"]
    if not gsc or len(set(gsc)) != len(gsc) or any(s not in cfg["features"]["scales"] for s in gsc):
        raise ValueError("graph.visual_feature_scales {} must be distinct members of features.scales {}".format(
            gsc, cfg["features"]["scales"]))
    if not (g["visual_feature_variant"] == "full" or _is_pca_variant(g["visual_feature_variant"])):
        raise ValueError("graph.visual_feature_variant must be full or pca<d>, got {!r}".format(
            g["visual_feature_variant"]))
    _validate_debug(cfg["debug"])
    if set(cfg["object_graph"]["affinity_weights"]) - {"m", "v", "rgb", "plane", "k"}:
        raise ValueError("object_graph.affinity_weights keys must be among m, v, rgb, plane, k")
    _validate_mcm(cfg["mcm"])
    _validate_region_fruit(cfg["region_fruit"])
    _validate_region_growth(cfg["region_growth"])
    _validate_contrastive(cfg["contrastive_instances"])
    _validate_contrastive_mv(cfg["contrastive_mv"])
    _validate_contact_refine(cfg["contact_refine"], cfg["contrastive_mv"])
    if cfg["features"]["compression"] == "pca" and cfg["features"]["compression_dim"] < 1:
        raise ValueError("features.compression_dim must be >= 1 for PCA")
    return cfg


def _is_int(v):
    """True for a Python int that is not a bool (YAML true/false must not pass as 1/0)."""
    return isinstance(v, int) and not isinstance(v, bool)


def _is_pca_variant(v):
    """True for a compressed-field variant name pca<d> (d >= 1)."""
    return isinstance(v, str) and v.startswith("pca") and v[3:].isdigit() and int(v[3:]) >= 1


def _validate_fusion(cfg):
    """Multi-scale / per-view fusion keys of semantic_field (opt-in; zero-shot only)."""
    sf = cfg["semantic_field"]
    scales = cfg["features"]["scales"]
    fs = sf["feature_scales"]
    if fs and (len(set(fs)) != len(fs) or any(not _is_int(s) or s not in scales for s in fs)):
        raise ValueError("semantic_field.feature_scales {} must be distinct members of features.scales {}".format(
            fs, scales))
    if fs and sf["feature_scale"] not in fs:
        raise ValueError("semantic_field.feature_scale {} must be one of feature_scales {} (it names the artifact's "
                         "primary space)".format(sf["feature_scale"], fs))
    fused = bool(fs) or sf["view_evidence_fusion"]
    if fused and sf["reference"]["mode"] != "none":
        raise ValueError("multi-scale / per-view fusion is zero-shot only: a reference is scored on the global "
                         "tokens (tiled reference preprocessing is not implemented)")
    if sf["view_evidence_scale"] not in scales:
        raise ValueError("semantic_field.view_evidence_scale must be one of features.scales")
    rel = sf["reliability"]
    if set(rel) != {"support_half", "views_half", "dispersion_weight", "view_mass_half"} or any(
            isinstance(v, bool) or not isinstance(v, (int, float)) for v in rel.values()):
        raise ValueError("semantic_field.reliability needs numeric support_half, views_half, dispersion_weight, "
                         "view_mass_half")
    if rel["support_half"] <= 0 or rel["views_half"] <= 0 or rel["view_mass_half"] <= 0 or \
            not 0.0 <= rel["dispersion_weight"] <= 1.0 or sf["lambda_view"] < 0 or sf["min_effective_views"] < 0:
        raise ValueError("semantic_field.reliability halves must be > 0, dispersion_weight in [0, 1], lambda_view "
                         "and min_effective_views >= 0")


def _validate_debug(dc):
    """Ranges of the debug section (never part of an artifact id)."""
    bad = [k for k in ("view_count", "heldout_views", "problem_views", "crop_count")
           if not _is_int(dc[k]) or dc[k] < 0]
    if not _is_int(dc["pca_samples"]) or dc["pca_samples"] < 16:
        bad.append("pca_samples (>= 16)")
    if not 0.0 < dc["min_known"] < 1.0:
        bad.append("min_known")
    if any(not _is_int(s) or s < 1 for s in dc["scales"]):
        bad.append("scales")
    if any(not (v == "full" or _is_pca_variant(v)) for v in dc["variants"]):
        bad.append("variants (full | pca<d>)")
    need = {"target_fruit", "leaf", "wood", "background", "unknown", "no_mass"}
    if set(dc["palette"]) != need or any(not isinstance(c, list) or len(c) != 3 for c in dc["palette"].values()):
        bad.append("palette ({})".format(", ".join(sorted(need))))
    if bad:
        raise ValueError("debug settings out of range: {}".format(", ".join(bad)))


# Keys added after artifacts already existed, with the value that reproduces the earlier behaviour. A key at this
# value is left out of artifact digests (identity_section), so every id made before the key existed still holds;
# any other value enters the digest.
INTRODUCED_DEFAULTS = {
    "semantic_field": {"feature_scale": 1, "feature_scales": [], "fusion_mode": "reliability",
                       "view_evidence_fusion": False, "view_evidence_scale": 1, "lambda_view": 1.0,
                       "reliability": {"support_half": 1.0, "views_half": 2.0, "dispersion_weight": 1.0,
                                       "view_mass_half": 1.0},
                       "min_effective_views": 0, "decision": "argmax",
                       "detection": {"foreground_prompts": ["{fruit} tree", "fruit tree", "tree", "plant"],
                                     "foreground_threshold": 0.5, "background_threshold": 0.5,
                                     "class_thresholds": {"target_fruit": 0.99, "leaf": 0.9, "wood": 0.9},
                                     "fruit_source": "text",
                                     "reference_fit": {"min_contribution": 0.5, "inside": 0.9, "blocks": 8,
                                                       "folds": 4, "C": [0.01, 0.1, 1.0, 10.0],
                                                       "shares": [0.005, 0.01, 0.015, 0.02, 0.025, 0.03, 0.035,
                                                                  0.04, 0.045, 0.05, 0.075, 0.1, 0.125, 0.15,
                                                                  0.175, 0.2, 0.225, 0.25, 0.275, 0.3],
                                                       "max_negatives": 120000, "nonfruit_C": 1.0,
                                                       "nonfruit_threshold": 0.9, "max_iter": 3000}}},
    "graph": {"visual_feature_scales": [1], "visual_feature_variant": "full"},
    "mcm": {"proposal_score_mode": "rendered", "direct_token_half": 4.0, "roi_feature_refinement": False,
            "region_fruit_min_share": 0.5,
            "association_mode": "baseline", "hard_min_common_fraction": 0.5, "hard_min_shared_gaussians": 16,
            "hard_boundary_fraction": 0.5, "hard_adjacency_hops": 2, "visibility_aware_voting": False,
            "vote_min_omega": 0.25, "instance_affinity": False, "instance_alpha": 1.0,
            "instance_reliability_half": 1.0, "instance_hard_min_views": 2, "instance_hard_min_mass": 1.0,
            "instance_hard_max_affinity": 0.2},
    "region_growth": {"instance_affinity_enabled": False, "lambda_inst": 1.0, "reconcile_cores": False,
                      "reconcile_min_edges": 3, "reconcile_min_affinity": 0.6, "reconcile_max_hard_fraction": 0.2,
                      "reconcile_require_shape": True, "grow_supported_unknown": False, "unknown_min_views": 2,
                      "unknown_target_margin": 0.05, "unknown_max_hops": 1},
    "contact_refine": {"embedding_anchor_pairs": False, "embedding_boundary_2d": False},
}


# Output-only keys (what is written, never what is computed): hashed at these fixed values whatever their setting,
# so changing how many debug views are exported never renames an artifact (the values are the ones every existing
# artifact id was computed with).
PRESENTATION_KEYS = {"mcm": {"export_views": 4}, "objects": {"export_views": 4},
                     "region_growth": {"export_debug": True}}


def debug_enabled(cfg):
    """True when the stages write their visual debug outputs (execution.debug, set by --debug)."""
    return bool(cfg["execution"].get("debug", False))


def debug_count(cfg, n):
    """Number of debug views / panels to export: the configured `n` with --debug, 0 without."""
    return int(n) if debug_enabled(cfg) else 0


def identity_section(cfg, section, values=None):
    """Copy of a config section for an artifact digest, without introduced keys at their earlier-behaviour value.

    Args:
        cfg: full configuration; section: top-level name; values: the section dict to use instead of cfg[section]
            (e.g. a modified copy).
    Returns:
        dict: the section minus every INTRODUCED_DEFAULTS key whose value equals its introduction default, so a
        configuration that leaves the new options alone digests exactly as before they existed; output-only
        PRESENTATION_KEYS are set to their fixed digest value.
    """
    sec = copy.deepcopy(values if values is not None else cfg[section])
    for k, v in PRESENTATION_KEYS.get(section, {}).items():
        if k in sec:
            sec[k] = v
    for k, v in INTRODUCED_DEFAULTS.get(section, {}).items():
        if k in sec and sec[k] == v:
            del sec[k]
    return sec


def _validate_contrastive_mv(mv):
    """Ranges and interactions of the contrastive_mv section."""
    ints = {"spacing_k": 1, "graph_k": 1, "lifted_search_k": 2, "max_lifted_per_node": 0, "signature_chunk": 1,
            "min_evidence_bins": 1, "hard_min_bins": 1, "calibration_blocks": 2, "calibration_min_examples": 1,
            "calibration_min_anchors": 1, "calibration_max_examples_per_node": 1, "min_core_gaussians": 1,
            "grow_max_passes": 0, "refine_max_sweeps": 0, "min_object_gaussians": 1, "max_pairs_per_step": 1,
            "max_pairs_per_node": 1, "seed": 0}
    bad = [k for k, lo in ints.items() if not (_is_int(mv[k]) and mv[k] >= lo)]
    if _is_int(mv["signature_chunk"]) and mv["signature_chunk"] > 64:
        bad.append("signature_chunk (<= 64)")
    fr = ("observation_min_omega", "observation_min_known", "region_min_known", "region_min_fruit_share",
          "region_min_quality", "dominant_region_min", "positive_share", "negative_share", "hard_max_share",
          "hard_max_positive_bin", "core_min_affinity", "core_min_positive_fraction", "grow_min_affinity",
          "split_min_repulsive_fraction", "mv_warmup", "mv_ramp")
    bad += [k for k in fr if not 0.0 <= mv[k] <= 1.0]
    bad += [k for k in ("max_local_distance", "max_lifted_distance", "view_bin_degrees", "evidence_alpha",
                        "evidence_kappa") if not mv[k] > 0]
    bad += [k for k in ("observation_min_mass", "min_informative_mass", "calibration_l2", "lambda_mv",
                        "negative_margin", "grow_margin", "embedding_min_support") if not mv[k] >= 0]
    if not -1.0 <= mv["core_min_prototype_cosine"] <= 1.0:
        bad.append("core_min_prototype_cosine")
    if mv["negative_share"] >= mv["positive_share"]:
        bad.append("negative_share < positive_share")
    if mv["max_lifted_distance"] < mv["max_local_distance"]:
        bad.append("max_lifted_distance >= max_local_distance")
    if mv["mv_warmup"] + mv["mv_ramp"] > 1.0:
        bad.append("mv_warmup + mv_ramp <= 1")
    if not (mv["use_cosine"] or mv["use_spatial"] or mv["use_multiview"]) and mv["partition_mode"] == "signed":
        bad.append("signed partition needs at least one enabled cue")
    if mv["train_3d"] and mv["embedding_source"]:
        bad.append("train_3d trains its own embedding: embedding_source must be empty")
    if bad:
        raise ValueError("contrastive_mv settings out of range: {}".format(", ".join(sorted(set(bad)))))


def _validate_contact_refine(cr, mv):
    """Ranges and interactions of the contact_refine section."""
    ints = {"anchor_min_node_views": 1, "anchor_edge_min_bins": 1, "anchor_min_gaussians": 2,
            "relation_min_bins": 1, "relation_parent_drop_bins": 1, "relation_hard_min_bins": 1,
            "lifted_partners": 0, "max_candidates": 0, "max_pairs_per_object": 1, "split_reassign_sweeps": 0,
            "split_min_gaussians": 1, "max_rounds": 1, "verify_max_views": 1, "verify_min_bins": 1,
            "verify_max_same_bins": 0}
    bad = [k for k, lo in ints.items() if not (_is_int(cr[k]) and cr[k] >= lo)]
    fr = ("positive_gate_p1", "positive_gate_margin", "interior_min_fraction", "interior_min_p1",
          "interior_min_certainty", "anchor_min_interior", "anchor_min_p1", "relation_max_same_share",
          "verify_min_region_overlap", "verify_min_child_share", "verify_max_coverage_loss")
    bad += [k for k in fr if not 0.0 <= cr[k] <= 1.0]
    bad += [k for k in ("anchor_negative_affinity", "anchor_positive_affinity") if not 0.0 < cr[k] < 1.0]
    bad += [k for k in ("interior_rho_scale", "interior_rho_min") if not cr[k] > 0]
    bad += [k for k in ("interior_min_mass", "anchor_min_view_mass", "selective_shift_max",
                        "split_objective_tolerance") if not cr[k] >= 0]
    if not cr["interior_rho_max"] >= cr["interior_rho_min"]:
        bad.append("interior_rho_max >= interior_rho_min")
    if not -1.0 <= cr["anchor_min_cosine"] <= 1.0 or not -1.0 <= cr["relation_parent_drop_max_cosine"] <= 1.0:
        bad.append("cosine thresholds in [-1, 1]")
    if not -1.0 <= cr["verify_min_gain"] <= 1.0:
        bad.append("verify_min_gain")
    bad += [k for k in ("enabled", "require_anchor_relation", "require_validation", "embedding_anchor_pairs",
                        "embedding_boundary_2d") if not isinstance(cr[k], bool)]
    if cr["embedding_anchor_pairs"] and not mv["embedding_source"]:
        bad.append("embedding_anchor_pairs needs contrastive_mv.embedding_source (the embedding of the microcores)")
    if cr["enabled"] and mv["partition_mode"] != "signed":
        bad.append("enabled needs contrastive_mv.partition_mode signed (it refines the signed partition)")
    if bad:
        raise ValueError("contact_refine settings out of range: {}".format(", ".join(sorted(set(bad)))))


def _validate_contrastive(ci):
    """Ranges of the contrastive_instances section."""
    bad = [k for k in ("dim", "steps", "positives", "negatives", "pool", "knn", "min_object_gaussians")
           if not (_is_int(ci[k]) and ci[k] >= 1)]
    bad += [k for k, low in (("pixels", 2), ("seed", 0)) if not (_is_int(ci[k]) and ci[k] >= low)]
    bad += [k for k in ("lr", "tau", "radius_nn_multiple") if not ci[k] > 0]
    bad += [k for k in ("fruit_share",) if not 0.0 <= ci[k] <= 1.0]
    bad += [k for k in ("lambda_3d",) if not ci[k] >= 0]
    bad += [k for k in ("min_cos",) if not -1.0 <= ci[k] <= 1.0]
    if bad:
        raise ValueError("contrastive_instances settings out of range: {}".format(", ".join(sorted(set(bad)))))


def _validate_region_growth(rg):
    """Ranges of the region_growth section; switches not implemented in this version are refused."""
    bad = [k for k in ("max_relative_gap", "sigma_spatial", "sigma_dino", "sigma_mahalanobis", "sigma_plane",
                       "max_path_cost", "geodesic_max_score") if not rg[k] > 0]
    bad += [k for k in ("min_edge_affinity", "local_min_score") if not 0.0 <= rg[k] <= 1.0]
    bad += [k for k in ("weak_boundary_penalty", "local_margin", "geodesic_margin", "prototype_weight",
                        "mcm_prior_weight") if not rg[k] >= 0]
    if not _is_int(rg["max_rounds"]) or rg["max_rounds"] < 1:
        bad.append("max_rounds")
    if not _is_int(rg["prototype_count"]) or not 0 <= rg["prototype_count"] <= 4:
        bad.append("prototype_count (0..4)")
    bad += [k for k in ("reconcile_min_affinity", "reconcile_max_hard_fraction", "unknown_target_margin")
            if not 0.0 <= rg[k] <= 1.0]
    if not rg["lambda_inst"] >= 0:
        bad.append("lambda_inst")
    bad += [k for k, lo in (("reconcile_min_edges", 1), ("unknown_min_views", 0), ("unknown_max_hops", 1))
            if not _is_int(rg[k]) or rg[k] < lo]
    if bad:
        raise ValueError("region_growth settings out of range: {}".format(", ".join(bad)))
    for k in ("shape_refinement", "promote_seedless"):
        if rg[k]:
            raise ValueError("region_growth.{} is not implemented in this version".format(k))


def _validate_detection(cfg):
    """semantic_field.decision "threshold": thresholds in [0.5, 1], foreground prompts given, single scale; text
    fruit source zero-shot, reference fruit source with one registered labelled view and valid fit options."""
    from fruit3dgspp.reasoning.threshold_detection import check_thresholds
    sf = cfg["semantic_field"]
    det = sf["detection"]
    if not det["foreground_prompts"] or any(not isinstance(p, str) or not p.strip() for p in det["foreground_prompts"]):
        raise ValueError("semantic_field.detection.foreground_prompts must be a non-empty list of prompts")
    check_thresholds(det["foreground_threshold"], det["background_threshold"], det["class_thresholds"])
    if sf["feature_scales"] or sf["view_evidence_fusion"]:
        raise ValueError("semantic_field.decision threshold is implemented for the single-scale field only "
                         "(feature_scales [], view_evidence_fusion false)")
    if det["fruit_source"] == "text" and sf["reference"]["mode"] != "none":
        raise ValueError("semantic_field.decision threshold with detection.fruit_source text is zero-shot: "
                         "reference.mode must be none (use fruit_source reference for a labelled view)")
    if det["fruit_source"] == "reference":
        # the labelled view itself (reference.mode registered_view) is required by semantic-fit only: the later
        # stages read the finished field and carry no reference
        if sf["reference"]["mode"] not in ("none", "registered_view"):
            raise ValueError("detection.fruit_source reference needs a registered-view reference, not {}".format(
                sf["reference"]["mode"]))
        if sf["head"]["mode"] != "none":
            raise ValueError("detection.fruit_source reference fits its own detectors: head.mode must be none")
        rf = det["reference_fit"]
        if not (float(rf["min_contribution"]) > 0 and 0.5 < float(rf["inside"]) <= 1.0):
            raise ValueError("detection.reference_fit needs min_contribution > 0 and inside in (0.5, 1]")
        if not (_is_int(rf["blocks"]) and _is_int(rf["folds"]) and rf["folds"] >= 2
                and rf["blocks"] ** 2 >= rf["folds"]):
            raise ValueError("detection.reference_fit needs integer blocks, folds >= 2 and blocks^2 >= folds")
        if not rf["C"] or any(float(c) <= 0 for c in rf["C"]) or float(rf["nonfruit_C"]) <= 0:
            raise ValueError("detection.reference_fit C / nonfruit_C must be positive (C a non-empty list)")
        if not rf["shares"] or any(not 0.0 < float(r) < 1.0 for r in rf["shares"]):
            raise ValueError("detection.reference_fit.shares must be a non-empty list in (0, 1)")
        if not 0.5 <= float(rf["nonfruit_threshold"]) <= 1.0:
            raise ValueError("detection.reference_fit.nonfruit_threshold must lie in [0.5, 1]")
        if not (_is_int(rf["max_negatives"]) and rf["max_negatives"] >= 1 and _is_int(rf["max_iter"])):
            raise ValueError("detection.reference_fit max_negatives / max_iter must be positive integers")


def _validate_region_fruit(rf):
    """Ranges of the region_fruit section."""
    bad = [k for k in ("pseudo_positive_min", "pseudo_negative_max", "accept") if not 0.0 <= rf[k] <= 1.0]
    if not rf["pseudo_negative_max"] < rf["pseudo_positive_min"]:
        bad.append("pseudo_negative_max < pseudo_positive_min")
    if not rf["l2_per_region"] > 0:
        bad.append("l2_per_region")
    if not rf["min_view_weight"] >= 0:
        bad.append("min_view_weight")
    bad += [k for k in ("consensus_positive_min", "consensus_negative_max") if not 0.0 <= rf[k] <= 1.0]
    if not rf["consensus_negative_max"] < rf["consensus_positive_min"]:
        bad.append("consensus_negative_max < consensus_positive_min")
    bad += [k for k in ("max_training_regions", "max_iterations", "self_training_rounds")
            if isinstance(rf[k], bool) or not isinstance(rf[k], int) or rf[k] < 1]
    if bad:
        raise ValueError("region_fruit settings out of range: {}".format(", ".join(bad)))


def _validate_mcm(mc):
    """Numeric ranges of the mcm section (types are checked by _check_types)."""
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
    bad += [k for k, lo in counts.items() if not _is_int(mc[k]) or mc[k] < lo]
    if _is_int(mc["signature_chunk"]) and mc["signature_chunk"] > 64:
        bad.append("signature_chunk (<= 64)")
    mg = mc["merge"]
    ints = {"laplacian_ksize": 1, "adjacency_dilation": 1, "max_bbox_gap": 0, "max_merge_iterations": 0}
    bad += ["merge." + k for k, lo in ints.items() if not _is_int(mg[k]) or mg[k] < lo]
    bad += ["merge." + k for k in ("feature_margin", "feature_weight", "edge_strength_threshold", "edge_penalty",
                                   "log_sigma", "min_contact_ratio", "depth_diff_threshold",
                                   "depth_boundary_threshold", "depth_weight", "depth_boundary_weight",
                                   "depth_gradient_sigma") if mg[k] < 0]
    if not -1.0 <= mg["feature_sim_threshold"] <= 1.0:
        bad.append("merge.feature_sim_threshold")
    bad += [k for k in ("hard_min_common_fraction", "hard_boundary_fraction", "vote_min_omega",
                        "instance_hard_max_affinity", "region_fruit_min_share") if not 0.0 <= mc[k] <= 1.0]
    bad += [k for k in ("direct_token_half", "instance_alpha", "instance_reliability_half") if not mc[k] > 0]
    if not mc["instance_hard_min_mass"] >= 0:
        bad.append("instance_hard_min_mass")
    bad += [k for k, lo in (("hard_min_shared_gaussians", 1), ("hard_adjacency_hops", 1),
                            ("instance_hard_min_views", 1)) if not _is_int(mc[k]) or mc[k] < lo]
    if bad:
        raise ValueError("mcm settings out of range: {}".format(", ".join(bad)))
    if mc["roi_feature_refinement"]:
        raise ValueError("mcm.roi_feature_refinement is not implemented in this version (it needs the DINOv3 "
                         "encoder inside the rasterizer environment)")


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
