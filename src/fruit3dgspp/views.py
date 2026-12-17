"""Held-out view split: which registered cameras the feature stages may use.

Held-out views are excluded from every feature stage (lifting, observations,
graph free-space evidence, pair mining, contrastive training, feature
optimisation, query seeds and thresholds) because those stages only ever see
the cameras returned for the "features" split. They are used only by
`evaluate` (and rendered by `visualize`). The split is a rule on sorted image
names, fixed before any result is seen; it never looks at masks or scores.

Note: the frozen Gaussian geometry itself was optimised on all registered
views; held-out here means held out from the FEATURE pipeline only.
"""


def heldout_names(names, cfg_views):
    """Sorted held-out image names for a list of registered names.

    Args:
        names: registered image names (any order).
        cfg_views: config section "views" with
            holdout: explicit list of image names;
            holdout_every: k > 0 holds out every k-th name of the sorted list,
            starting at holdout_offset (0 <= offset < k); 0 disables the rule.

    Returns:
        sorted list of held-out names (explicit list union rule).

    Raises:
        ValueError: unknown explicit names, an invalid rule, or fewer than two
        views left for the feature stages.
    """
    ordered = sorted(names)
    explicit = list(cfg_views.get("holdout", []) or [])
    unknown = [n for n in explicit if n not in ordered]
    if unknown:
        raise ValueError("views.holdout names are not registered cameras: {}".format(unknown))
    k = int(cfg_views.get("holdout_every", 0) or 0)
    off = int(cfg_views.get("holdout_offset", 0) or 0)
    if k < 0 or (k > 0 and not 0 <= off < k):
        raise ValueError("views.holdout_every must be >= 0 and 0 <= holdout_offset < holdout_every")
    held = set(explicit)
    if k > 0:
        held.update(n for i, n in enumerate(ordered) if i % k == off)
    if len(ordered) - len(held) < 2:
        raise ValueError("held-out split leaves {} feature views; at least 2 are needed".format(
            len(ordered) - len(held)))
    return sorted(held)


def split_cameras(cams, cfg_views):
    """(feature cameras, held-out cameras, info) of a camera list (order kept).

    info records the rule and the resolved names (written to stage records).
    """
    held = set(heldout_names([c.image_name for c in cams], cfg_views))
    feat = [c for c in cams if c.image_name not in held]
    out = [c for c in cams if c.image_name in held]
    info = {"heldout": sorted(held), "n_feature_views": len(feat), "n_heldout_views": len(out),
            "rule": {"holdout": list(cfg_views.get("holdout", []) or []),
                     "holdout_every": int(cfg_views.get("holdout_every", 0) or 0),
                     "holdout_offset": int(cfg_views.get("holdout_offset", 0) or 0)}}
    return feat, out, info
