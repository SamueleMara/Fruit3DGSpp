"""One labelled reference image for the four-class semantic field.

A reference is ONE explicitly supplied label image (human annotation, or a
pseudo-label the user declares as such) for ONE image:

  * mode "registered_view": the image is a registered view of the scene (its
    bytes equal a dataset image). Its labels supervise prototypes, the token
    head AND the rendered 3D loss (training.semantic_head).
  * mode "external_prototypes": any other image. Its labels give visual
    prototypes / token supervision only; it never enters a rendered loss.

Label encoding (explicit, nothing inferred): reference.class_map lists
{value: <pixel value>, class: <name>} entries with names
    background, target_fruit, leaf, wood   one class each
    non_target                             partial label: one of background / leaf / wood
                                           (legacy binary masks: the complement of the
                                           fruit is NOT invented as background)
    ignore                                 void (canonical value 255 in the new format)
Every pixel value must be listed: an unlisted value fails (a misread mask is
never silently treated as background). The old binary convention (255 = fruit
in the v6 prompt masks) is therefore only readable with an explicit map such
as [{value: 255, class: target_fruit}, {value: 0, class: non_target}].

Labels are LABEL SETS: pixel p carries the index of a set of admissible class
ids (or -1 = void). A full four-class label has singleton sets; a partial
label has a larger set. Losses use -log sum_{c in set} P_c (the marginal
likelihood of the observed set), so unknown leaf / wood are never pushed to
background.

Soft token statistics (soft_token_labels) keep the fraction instead of a
hard token class: with the production pixel -> token map,
    a_t   annotated fraction of the token footprint (void lowers it),
    q_ts  share of label set s among the token's annotated pixels,
    purity_t  max_s (set-s pixels / footprint pixels).
Small fruits whose tokens are mixed stay useful as soft samples; only pure
interior tokens become prototype samples.
"""

import numpy as np

from fruit3dgspp.reasoning.semantic_classes import CLASS_IDS, CLASS_NAMES

PARTIAL_NAMES = {"non_target": tuple(CLASS_IDS[c] for c in ("background", "leaf", "wood"))}
ALLOWED_NAMES = tuple(CLASS_NAMES) + tuple(PARTIAL_NAMES) + ("ignore",)


def label_sets_from_map(class_map):
    """(value -> set index dict, label sets list of class-id tuples, set names) of a class map.

    Args:
        class_map: list of {"value": int, "class": name}.

    Raises:
        ValueError for unknown names, duplicate values or a map without any class.
    """
    sets, names, lookup = [], [], {}
    for e in class_map:
        if not isinstance(e, dict) or set(e) != {"value", "class"} or isinstance(e["value"], bool) \
                or not isinstance(e["value"], int):
            raise ValueError("reference.class_map entries must be {{value: <int>, class: <name>}}, got {!r}".format(e))
        v, n = int(e["value"]), e["class"]
        if n not in ALLOWED_NAMES:
            raise ValueError("reference.class_map class {!r} is not one of {}".format(n, ALLOWED_NAMES))
        if v in lookup:
            raise ValueError("pixel value {} is mapped twice in reference.class_map".format(v))
        if n == "ignore":
            lookup[v] = -1
            continue
        if n not in names:
            names.append(n)
            sets.append((CLASS_IDS[n],) if n in CLASS_IDS else PARTIAL_NAMES[n])
        lookup[v] = names.index(n)
    if not sets:
        raise ValueError("reference.class_map maps no pixel value to a class")
    return lookup, sets, names


def read_reference_labels(path, class_map):
    """Label-set index map of a single-channel reference label image.

    Returns:
        (labels [H, W] int64: label-set index, -1 = void; label sets; set names;
        value histogram {value: pixels}).

    Raises:
        ValueError for a multi-channel image or any pixel value missing from the map.
    """
    from PIL import Image
    lookup, sets, names = label_sets_from_map(class_map)
    with Image.open(path) as im:
        if im.mode not in ("1", "L", "P", "I", "I;16"):
            raise ValueError("reference label {} has mode {}: an indexed / single-channel image is required "
                             "(no colour decoding)".format(path, im.mode))
        a = np.asarray(im).astype(np.int64)
    vals, counts = np.unique(a, return_counts=True)
    unknown = [int(v) for v in vals if int(v) not in lookup]
    if unknown:
        raise ValueError("reference label {} has pixel values {} that reference.class_map does not list".format(
            path, unknown[:10]))
    labels = np.full(a.shape, -1, dtype=np.int64)
    for v, k in lookup.items():
        labels[a == v] = k
    return labels, sets, names, {int(v): int(c) for v, c in zip(vals, counts)}


def labels_to_size(labels, H, W):
    """Label map at (H, W): unchanged when equal, nearest-neighbour for an exact integer factor.

    Index labels are never interpolated; any other size mismatch fails (the
    reference must be pixel-aligned with the camera it is registered to).
    """
    h, w = labels.shape
    if (h, w) == (H, W):
        return labels
    fy, fx = h / float(H), w / float(W)
    integer = abs(fy - round(fy)) < 1e-9 or abs(1.0 / fy - round(1.0 / fy)) < 1e-9
    if abs(fy - fx) > 1e-9 or not integer:
        raise ValueError("reference labels are {}x{} but the camera renders {}x{} (no exact integer factor)".format(
            h, w, H, W))
    ys = np.minimum(((np.arange(H) + 0.5) * fy).astype(np.int64), h - 1)
    xs = np.minimum(((np.arange(W) + 0.5) * fx).astype(np.int64), w - 1)
    return labels[ys][:, xs]


def soft_token_labels(labels, n_sets, grid):
    """Soft token statistics of a label-set map on a feature grid.

    Args:
        labels: [orig_h, orig_w] label-set index (-1 void), at the image's original size.
        n_sets: number of label sets.
        grid: GridTransform of the image's feature map.

    Returns:
        dict a [T] annotated fraction, q [T, S] conditional set shares (rows
        sum to 1 where a > 0), cov [T, S] set pixels / footprint pixels,
        purity [T], footprint [T] pixel counts.
    """
    from fruit3dgspp.features.visual_prompt import token_class_coverage
    cov, count = token_class_coverage(labels, n_sets, grid)
    a = cov.sum(axis=1)
    q = np.where(a[:, None] > 0, cov / np.maximum(a, 1e-12)[:, None], 0.0)
    return {"a": a, "q": q, "cov": cov, "purity": cov.max(axis=1) if n_sets else np.zeros(len(a)),
            "footprint": count}


def prototype_samples(soft, sets, token_valid, min_purity):
    """{class id: token indices} of pure tokens of single-class label sets.

    A token is a sample of class c when one singleton set {c} covers at least
    min_purity of its whole footprint (void counts against it) and the token
    is valid. Partial sets (non_target) give no prototype samples.
    """
    out = {}
    tv = np.asarray(token_valid, bool).reshape(-1)
    for s, cls in enumerate(sets):
        if len(cls) != 1:
            continue
        idx = np.nonzero(tv & (soft["cov"][:, s] >= min_purity))[0]
        out[int(cls[0])] = idx
    return out


def set_membership(sets, n_classes=len(CLASS_NAMES)):
    """[S, C] float 0/1 matrix: class c belongs to label set s."""
    M = np.zeros((len(sets), n_classes))
    for s, cls in enumerate(sets):
        M[s, list(cls)] = 1.0
    return M
