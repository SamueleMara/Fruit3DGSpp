"""Labelled-image prompts: class prototypes from annotated prompt images (Stage E, image variant).

The text query compares lifted Gaussian features with dino.txt text vectors.
An image prompt replaces those text vectors with feature PROTOTYPES pooled
from the dense DINOv3 tokens of one or more prompt images whose pixels carry
class labels (e.g. a fruit mask). Everything after the prompt (query,
instances, evaluation) is the text pipeline unchanged: prototypes are stored
with the same contract as text embeddings (labels, [C, D] unit vectors,
space_id), in the raw DINOv3 visual space the Gaussians were lifted in.

Per prompt image (original resolution H x W, encoder grid of gh x gw tokens):
  1. label map L [H, W]: class index per pixel, -1 = ignored (read_label_image);
  2. token coverage a_tc = |{p in footprint(t) : L(p) = c}| / |footprint(t)|,
     with the production pixel -> token association (pixel centres,
     fruit3dgspp.features.grid.pixel_token_index);
  3. a token is a sample of class c when c is its strict majority class and
     a_tc >= min_purity (target) / other_min_purity (other classes); mixed
     boundary tokens are not used, except that with target_precedence a token
     with target coverage >= min_purity is a target sample even as a minority;
  4. per class, spherical k-means of the unit sample tokens (pooled over all
     prompt images) gives k_c unit prototypes (k = 1: the normalised mean).
The query then scores s+ = max over target prototypes, s- = max over
competitor prototypes (query.target_reduce: max), i.e. nearest-prototype
classification; P = sigmoid((s+ - s-) / T) >= 0.5 <=> the nearest prototype is
a target prototype.

Labels of one prompt are prefixed with its prompt id ("<id>/<class>.<j>") so
two prompts stored in one run folder can never be confused by _load_text.
"""

import hashlib
import json

import numpy as np

PROMPT_SOURCE = "labelled_image"


def read_label_image(path, classes, rest_label="", ignore_values=()):
    """Class-index map of a single-channel label image.

    Args:
        path: label PNG (modes 1, L, P, I, I;16: one value per pixel; P uses
            palette indices). RGB images are refused (no colour decoding).
        classes: ordered mapping class name -> list of pixel values.
        rest_label: class name for every pixel whose value is in no class and
            not ignored; "" = such pixels are ignored.
        ignore_values: pixel values that are always ignored.

    Returns:
        (labels [H, W] int64 with -1 = ignored, class names in index order:
        the names of `classes`, then rest_label when given).
    """
    from PIL import Image
    if not classes:
        raise ValueError("visual_prompt.classes must name at least one class")
    names = list(classes)
    if rest_label:
        if rest_label in names:
            raise ValueError("rest_label {!r} is also listed in classes".format(rest_label))
        names.append(rest_label)
    with Image.open(path) as im:
        if im.mode not in ("1", "L", "P", "I", "I;16"):
            raise ValueError("label image {} has mode {}: a single-channel label image is required".format(path, im.mode))
        a = np.asarray(im).astype(np.int64)
    seen = {}
    for k, name in enumerate(classes):
        vals = classes[name]
        if not isinstance(vals, (list, tuple)) or not vals:
            raise ValueError("visual_prompt.classes.{} must list pixel values".format(name))
        for v in vals:
            if v in seen:
                raise ValueError("pixel value {} is listed for both {} and {}".format(v, seen[v], name))
            seen[v] = name
    labels = np.full(a.shape, len(classes) if rest_label else -1, dtype=np.int64)
    for k, name in enumerate(classes):
        labels[np.isin(a, list(classes[name]))] = k
    if len(ignore_values):
        labels[np.isin(a, list(ignore_values))] = -1
    return labels, names


def token_class_coverage(labels, n_classes, grid):
    """Fraction of every token footprint covered by each class.

    Args:
        labels: [orig_h, orig_w] class index per pixel (-1 ignored); must have
            the prompt image's original size.
        n_classes: number of classes C.
        grid: GridTransform of the prompt image's feature map.

    Returns:
        (coverage [gh*gw, C] float64 = class pixels / footprint pixels
        (ignored pixels count in the footprint, so they lower the purity),
        footprint pixel counts [gh*gw] int64).
    """
    from fruit3dgspp.features.grid import pixel_token_index
    H, W = labels.shape
    if (H, W) != (grid.orig_h, grid.orig_w):
        raise ValueError("label image is {}x{} but the prompt image is {}x{}".format(H, W, grid.orig_h, grid.orig_w))
    idx = pixel_token_index(grid, H, W)
    T = grid.grid_h * grid.grid_w
    inside = idx >= 0
    count = np.bincount(idx[inside], minlength=T)
    cov = np.zeros((T, n_classes))
    for c in range(n_classes):
        m = inside & (labels == c)
        cov[:, c] = np.bincount(idx[m], minlength=T)
    return cov / np.maximum(count, 1)[:, None], count


def assign_tokens(coverage, token_valid, min_purity, precedence=None):
    """Class of every token usable as a prototype sample, -1 otherwise.

    A token is a sample of class c when c covers strictly more of its
    footprint than any other class and at least min_purity[c] of it.
    With precedence = class index k, a token covered by k for at least
    min_purity[k] is a sample of k even when k is not its majority class
    (small targets: their border tokens are mostly context).

    Args:
        coverage: [T, C] from token_class_coverage.
        token_valid: [T] bool (False on padding / invalid tokens).
        min_purity: scalar or [C] per-class thresholds, each in (0, 1]
            (e.g. 1.0 for competitor classes: only tokens without any target pixel).
        precedence: optional class index (the target).
    """
    pur = np.broadcast_to(np.asarray(min_purity, dtype=np.float64), (coverage.shape[1],))
    if np.any(pur <= 0.0) or np.any(pur > 1.0):
        raise ValueError("visual_prompt purities must be in (0, 1], got {}".format(min_purity))
    best = np.argmax(coverage, axis=1)
    s = np.sort(coverage, axis=1)
    top, second = s[:, -1], (s[:, -2] if coverage.shape[1] > 1 else np.zeros(len(s)))
    valid = np.asarray(token_valid, bool)
    ok = valid & (top >= pur[best]) & (top > second)
    out = np.where(ok, best, -1)
    if precedence is not None:
        out[valid & (coverage[:, precedence] >= pur[precedence])] = precedence
    return out


def _unit(x):
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-12)


def spherical_kmeans(x, k, seed, iters=100):
    """Spherical k-means (cosine) of unit rows, k-means++ initialisation.

    Args:
        x: [n, D] samples (normalised here).
        k: number of prototypes (>= 1); with n <= k every sample is its own
            prototype (k_eff = n).
        seed: RNG seed of the initialisation (deterministic).
        iters: maximum Lloyd iterations (stops when assignments are stable).

    Returns:
        (centroids [k_eff, D] float64 unit rows, assignment [n] int64, sizes [k_eff]).
    """
    x = _unit(np.asarray(x, dtype=np.float64))
    n = len(x)
    if n == 0:
        raise ValueError("no samples to cluster")
    if k < 1:
        raise ValueError("k must be >= 1")
    if n <= k:
        return x.copy(), np.arange(n), np.ones(n, np.int64)
    if k == 1:
        return _unit(x.mean(0, keepdims=True)), np.zeros(n, np.int64), np.array([n])
    rng = np.random.default_rng(seed)
    c = [x[rng.integers(n)]]
    d = 1.0 - x @ c[0]
    for _ in range(1, k):                       # k-means++: sample proportional to cosine distance^2
        p = np.maximum(d, 0) ** 2
        j = rng.choice(n, p=p / p.sum()) if p.sum() > 0 else rng.integers(n)
        c.append(x[j])
        d = np.minimum(d, 1.0 - x @ x[j])
    C = np.stack(c)
    assign = None
    for _ in range(iters):
        new = np.argmax(x @ C.T, axis=1)
        if assign is not None and np.array_equal(new, assign):
            break
        assign = new
        for j in range(k):
            m = assign == j
            if m.any():
                C[j] = _unit(x[m].sum(0))
            else:                               # empty cluster: re-seed at the worst-fitting sample
                C[j] = x[np.argmin(np.max(x @ C.T, axis=1))]
    assign = np.argmax(x @ C.T, axis=1)
    return C, assign, np.bincount(assign, minlength=k)


def build_prototypes(samples, class_names, target, n_target, n_other, seed, iters=100, prefix=""):
    """Prototypes of every class from its pooled sample tokens.

    Args:
        samples: dict class name -> [n_c, D] unit tokens (classes without
            samples may be absent or empty).
        class_names: all class names, in label order.
        target: the class queried as foreground.
        n_target, n_other: prototypes for the target / every other class.
        seed, iters: spherical_kmeans settings.
        prefix: label prefix (the prompt id).

    Returns:
        dict: labels [C'] str, vectors [C', D] float32, targets / competitors
        (label lists), classes {name: {samples, prototypes, cluster_sizes}}.

    Raises:
        ValueError when the target or every competitor class has no sample
        (nothing is invented for a class that the prompt does not show).
    """
    if target not in class_names:
        raise ValueError("visual_prompt.target {!r} is not a class ({})".format(target, class_names))
    if not len(samples.get(target, ())):
        raise ValueError("no prompt token of class {!r} reaches visual_prompt.min_purity".format(target))
    labels, vecs, targets, competitors, info = [], [], [], [], {}
    for ci, name in enumerate(class_names):
        x = samples.get(name)
        if x is None or not len(x):
            info[name] = {"samples": 0, "prototypes": 0, "cluster_sizes": []}
            continue
        k = n_target if name == target else n_other
        C, _, sizes = spherical_kmeans(x, k, seed + ci, iters)
        info[name] = {"samples": int(len(x)), "prototypes": int(len(C)), "cluster_sizes": sizes.tolist()}
        for j in range(len(C)):
            lab = "{}{}.{}".format(prefix + "/" if prefix else "", name, j)
            labels.append(lab)
            vecs.append(C[j])
            (targets if name == target else competitors).append(lab)
    if not competitors:
        raise ValueError("the prompt has no competitor sample: label (or keep rest_label for) the non-target pixels")
    return {"labels": labels, "vectors": np.stack(vecs).astype(np.float32), "targets": targets,
            "competitors": competitors, "classes": info}


def nearest_prototype_target(tokens, vectors, n_labels_target_mask):
    """Boolean [T]: the nearest prototype of each unit token is a target prototype.

    Args:
        tokens: [T, D] unit tokens.
        vectors: [C, D] unit prototypes.
        n_labels_target_mask: [C] bool, True for target prototypes.
    """
    return np.asarray(n_labels_target_mask, bool)[np.argmax(np.asarray(tokens, np.float32) @ vectors.T, axis=1)]


def make_prompt_id(image_shas, mask_shas, settings):
    """Deterministic id 'vp_<10 hex>' of a prompt (image bytes, label bytes, settings)."""
    key = json.dumps({"images": list(image_shas), "masks": list(mask_shas), "settings": settings}, sort_keys=True)
    return "vp_" + hashlib.sha1(key.encode()).hexdigest()[:10]
