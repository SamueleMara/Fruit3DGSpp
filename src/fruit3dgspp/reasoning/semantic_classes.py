"""Four-class semantic field: target fruit (one species) / leaf / wood / background.

Pure computations on numpy arrays (no I/O, no rendering). The contract is
separate from the binary query of features.query and from the 3-class
semantic debugger:

    class ids     background 0, target_fruit 1, leaf 2, wood 3 (CLASS_NAMES order)
    prediction    -1 = UNKNOWN (a prediction status, never "background")
    annotation    255 = void / ignore in a reference label image (never background)

Evidence per Gaussian i with unit lifted feature f_i (frozen DINOv3 space):

  text (always available, zero-shot): for class c with prompt embeddings
      e_c1..e_cJ (species-specific target prompts, explicit leaf / wood /
      background competitors), count-normalised log-mean-exp pooling
          S_c(i) = tau_p log( (1/J) sum_j exp(cos(f_i, e_cj) / tau_p) ),
      which lies between the mean (tau_p -> inf) and the max (tau_p -> 0) of the
      prompt cosines: a multimodal class (background: wall, soil, pot, ...) is
      represented by its nearest description, and a class is not favoured for
      having more prompts (unlike a sum). Text logits l_c = S_c / tau and
      P_text = softmax(l).
  reference prototypes (optional, one labelled reference): per class with
      enough pure reference tokens, spherical k-means prototypes; the same
      pooling over a class's prototypes (or the max: nearest prototype) gives
      S^proto_c and P_proto = softmax over the SUPPORTED classes only.
  fusion with missing classes (fuse_prototypes): the reference decides among
      the classes it shows, the text decides how much mass goes to classes the
      reference does not show:
          P(c) = M * P_proto(c)   for supported c,  M = sum_{c supported} P_text(c)
          P(c) = P_text(c)        otherwise,
      so a class absent from the reference keeps its text evidence (it is not
      globally absent) and with all four classes supported P = P_proto.

All outputs are relative scores (softmax of similarities), not calibrated
probabilities. Status (class_status): UNKNOWN when the Gaussian has no valid
feature, fewer than min_views supporting views, or a top-2 probability margin
below min_margin (ambiguous); otherwise the argmax class.
"""

import numpy as np

CLASS_NAMES = ("background", "target_fruit", "leaf", "wood")
CLASS_IDS = {n: k for k, n in enumerate(CLASS_NAMES)}
TARGET = CLASS_IDS["target_fruit"]
UNKNOWN = -1
ANNOTATION_IGNORE = 255

STATUS_NAMES = {0: "known", 1: "unsupported (no valid feature)", 2: "low view support", 3: "ambiguous (small margin)"}


def fill_prompts(prompt_families, fruit_type):
    """Prompt families with "{fruit}" replaced by the species name.

    Raises ValueError for a missing / generic species name or a family that
    does not cover exactly the four classes.
    """
    ft = (fruit_type or "").strip()
    if not ft or ft.lower() in ("fruit", "fruits"):
        raise ValueError("semantic_field.fruit_type must name the species (e.g. lemon), not a generic 'fruit'")
    if set(prompt_families) != set(CLASS_NAMES):
        raise ValueError("semantic_field.prompts must give prompts for exactly {}".format(CLASS_NAMES))
    out = {c: [p.replace("{fruit}", ft) for p in prompt_families[c]] for c in CLASS_NAMES}
    if not any(ft.lower() in p.lower() for p in out["target_fruit"]):
        raise ValueError("no target_fruit prompt names the species {!r}".format(ft))
    return out


def all_prompts(families):
    """Every prompt in class order then list order (duplicates once)."""
    out = []
    for c in CLASS_NAMES:
        for p in families[c]:
            if p not in out:
                out.append(p)
    return out


def pooled_scores(cos, groups, reduce="logmeanexp", tau_pool=0.05):
    """Per-group pooled similarity from per-vector cosines.

    Args:
        cos: [n, V] cosines with V vectors (NaN rows = invalid).
        groups: list (one per output column) of index lists into V; an empty
            list gives a NaN column (no evidence for that class).
        reduce: "logmeanexp" (count-normalised, see module docstring), "max"
            (nearest vector) or "mean".
        tau_pool: log-mean-exp temperature (cosine units, > 0).

    Returns:
        [n, len(groups)] float64.
    """
    cos = np.asarray(cos, dtype=np.float64)
    out = np.full((cos.shape[0], len(groups)), np.nan)
    for k, g in enumerate(groups):
        if not len(g):
            continue
        x = cos[:, list(g)]
        if reduce == "max":
            out[:, k] = x.max(axis=1)
        elif reduce == "mean":
            out[:, k] = x.mean(axis=1)
        elif reduce == "logmeanexp":
            m = x.max(axis=1, keepdims=True)
            out[:, k] = (m[:, 0] + tau_pool * np.log(np.mean(np.exp((x - m) / tau_pool), axis=1)))
        else:
            raise ValueError("unknown pooling {!r}".format(reduce))
    return out


def softmax(z, axis=1):
    """Max-shifted softmax; NaN entries count as -inf (an absent class), all-NaN rows stay NaN."""
    z = np.asarray(z, dtype=np.float64)
    zz = np.where(np.isfinite(z), z, -np.inf)
    m = np.max(zz, axis=axis, keepdims=True)
    ok = np.isfinite(m)
    e = np.where(np.isfinite(zz), np.exp(zz - np.where(ok, m, 0.0)), 0.0)
    s = e.sum(axis=axis, keepdims=True)
    return np.where(ok & (s > 0), e / np.where(s > 0, s, 1.0), np.nan)


def text_probabilities(cos, families_index, tau, reduce="logmeanexp", tau_pool=0.0):
    """(scores S [n, 4], logits [n, 4], P_text [n, 4]) from prompt cosines.

    Args:
        cos: [n, V] cosines with the prompt embeddings.
        families_index: {class name: [column indices of its prompts]}.
        tau: softmax temperature (> 0).
        tau_pool: pooling temperature; 0 = tau.
    """
    groups = [families_index[c] for c in CLASS_NAMES]
    S = pooled_scores(cos, groups, reduce, tau_pool or tau)
    logits = S / tau
    return S, logits, softmax(logits)


def fuse_prototypes(p_text, s_proto, tau_proto):
    """Fused class probabilities (module docstring rule).

    Args:
        p_text: [n, 4] text probabilities (NaN rows = unsupported).
        s_proto: [n, 4] pooled prototype similarities, NaN columns for classes
            without prototypes (a NaN row = feature invalid).
        tau_proto: prototype softmax temperature (> 0).

    Returns:
        (P [n, 4], supported_classes [4] bool).
    """
    s = np.asarray(s_proto, dtype=np.float64)
    sup = np.any(np.isfinite(s), axis=0)
    P = np.array(p_text, dtype=np.float64, copy=True)
    if not sup.any():
        return P, sup
    pp = softmax(np.where(sup[None, :], s, np.nan) / tau_proto)
    M = np.nansum(np.where(sup[None, :], P, 0.0), axis=1, keepdims=True)
    fused = np.where(sup[None, :], M * np.nan_to_num(pp), P)
    rows = np.all(np.isfinite(P), axis=1) & np.all(np.isfinite(s[:, sup]), axis=1)
    P[rows] = fused[rows]
    return P, sup


def class_status(prob, valid, n_views, min_views, min_margin):
    """(class [n] int8 (-1 unknown), status [n] int8 (STATUS_NAMES), margin [n]).

    margin = top-1 minus top-2 probability (NaN where unsupported).
    """
    P = np.asarray(prob, dtype=np.float64)
    ok = np.asarray(valid, bool) & np.all(np.isfinite(P), axis=1)
    srt = np.sort(np.where(ok[:, None], P, 0.0), axis=1)
    margin = np.where(ok, srt[:, -1] - srt[:, -2], np.nan)
    status = np.zeros(len(P), np.int8)
    status[~ok] = 1
    status[ok & (np.asarray(n_views) < min_views)] = 2
    status[(status == 0) & (margin < min_margin)] = 3
    cls = np.where(status == 0, np.argmax(np.where(ok[:, None], P, -1.0), axis=1), UNKNOWN).astype(np.int8)
    return cls, status, margin


def confusion(pred, ref, n=len(CLASS_NAMES)):
    """[n, n + 1] counts: rows reference class, columns predicted class then UNKNOWN.

    Elements with ref < 0 (void / unlabelled) are skipped.
    """
    pred = np.asarray(pred)
    ref = np.asarray(ref)
    keep = (ref >= 0) & (ref < n)
    col = np.where(pred[keep] < 0, n, pred[keep])
    out = np.zeros((n, n + 1), np.int64)
    np.add.at(out, (ref[keep], col), 1)
    return out
