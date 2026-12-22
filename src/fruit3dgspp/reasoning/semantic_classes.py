"""Four-class semantic field: target fruit (one or several named species) / leaf / wood / background.

Pure computations on numpy arrays (no I/O, no rendering). The contract is
separate from the binary query of features.query and from the 3-class
semantic debugger:

    class ids     background 0, target_fruit 1, leaf 2, wood 3 (CLASS_NAMES order)
    sub-classes   optional extra prompt families (semantic_field.background_subclasses, e.g.
                  ground_floor {floor, ground, grass}, sky_roof {sky, roof}) that are scored as
                  classes of their own and then folded into background (see text_probabilities)
    prediction    -1 = UNKNOWN (a prediction status, never "background")
    annotation    255 = void / ignore in a reference label image (never background)

Evidence per Gaussian i with unit lifted feature f_i (frozen DINOv3 space):

  text (always available, zero-shot): for class c with prompt embeddings
      e_c1..e_cJ (species-specific target prompts, explicit leaf / wood /
      background competitors), count-normalised log-mean-exp pooling (a
      multi-species target is pooled per species, then the best species)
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

  background sub-classes: a family k beyond the four classes (ground / floor,
      sky / roof, ...) gets its own pooled score S_k and logit l_k = S_k / tau
      in the same softmax, so a ground token is not forced to pick between a
      diluted background pool and leaf / wood. Its mass then belongs to
      background: P(background) = P_bg + sum_k P_k, which is the softmax of the
      four-class logits with the background logit replaced by
          l_bg' = log( exp(l_bg) + sum_k exp(l_k) ),
      so every output stays four-class (S_bg' = tau * l_bg').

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


def family_names(prompt_families):
    """Prompt family names in scoring order: the four CLASS_NAMES, then the background sub-classes.

    A family that is not one of CLASS_NAMES is a background sub-class (module docstring); its
    position follows the mapping's own order (the order of semantic_field.background_subclasses
    when built by active_families).
    """
    return list(CLASS_NAMES) + [k for k in prompt_families if k not in CLASS_NAMES]


def active_families(sf):
    """The prompt families of a semantic_field config section: the four classes plus the listed sub-classes.

    Args:
        sf: the semantic_field section; sf["prompts"] holds the prompt lists of every family and
            sf["background_subclasses"] (default none) names the extra families that are used, in order.
    Returns:
        {family: [prompt templates]}: CLASS_NAMES first, then the background sub-classes.
    Raises:
        ValueError: a listed sub-class has no prompts or is one of the four classes.
    """
    subs = list(sf.get("background_subclasses", []) or [])
    bad = [k for k in subs if k in CLASS_NAMES or k not in sf["prompts"]]
    if bad or len(set(subs)) != len(subs):
        raise ValueError("semantic_field.background_subclasses {} must name distinct prompt families of "
                         "semantic_field.prompts other than {}".format(subs, CLASS_NAMES))
    return {k: list(sf["prompts"][k]) for k in list(CLASS_NAMES) + subs}


def fruit_species(fruit_type):
    """Target species of semantic_field.fruit_type, in the given order, duplicates once.

    Accepts one species ("lemon"), a comma-separated list ("lemon,apricot,peach")
    or a YAML list. A scene with several species (multi-fruit tree) names every
    one; all of them form the single target_fruit class.

    Raises ValueError for an empty value or a generic name ("fruit"): the
    prompts are species-specific on purpose (a generic "fruit" prompt is a
    different, untested query).
    """
    items = fruit_type if isinstance(fruit_type, (list, tuple)) else str(fruit_type or "").split(",")
    out = []
    for s in (str(x).strip() for x in items):
        if s and s not in out:
            out.append(s)
    if not out or any(s.lower() in ("fruit", "fruits") for s in out):
        raise ValueError("semantic_field.fruit_type must name the species (e.g. lemon, or lemon,apricot,peach for "
                         "a multi-species scene), not a generic 'fruit'; got {!r}".format(fruit_type))
    return out


def species_slug(fruit_type):
    """Short id token of the target species ("lemon", "lemon-apricot-peach") for run ids."""
    return "-".join(s.replace(" ", "_") for s in fruit_species(fruit_type))


def species_prompt_groups(prompt_families, fruit_type):
    """{class: [[prompts of one group], ...]}: one group per species for templates with "{fruit}".

    target_fruit (and any other family whose templates use "{fruit}") gets one
    group per species (the family's prompts, in order, filled with that species;
    species-free prompts belong to every group); every other family is a single group. text_probabilities pools
    within a group and takes the best group, so with one species this is
    exactly the single-species score.
    """
    species = fruit_species(fruit_type)
    if not set(CLASS_NAMES) <= set(prompt_families):
        raise ValueError("semantic_field.prompts must give prompts for {} (plus optional background "
                         "sub-classes)".format(CLASS_NAMES))
    out = {}
    for c in family_names(prompt_families):
        fam = list(prompt_families[c])
        # list order kept (prompt order is part of the semantic id payload)
        out[c] = [[p.replace("{fruit}", s) for p in fam] for s in species] if any("{fruit}" in p for p in fam) \
            else [fam]
    for s, g in zip(species, out["target_fruit"]):
        if not any(s.lower() in p.lower() for p in g):
            raise ValueError("no target_fruit prompt names the species {!r}".format(s))
    return out


def fill_prompts(prompt_families, fruit_type):
    """Prompt families with "{fruit}" replaced by the species name(s): {class: [prompts]} (flat, each once).

    Several species (fruit_species) give every "{fruit}" template once per
    species. Background sub-class families are kept (after the four classes).
    Raises ValueError for a missing / generic species name or a missing class.
    """
    groups = species_prompt_groups(prompt_families, fruit_type)
    out = {}
    for c in family_names(prompt_families):
        out[c] = []
        for g in groups[c]:
            out[c] += [p for p in g if p not in out[c]]
    return out


def family_index(prompt_families, fruit_type, prompts):
    """{family: [[column indices into `prompts`] per group]} for text_probabilities (species-grouped).

    Background sub-class families are included (after the four classes).
    """
    groups = species_prompt_groups(prompt_families, fruit_type)
    return {c: [[prompts.index(p) for p in g] for g in groups[c]] for c in family_names(prompt_families)}


def all_prompts(families):
    """Every prompt in family order (family_names) then list order (duplicates once)."""
    out = []
    for c in family_names(families):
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


def family_scores(cos, families_index, reduce="logmeanexp", tau_pool=0.05):
    """(family names, pooled scores [n, F]) of every prompt family, background sub-classes included.

    Args:
        cos: [n, V] cosines with the prompt embeddings.
        families_index: {family: [column indices of its prompts]}, or per family a list of index
            lists (family_index: one group per species); grouped families are pooled within each
            group and the best group (nearest species) is the family score, so a multi-species target
            is not penalised for the species a token does not show.
        reduce, tau_pool: pooling (pooled_scores).
    Returns:
        (names [F] in family_names order, S [n, F] float64).
    """
    names = family_names(families_index)
    cols = []
    for c in names:
        idx = families_index[c]
        if len(idx) and isinstance(idx[0], (list, tuple, np.ndarray)):
            cols.append(np.max(pooled_scores(cos, [list(g) for g in idx], reduce, tau_pool), axis=1))
        else:
            cols.append(pooled_scores(cos, [idx], reduce, tau_pool)[:, 0])
    return names, np.stack(cols, axis=1)


def fold_background(logits_all):
    """Four-class logits [n, 4] from per-family logits [n, F] (CLASS_NAMES first, then sub-classes).

    The background logit becomes log(exp(l_bg) + sum_k exp(l_k)) over the background sub-classes
    k, so softmax of the result equals the per-family softmax with the sub-classes' mass added to
    background (module docstring). With F = 4 the logits are returned unchanged.
    """
    L = np.asarray(logits_all, dtype=np.float64)
    n4 = len(CLASS_NAMES)
    if L.shape[1] == n4:
        return L
    out = L[:, :n4].copy()
    b = CLASS_IDS["background"]
    with np.errstate(invalid="ignore"):              # NaN rows (no valid feature) stay NaN
        out[:, b] = np.logaddexp.reduce(np.concatenate([L[:, b:b + 1], L[:, n4:]], axis=1), axis=1)
    return out


def text_probabilities(cos, families_index, tau, reduce="logmeanexp", tau_pool=0.0):
    """(scores S [n, 4], logits [n, 4], P_text [n, 4]) from prompt cosines.

    Args:
        cos: [n, V] cosines with the prompt embeddings.
        families_index: {family: [column indices of its prompts]} (or per family index lists per
            species group, see family_scores); families beyond CLASS_NAMES are background sub-classes
            scored in the same softmax and folded into background (fold_background).
        tau: softmax temperature (> 0).
        tau_pool: pooling temperature; 0 = tau.
    Returns:
        four-class S (= tau * logits; the background column is the folded score), logits and P_text.
    """
    tp = tau_pool or tau
    _, S_all = family_scores(cos, families_index, reduce, tp)
    logits = fold_background(S_all / tau)
    S = S_all[:, :len(CLASS_NAMES)].copy()            # without sub-classes: exactly the pooled scores
    b = CLASS_IDS["background"]
    S[:, b] = logits[:, b] * tau if S_all.shape[1] > len(CLASS_NAMES) else S[:, b]
    return S, logits, softmax(logits)


def background_subclass_winners(cos, families_index, tau, reduce="logmeanexp", tau_pool=0.0):
    """{family: count} of rows whose most probable prompt family is each background family (diagnostic).

    Counts every valid row by its per-family argmax restricted to background and its sub-classes
    (rows where another class wins are not counted); shows how much of the background mass each
    sub-class carries. Empty dict without sub-classes.
    """
    names, S_all = family_scores(cos, families_index, reduce, tau_pool or tau)
    if len(names) == len(CLASS_NAMES):
        return {}
    ok = np.all(np.isfinite(S_all), axis=1)
    top = np.argmax(np.where(ok[:, None], S_all, -np.inf), axis=1)[ok]
    bg = [CLASS_IDS["background"]] + list(range(len(CLASS_NAMES), len(names)))
    return {names[k]: int((top == k).sum()) for k in bg}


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
