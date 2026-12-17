"""Optional 3D contrastive instance bootstrapping (Stage G5).

Learns normalised per-Gaussian instance embeddings e_i = g(x_i) (a small MLP
on frozen inputs: PCA of the raw DINO feature, standardised centre and
colour; geometry and the semantic field are not changed) from 3D pairs:

  positives  edges of the instance graph between two CORE Gaussians of the
             same fragment (reliable same-object evidence);
  negatives  core Gaussians of two fragments whose merge was REJECTED with
             separating evidence (score < separate_threshold) and that ended
             in different instances. Different preliminary clusters are NOT
             negatives by default (they may be parts of one fruit); pairs
             merged as ambiguous are excluded; a separated pair that ended
             in the same instance is contradictory and excluded (counted).

Anchors are sampled uniformly over fragments (no large object dominates).

    L = -1/|A| sum_a log( exp(cos(e_a, e_a+)/tau) /
                          (exp(cos(e_a, e_a+)/tau) + sum_{n in N_a} exp(cos(e_a, e_n)/tau)) )

computed with a stable cross-entropy (logsumexp). Re-clustering keeps the
fragments as atoms and re-runs the fragment merge with
w'_ij = w_ij * exp(-(1 - cos(e_i, e_j)) / sigma_e). A round is ACCEPTED
only if (a) the embeddings did not collapse, (b) every separated anchor pair
stays separated, (c) the result is not degenerate (not all noise; not a
single instance when there were several). Otherwise the previous labels are
kept and the round is reported REJECTED with the reason. With no positive
or no negative pair the stage is SKIPPED (contrastive learning cannot create
supervision).
"""

import numpy as np


def mine_pairs(frag, group, core, separated_pairs, i, j):
    """Positive edges, negative fragment pairs and bookkeeping.

    Args:
        frag: [N] fragment id (-1 none); group: [K] final group of each fragment.
        core: [N] bool core Gaussians; separated_pairs: [(a, b)] fragments
            kept apart with separating evidence.
        i, j: instance-graph edges.

    Returns:
        dict: positives [P, 2], neg_pairs [(a, b)], contradictory count,
        anchors_fragments (fragments with positives and negative partners).
    """
    fi, fj = frag[i], frag[j]
    pos = core[i] & core[j] & (fi == fj) & (fi >= 0)
    positives = np.stack([i[pos], j[pos]], axis=1) if pos.any() else np.zeros((0, 2), dtype=np.int64)
    neg, contradictory = [], 0
    for a, b in separated_pairs:
        if group[a] == group[b]:
            contradictory += 1
        else:
            neg.append((int(a), int(b)))
    partners = {}
    for a, b in neg:
        partners.setdefault(a, set()).add(b)
        partners.setdefault(b, set()).add(a)
    pos_frags = set(np.unique(fi[pos]).tolist())
    anchors = sorted(f for f in partners if f in pos_frags)
    return {"positives": positives, "neg_pairs": neg, "contradictory": contradictory, "partners": partners,
            "anchor_fragments": anchors}


def embedding_inputs(means, color, visual, visual_valid, nodes, pca_dims=16, seed=0):
    """[n, d_in] float32 inputs of the embedding MLP for `nodes` (index array) + provenance."""
    from fruit3dgspp.features.compression import encode, fit_pca
    X = [(means[nodes] - means[nodes].mean(0)) / max(float(means[nodes].std()), 1e-12),
         np.clip(color[nodes], 0, 1)]
    info = {"position": "standardised", "color": "clipped [0, 1]"}
    if visual is not None and visual_valid[nodes].sum() > pca_dims:
        pca = fit_pca(visual[nodes], visual_valid[nodes], pca_dims, "instance_inputs", seed=seed)
        Z = encode(pca, visual[nodes], visual_valid[nodes])
        Z /= max(float(np.sqrt((Z ** 2).sum(1).mean())), 1e-12)
        X += [Z, visual_valid[nodes, None].astype(np.float64)]
        info["visual"] = "PCA-{} of raw DINO on these nodes (explained {:.3f})".format(
            pca_dims, float(pca.explained_variance_ratio.sum()))
    return np.concatenate(X, axis=1).astype(np.float32), info


def train_embeddings(X, anchors, positives, negatives, dim, tau, steps, lr, seed, device="cpu", batch=1024):
    """Train g: X -> unit embeddings with the InfoNCE loss above.

    Args:
        X: [n, d_in] inputs (local node indexing).
        anchors, positives: [A] local indices; negatives: [A, K] local indices.

    Returns:
        (embeddings [n, dim] float32 numpy, history dict).
    """
    import torch
    torch.manual_seed(seed)
    Xt = torch.from_numpy(X).to(device)
    net = torch.nn.Sequential(torch.nn.Linear(X.shape[1], 64), torch.nn.ReLU(), torch.nn.Linear(64, 64),
                              torch.nn.ReLU(), torch.nn.Linear(64, dim)).to(device)
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    A = torch.from_numpy(anchors).to(device)
    P = torch.from_numpy(positives).to(device)
    Nn = torch.from_numpy(negatives).to(device)
    g = torch.Generator(device="cpu").manual_seed(seed)
    losses = []
    for step in range(int(steps)):
        b = torch.randint(0, len(A), (min(batch, len(A)),), generator=g).to(device)
        ea = torch.nn.functional.normalize(net(Xt[A[b]]), dim=-1)
        ep = torch.nn.functional.normalize(net(Xt[P[b]]), dim=-1)
        en = torch.nn.functional.normalize(net(Xt[Nn[b].reshape(-1)]), dim=-1).reshape(len(b), Nn.shape[1], -1)
        logits = torch.cat([(ea * ep).sum(-1, keepdim=True), torch.einsum("bd,bkd->bk", ea, en)], dim=1) / tau
        loss = torch.nn.functional.cross_entropy(logits, torch.zeros(len(b), dtype=torch.long, device=device))
        if not torch.isfinite(loss):
            raise FloatingPointError("non-finite contrastive loss at step {}".format(step))
        opt.zero_grad()
        loss.backward()
        opt.step()
        losses.append(float(loss.item()))
    with torch.no_grad():
        E = torch.nn.functional.normalize(net(Xt), dim=-1).cpu().numpy()
    return E, {"loss_first": losses[0] if losses else None, "loss_last": losses[-1] if losses else None,
               "loss_mean_last_10pct": float(np.mean(losses[-max(1, len(losses) // 10):])) if losses else None,
               "steps": int(steps)}


def collapsed(E, rng, pairs=2000, threshold=0.98):
    """True when random embedding pairs are almost all identical (mean cos > threshold)."""
    if len(E) < 2:
        return True
    a = rng.integers(0, len(E), pairs)
    b = rng.integers(0, len(E), pairs)
    return float(np.mean(np.einsum("nd,nd->n", E[a], E[b]))) > threshold


def sample_training_set(mined, frag, core, rng, n_anchors, n_neg):
    """Anchor / positive / negative global ids, uniform over anchor fragments."""
    pos = mined["positives"]
    if not mined["anchor_fragments"] or len(pos) == 0:
        return None
    pos_by_frag = {}
    for k, f in enumerate(frag[pos[:, 0]]):
        pos_by_frag.setdefault(int(f), []).append(k)
    core_by_frag = {}
    for n in np.nonzero(core & (frag >= 0))[0]:
        core_by_frag.setdefault(int(frag[n]), []).append(n)
    fr = rng.choice(mined["anchor_fragments"], size=n_anchors)
    anchors, positives, negatives = [], [], []
    for f in fr:
        e = pos[rng.choice(pos_by_frag[int(f)])]
        anchors.append(e[0])
        positives.append(e[1])
        partners = sorted(mined["partners"][int(f)])
        pf = rng.choice(partners, size=n_neg)
        negatives.append([rng.choice(core_by_frag[int(p)]) for p in pf])
    return np.array(anchors), np.array(positives), np.array(negatives)


def multi_positive_infonce(za, zp, wp, zn, nmask, tau, anchor_weight=None):
    """Weighted multi-positive InfoNCE with explicit allowed-pair masks (spec 7.3).

        l(a) = -1/sum_p w_ap * sum_{p in P_a} w_ap [ z_a.z_p / tau
                - log sum_{b in P_a u N_a} exp(z_a.z_b / tau) ]

    Args:
        za: [A, D] unit anchor embeddings.
        zp: [A, P, D] candidate positives; wp [A, P] >= 0 weights (0 = absent).
        zn: [A, M, D] candidate negatives; nmask [A, M] bool (False = absent).
        tau: temperature.
        anchor_weight: optional [A] confidence of each anchor.

    Absent entries contribute nothing (masked to -inf before logsumexp), so
    adding UNKNOWN candidates (passed with zero weight / False mask) cannot
    change the loss; the anchor itself is never among its candidates.
    Anchors without a positive or without a negative are skipped.

    Returns:
        (loss scalar, number of valid anchors).
    """
    import torch
    sp = torch.einsum("ad,apd->ap", za, zp) / tau
    sn = torch.einsum("ad,amd->am", za, zn) / tau
    neg_inf = torch.finfo(sp.dtype).min
    pos_ok = wp > 0
    logits = torch.cat([sp.masked_fill(~pos_ok, neg_inf), sn.masked_fill(~nmask, neg_inf)], dim=1)
    lse = torch.logsumexp(logits, dim=1)
    valid = pos_ok.any(1) & nmask.any(1)
    if not bool(valid.any()):
        return za.sum() * 0.0, 0
    term = (wp * (sp - lse[:, None])).masked_fill(~pos_ok, 0.0).sum(1) / wp.sum(1).clamp(min=1e-12)
    w = torch.ones_like(lse) if anchor_weight is None else anchor_weight
    w = w * valid.float()
    return -(w * term).sum() / w.sum().clamp(min=1e-12), int(valid.sum().item())


def effective_rank(E):
    """exp(entropy) of the normalised squared singular values of centred [n, D] embeddings."""
    X = np.asarray(E, dtype=np.float64)
    X = X - X.mean(0, keepdims=True)
    s = np.linalg.svd(X, compute_uv=False) ** 2
    p = s / max(s.sum(), 1e-300)
    p = p[p > 0]
    return float(np.exp(-(p * np.log(p)).sum()))


def pair_auc(pos_scores, neg_scores):
    """P(score(pos) > score(neg)) with ties counted half (Mann-Whitney AUC); None if empty."""
    pos, neg = np.asarray(pos_scores, np.float64), np.asarray(neg_scores, np.float64)
    if pos.size == 0 or neg.size == 0:
        return None
    allv = np.concatenate([pos, neg])
    order = np.argsort(allv, kind="mergesort")
    ranks = np.empty(allv.size)
    sv = allv[order]
    i = 0
    while i < sv.size:             # average ranks over ties
        j = i
        while j + 1 < sv.size and sv[j + 1] == sv[i]:
            j += 1
        ranks[order[i:j + 1]] = 0.5 * (i + j) + 1
        i = j + 1
    return float((ranks[:pos.size].sum() - pos.size * (pos.size + 1) / 2) / (pos.size * neg.size))
