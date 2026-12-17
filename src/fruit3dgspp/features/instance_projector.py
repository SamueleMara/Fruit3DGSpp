"""Shared instance projector h_theta and its input convention (spec 7.1).

    e_i  = normalize(h(x_i))           Gaussian-field embedding
    z_ik = normalize(h(x_ik))          view-observation embedding (same h)

x = [visual descriptor(s), local geometry descriptor gamma_i]:
  * visual: unit DINOv3 vectors, one block per configured scale, each with
    a validity flag; a missing scale is a zero block with flag 0 (never a
    "zero similarity" claim). The field uses the lifted f^V; an observation
    uses its own view vector v_ik in place of f^V at the scales where it exists.
  * gamma_i: robustly standardised (median / MAD over valid nodes, clipped to
    [-3, 3]) log relative spacing, planarity, surface variation, normal
    conditioning, log(1 + degree), log(1 + views). No absolute position, no
    Gaussian id, no text, no semantic score.

h: Linear -> LayerNorm -> GELU -> Linear -> L2 normalize (hidden 128, out 64
as initial settings). The language field is never an input.
"""

import numpy as np

GEOMETRY_KEYS = ("node_log_rel_spacing", "node_planarity", "node_variation", "node_conditioning", "node_degree")


def geometry_descriptor(graph, n_views):
    """gamma [N, G] float32 and its standardisation record."""
    cols, names = [], []
    for k in GEOMETRY_KEYS:
        if k not in graph:
            continue
        x = np.asarray(graph[k], np.float64)
        if k == "node_degree":
            x = np.log1p(x)
        cols.append(x)
        names.append(k)
    cols.append(np.log1p(np.asarray(n_views, np.float64)))
    names.append("log1p_views")
    X = np.stack(cols, 1)
    valid = np.all(np.isfinite(X), 1) & np.asarray(graph["node_valid"], bool)
    med = np.median(X[valid], 0)
    mad = np.median(np.abs(X[valid] - med), 0) * 1.4826
    mad = np.where(mad > 1e-12, mad, 1.0)
    Z = np.clip((X - med) / mad, -3, 3)
    Z[~valid] = 0.0
    return Z.astype(np.float32), {"names": names, "median": med.tolist(), "mad": mad.tolist()}


def make_projector(in_dim, hidden, out_dim, seed):
    """The shared MLP (deterministic init from `seed`)."""
    import torch
    torch.manual_seed(int(seed))

    class Projector(torch.nn.Module):
        """Linear -> LayerNorm -> GELU -> Linear -> L2 normalise."""

        def __init__(self):
            super().__init__()
            self.net = torch.nn.Sequential(torch.nn.Linear(in_dim, hidden), torch.nn.LayerNorm(hidden),
                                           torch.nn.GELU(), torch.nn.Linear(hidden, out_dim))

        def forward(self, x):
            return torch.nn.functional.normalize(self.net(x), dim=-1)

    return Projector()


def field_inputs(visual_blocks, visual_valid_blocks, gamma, rows):
    """x for Gaussians `rows`: concat over scales of [f * valid, valid], then gamma.

    Args:
        visual_blocks: list of [N, D] unit fields (one per scale).
        visual_valid_blocks: list of [N] bool.
        gamma: [N, G].
    Returns:
        [len(rows), S * (D + 1) + G] float32.
    """
    parts = []
    for F, V in zip(visual_blocks, visual_valid_blocks):
        v = V[rows].astype(np.float32)
        parts += [np.asarray(F[rows], np.float32) * v[:, None], v[:, None]]
    parts.append(gamma[rows])
    return np.concatenate(parts, 1)


def observation_inputs(obs_blocks, gamma, gauss, scale_rows):
    """x for observations: per scale the observation vector (or a zero block with flag 0).

    Args:
        obs_blocks: list (per scale) of [n, D] observation vectors aligned with `gauss`.
        scale_rows: list (per scale) of [n] bool validity.
        gauss: [n] Gaussian ids (for gamma).
    """
    parts = []
    for X, v in zip(obs_blocks, scale_rows):
        vv = v.astype(np.float32)
        parts += [np.asarray(X, np.float32) * vv[:, None], vv[:, None]]
    parts.append(gamma[gauss])
    return np.concatenate(parts, 1)
