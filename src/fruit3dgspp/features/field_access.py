"""Uniform read access to a lifted field, uncompressed or PCA-compressed.

FieldView hides whether the stored field is the full [N, D] array or PCA
latents; every consumer (query, semantic graph, instance graph, export)
goes through the same exact operations:
  text_cos(T)      cos(f_i, t_c) for valid rows (NaN invalid) -- for PCA the
                   exact latent-space cosine of the decoded feature
  edge_cos(i, j)   cos(f_i, f_j) per edge (exact for PCA as well)
  rows(idx)        unit features of selected rows (decoded for PCA)
  dense(nodes)     [N, D] array filled (unit features) only on `nodes`
"""

import numpy as np


def pair_cosine(X, i, j, chunk_bytes=256 << 20):
    """[E] float64 dot products X[i] . X[j] (cosines for unit rows).

    Rows are gathered in chunks whose float32 [chunk, D] temporaries stay
    below chunk_bytes (an [E, D] gather of millions of edges is many GB).
    Accumulation per dot product is float64.
    """
    X = np.asarray(X)
    D = X.shape[1]
    step = max(1, int(chunk_bytes) // (8 * D))
    out = np.empty(len(i), np.float64)
    for s in range(0, len(i), step):
        a = np.asarray(X[i[s:s + step]], np.float32)
        b = np.asarray(X[j[s:s + step]], np.float32)
        out[s:s + step] = np.einsum("ed,ed->e", a.astype(np.float64), b.astype(np.float64))
    return out


class FieldView:
    """A lifted field in one feature space (see module docstring)."""

    def __init__(self, space_id, valid, support, n_views, dispersion, meta, features=None, model=None,
                 latents=None, best_view=None):
        self.space_id = space_id
        self.valid = valid
        self.support = support
        self.n_views = n_views
        self.dispersion = dispersion
        self.meta = meta
        self.features = features
        self.model = model
        self.latents = latents
        self.best_view = best_view
        self.kind = "pca" if model is not None else "full"

    def __len__(self):
        return len(self.valid)

    def rows(self, idx):
        """Unit features [len(idx), D] float32 (zero rows for invalid)."""
        idx = np.asarray(idx, dtype=np.int64)
        if self.kind == "full":
            return np.asarray(self.features[idx], dtype=np.float32)
        from fruit3dgspp.features.compression import decode
        g = decode(self.model, self.latents[idx])
        n = np.linalg.norm(g, axis=1, keepdims=True)
        g = np.where(n > 0, g / np.maximum(n, 1e-30), 0).astype(np.float32)
        g[~self.valid[idx]] = 0.0
        return g

    def dense(self, nodes):
        """[N, D] float32, unit features on `nodes` (bool mask), zeros elsewhere."""
        if self.kind == "full":
            return self.features
        D = self.model.basis.shape[0]
        out = np.zeros((len(self.valid), D), dtype=np.float32)   # untouched pages are not committed
        idx = np.nonzero(nodes)[0]
        for s in range(0, idx.size, 100000):
            out[idx[s:s + 100000]] = self.rows(idx[s:s + 100000])
        return out

    def text_cos(self, T, chunk=262144, desc=None):
        """[N, C] float32 cosine with text vectors (NaN for invalid rows).

        desc: if given, a progress bar with this label over the row chunks.
        """
        T = np.asarray(T, dtype=np.float32)
        N = len(self.valid)
        cos = np.full((N, T.shape[0]), np.nan, dtype=np.float32)
        idx = np.nonzero(self.valid)[0]
        starts = range(0, idx.size, chunk)
        if desc:
            from fruit3dgspp.progress import progress
            starts = progress(starts, desc, unit="chunk")
        for s in starts:
            r = idx[s:s + chunk]
            if self.kind == "full":
                cos[r] = np.asarray(self.features[r], dtype=np.float32) @ T.T
            else:
                from fruit3dgspp.features.compression import latent_cosine
                cos[r] = latent_cosine(self.model, self.latents[r], T).astype(np.float32)
        return cos

    def edge_cos(self, i, j, chunk=1000000):
        """[E] cosine between edge endpoints (meaningful where both are valid)."""
        if self.kind == "full":
            return pair_cosine(self.features, i, j)
        from fruit3dgspp.features.compression import latent_pair_cosine
        out = np.zeros(len(i))
        for s in range(0, len(i), chunk):
            a, b = i[s:s + chunk], j[s:s + chunk]
            out[s:s + chunk] = latent_pair_cosine(self.model, self.latents[a], self.latents[b])
        return out


def variant_name(cfg):
    """Stored variant of the field selected by the configuration."""
    base = {"direct": "", "optimized": "optimized", "distilled": "distilled"}[cfg["query"]["field_variant"]]
    if cfg["features"]["compression"] == "pca":
        return (base + "." if base else "") + "pca{}".format(int(cfg["features"]["compression_dim"]))
    return base


def open_field(run_dir, space_id, variant, geometry_hash=None, camera_hash=None):
    """FieldView of an explicitly named stored variant: "full" (the direct lift, memory-mapped) or "pca<d>".

    Unlike load_field_view this does not follow features.compression / query.field_variant: consumers that
    select their own representation (graph feature cues, the visual debugger) name it here.
    """
    from fruit3dgspp.io import read_compressed_field, read_lifted_field
    if variant in ("", "full"):
        fld = read_lifted_field(run_dir, space_id, geometry_hash, camera_hash, mmap=True)
        return FieldView(space_id, fld.valid, fld.support, fld.n_views, fld.dispersion, fld.meta,
                         features=fld.features, best_view=fld.best_view)
    model, Z, fld, meta = read_compressed_field(run_dir, space_id, variant, geometry_hash, camera_hash)
    return FieldView(space_id, fld.valid, fld.support, fld.n_views, fld.dispersion, meta, model=model, latents=Z,
                     best_view=fld.best_view)


def stored_variants(run_dir, space_id):
    """Sorted compressed variants (pca<d>) stored for a space (direct lifts only, not optimized.*)."""
    import glob
    import os
    from fruit3dgspp.io import safe_space_dir
    base = os.path.join(run_dir, "lifted", safe_space_dir(space_id) + ".pca")
    out = []
    for p in glob.glob(base + "*.npz"):
        tail = p[len(base):-4]
        if tail.isdigit():
            out.append("pca" + tail)
    return sorted(out, key=lambda v: int(v[3:]))


def load_field_view(run_dir, space_id, geometry_hash, camera_hash, cfg, mmap=False):
    """FieldView of the configured variant (direct / optimised, full / PCA).

    mmap: full fields map their [N, D] features read-only (io.read_lifted_field) instead of loading them;
    every FieldView operation reads rows in chunks, so memory stays bounded for large scenes.
    """
    from fruit3dgspp.io import read_compressed_field, read_lifted_field
    v = variant_name(cfg)
    if cfg["features"]["compression"] == "pca":
        model, Z, fld, meta = read_compressed_field(run_dir, space_id, v, geometry_hash, camera_hash)
        return FieldView(space_id, fld.valid, fld.support, fld.n_views, fld.dispersion, meta, model=model, latents=Z,
                         best_view=fld.best_view)
    fld = read_lifted_field(run_dir, space_id, geometry_hash, camera_hash, variant=v, mmap=mmap)
    return FieldView(space_id, fld.valid, fld.support, fld.n_views, fld.dispersion, fld.meta, features=fld.features,
                     best_view=fld.best_view)
