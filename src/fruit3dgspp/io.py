"""On-disk formats, hashing and the mask-access audit.

Formats (all readable from the legacy Python 3.7 environment and the modern
extraction environment; numpy .npy + JSON only):

  <run>/features/<space_id>/<image_stem>.npy   float16 [grid_h, grid_w, D]
  <run>/features/<space_id>/<image_stem>.json  metadata (schema, encoder,
        weights hash, preprocessing, grid transform, image hash, shape, dtype)
  <run>/features/<space_id>/index.json         image name -> stem, space info
  <run>/lifted/<space_id>[.<variant>].npz      GaussianFeatureField arrays
  <run>/lifted/<space_id>[.<variant>].json     its metadata (hashes, config)
        variant: "" direct lift, "optimized" Stage D, "[...]pca<d>" compressed
  <run>/text/<space_id>__<name>.npz (+ .json)  query embeddings: dino.txt text
        vectors (encode-text) or labelled-image prototypes (encode-image-prompt)
"""

import builtins
import contextlib
import hashlib
import json
import os
import re

import numpy as np

from fruit3dgspp import SCHEMA_VERSION
from fruit3dgspp.contracts import FeatureMap, GaussianFeatureField, GridTransform


# ---------------------------------------------------------------- hashing

def sha256_file(path, chunk=1 << 22):
    """Hex SHA-256 of a file's bytes."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            block = f.read(chunk)
            if not block:
                break
            h.update(block)
    return h.hexdigest()


def sha256_arrays(arrays):
    """Hex SHA-256 over an ordered list of numpy arrays (dtype, shape and bytes)."""
    h = hashlib.sha256()
    for a in arrays:
        a = np.ascontiguousarray(a)
        h.update(str(a.dtype).encode())
        h.update(str(a.shape).encode())
        h.update(a.tobytes())
    return h.hexdigest()


def camera_hash(records):
    """Hash of an ordered camera list.

    Args:
        records: list of dicts with keys image_name, R [3,3], T [3], fovx, fovy,
            width, height (as produced by fruit3dgspp.reconstruction).

    Returns:
        hex SHA-256; changes with order, poses, intrinsics or render size.
    """
    arrays = []
    for r in records:
        arrays.append(np.frombuffer(r["image_name"].encode(), dtype=np.uint8))
        arrays.append(np.asarray(r["R"], dtype=np.float64))
        arrays.append(np.asarray(r["T"], dtype=np.float64))
        arrays.append(np.asarray([r["fovx"], r["fovy"], r["width"], r["height"]], dtype=np.float64))
    return sha256_arrays(arrays)


# ---------------------------------------------------------------- json

def write_json(path, obj):
    """Write JSON (indented) atomically; create the folder.

    The document goes to <path>.tmp, is fsynced, then renamed over `path`. A crash or a drive that drops
    mid-write (seen on the USB results SSD, 2026-12-20) then leaves the previous file intact instead of a
    truncated / 0-byte one that breaks every later read (manifest.json is read-modify-written by each stage).
    """
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=2, default=_json_default)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def read_json(path):
    """Read JSON."""
    with open(path) as f:
        return json.load(f)


def _json_default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    raise TypeError("not JSON serialisable: {}".format(type(o)))


# ---------------------------------------------------------------- query embeddings

def write_text_embeddings(run_dir, emb, name, extra=None):
    """Store query embeddings: <run>/text/<safe space>__<name>.npz (+ .json).

    The contract read by pipeline._load_text: labels, [C, D] unit vectors
    (float32) and the feature space id; text vectors (encode-text) and
    image prototypes (encode-image-prompt) share it.

    Args:
        emb: TextEmbeddings.
        name: file name part (callers make it unique for their label set).
        extra: further JSON metadata (provenance).

    Returns:
        the path without extension.
    """
    base = os.path.join(run_dir, "text", safe_space_dir(emb.space_id) + "__" + name)
    os.makedirs(os.path.dirname(base), exist_ok=True)
    np.savez(base + ".npz", vectors=np.asarray(emb.vectors, dtype=np.float32))
    meta = {"labels": list(emb.labels), "space_id": emb.space_id, "prompts": emb.prompts}
    meta.update(extra or {})
    write_json(base + ".json", meta)
    return base


# ---------------------------------------------------------------- feature cache

def safe_space_dir(space_id):
    """Folder name for a feature space id (keeps [A-Za-z0-9._-])."""
    return re.sub(r"[^A-Za-z0-9._-]", "_", space_id)


def image_stem(image_name):
    """File stem used for an image's cache files."""
    return re.sub(r"[^A-Za-z0-9._-]", "_", os.path.splitext(os.path.basename(image_name))[0])


def feature_dir(run_dir, space_id):
    """<run>/features/<space_id>."""
    return os.path.join(run_dir, "features", safe_space_dir(space_id))


def write_feature_map(run_dir, fmap, image_sha256, preprocessing, cache_dtype="float16"):
    """Store one FeatureMap (features in cache_dtype, metadata in JSON).

    Returns the .npy path.
    """
    d = feature_dir(run_dir, fmap.space_id)
    os.makedirs(d, exist_ok=True)
    stem = image_stem(fmap.image_name)
    npy = os.path.join(d, stem + ".npy")
    np.save(npy, fmap.features.astype(cache_dtype))
    np.save(os.path.join(d, stem + ".valid.npy"), fmap.valid.astype(bool))
    write_json(os.path.join(d, stem + ".json"), {
        "schema_version": SCHEMA_VERSION,
        "image_name": fmap.image_name,
        "image_sha256": image_sha256,
        "space_id": fmap.space_id,
        "encoder": fmap.encoder,
        "preprocessing": preprocessing,
        "grid": fmap.grid.to_dict(),
        "shape": list(fmap.features.shape),
        "dtype": cache_dtype,
        "normalization": "l2_per_token",
    })
    return npy


def read_feature_map(run_dir, space_id, image_name, mmap=True):
    """Load a cached FeatureMap; validate schema, space and shape.

    Raises:
        FileNotFoundError if the image has no cache entry, ValueError on any
        schema/space/shape mismatch.
    """
    d = feature_dir(run_dir, space_id)
    stem = image_stem(image_name)
    meta = read_json(os.path.join(d, stem + ".json"))
    if meta.get("schema_version") != SCHEMA_VERSION:
        raise ValueError("feature cache schema {} != {}".format(meta.get("schema_version"), SCHEMA_VERSION))
    if meta["space_id"] != space_id or meta["image_name"] != image_name:
        raise ValueError("feature cache entry {} is for {} / {}".format(stem, meta["space_id"], meta["image_name"]))
    feats = np.load(os.path.join(d, stem + ".npy"), mmap_mode="r" if mmap else None)
    valid = np.load(os.path.join(d, stem + ".valid.npy"))
    if list(feats.shape) != meta["shape"] or valid.shape != feats.shape[:2]:
        raise ValueError("feature cache entry {} has shape {} (metadata {})".format(stem, feats.shape, meta["shape"]))
    return FeatureMap(image_name=image_name, features=feats, valid=valid,
                      grid=GridTransform.from_dict(meta["grid"]), space_id=space_id,
                      encoder=meta["encoder"]), meta


# ---------------------------------------------------------------- lifted fields

def lifted_paths(run_dir, space_id, variant=""):
    """(npz, json) paths of a lifted field.

    variant "" is the direct lift; "optimized" the Stage D field;
    "pca<d>" a compressed field.
    """
    base = os.path.join(run_dir, "lifted", safe_space_dir(space_id) + ("." + variant if variant else ""))
    return base + ".npz", base + ".json"


def write_lifted_field(run_dir, fld, variant=""):
    """Store a GaussianFeatureField."""
    npz, js = lifted_paths(run_dir, fld.space_id, variant)
    os.makedirs(os.path.dirname(npz), exist_ok=True)
    # copy=False: the [N, D] arrays are written as they are (no second 12.9 GB copy at tree scale);
    # np.savez streams them into the (uncompressed) archive in bounded chunks
    arrays = dict(features=fld.features.astype(np.float32, copy=False), support=fld.support.astype(np.float32),
                  n_views=fld.n_views.astype(np.int32), dispersion=fld.dispersion.astype(np.float32),
                  valid=fld.valid.astype(bool))
    if fld.view_balanced is not None:
        arrays["view_balanced"] = fld.view_balanced.astype(np.float32, copy=False)
    if fld.best_view is not None:
        arrays["best_view"] = fld.best_view.astype(np.int32)
    np.savez(npz, **arrays)
    write_json(js, dict(fld.meta, schema_version=SCHEMA_VERSION, space_id=fld.space_id, variant=variant,
                        geometry_hash=fld.geometry_hash, camera_hash=fld.camera_hash,
                        num_gaussians=int(fld.features.shape[0]), dim=int(fld.features.shape[1])))


def _check_field_meta(meta, space_id, expect_geometry_hash, expect_camera_hash):
    if meta.get("schema_version") != SCHEMA_VERSION:
        raise ValueError("lifted field schema {} != {}".format(meta.get("schema_version"), SCHEMA_VERSION))
    if expect_geometry_hash is not None and meta["geometry_hash"] != expect_geometry_hash:
        raise ValueError("lifted field {} was computed on another geometry (hash mismatch)".format(space_id))
    if expect_camera_hash is not None and meta["camera_hash"] != expect_camera_hash:
        raise ValueError("lifted field {} was computed with other cameras (hash mismatch)".format(space_id))


def npz_member_memmap(path, key):
    """Read-only np.memmap of one member of an UNCOMPRESSED .npz (np.savez), or None when it is compressed.

    np.load cannot memory-map archives; an uncompressed member is a plain .npy stored contiguously, so its
    data can be mapped at the offset after the zip local header and the .npy header. The mapping is
    read-only: an attempt to write into it raises instead of silently copying.
    """
    import struct
    import zipfile
    with zipfile.ZipFile(path) as zf:
        info = zf.getinfo(key + ".npy")
        if info.compress_type != zipfile.ZIP_STORED:
            return None
        with open(path, "rb") as f:
            f.seek(info.header_offset)
            head = f.read(30)
            if head[:4] != b"PK\x03\x04":
                raise ValueError("{}: bad zip local header for {}".format(path, key))
            name_len, extra_len = struct.unpack("<HH", head[26:30])
            start = info.header_offset + 30 + name_len + extra_len
            f.seek(start)
            version = np.lib.format.read_magic(f)
            shape, fortran, dtype = np.lib.format._read_array_header(f, version)
            offset = f.tell()
    return np.memmap(path, dtype=dtype, mode="r", offset=offset, shape=shape, order="F" if fortran else "C")


def read_lifted_field(run_dir, space_id, expect_geometry_hash=None, expect_camera_hash=None, variant="",
                      mmap=False):
    """Load a lifted field; fail when it was lifted on other geometry/cameras.

    mmap: map the [N, D] arrays (features, view_balanced) read-only from the archive instead of reading
    them into memory (12.9 GB at 3.15 M Gaussians x 1024); pages are read on access. Falls back to a full
    read for a compressed archive.
    """
    npz, js = lifted_paths(run_dir, space_id, variant)
    meta = read_json(js)
    _check_field_meta(meta, space_id, expect_geometry_hash, expect_camera_hash)
    z = np.load(npz)

    def big(key):
        if key not in z:
            return None
        m = npz_member_memmap(npz, key) if mmap else None
        return z[key] if m is None else m
    return GaussianFeatureField(
        features=big("features"), support=z["support"], n_views=z["n_views"], dispersion=z["dispersion"],
        valid=z["valid"], space_id=space_id, geometry_hash=meta["geometry_hash"],
        camera_hash=meta["camera_hash"], view_balanced=big("view_balanced"),
        meta=meta, best_view=z["best_view"] if "best_view" in z else None)


def write_compressed_field(run_dir, fld, model, latents, quality, source_variant=""):
    """Store a PCA-compressed field: latents + support/validity + the PCA model.

    Saved as variant "pca<d>" (of the source variant, e.g. "optimized.pca64").
    Returns the variant name.
    """
    d = model.basis.shape[1]
    variant = (source_variant + "." if source_variant else "") + "pca{}".format(d)
    npz, js = lifted_paths(run_dir, fld.space_id, variant)
    os.makedirs(os.path.dirname(npz), exist_ok=True)
    np.savez(npz, latents=latents.astype(np.float32), support=fld.support.astype(np.float32),
             n_views=fld.n_views.astype(np.int32), dispersion=fld.dispersion.astype(np.float32),
             valid=fld.valid.astype(bool), pca_mean=model.mean, pca_basis=model.basis,
             pca_explained=model.explained_variance_ratio,
             **({"best_view": fld.best_view.astype(np.int32)} if fld.best_view is not None else {}))
    write_json(js, {"schema_version": SCHEMA_VERSION, "space_id": fld.space_id, "variant": variant,
                    "camera_order": fld.meta.get("camera_order"),
                    "source_variant": source_variant, "geometry_hash": fld.geometry_hash,
                    "camera_hash": fld.camera_hash, "num_gaussians": int(fld.features.shape[0]),
                    "dim": int(fld.features.shape[1]), "latent_dim": int(d), "pca_provenance": model.provenance,
                    "quality": quality})
    return variant


def read_compressed_field(run_dir, space_id, variant, expect_geometry_hash=None, expect_camera_hash=None):
    """(PCAModel, latents [N, d], GaussianFeatureField with features=None, meta)."""
    from fruit3dgspp.contracts import PCAModel
    npz, js = lifted_paths(run_dir, space_id, variant)
    meta = read_json(js)
    _check_field_meta(meta, space_id, expect_geometry_hash, expect_camera_hash)
    z = np.load(npz)
    model = PCAModel(space_id=space_id, mean=z["pca_mean"], basis=z["pca_basis"],
                     explained_variance_ratio=z["pca_explained"], provenance=meta["pca_provenance"])
    fld = GaussianFeatureField(features=None, support=z["support"], n_views=z["n_views"],
                               dispersion=z["dispersion"], valid=z["valid"], space_id=space_id,
                               geometry_hash=meta["geometry_hash"], camera_hash=meta["camera_hash"], meta=meta,
                               best_view=z["best_view"] if "best_view" in z else None)
    return model, z["latents"], fld, meta


# ---------------------------------------------------------------- mask-access audit

MASK_PATH_PATTERN = re.compile(r"(^|[/\\])(masks?|mask_instances|masked_images|rgb_masks?)([/\\]|$)", re.IGNORECASE)


class MaskAccessError(RuntimeError):
    """A file under a mask folder was opened while the audit was strict."""


@contextlib.contextmanager
def mask_access_audit(strict=True, pattern=MASK_PATH_PATTERN):
    """Record (and by default forbid) any file opened under a mask folder.

    Wraps builtins.open, io.open and os.open for the duration of the block;
    PIL, numpy, json and plyfile all open files through these. Yields the
    list of offending paths (filled while the block runs).

    Args:
        strict: raise MaskAccessError on the first access instead of only
            recording it.
        pattern: compiled regex matched against the path.
    """
    import io as _io
    hits = []
    orig_open, orig_io_open, orig_os_open = builtins.open, _io.open, os.open

    def check(path):
        p = os.fspath(path) if isinstance(path, (str, bytes, os.PathLike)) else None
        if isinstance(p, bytes):
            p = p.decode(errors="replace")
        if p is not None and pattern.search(p):
            hits.append(p)
            if strict:
                raise MaskAccessError("mask file opened in a mask-free stage: {}".format(p))

    def guarded_open(file, *a, **k):
        check(file)
        return orig_open(file, *a, **k)

    def guarded_os_open(path, *a, **k):
        check(path)
        return orig_os_open(path, *a, **k)

    builtins.open = guarded_open
    _io.open = guarded_open
    os.open = guarded_os_open
    try:
        yield hits
    finally:
        builtins.open, _io.open, os.open = orig_open, orig_io_open, orig_os_open
