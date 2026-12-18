"""Identity and provenance records shared by the stages (no GPU, no masks).

  image_identity    sha256 of the dataset images of given views, and groups of
                    byte-identical images under different names (duplicates)
  views_by_hash     which registered views hold given image bytes (an image
                    is identified by its bytes, never by its file name alone)
  reconstruction_views  views the frozen 3DGS checkpoint was trained on,
                    from its recorded training arguments (cfg_args / the
                    provenance written by tools/train_clean_rgb.py) and the
                    legacy loader's llffhold rule
  view_roles        one record per registered view: feature view, held-out
                    view, reference / prompt view, reconstruction-training
                    view. Excluding a view's labels from a stage does not make
                    its RGB image novel to the reconstruction.
  file_fingerprint  sha256 of a large file (e.g. encoder weights), memoised in
                    a JSON keyed by (path, size, mtime) so it is hashed once
"""

import os

from fruit3dgspp.io import read_json, sha256_file, write_json


def image_identity(dataset, names, images_subdir="images"):
    """{image name: sha256 or None (file missing)} of the given views, and duplicate groups.

    Args:
        dataset: dataset folder; names: image names (e.g. every loaded camera's).

    Returns:
        (hashes dict, duplicates: list of sorted name lists sharing one hash).
    """
    hashes = {}
    for n in names:
        p = os.path.join(dataset, images_subdir, n)
        hashes[n] = sha256_file(p) if os.path.isfile(p) else None
    groups = {}
    for n, h in hashes.items():
        if h is not None:
            groups.setdefault(h, []).append(n)
    return hashes, [sorted(v) for v in groups.values() if len(v) > 1]


def views_by_hash(image_hashes, wanted_sha256):
    """Registered view names whose bytes equal any of `wanted_sha256` (sorted)."""
    wanted = set(wanted_sha256)
    return sorted(n for n, h in image_hashes.items() if h in wanted)


def _training_arguments(geometry):
    """Recorded training arguments of a checkpoint folder ({} when none)."""
    p = os.path.join(geometry, "provenance_fruit3dgspp.json")
    if os.path.exists(p):
        return dict(read_json(p).get("arguments", {}), _source=p)
    p = os.path.join(geometry, "cfg_args")
    if os.path.exists(p):
        import re
        with open(p) as f:
            text = f.read()                     # the legacy trainer's Namespace(...) repr
        m = re.search(r"\beval=(True|False)\b", text)
        if not m:
            return {"_source": p, "_unparsed": True}
        return {"eval": m.group(1) == "True", "_source": p}
    return {}


def reconstruction_views(geometry, registered_names, llffhold=8):
    """(training view names or None, record) of the frozen checkpoint.

    The legacy loader (scene.dataset_readers.readColmapSceneInfo) trains on
    every registered view unless `eval` is set, in which case every
    llffhold-th sorted name (index % 8 == 0) is a test view (a sparse/0/test.txt
    list is not reproduced here: reported as unknown).
    """
    args = _training_arguments(geometry)
    rec = {"source": args.get("_source"), "eval": args.get("eval")}
    if not args or args.get("_unparsed") or "eval" not in args:
        rec["status"] = "UNKNOWN (no readable training arguments)"
        return None, rec
    names = sorted(registered_names)
    if not args["eval"]:
        rec["status"] = "every registered view trained the checkpoint (eval false)"
        return names, rec
    rec["status"] = "llffhold {}: sorted names with index % {} == 0 were test views".format(llffhold, llffhold)
    return [n for k, n in enumerate(names) if k % llffhold != 0], rec


def view_roles(registered_names, feature_views, heldout_views, reference_views, training_views):
    """Per-view roles (all lists are image names).

    Returns:
        dict name -> {"features": bool, "heldout": bool, "reference_or_prompt": bool,
        "reconstruction_training": bool or None (unknown)}.
    """
    fv, hv, rv = set(feature_views), set(heldout_views), set(reference_views)
    tv = None if training_views is None else set(training_views)
    return {n: {"features": n in fv, "heldout": n in hv, "reference_or_prompt": n in rv,
                "reconstruction_training": None if tv is None else n in tv} for n in sorted(registered_names)}


def file_fingerprint(path, memo_path):
    """sha256 of `path`, memoised in `memo_path` by (abspath, size, mtime).

    Returns None when the file does not exist (recorded as missing by callers).
    """
    if not path or not os.path.exists(path):
        return None
    st = os.stat(path)
    key = "{}|{}|{}".format(os.path.abspath(path), st.st_size, int(st.st_mtime))
    memo = read_json(memo_path) if os.path.exists(memo_path) else {}
    if key not in memo:
        memo[key] = sha256_file(path)
        os.makedirs(os.path.dirname(memo_path) or ".", exist_ok=True)
        write_json(memo_path, memo)
    return memo[key]
