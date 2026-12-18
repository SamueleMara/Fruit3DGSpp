"""Artifact-id resolution inside a run folder (`latest` instead of copying ids between commands).

Each stage writes its artifacts to <out>/<kind>/<id>/ with one record file (the file written last by the
stage, so its presence means the artifact finished):

    semantics/<sem_id>/semantic.json   (semantic-fit)
    regions/<reg_id>/regions.json      (propose-regions; usable only when "complete" is true)
    objects/<obj_id>/objects.json      (object-extract)

`resolve(out, kind, "latest", ...)` returns the id of the most recently written finished artifact of that kind
that satisfies the given constraints; any other value is returned unchanged after checking that it exists.
The choice is printed to stderr so a log always shows which artifact a `latest` became. Nothing is guessed
across incompatible artifacts: region caches must cover exactly the semantic field's feature views (the same
check object-extract applies), and objects can be filtered by semantic id / backend.
"""

import json
import os
import sys

LATEST = "latest"
RECORD = {"semantics": "semantic.json", "regions": "regions.json", "objects": "objects.json"}


def _read(path):
    """Parsed JSON file, or None if it is missing or unreadable (a crashed stage may leave a partial file)."""
    try:
        with open(path) as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


def feature_views(srec):
    """Sorted feature-view names (features and not held out) of a semantic.json record."""
    roles = srec.get("view_roles") or {}
    return sorted(n for n, r in roles.items() if r.get("features") and not r.get("heldout"))


def _usable(kind, rec, semantic_id=None, srec=None, backend=None):
    """Whether a finished record of `kind` meets the constraints (see resolve)."""
    if kind == "regions":
        if not rec.get("complete"):
            return False
        if srec is not None and sorted(rec.get("views") or {}) != feature_views(srec):
            return False
    if kind == "objects":
        if semantic_id is not None and rec.get("semantic_id") != semantic_id:
            return False
        if backend is not None and rec.get("backend") != backend:
            return False
    return True


def candidates(out, kind, semantic_id=None, srec=None, backend=None):
    """[(mtime, id)] of the finished, usable artifacts of `kind` in run folder `out`, newest first."""
    base = os.path.join(out, kind)
    found = []
    if not os.path.isdir(base):
        return found
    for name in os.listdir(base):
        path = os.path.join(base, name, RECORD[kind])
        rec = _read(path) if os.path.isfile(path) else None
        if rec is not None and _usable(kind, rec, semantic_id, srec, backend):
            found.append((os.path.getmtime(path), name))
    return sorted(found, reverse=True)


def resolve(out, kind, value, semantic_id=None, backend=None, flag=None):
    """Artifact id for `value` (an id, or `latest`) of `kind` in `out`.

    Args:
        out: run folder; kind: semantics | regions | objects; value: id or "latest";
        semantic_id: regions -> only caches covering this field's feature views; objects -> only extractions
            of this field; backend: objects -> only this segmentation backend; flag: CLI flag for messages.
    Returns: the id. Raises ValueError if an explicit id does not exist / is unfinished, or nothing matches.
    """
    flag = flag or "--{}-id".format(kind.rstrip("s"))
    srec = None
    if kind == "regions" and semantic_id is not None:
        srec = _read(os.path.join(out, "semantics", semantic_id, RECORD["semantics"]))
        if srec is None:
            raise ValueError("no semantic field {} in {}".format(semantic_id, out))
    if value != LATEST:
        if not os.path.isfile(os.path.join(out, kind, value, RECORD[kind])):
            raise ValueError("{} {}: no finished artifact {}".format(flag, value, os.path.join(out, kind, value)))
        return value
    found = candidates(out, kind, semantic_id if kind == "objects" else None, srec, backend)
    if not found:
        what = [w for w in (semantic_id and "semantic field " + semantic_id, backend and "backend " + backend) if w]
        raise ValueError("{} latest: no finished {} in {}{}".format(
            flag, kind, os.path.join(out, kind), " for " + ", ".join(what) if what else ""))
    others = ", ".join(n for _, n in found[1:4]) + (" ..." if len(found) > 4 else "")
    sys.stderr.write("[resolve] {} latest -> {}{}\n".format(flag, found[0][1],
                                                          " (older: {})".format(others) if others else ""))
    return found[0][1]
