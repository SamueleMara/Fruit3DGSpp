"""Outputs for downstream use (Stage H).

  full_scene_labeled.ply -- EVERY Gaussian of the checkpoint, in checkpoint
      order, with its original attributes plus gaussian_id, raw_relevance,
      refined_semantics, semantic_state and instance_id (-1 = unassigned).
      Background is kept for collision / occlusion reasoning.
  fruit_instances.ply    -- the Gaussians with instance_id >= 0.
  instances_obb.json     -- boxes in the legacy format
      (utils.visualize_clusters.save_cluster_obbs_json: center, full extent,
      qvec w,x,y,z), computed on outlier-filtered centres.
  instances.json         -- versioned sidecar: per-instance ids, query,
      support, OBB, frame / metric status and quality flags.

States in semantic_state: -1 unknown, 0 below threshold (background or
ambiguous), 1 candidate foreground. The checkpoint PLY is never modified.
"""

import os

import numpy as np

from fruit3dgspp import SCHEMA_VERSION
from fruit3dgspp.io import write_json


def _append_fields(vertices, fields):
    """New structured array = vertices + extra (name, array) fields."""
    dt = vertices.dtype.descr + [(name, arr.dtype.str) for name, arr in fields]
    out = np.empty(len(vertices), dtype=dt)
    for name in vertices.dtype.names:
        out[name] = vertices[name]
    for name, arr in fields:
        out[name] = arr
    return out


def write_labeled_plys(checkpoint_ply, out_dir, raw_relevance, refined, semantic_state, instance_ids,
                       instance_provenance=None):
    """Write full_scene_labeled.ply and fruit_instances.ply; return their paths.

    instance_provenance: optional [N] int8 codes (fruit3dgspp.reasoning.instance
    PROVENANCE_*), stored as field instance_provenance.
    """
    from plyfile import PlyData, PlyElement
    v = PlyData.read(checkpoint_ply).elements[0].data
    N = len(v)
    for name, a in (("raw_relevance", raw_relevance), ("refined", refined), ("state", semantic_state),
                    ("instances", instance_ids)):
        if len(a) != N:
            raise ValueError("{} has {} rows, checkpoint has {} Gaussians".format(name, len(a), N))
    full = _append_fields(v, [("gaussian_id", np.arange(N, dtype=np.int32)),
                              ("raw_relevance", np.asarray(raw_relevance, dtype=np.float32)),
                              ("refined_semantics", np.asarray(refined, dtype=np.float32)),
                              ("semantic_state", np.asarray(semantic_state, dtype=np.int8)),
                              ("instance_id", np.asarray(instance_ids, dtype=np.int32))]
                         + ([("instance_provenance", np.asarray(instance_provenance, dtype=np.int8))]
                            if instance_provenance is not None else []))
    os.makedirs(out_dir, exist_ok=True)
    p_full = os.path.join(out_dir, "full_scene_labeled.ply")
    p_inst = os.path.join(out_dir, "fruit_instances.ply")
    PlyData([PlyElement.describe(full, "vertex")]).write(p_full)
    PlyData([PlyElement.describe(full[full["instance_id"] >= 0], "vertex")]).write(p_inst)
    return p_full, p_inst


def robust_inliers(points, mad_factor=3.5):
    """[n] bool: points whose distance to the median centre is within
    median + mad_factor * 1.4826 * MAD of those distances (outlier filter)."""
    d = np.linalg.norm(points - np.median(points, axis=0), axis=1)
    med = np.median(d)
    mad = 1.4826 * np.median(np.abs(d - med))
    return d <= med + mad_factor * max(mad, 1e-12)


def boundary_unassigned_fraction(instance_ids, candidate, i, j):
    """{instance id: fraction of its graph neighbours (outside the instance)
    that are UNASSIGNED candidates} -- how uncertain its border is."""
    ids = np.asarray(instance_ids)
    out = {}
    a = np.concatenate([i, j])
    b = np.concatenate([j, i])
    li, lj = ids[a], ids[b]
    border = (li >= 0) & (lj != li)
    if not border.any():
        return out
    unas = candidate[b[border]] & (lj[border] < 0)
    tot = np.bincount(li[border], minlength=int(ids.max()) + 1)
    un = np.bincount(li[border], weights=unas.astype(np.float64), minlength=int(ids.max()) + 1)
    for l in np.nonzero(tot)[0]:
        out[int(l)] = float(un[l] / tot[l])
    return out


def instance_records(means, instance_ids, refined, support, n_views, query, metric, frame, obb_json_path,
                     symmetric_tol=0.1, ambiguous=(), provenance=None, boundary_unassigned=None):
    """Compute OBBs (legacy format, via save_cluster_obbs_json) and the sidecar records.

    Args:
        means: [N, 3] Gaussian centres (world frame of the checkpoint).
        instance_ids: [N] (-1 unassigned).
        refined, support, n_views: [N] per-Gaussian refined relevance and lift support.
        query: query description dict.
        metric: True if the reconstruction has a validated metric scale.
        frame: description of the coordinate frame.
        obb_json_path: where to write the legacy-format box file.
        symmetric_tol: relative extent difference under which two box axes are
            treated as equal (orientation about them ill-conditioned).
        ambiguous: instance ids that may contain several fruits (flagged).
        provenance: [N] provenance codes (counts per instance are reported).
        boundary_unassigned: {id: fraction} from boundary_unassigned_fraction.

    Returns:
        list of per-instance dicts.
    """
    from utils.visualize_clusters import save_cluster_obbs_json
    ids = np.asarray(instance_ids)
    keep = np.zeros(len(ids), dtype=bool)
    for l in np.unique(ids[ids >= 0]):
        members = np.nonzero(ids == l)[0]
        keep[members[robust_inliers(means[members])]] = True
    obb = save_cluster_obbs_json(means[keep], ids[keep], obb_json_path, method="pca",
                                 sort_axes_by_extent=True, save_rotation_matrix=True) if keep.any() else {"boxes": []}
    boxes = {b["cluster_id"]: b for b in obb["boxes"]}
    out = []
    for l in np.unique(ids[ids >= 0]):
        members = np.nonzero(ids == l)[0]
        b = boxes.get(int(l))
        flags = []
        if b is not None:
            e = np.asarray(b["extent"])
            if e[0] > 0 and (e[0] - e[1]) / e[0] < symmetric_tol:
                flags.append("near_symmetric_axes_1_2")
            if e[1] > 0 and (e[1] - e[2]) / e[1] < symmetric_tol:
                flags.append("near_symmetric_axes_2_3")
        flags.append("partial_observed_surface_extent")   # Gaussians cover observed surfaces only
        if not metric:
            flags.append("non_metric")
        if int(l) in set(int(a) for a in ambiguous):
            flags.append("ambiguous_may_contain_several_fruits")
        prov_counts = None
        if provenance is not None:
            pv, pc = np.unique(np.asarray(provenance)[members], return_counts=True)
            names = {1: "cluster", 2: "grown", 4: "bootstrap"}
            prov_counts = {names.get(int(a), str(int(a))): int(c) for a, c in zip(pv, pc)}
        out.append({
            "instance_id": int(l),
            "gaussian_ids": members.tolist(),
            "num_gaussians": int(members.size),
            "num_obb_inliers": int(keep[members].sum()),
            "query": query,
            "mean_refined_relevance": float(np.nanmean(refined[members])),
            "median_support": float(np.median(support[members])),
            "median_views": float(np.median(n_views[members])),
            "obb": b,
            "frame": frame,
            "metric": bool(metric),
            "flags": flags,
            "provenance_counts": prov_counts,
            "boundary_unassigned_fraction": (boundary_unassigned or {}).get(int(l)),
            "observed_surface_points": "gaussian_ids (centres of observed-surface Gaussians)",
        })
    return out


def write_instances_json(path, records, unassigned_candidates, meta):
    """Versioned instances.json sidecar."""
    write_json(path, {"schema_version": SCHEMA_VERSION, "instances": records,
                      "unassigned_candidate_gaussians": int(unassigned_candidates), **meta})


# ------------------------------------------------------------------ object extraction exports (Phase IV / V)

def write_object_plys(checkpoint_ply, out_dir, fields, object_ids):
    """scene_labeled.ply (every Gaussian, original attributes + `fields`) and fruit_<k>.ply per object.

    Args:
        checkpoint_ply: frozen checkpoint PLY (never modified).
        fields: list of (name, [N] array) appended to every vertex (gaussian_id is added here).
        object_ids: [N] int (-1 = not an object member).

    Returns:
        (scene path, {object id: path}).
    """
    from plyfile import PlyData, PlyElement
    v = PlyData.read(checkpoint_ply).elements[0].data
    N = len(v)
    for name, a in fields:
        if len(a) != N:
            raise ValueError("{} has {} rows, checkpoint has {} Gaussians".format(name, len(a), N))
    full = _append_fields(v, [("gaussian_id", np.arange(N, dtype=np.int32))] + list(fields))
    os.makedirs(out_dir, exist_ok=True)
    p_scene = os.path.join(out_dir, "scene_labeled.ply")
    PlyData([PlyElement.describe(full, "vertex")]).write(p_scene)
    paths = {}
    d = os.path.join(out_dir, "fruits")
    os.makedirs(d, exist_ok=True)
    ids = np.asarray(object_ids)
    for k in np.unique(ids[ids >= 0]):
        p = os.path.join(d, "fruit_{:04d}.ply".format(int(k)))
        PlyData([PlyElement.describe(full[ids == k], "vertex")]).write(p)
        paths[int(k)] = p
    return p_scene, paths


def write_gaussian_subsets(checkpoint_ply, out_dir, subsets):
    """Light, viewer-ready 3DGS PLYs of Gaussian subsets of the frozen checkpoint.

    Each file holds the checkpoint's own vertex records of the selected Gaussians, in checkpoint order, with
    exactly the original 3DGS properties (position, normals, SH, opacity, scale, rotation) and nothing
    appended, so any 3DGS viewer loads it like the trained model. The checkpoint is read once.

    Args:
        checkpoint_ply: frozen checkpoint PLY (never modified).
        out_dir: destination folder.
        subsets: list of (file name, [N] bool mask).

    Returns:
        {file name: {"path", "gaussians", "bytes"}}.
    """
    from plyfile import PlyData, PlyElement
    v = PlyData.read(checkpoint_ply).elements[0].data
    os.makedirs(out_dir, exist_ok=True)
    out = {}
    for name, mask in subsets:
        mask = np.asarray(mask, bool)
        if len(mask) != len(v):
            raise ValueError("{}: mask has {} rows, checkpoint has {} Gaussians".format(name, len(mask), len(v)))
        p = os.path.join(out_dir, name)
        PlyData([PlyElement.describe(v[mask], "vertex")]).write(p)
        out[name] = {"path": os.path.abspath(p), "gaussians": int(mask.sum()), "bytes": os.path.getsize(p)}
    return out


SH_C0 = 0.28209479177387814      # degree-0 real spherical harmonic: rendered colour = 0.5 + SH_C0 * f_dc


def write_instance_ply(checkpoint_ply, path, instance_ids):
    """Viewer-ready PLY of the object members, coloured by fruit instance.

    One vertex per Gaussian with instance_id >= 0, in checkpoint order, holding the checkpoint's own
    geometry (position, opacity, scale, rotation) plus:
      instance_id  int32, the object id of the extraction (same ids as scene_labeled.ply / objects.json);
      red / green / blue  uchar, one distinct colour per instance (visualization.label_colors, golden-ratio
          hues), read by point-cloud viewers (CloudCompare, MeshLab) as the vertex colour;
    and, when the checkpoint has SH colour (f_dc_*), the degree-0 SH set to the same colour and every
    higher-order coefficient (f_rest_*) set to 0, so a 3DGS viewer renders each fruit in its flat instance
    colour, independent of the viewing direction. The appearance is therefore NOT the trained one (use
    fruit_only.ply or fruits/fruit_<k>.ply for that); the geometry is unchanged.

    Args:
        checkpoint_ply: frozen checkpoint PLY (never modified).
        path: output file.
        instance_ids: [N] int object id per checkpoint Gaussian (-1 = not an object member).

    Returns:
        {"path", "gaussians", "instances", "bytes"}.
    """
    from plyfile import PlyData, PlyElement
    from fruit3dgspp.visualization import label_colors
    v = PlyData.read(checkpoint_ply).elements[0].data
    ids = np.asarray(instance_ids, np.int64)
    if len(ids) != len(v):
        raise ValueError("instance_ids has {} rows, checkpoint has {} Gaussians".format(len(ids), len(v)))
    member = ids >= 0
    sel = ids[member]
    rgb = label_colors(int(sel.max()) + 1 if sel.size else 0)[sel] if sel.size else np.zeros((0, 3), np.uint8)
    names = [n for n in v.dtype.names if n not in ("red", "green", "blue", "instance_id")]
    sub = v[member][names]
    out = _append_fields(sub, [("instance_id", sel.astype(np.int32)), ("red", rgb[:, 0]),
                               ("green", rgb[:, 1]), ("blue", rgb[:, 2])])
    if all("f_dc_{}".format(c) in names for c in range(3)):
        # invert the renderer's colour = 0.5 + SH_C0 * f_dc (gaussian_renderer / utils.sh_utils.SH2RGB)
        for c in range(3):
            out["f_dc_{}".format(c)] = (rgb[:, c].astype(np.float32) / 255.0 - 0.5) / SH_C0
        for n in names:
            if n.startswith("f_rest_"):
                out[n] = 0.0
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    PlyData([PlyElement.describe(out, "vertex")]).write(path)
    return {"path": os.path.abspath(path), "gaussians": int(member.sum()), "instances": int(np.unique(sel).size),
            "bytes": os.path.getsize(path)}


def write_edge_ply(path, points, i, j, edge_fields, point_fields=()):
    """Debug graph: vertices (centres) + edges (vertex1, vertex2, per-edge fields), readable as a line set."""
    from plyfile import PlyData, PlyElement
    vd = [("x", "f4"), ("y", "f4"), ("z", "f4")] + [(n, a.dtype.str) for n, a in point_fields]
    vv = np.empty(len(points), dtype=vd)
    vv["x"], vv["y"], vv["z"] = points[:, 0], points[:, 1], points[:, 2]
    for n, a in point_fields:
        vv[n] = a
    ed = [("vertex1", "i4"), ("vertex2", "i4")] + [(n, a.dtype.str) for n, a in edge_fields]
    ee = np.empty(len(i), dtype=ed)
    ee["vertex1"], ee["vertex2"] = i, j
    for n, a in edge_fields:
        ee[n] = a
    PlyData([PlyElement.describe(vv, "vertex"), PlyElement.describe(ee, "edge")]).write(path)
    return path


def observed_obbs(means, object_ids, json_path):
    """Observed-surface OBBs (legacy format, outlier-filtered centres) keyed by object id."""
    from utils.visualize_clusters import save_cluster_obbs_json
    ids = np.asarray(object_ids)
    keep = np.zeros(len(ids), dtype=bool)
    for lab in np.unique(ids[ids >= 0]):
        members = np.nonzero(ids == lab)[0]
        keep[members[robust_inliers(means[members])]] = True
    obb = save_cluster_obbs_json(means[keep], ids[keep], json_path, method="pca", sort_axes_by_extent=True,
                                 save_rotation_matrix=True) if keep.any() else {"boxes": []}
    return {b["cluster_id"]: b for b in obb["boxes"]}, keep


def inferred_shape_box(shape):
    """Inferred-shape OBB {center, rotation_matrix, extent (full lengths)} of a fitted sphere / ellipsoid, or None."""
    from fruit3dgspp.reasoning.fruit_objects import hypothesis_from_shape
    h = hypothesis_from_shape(shape)
    if h is None:
        return None
    c, R, a = h
    return {"center": np.asarray(c).tolist(), "rotation_matrix": np.asarray(R).tolist(),
            "extent": (2.0 * np.asarray(a)).tolist(), "note": "INFERRED shape (fit), not observed surface"}
