"""Interactive Open3D viewer of one object-extract result (legacy env; needs a display).

  PYTHONPATH=.:src ~/miniconda3/envs/gaussian_splatting/bin/python tools/view_objects.py \
      --out R [--object-id OBJ_ID | latest] [--backend mcm] [--check]

Shows the Gaussian centres of <out>/objects/<id>/scene_labeled.ply (every Gaussian, original
order) with the boxes of objects.json. Keys:
  1 / 2 / 3 / 4  colours: four classes (unknown magenta) / object ids / uncertainty (top-1 class
                 probability, viridis; unresolved or no evidence magenta) / Gaussian RGB
  F              object members only <-> whole scene
  B              hide / show background, leaf and wood (keep fruit, unknown and members)
  O / I          observed-surface OBBs / INFERRED shape boxes (white) on / off
  N / P          next / previous object: the orbit centre moves to it (rotate with the mouse to
                 inspect its back side, contacts and leaf contamination)
  A              whole-scene view
--check loads everything and prints a summary without opening a window (headless check).
Display only: nothing is written; the checkpoint and the run folder are never modified.
"""

import argparse
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, ROOT)

SH_C0 = 0.28209479177387814


def load_scene(obj_dir):
    """(data dict of per-Gaussian arrays, objects.json record) of an object-extract folder."""
    from plyfile import PlyData
    v = PlyData.read(os.path.join(obj_dir, "scene_labeled.ply")).elements[0].data
    names = v.dtype.names
    data = {"xyz": np.stack([v["x"], v["y"], v["z"]], axis=1).astype(np.float64)}
    for k in ("semantic_class", "instance_id", "unresolved_reason", "membership"):
        data[k] = np.asarray(v[k]).astype(np.int64)
    for k in names:
        if k.startswith("p_"):
            data[k] = np.asarray(v[k], np.float64)
    if all("f_dc_{}".format(c) in names for c in range(3)):
        data["rgb"] = 0.5 + SH_C0 * np.stack([v["f_dc_{}".format(c)] for c in range(3)], axis=1)
    else:
        data["rgb"] = np.full((len(v), 3), 0.5)
    with open(os.path.join(obj_dir, "objects.json")) as f:
        rec = json.load(f)
    return data, rec


def box_linesets(objects, key, colors):
    """[(object id, LineSet)] of the given box record key (observed_surface_obb / inferred_shape_box)."""
    import open3d as o3d
    out = []
    for ob in objects:
        b = ob.get(key)
        if not b:
            continue
        R = np.asarray(b["rotation_matrix"], np.float64)
        obb = o3d.geometry.OrientedBoundingBox(np.asarray(b["center"], np.float64), R,
                                               np.asarray(b["extent"], np.float64))
        ls = o3d.geometry.LineSet.create_from_oriented_bounding_box(obb)
        ls.paint_uniform_color(colors(ob["object_id"]))
        out.append((ob["object_id"], ls))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True, help="run folder")
    ap.add_argument("--object-id", default="latest", help="object-extract id (<out>/objects/<id>) or `latest` "
                    "(default: the newest finished extraction, optionally of --semantic-id / --backend)")
    ap.add_argument("--semantic-id", help="restrict --object-id latest to extractions of this semantic field")
    ap.add_argument("--backend", help="restrict --object-id latest to this segmentation backend (e.g. mcm, joint)")
    ap.add_argument("--point-size", type=float, default=2.0)
    ap.add_argument("--check", action="store_true", help="load and summarise only (no window)")
    args = ap.parse_args()

    from fruit3dgspp.run_ids import resolve
    try:
        args.object_id = resolve(args.out, "objects", args.object_id, semantic_id=args.semantic_id,
                                 backend=args.backend, flag="--object-id")
    except ValueError as e:
        raise SystemExit(str(e))
    import open3d as o3d
    from fruit3dgspp.config import load_config
    from fruit3dgspp.reasoning.semantic_classes import CLASS_NAMES
    from fruit3dgspp.visualization import OBJECT_VIEW_MODES, label_colors, object_point_colors
    obj_dir = os.path.join(args.out, "objects", args.object_id)
    data, rec = load_scene(obj_dir)
    sf_colors = load_config(None)["semantic_field"]["colors"]
    class_colors = np.array([sf_colors[c] for c in CLASS_NAMES], np.uint8)
    unknown = np.array(sf_colors["unknown"], np.uint8)
    objects = rec["objects"]
    n_obj = int(data["instance_id"].max()) + 1 if (data["instance_id"] >= 0).any() else 0
    pal = label_colors(max(n_obj, 1)).astype(np.float64) / 255.0
    observed = box_linesets(objects, "observed_surface_obb", lambda k: pal[k])
    inferred = box_linesets(objects, "inferred_shape_box", lambda k: (1.0, 1.0, 1.0))
    colors = {m: object_point_colors(m, data, class_colors, unknown) for m in OBJECT_VIEW_MODES}
    print("{}: {} Gaussians, {} objects ({}), {} observed / {} inferred boxes, units: {}".format(
        args.object_id, len(data["xyz"]), len(objects), rec["backend"], len(observed), len(inferred), rec["units"]))
    if args.check:
        return 0

    st = {"mode": "class", "members_only": False, "hide_bg": False, "obb": True, "inferred": False, "focus": -1}
    pcd = o3d.geometry.PointCloud()
    vis = o3d.visualization.VisualizerWithKeyCallback()
    vis.create_window("Fruit3DGS++ objects: " + args.object_id)
    vis.get_render_option().point_size = args.point_size
    vis.get_render_option().background_color = np.array([0.05, 0.05, 0.05])

    def visible():
        m = np.ones(len(data["xyz"]), bool)
        if st["members_only"]:
            m &= data["instance_id"] >= 0
        if st["hide_bg"]:
            fruit_or_unknown = (data["semantic_class"] == CLASS_NAMES.index("target_fruit")) | \
                (data["semantic_class"] < 0)
            m &= fruit_or_unknown | (data["instance_id"] >= 0)
        return m

    def refresh(reset_view=False):
        m = visible()
        pcd.points = o3d.utility.Vector3dVector(data["xyz"][m])
        pcd.colors = o3d.utility.Vector3dVector(colors[st["mode"]][m])
        vis.clear_geometries()
        vis.add_geometry(pcd, reset_bounding_box=reset_view)
        for flag, boxes in (("obb", observed), ("inferred", inferred)):
            if st[flag]:
                for _, ls in boxes:
                    vis.add_geometry(ls, reset_bounding_box=False)
        if st["focus"] >= 0 and objects:
            ob = objects[st["focus"]]
            c = ob.get("physical_center_estimate") or ob["observed_centroid"]
            ctr = vis.get_view_control()
            ctr.set_lookat(np.asarray(c, np.float64))
            ctr.set_zoom(0.15)
            print("object {} ({} Gaussians, shape {}, flags {})".format(ob["object_id"], ob["num_gaussians"],
                                                                         ob["shape"]["model"], ob["flags"]))
        return False

    def setter(**kw):
        def f(_vis):
            st.update(kw)
            return refresh()
        return f

    def toggle(key):
        def f(_vis):
            st[key] = not st[key]
            return refresh()
        return f

    def step(d):
        def f(_vis):
            if objects:
                st["focus"] = (st["focus"] + d) % len(objects)
            return refresh()
        return f

    def whole(_vis):
        st["focus"] = -1
        refresh(reset_view=True)
        vis.reset_view_point(True)
        return False

    for key, mode in zip("1234", OBJECT_VIEW_MODES):
        vis.register_key_callback(ord(key), setter(mode=mode))
    vis.register_key_callback(ord("F"), toggle("members_only"))
    vis.register_key_callback(ord("B"), toggle("hide_bg"))
    vis.register_key_callback(ord("O"), toggle("obb"))
    vis.register_key_callback(ord("I"), toggle("inferred"))
    vis.register_key_callback(ord("N"), step(1))
    vis.register_key_callback(ord("P"), step(-1))
    vis.register_key_callback(ord("A"), whole)
    refresh(reset_view=True)
    vis.run()
    vis.destroy_window()
    return 0


if __name__ == "__main__":
    sys.exit(main())
