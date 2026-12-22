"""Open3D viewer of a debug-field folder (legacy env; needs a display).

  PYTHONPATH=.:src ~/miniconda3/envs/gaussian_splatting/bin/python tools/view_debug.py DEBUG_DIR \
      [--layer field|semantics|instances|all] [--column NAME] [--check]

DEBUG_DIR is <out>/debug/<debug_id> (printed by debug-field). The per-Gaussian layers are columns of ONE
gaussians_debug.ply (the checkpoint's 3DGS records + debug columns; open it in a 3DGS viewer for the splats);
this viewer shows the Gaussian CENTRES coloured by one column (fixed class palette, id palette, stored PCA
colours, viridis on [p1, p99] for scalars). Keys:
  N / P   next / previous column of the selected layer(s) (printed with its meaning)
  L       cycle layer: field -> semantics -> instances -> all
  B       overlay instances/obb_boxes.ply on / off (when present)
--check loads gaussians_debug.ply, colours every column and loads every line-set PLY without a window.
Display only: nothing is written.
"""

import argparse
import json
import os
import sys

import numpy as np

sys.path[:0] = [os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src")]

LAYERS = ("field", "semantics", "instances", "all")
PLY_NAME = "gaussians_debug.ply"


def load_columns(debug_dir):
    """(xyz [N, 3] float64, columns [{name, kind, layer, quantity, values}]) of gaussians_debug.ply.

    Column metadata comes from the manifest (the writer's record); values are read from the PLY (rgb columns
    from their _red / _green / _blue properties).
    """
    from plyfile import PlyData
    with open(os.path.join(debug_dir, "manifest.json")) as f:
        man = json.load(f)
    rec = [f for f in man.get("files", []) if f.get("path") == PLY_NAME]
    if not rec:
        raise SystemExit("{}: no {} in the manifest (older debug folder or debug.gaussian_ply off)".format(
            debug_dir, PLY_NAME))
    v = PlyData.read(os.path.join(debug_dir, PLY_NAME))["vertex"].data
    xyz = np.stack([v["x"], v["y"], v["z"]], 1).astype(np.float64)
    cols = []
    for c in rec[0]["columns"]:
        if c["kind"] == "rgb":
            vals = np.stack([v[c["name"] + s] for s in ("_red", "_green", "_blue")], 1)
        else:
            vals = v[c["name"]]
        cols.append(dict(c, values=vals))
    return xyz, cols, man


def load_line_set(path):
    """Open3D LineSet (edge element) or PointCloud of a small line-set / centre PLY."""
    import open3d as o3d
    from plyfile import PlyData
    ply = PlyData.read(path)
    if "edge" in [e.name for e in ply.elements]:
        v, e = ply["vertex"].data, ply["edge"].data
        ls = o3d.geometry.LineSet()
        ls.points = o3d.utility.Vector3dVector(np.stack([v["x"], v["y"], v["z"]], 1).astype(np.float64))
        ls.lines = o3d.utility.Vector2iVector(np.stack([e["vertex1"], e["vertex2"]], 1).astype(np.int32))
        if "red" in e.dtype.names:
            ls.colors = o3d.utility.Vector3dVector(np.stack([e["red"], e["green"], e["blue"]], 1) / 255.0)
        return ls
    return o3d.io.read_point_cloud(path)


def line_set_paths(debug_dir):
    """Sorted small PLYs besides gaussians_debug.ply (OBB boxes / centres, affinity edges)."""
    out = []
    for root, _, files in os.walk(debug_dir):
        out += [os.path.join(root, f) for f in files if f.endswith(".ply") and f != PLY_NAME]
    return sorted(out)


def check(debug_dir):
    """Headless: colour every column and load every line set -> number of failures (printed)."""
    from fruit3dgspp import visual_debug as VD
    bad = 0
    xyz, cols, man = load_columns(debug_dir)
    pal = man["palette"]
    print("ok  {} : {} Gaussians, {} debug columns".format(PLY_NAME, len(xyz), len(cols)))
    for c in cols:
        try:
            rgb = VD.column_colors(c["kind"], c["values"], pal)
            assert rgb.shape == (len(xyz), 3)
            print("ok    {:<36} {:<7} {}".format(c["name"], c["kind"], c["quantity"]))
        except Exception as e:                                # noqa: BLE001 - reported per column
            bad += 1
            print("BAD   {}: {}".format(c["name"], e))
    for p in line_set_paths(debug_dir):
        try:
            g = load_line_set(p)
            print("ok  {:<50} {} points {}".format(os.path.relpath(p, debug_dir), type(g).__name__, len(g.points)))
        except Exception as e:                                # noqa: BLE001 - reported per file
            bad += 1
            print("BAD {}: {}".format(os.path.relpath(p, debug_dir), e))
    return bad


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("debug_dir")
    ap.add_argument("--layer", default="semantics", choices=LAYERS)
    ap.add_argument("--column", help="start at this column (e.g. sem_fused_class)")
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args(argv)
    if not os.path.isfile(os.path.join(a.debug_dir, "manifest.json")):
        raise SystemExit("not a debug-field folder (no manifest.json): {}".format(a.debug_dir))
    if a.check:
        return 1 if check(a.debug_dir) else 0
    import open3d as o3d
    from fruit3dgspp import visual_debug as VD
    xyz, cols, man = load_columns(a.debug_dir)
    print("debug {} status {}: {} Gaussians, {} columns".format(man.get("debug_id"), man.get("status"), len(xyz),
                                                               len(cols)))
    state = {"layer": LAYERS.index(a.layer), "i": 0, "boxes": False}
    boxes_path = os.path.join(a.debug_dir, "instances", "obb_boxes.ply")
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(xyz)

    def selected():
        lay = LAYERS[state["layer"]]
        return [c for c in cols if lay == "all" or c["layer"] == lay]
    if a.column:
        names = [c["name"] for c in cols]
        if a.column not in names:
            raise SystemExit("--column {} not in {}".format(a.column, ", ".join(names)))
        state["layer"] = LAYERS.index("all")
        state["i"] = names.index(a.column)
    vis = o3d.visualization.VisualizerWithKeyCallback()
    vis.create_window("debug-field", 1400, 900)

    def show(v, reset=True):
        cs = selected()
        vis.clear_geometries()
        if not cs:
            print("layer {}: no column".format(LAYERS[state["layer"]]))
            return False
        state["i"] %= len(cs)
        c = cs[state["i"]]
        pcd.colors = o3d.utility.Vector3dVector(VD.column_colors(c["kind"], c["values"], man["palette"]) / 255.0)
        vis.add_geometry(pcd, reset_bounding_box=reset)
        if state["boxes"] and os.path.isfile(boxes_path):
            vis.add_geometry(load_line_set(boxes_path), reset_bounding_box=False)
        print("[{} {}/{}] {} ({}): {}".format(LAYERS[state["layer"]], state["i"] + 1, len(cs), c["name"], c["kind"],
                                              c["quantity"]))
        return False

    def step(d):
        def cb(v):
            state["i"] += d
            return show(v, reset=False)
        return cb

    def layer(v):
        state["layer"] = (state["layer"] + 1) % len(LAYERS)
        state["i"] = 0
        return show(v, reset=False)

    def boxes(v):
        state["boxes"] = not state["boxes"]
        return show(v, reset=False)
    vis.register_key_callback(ord("N"), step(1))
    vis.register_key_callback(ord("P"), step(-1))
    vis.register_key_callback(ord("L"), layer)
    vis.register_key_callback(ord("B"), boxes)
    show(vis)
    vis.run()
    vis.destroy_window()
    return 0


if __name__ == "__main__":
    sys.exit(main())
