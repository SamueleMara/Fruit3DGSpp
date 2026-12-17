"""Which source images made it into the COLMAP model and the 3DGS checkpoint, and why.

Separates the two possible causes of a missing view:
  * COLMAP registration: the image is in the matching database but not in the
    sparse model the dataset loader reads (<dataset>/sparse/0);
  * dataset-loader filtering: the image is registered in sparse/0 but absent
    from a checkpoint's cameras.json (train/test split, eval flag, ...).

Per image it reports measured evidence only:
  * matching database (deep-image-matching / COLMAP database.db): keypoints,
    candidate pairs (pairs.txt), pairs with raw matches, geometrically verified
    pairs and inliers (two_view_geometries), inliers to registered images, and
    the connected components of the verified view graph;
  * exposure statistics of the image file: luminance mean / std / p1 / p99,
    saturated (>= 250) and dark (<= 5) pixel fractions, Laplacian variance
    (sharpness proxy);
  * reconstruction quality for registered images: observations (keypoints with
    a 3D point), mean track length and mean COLMAP point reprojection error of
    the observed points (the per-point error is COLMAP's mean over its track, so
    the per-image value is a proxy, not the image's own residual).
No cause is asserted beyond what these numbers show.

  python tools/inspect_registration.py --dataset D --matching-dir D/results_... \
      --checkpoints output/a output/b --out R

Writes <out>/{report.md, report.json, thumbs/<image>.jpg}.
"""

import argparse
import json
import os
import sqlite3
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

PAIR_ID_BASE = 2147483647   # COLMAP: pair_id = id1 * base + id2 with id1 < id2


def pair_ids(pair_id):
    """COLMAP database pair_id -> (image_id1, image_id2)."""
    id2 = int(pair_id) % PAIR_ID_BASE
    return (int(pair_id) - id2) // PAIR_ID_BASE, id2


def read_points3d_tracks(path):
    """points3D.txt -> {point_id: (error, track_length)}.

    scene.colmap_loader.read_points3D_text drops point ids and tracks, which are
    needed here to map image observations to their points.
    """
    out = {}
    with open(path) as f:
        for line in f:
            if line.startswith("#") or not line.strip():
                continue
            e = line.split()
            out[int(e[0])] = (float(e[7]), (len(e) - 8) // 2)
    return out


def read_model(model_dir):
    """Registered images of a COLMAP text/binary model -> {name: record}."""
    from scene.colmap_loader import read_extrinsics_binary, read_extrinsics_text
    txt = os.path.join(model_dir, "images.txt")
    imgs = read_extrinsics_text(txt) if os.path.exists(txt) else read_extrinsics_binary(
        os.path.join(model_dir, "images.bin"))
    p3 = os.path.join(model_dir, "points3D.txt")
    tracks = read_points3d_tracks(p3) if os.path.exists(p3) else {}
    out = {}
    for im in imgs.values():
        ids = [int(i) for i in im.point3D_ids if int(i) != -1]
        err = [tracks[i][0] for i in ids if i in tracks]
        trk = [tracks[i][1] for i in ids if i in tracks]
        from scene.colmap_loader import qvec2rotmat
        R = qvec2rotmat(im.qvec)
        out[im.name] = {"image_id": int(im.id), "keypoints_in_model": int(len(im.point3D_ids)),
                        "observations": len(ids),
                        "mean_track_length": float(np.mean(trk)) if trk else None,
                        "mean_point_error_px": float(np.mean(err)) if err else None,
                        "camera_center": (-R.T @ np.asarray(im.tvec)).round(4).tolist()}
    summary = {"registered": len(out), "points3D": len(tracks),
               "mean_track_length": float(np.mean([t for _, t in tracks.values()])) if tracks else None,
               "mean_point_error_px": float(np.mean([e for e, _ in tracks.values()])) if tracks else None}
    return out, summary


def database_stats(db_path, pairs_txt, registered):
    """Per-image matching evidence from database.db (+ pairs.txt) and the verified view graph."""
    con = sqlite3.connect(db_path)
    names = {int(i): n for i, n in con.execute("SELECT image_id, name FROM images")}
    stats = {n: {"keypoints": 0, "pairs_listed": 0, "pairs_raw_matched": 0, "raw_matches": 0,
                 "pairs_verified": 0, "verified_inliers": 0, "max_pair_inliers": 0,
                 "pairs_verified_with_registered": 0, "max_inliers_to_registered": 0} for n in names.values()}
    for i, rows in con.execute("SELECT image_id, rows FROM keypoints"):
        stats[names[int(i)]]["keypoints"] = int(rows)
    if pairs_txt and os.path.exists(pairs_txt):
        for line in open(pairs_txt):
            p = line.split()
            for n in p[:2]:
                if n in stats:
                    stats[n]["pairs_listed"] += 1
    for pid, rows in con.execute("SELECT pair_id, rows FROM matches"):
        if rows and rows > 0:
            for i in pair_ids(pid):
                stats[names[i]]["pairs_raw_matched"] += 1
                stats[names[i]]["raw_matches"] += int(rows)
    edges = []
    for pid, rows, config in con.execute("SELECT pair_id, rows, config FROM two_view_geometries"):
        if not rows or rows <= 0:
            continue
        a, b = (names[i] for i in pair_ids(pid))
        edges.append((a, b, int(rows), int(config)))
        for n, other in ((a, b), (b, a)):
            s = stats[n]
            s["pairs_verified"] += 1
            s["verified_inliers"] += int(rows)
            s["max_pair_inliers"] = max(s["max_pair_inliers"], int(rows))
            if other in registered:
                s["pairs_verified_with_registered"] += 1
                s["max_inliers_to_registered"] = max(s["max_inliers_to_registered"], int(rows))
    con.close()
    # connected components of the verified view graph (union-find)
    parent = {n: n for n in stats}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    for a, b, _, _ in edges:
        parent[find(a)] = find(b)
    comps = {}
    for n in stats:
        comps.setdefault(find(n), []).append(n)
    components = sorted((sorted(c) for c in comps.values()), key=lambda c: (-len(c), c[0]))
    for k, c in enumerate(components):
        for n in c:
            stats[n]["view_graph_component"] = k
    return stats, edges, components


def exposure_stats(path):
    """Luminance statistics and Laplacian-variance sharpness of one image file."""
    from PIL import Image
    rgb = np.asarray(Image.open(path).convert("RGB"), dtype=np.float64)
    Y = 0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]   # Rec.601 luma, 0..255
    lap = (-4 * Y[1:-1, 1:-1] + Y[:-2, 1:-1] + Y[2:, 1:-1] + Y[1:-1, :-2] + Y[1:-1, 2:])
    return {"size": [int(rgb.shape[1]), int(rgb.shape[0])], "luma_mean": float(Y.mean()), "luma_std": float(Y.std()),
            "luma_p1": float(np.percentile(Y, 1)), "luma_p99": float(np.percentile(Y, 99)),
            "saturated_frac": float((Y >= 250).mean()), "dark_frac": float((Y <= 5).mean()),
            "laplacian_var": float(lap.var())}


def write_thumb(path, dst, width=256):
    """Downscaled JPEG thumbnail."""
    from PIL import Image
    with Image.open(path) as im:
        im = im.convert("RGB")
        im.thumbnail((width, width * 4))
        im.save(dst, quality=85)


def _f(v, fmt="{:.2f}"):
    return "-" if v is None else fmt.format(v)


def main(argv=None):
    """CLI entry -> report.md / report.json / thumbnails."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", required=True, help="dataset root with images/ and sparse/0")
    ap.add_argument("--images", default="images")
    ap.add_argument("--matching-dir", required=True, help="folder with database.db, pairs.txt, reconstruction/")
    ap.add_argument("--checkpoints", nargs="*", default=[], help="3DGS outputs with cameras.json")
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)

    os.makedirs(os.path.join(args.out, "thumbs"), exist_ok=True)
    img_dir = os.path.join(args.dataset, args.images)
    files = sorted(f for f in os.listdir(img_dir) if f.lower().endswith((".png", ".jpg", ".jpeg")))
    model, msum = read_model(os.path.join(args.dataset, "sparse", "0"))
    rec_dir = os.path.join(args.matching_dir, "reconstruction")
    other_models = {}
    if os.path.isdir(rec_dir):
        for m in sorted(os.listdir(rec_dir)):
            md = os.path.join(rec_dir, m)
            if os.path.exists(os.path.join(md, "images.txt")) or os.path.exists(os.path.join(md, "images.bin")):
                other_models[m] = sorted(read_model(md)[0])
    db, edges, components = database_stats(os.path.join(args.matching_dir, "database.db"),
                                           os.path.join(args.matching_dir, "pairs.txt"), set(model))
    ckpts = {}
    for c in args.checkpoints:
        with open(os.path.join(c, "cameras.json")) as f:
            ckpts[c] = sorted({cam["img_name"] + ("" if cam["img_name"].endswith(".png") else ".png")
                               for cam in json.load(f)})
    rows = []
    for n in files:
        exp = exposure_stats(os.path.join(img_dir, n))
        write_thumb(os.path.join(img_dir, n), os.path.join(args.out, "thumbs", os.path.splitext(n)[0] + ".jpg"))
        rec = {"image": n, "registered_sparse0": n in model, "in_database": n in db,
               "in_reconstruction_models": [m for m, names in other_models.items() if n in names],
               "in_checkpoints": {c: n in names for c, names in ckpts.items()},
               "exposure": exp, "matching": db.get(n), "reconstruction": model.get(n)}
        if rec["registered_sparse0"]:
            loader = [c for c, inside in rec["in_checkpoints"].items() if not inside]
            rec["cause"] = "registered" if not loader else "dataset-loader filtering in " + ", ".join(loader)
        else:
            rec["cause"] = "COLMAP registration (not in sparse/0" + (
                "; not in any reconstruction model)" if not rec["in_reconstruction_models"] else ")")
        rows.append(rec)
    report = {"dataset": os.path.abspath(args.dataset), "matching_dir": os.path.abspath(args.matching_dir),
              "sparse0": msum, "reconstruction_models": {m: len(v) for m, v in other_models.items()},
              "verified_view_graph_components": components,
              "verified_edges": [{"a": a, "b": b, "inliers": r, "config": c} for a, b, r, c in edges],
              "checkpoints": {c: len(v) for c, v in ckpts.items()}, "images": rows}
    with open(os.path.join(args.out, "report.json"), "w") as f:
        json.dump(report, f, indent=1)

    L = ["# Registration report", "",
         "Dataset `{}`; matching `{}`.".format(report["dataset"], report["matching_dir"]), "",
         "- sparse/0 (read by the 3DGS loader): {} registered of {} source images; {} points, mean track "
         "length {}, mean point reprojection error {} px.".format(
             msum["registered"], len(files), msum["points3D"], _f(msum["mean_track_length"]),
             _f(msum["mean_point_error_px"], "{:.3f}")),
         "- Reconstruction models in the matching folder: {}.".format(
             ", ".join("{} ({} images)".format(m, k) for m, k in report["reconstruction_models"].items()) or "none"),
         "- Checkpoints: {}.".format(", ".join("`{}` ({} cameras)".format(c, k) for c, k in report["checkpoints"].items())),
         "- Verified view-graph components (pairs with geometrically verified inliers): {}.".format(
             "; ".join("{} images".format(len(c)) for c in components)), "",
         "| thumb | image | cause | kp | pairs listed / raw / verified | verified w/ registered | max inliers to registered "
         "| component | obs | track | err px | luma mean / std | sat / dark | Laplacian var |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        m, e, c = r["matching"] or {}, r["exposure"], r["reconstruction"] or {}
        L.append("| ![](thumbs/{}.jpg) | {} | {} | {} | {} / {} / {} | {} | {} | {} | {} | {} | {} | {:.1f} / {:.1f} | "
                 "{:.3f} / {:.3f} | {:.1f} |".format(
                     os.path.splitext(r["image"])[0], r["image"], r["cause"], m.get("keypoints", "-"),
                     m.get("pairs_listed", "-"), m.get("pairs_raw_matched", "-"), m.get("pairs_verified", "-"),
                     m.get("pairs_verified_with_registered", "-"), m.get("max_inliers_to_registered", "-"),
                     m.get("view_graph_component", "-"), c.get("observations", "-"),
                     _f(c.get("mean_track_length")), _f(c.get("mean_point_error_px"), "{:.3f}"),
                     e["luma_mean"], e["luma_std"], e["saturated_frac"], e["dark_frac"], e["laplacian_var"]))
    L += ["", "Columns: kp = SuperPoint keypoints in the database; pairs listed = retrieval pairs in pairs.txt; "
          "raw = pairs with raw matches; verified = pairs with geometrically verified inliers; obs = keypoints "
          "with a 3D point in sparse/0; track = mean track length of those points; err = mean COLMAP point error "
          "of those points (a per-point track mean, a proxy for the image's residual); sat / dark = luma >= 250 / "
          "<= 5 pixel fractions; Laplacian var = sharpness proxy. Measured values only; no cause is asserted "
          "beyond registered vs not registered vs loader-filtered."]
    with open(os.path.join(args.out, "report.md"), "w") as f:
        f.write("\n".join(L) + "\n")
    print("\n".join(L[:8]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
