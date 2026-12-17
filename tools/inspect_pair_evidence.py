"""Inspect sampled PairTable entries with their evidence (spec M3 / M7 debugging).

For each pair source (LOCAL+, FRAGMENT+, BOUNDARY-) it samples --per-source
pairs (seeded) and writes <out>/graph/pair_evidence/samples.json with the pair's
cue values (x, v, plane, normal) and multi-view counts (shared_front,
continuous, free, occluded) when the pair is a graph edge. With --dataset and
--geometry (legacy environment) it also writes one PNG per sampled pair: the
dataset RGB image of the view where both endpoints project closest to the
image centre, with the two endpoints (green = +, red = -) and a crop around
them. Images are the input photographs; no mask is read.

  # JSON only (any environment)
  python tools/inspect_pair_evidence.py --out R [--per-source 8]
  # JSON + PNGs (legacy env)
  PYTHONPATH=.:submodules/diff-gaussian-rasterization python tools/inspect_pair_evidence.py \
      --out R --dataset D --geometry M [--per-source 8]
"""

import argparse
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, ROOT)

EVIDENCE_KEYS = ("x", "v", "plane", "normal", "rgb", "shared_front", "continuous", "free", "occluded", "resolved")


def sample_pairs(pairs, per_source, seed):
    """{source name: indices into the pair table} (seeded, without replacement)."""
    from fruit3dgspp.reasoning.pair_mining import SOURCE_NAMES
    rng = np.random.default_rng(seed)
    out = {}
    for s, name in SOURCE_NAMES.items():
        idx = np.nonzero(pairs["source"] == s)[0]
        out[name] = np.sort(rng.choice(idx, min(per_source, len(idx)), replace=False)) if len(idx) else idx
    return out


def pair_records(graph, pairs, picked):
    """JSON-ready records: pair ids, sign, support, hard flag and the edge evidence (if a graph edge)."""
    n = int(max(graph["i"].max(), graph["j"].max(), pairs["j"].max())) + 1
    gkey = graph["i"].astype(np.int64) * n + graph["j"]
    order = np.argsort(gkey)
    recs = {}
    for name, idx in picked.items():
        rows = []
        for t in idx:
            a, b = int(pairs["i"][t]), int(pairs["j"][t])
            k = np.int64(a) * n + b
            pos = np.searchsorted(gkey[order], k)
            e = int(order[pos]) if pos < len(order) and gkey[order[pos]] == k else None
            ev = None
            if e is not None:
                ev = {key: (None if not np.isfinite(float(graph[key][e])) else float(graph[key][e]))
                      for key in EVIDENCE_KEYS if key in graph}
            rows.append({"pair_index": int(t), "i": a, "j": b, "sign": int(pairs["sign"][t]),
                         "support": int(pairs["support"][t]), "hard": bool(pairs["hard"][t]),
                         "diagnostic_split": bool(pairs["diagnostic"][t]), "graph_edge": e, "evidence": ev})
        recs[name] = rows
    return recs


def render_pngs(dataset, geometry, cfg, means, recs, outdir, crop=96):
    """One PNG per sampled pair on the input photograph (legacy env)."""
    import torch
    from PIL import Image, ImageDraw
    from fruit3dgspp.geometry.surface_graph import project
    from fruit3dgspp.pipeline import _load_geometry
    _, _, cams, _, _ = _load_geometry(dataset, geometry, cfg)
    pts = torch.tensor(means, dtype=torch.float32, device="cuda")
    for name, rows in recs.items():
        for r in rows:
            p = pts[[r["i"], r["j"]]]
            best, best_d = None, np.inf
            for c in cams:
                px, py, z = (t.cpu().numpy() for t in project(c, p))
                W, H = int(c.image_width), int(c.image_height)
                inside = (z > 0).all() and (px >= 0).all() and (px < W).all() and (py >= 0).all() and (py < H).all()
                if inside:
                    d = float(np.hypot(px.mean() - W / 2, py.mean() - H / 2))
                    if d < best_d:
                        best, best_d = (c, px, py), d
            if best is None:
                r["png"] = None
                continue
            c, px, py = best
            img = (c.original_image.permute(1, 2, 0).clamp(0, 1).cpu().numpy() * 255).astype(np.uint8)
            im = Image.fromarray(img)
            dr = ImageDraw.Draw(im)
            col = (0, 255, 0) if r["sign"] > 0 else (255, 0, 0)
            dr.line([(px[0], py[0]), (px[1], py[1])], fill=col, width=1)
            for x, y in zip(px, py):
                dr.ellipse([x - 3, y - 3, x + 3, y + 3], outline=col)
            cx, cy = float(px.mean()), float(py.mean())
            box = (int(max(cx - crop, 0)), int(max(cy - crop, 0)), int(min(cx + crop, im.width)),
                   int(min(cy + crop, im.height)))
            crop_im = im.crop(box).resize((4 * (box[2] - box[0]), 4 * (box[3] - box[1])), Image.NEAREST)
            path = os.path.join(outdir, "{}_{}_{}.png".format(name.strip("+-").lower(), r["i"], r["j"]))
            canvas = Image.new("RGB", (im.width // 2 + crop_im.width, max(im.height // 2, crop_im.height)))
            canvas.paste(im.resize((im.width // 2, im.height // 2)), (0, 0))
            canvas.paste(crop_im, (im.width // 2, 0))
            canvas.save(path)
            r["png"] = path
            r["view"] = c.image_name


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True, help="run folder with graph/surface_graph.npz and graph/pair_table.npz")
    ap.add_argument("--per-source", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--dataset")
    ap.add_argument("--geometry")
    ap.add_argument("--config", default=os.path.join(ROOT, "configs", "fruit3dgspp", "default.yaml"))
    args = ap.parse_args()
    from fruit3dgspp.config import load_config
    from fruit3dgspp.pipeline import graph_dir, load_graph
    g, gmeta = load_graph(args.out)
    z = np.load(os.path.join(graph_dir(args.out), "pair_table.npz"))
    pairs = {k: z[k] for k in z.files}
    recs = pair_records(g, pairs, sample_pairs(pairs, args.per_source, args.seed))
    outdir = os.path.join(graph_dir(args.out), "pair_evidence")
    os.makedirs(outdir, exist_ok=True)
    if args.dataset and args.geometry:
        render_pngs(args.dataset, args.geometry, load_config(args.config), g["means"], recs, outdir)
    with open(os.path.join(outdir, "samples.json"), "w") as f:
        json.dump({"geometry_hash": gmeta["geometry_hash"], "seed": args.seed, "per_source": args.per_source,
                   "samples": recs}, f, indent=2)
    print(json.dumps({k: len(v) for k, v in recs.items()}), "->", outdir)


if __name__ == "__main__":
    main()
