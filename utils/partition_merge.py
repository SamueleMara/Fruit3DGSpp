"""Merge the Gaussian models trained on the parts of a partitioned scene.

See utils/colmap_partition.py for the partition. Each part model is cropped
to its own cell (Gaussian centre in [lo, hi) in the partition frame) and the
crops are concatenated, so every location is represented by exactly one part.
The result is a normal model folder (point_cloud/iteration_<it>/..., cfg_args,
cameras.json, exposure.json) whose cfg_args points at the full dataset, so
render.py, filter.py and instance_embedding_clustering.py read it as if it
had been trained in one piece.
"""

import json
import os
import re
from argparse import Namespace

import numpy as np
from plyfile import PlyData, PlyElement

from arguments import write_cfg_args
from utils.colmap_partition import in_cell, load_partition, to_local

MODELS_DIRNAME = "models"
MERGED_DIRNAME = "merged"
# PLYs written per iteration by training; merged when every part has them
MERGED_PLY_NAMES = ("point_cloud.ply", "scene_mask_filtered_renderer.ply")


def read_vertices(path):
    """Vertex table of a Gaussian PLY as a numpy structured array."""
    return PlyData.read(path).elements[0].data


def write_vertices(path, vertices):
    """Write a structured vertex array as a binary PLY (same layout as save_ply)."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    PlyData([PlyElement.describe(vertices, "vertex")]).write(path)


def owned_rows(vertices, lo, hi, origin, axes):
    """[N] bool: Gaussians whose centre (x, y, z) lies in the cell [lo, hi)."""
    xyz = np.stack([vertices["x"], vertices["y"], vertices["z"]], axis=1).astype(np.float64)
    return in_cell(to_local(xyz, origin, axes), lo, hi)


def merge_vertices(tables, cells, origin, axes):
    """Crop every part's Gaussians to its cell and concatenate them.

    Args:
        tables: list of structured arrays, one per part, same dtype.
        cells: list of (lo, hi), one per part.
        origin, axes: partition frame.

    Returns:
        (merged structured array, list of {"total", "kept"} per part).

    Raises:
        ValueError if the parts have different PLY layouts.
    """
    if any(t.dtype != tables[0].dtype for t in tables):
        raise ValueError("part PLYs have different attributes: {}".format(
            sorted(set(str(t.dtype.names) for t in tables))))
    kept, stats = [], []
    for table, (lo, hi) in zip(tables, cells):
        mask = owned_rows(table, lo, hi, origin, axes)
        kept.append(table[mask])
        stats.append({"total": int(len(table)), "kept": int(mask.sum())})
    return np.concatenate(kept), stats


def iterations_of(model_dir):
    """Iterations saved under model_dir/point_cloud (iteration_<n> folders)."""
    root = os.path.join(model_dir, "point_cloud")
    if not os.path.isdir(root):
        return set()
    return {int(m.group(1)) for m in (re.fullmatch(r"iteration_(\d+)", d) for d in os.listdir(root)) if m}


def read_cfg_args(model_dir):
    """Namespace stored in model_dir/cfg_args (written by train*.py)."""
    with open(os.path.join(model_dir, "cfg_args")) as f:
        return eval(f.read(), {"Namespace": Namespace})


def merge_cameras_json(model_dirs):
    """Union of the parts' cameras.json, one entry per image, ids renumbered."""
    merged, seen = [], set()
    for model_dir in model_dirs:
        with open(os.path.join(model_dir, "cameras.json")) as f:
            for cam in json.load(f):
                if cam["img_name"] not in seen:
                    seen.add(cam["img_name"])
                    merged.append(dict(cam, id=len(merged)))
    return merged


def merge_exposures(model_dirs):
    """Union of the parts' exposure.json; an image trained in several parts
    keeps the exposure of the first part (in part order) that has it."""
    merged = {}
    for model_dir in model_dirs:
        path = os.path.join(model_dir, "exposure.json")
        if os.path.exists(path):
            with open(path) as f:
                for name, value in json.load(f).items():
                    merged.setdefault(name, value)
    return merged


def merge_partitioned_models(out_dir, iteration=-1, merged_dir=None):
    """Merge out_dir/models/part_XX into one model folder.

    Args:
        out_dir: folder holding partition.json and models/part_XX.
        iteration: iteration to merge; -1 = the largest one every part saved.
        merged_dir: output model folder (default out_dir/merged).

    Returns:
        The merge report dict (also written to merged_dir/merge_report.json).

    Raises:
        FileNotFoundError if a part model is missing or lacks the iteration.
    """
    manifest, origin, axes, cells = load_partition(out_dir)
    model_dirs = [os.path.join(out_dir, MODELS_DIRNAME, p["name"]) for p in manifest["parts"]]
    missing = [d for d in model_dirs if not os.path.isfile(os.path.join(d, "cfg_args"))]
    if missing:
        raise FileNotFoundError("part models not trained: {}".format(missing))

    common = set.intersection(*[iterations_of(d) for d in model_dirs])
    if iteration == -1:
        if not common:
            raise FileNotFoundError("no iteration saved by every part")
        iteration = max(common)
    elif iteration not in common:
        raise FileNotFoundError("iteration {} is not saved by every part (common: {})".format(
            iteration, sorted(common)))

    merged_dir = merged_dir or os.path.join(out_dir, MERGED_DIRNAME)
    it_dir = "iteration_{}".format(iteration)
    report = {"iteration": iteration, "parts": [p["name"] for p in manifest["parts"]], "plys": {}}
    for ply_name in MERGED_PLY_NAMES:
        paths = [os.path.join(d, "point_cloud", it_dir, ply_name) for d in model_dirs]
        present = [os.path.exists(p) for p in paths]
        if not any(present):
            continue
        if not all(present):
            report["plys"][ply_name] = "skipped: missing in {}".format(
                [n for n, ok in zip(report["parts"], present) if not ok])
            continue
        vertices, stats = merge_vertices([read_vertices(p) for p in paths], cells, origin, axes)
        write_vertices(os.path.join(merged_dir, "point_cloud", it_dir, ply_name), vertices)
        report["plys"][ply_name] = {"merged": int(len(vertices)), "parts": stats}

    # model folder metadata, pointing at the full dataset
    cfg = read_cfg_args(model_dirs[0])
    cfg.source_path = manifest["source_path"]
    cfg.model_path = os.path.abspath(merged_dir)
    os.makedirs(merged_dir, exist_ok=True)
    write_cfg_args(merged_dir, cfg)
    with open(os.path.join(merged_dir, "cameras.json"), "w") as f:
        json.dump(merge_cameras_json(model_dirs), f)
    with open(os.path.join(merged_dir, "exposure.json"), "w") as f:
        json.dump(merge_exposures(model_dirs), f, indent=2)
    with open(os.path.join(merged_dir, "merge_report.json"), "w") as f:
        json.dump(report, f, indent=2)
    return report
