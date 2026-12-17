"""Measured depth (RGB-D) manifest, loading and conversion (Stage A1).

A depth manifest is a JSON file that states, explicitly, everything needed to
interpret every depth image; nothing is inferred from value magnitudes:

    {
      "schema": "fruit3dgspp.depth/1",
      "units": "mm",                       # m | cm | mm | um  (per-image override allowed)
      "depth_type": "z",                   # z = camera-axis Z, ray = distance along the pixel ray
      "registration": "rgb",               # depth pixels are registered to the RGB image
      "intrinsics": {"fx":..,"fy":..,"cx":..,"cy":..,"width":..,"height":..},  # of the depth image;
                                           # needed for depth_type "ray"
      "invalid_values": [0, 65535],        # raw values meaning "no measurement"
      "valid_range": [0.1, 5.0],           # optional, in metres, after unit conversion
      "scene_units_per_meter": 1.0,        # metric scale of the reconstruction; null = unknown
      "images": {"IMG_0001.JPG": {"path": "depth/IMG_0001.png"},
                 "IMG_0002.JPG": {"available": false}}
    }

Paths are relative to the manifest folder unless absolute. An image without
an entry, or with "available": false, has NO depth (represented as None, never
as a zero map). Only depth registered to the RGB camera is supported:
unregistered depth would need a reprojection with the depth camera pose,
which is not implemented and fails explicitly.

Conventions: the returned depth is camera-axis Z in SCENE units
(metres * scene_units_per_meter) at the requested render resolution,
resampled with nearest neighbour on pixel centres (invalid pixels are never
blended into valid ones).
"""

import json
import os

import numpy as np

from fruit3dgspp.contracts import BlockedError

SCHEMA = "fruit3dgspp.depth/1"
UNIT_TO_METRE = {"m": 1.0, "cm": 1e-2, "mm": 1e-3, "um": 1e-6}


def load_manifest(path):
    """Read and validate a depth manifest; returns a dict with absolute paths.

    Raises:
        ValueError on missing / unknown units, depth type, registration or
        schema; BlockedError when the metric scale is unknown (null).
    """
    with open(path) as f:
        man = json.load(f)
    if man.get("schema") != SCHEMA:
        raise ValueError("depth manifest schema must be {!r}, got {!r}".format(SCHEMA, man.get("schema")))
    if man.get("registration") != "rgb":
        raise ValueError("only depth registered to the RGB image (registration: rgb) is supported; "
                         "unregistered depth needs a reprojection that is not implemented")
    if man.get("depth_type") not in ("z", "ray"):
        raise ValueError("depth_type must be 'z' or 'ray' (never guessed)")
    if man["depth_type"] == "ray" and "intrinsics" not in man:
        raise ValueError("depth_type 'ray' needs the depth image intrinsics")
    base = os.path.dirname(os.path.abspath(path))
    images = {}
    for name, e in man.get("images", {}).items():
        e = dict(e)
        units = e.get("units", man.get("units"))
        if e.get("available", True):
            if units not in UNIT_TO_METRE:
                raise ValueError("depth units of {} must be one of {} (never inferred), got {!r}".format(
                    name, sorted(UNIT_TO_METRE), units))
            if "path" not in e:
                raise ValueError("depth entry {} has no path".format(name))
            e["path"] = e["path"] if os.path.isabs(e["path"]) else os.path.join(base, e["path"])
            e["units"] = units
        images[name] = e
    man["images"] = images
    if man.get("scene_units_per_meter") is None:
        raise BlockedError("depth manifest {}: scene_units_per_meter is unknown; metric depth cannot be related "
                           "to the reconstruction (recover the scale first)".format(path))
    if float(man["scene_units_per_meter"]) <= 0:
        raise ValueError("scene_units_per_meter must be > 0")
    man["path"] = os.path.abspath(path)
    return man


def read_raw_depth(path):
    """Raw depth array [H, W] float64 from .npy / .png / .tif (no scaling)."""
    if path.endswith(".npy"):
        d = np.load(path)
    else:
        import cv2
        d = cv2.imread(path, cv2.IMREAD_UNCHANGED)
        if d is None:
            raise IOError("cannot read depth image {}".format(path))
    d = np.asarray(d, dtype=np.float64)
    if d.ndim == 3:
        raise ValueError("depth image {} has {} channels; expected a single channel".format(path, d.shape[2]))
    return d


def ray_to_z(ray, fx, fy, cx, cy):
    """Ray distance -> camera-axis Z for a pinhole camera (pixel-centre coords).

    Z = r / sqrt(1 + ((u - cx)/fx)^2 + ((v - cy)/fy)^2), u = col + 0.5, v = row + 0.5.
    """
    H, W = ray.shape
    u = (np.arange(W) + 0.5 - cx) / fx
    v = (np.arange(H) + 0.5 - cy) / fy
    return ray / np.sqrt(1.0 + u[None, :] ** 2 + v[:, None] ** 2)


def resample_nearest(arr, out_h, out_w):
    """Nearest-neighbour resampling on pixel centres ([H, W] -> [out_h, out_w])."""
    H, W = arr.shape
    rows = np.minimum((np.arange(out_h) + 0.5) * H / float(out_h), H - 1e-9).astype(np.int64)
    cols = np.minimum((np.arange(out_w) + 0.5) * W / float(out_w), W - 1e-9).astype(np.int64)
    return arr[rows[:, None], cols[None, :]]


def metric_depth(man, image_name):
    """(Z in metres [H, W] with NaN where invalid, valid [H, W]) at the depth image
    resolution, or None when the image has no depth."""
    e = man["images"].get(image_name)
    if e is None or not e.get("available", True):
        return None
    raw = read_raw_depth(e["path"])
    invalid = np.zeros(raw.shape, dtype=bool)
    for v in man.get("invalid_values", []):
        invalid |= raw == v
    invalid |= ~np.isfinite(raw)
    z = raw * UNIT_TO_METRE[e["units"]]
    if man["depth_type"] == "ray":
        k = man["intrinsics"]
        if (k["height"], k["width"]) != raw.shape:
            raise ValueError("depth image {} is {} but the manifest intrinsics are for {}x{}".format(
                e["path"], raw.shape, k["height"], k["width"]))
        z = ray_to_z(z, k["fx"], k["fy"], k["cx"], k["cy"])
    lo, hi = man.get("valid_range", [0.0, np.inf])
    invalid |= (z <= max(lo, 0.0)) | (z > hi)
    z = np.where(invalid, np.nan, z)
    return z, ~invalid


def depth_for_render(man, image_name, render_h, render_w, rgb_h, rgb_w):
    """Measured camera-axis Z in SCENE units at the render resolution.

    Args:
        man: validated manifest.
        image_name: COLMAP image name.
        render_h, render_w: render size of the camera.
        rgb_h, rgb_w: original RGB size; the depth image must have the same
            aspect ratio (it is registered to the RGB image).

    Returns:
        (depth [render_h, render_w] float32 with NaN invalid, valid bool) or None.
    """
    out = metric_depth(man, image_name)
    if out is None:
        return None
    z, valid = out
    H, W = z.shape
    if abs(W / float(H) - rgb_w / float(rgb_h)) > 0.01 * rgb_w / float(rgb_h):
        raise ValueError("depth {}x{} and RGB {}x{} of {} have different aspect ratios".format(
            W, H, rgb_w, rgb_h, image_name))
    z = resample_nearest(z, render_h, render_w) * float(man["scene_units_per_meter"])
    valid = resample_nearest(valid, render_h, render_w)
    return z.astype(np.float32), valid


def write_trainer_dataset(man, dataset, out_dataset, images_subdir="images"):
    """Make an RGB-D copy of a COLMAP dataset for the legacy trainer's `-d` depth loss.

    The trainer reads inverse depth from 16-bit PNGs (value / 65536) times a
    per-image scale from sparse/0/depth_params.json. Here every image uses
    one global scale (no fitting; the metric scale comes from the manifest):
        png = round(invZ / inv_max * 65535),  scale = inv_max * 65536 / 65535,
    with invZ = 1 / Z_scene; invalid pixels are 0 and "valid_from_nonzero"
    tells the camera loader to exclude them from the loss. Images without
    depth get no PNG and no depth loss.

    out_dataset gets: images -> symlink to the original folder, sparse/0
    copied (+ depth_params.json), depths/<stem>.png. The original dataset is
    not modified.

    Returns:
        summary dict (images with depth, inv_max, max quantisation error of invZ).
    """
    import shutil
    import cv2
    src_sparse = os.path.join(dataset, "sparse", "0")
    if os.path.exists(out_dataset) and os.listdir(out_dataset):
        raise FileExistsError("{} exists and is not empty".format(out_dataset))
    os.makedirs(os.path.join(out_dataset, "sparse"), exist_ok=True)
    shutil.copytree(src_sparse, os.path.join(out_dataset, "sparse", "0"))
    os.symlink(os.path.abspath(os.path.join(dataset, images_subdir)), os.path.join(out_dataset, "images"))
    depth_dir = os.path.join(out_dataset, "depths")
    os.makedirs(depth_dir)
    s = float(man["scene_units_per_meter"])
    inv = {}
    for name in sorted(man["images"]):
        out = metric_depth(man, name)
        if out is None:
            continue
        z, valid = out
        inv[name] = (np.where(valid, 1.0 / (z * s), 0.0), valid)
    if not inv:
        raise ValueError("no image of the manifest has depth")
    inv_max = max(float(a.max()) for a, _ in inv.values())
    params, max_err = {}, 0.0
    for name, (a, valid) in inv.items():
        q = np.round(a / inv_max * 65535.0).astype(np.uint16)
        q[valid & (q == 0)] = 1          # a valid far pixel must not read as invalid
        decoded = q.astype(np.float64) / 65536.0 * (inv_max * 65536.0 / 65535.0)
        max_err = max(max_err, float(np.abs(decoded - a)[valid].max()) if valid.any() else 0.0)
        stem = name[: -(len(name.split(".")[-1]) + 1)]
        cv2.imwrite(os.path.join(depth_dir, stem + ".png"), q)
        params[stem] = {"scale": inv_max * 65536.0 / 65535.0, "offset": 0.0, "valid_from_nonzero": True}
    with open(os.path.join(out_dataset, "sparse", "0", "depth_params.json"), "w") as f:
        json.dump(params, f, indent=2)
    summary = {"images_with_depth": len(inv), "images_in_manifest": len(man["images"]), "inv_max": inv_max,
               "max_abs_invdepth_quantisation_error": max_err, "scene_units_per_meter": s,
               "convention": "camera-axis Z, inverse depth in scene units^-1"}
    with open(os.path.join(out_dataset, "depth_conversion.json"), "w") as f:
        json.dump(dict(summary, manifest=man["path"]), f, indent=2)
    return summary
