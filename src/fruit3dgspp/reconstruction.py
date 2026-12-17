"""Frozen full-scene geometry adapter (legacy Fruit3DGS environment).

Loads a trained checkpoint (model folder + COLMAP dataset) through the
existing Scene / GaussianModel code WITHOUT any mask folder, and exposes:
  * the GaussianModel (all parameters with requires_grad False) for rendering;
  * the camera list in a fixed order (sorted by image name);
  * hashes of the cameras and of the Gaussian tensors, used to prove that no
    downstream stage changed geometry, order or cameras.

Stored parameterisation of a Fruit3DGS PLY (scene/gaussian_model.py): xyz
world means; scale as log-scale (physical = exp); rotation as quaternion
(w, x, y, z), normalised on access; opacity as a logit (physical = sigmoid);
colour as SH coefficients (DC + rest, degree 3). Physical values are always
taken from the model's accessors (get_scaling, get_opacity, ...), never
re-activated by hand.
"""

import os
from argparse import ArgumentParser

import numpy as np

from fruit3dgspp.io import camera_hash, sha256_arrays

SH_C0 = 0.28209479177387814  # degree-0 SH basis constant (utils/sh_utils.py)


def _model_args(dataset, model_dir, resolution):
    """ModelParams namespace for loading (defaults + paths; no masks)."""
    from arguments import ModelParams
    parser = ArgumentParser()
    mp = ModelParams(parser)
    args = mp.extract(parser.parse_args(["-s", dataset, "-m", model_dir]))
    args.resolution = resolution
    args.data_device = "cpu"
    args.eval = False
    args.train_test_exp = False
    args.rgb_mask_dir = ""
    args.depths = ""
    return args


def load_frozen_scene(dataset, model_dir, iteration=-1, resolution=-1, sh_degree=3):
    """Load a trained checkpoint for read-only use.

    Args:
        dataset: COLMAP dataset root (images/, sparse/0).
        model_dir: trained model folder (point_cloud/iteration_<it>/point_cloud.ply).
        iteration: checkpoint iteration; -1 = latest.
        resolution: legacy loader resolution flag (-1: original up to 1600 px wide).
        sh_degree: SH degree of the checkpoint.

    Returns:
        (scene, gaussians, cameras) with cameras sorted by image name.
    """
    from scene import Scene, GaussianModel
    args = _model_args(dataset, model_dir, resolution)
    gaussians = GaussianModel(sh_degree)
    scene = Scene(args, gaussians, load_iteration=iteration, shuffle=False, mask_dir=None)
    for t in (gaussians._xyz, gaussians._features_dc, gaussians._features_rest, gaussians._opacity,
              gaussians._scaling, gaussians._rotation):
        t.requires_grad_(False)
    if gaussians.semantic_mask is not None:
        gaussians.semantic_mask.requires_grad_(False)
    return scene, gaussians, scene_cameras(scene)


def scene_cameras(scene):
    """Every camera of a loaded scene (train + test), sorted by image name."""
    return sorted(scene.getTrainCameras() + scene.getTestCameras(), key=lambda c: c.image_name)


def camera_records(cameras):
    """Plain per-camera records (name, R, T, FoV, render size) in list order."""
    return [{"image_name": c.image_name, "R": np.asarray(c.R, dtype=np.float64), "T": np.asarray(c.T, dtype=np.float64),
             "fovx": float(c.FoVx), "fovy": float(c.FoVy), "width": int(c.image_width),
             "height": int(c.image_height)} for c in cameras]


def cameras_hash(cameras):
    """Hash of the ordered camera list (see fruit3dgspp.io.camera_hash)."""
    return camera_hash(camera_records(cameras))


def geometry_hash(gaussians):
    """Hash of every stored Gaussian tensor, in row order.

    Covers means, SH colour, opacity, scale and rotation (the semantic field
    of a legacy checkpoint is excluded: it is not geometry). Changes with any
    value, the Gaussian order or count.
    """
    arrays = [t.detach().cpu().numpy() for t in (gaussians._xyz, gaussians._features_dc, gaussians._features_rest,
                                                  gaussians._opacity, gaussians._scaling, gaussians._rotation)]
    return sha256_arrays(arrays)


def scene_geometry_arrays(gaussians):
    """Physical per-Gaussian quantities as numpy arrays (Gaussian ID = row).

    Returns dict:
        gaussian_ids [N] int64, means [N,3] (world units), scales [N,3]
        (physical std-devs), rotations [N,4] (normalised w,x,y,z), opacity [N]
        (sigmoid), color [N,3] (view-independent RGB from the SH DC term,
        0.5 + C0 * dc, not clipped), covariance [N,3,3].
    """
    import torch
    with torch.no_grad():
        means = gaussians.get_xyz.cpu().numpy().astype(np.float64)
        scales = gaussians.get_scaling.cpu().numpy().astype(np.float64)
        rots = gaussians.get_rotation.cpu().numpy().astype(np.float64)
        opacity = gaussians.get_opacity.cpu().numpy().reshape(-1).astype(np.float64)
        dc = gaussians._features_dc.detach().cpu().numpy().reshape(-1, 3).astype(np.float64)
        # the model's own covariance (R S S^T R^T), stored as its 6 upper entries
        strip = gaussians.get_covariance().cpu().numpy().astype(np.float64)
    color = 0.5 + SH_C0 * dc
    iu = np.array([[0, 1, 2], [1, 3, 4], [2, 4, 5]])
    cov = strip[:, iu]
    return {"gaussian_ids": np.arange(means.shape[0], dtype=np.int64), "means": means, "scales": scales,
            "rotations": rots, "opacity": opacity, "color": color, "covariance": cov}


def checkpoint_ply_path(model_dir, iteration):
    """Path of the checkpoint PLY (iteration -1 = latest)."""
    from utils.system_utils import searchForMaxIteration
    if iteration == -1:
        iteration = searchForMaxIteration(os.path.join(model_dir, "point_cloud"))
    return os.path.join(model_dir, "point_cloud", "iteration_{}".format(iteration), "point_cloud.ply"), iteration
