"""Typed records exchanged between the Fruit3DGS++ stages.

Conventions used everywhere:
  * Gaussian IDs are row indices 0..N-1 of the frozen checkpoint PLY; the
    order is pinned by the geometry hash (fruit3dgspp.io.geometry_hash).
  * Image coordinates are pixels with the pixel-centre convention: pixel
    (row v, column u) covers [u, u+1) x [v, v+1) and has centre (u+0.5, v+0.5).
  * Feature vectors used for lifting and querying are L2-normalised per patch.
  * "Invalid" is never encoded as a zero feature: every field carries an
    explicit validity mask.
"""

from dataclasses import dataclass, field
from typing import Dict, List, Optional

import numpy as np


class BlockedError(RuntimeError):
    """A stage cannot run because a required external resource is missing
    (weights, environment, data). The message says what is missing; callers
    report the stage as BLOCKED, never as passed."""


@dataclass
class GridTransform:
    """Mapping between an original image and its feature-token grid.

    The encoder input is the original image (orig_h x orig_w) resized by
    (scale_y, scale_x) to (resized_h, resized_w) and then padded by
    (pad_top, pad_left) / (pad_bottom, pad_right) pixels to the token grid
    (grid_h * patch, grid_w * patch). Token (r, c) covers input pixels
    [c*patch, (c+1)*patch) x [r*patch, (r+1)*patch).

    A token is valid when its footprint centre lies inside the resized image
    (not in padding).
    """
    orig_h: int
    orig_w: int
    resized_h: int
    resized_w: int
    scale_y: float
    scale_x: float
    pad_top: int
    pad_left: int
    pad_bottom: int
    pad_right: int
    patch: int
    grid_h: int
    grid_w: int

    def to_dict(self):
        """JSON-serialisable dict."""
        return dict(self.__dict__)

    @staticmethod
    def from_dict(d):
        """Inverse of to_dict."""
        return GridTransform(**{k: d[k] for k in GridTransform.__dataclass_fields__})


@dataclass
class FeatureMap:
    """Dense features of one image.

    features: [grid_h, grid_w, D] float array (L2-normalised per token).
    valid:    [grid_h, grid_w] bool, False for tokens on padding.
    space_id: identity of the feature space (encoder + head + layer + norm);
              two maps are comparable only when their space_id is equal.
    """
    image_name: str
    features: np.ndarray
    valid: np.ndarray
    grid: GridTransform
    space_id: str
    encoder: Dict[str, str] = field(default_factory=dict)


@dataclass
class TextEmbeddings:
    """Normalised text embeddings in an aligned feature space.

    vectors: [C, D], one row per category (prompt ensembles already averaged).
    """
    labels: List[str]
    vectors: np.ndarray
    space_id: str
    prompts: Dict[str, List[str]] = field(default_factory=dict)


@dataclass
class GaussianFeatureField:
    """Per-Gaussian lifted features for one feature space.

    features:     [N, D] float32, normalised weighted mean (zero rows where invalid).
    support:      [N] float32, Z_i = sum of compositing weights over valid samples
                  (pixel units).
    n_views:      [N] int32, number of views with per-view support > min_view_support.
    dispersion:   [N] float32, 1 - ||S_i|| / Z_i in [0, 1] (weighted spread of
                  the unit features; a disagreement cue, not an uncertainty).
    valid:        [N] bool.
    view_balanced:[N, D] optional, normalised mean of per-view normalised means.
    best_view:    [N] optional, index (in meta["camera_order"]) of the view with
                  the largest support Z_k; -1 for unobserved Gaussians.
    """
    features: np.ndarray
    support: np.ndarray
    n_views: np.ndarray
    dispersion: np.ndarray
    valid: np.ndarray
    space_id: str
    geometry_hash: str
    camera_hash: str
    view_balanced: Optional[np.ndarray] = None
    meta: Dict = field(default_factory=dict)
    best_view: Optional[np.ndarray] = None   # [N] int32 camera index with the largest support (-1 none)


@dataclass
class CameraObservation:
    """One registered view as used by the mask-free stages.

    K:            [3, 3] pinhole intrinsics at the RENDER resolution (pixels,
                  pixel-centre convention: principal point in continuous coords).
    world_to_cam: [4, 4] rigid transform x_cam = world_to_cam @ x_world
                  (COLMAP convention: +z forward, +y down, +x right).
    render_hw:    (H, W) render size; rgb_to_render: (scale_y, scale_x) from the
                  original image pixels to render pixels.
    depth:        optional [H, W] metric camera-axis Z depth in scene units at the
                  render resolution; depth_valid [H, W] bool. None when no depth
                  is registered for the view (never zeros standing for "unknown").
    """
    image_name: str
    rgb_path: str
    K: np.ndarray
    world_to_cam: np.ndarray
    render_hw: tuple
    rgb_to_render: tuple
    depth: Optional[np.ndarray] = None
    depth_valid: Optional[np.ndarray] = None
    depth_meta: Dict = field(default_factory=dict)


@dataclass
class PCAModel:
    """Centred PCA of a feature space (C3).

    mean [D], basis [D, d] with orthonormal columns; a latent is
    z = (f - mean) @ basis and decodes to mean + basis @ z.
    provenance: which Gaussians / how many / seed were used for the fit.
    """
    space_id: str
    mean: np.ndarray
    basis: np.ndarray
    explained_variance_ratio: np.ndarray
    provenance: Dict = field(default_factory=dict)


@dataclass
class InstanceResult:
    """Output of an instance method on the candidate Gaussians.

    labels:     [N] int64, -1 = unassigned / noise / not a candidate.
    provenance: [N] int8, how each label was obtained (see
                fruit3dgspp.reasoning.instance PROVENANCE_* constants).
    ambiguous:  set of instance ids whose extent may contain several fruits
                (no reliable separating evidence was found).
    info:       method diagnostics (merge / cut / growth decisions, statuses).
    """
    labels: np.ndarray
    provenance: np.ndarray
    ambiguous: List[int] = field(default_factory=list)
    info: Dict = field(default_factory=dict)
