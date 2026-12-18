# MIT License -- Copyright (c) 2026 Hyunjoon Park, Donghyeon Cho
# Extracted from https://github.com/hjpark83/Consistent-Scene-Understanding-in-3DGS-via-MCM
# at commit 4725f5eab6964a089b6559584e33ea8e6379988a; see LICENSE and SOURCE.md in this folder
# for the full notice and the per-function source mapping / changes.
"""MCM region primitives: LoG edges, dilation, bounding boxes, merge evidence and the legacy merge rule."""

import numpy as np

try:
    import cv2
except ImportError:  # pragma: no cover - cv2 may be absent in minimal setups
    cv2 = None


class LoGEdgeDetector(object):
    """Laplacian-of-Gaussian edge magnitude, min-max normalised to [0, 1] (upstream edge_utils.LoGEdgeDetector)."""

    def __init__(self, sigma=2.0, laplacian_ksize=3, normalize=True):
        self.sigma = float(sigma)
        self.laplacian_ksize = int(laplacian_ksize)
        self.normalize = bool(normalize)

    def compute(self, image):
        """[H, W(, 3)] image (uint8 or float) -> [H, W] float32 edge map."""
        gray = self._to_grayscale(image).astype(np.float32)
        if cv2 is not None:
            blurred = cv2.GaussianBlur(gray, (0, 0), sigmaX=self.sigma, sigmaY=self.sigma)
            log = cv2.Laplacian(blurred, cv2.CV_32F, ksize=self.laplacian_ksize)
        else:
            from scipy.ndimage import gaussian_filter, laplace
            blurred = gaussian_filter(gray, sigma=self.sigma)
            log = laplace(blurred)
        magnitude = np.abs(log)
        if not self.normalize:
            return magnitude
        lo, hi = magnitude.min(), magnitude.max()
        if hi - lo < 1e-6:
            return np.zeros_like(magnitude)
        return (magnitude - lo) / (hi - lo)

    @staticmethod
    def _to_grayscale(image):
        if image.ndim == 2:
            return image
        if image.shape[2] == 1:
            return image[..., 0]
        if cv2 is not None:
            return cv2.cvtColor(np.ascontiguousarray(image), cv2.COLOR_RGB2GRAY)
        weights = np.array([0.299, 0.587, 0.114], dtype=np.float32)
        return (image[..., :3] * weights).sum(axis=-1)


def binary_dilation(mask, iterations=1):
    """Dilation by a 3x3 square, `iterations` times, pixels outside the array = False."""
    mask = np.asarray(mask, dtype=bool)
    if iterations <= 0:
        return mask.copy()
    if cv2 is not None:
        return cv2.dilate(mask.astype(np.uint8), np.ones((3, 3), np.uint8), iterations=int(iterations),
                          borderType=cv2.BORDER_CONSTANT, borderValue=0).astype(bool)
    result = mask.copy()
    h, w = mask.shape
    for _ in range(iterations):
        padded = np.pad(result, 1, mode="constant", constant_values=False)
        nxt = np.zeros_like(result)
        for dy in range(3):
            for dx in range(3):
                nxt |= padded[dy:dy + h, dx:dx + w]
        result = nxt
    return result


def compute_bbox(mask):
    """(x_min, y_min, x_max, y_max) inclusive of a boolean mask, (0, 0, 0, 0) when empty."""
    ys, xs = np.where(mask)
    if len(xs) == 0:
        return 0, 0, 0, 0
    return int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())


def bbox_gap(bbox_a, bbox_b):
    """Chebyshev gap in pixels between two inclusive boxes (0 when they overlap or touch)."""
    ax0, ay0, ax1, ay1 = bbox_a
    bx0, by0, bx1, by1 = bbox_b
    x_gap = max(0, max(bx0 - ax1, ax0 - bx1))
    y_gap = max(0, max(by0 - ay1, ay0 - by1))
    return int(max(x_gap, y_gap))


def bboxes_overlap(bbox_a, bbox_b):
    """True when two inclusive boxes intersect."""
    ax0, ay0, ax1, ay1 = bbox_a
    bx0, by0, bx1, by1 = bbox_b
    return not (ax1 < bx0 or bx1 < ax0 or ay1 < by0 or by1 < ay0)


class MergeEvidence(object):
    """Pairwise merge cues of two regions (upstream MergeEvidence without the language fields)."""

    FIELDS = ("feature_similarity", "edge_strength", "contact_ratio", "bbox_gap", "area_balance",
              "depth_difference", "depth_boundary_strength", "depth_available", "depth_boundary_available")

    def __init__(self, feature_similarity, edge_strength, contact_ratio, bbox_gap, area_balance,
                 depth_difference=0.0, depth_boundary_strength=0.0, depth_available=False,
                 depth_boundary_available=False):
        self.feature_similarity = float(feature_similarity)
        self.edge_strength = float(edge_strength)
        self.contact_ratio = float(contact_ratio)
        self.bbox_gap = float(bbox_gap)
        self.area_balance = float(area_balance)
        self.depth_difference = float(depth_difference)
        self.depth_boundary_strength = float(depth_boundary_strength)
        self.depth_available = bool(depth_available)
        self.depth_boundary_available = bool(depth_boundary_available)

    def to_dict(self):
        return {k: getattr(self, k) for k in self.FIELDS}


def depth_score_from_difference(depth_diff, depth_diff_threshold):
    """exp(-|dd| / (threshold / 2)): upstream depth compatibility score in (0, 1]."""
    if depth_diff_threshold is None:
        return 0.0
    sigma = max(float(depth_diff_threshold) / 2.0, 1e-6)
    return float(np.exp(-float(depth_diff) / sigma))


def legacy_should_merge(ev, feature_sim_threshold, feature_margin, edge_strength_threshold, edge_weight,
                        feature_weight, depth_diff_threshold, depth_weight, depth_boundary_threshold,
                        depth_boundary_weight):
    """(merge?, score) of upstream HierarchicalMaskMerger._legacy_should_merge (the upstream default rule).

    Hard gates: feature cosine >= threshold - margin, boundary edge <= threshold * (1 + margin), and (with
    depth) depth difference < threshold. Score = edge term + feature term + depth term - depth-boundary
    excess; a pair merges only with a positive score.
    """
    if ev.feature_similarity < feature_sim_threshold - feature_margin:
        return False, float("-inf")
    if ev.edge_strength > edge_strength_threshold * (1.0 + feature_margin):
        return False, float("-inf")
    score = edge_weight * (edge_strength_threshold - ev.edge_strength)
    score += feature_weight * (ev.feature_similarity - feature_sim_threshold)
    if ev.depth_available and depth_diff_threshold is not None:
        if ev.depth_difference >= float(depth_diff_threshold):
            return False, float("-inf")
        score += depth_weight * depth_score_from_difference(ev.depth_difference, depth_diff_threshold)
        if ev.depth_boundary_available and depth_boundary_weight > 0.0:
            if depth_boundary_threshold is not None:
                excess = max(0.0, ev.depth_boundary_strength - depth_boundary_threshold)
            else:
                excess = ev.depth_boundary_strength
            score -= depth_boundary_weight * excess
    return score > 0.0, float(score)


def depth_gradients(depth_map, sigma=1.0):
    """Min-max normalised depth-gradient magnitude (upstream _compute_depth_gradients); NaN input stays NaN.

    Unreliable (NaN) pixels are filled with the median of the reliable ones before smoothing so they do
    not spread NaN through the blur; their output, and that of reliable pixels whose blur + Sobel support
    reaches an unreliable one (the fill would fake a step there), is NaN (no evidence). The normalisation
    uses the remaining pixels only.
    """
    d = np.asarray(depth_map, dtype=np.float64)
    ok = np.isfinite(d)
    if not ok.any():
        return np.full(d.shape, np.nan, np.float32)
    support = int(np.ceil(3.0 * max(sigma, 0.0))) + 1          # blur radius + Sobel half-width
    inner = ~binary_dilation(~ok, support)
    if not inner.any():
        return np.full(d.shape, np.nan, np.float32)
    filled = np.where(ok, d, np.median(d[ok]))
    if cv2 is not None:
        sm = cv2.GaussianBlur(filled, (0, 0), sigma) if sigma > 0 else filled
        gx = cv2.Sobel(sm, cv2.CV_64F, 1, 0, ksize=3)
        gy = cv2.Sobel(sm, cv2.CV_64F, 0, 1, ksize=3)
    else:
        gy, gx = np.gradient(filled)
    mag = np.sqrt(gx ** 2 + gy ** 2)
    lo, hi = mag[inner].min(), mag[inner].max()
    if hi - lo < 1e-8:
        out = np.zeros(d.shape, np.float32)
    else:
        out = ((mag - lo) / (hi - lo)).astype(np.float32)
    out[~inner] = np.nan
    return out
