"""Diagnostics of a lifted field against the 2D features (legacy env).

render_field_agreement re-renders the per-Gaussian field through the same
full-contributor rasterizer and compares, per pixel, the rendered feature
with the token feature of that pixel:
    out(p) = sum_i beta_i(p) f_i,  cos(p) = <out(p), F(p)> / ||out(p)||
evaluated where the token is valid and the accumulated opacity
A(p) = sum_i beta_i(p) >= min_coverage. When the evaluated views are the
views used for lifting this is a HELD-IN consistency measure, not a
generalisation result. As context it also reports the cosine of F(p) with
the image's mean token (a trivial, geometry-free predictor).
"""

import numpy as np


def render_field_agreement(camera, gaussians, pipe, field_features, fmap, channel_chunk=64, min_coverage=0.5):
    """Per-pixel cosine between the rendered lifted field and the 2D tokens.

    Args:
        camera, gaussians, pipe: as fruit3dgspp.features.lifting.lift_view.
        field_features: [N, D] float32 numpy (zero rows for invalid Gaussians).
        fmap: FeatureMap of the camera's image.
        channel_chunk: channels rendered per pass.
        min_coverage: minimum accumulated opacity for a pixel to be evaluated.

    Returns:
        (stats dict, cos_map [H, W] float32 with NaN where not evaluated,
         rendered_projection callable(basis [D, 3], mean [D]) -> [3, H, W] numpy).
    """
    import torch
    from gaussian_renderer import render_feature_field
    from fruit3dgspp.features.grid import pixel_token_index
    H, W = int(camera.image_height), int(camera.image_width)
    tok = pixel_token_index(fmap.grid, H, W).reshape(-1)
    ok_tok = tok >= 0
    ok_tok[ok_tok] &= np.asarray(fmap.valid).reshape(-1)[tok[ok_tok]]
    F_tok = torch.nn.functional.normalize(
        torch.from_numpy(np.asarray(fmap.features, dtype=np.float32).reshape(-1, fmap.features.shape[-1])).cuda(), dim=-1)
    tok_t = torch.from_numpy(np.where(ok_tok, tok, 0)).cuda()
    N, D = field_features.shape
    dot = torch.zeros(H * W, device="cuda")
    nn2 = torch.zeros(H * W, device="cuda")
    with torch.no_grad():
        ones = torch.ones((N, 1), device="cuda")
        A = render_feature_field(camera, gaussians, pipe, ones, detach_geometry=True)["render"][0].reshape(-1)
        for c0 in range(0, D, channel_chunk):
            c1 = min(D, c0 + channel_chunk)
            x = torch.from_numpy(np.ascontiguousarray(field_features[:, c0:c1])).cuda()
            out = render_feature_field(camera, gaussians, pipe, x, detach_geometry=True)["render"].reshape(c1 - c0, -1)
            dot += (out * F_tok[tok_t, c0:c1].t()).sum(0)
            nn2 += (out ** 2).sum(0)
    ok = torch.from_numpy(ok_tok).cuda() & (A >= min_coverage) & (nn2 > 0)
    cos = torch.full((H * W,), float("nan"), device="cuda")
    cos[ok] = dot[ok] / nn2[ok].sqrt()
    mean_tok = torch.nn.functional.normalize(F_tok[torch.from_numpy(np.asarray(fmap.valid).reshape(-1)).cuda()].mean(0), dim=0)
    base = (F_tok[tok_t] @ mean_tok)[ok]
    c = cos[ok]
    stats = {"image_name": camera.image_name, "evaluated_pixels": int(ok.sum().item()),
             "evaluated_fraction": float(ok.float().mean().item()),
             "mean_cos": float(c.mean().item()) if c.numel() else None,
             "median_cos": float(c.median().item()) if c.numel() else None,
             "baseline_mean_token_cos": float(base.mean().item()) if base.numel() else None,
             "mean_coverage": float(A.mean().item())}

    def rendered_projection(basis, mean):
        """Render (f_i - mean) @ basis per Gaussian -> [3, H, W] (visualisation)."""
        proj = (field_features - mean[None]) @ basis
        proj[~np.any(field_features != 0, axis=1)] = 0.0
        with torch.no_grad():
            out = render_feature_field(camera, gaussians, pipe, torch.from_numpy(proj.astype(np.float32)).cuda(),
                                       detach_geometry=True)["render"]
        return out.cpu().numpy(), A.reshape(H, W).cpu().numpy()

    return stats, cos.reshape(H, W).cpu().numpy(), rendered_projection
