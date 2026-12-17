"""Frozen foundation encoders (modern PyTorch environment only).

Backends, built from the official DINOv3 code (github.com/facebookresearch/
dinov3, local clone given by features.dinov3_repo) with weights loaded from
explicit local files only (no download):

  * visual  "dinov3":   ViT-L/16 LVD-1689M backbone, last layer, LayerNorm'd
                        patch tokens (class and 4 register tokens dropped), D=1024.
  * language "dino_txt": dino.txt (dinov3_vitl16_dinotxt_tet1280d20h24l): dense
                        patch tokens + matching text encoder. Text embeddings
                        keep the second (patch-aligned) half of the 2048-d
                        output, as in the official segmentation notebook.
                        BLOCKED (BlockedError) when its weights are absent.

All modules are put in eval() mode and run under torch.inference_mode().
"""

import os
import sys

import numpy as np

from fruit3dgspp.contracts import BlockedError, FeatureMap
from fruit3dgspp.features.grid import make_grid_transform, token_validity

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
VISUAL_SPACE_ID = "dinov3_vitl16_lvd1689m.last_norm.patch.l2"


def language_space_id(patch_source, scale=1):
    """Feature-space id of the dino.txt dense field for a patch source and scale.

    "head": the dino.txt vision-head patch tokens (second output of
    visual_model.get_class_and_patch_tokens), a space of its own.
    "backbone": the third output, which the official zero-shot segmentation
    notebook compares with text. It is the frozen DINOv3 backbone's
    get_intermediate_layers(n=1, norm=True) patch tokens with the backbone
    loaded from features.visual_weights, i.e. exactly what
    extract_visual_features writes, so it IS the visual space: text vectors
    are compared with the raw DINOv3 field and nothing is extracted or lifted
    twice (identity measured on real images: per-token cosine 1.00000).
    """
    if patch_source == "backbone":
        return scale_space_id(VISUAL_SPACE_ID, scale)
    return scale_space_id("dinotxt_vitl16_tet1280d20h24l.{}_patch.text_second_half.l2".format(patch_source), scale)


def scale_space_id(base, scale):
    """Space id of `base` at an extraction scale: global (1) keeps `base`,
    s > 1 appends ".local<s>"."""
    if int(scale) < 1:
        raise ValueError("scale must be >= 1, got {}".format(scale))
    return base if int(scale) == 1 else "{}.local{}".format(base, int(scale))


def space_scale(space_id):
    """(base space id, scale) of a space id produced by scale_space_id."""
    import re
    m = re.match(r"^(.*)\.local(\d+)$", space_id)
    return (m.group(1), int(m.group(2))) if m else (space_id, 1)


def _import_dinov3(repo):
    if not repo or not os.path.isdir(os.path.join(repo, "dinov3")):
        raise BlockedError("features.dinov3_repo must point to a clone of facebookresearch/dinov3, got {!r}".format(repo))
    if repo not in sys.path:
        sys.path.insert(0, repo)


def _require_file(path, what):
    if not path or not os.path.isfile(path):
        raise BlockedError("{} not available: {!r} is not a file".format(what, path))


def load_visual_encoder(cfg):
    """DINOv3 ViT-L/16 backbone with weights from features.visual_weights.

    Returns:
        (model on cfg device in eval mode, identity dict).
    """
    import torch
    f = cfg["features"]
    _import_dinov3(f["dinov3_repo"])
    _require_file(f["visual_weights"], "DINOv3 backbone weights (features.visual_weights)")
    from dinov3.hub.backbones import dinov3_vitl16
    model = dinov3_vitl16(pretrained=False)
    state = torch.load(f["visual_weights"], map_location="cpu")
    model.load_state_dict(state, strict=True)
    model.eval().to(f["device"])
    for p in model.parameters():
        p.requires_grad_(False)
    return model, {"backend": "dinov3", "arch": "dinov3_vitl16", "weights": os.path.abspath(f["visual_weights"]),
                   "patch": str(model.patch_size), "dim": str(model.embed_dim)}


def load_language_model(cfg):
    """dino.txt model + tokenizer from local files.

    Raises:
        BlockedError when the dino.txt head/text weights or the BPE vocabulary
        are not available locally.
    """
    import torch
    f = cfg["features"]
    _import_dinov3(f["dinov3_repo"])
    _require_file(f["language_weights"], "dino.txt vision-head + text-encoder weights (features.language_weights)")
    _require_file(f["bpe_vocab"], "dino.txt BPE vocabulary (features.bpe_vocab)")
    _require_file(f["visual_weights"], "DINOv3 backbone weights (features.visual_weights)")
    from dinov3.hub.dinotxt import dinov3_vitl16_dinotxt_tet1280d20h24l
    model, tokenizer = dinov3_vitl16_dinotxt_tet1280d20h24l(pretrained=False, bpe_path_or_url=f["bpe_vocab"])
    model.visual_model.backbone.load_state_dict(torch.load(f["visual_weights"], map_location="cpu"), strict=True)
    head_text = torch.load(f["language_weights"], map_location="cpu")
    res = model.load_state_dict(head_text, strict=False)
    # the official loader uses strict=False because the file holds everything
    # except the backbone; anything else missing means a wrong file
    bad_missing = [k for k in res.missing_keys if not k.startswith("visual_model.backbone.")]
    if bad_missing or res.unexpected_keys:
        raise ValueError("dino.txt weights do not match the model: missing {} unexpected {}".format(
            bad_missing[:5], list(res.unexpected_keys)[:5]))
    model.eval().to(f["device"])
    for p in model.parameters():
        p.requires_grad_(False)
    ident = {"backend": "dino_txt", "arch": "dinov3_vitl16_dinotxt_tet1280d20h24l",
             "weights": os.path.abspath(f["language_weights"]), "backbone_weights": os.path.abspath(f["visual_weights"]),
             "patch_source": f["language_patch_source"]}
    return model, tokenizer, ident


def preprocess(image_rgb, grid, device):
    """uint8 [H, W, 3] image -> normalised [1, 3, Hin, Win] encoder input.

    Resize with bicubic interpolation (antialiased when shrinking), ImageNet
    normalisation, zero padding (= the mean colour after normalisation) on
    the bottom/right as given by `grid`.
    """
    import torch
    import torch.nn.functional as F
    x = torch.from_numpy(np.ascontiguousarray(image_rgb)).to(device).permute(2, 0, 1).float()[None] / 255.0
    if (grid.resized_h, grid.resized_w) != (grid.orig_h, grid.orig_w):
        shrink = grid.resized_h < grid.orig_h or grid.resized_w < grid.orig_w
        x = F.interpolate(x, size=(grid.resized_h, grid.resized_w), mode="bicubic",
                          align_corners=False, antialias=shrink)
    mean = torch.tensor(IMAGENET_MEAN, device=device)[None, :, None, None]
    std = torch.tensor(IMAGENET_STD, device=device)[None, :, None, None]
    x = (x - mean) / std
    if grid.pad_bottom or grid.pad_right or grid.pad_top or grid.pad_left:
        x = F.pad(x, (grid.pad_left, grid.pad_right, grid.pad_top, grid.pad_bottom), value=0.0)
    return x


def _to_feature_map(tokens_hwd, grid, image_name, space_id, ident):
    """[gh, gw, D] tokens (torch or numpy) -> L2-normalised FeatureMap (float32 numpy)."""
    t = np.asarray(tokens_hwd.float().cpu().numpy() if hasattr(tokens_hwd, "cpu") else tokens_hwd, dtype=np.float32)
    t = t / np.maximum(np.linalg.norm(t, axis=-1, keepdims=True), 1e-12)
    if tuple(t.shape[:2]) != (grid.grid_h, grid.grid_w):
        raise ValueError("encoder returned a {} grid, expected {}x{}".format(tuple(t.shape[:2]), grid.grid_h, grid.grid_w))
    return FeatureMap(image_name=image_name, features=t, valid=token_validity(grid),
                      grid=grid, space_id=space_id, encoder=ident)


def make_input_grid(image_hw, patch, cfg, scale=1):
    """Encoder-input grid of an image at an extraction scale.

    scale 1 = the global full-frame input (long side features.long_side, or
    the original size when 0); scale s samples the image s times more densely
    (long side s * global long side), so one token step covers 1/s of the
    global token step in original-image pixels.
    """
    f = cfg["features"]
    h, w = image_hw
    long_side = f["long_side"]
    if int(scale) > 1:
        base = long_side if long_side > 0 else max(h, w)
        long_side = int(round(base * float(scale)))
    return make_grid_transform(h, w, patch, long_side=long_side, fit=f["fit"])


def dense_tokens(encode_fn, image_rgb, patch, cfg, scale=1):
    """Dense token maps of one image at one scale (full frame at 1, tiled above).

    Args:
        encode_fn: callable(x [1, 3, h, w] normalised input) -> list of
            [h/patch, w/patch, D_k] float32 numpy maps.
        image_rgb: uint8 [H, W, 3].
        scale: extraction scale (features.scales entry).

    Returns:
        (grid, list of [grid_h, grid_w, D_k] maps, tiling info or None).
        The info records the token step in original-image pixels.
    """
    from fruit3dgspp.features.tiling import encode_tiled
    grid = make_input_grid(image_rgb.shape[:2], patch, cfg, scale)
    x = preprocess(image_rgb, grid, cfg["features"]["device"])
    step = [grid.orig_h / float(grid.grid_h), grid.orig_w / float(grid.grid_w)]
    if int(scale) > 1:
        f = cfg["features"]
        maps, info = encode_tiled(encode_fn, x, patch, grid.grid_h, grid.grid_w, int(f["tile_tokens"]),
                                  int(f["tile_overlap_tokens"]))
        info.update(scale=int(scale), token_step_original_px=step)
        return grid, maps, info
    return grid, encode_fn(x), {"scale": 1, "tiles": 1, "token_step_original_px": step}


def extract_visual_features(model, ident, image_rgb, image_name, cfg, scale=1):
    """Dense raw DINOv3 features of one image at one scale (FeatureMap, D = 1024).

    Uses the last layer's LayerNorm'd patch tokens; class and register tokens
    are never part of the spatial map. Tiled for scale > 1.
    """
    import torch

    def enc(x):
        with torch.inference_mode():
            out = model.get_intermediate_layers(x, n=1, reshape=True, norm=True)[0]  # [1, D, gh, gw]
        return [out[0].permute(1, 2, 0).float().cpu().numpy()]

    grid, maps, tiling = dense_tokens(enc, image_rgb, int(ident["patch"]), cfg, scale)
    return _to_feature_map(maps[0], grid, image_name, scale_space_id(VISUAL_SPACE_ID, scale),
                           dict(ident, tiling=tiling))


def extract_language_features(model, ident, image_rgb, image_name, cfg, scale=1):
    """Dense dino.txt features of one image (FeatureMap in the aligned space).

    Returns (aligned FeatureMap, raw-backbone FeatureMap): one forward pass
    gives both, the second equals extract_visual_features' space. With
    language_patch_source "backbone" both carry the visual space id (callers
    write one of them).
    """
    import torch
    patch = model.visual_model.backbone.patch_size
    src = cfg["features"]["language_patch_source"]

    def enc(x):
        gh, gw = x.shape[2] // patch, x.shape[3] // patch
        with torch.inference_mode():
            _, head_patches, backbone_patches = model.visual_model.get_class_and_patch_tokens(x)
        aligned = head_patches if src == "head" else backbone_patches
        return [aligned[0].reshape(gh, gw, -1).float().cpu().numpy(),
                backbone_patches[0].reshape(gh, gw, -1).float().cpu().numpy()]

    grid, maps, tiling = dense_tokens(enc, image_rgb, patch, cfg, scale)
    ident = dict(ident, tiling=tiling)
    aligned_map = _to_feature_map(maps[0], grid, image_name, language_space_id(src, scale), ident)
    raw_map = _to_feature_map(maps[1], grid, image_name, scale_space_id(VISUAL_SPACE_ID, scale),
                              dict(ident, backend="dinov3_via_dino_txt"))
    return aligned_map, raw_map


def encode_text(model, tokenizer, ident, labels, templates, cfg):
    """Normalised text embeddings, one per label, in the dino.txt aligned space.

    For each label, every template is filled, encoded, the patch-aligned
    second half of the 2048-d output kept, L2-normalised, averaged over
    templates and normalised again (official segmentation notebook).

    Returns:
        TextEmbeddings with vectors [len(labels), 1024].
    """
    import torch
    import torch.nn.functional as F
    from fruit3dgspp.contracts import TextEmbeddings
    vecs, prompts = [], {}
    for label in labels:
        texts = [t.format(label) for t in templates]
        prompts[label] = texts
        tokens = tokenizer.tokenize(texts).to(cfg["features"]["device"])
        with torch.inference_mode():
            feats = model.encode_text(tokens)
        feats = F.normalize(feats[:, feats.shape[1] // 2:].float(), dim=-1)
        vecs.append(F.normalize(feats.mean(dim=0), dim=-1).cpu().numpy())
    return TextEmbeddings(labels=list(labels), vectors=np.stack(vecs),
                          space_id=language_space_id(cfg["features"]["language_patch_source"]), prompts=prompts)
