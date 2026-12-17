"""Fruit3DGS++: mask-free, language-guided 3D semantic and instance reasoning.

Opt-in extension of Fruit3DGS (see notes/fruit3dgspp_implementation_status.md).
Dense foundation-model features are lifted onto a FROZEN full-scene Gaussian
reconstruction, queried with text, refined on a 3D graph and grouped into
instances. No 2D semantic or instance mask is read by any stage.

The package runs in two Python environments:
  * feature extraction (fruit3dgspp.features.encoders / extract) needs a
    modern PyTorch with the official DINOv3 code;
  * everything else (geometry, lifting, query, graph reasoning, export) runs
    in the legacy Fruit3DGS environment (Python 3.7, custom rasterizer).
They exchange data only through the versioned on-disk format of
fruit3dgspp.io, so modules shared by both are Python 3.7 compatible and
import no heavy dependency at module level.
"""

SCHEMA_VERSION = "fruit3dgspp/1"
