"""Import paths for the Fruit3DGS++ tests (repo root, src/, rasterizer build).

Run all of them with:
    PYTHONPATH=.:submodules/diff-gaussian-rasterization \
        ~/miniconda3/envs/gaussian_splatting/bin/python -m unittest discover -s tests/fruit3dgspp -v
"""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
for p in (ROOT, os.path.join(ROOT, "src"), os.path.join(ROOT, "submodules", "diff-gaussian-rasterization")):
    if p not in sys.path:
        sys.path.insert(0, p)
