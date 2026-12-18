"""Small native helpers built on first use (gcc -> shared library -> ctypes).

maxflow(...) solves an exact s-t maximum flow / minimum cut with Dinic's
algorithm (maxflow.c). The library is compiled once per source version into
$FRUIT3DGSPP_NATIVE_CACHE (default ~/.cache/fruit3dgspp/native) and loaded with
ctypes; no Python build step is required. When no C compiler is available the
pure-scipy fallback (scipy.sparse.csgraph.maximum_flow on integer-quantised
capacities) is used and reported: it is exact up to the quantisation but can be
orders of magnitude slower (scipy 1.7 has only Edmonds-Karp).
"""

import ctypes
import hashlib
import os
import subprocess

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
_LIB = None
_BACKEND = None


def _cache_dir():
    return os.environ.get("FRUIT3DGSPP_NATIVE_CACHE",
                          os.path.join(os.path.expanduser("~"), ".cache", "fruit3dgspp", "native"))


def _load():
    """The compiled maxflow library (built if needed), or None without a compiler."""
    global _LIB, _BACKEND
    if _BACKEND is not None:
        return _LIB
    src = os.path.join(_HERE, "maxflow.c")
    with open(src, "rb") as f:
        tag = hashlib.sha1(f.read()).hexdigest()[:12]
    so = os.path.join(_cache_dir(), "maxflow_{}.so".format(tag))
    if not os.path.exists(so):
        os.makedirs(_cache_dir(), exist_ok=True)
        tmp = so + ".{}.tmp".format(os.getpid())
        try:
            subprocess.check_call(["gcc", "-O2", "-shared", "-fPIC", "-o", tmp, src],
                                  stdout=subprocess.DEVNULL, stderr=subprocess.STDOUT)
            os.replace(tmp, so)
        except (OSError, subprocess.CalledProcessError):
            _BACKEND = "scipy_quantized"
            return None
    lib = ctypes.CDLL(so)
    dp, ip = ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_int)
    lib.fruit3dgspp_maxflow.argtypes = [ctypes.c_int, ctypes.c_int, ip, ip, dp, dp, ctypes.c_int, ctypes.c_int,
                                        ctypes.c_double, dp, ctypes.POINTER(ctypes.c_ubyte)]
    lib.fruit3dgspp_maxflow.restype = ctypes.c_int
    _LIB, _BACKEND = lib, "native_dinic"
    return lib


def maxflow_backend():
    """'native_dinic' or 'scipy_quantized' (after trying to build the library)."""
    _load()
    return _BACKEND


def maxflow(n, u, v, cap_uv, cap_vu, s, t, eps=None, force_scipy=False):
    """Exact maximum s-t flow and the minimum cut's source side.

    Args:
        n: number of nodes (s and t included).
        u, v: [m] int arc-pair endpoints.
        cap_uv, cap_vu: [m] float >= 0 capacities u -> v and v -> u.
        s, t: source and sink node ids.
        eps: residual below which an arc counts as saturated (default
            1e-12 x the largest capacity).
        force_scipy: use the scipy fallback (tests compare both).

    Returns:
        (flow value float, source_side [n] bool, backend name).
    """
    u = np.ascontiguousarray(u, dtype=np.int32)
    v = np.ascontiguousarray(v, dtype=np.int32)
    cuv = np.ascontiguousarray(cap_uv, dtype=np.float64)
    cvu = np.ascontiguousarray(cap_vu, dtype=np.float64)
    if (cuv < 0).any() or (cvu < 0).any() or not (np.isfinite(cuv).all() and np.isfinite(cvu).all()):
        raise ValueError("capacities must be finite and >= 0")
    if eps is None:
        top = max(float(cuv.max(initial=0.0)), float(cvu.max(initial=0.0)), 1e-300)
        eps = 1e-12 * top
    lib = None if force_scipy else _load()
    if lib is None:
        return _scipy_maxflow(n, u, v, cuv, cvu, s, t)
    side = np.zeros(n, dtype=np.uint8)
    val = ctypes.c_double(0.0)
    dp, ip = ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_int)
    rc = lib.fruit3dgspp_maxflow(int(n), int(len(u)), u.ctypes.data_as(ip), v.ctypes.data_as(ip),
                                 cuv.ctypes.data_as(dp), cvu.ctypes.data_as(dp), int(s), int(t), float(eps),
                                 ctypes.byref(val), side.ctypes.data_as(ctypes.POINTER(ctypes.c_ubyte)))
    if rc != 0:
        raise MemoryError("native maxflow could not allocate its graph")
    return float(val.value), side.astype(bool), "native_dinic"


def _scipy_maxflow(n, u, v, cuv, cvu, s, t, levels=2 ** 30):
    """Fallback: scipy maximum_flow on capacities quantised to integers.

    The capacities are scaled so that their total stays below `levels` (int32
    safe) and rounded; the cut is exact for the quantised problem.
    """
    import scipy.sparse as sp
    from scipy.sparse.csgraph import maximum_flow
    total = float(cuv.sum() + cvu.sum())
    scale = levels / max(total, 1e-300)
    rows = np.concatenate([u, v])
    cols = np.concatenate([v, u])
    data = np.round(np.concatenate([cuv, cvu]) * scale).astype(np.int64)
    keep = (data > 0) & (rows != cols)
    G = sp.coo_matrix((data[keep], (rows[keep], cols[keep])), shape=(n, n)).tocsr()
    G.sum_duplicates()
    G = sp.csr_matrix((G.data.astype(np.int32), G.indices, G.indptr), shape=(n, n))
    r = maximum_flow(G, int(s), int(t))
    F = getattr(r, "flow", None)
    if F is None:
        F = r.residual
    R = (G - F).tocsr()
    R.data[R.data < 0] = 0
    R.eliminate_zeros()
    from scipy.sparse.csgraph import breadth_first_order
    reach = breadth_first_order(R, int(s), directed=True, return_predecessors=False)
    side = np.zeros(n, dtype=bool)
    side[reach] = True
    return float(r.flow_value) / scale, side, "scipy_quantized"
