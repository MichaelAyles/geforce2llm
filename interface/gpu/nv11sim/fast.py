"""ctypes binding of frag.c (the C fragment kernel). Built on first use with the system C compiler into
nv11sim/_build/ (not committed). NV11SIM_ENGINE=numpy disables it (everything then runs in numpy)."""
import ctypes as ct
import os
import subprocess

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, "frag.c")
BUILD = os.path.join(HERE, "_build")
LIB = os.path.join(BUILD, "libnv11frag.so")

P32 = ct.POINTER(ct.c_int32)


class Unit(ct.Structure):
    _fields_ = [(n, ct.c_int32) for n in ("enabled", "kind", "xrgb", "lw", "lh", "wrap_s", "wrap_t", "epoch",
                                          "pepoch", "pad")] + \
               [(n, ct.c_int64) for n in ("base", "pitch", "w", "h", "palette")] + \
               [(n, P32) for n in ("cepoch", "cgen", "pcepoch", "pcgen")]


class Ctx(ct.Structure):
    _fields_ = [("vram", ct.POINTER(ct.c_uint8)), ("byte_gen", P32), ("word_gen", P32), ("vram_size", ct.c_int64)] + \
               [(n, ct.c_int32) for n in ("gen", "drained_tex", "rt_kind", "blend", "atest", "atest_ref", "stages",
                                          "have_prim", "have_sec", "persp")] + \
               [(n, ct.c_int64) for n in ("rt_off", "rt_pitch", "rt_lo", "rt_hi")] + \
               [("bytemask", ct.c_uint32), ("stop", ct.c_uint32), ("rc", ct.c_uint32 * 12),
                ("prim", ct.c_int32 * 4), ("sec", ct.c_int32 * 4), ("u", Unit * 2),
                ("f0", ct.c_double * 8), ("fdx", ct.c_double * 8), ("fdy", ct.c_double * 8)] + \
               [(n, ct.c_double) for n in ("w0", "wdx", "wdy", "ox", "oy")] + \
               [(n, ct.c_int64) for n in ("frags", "written")] + \
               [(n, ct.c_int32) for n in ("raw_hits", "stale_hits", "err", "raw_unit", "stale_unit", "stale_pal")] + \
               [(n, ct.c_int64) for n in ("raw_addr", "stale_addr", "err_addr")]


_lib = None


def lib():
    global _lib
    if _lib is not None:
        return _lib or None
    if os.environ.get("NV11SIM_ENGINE", "c") == "numpy":
        _lib = False
        return None
    try:
        os.makedirs(BUILD, exist_ok=True)
        if not os.path.exists(LIB) or os.path.getmtime(LIB) < os.path.getmtime(SRC):
            tmp = LIB + f".{os.getpid()}.tmp"
            subprocess.run([os.environ.get("CC", "cc"), "-O2", "-shared", "-fPIC", "-ffp-contract=off", "-o", tmp,
                            SRC, "-lm"], check=True, capture_output=True)
            os.replace(tmp, LIB)
        L = ct.CDLL(LIB)
        L.shade.argtypes = [ct.POINTER(Ctx), P32, P32, ct.c_int64]
        L.shade.restype = ct.c_int
        L.cover_tri.argtypes = [ct.POINTER(ct.c_double), ct.c_int32, ct.c_int32, ct.c_int32, ct.c_int32, P32, P32]
        L.cover_tri.restype = ct.c_int64
        _lib = L
    except (OSError, subprocess.CalledProcessError) as e:     # no compiler: numpy only
        print(f"[nv11sim] C kernel unavailable ({e}); using numpy", flush=True)
        _lib = False
    return _lib or None


def use(engine):
    """select the fragment engine for the rest of the process: 'c' or 'numpy'; returns the previous one"""
    global _lib
    prev = "c" if lib() is not None else "numpy"
    if engine == "numpy":
        _lib = False
    else:
        _lib = None
        os.environ.pop("NV11SIM_ENGINE", None)
        if lib() is None:
            raise RuntimeError("C kernel unavailable")
    return prev


def ptr(a, t=ct.c_int32):
    return a.ctypes.data_as(ct.POINTER(t))


def cover_tri(verts, X0, X1, Y0, Y1):
    L = lib()
    n = (X1 - X0) * (Y1 - Y0)
    xs = np.empty(n, np.int32)
    ys = np.empty(n, np.int32)
    v = (ct.c_double * 6)(*verts)
    k = L.cover_tri(v, X0, X1, Y0, Y1, ptr(xs), ptr(ys))
    return xs[:k], ys[:k]
