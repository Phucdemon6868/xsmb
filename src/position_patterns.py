"""ctypes wrapper around cau.c"""
import ctypes, os, shutil, subprocess
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
P = 107
R = P * P
# the last two digits of each of the 27 results
_w = [5] * 10 + [4] * 10 + [3] * 3 + [2] * 4
TENS = np.cumsum(_w) - 2


# cau.c assumes 64-bit long (not true on Windows) and needs gcc
USE_C = os.name != "nt" and shutil.which("gcc") is not None


def _lib():
    so = HERE / "libcau.so"
    if not so.exists() or so.stat().st_mtime < (HERE / "cau.c").stat().st_mtime:
        subprocess.check_call(["gcc", "-O3", "-march=native", "-shared", "-fPIC", str(HERE / "cau.c"), "-o", str(so)])
    return ctypes.CDLL(str(so))


def _p(a):
    return None if a is None else a.ctypes.data_as(ctypes.c_void_p)


def scan(digits, occ, lag, a, b):
    d = np.ascontiguousarray(digits, np.int8)
    o = np.ascontiguousarray(occ, np.uint8)
    hits = np.zeros(R, np.int32)
    if USE_C:
        _lib().scan(_p(d), _p(o), lag, a, b, _p(hits))
    else:
        import cau_numba
        cau_numba.scan(d, o, lag, a, b, hits)
    return hits


def follow(digits, occ, a, b, want_features=False):
    d = np.ascontiguousarray(digits, np.int8)
    o = np.ascontiguousarray(occ, np.uint8)
    T = len(d)
    out = np.zeros(3, np.int64)
    feat = np.zeros((T + 1, 100, 3), np.float32) if want_features else None
    streak, h30 = np.zeros(R, np.int32), np.zeros(R, np.int32)
    if USE_C:
        _lib().follow(_p(d), _p(o), T, a, b, _p(out), _p(feat), _p(streak), _p(h30))
    else:
        import cau_numba
        cau_numba.follow(d, o, T, a, b, out,
                         np.zeros((0, 100, 3), np.float32) if feat is None else feat, streak, h30)
    return out, feat, streak, h30


def simulate(T, rng):
    """A random XSMB history. Uniform and independent, except that the four giai bay
    values are distinct, as observed in every real draw."""
    d = rng.integers(0, 10, (T, P), dtype=np.int8)
    g7 = np.argsort(rng.random((T, 100)), axis=1)[:, :4]
    d[:, -8::2] = g7 // 10
    d[:, -7::2] = g7 % 10
    two = d[:, TENS].astype(np.int16) * 10 + d[:, TENS + 1]
    occ = np.zeros((T, 100), np.uint8)
    occ[np.arange(T)[:, None], two] = 1
    return d, occ
