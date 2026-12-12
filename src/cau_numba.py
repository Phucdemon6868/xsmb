"""Numba version of cau.c, used on Windows or when gcc is missing."""
import numpy as np
from numba import njit

P = 107
R = P * P


@njit(cache=True)
def scan(d, occ, lag, a, b, hits):
    hits[:] = 0
    for t in range(max(a, lag), b):
        for i in range(P):
            h = d[t - lag, i] * 10
            for j in range(P):
                hits[i * P + j] += occ[t, h + d[t - lag, j]]


@njit(cache=True)
def follow(d, occ, T, a, b, out, feat, streak, h30):
    """feat may have shape (0, 100, 3) to skip features."""
    h365 = np.zeros(R, np.int32)
    hist = np.zeros((R, 365), np.uint8)
    num = np.zeros(R, np.int64)
    best = np.zeros(10, np.int64)
    bk = np.zeros(10, np.int64)
    out[:] = 0
    for t in range(1, T + 1):
        for r in range(R):
            num[r] = d[t - 1, r // P] * 10 + d[t - 1, r % P]
        if feat.shape[0]:
            cnt = np.zeros(100, np.float32)
            rate = np.zeros(100, np.float32)
            mx = np.zeros(100, np.float32)
            total = np.zeros(100, np.float32)
            for r in range(R):
                n = num[r]
                total[n] += 1
                rate[n] += h30[r]
                if streak[r] >= 3:
                    cnt[n] += 1
                if streak[r] > mx[n]:
                    mx[n] = streak[r]
            for n in range(100):
                feat[t, n, 0] = cnt[n] / np.float32(100)
                feat[t, n, 1] = rate[n] / total[n] / np.float32(30) if total[n] > 0 else np.float32(0.2377)
                feat[t, n, 2] = mx[n]
        if t == T:
            break
        if a <= t < b:
            for m in range(3):
                key = streak if m == 0 else (h30 if m == 1 else h365)
                best[:] = -1
                bk[:] = -1
                for q in range(R):
                    r = (q * 7919 + t * 104729) % R
                    v = key[r]
                    if v > bk[9]:
                        k = 9
                        while k > 0 and v > bk[k - 1]:
                            bk[k] = bk[k - 1]
                            best[k] = best[k - 1]
                            k -= 1
                        bk[k] = v
                        best[k] = r
                for k in range(10):
                    out[m] += occ[t, num[best[k]]]
        for r in range(R):
            h = int(occ[t, num[r]])
            streak[r] = streak[r] + 1 if h else 0
            old365 = int(hist[r, t % 365]) if t > 365 else 0
            old30 = int(hist[r, (t - 30) % 365]) if t > 30 else 0
            h365[r] += h - old365
            h30[r] += h - old30
            hist[r, t % 365] = h
