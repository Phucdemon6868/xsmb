"""Features for every (draw t, number n). Row t uses draws < t only; row T is tomorrow."""
import numpy as np
from baseline import P0
from position_patterns import follow

SHADOW_DUONG = [5, 6, 7, 8, 9, 0, 1, 2, 3, 4]
SHADOW_AM = [7, 4, 9, 6, 1, 8, 3, 0, 5, 2]
REV = np.array([(n % 10) * 10 + n // 10 for n in range(100)])
SHD = np.array([SHADOW_DUONG[n // 10] * 10 + SHADOW_DUONG[n % 10] for n in range(100)])
SHA = np.array([SHADOW_AM[n // 10] * 10 + SHADOW_AM[n % 10] for n in range(100)])
HEAD, TAIL = np.arange(100) // 10, np.arange(100) % 10
DSUM = (HEAD + TAIL) % 10
LAGS = (1, 2, 3, 7)


def pascal_number(special, g1):
    """Pascal reduction: add neighbouring digits mod 10 until two remain."""
    s = [int(c) for c in special + g1]
    while len(s) > 2:
        s = [(a + b) % 10 for a, b in zip(s, s[1:])]
    return s[0] * 10 + s[1]


def build(df, two, counts, occ, digits, group_of, weekdays):
    T = len(df)
    x = counts.astype(np.float64)
    o = occ.astype(np.float64)
    F, names = [], []

    def add(name, arr):
        names.append(name)
        F.append(np.asarray(arr, np.float32))

    csum = np.vstack([np.zeros(100), np.cumsum(x, 0)])
    osum = np.vstack([np.zeros(100), np.cumsum(o, 0)])
    idx = np.arange(T + 1)
    for w in (7, 14, 30, 90, 365):
        lo = np.maximum(idx - w, 0)
        n = np.maximum(idx - lo, 1)[:, None]
        add(f"frequency_{w}", (csum[idx] - csum[lo]) / n)
        add(f"appearance_days_{w}", (osum[idx] - osum[lo]) / n)
    for w in (7, 14, 30):
        k = 0.5 ** (np.arange(1, w + 1) / (w / 2))
        acc = np.zeros((T + 1, 100))
        for j, wj in enumerate(k, 1):
            acc[j:] += wj * x[:T + 1 - j]
        add(f"weighted_frequency_{w}", acc / k.sum())
    for hl in (10, 60):
        a = 0.5 ** (1 / hl)
        e = np.full((T + 1, 100), P0)
        for t in range(T):
            e[t + 1] = a * e[t] + (1 - a) * o[t]
        add(f"ewma_{hl}", e)
    freq = {n: F[i] for i, n in enumerate(names)}
    add("frequency_trend", freq["frequency_7"] - freq["frequency_30"])
    add("frequency_acceleration", freq["frequency_7"] - 2 * freq["frequency_14"] + freq["frequency_30"])

    gap = np.zeros((T + 1, 100)); mean_gap = np.zeros_like(gap); max_gap = np.zeros_like(gap); std_gap = np.zeros_like(gap)
    cons_a = np.zeros_like(gap); cons_m = np.zeros_like(gap)
    g = np.zeros(100); n = np.zeros(100); s = np.zeros(100); s2 = np.zeros(100); mx = np.zeros(100); ca = np.zeros(100)
    for t in range(T + 1):
        gap[t] = g; cons_a[t] = ca; cons_m[t] = g; max_gap[t] = mx
        m = np.where(n > 0, s / np.maximum(n, 1), 1 / P0)
        mean_gap[t] = m
        std_gap[t] = np.sqrt(np.maximum(s2 / np.maximum(n, 1) - m * m, 0)) * (n > 1)
        if t == T:
            break
        hit = occ[t]
        iv = g + 1
        n += hit; s += hit * iv; s2 += hit * iv * iv
        mx = np.maximum(mx, np.where(hit, g, 0))
        g = np.where(hit, 0, iv); ca = np.where(hit, ca + 1, 0)
    add("days_since_last_appearance", gap); add("average_gap", mean_gap); add("max_gap", max_gap)
    add("gap_std", std_gap); add("consecutive_appearance", cons_a); add("consecutive_absence", cons_m)

    for lag in LAGS:
        prev = np.zeros((T + 1, 100))
        prev[lag:] = x[:T + 1 - lag]
        add(f"prev_count_lag_{lag}", prev)
        add(f"reverse_number_lag_{lag}", prev[:, REV])
        C = np.zeros((100, 100)); M = np.zeros(100); sc = np.full((T + 1, 100), P0)
        for t in range(lag, T + 1):
            src = occ[t - lag]
            if t - lag >= 1:
                sc[t] = ((C[src] + 50 * P0) / (M[src, None] + 50)).mean(0)
            if t < T:
                C[src] += o[t]; M[src] += 1
        add(f"transition_score_lag_{lag}", sc)
    prev1 = np.zeros((T + 1, 100)); prev1[1:] = x[:T]
    add("shadow_duong_score", prev1[:, SHD]); add("shadow_am_score", prev1[:, SHA])

    pas = np.zeros((T + 1, 100)); touch = np.zeros((T + 1, 100)); tong = np.zeros((T + 1, 100))
    for t in range(1, T + 1):
        sp, g1 = df.special.iat[t - 1], df.prize1.iat[t - 1]
        p = pascal_number(sp, g1)
        pas[t, p] = 1; pas[t, REV[p]] = 1
        a, b = int(sp[-2]), int(sp[-1])
        touch[t] = np.isin(HEAD, (a, b)) | np.isin(TAIL, (a, b))
        tong[t] = DSUM == (a + b) % 10
    add("pascal_score", pas); add("special_touch_score", touch); add("special_sum_score", tong)

    for name, key in (("digit_sum_score", DSUM), ("head_digit_score", HEAD), ("tail_digit_score", TAIL)):
        M = np.eye(10)[key]                       # (100,10)
        add(name, (freq["frequency_30"].astype(np.float64) @ M) @ M.T / 10)

    wk = np.full((T + 1, 100), P0)
    S = np.zeros((7, 100)); N = np.zeros(7)
    for t in range(T + 1):
        w = weekdays[t]
        wk[t] = (S[w] + 100 * P0) / (N[w] + 100)
        if t < T:
            S[w] += o[t]; N[w] += 1
    add("weekday_score", wk)

    same = np.zeros((100, 100)); seen = np.zeros(100); co = np.full((T + 1, 100), P0)
    for t in range(T + 1):
        if t > 1:
            src = occ[t - 1]
            co[t] = ((same[src] + 50 * P0) / (seen[src, None] + 50)).mean(0)
        if t < T:
            same[occ[t]] += o[t]; seen += o[t]
    add("co_occurrence_score", co)

    names_g = ["special_prize", "prize_1", "prize_2", "prize_3", "prize_4", "prize_5", "prize_6", "prize_7"]
    for k, gname in enumerate(names_g):
        c = np.zeros((T, 100))
        cols = np.where(group_of == k)[0]
        np.add.at(c, (np.repeat(np.arange(T), len(cols)), two[:, cols].ravel()), 1)
        cs = np.vstack([np.zeros(100), np.cumsum(c, 0)])
        add(f"{gname}_frequency", (cs[idx] - cs[np.maximum(idx - 30, 0)]) / 30)

    _, feat, _, _ = follow(digits, occ, 0, 0, want_features=True)
    add("position_pattern_support", feat[:, :, 0]); add("position_pattern_success_rate", feat[:, :, 1])
    add("position_pattern_score", feat[:, :, 2])
    return np.stack(F, axis=2), names
