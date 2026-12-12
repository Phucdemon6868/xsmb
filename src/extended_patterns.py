"""Extended pattern discovery: every ordered pair of the 107 digit positions, six digit transforms,
lags 1/2/3/7 draws, overall and per weekday. numba, so it runs on Windows without a compiler."""
import numpy as np
from numba import njit
from scipy.stats import binom
from baseline import P0
from data import digit_names
from feature_engineering import SHADOW_DUONG, SHADOW_AM

P, R = 107, 107 * 107
LAGS = (1, 2, 3, 7)
NAMES = ["ghép", "bóng dương", "bóng âm", "tổng-hiệu", "số đầu + tổng", "tích-tổng"]
K = len(NAMES)


def table():
    tt = np.zeros((K, 100), np.int64)
    for a in range(10):
        for b in range(10):
            s = (a + b) % 10
            tt[:, a * 10 + b] = (a * 10 + b, SHADOW_DUONG[a] * 10 + SHADOW_DUONG[b],
                                 SHADOW_AM[a] * 10 + SHADOW_AM[b], s * 10 + (a - b) % 10,
                                 a * 10 + s, (a * b) % 10 * 10 + s)
    return tt


@njit(cache=True)
def _scan(d, occ, wd, tt, lag, a, b, hits, days):
    for t in range(max(a, lag), b):
        w = wd[t]
        days[w] += 1
        for i in range(P):
            h = d[t - lag, i] * 10
            for j in range(P):
                x = h + d[t - lag, j]
                for k in range(K):
                    hits[w, k, i * P + j] += occ[t, tt[k, x]]


def scan(digits, occ, weekdays, lag, a, b):
    hits = np.zeros((7, K, R), np.int32)
    days = np.zeros(7, np.int64)
    _scan(digits.astype(np.int64), occ.astype(np.int64), weekdays.astype(np.int64), table(), lag, a, b, hits, days)
    return hits, days


@njit(cache=True)
def _walk(d, occ, tt, lags, start, streak_score, recent_score):
    """Row t uses draws < t only. Rule state is updated after the row is written."""
    T = d.shape[0]
    nl = lags.shape[0]
    n_rules = nl * K * R
    num = np.zeros(n_rules, np.int64)
    streak = np.zeros(n_rules, np.int32)
    h30 = np.zeros(n_rules, np.int16)
    ring = np.zeros((30, n_rules), np.uint8)
    for t in range(max(lags), T + 1):
        r = 0
        for l in range(nl):
            s = t - lags[l]
            for i in range(P):
                h = d[s, i] * 10
                for j in range(P):
                    x = h + d[s, j]
                    for k in range(K):
                        num[r] = tt[k, x]
                        r += 1
        if t >= start:
            total = np.zeros(100)
            hot = np.zeros(100)
            rec = np.zeros(100)
            for r in range(n_rules):
                n = num[r]
                total[n] += 1
                rec[n] += h30[r]
                if streak[r] >= 3:
                    hot[n] += 1
            for n in range(100):
                if total[n] > 0:
                    streak_score[t, n] = hot[n] / total[n]
                    recent_score[t, n] = rec[n] / total[n] / 30
        if t == T:
            break
        slot = t % 30
        for r in range(n_rules):
            hit = occ[t, num[r]]
            streak[r] = streak[r] + 1 if hit else 0
            h30[r] += hit - ring[slot, r]
            ring[slot, r] = hit


def walk_scores(digits, occ, start):
    """(T+1, 100) x 2: share of rules with a live streak >= 3, and mean 30-draw record, per number."""
    T = len(digits)
    a = np.zeros((T + 1, 100))
    b = np.zeros((T + 1, 100))
    _walk(digits.astype(np.int64), occ.astype(np.uint8), table(), np.array(LAGS), start, a, b)
    return a, b


def _runs(x):
    best = cur = 0
    for v in x:
        cur = cur + 1 if v else 0
        best = max(best, cur)
    return int(best), int(cur)


def discover(digits, occ, weekdays, dates, warm, stop, top=100):
    """Search on draws [warm, stop), then grade the best rules on the untouched draws after stop."""
    T = len(digits)
    tt = table()
    keys, hits_all, n_all = [], [], []
    for lag in LAGS:
        hits, days = scan(digits, occ, weekdays[:T], lag, warm, stop)
        keys.append((lag, -1)); hits_all.append(hits.sum(0)); n_all.append(days.sum())
        for w in range(7):
            keys.append((lag, w)); hits_all.append(hits[w]); n_all.append(days[w])
    H = np.stack(hits_all).astype(np.float64)                  # (32, K, R)
    n = np.array(n_all, float)[:, None, None]
    z = (H - n * P0) / np.sqrt(n * P0 * (1 - P0))
    pv = binom.sf(H - 1, n, P0).ravel()
    m = pv.size
    srt = np.sort(pv)
    ok = np.nonzero(srt <= 0.05 * np.arange(1, m + 1) / m)[0]
    cut = srt[ok[-1]] if ok.size else -1.0
    summary = dict(rules=int(m), raw_p_below_05=int((pv < 0.05).sum()), expected_by_chance=int(0.05 * m),
                   fdr_significant=int((pv <= cut).sum()))
    names = digit_names()
    year = dates.year.to_numpy()
    rows = []
    for flat in np.argsort(-z.ravel(), kind="stable")[:top]:
        g, k, r = np.unravel_index(flat, z.shape)
        lag, w = keys[g]
        i, j = divmod(int(r), P)
        t = np.arange(max(warm, lag), T)
        if w >= 0:
            t = t[weekdays[t] == w]
        nums = tt[k, digits[t - lag, i].astype(int) * 10 + digits[t - lag, j]]
        h = occ[t, nums].astype(bool)
        in_disc = t < stop
        oos = h[~in_disc]
        yr = [h[year[t] == y].mean() for y in np.unique(year[t]) if (year[t] == y).sum() >= 20]
        win, cur = _runs(h)
        lose, lcur = _runs(~h)
        rows.append(dict(
            rule=f"{names[i]} & {names[j]} · {NAMES[k]} · trễ {lag}" + ("" if w < 0 else f" · chỉ {['T2','T3','T4','T5','T6','T7','CN'][w]}"),
            predictions=len(h), hits=int(h.sum()), misses=int((~h).sum()), rate=float(h.mean()),
            rate_7=float(h[-7:].mean()), rate_14=float(h[-14:].mean()), rate_30=float(h[-30:].mean()),
            hit_streak=cur, miss_streak=lcur, longest_hit_streak=win, longest_miss_streak=lose,
            discovery_rate=float(h[in_disc].mean()), out_of_sample_n=int((~in_disc).sum()),
            out_of_sample_rate=float(oos.mean()), stability_sd_by_year=float(np.std(yr)),
            lift_out_of_sample=float(oos.mean() / P0),
            p_out_of_sample=float(binom.sf(oos.sum() - 1, len(oos), P0))))
    threshold = 0.05 / top
    for r in rows:
        r["status"] = "đạt" if r["p_out_of_sample"] < threshold else "bị loại"
    summary.update(top_rules=top, top_discovery_rate=float(np.mean([r["discovery_rate"] for r in rows])),
                   top_out_of_sample_rate=float(np.mean([r["out_of_sample_rate"] for r in rows])),
                   accepted=sum(r["status"] == "đạt" for r in rows), baseline=P0)
    return summary, rows
