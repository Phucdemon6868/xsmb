"""Pattern Discovery Engine: scan all position pairs, correct for multiple testing,
and run the identical search on perfectly random histories."""
import numpy as np, pandas as pd
from scipy.stats import norm
from statsmodels.stats.multitest import multipletests
from baseline import P0
from position_patterns import scan, follow, simulate, P, R
import data

LAGS = (1, 2, 3, 7)


def summarise(digits, occ, tr_end, va_end):
    T = len(occ); out = {}; per = {}
    for lag in LAGS:
        h_tr = scan(digits, occ, lag, lag, va_end)      # discovery = train + validation
        n = va_end - lag
        h_te = scan(digits, occ, lag, va_end, T)
        z = (h_tr / n - P0) / np.sqrt(P0 * (1 - P0) / n)
        p = 2 * norm.sf(np.abs(z))
        rej, q = multipletests(p, method="fdr_bh")[:2]
        top = np.argsort(-z, kind="stable")[:100]
        out[lag] = dict(max_z=float(z.max()), raw_p_below_05=int((p < .05).sum()), bh_significant=int(rej.sum()),
                        bonferroni=int((p < .05 / R).sum()), top100_accuracy_discovery=float(h_tr[top].mean() / n),
                        top100_accuracy_test=float(h_te[top].mean() / (T - va_end)))
        per[lag] = (h_tr, h_te, n, q, top)
    return out, per


def run(s, n_sims, seed):
    T, digits, occ = s["T"], s["digits"], s["occ"]
    tr_end, va_end = s["tr"].stop, s["va"].stop
    real, per = summarise(digits, occ, tr_end, va_end)
    hits, _, streak, h30 = follow(digits, occ, va_end, T)
    bets = 10 * (T - va_end)
    real_follow = [float(h / bets) for h in hits]
    real_streaks = [int((streak >= k).sum()) for k in range(1, 21)]
    rng = np.random.default_rng(seed)
    sims = {lag: [] for lag in LAGS}; fol, stk, mx = [], [], []
    for i in range(n_sims):
        d, o = simulate(T, rng)
        r, _ = summarise(d, o, tr_end, va_end)
        for lag in LAGS:
            sims[lag].append(r[lag])
        h, _, st, _ = follow(d, o, va_end, T)
        fol.append(h / bets); stk.append([(st >= k).sum() for k in range(1, 21)]); mx.append(st.max())
    cmp = {}
    for lag in LAGS:
        cmp[f"lag{lag}"] = {k: dict(real=real[lag][k], random_mean=float(np.mean([x[k] for x in sims[lag]])),
                                    random_95=[float(v) for v in np.percentile([x[k] for x in sims[lag]], [2.5, 97.5])],
                                    mc_p=float((1 + sum(x[k] >= real[lag][k] for x in sims[lag])) / (n_sims + 1)))
                            for k in real[lag]}
    fol = np.array(fol); stk = np.array(stk)
    result = dict(rules_scanned=R * len(LAGS), simulations=n_sims, comparison=cmp,
                  follow_best_rules={nm: dict(real=real_follow[m], random_mean=float(fol[:, m].mean()),
                                              random_95=[float(v) for v in np.percentile(fol[:, m], [2.5, 97.5])])
                                     for m, nm in enumerate(("longest_streak", "best_last_30", "best_last_365"))},
                  live_streaks={str(k): dict(real=real_streaks[k - 1], random_mean=float(stk[:, k - 1].mean())) for k in range(1, 16)},
                  longest_live_streak=dict(real=int(streak.max()), random_mean=float(np.mean(mx)),
                                           random_95=[float(v) for v in np.percentile(mx, [2.5, 97.5])]))
    return result, profiles(s, per, streak, h30)


def profiles(s, per, streak, h30):
    """Profile card for the strongest rules on the discovery period and the live streaks."""
    T, digits, occ = s["T"], s["digits"], s["occ"]
    names = data.digit_names()
    want = [(1, int(r), "top_discovery") for r in per[1][4][:25]]
    want += [(1, int(r), "live_streak") for r in np.argsort(-streak, kind="stable")[:25]]
    for lag in (2, 3, 7):
        want += [(lag, int(r), "top_discovery") for r in per[lag][4][:10]]
    rows, seen, series = [], [], []
    for lag, r, kind in want:
        i, j = divmod(r, P)
        num = digits[:-lag, i].astype(int) * 10 + digits[:-lag, j]
        h = np.zeros(T, bool); h[lag:] = occ[np.arange(lag, T), num]
        dup = any(l == lag and np.mean(num == q) > .95 for l, q in series)
        series.append((lag, num))
        h_tr, h_te, n, q, _ = per[lag]
        acc = float(h_tr[r] / n)
        se = np.sqrt(acc * (1 - acc) / n)
        oos = float(h_te[r] / (T - s["va"].stop))
        run_len, best = 0, 0
        for v in h[lag:]:
            run_len = run_len + 1 if v else 0; best = max(best, run_len)
        valid = q[r] < .05 and acc > P0 and oos > P0
        rows.append(dict(pattern_id=f"POS-L{lag}-{i:03d}-{j:03d}", pattern_type=f"position_pair/{kind}",
                         description=f"ghep {names[i]} + {names[j]} cua ky T-{lag}", formula=f"10*d[T-{lag}][{i}] + d[T-{lag}][{j}]",
                         sample_size=int(T - lag), activations=int(T - lag), correct=int(h.sum()), wrong=int(T - lag - h.sum()),
                         current_streak=int(run_len), longest_streak=int(best),
                         historical_accuracy=acc, accuracy_7_days=float(h[-7:].mean()), accuracy_14_days=float(h[-14:].mean()),
                         accuracy_30_days=float(h[-30:].mean()), out_of_sample_accuracy=oos, baseline_probability=P0,
                         lift=acc / P0, adjusted_p_value=float(q[r]), confidence_interval=[acc - 1.96 * se, acc + 1.96 * se],
                         duplicate_of_earlier_rule=bool(dup), next_number=f"{int(digits[T - lag, i]) * 10 + int(digits[T - lag, j]):02d}",
                         validation_status="candidate" if valid else "rejected"))
    return rows
