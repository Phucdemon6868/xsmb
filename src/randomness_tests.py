"""Is the draw distinguishable from independent uniform results?"""
import numpy as np
from scipy.stats import chisquare, chi2_contingency, chi2, norm
from statsmodels.stats.multitest import multipletests


def bh(p, q=0.05):
    return int(multipletests(p, alpha=q, method="fdr_bh")[0].sum())


def run(two, counts, occ, digits, dates, weekdays, rng):
    T = len(occ); o = occ.astype(float); out = {}
    st, p = chisquare(counts.sum(0)); out["uniformity_all_27"] = dict(chi2=float(st), p=float(p), n=int(counts.sum()))
    pp = [chisquare(np.bincount(two[:, j], minlength=100)).pvalue for j in range(27)]
    out["uniformity_each_prize_position"] = dict(tests=27, raw_p_below_05=int(sum(np.array(pp) < .05)), bh_significant=bh(pp), min_p=float(min(pp)))
    pd_ = [chisquare(np.bincount(digits[:, j], minlength=10)).pvalue for j in range(digits.shape[1])]
    out["uniformity_each_digit_position"] = dict(tests=len(pd_), raw_p_below_05=int(sum(np.array(pd_) < .05)), bh_significant=bh(pd_), min_p=float(min(pd_)))
    out["uniformity_special_last2"] = dict(p=float(chisquare(np.bincount(two[:, 0], minlength=100)).pvalue))
    yr = dates.dt.year.to_numpy()
    tab = np.stack([counts[yr == v].sum(0) for v in np.unique(yr)])
    r = chi2_contingency(tab); out["stability_number_by_year"] = dict(chi2=float(r[0]), dof=int(r[2]), p=float(r[1]))
    tab = np.stack([counts[weekdays == v].sum(0) for v in range(7)])
    r = chi2_contingency(tab); out["weekday_homogeneity"] = dict(chi2=float(r[0]), dof=int(r[2]), p=float(r[1]))
    # runs test and Ljung-Box for each number
    n1 = o.sum(0); n0 = T - n1
    runs = 1 + (o[1:] != o[:-1]).sum(0)
    mu = 2 * n1 * n0 / T + 1
    var = 2 * n1 * n0 * (2 * n1 * n0 - T) / (T ** 2 * (T - 1))
    pr = 2 * norm.sf(np.abs(runs - mu) / np.sqrt(var))
    out["runs_test"] = dict(tests=100, raw_p_below_05=int((pr < .05).sum()), bh_significant=bh(pr))
    z = o - o.mean(0); den = (z * z).sum(0)
    ac = np.stack([(z[k:] * z[:-k]).sum(0) / den for k in range(1, 31)])
    Q = T * (T + 2) * (ac ** 2 / (T - np.arange(1, 31))[:, None]).sum(0)
    pl = chi2.sf(Q, 30)
    out["ljung_box_30_lags"] = dict(tests=100, raw_p_below_05=int((pl < .05).sum()), bh_significant=bh(pl))
    pa = 2 * norm.sf(np.abs(ac.ravel()) * np.sqrt(T))
    out["autocorrelation_lag1_30"] = dict(tests=3000, max_abs=float(np.abs(ac).max()), bh_significant=bh(pa))
    dist = occ.sum(1)
    d = dist - dist.mean()
    out["serial_correlation_distinct_count"] = float((d[1:] * d[:-1]).sum() / (d * d).sum())
    # independence between the 27 positions within a draw
    out["within_draw_distinct_numbers"] = dict(observed=float(dist.mean()), expected_iid=float(100 * (1 - .99 ** 27)),
                                               se=float(dist.std() / np.sqrt(T)))
    i, j = np.triu_indices(27, 1)
    k = (two[:, i] == two[:, j]).sum(0)
    ps = 2 * norm.sf(np.abs(k - T * .01) / np.sqrt(T * .01 * .99))
    out["position_pair_equality"] = dict(tests=len(i), bh_significant=bh(ps), min_p=float(ps.min()))
    # mutual information between number today / tomorrow, with permutation test (time order shuffled)
    def mi(a, b):
        n = len(a); tot = 0.0
        for x in (a, 1 - a):
            for y in (b, 1 - b):
                j_ = x.T @ y / n
                m = np.outer(x.mean(0), y.mean(0))
                tot = tot + np.where(j_ > 0, j_ * np.log2(np.maximum(j_, 1e-12) / m), 0)
        return tot
    for lag in (1, 2, 3, 7):
        obs = mi(o[:-lag], o[lag:])
        null_mean, null_max = [], []
        for _ in range(100):
            s = o[rng.permutation(T)]
            m = mi(s[:-lag], s[lag:]); null_mean.append(m.mean()); null_max.append(m.max())
        out[f"mutual_information_lag{lag}"] = dict(
            mean=float(obs.mean()), max=float(obs.max()),
            p_mean=float((1 + sum(v >= obs.mean() for v in null_mean)) / 101),
            p_max=float((1 + sum(v >= obs.max() for v in null_max)) / 101))
    return out
