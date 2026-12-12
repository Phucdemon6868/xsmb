"""Folk rules turned into reproducible candidate generators. Each maps history -> set of numbers for draw t."""
import numpy as np, pandas as pd
from scipy.stats import norm
from statsmodels.stats.multitest import multipletests
from baseline import P0
from feature_engineering import REV, SHD, SHA, HEAD, TAIL, DSUM, pascal_number
from data import GROUP_OF


def rules(df, two, occ):
    T = len(occ)
    gap = np.zeros((T, 100), int); g = np.zeros(100, int)
    for t in range(T):
        gap[t] = g; g = np.where(occ[t], 0, g + 1)
    cs = np.vstack([np.zeros(100), np.cumsum(occ, 0)])
    sp, g1 = df.special.tolist(), df.prize1.tolist()
    nums = lambda t, lag: np.flatnonzero(occ[t - lag])
    grp = lambda t, k: np.unique(two[t - 1, GROUP_OF == k])
    R = {}
    for lag in (1, 2, 3, 7):
        R[f"lo_roi_lag{lag}"] = lambda t, l=lag: nums(t, l)
    for k, nm in ((0, "dac_biet"), (1, "giai_nhat"), (3, "giai_ba"), (6, "giai_sau"), (7, "giai_bay")):
        R[f"lo_roi_tu_{nm}"] = lambda t, k=k: grp(t, k)
    R["lo_roi_2_nhay"] = lambda t: np.flatnonzero(np.bincount(two[t - 1], minlength=100) >= 2)
    for lag in range(1, 8):
        R[f"cau_dao_lag{lag}"] = lambda t, l=lag: np.unique(REV[nums(t, l)])
    R["bong_duong_dac_biet"] = lambda t: np.unique(SHD[[two[t - 1, 0]]])
    R["bong_am_dac_biet"] = lambda t: np.unique(SHA[[two[t - 1, 0]]])
    R["bong_duong_giai_bay"] = lambda t: np.unique(SHD[grp(t, 7)])
    R["cau_tong_dac_biet"] = lambda t: np.flatnonzero(DSUM == (two[t - 1, 0] // 10 + two[t - 1, 0] % 10) % 10)
    R["cham_dau_duoi_de"] = lambda t: np.flatnonzero(np.isin(HEAD, divmod(int(two[t - 1, 0]), 10)) | np.isin(TAIL, divmod(int(two[t - 1, 0]), 10)))
    def pas(t, rev=False):
        a, b = (g1[t - 1], sp[t - 1]) if rev else (sp[t - 1], g1[t - 1])
        p = pascal_number(a, b); return np.unique([p, REV[p]])
    R["pascal_thuan"] = lambda t: pas(t)
    R["pascal_nghich"] = lambda t: pas(t, True)
    R["ghep_dac_biet_giai_nhat"] = lambda t: np.unique([int(sp[t - 1][0] + g1[t - 1][-1]), int(g1[t - 1][0] + sp[t - 1][-1])])
    R["hieu_chu_so_dac_biet"] = lambda t: np.unique([(int(sp[t - 1][0]) - int(sp[t - 1][-1])) % 10 * 10 + (int(sp[t - 1][1]) - int(sp[t - 1][-2])) % 10])
    head_count = lambda t: np.bincount(HEAD[two[t - 1]], minlength=10)
    tail_count = lambda t: np.bincount(TAIL[two[t - 1]], minlength=10)
    R["dau_cam"] = lambda t: np.flatnonzero(head_count(t)[HEAD] == 0)
    R["duoi_cam"] = lambda t: np.flatnonzero(tail_count(t)[TAIL] == 0)
    R["dau_ve_nhieu"] = lambda t: np.flatnonzero(HEAD == head_count(t).argmax())
    R["duoi_ve_nhieu"] = lambda t: np.flatnonzero(TAIL == tail_count(t).argmax())
    for d in (5, 10, 15, 20):
        R[f"lo_gan_tu_{d}_ky"] = lambda t, d=d: np.flatnonzero(gap[t] >= d)
    R["lo_nong_top10_30ky"] = lambda t: np.argsort(-(cs[t] - cs[t - 30]), kind="stable")[:10]
    R["lo_lanh_top10_30ky"] = lambda t: np.argsort(cs[t] - cs[t - 30], kind="stable")[:10]
    for lag in (1, 2, 3, 4, 5, 6, 7):
        R[f"chuoi_lien_tiep_{lag}ky"] = lambda t, l=lag: np.flatnonzero(occ[t - l:t].all(0))
    return R


def evaluate(df, two, occ, test_start, rng):
    T = len(occ); R = rules(df, two, occ)
    rows = []
    for name, f in R.items():
        h = np.zeros(T); n = np.zeros(T)
        for t in range(31, T):
            c = f(t); n[t] = len(c); h[t] = occ[t, c].sum()
        res = h - n * P0                       # one residual per day = cluster-robust
        def stat(a, b):
            N = n[a:b].sum()
            if N == 0:
                return None, None, 0
            se = np.sqrt((res[a:b] ** 2).sum()) / N
            return float(h[a:b].sum() / N), float(res[a:b].sum() / N / se), int(N)
        acc, z, N = stat(31, T)
        oos, zo, No = stat(test_start, T)
        if not N:
            continue
        recent = {f"accuracy_{w}_days": stat(T - w, T)[0] for w in (7, 14, 30)}
        se = np.sqrt(((h - n * (h.sum() / n.sum())) ** 2).sum()) / n.sum()
        rows.append(dict(pattern_id=name, pattern_type="traditional", formula=name, sample_size=N,
                         historical_accuracy=acc, **recent, out_of_sample_accuracy=oos, out_of_sample_size=No,
                         baseline_probability=P0, lift=acc / P0, z=z, p=float(2 * norm.sf(abs(z))),
                         confidence_interval=[acc - 1.96 * se, acc + 1.96 * se]))
    t = pd.DataFrame(rows)
    t["adjusted_p_value"] = multipletests(t.p, method="fdr_bh")[1]
    t["validation_status"] = np.where((t.adjusted_p_value < .05) & (t.historical_accuracy > P0) & (t.out_of_sample_accuracy > P0),
                                      "candidate", "rejected")
    return t
