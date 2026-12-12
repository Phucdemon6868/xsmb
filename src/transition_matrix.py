"""Pairwise rules 'A today -> B after `lag` draws' (100x100), discovered on train, checked later."""
import numpy as np, pandas as pd
from scipy.stats import binom
from statsmodels.stats.multitest import multipletests
MIN_SUPPORT = 300


def table(o, lag, a, b):
    src, dst = o[a:b - lag], o[a + lag:b]
    n = len(src)
    sup = src.sum(0); both = src.T @ dst; base = dst.mean(0)
    conf = both / sup[:, None]
    return n, sup, both, base, conf


def run(occ, train_end):
    o = occ.astype(float); summary = {}; top = []
    for lag in (1, 2, 3, 7):
        n, sup, both, base, conf = table(o, lag, 0, train_end)
        lift = conf / base
        p = 2 * np.minimum(binom.sf(both - 1, sup[:, None], base), binom.cdf(both, sup[:, None], base))
        p = np.minimum(p, 1)
        p[sup < MIN_SUPPORT] = 1
        rej, q = multipletests(p.ravel(), method="fdr_bh")[:2]
        bonf = int((p < .05 / p.size).sum())
        n2, sup2, both2, base2, conf2 = table(o, lag, train_end, len(o))
        lift2 = conf2 / base2
        order = np.argsort(-lift.ravel())[:100]
        summary[f"lag{lag}"] = dict(rules=10000, raw_p_below_05=int((p < .05).sum()), bh_significant=int(rej.sum()),
                                    bonferroni_significant=bonf, top100_lift_train=float(lift.ravel()[order].mean()),
                                    same_rules_lift_after=float(lift2.ravel()[order].mean()),
                                    correlation_of_lift=float(np.corrcoef(lift.ravel(), lift2.ravel())[0, 1]))
        for r in order[:10]:
            A, B = divmod(int(r), 100)
            pj = both[A, B] / n
            top.append(dict(lag=lag, A=f"{A:02d}", B=f"{B:02d}", support=int(sup[A]), confidence=float(conf[A, B]),
                            lift_train=float(lift[A, B]), pmi_bits=float(np.log2(pj / (sup[A] / n * base[B]))),
                            adjusted_p=float(q[r]), confidence_after=float(conf2[A, B]), lift_after=float(lift2[A, B])))
    return summary, pd.DataFrame(top)
