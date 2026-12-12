import numpy as np
from scipy.stats import rankdata
from baseline import P0
EPS = 1e-6


def day_loss(p, y):
    p = np.clip(p, EPS, 1 - EPS)
    return (-(y * np.log(p) + (1 - y) * np.log(1 - p))).mean(1), ((p - y) ** 2).mean(1)


def block_ci(d, rng, block=7, n=4000):
    """95% CI of the mean of a daily series, moving-block bootstrap."""
    T = len(d)
    starts = rng.integers(0, T - block + 1, (n, T // block + 1))
    cs = np.concatenate([[0], np.cumsum(d)])
    sums = (cs[starts + block] - cs[starts]).sum(1) / (starts.shape[1] * block)
    return [float(v) for v in np.percentile(sums, [2.5, 97.5])]


def ece(p, y, bins=10):
    p, y = p.ravel(), y.ravel()
    q = np.array_split(np.argsort(p, kind="stable"), bins)       # equal-count bins
    return float(sum(len(i) * abs(p[i].mean() - y[i].mean()) for i in q) / len(p))


def auc_pr(p, y):
    p, y = p.ravel(), y.ravel()
    r = rankdata(p)
    n1 = y.sum(); n0 = len(y) - n1
    auc = (r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)
    # average precision with tied scores grouped
    o = np.argsort(-p, kind="stable"); ps, ys = p[o], y[o]
    end = np.r_[np.nonzero(np.diff(ps))[0], len(ps) - 1]
    tp = np.cumsum(ys)[end]
    prec, rec = tp / (end + 1), tp / n1
    return float(auc), float((np.diff(np.r_[0, rec]) * prec).sum())


def ranking(p, y, counts, rng, sims, ks=(1, 3, 5, 10, 20)):
    """Top-K results, with a Monte Carlo of random selection of the same size."""
    T = len(y)
    order = np.argsort(-(p + rng.random(p.shape) * 1e-12), 1)     # random tie-break
    hit = np.take_along_axis(y, order, 1)
    occ_n = np.take_along_axis(counts, order, 1)
    m = y.sum(1).astype(int)
    out = {}
    for k in ks:
        h = hit[:, :k].sum(1)
        null = np.zeros(sims)
        for s in range(0, sims, 500):
            n = min(500, sims - s)
            null[s:s + n] = rng.hypergeometric(m, 100 - m, k, (n, T)).sum(1)
        out[k] = dict(numbers_hit=int(h.sum()), numbers_picked=k * T, precision=float(h.mean() / k),
                      recall=float((h / m).mean()), hit_rate_any=float((h > 0).mean()),
                      occurrences=int(occ_n[:, :k].sum()), lift=float(h.mean() / (k * m.mean() / 100)),
                      random_mean=float(null.mean() / (k * T)),
                      random_95=[float(v) for v in np.percentile(null, [2.5, 97.5]) / (k * T)],
                      mc_p=float((1 + (null >= h.sum()).sum()) / (sims + 1)))
    mrr = float((1 / (hit.argmax(1) + 1)).mean())
    return out, mrr


def evaluate(p, y, counts, rng, sims=10000):
    ll, br = day_loss(p, y)
    ll0, br0 = day_loss(np.full_like(p, P0), y)
    auc, pr = auc_pr(p, y)
    top, mrr = ranking(p, y, counts, rng, sims)
    return dict(log_loss=float(ll.mean()), brier=float(br.mean()),
                d_log_loss=float((ll - ll0).mean()), d_log_loss_ci=block_ci(ll - ll0, rng),
                d_brier=float((br - br0).mean()), d_brier_ci=block_ci(br - br0, rng),
                ece=ece(p, y), roc_auc=auc, pr_auc=pr, mrr=mrr, topk=top)
