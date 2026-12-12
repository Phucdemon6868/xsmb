"""Scores for every number, the four selection modes and their exact random baselines.
Used both by strategy_backtest.py (history) and daily.py (the next draw), so they cannot drift apart."""
import hashlib
from math import comb
import numpy as np
from scipy.special import expit, logit
import models as M
from extended_patterns import walk_scores

MODES = {"bach_thu": ("Bạch thủ", 1), "song_thu": ("Song thủ", 2), "dan_3": ("Dàn 3 số", 3), "dan_4": ("Dàn 4 số", 4)}
SIGNALS = {"Tần suất": "w7_14_30_overlap", "Độ mới": "ewma", "Lô gan": "survival_gap",
           "Cầu vị trí": "position_pattern_model", "Cầu truyền thống": "traditional_pattern_model",
           "Chuyển tiếp": "transition_lag1", "Bayes": "dirichlet_multinomial", "Theo thứ": "weekday",
           "Học máy": "lightgbm"}
FAMILIES = dict(baseline="baseline_theoretical", frequency="w7_14_30_overlap", bayesian="dirichlet_multinomial",
                position_pattern="position_pattern_model", transition="transition_lag1", gap="survival_gap",
                traditional="traditional_pattern_model", machine_learning="lightgbm", logistic="logistic_l2")
# score name -> how numbers are picked from it
MODEL_SCORES = ["window_7", "window_14", "window_30", "w7_14_30_overlap", "ewma", "dirichlet_multinomial",
                "survival_gap", "weekday", "transition_lag1", "position_pattern_model", "traditional_pattern_model",
                "logistic_l2", "lightgbm", "xgboost", "catboost", "random_forest", "ensemble"]
STRATEGIES = {"random": ("top", "random"), **{n: ("top", n) for n in MODEL_SCORES},
              "ext_streak": ("top", "ext_streak"), "ext_recent": ("top", "ext_recent"),
              "cover_30": ("cover", 30), "cover_90": ("cover", 90), "cover_365": ("cover", 365),
              "ensemble_diverse": ("diverse", "ensemble")}
LABELS = {"random": "chọn ngẫu nhiên", "window_7": "tần suất 7 kỳ", "window_14": "tần suất 14 kỳ",
          "window_30": "tần suất 30 kỳ", "w7_14_30_overlap": "kết hợp 7-14-30 kỳ", "ewma": "tần suất giảm dần theo ngày",
          "dirichlet_multinomial": "Bayes Dirichlet", "survival_gap": "lô gan", "weekday": "theo thứ trong tuần",
          "transition_lag1": "ma trận chuyển tiếp", "position_pattern_model": "cầu vị trí",
          "traditional_pattern_model": "cầu truyền thống", "logistic_l2": "Logistic Regression",
          "lightgbm": "LightGBM", "xgboost": "XGBoost", "catboost": "CatBoost", "random_forest": "Random Forest",
          "ensemble": "ensemble", "ext_streak": "cầu mở rộng đang thông", "ext_recent": "cầu mở rộng 30 kỳ",
          "cover_30": "phủ nhiều ngày nhất (30 kỳ)", "cover_90": "phủ nhiều ngày nhất (90 kỳ)",
          "cover_365": "phủ nhiều ngày nhất (365 kỳ)", "ensemble_diverse": "ensemble, tránh trùng ngày về"}


def tiebreak(day):
    """Reproducible per-date random order, so that ties never favour small numbers."""
    seed = int(hashlib.sha256(str(day).encode()).hexdigest()[:8], 16)
    return np.random.default_rng(seed).random(100)


def select(strategy, scores, occ_past, k, day):
    """scores: name -> (100,) for this draw; occ_past: draws strictly before it."""
    kind, arg = STRATEGIES[strategy]
    tb = tiebreak(day)
    if kind == "top":
        s = tb if arg == "random" else scores[arg]
        return [int(i) for i in np.lexsort((tb, -s))[:k]]
    chosen = []
    if kind == "cover":
        hist = occ_past[-arg:]
        covered = np.zeros(len(hist), bool)
        for _ in range(k):
            gain = (hist & ~covered[:, None]).sum(0).astype(float)
            gain[chosen] = -1
            j = int(np.lexsort((tb, -hist.sum(0), -gain))[0])
            chosen.append(j); covered |= hist[:, j]
        return chosen
    hist = occ_past[-365:]
    s = scores[arg]
    covered = np.zeros(len(hist), bool)
    for _ in range(k):
        free = (~covered).mean()
        with_i = hist.sum(0)
        new_i = (hist & ~covered[:, None]).sum(0)
        value = s * (new_i + 100 * free) / (with_i + 100)      # chance i appears on a day not yet covered
        value[chosen] = -1
        j = int(np.lexsort((tb, -value))[0])
        chosen.append(j); covered |= hist[:, j]
    return chosen


def p_exactly(k, m):
    """P(exactly m of k given numbers appear) in 27 uniform results; the events are not independent."""
    return comb(k, m) * sum((-1) ** j * comb(m, j) * (1 - (k - m + j) / 100) ** 27 for j in range(m + 1))


def set_baseline(k):
    return {f"ge{m}": sum(p_exactly(k, x) for x in range(m, k + 1)) for m in range(1, k + 1)}


def apply_platt(p, ab):
    return expit(ab[0] * logit(M.clip(p)) + ab[1])


def live_scores(s, cfg, need):
    """Calibrated scores for the next draw with the frozen settings in config/strategy.json.
    Refit points are the same as in the walk-forward backtest."""
    X, names, occ, counts = s["X"], s["names"], s["occ"], s["counts"]
    T, warm, start, tr, va = s["T"], s["warm"], s["va"].start, s["tr"], s["va"]
    y = occ.astype(np.int8)
    seed, hp = cfg["seed"], cfg["hyper"]
    need = set(need)
    if "ensemble" in need:
        need |= set(FAMILIES.values())
    raw, _ = M.statistical(counts, occ, s["weekdays"], X, names, y, tr, va)
    cau = [i for i, n in enumerate(names) if n.startswith("position_pattern")]
    trad = [i for i, n in enumerate(names) if n.startswith(("reverse", "shadow", "pascal", "special_t", "special_s",
                                                            "digit_sum", "head_", "tail_", "prev_count"))]
    fits = {"logistic_l2": (lambda: M.logistic(hp["logistic_C"]), None, 91),
            "position_pattern_model": (lambda: M.logistic(1.0), cau, 91),
            "traditional_pattern_model": (lambda: M.logistic(1.0), trad, 91),
            "lightgbm": (lambda: M.lgbm(hp["lightgbm"], seed), None, 91),
            "xgboost": (lambda: M.xgboost_(seed), None, 91),
            "catboost": (lambda: M.catboost_(seed), None, 365),
            "random_forest": (lambda: M.forest(M.RandomForestClassifier, seed), None, 365)}
    for name, (make, cols, every) in fits.items():
        if name not in need:
            continue
        Z = X if cols is None else X[:, :, cols]
        a = start + (T - start) // every * every                 # same block start as walk_forward
        pred = make()(Z[warm:a].reshape(-1, Z.shape[2]), y[warm:a].ravel())
        p = np.full((T + 1, 100), M.P0)
        p[T] = pred(Z[T])
        raw[name] = p
    out = {k: apply_platt(v[T], cfg["calibration"][k]) if k != "baseline_theoretical" else v[T]
           for k, v in raw.items() if k in cfg["calibration"]}
    if "ensemble" in need:
        out["ensemble"] = sum(cfg["ensemble_weights"][f] * out[n] for f, n in FAMILIES.items())
    if need & {"ext_streak", "ext_recent"}:
        a, b = walk_scores(s["digits"], occ, T)
        out["ext_streak"], out["ext_recent"] = a[T], b[T]
    return out
