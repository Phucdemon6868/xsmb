"""Walk-forward backtest of every model. Selection uses validation only; test is read once."""
import json, time, logging
import numpy as np, pandas as pd, yaml
import data, models as M, feature_engineering as fe, metrics, ensemble
from baseline import P0

log = logging.getLogger("xsmb")


def setup(cfg, target=None):
    """target: date of the draw to predict (default: the day after the last one)."""
    df, quality = data.load()
    if target is not None:
        df = df[df.date < pd.Timestamp(target)].reset_index(drop=True)   # never use that day or later
    two, counts, occ, digits = data.arrays(df)
    nxt = pd.Timestamp(target) if target is not None else df.date.iat[-1] + pd.Timedelta(days=1)
    weekdays = np.append(df.date.dt.weekday.to_numpy(), nxt.weekday())
    X, names = fe.build(df, two, counts, occ, digits, data.GROUP_OF, weekdays)
    d = df.date
    warm = cfg["splits"]["warmup_draws"]
    tr_end = int((d <= cfg["splits"]["train_end"]).sum())
    va_end = int((d <= cfg["splits"]["valid_end"]).sum())
    T = len(df)
    return dict(df=df, quality=quality, two=two, counts=counts, occ=occ, digits=digits, X=X, names=names,
                next_date=nxt, weekdays=weekdays, warm=warm, T=T,
                tr=slice(warm, tr_end), va=slice(tr_end, va_end), te=slice(va_end, T))


def run(cfg):
    t0 = time.time()
    s = setup(cfg)
    X, names, occ, counts = s["X"], s["names"], s["occ"], s["counts"]
    T, warm, tr, va, te = s["T"], s["warm"], s["tr"], s["va"], s["te"]
    y = occ.astype(np.int8)
    c = counts.astype(float)
    seed = cfg["seed"]; every = cfg["refit_every_draws"]
    P, par = M.statistical(counts, occ, s["weekdays"], X, names, y, tr, va)

    def wf(fit, target=y, cols=None, step=every):
        Z = X if cols is None else X[:, :, cols]
        return M.walk_forward(fit, Z, target, va.start, warm, step)

    Xf = X  # alias
    grid = {f"leaves{l}_rounds{r}": {"p": dict(num_leaves=l, learning_rate=0.01, min_data_in_leaf=2000,
                                               lambda_l2=10.0, feature_fraction=0.8), "rounds": r}
            for l in (3, 7, 15) for r in (30, 120)}
    vb = va.stop
    cands = {}
    for k, g in grid.items():       # hyper-parameters: fit on train, score on validation
        pred = M.lgbm(g, seed)(X[tr].reshape(-1, len(names)), y[tr].ravel())
        cands[k] = M.ll(pred(X[va].reshape(-1, len(names))).reshape(-1, 100), y[va])
    best = min(cands, key=cands.get); par["lightgbm"] = dict(chosen=best, validation_log_loss=cands)
    log.info("lightgbm grid done %.0fs", time.time() - t0)
    Cc = {}
    for C in (1e-5, 1e-4, 1e-3, 1e-2, 1.0):
        pred = M.logistic(C)(X[tr].reshape(-1, len(names)), y[tr].ravel())
        Cc[C] = M.ll(pred(X[va].reshape(-1, len(names))).reshape(-1, 100), y[va])
    bestC = min(Cc, key=Cc.get); par["logistic_l2"] = dict(C=bestC, validation_log_loss=Cc)

    cau_cols = [i for i, n in enumerate(names) if n.startswith("position_pattern")]
    trad_cols = [i for i, n in enumerate(names) if n.startswith(("reverse", "shadow", "pascal", "special_t", "special_s",
                                                                "digit_sum", "head_", "tail_", "prev_count"))]
    nb_cols = [names.index(n) for n in ("frequency_7", "frequency_30", "frequency_365", "days_since_last_appearance",
                                        "consecutive_appearance", "weekday_score")]
    jobs = [("logistic_plain", lambda: wf(M.logistic(1e6))),
            ("logistic_l2", lambda: wf(M.logistic(bestC))),
            ("logistic_l1", lambda: wf(M.logistic(0.001, "l1"), step=365)),
            ("position_pattern_model", lambda: wf(M.logistic(1.0), cols=cau_cols)),
            ("traditional_pattern_model", lambda: wf(M.logistic(1.0), cols=trad_cols)),
            ("poisson_regression", lambda: wf(M.poisson_reg, target=c, step=365)),
            ("negative_binomial", lambda: wf(M.negbin_reg(nb_cols), target=c, step=365)),
            ("random_forest", lambda: wf(M.forest(M.RandomForestClassifier, seed), step=365)),
            ("extra_trees", lambda: wf(M.forest(M.ExtraTreesClassifier, seed), step=365)),
            ("lightgbm", lambda: wf(M.lgbm(grid[best], seed))),
            ("xgboost", lambda: wf(M.xgboost_(seed))),
            ("catboost", lambda: wf(M.catboost_(seed), step=365))]
    for name, job in jobs:
        P[name] = job()
        log.info("%s done %.0fs", name, time.time() - t0)

    cal, calpar = {}, {}
    for k, p in P.items():
        cal[k], calpar[k] = M.platt(p, y, slice(va.start, va.stop)) if k != "baseline_theoretical" else (p, (0, 0))
    # ensemble of one representative per family, weights from validation only
    fam = dict(baseline="baseline_theoretical", frequency="w7_14_30_overlap", bayesian="dirichlet_multinomial",
               position_pattern="position_pattern_model", transition="transition_lag1", gap="survival_gap",
               traditional="traditional_pattern_model", machine_learning="lightgbm", logistic="logistic_l2")
    w, ens = ensemble.fit_weights({k: cal[v] for k, v in fam.items()}, y, va)
    cal["ensemble"] = ens; P["ensemble"] = ens
    log.info("weights %s", w)

    # selection rule, fixed before looking at test
    val = {k: M.ll(v[va], y[va]) for k, v in cal.items()}
    rng = np.random.default_rng(seed)
    res = {}
    for k in cal:
        res[k] = dict(validation_log_loss=val[k],
                      raw_test_log_loss=M.ll(P[k][te], y[te]),
                      raw_test_ece=metrics.ece(M.clip(P[k][te]), y[te]),
                      test=metrics.evaluate(cal[k][te], y[te], counts[te], rng, cfg["monte_carlo"]))
        yrs = {}
        dl = metrics.day_loss(cal[k][te], y[te])[0] - metrics.day_loss(np.full_like(cal[k][te], P0), y[te])[0]
        yr = s["df"].date[te].dt.year.to_numpy()
        for v in np.unique(yr):
            yrs[int(v)] = float(dl[yr == v].mean())
        res[k]["test_d_log_loss_by_year"] = yrs
    log.info("metrics done %.0fs", time.time() - t0)

    # ablation and permutation importance (validation only)
    groups = {"frequency": ("frequency_", "appearance_days", "weighted_", "ewma"), "gap": ("days_since", "average_gap", "max_gap", "gap_std", "consecutive"),
              "transition": ("transition", "co_occ"), "traditional": ("reverse", "shadow", "pascal", "special_t", "special_s", "digit_sum", "head_", "tail_", "prev_count"),
              "position": ("position_",), "weekday": ("weekday",), "prize_group": ("special_prize", "prize_")}
    A, b = X[tr].reshape(-1, len(names)), y[tr].ravel()
    V, vy = X[va].reshape(-1, len(names)).copy(), y[va].ravel()
    base_ll = {}
    abl = {}
    for gname, pref in [("none", ())] + list(groups.items()):
        keep = [i for i, n in enumerate(names) if not (pref and n.startswith(pref))]
        pred = M.logistic(bestC)(A[:, keep], b)
        abl[gname] = M.ll(pred(V[:, keep]), vy)
    pred = M.lgbm(grid[best], seed)(A, b)
    ref = M.ll(pred(V), vy)
    imp = {}
    for i, n in enumerate(names):
        keep = V[:, i].copy(); V[:, i] = rng.permutation(keep)
        imp[n] = M.ll(pred(V), vy) - ref; V[:, i] = keep
    log.info("ablation done %.0fs", time.time() - t0)

    chosen = min(val, key=val.get)
    significant = res[chosen]["test"]["d_log_loss_ci"][1] < 0 and res[chosen]["test"]["d_brier_ci"][1] < 0
    final = chosen if significant else "baseline_theoretical"
    out = dict(splits={k: [str(s["df"].date.iat[v.start].date()), str(s["df"].date.iat[v.stop - 1].date()), v.stop - v.start]
                       for k, v in (("train", tr), ("validation", va), ("test", te))},
               params=par, ensemble_weights=w, calibration=calpar, results=res, ablation_validation_log_loss=abl,
               permutation_importance=imp, best_on_validation=chosen, best_beats_baseline_on_test=bool(significant),
               final_model=final, data_quality=s["quality"], n_features=len(names), feature_names=names)
    np.savez_compressed(data.PROC / "predictions.npz", **{k: v[va.start:].astype(np.float32) for k, v in cal.items()},
                        start=va.start)
    (data.ROOT / "reports").mkdir(exist_ok=True)
    (data.ROOT / "reports/backtest.json").write_text(json.dumps(out, indent=1, default=str))
    return out
