#!/usr/bin/env python3
"""Choose a strategy for each mode on validation, grade it on the untouched test draws,
and freeze the choice in config/strategy.json. Run `python main.py backtest` first."""
import sys, json, logging, hashlib
from datetime import date
from math import comb
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent / "src"))
import numpy as np, pandas as pd, yaml
import data, backtesting, engine, models as M, extended_patterns as ep

ROOT = data.ROOT
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
log = logging.getLogger("xsmb")
WINDOWS = (7, 14, 30, 90, 180, 365)


def longest(x):
    best = cur = 0
    for v in x:
        cur = cur + 1 if v else 0
        best = max(best, cur)
    return best


def grade(picks, occ, counts, k, rng):
    """picks: (days, k). Random baseline is exact for each day given how many distinct numbers came out."""
    rows = np.arange(len(picks))[:, None]
    n_hit = occ[rows, picks].sum(1)
    any_ = n_hit >= 1
    d = occ.sum(1)
    p = np.array([1 - comb(100 - int(x), k) / comb(100, k) for x in d])
    sim = (rng.random((10000, len(p))) < p).sum(1)
    res = dict(days=len(picks), days_hit=int(any_.sum()), rate_hit=float(any_.mean()), rate_miss=float(1 - any_.mean()),
               random_rate=float(p.mean()), p_value=float((1 + (sim >= any_.sum()).sum()) / 10001),
               mean_appearances=float(counts[rows, picks].sum(1).mean()), longest_hit_streak=longest(any_),
               longest_miss_streak=longest(~any_),
               rate_at_least={f"ge{m}": float((n_hit >= m).mean()) for m in range(1, k + 1)},
               windows={str(w): float(any_[-w:].mean()) for w in WINDOWS})
    return res


def main():
    cfg = yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))
    bt = json.loads((ROOT / "reports/backtest.json").read_text(encoding="utf-8"))
    s = backtesting.setup(cfg)
    occ, counts, T = s["occ"], s["counts"], s["T"]
    z = np.load(data.PROC / "predictions.npz"); start = int(z["start"])
    if start != s["va"].start or len(z["ensemble"]) != T - start + 1:
        sys.exit("new draws since the last backtest: run `python main.py backtest` first")
    P = {k: z[k] for k in engine.MODEL_SCORES}
    ext_a, ext_b = ep.walk_scores(s["digits"], occ, start)
    log.info("extended pattern walk-forward done")
    for k, v in (("ext_streak", ext_a), ("ext_recent", ext_b)):
        P[k] = v[start:]
    disc, rules = ep.discover(s["digits"], occ, s["weekdays"][:-1], pd.DatetimeIndex(s["df"].date),
                              s["warm"], s["va"].stop)
    pd.DataFrame(rules).to_csv(ROOT / "reports/rules_extended.csv", index=False, encoding="utf-8-sig")
    log.info("discovery: %s", disc)

    dates = s["df"].date.dt.strftime("%F").tolist()
    spans = {"validation": range(s["va"].start, s["va"].stop), "test": range(s["te"].start, T)}
    rng = np.random.default_rng(cfg["seed"])
    result = {}
    for mode, (label, k) in engine.MODES.items():
        table = {}
        for name in engine.STRATEGIES:
            table[name] = {}
            for span, days in spans.items():
                picks = np.array([engine.select(name, {n: v[t - start] for n, v in P.items()}, occ[:t], k, dates[t])
                                  for t in days])
                table[name][span] = grade(picks, occ[list(days)], counts[list(days)], k, rng)
        # the rule, fixed in advance: best validation hit rate, then most appearances
        best = max((n for n in table if n != "random"),
                   key=lambda n: (table[n]["validation"]["rate_hit"], table[n]["validation"]["mean_appearances"]))
        te = table[best]["test"]
        edge = te["p_value"] < 0.05 / len(engine.MODES) and te["rate_hit"] > te["random_rate"]
        result[mode] = dict(label=label, k=k, chosen=best, edge=bool(edge), theory=engine.set_baseline(k),
                            strategies=table)
        log.info("%s: %s val %.4f test %.4f (random %.4f, p=%.3f)", mode, best,
                 table[best]["validation"]["rate_hit"], te["rate_hit"], te["random_rate"], te["p_value"])

    frozen = dict(
        seed=cfg["seed"],
        hyper=dict(logistic_C=float(bt["params"]["logistic_l2"]["C"]),
                   lightgbm=lgb_params(bt["params"]["lightgbm"]["chosen"])),
        calibration=bt["calibration"], ensemble_weights=bt["ensemble_weights"],
        modes={m: dict(label=r["label"], k=r["k"], strategy=r["chosen"], edge=r["edge"],
                       test=r["strategies"][r["chosen"]]["test"],
                       validation=r["strategies"][r["chosen"]]["validation"]) for m, r in result.items()},
        built=date.today().isoformat(), data_until=str(s["df"].date.iat[-1].date()), discovery=disc,
        test_range=[str(s["df"].date.iat[s["te"].start].date()), str(s["df"].date.iat[T - 1].date())])
    digest = hashlib.sha256(json.dumps([frozen["hyper"], frozen["calibration"], frozen["ensemble_weights"],
                                        [(m, v["strategy"]) for m, v in frozen["modes"].items()]],
                                       sort_keys=True).encode()).hexdigest()[:8]
    frozen["version"] = f"xsmb-2.0-{digest}"
    (ROOT / "config").mkdir(exist_ok=True)
    (ROOT / "config/strategy.json").write_text(json.dumps(frozen, indent=1, ensure_ascii=False), encoding="utf-8")
    (ROOT / "reports/strategy_backtest.json").write_text(json.dumps(result, indent=1, ensure_ascii=False),
                                                         encoding="utf-8")
    log.info("frozen %s", frozen["version"])


def lgb_params(chosen):
    leaves, rounds = (int(x) for x in chosen.replace("leaves", "").replace("rounds", "").split("_"))
    return {"p": dict(num_leaves=leaves, learning_rate=0.01, min_data_in_leaf=2000, lambda_l2=10.0,
                      feature_fraction=0.8), "rounds": rounds}


if __name__ == "__main__":
    main()
