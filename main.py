#!/usr/bin/env python3
"""python main.py update | backtest | research | predict | all"""
import sys, json, logging
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent / "src"))
import numpy as np, yaml
import data, backtesting, prediction

ROOT = data.ROOT
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s",
                    handlers=[logging.StreamHandler(), logging.FileHandler(ROOT / "reports/run.log", encoding="utf-8")])


def research(s, cfg):
    import randomness_tests, transition_matrix, traditional_patterns, discovery
    rng = np.random.default_rng(cfg["seed"])
    rt = randomness_tests.run(s["two"], s["counts"], s["occ"], s["digits"], s["df"].date,
                              s["weekdays"][:-1], rng)
    logging.info("randomness tests done")
    summ, top = transition_matrix.run(s["occ"], s["va"].stop)
    top.to_csv(ROOT / "reports/transition_rules.csv", index=False)
    trad = traditional_patterns.evaluate(s["df"], s["two"], s["occ"], s["va"].stop, rng)
    trad.to_csv(ROOT / "reports/traditional_rules.csv", index=False)
    logging.info("traditional rules done")
    disc, prof = discovery.run(s, cfg["null_simulations"], cfg["seed"])
    (ROOT / "reports/pattern_profiles.json").write_text(json.dumps(prof, indent=1))
    occ = s["occ"]
    base = dict(empirical_train=float(occ[s["tr"]].mean()), empirical_all=float(occ.mean()),
                mean_count=float(s["counts"].mean()), at_least_twice=float((s["counts"] >= 2).mean()),
                special=float(1 / 100))
    (ROOT / "reports/research.json").write_text(json.dumps(
        dict(baseline=base, randomness=rt, transitions=summ, position_patterns=disc), indent=1))
    logging.info("research done")


def main(cmd="all"):
    cfg = yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))
    if cmd == "update":
        data.update_remote(cfg["remote_csv"])
        df, q = data.load(); data.export(df); print(json.dumps(q, indent=1)); return
    if cmd in ("all", "backtest"):
        data.export(data.load()[0])
        backtesting.run(cfg)
    if cmd in ("all", "research", "predict"):
        s = backtesting.setup(cfg)
        if cmd in ("all", "research"):
            research(s, cfg)
        if cmd in ("all", "predict"):
            bt = json.loads((ROOT / "reports/backtest.json").read_text(encoding="utf-8"))
            # refuse to reuse predictions computed before the newest draw
            z = np.load(data.PROC / "predictions.npz")
            if len(z["baseline_theoretical"]) + int(z["start"]) != s["T"] + 1:
                sys.exit("new draws since the last backtest: run `python main.py backtest` first")
            prediction.predict(s, bt, cfg)


if __name__ == "__main__":
    main(*sys.argv[1:2])
