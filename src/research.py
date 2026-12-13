"""The AI's research room. It evolves strategies all the time and never touches the six locked books.

A strategy = Prediction (which numbers) + Timing (how long to keep them) + Money (how much to stake)
+ Risk (when to stop). Evolution learns on old draws, is scored on the next three years, and only the
best few are then tested on the last three years against random numbers played exactly the same way.
Only those that already beat luck on the middle years may use the last three. Everything is kept,
passed or failed, and every final test raises the bar for the next one.
"""
import json, logging, math
import numpy as np
import autoplay

log = logging.getLogger("xsmb")
HOLD = VALID = 3 * autoplay.YEAR
FIRST = autoplay.YEAR                     # the first year only warms up the features
METHODS = {"hot7": "Số hay về 7 ngày", "hot30": "Số hay về 30 ngày", "hot90": "Số hay về 90 ngày",
           "cold": "Số ít về", "gan": "Phân tích số gan", "repeat": "Lô rơi", "cycle": "Chu kỳ xuất hiện",
           "conditional": "Xác suất có điều kiện", "markov": "Chuỗi Markov", "bayes": "Bayes",
           "ml": "Machine Learning", "hybrid": "Kết hợp nhiều cách", "mix": "Trọng số do AI tiến hóa",
           "random": "Ngẫu nhiên"}
BETS = {"lo": ("lô", 6), "de": ("đề", 8), "x2": ("xiên 2", 4)}
MONEY = {"fixed": "giữ nguyên tiền", "dynamic": "theo số dư", "martingale": "gấp thếp",
         "anti": "tăng khi thắng", "reverse": "giảm khi thua", "adaptive": "theo kỳ vọng gần đây",
         "skip": "bỏ ngày tín hiệu yếu"}
CYCLES = {1: "trong ngày", 3: "nuôi 2–3 ngày", 7: "nuôi 4–7 ngày", 15: "nuôi 8–15 ngày", 0: "chu kỳ tự quyết"}
WEIGHTS = {"expect": .30, "beat": .25, "stable": .15, "drawdown": .15, "ruin": .10, "simple": .05}
PAIRS = autoplay.PAIRS


# ---------- AI Prediction --------------------------------------------------------
def scores(two, train_stop):
    """method -> (days, 100) score using earlier draws only; plus the feature cube for evolved mixes."""
    days = len(two)
    x, raw = autoplay.features(two)
    x, raw = x[:days], {k: v[:days] for k, v in raw.items()}
    count = autoplay.counts_of(two)
    present = count > 0
    out = {k: raw[k] for k in ("hot7", "hot30", "hot90", "gan", "repeat")}
    out["cold"] = -raw["hot30"]
    out["markov"] = raw["follow"]
    cycle, cond, bayes = (np.zeros((days, 100)) for _ in range(3))
    seen, n_after, hit_after, post, weight = np.zeros(100), np.zeros((2, 100)), np.zeros((2, 100)), np.zeros(100), 0.0
    col = np.arange(100)
    for t in range(days):
        gap = max(t, 1) / np.maximum(seen, 1)
        cycle[t] = -np.abs(raw["gan"][t] / gap - 1)               # close to its usual return time
        if t:
            y = present[t - 1].astype(int)
            cond[t] = (hit_after[y, col] + 24) / (n_after[y, col] + 100)
        bayes[t] = (post + 0.24 * 50) / (weight + 50)             # recent evidence counts more
        if t:
            y = present[t - 1].astype(int)
            n_after[y, col] += 1
            hit_after[y, col] += present[t]
        seen += present[t]
        post, weight = post * 0.995 + present[t], weight * 0.995 + 1
    out.update(cycle=cycle, conditional=cond, bayes=bayes)
    # machine learning: logistic regression, fitted on the training years only
    a = x[FIRST:train_stop].reshape(-1, x.shape[2])[::3]
    y = present[FIRST:train_stop].reshape(-1)[::3].astype(float)
    a = np.hstack([np.ones((len(a), 1)), a])
    w = np.zeros(a.shape[1])
    for _ in range(8):
        p = 1 / (1 + np.exp(-a @ w))
        w += np.linalg.solve((a * (p * (1 - p))[:, None]).T @ a + np.eye(len(w)), a.T @ (y - p) - w)
    out["ml"] = x @ w[1:].astype(np.float32)
    out["hybrid"] = sum(np.argsort(np.argsort(out[k], axis=1), axis=1) for k in ("hot30", "hot90", "bayes", "markov", "ml", "cycle"))
    return out, x, count


class World:
    def __init__(self, two):
        self.n = len(two)
        self.train_stop = self.n - HOLD - VALID
        self.special = two[:, 0]
        self.sc, self.x, self.count = scores(two, self.train_stop)
        self.noise = np.random.default_rng(3).random((self.n, 100)) * 1e-6
        self.cache = {}

    def ranks(self, g):
        """Top 8 numbers per day and how strong the day's signal is."""
        key = g["method"] if g["method"] != "mix" else tuple(g["w"])
        if key not in self.cache:
            if g["method"] == "random":
                s = np.random.default_rng(99).random((self.n, 100))
            elif g["method"] == "mix":
                s = self.x @ np.array(g["w"], np.float32)
            else:
                s = self.sc[g["method"]].astype(float)
            s = s + self.noise
            top = np.argsort(-s, axis=1)[:, :8]
            z = (s[np.arange(self.n), top[:, 0]] - s.mean(axis=1)) / (s.std(axis=1) + 1e-9)
            if len(self.cache) > 60:
                self.cache.clear()
            self.cache[key] = (top, z)
        return self.cache[key]


# ---------- Timing + Money + Risk ------------------------------------------------
def simulate(world, g, start, stop, replicas, seed=0):
    """Play draws [start, stop). Replica 0 uses the strategy's numbers, the others random numbers,
    with the same timing, money and risk rules."""
    rng = np.random.default_rng(seed)
    top, z = world.ranks(g)
    signal = z >= np.quantile(z[FIRST:world.train_stop], g["q"]) if g["money"] == "skip" else None
    n = replicas + 1
    nums = np.zeros((n, 8), int)
    age, new = np.zeros(n, int), np.ones(n, bool)
    bal, peak, mdd = np.full(n, 1.0), np.full(n, 1.0), np.zeros(n)
    losses, wins, live = np.zeros(n, int), np.zeros(n, int), np.ones(n, bool)
    trail = np.ones(n)                                    # smoothed recent return, for "adaptive"
    staked, back = np.zeros(n), np.zeros(n)
    years = math.ceil((stop - start) / autoplay.YEAR)
    ys, yb = np.zeros((years, n)), np.zeros((years, n))
    ruined, bet_days = np.zeros(n, bool), 0
    limit, k, kind = g["cycle"] or 15, g["k"], g["bet"]
    for t in range(start, stop):
        fresh = np.flatnonzero(new)
        if len(fresh):
            nums[fresh] = np.argsort(rng.random((len(fresh), 100)), axis=1)[:, :8]
            if new[0]:
                nums[0] = top[t]
            age[fresh] = 0
        count = world.count[t]
        if kind == "lo":
            unit = count[nums[:, :k]].mean(axis=1) * (autoplay.LO_PAY / autoplay.LO_PRICE)
        elif kind == "de":
            unit = (nums[:, :k] == world.special[t]).mean(axis=1) * autoplay.DE_PAY
        else:
            unit = sum((count[nums[:, a]] > 0) & (count[nums[:, b]] > 0) for a, b in PAIRS[:k]) * (autoplay.X2_PAY / k)
        money, f = g["money"], g["f"]
        if money == "dynamic":
            s = f * bal
        elif money == "martingale":
            s = f * g["m"] ** np.minimum(losses, g["cap"])
        elif money == "anti":
            s = f * g["m"] ** np.minimum(wins, 3)
        elif money == "reverse":
            s = f * 0.7 ** np.minimum(losses, 5)
        elif money == "adaptive":
            s = np.where(trail > 1, f, f / 4)
        else:
            s = np.full(n, f)
        s = np.minimum(s, bal) * (live & ~ruined)
        if signal is not None and not signal[t]:
            s = s * 0
        bal = bal + s * (unit - 1)
        staked += s
        back += s * unit
        y = (t - start) // autoplay.YEAR
        ys[y] += s
        yb[y] += s * unit
        bet_days += bool(s[0] > 0)
        peak = np.maximum(peak, bal)
        mdd = np.maximum(mdd, 1 - bal / peak)
        won = unit > 0
        losses = np.where(unit < 1, losses + 1, 0)
        wins = np.where(unit > 1, wins + 1, 0)
        trail = 0.97 * trail + 0.03 * unit
        ruined |= bal < 0.01
        if g["sl"] < 1:
            live &= bal > 1 - g["sl"]
        if g["tp"]:
            live &= bal < 1 + g["tp"]
        age += 1
        new = won | (age >= limit)                        # "nuôi": keep the numbers until they hit
        if not g["cycle"] and t + 1 < stop and nums[0, 0] not in world.ranks(g)[0][t + 1]:
            new = np.ones(n, bool)                        # own cycle: drop them when they fall out of favour
    with np.errstate(invalid="ignore", divide="ignore"):
        edge = np.where(staked > 0, back / np.maximum(staked, 1e-12), 1.0)
        yearly = np.where(ys > 0, yb / np.maximum(ys, 1e-12), 1.0)
    return {"edge": edge, "yearly": yearly, "mdd": mdd, "ruined": ruined, "final": bal, "bet_days": bet_days,
            "random": float(back[1:].sum() / max(staked[1:].sum(), 1e-12))}   # pooled: not biased by stops


def complexity(g):
    return (g["method"] in ("mix", "ml", "hybrid")) * .4 + (g["money"] != "fixed") * .3 + (g["cycle"] != 1) * .2 \
        + (g["sl"] < 1 or bool(g["tp"])) * .1


def judge(world, g, start, stop, replicas, seed=0):
    r = simulate(world, g, start, stop, replicas, seed)
    e, others = float(r["edge"][0]), r["edge"][1:]
    p = (int((others >= e).sum()) + 1) / (replicas + 1)
    parts = {"expect": min(max((e - 0.8) / 0.4, 0), 1), "beat": 1 - p,
             "stable": float((r["yearly"][:, 0] > np.median(r["yearly"][:, 1:], axis=1)).mean()),
             "drawdown": 1 - float(r["mdd"][0]), "ruin": 1 - float(r["ruined"][1:].mean()), "simple": 1 - complexity(g)}
    score = sum(WEIGHTS[k] * v for k, v in parts.items())
    if r["bet_days"] < (stop - start) * 0.1:              # sitting out is not a strategy to rank
        score = 0.0
    return {"score": round(score, 4), "edge": round(e, 4), "random": round(r["random"], 4), "p": p,
            "mdd": round(float(r["mdd"][0]), 3), "ruin": round(float(r["ruined"][1:].mean()), 3),
            "final": round(float(r["final"][0]), 3), "stable": round(parts["stable"], 2)}


# ---------- AI Evolution Engine ----------------------------------------------------
def random_genes(rng):
    bet = list(BETS)[rng.integers(3)]
    return {"method": list(METHODS)[rng.integers(len(METHODS))], "w": [round(float(v), 2) for v in rng.normal(0, 1, 7)],
            "bet": bet, "k": int(rng.integers(1, BETS[bet][1] + 1)), "cycle": int(rng.choice(list(CYCLES))),
            "money": list(MONEY)[rng.integers(len(MONEY))], "f": round(float(math.exp(rng.uniform(math.log(.003), math.log(.05)))), 4),
            "m": round(float(rng.uniform(1.2, 2.2)), 2), "cap": int(rng.integers(2, 8)), "q": round(float(rng.uniform(.3, .85)), 2),
            "sl": float(rng.choice([1.0, 1.0, .1, .15, .25, .5])), "tp": float(rng.choice([0, 0, .1, .2, .3]))}


def breed(a, b, rng):
    child = {k: (a if rng.random() < .5 else b)[k] for k in a}
    fresh = random_genes(rng)
    for k in rng.choice(list(child), 2, replace=False):
        if k not in ("bet", "k"):
            child[k] = fresh[k]
    if rng.random() < .15:
        child["bet"], child["k"] = fresh["bet"], fresh["k"]
    child["k"] = min(child["k"], BETS[child["bet"]][1])
    return child


def describe(g):
    name, unit = BETS[g["bet"]][0], "cặp" if g["bet"] == "x2" else "số"
    money = MONEY[g["money"]] + (f" ×{g['m']:.1f} tối đa {g['cap']} lần".replace(".", ",") if g["money"] == "martingale" else "")
    text = f"{METHODS[g['method']]} · {name} {g['k']} {unit} · {CYCLES[g['cycle']]} · {money}, {g['f'] * 100:.1f}%".replace(".", ",")
    if g["sl"] < 1:
        text += f" · dừng lỗ {round(g['sl'] * 100)}%"
    if g["tp"]:
        text += f" · dừng lãi {round(g['tp'] * 100)}%"
    return text


def run(path, df, cols, today, rounds=1, pop=40, generations=5):
    two = np.array([[int(v[-2:]) for v in row] for row in df[cols].values])
    world = World(two)
    state = json.loads(path.read_text(encoding="utf-8")) if path.exists() else \
        {"tried": 0, "rounds": 0, "earlier": 0, "tests": [], "rejected": [], "log": [], "population": [], "families": {}}
    for _ in range(rounds):
        state["rounds"] += 1
        rng = np.random.default_rng([int(today.replace("-", "")), state["rounds"]])
        people = state["population"] + [random_genes(rng) for _ in range(pop - len(state["population"]))]
        for gen in range(generations):
            a = int(rng.integers(FIRST, world.train_stop - VALID))          # a different 3-year window each time
            marks = [judge(world, g, a, a + VALID, 30, state["rounds"] * 100 + gen)["score"] for g in people]
            state["tried"] += len(people)
            order = np.argsort(marks)[::-1]
            best = [people[i] for i in order[:pop // 4]]
            if gen < generations - 1:
                people = best + [breed(best[rng.integers(len(best))], best[rng.integers(len(best))], rng)
                                 for _ in range(pop - len(best) - 10)] + [random_genes(rng) for _ in range(10)]
        state["population"] = best
        # validation: the next three years
        tested = {t["text"] for t in state["tests"]}
        checked = []
        for g in best:
            v = judge(world, g, world.train_stop, world.train_stop + VALID, 200, state["rounds"])
            checked.append((v["score"], describe(g), g, v))
            for family, key in (("method", g["method"]), ("money", g["money"]), ("cycle", str(g["cycle"]))):
                old = state["families"].setdefault(family, {}).get(key)
                if not old or v["score"] > old["score"]:
                    state["families"][family][key] = {**v, "text": describe(g)}
        # final test: only for a new one that made money and beat luck on the middle years
        fresh = sorted((c for c in checked if c[1] not in tested), key=lambda c: -c[0])
        good = [c for c in fresh if c[3]["edge"] > 1 and c[3]["p"] < 0.05][:2]
        known = {r[1] for r in state["rejected"]}
        state["rejected"] += [[today, c[1], c[3]["edge"], round(c[3]["p"], 4), c[0]] for c in fresh
                              if c not in good and c[1] not in known]
        passed = 0
        for _, text, g, v in good:
            number = state["earlier"] + len(state["tests"]) + 1
            replicas = int(min(max(2000, 25 * number), 40000))
            h = judge(world, g, world.n - HOLD, world.n, replicas, number)
            ok = bool(h["edge"] > 1 and h["p"] < 0.05 / number and h["stable"] >= 0.99)
            passed += ok
            state["tests"].append({"date": today, "text": text, "valid": v["score"], **h, "passed": ok, "genes": g})
        state["log"].append({"date": today, "tried": state["tried"], "tested": len(good), "passed": passed})
    state["updated"], state["weights"] = today, WEIGHTS
    path.write_text(json.dumps(state, ensure_ascii=False, separators=(",", ":")) + "\n", encoding="utf-8", newline="\n")
    return state


def money_study(replicas=20000, seed=11):
    """One lô number a day for a year on a fair lottery, 1% of the capital to start, under each way of staking."""
    rng = np.random.default_rng(seed)
    hits = rng.binomial(27, 0.01, (autoplay.YEAR, replicas)) * (autoplay.LO_PAY / autoplay.LO_PRICE)
    out = []
    for money, label in MONEY.items():
        if money == "skip":
            continue
        bal, low = np.ones(replicas), np.ones(replicas)
        losses, wins, trail, staked = np.zeros(replicas, int), np.zeros(replicas, int), np.ones(replicas), np.zeros(replicas)
        for unit in hits:
            s = {"fixed": np.full(replicas, .01), "dynamic": .01 * bal, "martingale": .01 * 2.0 ** np.minimum(losses, 7),
                 "anti": .01 * 2.0 ** np.minimum(wins, 3), "reverse": .01 * 0.7 ** np.minimum(losses, 5),
                 "adaptive": np.where(trail > 1, .01, .0025)}[money]
            s = np.minimum(s, bal) * (bal >= 0.01)
            bal = bal + s * (unit - 1)
            staked += s
            low = np.minimum(low, bal)
            losses = np.where(unit < 1, losses + 1, 0)
            wins = np.where(unit > 1, wins + 1, 0)
            trail = 0.97 * trail + 0.03 * unit
        out.append({"label": label, "staked": float(staked.mean()), "final": float(bal.mean()),
                    "win": float((bal > 1).mean()), "half": float((low <= 0.5).mean()), "ruin": float((bal < 0.01).mean())})
    return out


def waiting():
    """Chance of at least one hit while keeping the same pick for several days (fair lottery)."""
    rows = [("Lô 1 số", 1 - 0.99 ** 27), ("Đề 1 số", 0.01), ("Đề 8 số", 0.08), ("Xiên 2 (1 cặp)", 1 - 2 * 0.99 ** 27 + 0.98 ** 27)]
    return [{"label": name, "days": [1 - (1 - p) ** d for d in (1, 3, 7, 15)]} for name, p in rows]


def summary(state):
    """What the web page needs; the full history stays in data/research.json."""
    tests = [{k: v for k, v in t.items() if k != "genes"} for t in state["tests"]]
    return {"updated": state["updated"], "rounds": state["rounds"], "tried": state["tried"], "tests": len(tests) + state["earlier"],
            "passed": sum(t["passed"] for t in tests), "rejected": len(state["rejected"]),
            "top": sorted(tests, key=lambda t: -t["score"])[:6], "failed": state["rejected"][-6:][::-1],
            "families": state["families"], "labels": {"method": METHODS, "money": MONEY, "cycle": {str(k): v for k, v in CYCLES.items()}},
            "money": money_study(), "waiting": waiting(), "weights": state["weights"]}
