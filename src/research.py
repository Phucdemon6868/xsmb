"""The AI's research room. It evolves strategies all the time and never touches the six locked books.

A strategy = Prediction (which numbers) + Timing (how long to keep them) + Money (how much to stake)
+ Risk (when to stop). Evolution learns on old draws and is scored on the three years after them.
One that beats luck there is registered, frozen, and judged only on draws that did not exist yet, so
no test set is ever used twice. hypotheses.py does the same for rules about single numbers.
"""
import hashlib, json, logging, math
from datetime import datetime, timedelta, timezone
import numpy as np
import autoplay
import hypotheses
log = logging.getLogger("xsmb")
HOLD = VALID = 3 * autoplay.YEAR
FORWARD = 90                              # new draws needed before a registered strategy is judged
FIRST = autoplay.YEAR                     # the first year only warms up the features
METHODS = {"hot7": "Số hay về 7 ngày", "hot30": "Số hay về 30 ngày", "hot90": "Số hay về 90 ngày",
           "cold": "Số ít về", "gan": "Phân tích số gan", "repeat": "Lô rơi", "cycle": "Chu kỳ xuất hiện",
           "conditional": "Xác suất có điều kiện", "markov": "Chuỗi Markov", "bayes": "Bayes",
           "ml": "Machine Learning", "hybrid": "Kết hợp nhiều cách", "mix": "Trọng số do AI tiến hóa",
           "random": "Ngẫu nhiên"}
BETS = {"lo": ("lô", 6), "de": ("đề", 8), "x2": ("xiên 2", 4)}
MONEY = {"fixed": "giữ nguyên tiền", "dynamic": "theo số dư", "martingale": "gấp thếp",
         "anti": "tăng khi thắng", "reverse": "giảm khi thua", "adaptive": "theo kỳ vọng gần đây",
         "skip": "bỏ ngày tín hiệu yếu", "restart": "gấp thếp, đứt chu kỳ thì làm lại"}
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
    def __init__(self, two, train_stop=None):
        self.n = len(two)
        self.train_stop = train_stop or self.n - HOLD - VALID      # fixed once, so a frozen strategy stays frozen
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
    flat = []                                             # replica 0's return per unit, day by day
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
        flat.append(unit[0])
        money, f = g["money"], g["f"]
        if money == "restart":
            s = f * g["m"] ** losses
            broke = (losses > g["cap"]) | (s > bal)          # ladder used up or unaffordable: start again
            losses = np.where(broke, 0, losses)
            s = np.where(broke, f, s)
        elif money == "dynamic":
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
    return {"edge": edge, "yearly": yearly, "mdd": mdd, "ruined": ruined, "final": bal, "bet_days": bet_days, "flat": np.array(flat),
            "random": float(back[1:].sum() / max(staked[1:].sum(), 1e-12))}   # pooled: not biased by stops


def complexity(g):
    return (g["method"] in ("mix", "ml", "hybrid")) * .4 + (g["money"] != "fixed") * .3 + (g["cycle"] != 1) * .2 \
        + (g["sl"] < 1 or bool(g["tp"])) * .1


def pick_skill(world, g, start, stop, replicas, seed=0):
    """The numbers alone: same stake every day, no stops. Money back per đồng, with a 95% interval."""
    r = simulate(world, {**g, "money": "fixed", "f": 0.0001, "sl": 1.0, "tp": 0}, start, stop, replicas, seed)
    half = 1.96 * float(r["flat"].std()) / math.sqrt(len(r["flat"]))
    e = float(r["edge"][0])
    return {"back": round(e, 4), "lo": round(e - half, 4), "hi": round(e + half, 4), "random": round(r["random"], 4)}


def key_of(g):
    """Two strategies with the same key behave the same, so only one of them is ever studied."""
    k = {"method": g["method"], "bet": g["bet"], "k": g["k"], "cycle": g["cycle"], "money": g["money"],
         "f": round(g["f"], 3), "sl": g["sl"], "tp": g["tp"]}
    if g["method"] == "mix":
        k["w"] = [round(v, 1) for v in g["w"]]
    if g["money"] in ("martingale", "anti", "restart"):
        k["m"] = round(g["m"], 1)
    if g["money"] in ("martingale", "restart"):
        k["cap"] = g["cap"]
    if g["money"] == "skip":
        k["q"] = round(g["q"], 1)
    return "s" + hashlib.sha1(json.dumps(k, sort_keys=True).encode()).hexdigest()[:12]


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
    ladder = g["money"] in ("martingale", "restart")
    money = MONEY[g["money"]] + (f" ×{g['m']:.1f} tối đa {g['cap']} lần".replace(".", ",") if ladder else "")
    text = f"{METHODS[g['method']]} · {name} {g['k']} {unit} · {CYCLES[g['cycle']]} · {money}, {g['f'] * 100:.1f}%".replace(".", ",")
    if g["sl"] < 1:
        text += f" · dừng lỗ {round(g['sl'] * 100)}%"
    if g["tp"]:
        text += f" · dừng lãi {round(g['tp'] * 100)}%"
    return text


def fresh_state(n):
    return {"engine": 2, "tried": 0, "unique": 0, "rounds": 0, "train_stop": n - HOLD - VALID, "old_tests": [],
            "forward": [], "rejected": [], "history": [], "population": [], "families": {}, "money": None,
            "hyp": hypotheses.empty()}


def load(path, n):
    if not path.exists():
        return fresh_state(n)
    old = json.loads(path.read_text(encoding="utf-8"))
    if old.get("engine") == 2:
        return old
    # first version: its final tests reused one test set again and again, so they are kept only as history
    state = fresh_state(n)
    state.update({k: old[k] for k in ("tried", "rounds", "rejected", "population", "families")})
    state["old_tests"] = [{k: v for k, v in t.items() if k != "genes"} for t in old["tests"]]
    return state


def evolve(state, world, rng, today, until, seen, pop, generations):
    """One round: evolve on random training windows, check on the three years after training."""
    origin = {}

    def new(make):
        for _ in range(20):
            g, parent = make()
            key = key_of(g)
            if key not in seen:
                break
        seen.add(key)
        state["unique"] += 1
        if parent:
            origin[key] = [f"{name}: {describe_part(parent, f)} → {describe_part(g, f)}"
                           for f, name in (("method", "chọn số"), ("cycle", "nuôi"), ("money", "vào tiền"), ("bet", "kiểu đánh"))
                           if parent[f] != g[f]]
        return g

    def child():
        a, b = best[rng.integers(len(best))], best[rng.integers(len(best))]
        return breed(a, b, rng), a

    people = state["population"] + [new(lambda: (random_genes(rng), None)) for _ in range(pop - len(state["population"]))]
    for gen in range(generations):
        a = int(rng.integers(FIRST, world.train_stop - VALID))          # a different 3-year window each time
        marks = [judge(world, g, a, a + VALID, 30, state["rounds"] * 100 + gen)["score"] for g in people]
        state["tried"] += len(people)
        order = np.argsort(marks)[::-1]
        best = [people[i] for i in order[:pop // 4]]
        if gen < generations - 1:
            people = best + [new(child) for _ in range(pop - len(best) - 10)] \
                + [new(lambda: (random_genes(rng), None)) for _ in range(10)]
    state["population"] = best
    checked = []
    for g in best:
        v = judge(world, g, world.train_stop, world.train_stop + VALID, 200, state["rounds"])
        checked.append((v["score"], describe(g), g, v))
        for family, key in (("method", g["method"]), ("money", g["money"]), ("cycle", str(g["cycle"]))):
            old = state["families"].setdefault(family, {}).get(key)
            if not old or v["score"] > old["score"]:
                state["families"][family][key] = {**v, "text": describe(g)}
    checked.sort(key=lambda c: -c[0])
    frozen = {f["text"] for f in state["forward"]}
    today_taken = any(f["date"] == today for f in state["forward"])          # at most one new one a day
    registered = None
    known = {r[1] for r in state["rejected"]}
    for score, text, g, v in checked:
        good = v["edge"] > 1 and v["p"] < 0.05
        if good and not today_taken and registered is None and text not in frozen:
            registered = text
            state["forward"].append({"date": today, "data_until": until, "index": world.n, "text": text, "genes": g,
                                     "valid": v, "now": None, "verdict": None})
        elif not good and text not in known:
            state["rejected"].append([today, text, v["edge"], round(v["p"], 4), score])
    top = checked[0]
    return {"registered": registered, "best": top[1], "score": top[0], "changed": origin.get(key_of(top[2]), [])}


def describe_part(g, field):
    table = {"method": METHODS, "cycle": CYCLES, "money": MONEY}
    return table[field][g[field]] if field in table else BETS[g[field]][0]


def follow(state, world):
    """Judge registered strategies on draws after their registration, once, at a fixed number of draws."""
    for number, f in enumerate(state["forward"], 1):
        start = f["index"]
        if f["verdict"] is not None or world.n <= start:
            continue
        stop = min(world.n, start + FORWARD)
        r = judge(world, f["genes"], start, stop, 2000, number)
        f["now"] = {**r, "days": stop - start, "pick": pick_skill(world, f["genes"], start, stop, 200, number)}
        if stop - start >= FORWARD:
            f["verdict"] = bool(r["edge"] > 1 and r["p"] < 0.05 / len(state["forward"]))


def run(path, df, cols, today, rounds=1, budget=250, pop=40, generations=5):
    two = np.array([[int(v[-2:]) for v in row] for row in df[cols].values])
    weekday = df.date.dt.dayofweek.to_numpy()
    until = df.date.iloc[-1].strftime("%F")
    state = load(path, len(two))
    seen_file = path.with_name("research_seen.txt")                # the memory: one line per idea already studied
    seen = set(seen_file.read_text(encoding="utf-8").split()) if seen_file.exists() else set()
    before = set(seen)
    world = World(two, state["train_stop"])
    real = hypotheses.Draws(two, weekday)
    for _ in range(rounds):
        state["rounds"] += 1
        rng = np.random.default_rng([int(today.replace("-", "")), state["rounds"]])
        h = state["hyp"]
        old = {k: h[k] for k in ("unique", "stage1", "stage2")}
        unique = state["unique"]
        note = evolve(state, world, rng, today, until, seen, pop, generations)
        hypotheses.search(h, real, seen, rng, budget, today, until)
        state["history"].append({"at": datetime.now(timezone(timedelta(hours=7))).isoformat(timespec="minutes"),
                                 "until": until, "round": state["rounds"], "strategies": state["unique"] - unique,
                                 **{k: h[k] - old[k] for k in old}, **note})
        state["history"] = state["history"][-400:]
    follow(state, world)
    hypotheses.follow(state["hyp"], real)
    if not state["hyp"]["calibration"]:
        state["hyp"]["calibration"] = hypotheses.calibrate(real, today)
    if not state["money"]:
        state["money"] = money_study()
    state["conditional"], state["bias"] = hypotheses.conditional(real), hypotheses.bias(real)
    state["updated"], state["until"], state["draws"], state["weights"] = today, until, len(two), WEIGHTS
    if seen - before:
        with seen_file.open("a", encoding="utf-8", newline="\n") as out:
            out.write("".join(k + "\n" for k in sorted(seen - before)))
    path.write_text(json.dumps(state, ensure_ascii=False, separators=(",", ":")) + "\n", encoding="utf-8", newline="\n")
    return state


def money_study(replicas=200000, seed=11):
    """One lô number a day for a year on a fair lottery, base stake 1% of the starting capital."""
    base, cap = 0.01, 7
    ladders = [("hold", "Gấp thếp: thiếu tiền thì dồn hết, hết thang vẫn giữ mức cao nhất"),
               ("restart", "Gấp thếp: thiếu tiền hoặc hết thang thì quay về mức đầu")]
    plans = [("fixed", "Giữ nguyên tiền", base), *[(k, v, base) for k, v in ladders],
             ("restart", "Gấp thếp mức đầu chỉ 0,1% vốn, hết thang thì về mức đầu", 0.001),
             ("dynamic", "Theo số dư", base), ("anti", "Tăng khi thắng", base), ("reverse", "Giảm khi thua", base),
             ("adaptive", "Theo kỳ vọng gần đây", base)]
    out = []
    for money, label, base in plans:
        rng = np.random.default_rng(seed)                  # every plan meets the same draws
        bal = np.ones(replicas)
        losses, wins, trail = np.zeros(replicas, int), np.zeros(replicas, int), np.ones(replicas)
        staked, back = np.zeros(replicas), np.zeros(replicas)
        broke, failed, short, half = (np.zeros(replicas, bool) for _ in range(4))
        for _ in range(autoplay.YEAR):
            unit = rng.binomial(27, 0.01, replicas) * (autoplay.LO_PAY / autoplay.LO_PRICE)
            alive = bal >= base                            # "cháy vốn": less than one base stake left
            need = base * 2.0 ** np.minimum(losses, cap)
            if money == "hold":
                short |= alive & (need > bal)
                s = need
            elif money == "restart":
                stop = (losses > cap) | (base * 2.0 ** np.minimum(losses, cap) > bal)
                short |= alive & (need > bal)
                losses = np.where(stop, 0, losses)
                s = base * 2.0 ** losses
            else:
                s = {"fixed": lambda: np.full(replicas, base), "dynamic": lambda: base * bal,
                     "anti": lambda: base * 2.0 ** np.minimum(wins, 3),
                     "reverse": lambda: base * 0.7 ** np.minimum(losses, 5),
                     "adaptive": lambda: np.where(trail > 1, base, base / 4)}[money]()
            s = np.minimum(s, bal) * alive
            bal += s * (unit - 1)
            staked += s
            back += s * unit
            broke |= bal < base
            half |= bal <= 0.5
            losses = np.where(unit < 1, losses + 1, 0)     # any hit sends the stake back to the start
            wins = np.where(unit > 1, wins + 1, 0)
            failed |= losses > cap                         # "đứt chu kỳ": 8 misses in a row
            trail = 0.97 * trail + 0.03 * unit
        out.append({"label": label, "ladder": money in ("hold", "restart"), "base": base, "replicas": replicas,
                    "staked": float(staked.mean()), "back": float(back.sum() / staked.sum()), "final": float(bal.mean()),
                    "win": float((bal > 1).mean()), "half": float(half.mean()), "broke": float(broke.mean()),
                    "failed": float(failed.mean()), "short": float(short.mean())})
    return out


def waiting():
    """Chance of at least one hit while keeping the same pick for several days (fair lottery)."""
    rows = [("Lô 1 số", 1 - 0.99 ** 27), ("Đề 1 số", 0.01), ("Đề 8 số", 0.08), ("Xiên 2 (1 cặp)", 1 - 2 * 0.99 ** 27 + 0.98 ** 27)]
    return [{"label": name, "days": [1 - (1 - p) ** d for d in (1, 3, 7, 15)]} for name, p in rows]


def summary(state):
    """What the web page needs; the full record stays in data/research.json."""
    h = state["hyp"]
    old = state["old_tests"]
    strip = lambda f: {k: v for k, v in f.items() if k not in ("genes", "index")}
    return {"engine": 2, "updated": state["updated"], "until": state["until"], "draws": state["draws"], "rounds": state["rounds"],
            "strategies": {"evaluations": state["tried"], "unique": state["unique"], "rejected": len(state["rejected"]),
                           "registered": len(state["forward"]),
                           "confirmed": sum(f["verdict"] is True for f in state["forward"]),
                           "forward": [strip(f) for f in state["forward"][-6:]][::-1],
                           "failed": state["rejected"][-5:][::-1], "old": len(old),
                           "old_top": sorted(old, key=lambda t: -t["score"])[:3]},
            "hypotheses": {**{k: h[k] for k in ("generated", "unique", "small", "stage1", "stage2", "strict", "calibration", "best")},
                           "registered": len(h["registered"]),
                           "confirmed": sum(r["verdict"] is True for r in h["registered"]),
                           "waiting": [{k: r[k] for k in ("date", "text", "sign", "n", "hits", "verdict")}
                                       for r in h["registered"][-6:]][::-1],
                           "need": hypotheses.MIN_NEW},
            "conditional": state["conditional"], "bias": state["bias"], "money": state["money"], "waiting": waiting(),
            "history": state["history"][-10:][::-1], "families": state["families"], "weights": state["weights"],
            "labels": {"method": METHODS, "money": MONEY, "cycle": {str(k): v for k, v in CYCLES.items()}}}
