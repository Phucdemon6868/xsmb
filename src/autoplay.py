"""AI trial with virtual money. No real money, no promise of winning.

Six books with a LOCKED configuration record tickets forward, one day at a time. Each has a twin that
picks numbers at random with the same stakes. Number-picking models are compared with random on draws
the evolved model never saw. If nothing beats random, the verdict is: do not bet.
"""
import json, logging, zlib
from datetime import date, datetime, timedelta, timezone
import numpy as np

log = logging.getLogger("xsmb")
START = 10_000_000
YEAR = 365
HOLDOUT = 3 * YEAR
LO_PRICE, LO_PAY, DE_PAY, X2_PAY = 23000, 80000, 99, 17
PAY = {"de": 99, "de1": 99, "cang": 980, "x2": 17, "x3": 65, "x4": 250}
PAIRS = [(0, 1), (0, 2), (0, 3), (1, 2)]
# lô: 1 point per number; đề and xiên: fixed money per ticket. Stops are relative to the starting capital.
BOOKS = {
    "safe":     dict(name="AI Thận trọng", budget=50_000,  lo=1, de=4, x2=0, de_stake=6000, x2_stake=0,     sl=.10, tp=.10),
    "balanced": dict(name="AI Cân bằng",   budget=100_000, lo=3, de=6, x2=0, de_stake=5000, x2_stake=0,     sl=.15, tp=.20),
    "risky":    dict(name="AI Liều",       budget=150_000, lo=3, de=8, x2=2, de_stake=6000, x2_stake=16000, sl=.25, tp=.30),
    "lo_safe":  dict(name="Lô Thận trọng", budget=50_000,  lo=2, de=0, x2=0, de_stake=0,    x2_stake=0,     sl=.10, tp=.10),
    "lo":       dict(name="Lô Cân bằng",   budget=100_000, lo=3, de=0, x2=2, de_stake=0,    x2_stake=15000, sl=.15, tp=.20),
    "lo_risky": dict(name="Lô Liều",       budget=150_000, lo=4, de=0, x2=3, de_stake=0,    x2_stake=19000, sl=.25, tp=.30),
}
MODELS = {"evo": "AI Evolution", "random": "Random (ngẫu nhiên)", "hot7": "Hot 7 ngày", "hot30": "Hot 30 ngày",
          "hot90": "Hot 90 ngày", "hot200": "Hot 200 ngày", "cold": "Cold (ít về 30 ngày)", "gan": "Gan (lâu chưa về)",
          "repeat": "Lô rơi", "hybrid": "Hybrid (kết hợp)"}
FEATURES = ["hot7", "hot30", "hot90", "hot200", "gan", "repeat", "follow"]


def stake_of(c):
    return c["lo"] * LO_PRICE + c["de"] * c["de_stake"] + c["x2"] * c["x2_stake"]


# ---------- features and number-picking models ----------------------------------
def counts_of(two):
    n = np.zeros((len(two), 100))
    np.add.at(n, (np.repeat(np.arange(len(two)), 27), two.ravel()), 1)
    return n


def features(two):
    """days+1 x 100 x features, each using earlier draws only (the last row is for the next draw)."""
    days, count = len(two), counts_of(two)
    present = count > 0
    cum = np.vstack([np.zeros(100), np.cumsum(count, axis=0)])
    raw = {k: np.zeros((days + 1, 100)) for k in FEATURES}
    last, follow, seen = np.full(100, -1), np.zeros((100, 100)), np.zeros(100)
    for t in range(days + 1):
        for w in (7, 30, 90, 200):
            raw[f"hot{w}"][t] = cum[t] - cum[max(0, t - w)]
        raw["gan"][t] = t - last
        if t:
            raw["repeat"][t] = count[t - 1]
            y = present[t - 1]
            raw["follow"][t] = follow[y].sum(axis=0) / max(seen[y].sum(), 1)
        if t < days:
            if t:
                follow[present[t - 1]] += present[t]
                seen[present[t - 1]] += 1
            last[present[t]] = t
    x = np.stack([raw[k] for k in FEATURES], axis=2).astype(np.float32)
    x -= x.mean(axis=1, keepdims=True)
    x /= x.std(axis=1, keepdims=True) + 1e-9
    return x, raw


def top8(score, seed=3):
    score = score + np.random.default_rng(seed).random(score.shape) * 1e-6       # break ties fairly
    return np.argsort(-score, axis=1)[:, :8]


def evolve_weights(x, count, stop, seed=7, pop=40, generations=25):
    """AI Evolution: weights over the features, fitted only on draws before `stop`."""
    rng = np.random.default_rng(seed)
    train, hits = x[YEAR:stop], count[YEAR:stop]
    rows = np.arange(len(hits))[:, None]

    def fitness(w):
        score = train @ w.astype(np.float32)
        best = np.argpartition(-score, 3, axis=1)[:, :3]
        return hits[rows, best].sum()

    people = rng.normal(0, 1, (pop, len(FEATURES)))
    for gen in range(generations):
        order = np.argsort([-fitness(w) for w in people])
        parents = people[order[:pop // 4]]
        if gen == generations - 1:
            break
        a, b = parents[rng.integers(len(parents), size=(2, pop - len(parents)))]
        child = np.where(rng.random(a.shape) < 0.5, a, b) + rng.normal(0, 0.3, a.shape)
        people = np.vstack([parents, child])
    return [round(float(v), 4) for v in parents[0]]


def model_scores(x, raw, weights):
    days = x.shape[0]
    rank = lambda a: np.argsort(np.argsort(a, axis=1), axis=1)
    out = {"evo": x @ np.array(weights, np.float32), "random": np.random.default_rng(11).random((days, 100)),
           "cold": -raw["hot30"], "gan": raw["gan"], "repeat": raw["repeat"],
           "hybrid": sum(rank(raw[k]) for k in FEATURES).astype(float)}
    out.update({k: raw[k] for k in ("hot7", "hot30", "hot90", "hot200")})
    return out


# ---------- money ----------------------------------------------------------------
def returns(c, picks, count, special):
    """Money back per day for one book's configuration."""
    rows = np.arange(len(picks))[:, None]
    back = count[rows, picks[:, :c["lo"]]].sum(axis=1) * LO_PAY
    if c["de"]:
        back += (picks[:, :c["de"]] == special[:, None]).sum(axis=1) * c["de_stake"] * DE_PAY
    for a, b in PAIRS[:c["x2"]]:
        r = rows[:, 0]
        back += ((count[r, picks[:, a]] > 0) & (count[r, picks[:, b]] > 0)) * c["x2_stake"] * X2_PAY
    return back


def with_stops(pnl, c):
    """pnl: paths x days. Freeze each path after it touches a stop. Returns (balance, stopped_at)."""
    bal = START + np.cumsum(pnl, axis=1)
    hit = (bal <= START * (1 - c["sl"]) + 1e-6) | (bal >= START * (1 + c["tp"]) - 1e-6)
    any_ = hit.any(axis=1)
    first = np.where(any_, hit.argmax(axis=1), pnl.shape[1])
    days = np.arange(pnl.shape[1])
    frozen = bal[np.arange(len(bal)), np.minimum(first, pnl.shape[1] - 1)]
    bal = np.where(days[None, :] > first[:, None], frozen[:, None], bal)
    return bal, first


def chances(c, fair_back, rng, paths=20000):
    """Probabilities under a fair lottery, the stops applied."""
    pnl = fair_back[rng.integers(0, len(fair_back), (paths, YEAR))] - stake_of(c)
    bal, first = with_stops(pnl, c)
    peak = np.maximum.accumulate(np.maximum(bal, START), axis=1)
    live = np.arange(YEAR)[None, :] <= first[:, None]
    run, longest = np.zeros(paths), np.zeros(paths)
    for t in range(YEAR):
        run = np.where(live[:, t] & (pnl[:, t] < 0), run + 1, 0)
        longest = np.maximum(longest, run)
    low, end = bal.min(axis=1), bal[:, -1]
    free = START + pnl.sum(axis=1)
    return {"profit": {str(d): float((bal[:, d - 1] > START).mean()) for d in (7, 30, 90, 180, 365)},
            "lose": {str(p): float((low <= START * (1 - p / 100) + 1e-6).mean()) for p in (10, 20, 30, 50)},
            "stop_loss": float((end <= START * (1 - c["sl"]) + 1e-6).mean()),
            "stop_profit": float((end >= START * (1 + c["tp"]) - 1e-6).mean()),
            "mean": int(end.mean()), "streak": int(np.median(longest)), "streak95": int(np.quantile(longest, .95)),
            "drawdown": float(np.median((1 - bal / peak).max(axis=1))),
            "free_profit": float((free > START).mean()), "free_mean": int(free.mean())}


# ---------- the lab: models against random, on unseen draws ------------------------
def lab(two, x, raw, weights, seeds=2000):
    count, special, days = counts_of(two), two[:, 0], len(two)
    test = slice(days - HOLDOUT, days)
    cnt, spc = count[test], special[test]
    picks = {k: top8(s[:days][test]) for k, s in model_scores(x, raw, weights).items()}

    rng = np.random.default_rng(23)                   # what luck alone gives on these same draws
    luck = {k: np.zeros(seeds) for k in BOOKS}
    for i in range(seeds):
        p = np.argsort(rng.random((HOLDOUT, 100), dtype=np.float32), axis=1)[:, :8]
        for k, c in BOOKS.items():
            luck[k][i] = returns(c, p, cnt, spc).mean() / stake_of(c)

    fake = np.random.default_rng(5).integers(0, 100, (200_000, 27))
    fake_count, fake_picks = counts_of(fake), np.tile(np.arange(8), (len(fake), 1))
    tests = (len(MODELS) - 1) * len(BOOKS)
    out, daily, passed = {}, [], 0
    mc = np.random.default_rng(31)
    for k, c in BOOKS.items():
        s = stake_of(c)
        rows = []
        for m, name in MODELS.items():
            back = returns(c, picks[m], cnt, spc) / s
            value = float(back.mean())
            if m == "random":
                value = float(luck[k].mean())
            p = (int((luck[k] >= back.mean()).sum()) + 1) / (seeds + 1)
            ok = bool(m != "random" and value > 1 and p < 0.05 / tests)
            passed += ok
            half = 1.96 * float(back.std()) / HOLDOUT ** 0.5
            rows.append({"id": m, "name": name, "back": value, "lo": value - half, "hi": value + half,
                         "diff": value - float(luck[k].mean()), "p": p, "passed": ok})
        evo = returns(c, picks["evo"], cnt, spc)
        daily.append(evo - s)
        # the last year replayed with stops, next to the typical random player
        last = (evo - s)[-YEAR:][None, :]
        rand = returns(c, picks["random"], cnt, spc)[-YEAR:][None, :] - s
        out[k] = {"models": rows, "chances": chances(c, returns(c, fake_picks, fake_count, fake[:, 0]), mc),
                  "past": [int(v) for v in with_stops(last, c)[0][0]],
                  "past_random": [int(v) for v in with_stops(rand, c)[0][0]]}
    corr = np.corrcoef(np.array(daily))
    return {"books": out, "passed": int(passed), "tests": tests, "holdout": HOLDOUT, "seeds": seeds,
            "corr": [[round(float(v), 2) for v in row] for row in corr]}


# ---------- forward ledger ------------------------------------------------------------
def tickets(c, nums):
    out = [{"type": "lo", "nums": [f"{n:02d}"], "stake": LO_PRICE, "points": 1} for n in nums[:c["lo"]]]
    out += [{"type": "de", "nums": [f"{n:02d}"], "stake": c["de_stake"]} for n in nums[:c["de"]]]
    out += [{"type": "x2", "nums": [f"{nums[a]:02d}", f"{nums[b]:02d}"], "stake": c["x2_stake"]} for a, b in PAIRS[:c["x2"]]]
    return out


def payout(t, res):
    """Money back for one ticket; res: the 27 numbers in prize order, the special prize first."""
    two = [x[-2:] for x in res]
    n = t["nums"][0]
    if t["type"] == "lo":
        return two.count(n) * t["points"] * LO_PAY
    if t["type"] in ("de", "de1"):
        return t["stake"] * PAY[t["type"]] if two[0 if t["type"] == "de" else 1] == n else 0
    if t["type"] == "cang":
        return t["stake"] * PAY["cang"] if res[0][-3:] == n else 0
    return t["stake"] * PAY[t["type"]] if all(x in two for x in t["nums"]) else 0


def net(ts):
    return sum(t["win"] - t["stake"] for t in ts)


def balance(days, field, counted):
    return START + sum(net(d[field]) for d in days if d["done"] and (counted is None or d[counted]))


def stopped(c, bal):
    return bal <= START * (1 - c["sl"]) or bal >= START * (1 + c["tp"])


def settle(state, results):
    for bot in state["bots"].values():
        for d in bot["days"]:
            if not d["done"] and d["date"] in results:
                for t in d["tickets"] + d["random"]:
                    t["win"] = payout(t, results[d["date"]])
                d["done"] = True
    for bot in state.get("archive", {}).get("bots", {}).values():      # the first trial, kept as it was
        for d in bot["days"]:
            if d["balance"] is None and d["date"] in results:
                for t in d["tickets"]:
                    t["win"] = payout(t, results[d["date"]])
                d["balance"] = d["before"] + net(d["tickets"])


def record(state, numbers, target, data_until=None):
    """Write tickets for `target` once. A stopped book keeps writing to its shadow record only."""
    for key, bot in state["bots"].items():
        days = bot["days"]
        if any(d["date"] == target for d in days) or any(not d["done"] for d in days):
            continue
        c = state["config"]["books"][key]
        luck = np.random.default_rng(zlib.crc32(f"{target}:{key}".encode())).choice(100, 8, replace=False)
        days.append({"date": target, "made": datetime.now(timezone(timedelta(hours=7))).isoformat(timespec="seconds"),
                     "data_until": data_until, "locked": state["config"]["locked"],      # where the numbers came from
                     "tickets": tickets(c, numbers), "random": tickets(c, [int(v) for v in luck]), "done": False,
                     "counted": not stopped(c, balance(days, "tickets", "counted")),
                     "rcounted": not stopped(c, balance(days, "random", "rcounted"))})


def update(path, df, cols, target, open_for_bets, today):
    """Keep data/auto.json. The configuration is locked; the ledger only ever grows."""
    old = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    two = np.array([[int(v[-2:]) for v in row] for row in df[cols].values])
    x = raw = None
    if old.get("version") == 2:
        state = old
    else:
        x, raw = features(two)
        first = max([d["date"] for b in old.get("bots", {}).values() for d in b["days"]] + [""])
        first = (date.fromisoformat(first) + timedelta(days=1)).isoformat() if first else target
        state = {"version": 2, "start": START, "archive": old,
                 "config": {"from": first, "locked": today, "books": BOOKS,
                            "weights": evolve_weights(x, counts_of(two), len(two) - HOLDOUT)},
                 "bots": {k: {"days": []} for k in BOOKS}}
    made = state.get("lab", {}).get("made")
    if not made or (date.fromisoformat(today) - date.fromisoformat(made)).days >= 7:
        if x is None:
            x, raw = features(two)
        state["lab"] = lab(two, x, raw, state["config"]["weights"])      # reports only; books never change
        state["lab"]["made"] = today
    results = {d: list(r) for d, r in zip(df.date.dt.strftime("%F"), df[cols].values)}
    settle(state, results)
    if open_for_bets and target >= state["config"]["from"] and target not in results:
        if x is None:
            x, raw = features(two)
        record(state, [int(v) for v in top8(x[-1:] @ np.array(state["config"]["weights"], np.float32))[0]], target,
               df.date.iloc[-1].strftime("%F"))
    path.write_text(json.dumps(state, ensure_ascii=False, separators=(",", ":")) + "\n", encoding="utf-8", newline="\n")
    return state
