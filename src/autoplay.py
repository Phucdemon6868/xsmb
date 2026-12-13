"""AI player with virtual money: research betting strategies, keep a forward ledger. No real money.

Two different questions are tested separately:
 1. Does any way of picking numbers beat chance?  -> real history, train / check / last-year split.
 2. How should a bankroll be split?               -> Monte Carlo on fair draws, evolved by a GA.
"""
import ctypes, itertools, json, logging, math, subprocess, sys, tempfile
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
import numpy as np

log = logging.getLogger("xsmb")
START = 10_000_000
YEAR = 365
LO_PRICE, LO_PAY = 23000, 80000
TYPES = ["lo", "de", "de1", "cang", "x2", "x3", "x4"]
NAMES = {"lo": "lô", "de": "đề", "de1": "đề giải nhất", "cang": "3 càng", "x2": "xiên 2", "x3": "xiên 3", "x4": "xiên 4"}
SIZE = {"x2": 2, "x3": 3, "x4": 4}
PAY = {"de": 99, "de1": 99, "cang": 980, "x2": 17, "x3": 65, "x4": 250}
MAXN = {"lo": 6, "de": 8, "de1": 8, "cang": 8, "x2": 10, "x3": 10, "x4": 5}
MODES = ["Vốn cố định", "Vốn theo số dư", "Gấp thếp", "Tăng vốn khi thắng", "Tự điều chỉnh"]
SELECTORS = {"random": "chọn ngẫu nhiên", "hot30": "số về nhiều 30 ngày", "hot200": "số về nhiều 200 ngày",
             "cold": "số gan lâu nhất", "repeat": "lô rơi hôm trước", "follow": "số hay theo sau",
             "ensemble": "kết hợp nhiều cách chọn"}
PROFILES = {"safe": "Thận trọng", "balanced": "Cân bằng", "risky": "Liều", "lo": "Chuyên lô", "lo_safe": "Chuyên lô thận trọng", "lo_risky": "Chuyên lô liều"}


def lib():
    src = Path(__file__).with_name("autosim.c")
    out = Path(tempfile.gettempdir()) / f"autosim_{int(src.stat().st_mtime)}.so"
    if not out.exists():
        subprocess.run(["gcc", "-O2", "-shared", "-fPIC", str(src), "-o", str(out), "-lm"], check=True)
    so = ctypes.CDLL(str(out))
    i, d, pi, pd = ctypes.c_int, ctypes.c_double, ctypes.c_void_p, ctypes.c_void_p
    so.sim.argtypes = [i, i, pi, i, pd, i, pi, pd, pd, d, i, d, d, d, d, pd, pd]
    return so


# ---------- tickets ------------------------------------------------------------
def combos(kind, n):
    """Positions (in a ranked list of numbers) used by each of the n tickets."""
    if kind not in SIZE:
        return [(i,) for i in range(n)]
    every = sorted(itertools.combinations(range(max(5, SIZE[kind] + 1)), SIZE[kind]), key=lambda c: (sum(c), c))
    return every[:n]


def returns(kind, n, picks, two, three):
    """Money back per 1 staked, one value per day, stake split equally over n tickets.
    picks: days x 8 ranked numbers; two: days x 27 (special first); three: last 3 digits of special."""
    days = len(two)
    total = np.zeros(days)
    present = np.zeros((days, 100), np.int16)
    np.add.at(present, (np.repeat(np.arange(days), two.shape[1]), two.ravel()), 1)
    rows = np.arange(days)
    for c in combos(kind, n):
        nums = picks[:, list(c)]
        if kind == "lo":
            total += present[rows, nums[:, 0]] * (LO_PAY / LO_PRICE)
        elif kind in ("de", "de1"):
            total += (two[:, 0 if kind == "de" else 1] == nums[:, 0]) * PAY[kind]
        elif kind == "cang":
            hundred = (picks[:, 7] % 10) * 100          # third digit from a lower-ranked pick
            total += (three == hundred + nums[:, 0]) * PAY[kind]
        else:
            total += np.all(present[rows[:, None], nums] > 0, axis=1) * PAY[kind]
    return total / len(combos(kind, n))


def selectors(two):
    """For every day, 8 numbers ranked by each rule, using earlier days only.
    Row i is for draw i; one extra row (index len(two)) is for the next draw."""
    days = len(two)
    present = np.zeros((days, 100), bool)
    present[np.repeat(np.arange(days), 27), two.ravel()] = True
    count = np.zeros((days, 100))
    np.add.at(count, (np.repeat(np.arange(days), 27), two.ravel()), 1)
    cum = np.vstack([np.zeros(100), np.cumsum(count, axis=0)])
    rng = np.random.default_rng(7)
    scores = {k: np.zeros((days + 1, 100)) for k in SELECTORS}
    last = np.full(100, -1)
    follow, seen = np.zeros((100, 100)), np.zeros(100)
    for t in range(days + 1):
        scores["random"][t] = np.random.default_rng(1000 + t).random(100)
        scores["hot30"][t] = cum[t] - cum[max(0, t - 30)]
        scores["hot200"][t] = cum[t] - cum[max(0, t - 200)]
        scores["cold"][t] = t - last
        if t:
            y = present[t - 1]
            scores["repeat"][t] = count[t - 1]
            scores["follow"][t] = follow[y].sum(axis=0) / max(seen[y].sum(), 1)
        if t < days:
            if t:
                follow[present[t - 1]] += present[t]
                seen[present[t - 1]] += 1
            last[present[t]] = t
    ranks = lambda a: np.argsort(np.argsort(a + rng.random(a.shape) * 1e-9, axis=1), axis=1)
    scores["ensemble"] = sum(ranks(scores[k]) for k in ("hot30", "hot200", "cold", "repeat", "follow")).astype(float)
    return {k: np.argsort(-(v + np.random.default_rng(3).random(v.shape) * 1e-9), axis=1)[:, :8]
            for k, v in scores.items()}


# ---------- simulation ---------------------------------------------------------
class Lab:
    def __init__(self, seed, paths=4000, pool=200_000):
        self.so = lib()
        self.rng = np.random.default_rng(seed)
        two = self.rng.integers(0, 100, (pool, 27))
        three = self.rng.integers(0, 10, pool) * 100 + two[:, 0]
        picks = np.tile(np.arange(8), (pool, 1))
        self.fair = {(k, n): returns(k, n, picks, two, three) for k in TYPES for n in range(1, MAXN[k] + 1)}
        self.pool = pool
        self.idx = self.rng.integers(0, pool, (paths, YEAR)).astype(np.int32)
        self.simulated = 0

    def run(self, g, ret=None, idx=None, curve=False):
        idx = self.idx if idx is None else idx
        idx = np.ascontiguousarray(idx, np.int32)
        paths, days = idx.shape
        legs = g["legs"]
        ret = np.ascontiguousarray([self.fair[(k, n)] for k, n, _ in legs] if ret is None else ret, float)
        tickets = np.array([len(combos(k, n)) for k, n, _ in legs], np.int32)
        unit = np.array([LO_PRICE if k == "lo" else 1000 for k, _, _ in legs], float)
        weight = np.array([w for _, _, w in legs], float)
        out = np.zeros((paths, 5))
        line = np.zeros(days) if curve else None
        ptr = lambda a: None if a is None else a.ctypes.data_as(ctypes.c_void_p)
        self.so.sim(paths, days, ptr(idx), len(legs), ptr(ret), ret.shape[1], ptr(tickets), ptr(unit), ptr(weight),
                    g["f"], g["mode"], g["mult"], g["sl"], g["tp"], START, ptr(out), ptr(line))
        self.simulated += paths
        return (out, line) if curve else out

    def report(self, g, idx=None):
        o = self.run(g, idx=idx)
        month = self.run(g, idx=self.idx[:, :30] if idx is None else idx[:, :30])
        final, low, high = o[:, 0], o[:, 1], o[:, 2]
        return {"median": int(np.median(final)), "mean": int(final.mean()), "profit30": float((month[:, 0] > START).mean()),
                "profit": float((final > START).mean()), "double": float((high >= 2 * START).mean()),
                "half": float((low <= START / 2).mean()), "ruin": float((final < START * 0.01).mean()),
                "drawdown": float(np.median(o[:, 3])), "days": float(o[:, 4].mean())}


# ---------- genetic algorithm ----------------------------------------------------
RANGE = {"safe": (0.005, 0.01), "balanced": (0.01, 0.03), "risky": (0.03, 0.2), "lo": (0.01, 0.03), "lo_safe": (0.005, 0.01), "lo_risky": (0.03, 0.2)}


def lo_mix(g):
    """The lô-only player always splits between lô and lô xiên, and can afford both."""
    return len(g["legs"]) == 2 and g["legs"][0][0] == "lo" and g["legs"][1][0] in SIZE \
        and abs(sum(leg[2] for leg in g["legs"]) - 1) < 1e-9 and all(buys(g["f"], leg) for leg in g["legs"])


def random_genes(rng, profile):
    def leg():
        k = TYPES[rng.integers(len(TYPES))]
        return [k, int(rng.integers(1, MAXN[k] + 1)), 1.0]
    legs = [leg()]
    if rng.random() < 0.4:
        legs.append(leg())
    lo, hi = RANGE[profile]
    g = {"legs": legs, "f": float(math.exp(rng.uniform(math.log(lo), math.log(hi)))),
         "mode": int(rng.integers(5)), "mult": float(rng.uniform(1.3, 2.3)),
         "sl": float(rng.choice([1.0, 1.0, 0.3, 0.5, 0.8])), "tp": float(rng.choice([0, 0, 0.3, 1.0, 3.0]))}
    if not profile.startswith("lo"):
        return fix(g, rng)
    while not lo_mix(g):
        w = float(rng.uniform(0.3, 0.8))
        x = ["x2", "x3", "x4"][rng.integers(3)]
        g["legs"] = [["lo", int(rng.integers(1, MAXN["lo"] + 1)), w], [x, int(rng.integers(1, MAXN[x] + 1)), 1 - w]]
    return g


def buys(f, leg):
    kind, n, w = leg
    return f * START * w / len(combos(kind, n)) >= (LO_PRICE if kind == "lo" else 1000)


def fix(g, rng):
    if len(g["legs"]) == 2 and not all(buys(g["f"], leg) for leg in g["legs"]):
        g["legs"] = [max(g["legs"], key=lambda leg: buys(g["f"], leg))]
    k = g["legs"][0][0]
    while g["legs"][0][1] > 1 and not buys(g["f"], [k, g["legs"][0][1], 1.0]):
        g["legs"][0][1] -= 1
    if len(g["legs"]) == 1 and not buys(g["f"], [k, g["legs"][0][1], 1.0]):
        g["legs"] = [["de", 1, 1.0]]
    if len(g["legs"]) == 2:
        w = float(np.clip(g["legs"][0][2] if g["legs"][0][2] < 1 else rng.uniform(0.2, 0.8), 0.1, 0.9))
        g["legs"][0][2], g["legs"][1][2] = w, 1 - w
        if not all(buys(g["f"], leg) for leg in g["legs"]):
            g["legs"] = [g["legs"][0][:2] + [1.0]]
            return fix(g, rng)
    else:
        g["legs"][0][2] = 1.0
    return g


def mutate(a, b, rng, profile):
    child = {k: (a if rng.random() < 0.5 else b)[k] for k in a}
    child["legs"] = [list(x) for x in child["legs"]]
    if rng.random() < 0.5:
        fresh = random_genes(rng, profile)
        key = ["legs", "f", "mode", "mult", "sl", "tp"][rng.integers(6)]
        child[key] = fresh[key]
    if profile.startswith("lo"):
        return child if lo_mix(child) else random_genes(rng, profile)
    return fix(child, rng)


def fitness(profile, r):
    """What each risk profile wants, measured on fair draws over one year."""
    if profile in ("safe", "lo_safe"):       # keep the most money while still playing most days
        return r["median"] / START - 5 * max(0, r["half"] - 0.02) - max(0, 330 - r["days"]) / 100
    if profile in ("balanced", "lo"):   # best chance of ending a year in profit, rarely losing everything
        return r["profit"] + 0.2 * r["median"] / START - 5 * max(0, r["ruin"] - 0.05) - 3 * max(0, r["half"] - 0.25) - max(0, 200 - r["days"]) / 100
    return r["double"] + 0.01 * r["median"] / START      # best chance of doubling; any risk


def evolve(lab, profile, seed, pop=60, generations=18):
    rng = np.random.default_rng(seed)
    idx = lab.idx[:1500]
    people = [random_genes(rng, profile) for _ in range(pop)]
    tried = 0
    for gen in range(generations):
        scored = sorted(((fitness(profile, lab.report(g, idx=idx)), i) for i, g in enumerate(people)), reverse=True)
        tried += len(people)
        best = [people[i] for _, i in scored[:pop // 4]]
        if gen == generations - 1:
            break
        children = [mutate(best[rng.integers(len(best))], best[rng.integers(len(best))], rng, profile)
                    for _ in range(pop - len(best) - 8)]
        people = best + children + [random_genes(rng, profile) for _ in range(8)]
    # the winner is re-measured on draws the search never saw
    check = lab.rng.integers(0, lab.pool, (20000, YEAR)).astype(np.int32)
    return best[0], lab.report(best[0], idx=check), tried


# ---------- reinforcement learning ------------------------------------------------
def q_learning(lab, seed, episodes=3000):
    """Tabular Q-learning: each day choose how much to stake (or nothing). Reward = growth of the bankroll."""
    rng = np.random.default_rng(seed)
    stakes = [0, 0.005, 0.02, 0.05]
    bets = [("lo", 1), ("x2", 10)]
    actions = [(None, 0)] + [(b, s) for b in bets for s in stakes[1:]]
    q = np.zeros((16, len(actions)))
    seen = np.zeros_like(q)
    state = lambda bal, peak, won: (min(int((1 - bal / peak) * 10), 3) * 4 + int(won) * 2 + int(bal > START))
    for _ in range(episodes):
        bal = peak = START
        won = False
        days = rng.integers(0, lab.pool, 100)
        eps = 0.3
        for d in days:
            s = state(bal, peak, won)
            a = rng.integers(len(actions)) if rng.random() < eps else int(np.argmax(q[s]))
            bet, frac = actions[a]
            new = bal if bet is None else bal + frac * bal * (lab.fair[bet][d] - 1)
            won = new > bal
            peak = max(peak, new)
            s2 = state(new, peak, won)
            seen[s, a] += 1
            q[s, a] += (math.log(max(new, 1) / bal) + 0.95 * q[s2].max() - q[s, a]) / (10 + seen[s, a]) ** 0.6
            bal = new
    visited = seen.sum(axis=1) > 200
    skip = int((np.argmax(q, axis=1)[visited] == 0).sum())
    lab.simulated += episodes
    return {"states": int(visited.sum()), "skip": skip}


# ---------- does any number-picking rule beat chance? -------------------------------
def test_selectors(lab, picks, two, three):
    days = len(two)
    test = slice(days - 3 * YEAR, days)          # years the training period never saw
    learn = slice(365, days - 3 * YEAR)
    tried, passed, rows, chance = 0, 0, [], {}
    for sel, p in picks.items():
        for kind in TYPES:
            for n in sorted({1, min(3, MAXN[kind]), MAXN[kind]}):
                r = returns(kind, n, p[:days], two, three)
                fair = lab.fair[(kind, n)]
                t = r[test]
                if (kind, n) not in chance:     # what luck alone gives over the same number of days
                    chance[(kind, n)] = np.sort([fair[lab.rng.integers(0, lab.pool, (500, len(t)))].mean(axis=1)
                                                 for _ in range(40)], axis=None)
                luck = chance[(kind, n)]
                above = (len(luck) - np.searchsorted(luck, t.mean()) + 1) / (len(luck) + 1)
                tried += 1
                rows.append((sel, kind, n, float(r[learn].mean()), float(t.mean()), float(above)))
    for sel, kind, n, learn_ret, test_ret, p in rows:
        passed += learn_ret > 1 and test_ret > 1 and p < 0.05 / tried      # Bonferroni
    return {"tried": tried, "passed": int(passed),
            "ensemble_back": float(np.mean([r[4] for r in rows if r[0] == "ensemble" and r[1] == "lo"])),
            "profit_learn": sum(r[3] > 1 for r in rows), "profit_both": sum(r[3] > 1 and r[4] > 1 for r in rows)}, rows


# ---------- research ----------------------------------------------------------------
def make_bot(lab, rows, picks, two, three, profile, seed):
    g, rep, tried = evolve(lab, profile, seed + list(PROFILES).index(profile))
    best = max((r for r in rows if r[1] == g["legs"][0][0]), key=lambda r: r[3])   # picked on the learning years only
    g["selector"] = best[0]
    days = len(two)
    hist = [returns(k, n, picks[best[0]][:days], two, three)[-YEAR:] for k, n, _ in g["legs"]]
    _, line = lab.run(g, ret=hist, idx=np.arange(YEAR)[None, :], curve=True)
    return {"genes": g, "text": describe(g), "pick": SELECTORS[best[0]], "risk": rep,
            "past": [int(x) for x in line]}, tried

def fixed(legs, f=0.023, mode=0, mult=2.0):
    return {"legs": legs, "f": f, "mode": mode, "mult": mult, "sl": 1.0, "tp": 0}


def describe(g):
    legs = " + ".join(f"{'%d%% ' % round(w * 100) if len(g['legs']) > 1 else ''}{NAMES[k]} {len(combos(k, n))} "
                      f"{'cặp' if k == 'x2' else 'bộ' if k in SIZE else 'số'}" for k, n, w in g["legs"])
    text = f"{MODES[g['mode']]} {g['f'] * 100:.1f}%: {legs}".replace(".", ",")
    if g["mode"] in (2, 3):
        text += f", hệ số {g['mult']:.1f}".replace(".", ",")
    if g["sl"] < 1:
        text += f", dừng khi lỗ {round(g['sl'] * 100)}%"
    if g["tp"]:
        text += f", dừng khi lãi {round(g['tp'] * 100)}%"
    return text


def research(two, three, seed):
    lab = Lab(seed)
    picks = selectors(two)
    numbers, rows = test_selectors(lab, picks, two, three)
    tried = numbers["tried"]
    bots = {}
    for profile in PROFILES:
        bots[profile], n = make_bot(lab, rows, picks, two, three, profile, seed)
        tried += n
    # the same staking idea, side by side, for the groups of the brief (2.3% a day to start)
    one = [["lo", 1, 1.0]]
    groups = [("Vốn cố định", fixed(one)), ("Vốn theo số dư", fixed(one, mode=1)),
              ("Gấp thếp (Martingale)", fixed(one, mode=2)), ("Tăng vốn khi thắng", fixed(one, mode=3, mult=2.0)),
              ("Kết hợp nhiều hình thức", fixed([["lo", 2, 0.5], ["x2", 6, 0.5]])),
              ("Tự điều chỉnh theo hiệu suất", fixed(one, mode=4))]
    table = [{"name": n, "note": describe(g), **lab.report(g)} for n, g in groups]
    table.append({"name": "Tiến hóa (Genetic Algorithm)", "note": bots["balanced"]["text"], **bots["balanced"]["risk"]})
    stake = [("Bạch thủ lô 10 điểm", one), ("Rải 5 con lô, mỗi con 2 điểm", [["lo", 5, 1.0]]),
             ("Rải 10 cặp xiên 2", [["x2", 10, 1.0]]), ("Rải 10 bộ xiên 3", [["x3", 10, 1.0]]),
             ("1 cặp xiên 2", [["x2", 1, 1.0]]), ("Đề 8 số", [["de", 8, 1.0]])]
    compare = []
    for name, legs in stake:
        r = lab.fair[(legs[0][0], legs[0][1])]
        compare.append({"name": name, "back": float(r.mean()), "hit": float((r > 0).mean()), **lab.report(fixed(legs))})
    rl = q_learning(lab, seed)
    tried += 1
    passed = numbers["passed"]
    return {"made": date.today().isoformat(), "tried": tried, "passed": passed, "simulated": lab.simulated,
            "numbers": numbers, "rl": rl, "groups": table, "compare": compare, "bots": bots}


# ---------- forward ledger ------------------------------------------------------------
def tickets(g, picks_row, balance, losses, wins, peak):
    """Today's actual tickets for a balance, same rounding as the simulator."""
    f, mode, mult = g["f"], g["mode"], g["mult"]
    s = [f * START, f * balance, f * START * mult ** min(losses, 7), f * START * mult ** min(wins, 4),
         f * balance * (0.5 if balance < 0.8 * peak else 1) * (1.5 if wins else 1)][mode]
    s = min(s, balance)
    if (g["sl"] < 1 and balance <= START * (1 - g["sl"])) or (g["tp"] and balance >= START * (1 + g["tp"])):
        return []
    out = []
    for kind, n, w in g["legs"]:
        cs = combos(kind, n)
        unit = LO_PRICE if kind == "lo" else 1000
        one = int(s * w / len(cs) // unit) * unit
        if not one:
            continue
        for c in cs:
            if kind == "cang":
                nums = [f"{picks_row[7] % 10}{picks_row[c[0]]:02d}"]
            else:
                nums = [f"{picks_row[i]:02d}" for i in c]
            out.append({"type": kind, "nums": nums, "stake": one, **({"points": one // LO_PRICE} if kind == "lo" else {})})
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


def settle(bot, results):
    for day in bot["days"]:
        if day["balance"] is None and day["date"] in results:
            for t in day["tickets"]:
                t["win"] = payout(t, results[day["date"]])
            before = day["before"]
            day["balance"] = before + sum(t["win"] - t["stake"] for t in day["tickets"])


def step(state, two, results, target, open_for_bets):
    """Settle finished days, then record tickets for `target` once, only while betting is open."""
    picks = None
    for key, bot in state["bots"].items():
        settle(bot, results)
        if not open_for_bets or target in results or any(d["date"] == target for d in bot["days"]):
            continue
        if any(d["balance"] is None for d in bot["days"]):
            continue                                    # never bet with money still unsettled
        g = state["research"]["bots"][key]["genes"]
        picks = picks or selectors(two)
        balance, peak, wins, losses = START, START, 0, 0
        for d in bot["days"]:
            stake = sum(t["stake"] for t in d["tickets"])
            if stake:
                won = sum(t["win"] for t in d["tickets"]) > stake
                wins, losses = (wins + 1, 0) if won else (0, losses + 1)
            balance = d["balance"]
            peak = max(peak, balance)
        row = [int(x) for x in picks[g["selector"]][len(two)]]
        bot["days"].append({"date": target, "made": datetime.now(timezone(timedelta(hours=7))).isoformat(timespec="seconds"),
                            "strategy": state["research"]["bots"][key]["text"], "before": balance,
                            "tickets": tickets(g, row, balance, losses, wins, peak), "balance": None})


def update(path, df, cols, target, open_for_bets, today):
    """Keep data/auto.json: research is redone weekly, the ledger only ever grows."""
    state = json.loads(path.read_text(encoding="utf-8")) if path.exists() else \
        {"start": START, "bots": {k: {"days": []} for k in PROFILES}}
    values = df[cols].values
    two = np.array([[int(x[-2:]) for x in row] for row in values])
    three = np.array([int(row[0][-3:]) for row in values])
    made = state.get("research", {}).get("made")
    if not made or (date.fromisoformat(today) - date.fromisoformat(made)).days >= 7:
        state["research"] = research(two, three, int(today.replace("-", "")))
        state["research"]["made"] = today
    missing = [p for p in PROFILES if p not in state["research"]["bots"]]
    if missing:                                  # a player added between two research runs
        R, lab = state["research"], Lab(int(today.replace("-", "")))
        picks = selectors(two)
        _, rows = test_selectors(lab, picks, two, three)
        for p in missing:
            R["bots"][p], n = make_bot(lab, rows, picks, two, three, p, int(today.replace("-", "")))
            R["tried"] += n
        R["simulated"] += lab.simulated
    for p in PROFILES:
        state["bots"].setdefault(p, {"days": []})
    results = {d: list(r) for d, r in zip(df.date.dt.strftime("%F"), values)}
    step(state, two, results, target, open_for_bets)
    path.write_text(json.dumps(state, ensure_ascii=False, separators=(",", ":")) + "\n", encoding="utf-8", newline="\n")
    return state
