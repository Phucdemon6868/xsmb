"""The AI writes its own hypotheses: "when this is true, the number comes more (or less) often than chance".

Each one is built from small blocks, so the space is far larger than any list of methods. Under a fair
draw the 27 results are independent of the past, which gives the exact spread of the count of hits.
  stage 1  discovery on the first 70% of draws
  stage 2  walk-forward, year by year, on the later 30%
  stage 3  only draws that did not exist when the hypothesis was registered; nothing is ever reused
calibrate() runs one fixed batch on many made-up fair lotteries, to show how many "finds" luck alone produces.
"""
import hashlib, math
from statistics import NormalDist
import numpy as np
import autoplay

NORM = NormalDist()
P_SEEN = 1 - 0.99 ** 27                                    # a number appears at all on one day
P_PAIR = 1 - 2 * 0.99 ** 27 + 0.98 ** 27                   # two given numbers both appear
BACK = autoplay.LO_PAY / autoplay.LO_PRICE
FIRST = autoplay.YEAR
MIN_SUPPORT, MIN_NEW = 1500, 2000
N = np.arange(100)
TENS, UNITS = N // 10, N % 10
TURNED = UNITS * 10 + TENS
SHADOW = ((TENS + 5) % 10) * 10 + (UNITS + 5) % 10
RELATION = {"same": "chính nó", "lon": "số lộn", "bong": "số bóng", "up": "số liền sau", "down": "số liền trước"}
SPECIAL = {"head": "cùng đầu", "tail": "cùng đuôi", "lon": "là số lộn", "bong": "là số bóng", "sum": "cùng tổng"}
STATIC = {"even_head": "đầu chẵn", "even_tail": "đuôi chẵn", "double": "số kép", "low": "dưới 50"}
DAYS = ["thứ Hai", "thứ Ba", "thứ Tư", "thứ Năm", "thứ Sáu", "thứ Bảy", "Chủ nhật"]


class Draws:
    def __init__(self, two, weekday):
        self.two, self.weekday, self.n = two, weekday, len(two)
        self.count = autoplay.counts_of(two)
        self.seen = self.count > 0
        self.total = np.vstack([np.zeros(100, int), np.cumsum(self.seen, axis=0)])
        gap = np.zeros((self.n, 100), int)
        cur = np.full(100, 10 ** 6)
        for t in range(self.n):
            gap[t] = cur
            cur = np.where(self.seen[t], 0, cur + 1)
        self.gap = gap                                      # draws missed since it last came; 0 = came yesterday

    def lagged(self, a, lag):
        out = np.zeros_like(a)
        out[lag:] = a[:-lag]
        return out

    def atom(self, a):
        kind = a[0]
        if kind == "gap_eq":
            return self.gap == a[1]
        if kind == "gap_ge":
            return self.gap >= a[1]
        if kind in ("cnt_ge", "cnt_le"):
            w, c = a[1], a[2]
            seen = np.zeros((self.n, 100), int)
            seen[w:] = self.total[w:self.n] - self.total[:self.n - w]
            out = seen >= c if kind == "cnt_ge" else seen <= c
            out[:w] = False
            return out
        if kind == "twice":
            return self.lagged(self.count >= 2, a[1])
        if kind == "rel":
            source = {"same": N, "lon": TURNED, "bong": SHADOW, "up": (N - 1) % 100, "down": (N + 1) % 100}[a[1]]
            return self.lagged(self.seen[:, source], a[2])
        if kind in ("db", "g1"):
            s = self.two[:, 0 if kind == "db" else 1][:, None]
            hit = {"head": TENS == s // 10, "tail": UNITS == s % 10, "lon": N == TURNED[s[:, 0]][:, None],
                   "bong": N == SHADOW[s[:, 0]][:, None], "sum": (TENS + UNITS) % 10 == (s // 10 + s % 10) % 10}[a[1]]
            return self.lagged(np.broadcast_to(hit, (self.n, 100)), a[2])
        if kind in ("head_count", "tail_count"):
            digit = self.two // 10 if kind == "head_count" else self.two % 10
            many = np.stack([(digit == d).sum(axis=1) for d in range(10)], axis=1)
            column = TENS if kind == "head_count" else UNITS
            ok = many[:, column] == 0 if a[2] == 0 else many[:, column] >= a[2]
            return self.lagged(ok, a[1])
        if kind == "weekday":
            return np.repeat((self.weekday == a[1])[:, None], 100, axis=1)
        flags = {"even_head": TENS % 2 == 0, "even_tail": UNITS % 2 == 0, "double": TENS == UNITS, "low": N < 50}[a[1]]
        return np.broadcast_to(flags, (self.n, 100))

    def mask(self, atoms):
        out = self.atom(atoms[0])
        for a in atoms[1:]:
            out = out & self.atom(a)
        return out

    def measure(self, mask, start, stop):
        """(number-days matched, hits, z against a fair draw) on draws [start, stop)."""
        m = mask[start:stop]
        size = m.sum(axis=1)
        q = size / 100
        hits = int((self.count[start:stop] * m).sum())
        var = float((27 * q * (1 - q)).sum())
        total = int(size.sum())
        return total, hits, (hits - 0.27 * total) / math.sqrt(var) if var > 0 else 0.0


def text_of(atoms):
    def one(a):
        k = a[0]
        if k == "gap_eq":
            return "vừa về hôm qua" if a[1] == 0 else f"chưa về đúng {a[1]} kỳ"
        if k == "gap_ge":
            return f"chưa về từ {a[1]} kỳ"
        if k in ("cnt_ge", "cnt_le"):
            return f"về {'ít nhất' if k == 'cnt_ge' else 'không quá'} {a[2]} ngày trong {a[1]} kỳ"
        if k == "twice":
            return f"về 2 nháy trở lên {a[1]} kỳ trước"
        if k == "rel":
            return f"{RELATION[a[1]]} đã về {a[2]} kỳ trước"
        if k in ("db", "g1"):
            return f"{SPECIAL[a[1]]} với {'giải đặc biệt' if k == 'db' else 'giải nhất'} {a[2]} kỳ trước"
        if k in ("head_count", "tail_count"):
            digit = "đầu" if k == "head_count" else "đuôi"
            return f"{digit} của số {'câm' if a[2] == 0 else f'về từ {a[2]} lần'} {a[1]} kỳ trước"
        if k == "weekday":
            return f"quay vào {DAYS[a[1]]}"
        return STATIC[a[1]]
    return " + ".join(one(a) for a in atoms)


def random_atom(rng, with_static=True):
    kinds = ["gap_eq", "gap_ge", "cnt_ge", "cnt_le", "twice", "rel", "db", "g1", "head_count", "tail_count"]
    if with_static:
        kinds += ["weekday", "static"]
    k = kinds[rng.integers(len(kinds))]
    pick = lambda values: values[rng.integers(len(values))]
    if k == "gap_eq":
        return [k, int(rng.integers(0, 31))]
    if k == "gap_ge":
        return [k, int(rng.integers(1, 41))]
    if k in ("cnt_ge", "cnt_le"):
        w = pick([3, 5, 7, 10, 14, 20, 30, 45, 60, 90, 120, 200])
        c = round(w * P_SEEN + rng.uniform(-2, 2) * math.sqrt(w * 0.18))
        return [k, w, int(min(max(c, 0), w))]
    if k == "twice":
        return [k, int(rng.integers(1, 8))]
    if k == "rel":
        return [k, pick(list(RELATION)), int(rng.integers(1, 15))]
    if k in ("db", "g1"):
        return [k, pick(list(SPECIAL)), int(rng.integers(1, 8))]
    if k in ("head_count", "tail_count"):
        return [k, int(rng.integers(1, 4)), int(pick([0, 4, 5, 6]))]
    if k == "weekday":
        return [k, int(rng.integers(7))]
    return [k, pick(list(STATIC))]


def invent(rng, pool):
    if pool and rng.random() < 0.3:                       # change one block of a promising idea
        atoms = [list(a) for a in pool[rng.integers(len(pool))]]
        if len(atoms) < 3 and rng.random() < 0.5:
            atoms.append(random_atom(rng))
        else:
            atoms[rng.integers(len(atoms))] = random_atom(rng)
    else:
        atoms = [random_atom(rng, False)] + [random_atom(rng) for _ in range(int(rng.integers(0, 3)))]
    if all(a[0] in ("weekday", "static") for a in atoms):
        atoms.append(random_atom(rng, False))
    return sorted(atoms, key=str)


def empty():
    return {"generated": 0, "unique": 0, "small": 0, "stage1": 0, "stage2": 0, "strict": 0, "pool": [], "best": [],
            "registered": [], "calibration": None}


def calibrate(real, date, batch=1500, lotteries=20):
    """Is the real record different from luck? The same untouched batch of ideas on real and on fair draws."""
    rng = np.random.default_rng(7)
    split = int(real.n * 0.7)
    ideas = []
    while len(ideas) < batch:
        atoms = invent(rng, [])
        if real.mask(atoms)[FIRST:split].sum() >= MIN_SUPPORT:
            ideas.append(atoms)

    def count(draws):
        out = np.zeros(3, int)
        for atoms in ideas:
            _, _, z, _, first, second, _ = screen(draws, draws.mask(atoms), split, 1)
            out += [first, second, abs(z) >= 2.5]
        return out

    mine = count(real)
    fair = np.array([count(Draws(np.random.default_rng(1000 + i).integers(0, 100, (real.n, 27)), real.weekday))
                     for i in range(lotteries)])
    return {"date": date, "batch": batch, "lotteries": lotteries, "rows": [
        {"label": label, "real": int(mine[k]), "fair_mid": float(np.median(fair[:, k])), "fair_max": int(fair[:, k].max()),
         "pvalue": (1 + int((fair[:, k] >= mine[k]).sum())) / (lotteries + 1)}
        for k, label in enumerate(("Qua vòng 1 (học)", "Qua vòng 2 (walk-forward)", "Lệch rõ trên toàn bộ lịch sử"))]}


def interval(total, hits):
    """Money back per 100,000đ staked, with its 95% interval."""
    rate = hits / total
    half = 1.96 * math.sqrt(0.27 * 0.99 / total)
    return [round(rate * BACK * 100000), round((rate - half) * BACK * 100000), round((rate + half) * BACK * 100000)]


def fold_share(draws, mask, sign, start):
    agree = folds = 0
    for a in range(start, draws.n, autoplay.YEAR):
        total, _, z = draws.measure(mask, a, min(a + autoplay.YEAR, draws.n))
        if total >= 100:
            folds += 1
            agree += z * sign > 0
    return agree / folds if folds else 0.0


def screen(draws, mask, split, tried):
    """Stages 1 and 2 on one data set."""
    total, hits, z = draws.measure(mask, FIRST, draws.n)
    _, _, z1 = draws.measure(mask, FIRST, split)
    sign = 1 if z1 >= 0 else -1
    first = abs(z1) >= 2.5
    _, _, z2 = draws.measure(mask, split, draws.n)
    second = first and z2 * sign >= 2.33 and fold_share(draws, mask, sign, split) >= 0.7
    strict = abs(z) >= NORM.inv_cdf(1 - 0.025 / max(tried, 1))   # Bonferroni over everything tried
    return total, hits, z, sign, first, second, strict


def search(h, real, seen, rng, budget, today, until):
    """Invent `budget` hypotheses that were never tried (same matched days count as the same one)."""
    split = h.setdefault("split", int(real.n * 0.7))
    made = 0
    for _ in range(budget * 4):
        if made >= budget:
            break
        atoms = invent(rng, h["pool"])
        h["generated"] += 1
        mask = real.mask(atoms)
        mark = "h" + hashlib.sha1(np.packbits(mask[FIRST:split]).tobytes()).hexdigest()[:12]
        if mark in seen:
            continue
        seen.add(mark)
        made += 1
        h["unique"] += 1
        if mask[FIRST:split].sum() < MIN_SUPPORT:
            h["small"] += 1
            continue
        total, hits, z, sign, first, second, strict = screen(real, mask, split, h["unique"])
        h["stage1"] += bool(first)
        h["stage2"] += bool(second)
        h["strict"] += bool(strict)
        entry = {"text": text_of(atoms), "z": round(float(z), 2), "n": total, "back": interval(total, hits),
                 "stage": 2 if second else 1 if first else 0}
        h["best"] = sorted(h["best"] + [entry], key=lambda e: (-e["stage"], -abs(e["z"])))[:8]
        if first:
            h["pool"] = (h["pool"] + [atoms])[-60:]
        if second and len(h["registered"]) < 60:
            h["registered"].append({"date": today, "data_until": until, "index": real.n, "atoms": atoms,
                                    "text": text_of(atoms), "sign": sign, "n": 0, "hits": 0, "verdict": None})
    return made


def follow(h, real):
    """Stage 3: score registered hypotheses on draws that came after registration. A verdict is final."""
    bar = NORM.inv_cdf(1 - 0.05 / max(len(h["registered"]), 1))
    for r in h["registered"]:
        if r["verdict"] is not None or real.n <= r["index"]:
            continue
        mask = real.mask(r["atoms"])
        sizes = np.cumsum(mask[r["index"]:].sum(axis=1))
        stop = r["index"] + int(np.searchsorted(sizes, MIN_NEW)) + 1     # judged once, at a fixed sample size
        r["n"], r["hits"], z = real.measure(mask, r["index"], min(stop, real.n))
        if r["n"] >= MIN_NEW:
            r["verdict"] = bool(z * r["sign"] >= bar)


def conditional(real):
    """Does the next-day chance depend on how long a number has been away?"""
    states = [("Vừa về hôm qua", 0, 0), ("Chưa về 1 kỳ", 1, 1), ("Chưa về 3 kỳ", 3, 3), ("Chưa về 7 kỳ", 7, 7),
              ("Chưa về 15 kỳ", 15, 15), ("Chưa về 30 kỳ", 30, 30), ("Chưa về trên 30 kỳ", 31, 10 ** 7)]
    rows = []
    for label, lo, hi in states:
        mask = (real.gap >= lo) & (real.gap <= hi)
        mask[:FIRST] = False
        size = mask.sum(axis=1)
        total = int(size.sum())
        came = int((real.seen & mask).sum())
        var = float((size * P_SEEN * (1 - P_SEEN) + size * (size - 1) * (P_PAIR - P_SEEN ** 2)).sum())
        z = (came - P_SEEN * total) / math.sqrt(var)
        half = 1.96 * math.sqrt(var) / total
        hits = int((real.count * mask).sum())
        rows.append({"label": label, "n": total, "p": came / total, "lo": came / total - half, "hi": came / total + half,
                     "z": round(z, 2), "pvalue": min(1.0, 2 * (1 - NORM.cdf(abs(z))) * len(states)),
                     "back": interval(total, hits)})
    return {"fair": P_SEEN, "rows": rows}


def bias(real):
    """Are the numbers evenly spread? Chi-square tests with 99 degrees of freedom."""
    def chi(counts, total):
        e = total / 100
        x = float(((counts - e) ** 2 / e).sum())
        z = ((x / 99) ** (1 / 3) - (1 - 2 / 891)) / math.sqrt(2 / 891)
        return 1 - NORM.cdf(z), float(np.abs(counts - e).max() / e)
    out = []
    for label, values in (("Cả 27 giải", real.two.ravel()), ("Giải đặc biệt", real.two[:, 0]), ("Giải nhất", real.two[:, 1])):
        p, worst = chi(np.bincount(values, minlength=100), len(values))
        out.append({"label": label, "pvalue": p, "worst": worst, "n": int(len(values))})
    return out
