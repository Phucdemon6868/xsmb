"""Daily operation: update results, predict the next draw, keep an append-only history."""
import json, sqlite3, csv, logging, itertools
from contextlib import contextmanager
from datetime import datetime, date, time, timedelta, timezone
import numpy as np, pandas as pd, yaml
import data, backtesting, engine
from baseline import P0

log = logging.getLogger("xsmb")
ROOT = data.ROOT
VN = timezone(timedelta(hours=7))          # Vietnam has no daylight saving
DRAW_TIME = time(18, 15)
SETTLED = time(18, 45)                     # the draw is over, the backup source can be trusted
DB = ROOT / "data/history.sqlite"
PRIZES = [("Giải đặc biệt", 1, 5), ("Giải nhất", 1, 5), ("Giải nhì", 2, 5), ("Giải ba", 6, 5),
          ("Giải tư", 4, 4), ("Giải năm", 6, 4), ("Giải sáu", 3, 3), ("Giải bảy", 4, 2)]


def now_vn():
    return datetime.now(VN)


def settings():
    path = ROOT / "config/strategy.json"
    if not path.exists():
        raise RuntimeError("Thiếu config/strategy.json. Chạy: python strategy_backtest.py")
    return json.loads(path.read_text(encoding="utf-8"))


def target_date(last, now=None):
    now = now or now_vn()
    d = now.date() if now.time() < DRAW_TIME else now.date() + timedelta(days=1)
    return max(d, last + timedelta(days=1))


def status():
    df, _ = data.load()
    last = df.date.iat[-1].date()
    tgt = target_date(last)
    return dict(now=now_vn().strftime("%H:%M %d/%m/%Y"), last_data=last.isoformat(), target=tgt.isoformat(),
                missing=(tgt - last).days - 1, draws=len(df))


def update():
    """Download new draws. Returns a message; a network failure is not fatal."""
    cfg = yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))
    try:
        n = data.update_remote(cfg["remote_csv"])
        msg = f"Đã tải thêm {n} kỳ." if n else "Nguồn chưa có kỳ mới."
    except Exception as e:                                   # offline, source down, format changed
        log.exception("update failed")
        msg = f"Không tải được từ nguồn ({e})."
    return msg + backup(cfg.get("backup_js"))


def backup(url):
    """When the main source is late, take the newest draw from a second one.
    It is stored like a hand-typed row, so the main source overrides it once it catches up."""
    if not url:
        return ""
    try:
        df, _ = data.load()
        now = now_vn()
        due = now.date() if now.time() >= SETTLED else now.date() - timedelta(days=1)
        if df.date.iat[-1].date() >= due:
            return ""
        day, numbers = data.fetch_backup(url)
        if day <= df.date.iat[-1].strftime("%F") or day > due.isoformat():
            return ""
        add_result(day, " ".join(numbers))
        log.info("added %s from the backup source", day)
        return f" Đã lấy kỳ {day[8:]}/{day[5:7]} từ nguồn dự phòng."
    except Exception:                                        # the backup must never stop the build
        log.exception("backup source failed")
        return ""


def add_result(day, text):
    """One draw typed by hand: 27 numbers in prize order, separated by spaces, commas or new lines."""
    d = date.fromisoformat(day)
    now = now_vn()
    if d > now.date() or (d == now.date() and now.time() < DRAW_TIME):
        raise ValueError("Ngày này chưa quay thưởng.")
    parts = text.replace(",", " ").replace("-", " ").split()
    widths = [w for _, n, w in PRIZES for _ in range(n)]
    if len(parts) != 27:
        raise ValueError(f"Cần đúng 27 số theo thứ tự giải, đang có {len(parts)}.")
    for i, (v, w) in enumerate(zip(parts, widths)):
        if not (v.isdigit() and len(v) == w):
            raise ValueError(f"Số thứ {i + 1} ('{v}') phải có {w} chữ số.")
    df, _ = data.load()
    if (df.date == pd.Timestamp(d)).any():
        raise ValueError("Ngày này đã có kết quả.")
    if (df[data.COLS].apply(tuple, axis=1) == tuple(parts)).any():
        raise ValueError("Kết quả này trùng hệt một kỳ cũ, hãy kiểm tra lại.")
    with open(data.RAW / "manual_updates.csv", "a+", newline="", encoding="utf-8") as f:
        f.seek(0)
        old = f.read()
        if old and not old.endswith("\n"):
            f.write("\n")
        csv.writer(f, lineterminator="\n").writerow([d.isoformat()] + parts)


@contextmanager
def db():
    """Commits and closes (Windows keeps open database files locked)."""
    DB.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(DB)
    con.executescript("""
        CREATE TABLE IF NOT EXISTS predictions(
            target_date TEXT, mode TEXT, version TEXT, numbers TEXT, data_cutoff TEXT, created_at TEXT,
            stale INTEGER, detail TEXT, PRIMARY KEY(target_date, mode, version));
        CREATE TRIGGER IF NOT EXISTS keep_u BEFORE UPDATE ON predictions
            BEGIN SELECT RAISE(ABORT, 'dự đoán đã lưu không được sửa'); END;
        CREATE TRIGGER IF NOT EXISTS keep_d BEFORE DELETE ON predictions
            BEGIN SELECT RAISE(ABORT, 'dự đoán đã lưu không được xóa'); END;""")
    try:
        with con:
            yield con
    finally:
        con.close()


def saved(day, version):
    with db() as con:
        rows = con.execute("SELECT mode, detail FROM predictions WHERE target_date=? AND version=?",
                           (day, version)).fetchall()
    return {m: json.loads(d) for m, d in rows}


def predict(force=False):
    """Predict the next draw in all four modes. A saved prediction is returned as it is."""
    cfg = settings()
    st = status()
    done = saved(st["target"], cfg["version"])
    if len(done) == len(engine.MODES):
        return dict(stored=True, **next(iter(done.values()))["day"], modes=done)
    if st["missing"] > 0 and not force:
        return dict(needs_data=True, **st)
    base_cfg = yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))
    target = date.fromisoformat(st["target"])
    s = backtesting.setup(base_cfg, target=target)
    occ, counts, T = s["occ"], s["counts"], s["T"]
    chosen = [m["strategy"] for m in cfg["modes"].values()]
    need = set(engine.SIGNALS.values()) | {"ensemble"} | {engine.STRATEGIES[c][1] for c in chosen
                                                          if isinstance(engine.STRATEGIES[c][1], str)}
    need.discard("random")
    scores = engine.live_scores(s, cfg, need)

    X, names = s["X"], s["names"]
    f = {w: counts[T - w:].sum(0) for w in (7, 14, 30)}
    gap = X[T, :, names.index("days_since_last_appearance")].astype(int)
    cau = np.rint(X[T, :, names.index("position_pattern_support")] * 100).astype(int)
    table = []
    for n in range(100):
        table.append(dict(number=f"{n:02d}", f7=int(f[7][n]), f14=int(f[14][n]), f30=int(f[30][n]), gap=int(gap[n]),
                          cau=int(cau[n]), signals={k: round(float(scores[v][n]), 5) for k, v in engine.SIGNALS.items()},
                          research=round(float(scores["ensemble"][n]), 5)))
    day = dict(target=st["target"], data_cutoff=s["df"].date.iat[-1].date().isoformat(),
               created_at=now_vn().isoformat(timespec="seconds"), version=cfg["version"], stale=st["missing"] > 0,
               baseline_single=P0, table=table)

    modes = {}
    for mode, m in cfg["modes"].items():
        k, name = m["k"], m["strategy"]
        picks = engine.select(name, scores, occ, k, st["target"])
        det = []
        for n in picks:
            sig = sorted(table[n]["signals"].items(), key=lambda kv: -kv[1])[:3]
            det.append(dict(number=f"{n:02d}", f7=table[n]["f7"], f14=table[n]["f14"], f30=table[n]["f30"],
                            gap=table[n]["gap"], cau=table[n]["cau"],
                            signals=[[a, b] for a, b in sig if b > P0]))
        pairs = []
        for a, b in itertools.combinations(picks, 2):
            o = occ[-365:]
            expected = o[:, a].mean() * o[:, b].mean()
            pairs.append([f"{a:02d}-{b:02d}", int((o[:, a] & o[:, b]).sum()), round(float(expected * len(o)), 1)])
        modes[mode] = dict(label=m["label"], k=k, numbers=[f"{n:02d}" for n in picks], details=det, pairs=pairs,
                           strategy=engine.LABELS[name], baseline=engine.set_baseline(k), backtest=m["test"],
                           validation_rate=m["validation"]["rate_hit"],
                           confidence="Có tín hiệu" if m["edge"] else "Thấp: chưa phát hiện lợi thế so với ngẫu nhiên",
                           edge=m["edge"])

    with db() as con:
        for mode, det in modes.items():
            det = dict(det, day=day)
            con.execute("INSERT OR IGNORE INTO predictions VALUES(?,?,?,?,?,?,?,?)",
                        (day["target"], mode, cfg["version"], " ".join(det["numbers"]), day["data_cutoff"],
                         day["created_at"], int(day["stale"]), json.dumps(det, ensure_ascii=False)))
    return dict(stored=False, **day, modes=saved(day["target"], cfg["version"]))


def history():
    """Predictions joined with actual results. Results are never written into the prediction rows."""
    df, _ = data.load()
    two, counts, occ, _ = data.arrays(df)
    idx = {d: i for i, d in enumerate(df.date.dt.strftime("%F"))}
    last = df.date.iat[-1].strftime("%F")
    with db() as con:
        rows = con.execute("SELECT target_date, mode, numbers, version, created_at, stale FROM predictions "
                           "ORDER BY target_date DESC, created_at DESC").fetchall()
    rows.sort(key=lambda r: list(engine.MODES).index(r[1]))
    rows.sort(key=lambda r: r[0], reverse=True)                  # stable: modes stay in order within a day
    out, stats = [], {}
    for day, mode, nums, version, created, stale in rows:
        picks = [int(x) for x in nums.split()]
        r = dict(date=day, mode=mode, label=engine.MODES[mode][0], numbers=nums, version=version,
                 created_at=created, stale=bool(stale), actual=None, hit_numbers=None, appearances=None)
        if day in idx:
            t = idx[day]
            r["actual"] = " ".join(f"{x:02d}" for x in two[t])
            r["hit_numbers"] = int(occ[t, picks].sum())
            r["appearances"] = int(counts[t, picks].sum())
            r["state"] = "Đúng" if r["hit_numbers"] else "Sai"
        else:
            r["state"] = "Không có kỳ quay" if day < last else "Chờ kết quả"
        out.append(r)
    for mode, (label, k) in engine.MODES.items():
        done = [r for r in out if r["mode"] == mode and r["hit_numbers"] is not None]
        hit = sum(r["hit_numbers"] > 0 for r in done)
        stats[mode] = dict(label=label, settled=len(done), hit=hit, miss=len(done) - hit,
                           rate=hit / len(done) if done else None,
                           appearances=sum(r["appearances"] for r in done),
                           random=engine.set_baseline(k)["ge1"])
    return dict(rows=out, stats=stats)
