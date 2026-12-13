#!/usr/bin/env python3
"""Build the static web site (folder site/). GitHub Actions runs this several times a day.
data/history.json is the permanent record of predictions; the SQLite file is only a working copy."""
import sys, json, logging, shutil
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent / "src"))
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
import daily
import data as draws
import autoplay
import research

ROOT = daily.ROOT
HIST = ROOT / "data/history.json"
COLS = ["target_date", "mode", "version", "numbers", "data_cutoff", "created_at", "stale", "detail"]


def import_history():
    if HIST.exists():
        rows = json.loads(HIST.read_text(encoding="utf-8"))
        with daily.db() as con:                  # existing rows are never replaced
            con.executemany("INSERT OR IGNORE INTO predictions VALUES(?,?,?,?,?,?,?,?)",
                            [[r[c] for c in COLS] for r in rows])


def export_history():
    with daily.db() as con:
        rows = con.execute(f"SELECT {','.join(COLS)} FROM predictions "
                           "ORDER BY target_date, created_at, mode").fetchall()
    HIST.write_text(json.dumps([dict(zip(COLS, r)) for r in rows], ensure_ascii=False, indent=0) + "\n",
                    encoding="utf-8", newline="\n")


def latest():
    """The most recently targeted saved prediction, in the shape the page expects."""
    with daily.db() as con:
        row = con.execute("SELECT target_date, version FROM predictions "
                          "ORDER BY target_date DESC, created_at DESC LIMIT 1").fetchone()
    if not row:
        return None
    modes = daily.saved(*row)
    return dict(next(iter(modes.values()))["day"], modes=modes)


def main():
    import_history()
    message = daily.update()
    status = daily.status()
    if status["missing"] == 0:                   # never predict while a result is missing
        daily.predict()
    export_history()
    out = ROOT / "site"
    out.mkdir(exist_ok=True)
    data = dict(status=status, message=message, latest=latest(), history=daily.history())
    df, _ = draws.load()                       # recent draws, for settling practice bets
    now = daily.now_vn()                       # the AI player: virtual money, bets only before 18:10
    target, today = status["target"], now.date().isoformat()
    open_for_bets = status["missing"] == 0 and (target > today or now.strftime("%H:%M") < "18:10")
    ledger = ROOT / "data/auto.json"
    try:
        autoplay.update(ledger, df, draws.COLS, target, open_for_bets, today)
    except Exception:                          # the AI player must never stop the daily prediction page
        logging.exception("AI player update failed")
    if ledger.exists():
        shutil.copy(ledger, out / "auto.json")
    room = ROOT / "data/research.json"
    try:                                       # the AI's research room; never touches the locked books
        state = research.run(room, df, draws.COLS, today, rounds=2)
        (out / "research.json").write_text(json.dumps(research.summary(state), ensure_ascii=False), encoding="utf-8")
    except Exception:
        logging.exception("research failed")
    every = {d: list(r) for d, r in zip(df.date.dt.strftime("%F"), df[draws.COLS].values)}
    (out / "results.json").write_text(json.dumps(dict(list(every.items())[-400:])), encoding="utf-8")
    (out / "results-all.json").write_text(json.dumps(every, separators=(",", ":")), encoding="utf-8")   # date picker
    (out / "data.json").write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    page = (ROOT / "web/index.html").read_text(encoding="utf-8")
    page = page.replace('<meta charset="utf-8">',
                        '<meta charset="utf-8"><meta name="static" content="1"><meta name="robots" content="noindex">')
    (out / "index.html").write_text(page, encoding="utf-8")
    shutil.copy(ROOT / "data/raw/LICENSE_khiemdoan.txt", out / "LICENSE_du_lieu.txt")
    logging.info("site built: target %s, missing %s", status["target"], status["missing"])


if __name__ == "__main__":
    main()
