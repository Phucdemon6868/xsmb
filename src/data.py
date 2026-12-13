"""Collect, validate and preprocess XSMB draws."""
import io, re, json, html, sqlite3, urllib.request, hashlib, logging
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data/raw"
PROC = ROOT / "data/processed"
GROUPS = [("special", 1, 5), ("prize_1", 1, 5), ("prize_2", 2, 5), ("prize_3", 6, 5),
          ("prize_4", 4, 4), ("prize_5", 6, 4), ("prize_6", 3, 3), ("prize_7", 4, 2)]
COLS = ["special", "prize1"] + [f"prize{g}_{i}" for g, n in ((2, 2), (3, 6), (4, 4), (5, 6), (6, 3), (7, 4)) for i in range(1, n + 1)]
WIDTHS = [w for _, n, w in GROUPS for _ in range(n)]
GROUP_OF = np.array([k for k, (_, n, _) in enumerate(GROUPS) for _ in range(n)])
log = logging.getLogger("xsmb")


def read_csv(path):
    df = pd.read_csv(path, dtype=str, usecols=["date"] + COLS)
    for c, w in zip(COLS, WIDTHS):
        df[c] = df[c].str.strip().str.zfill(w)   # keep leading zeros
    return df


def update_remote(url):
    """Append only the dates we do not have yet (incremental update)."""
    path = RAW / "xsmb_github_khiemdoan.csv"
    have = read_csv(path)
    new = read_csv(io.BytesIO(urllib.request.urlopen(url, timeout=30).read()))
    new = new[~new.date.str[:10].isin(set(have.date.str[:10]))]
    if len(new):
        pd.concat([have, new]).to_csv(path, index=False)
    log.info("added %d draws", len(new))
    return len(new)


def parse_backup(text):
    """(date 'YYYY-MM-DD', 27 numbers in prize order) from the minhngoc widget script; raises if incomplete."""
    text = html.unescape(text)
    day = re.search(r'class="ngay">[^<]*?(\d\d)/(\d\d)/(\d{4})', text)
    if not day:
        raise ValueError("không thấy ngày quay")
    numbers = []
    for name, (_, count, width) in zip(["giaidb"] + [f"giai{i}" for i in range(1, 8)], GROUPS):
        cell = re.search(rf'class="{name}">([^<]*)<', text)
        values = [v.strip() for v in cell.group(1).split("-")] if cell else []
        if len(values) != count or any(not re.fullmatch(rf"\d{{{width}}}", v) for v in values):
            raise ValueError(f"{name} chưa đủ số")
        numbers += values
    return f"{day[3]}-{day[2]}-{day[1]}", numbers


def fetch_backup(url):
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    return parse_backup(urllib.request.urlopen(req, timeout=30).read().decode("utf-8"))


def validate(df):
    """Return (clean dataframe, quality report)."""
    rep = {"rows_in": len(df)}
    df = df.copy()
    df["date"] = pd.to_datetime(df["date"])
    same = df.drop_duplicates()
    conflict = same.date[same.date.duplicated()].dt.strftime("%F").tolist()
    if conflict:
        raise ValueError(f"sources disagree on dates {conflict}")
    df = same.sort_values("date").reset_index(drop=True)
    for c, w in zip(COLS, WIDTHS):
        bad = ~df[c].str.fullmatch(rf"\d{{{w}}}")
        if bad.any():
            raise ValueError(f"bad values in {c}: {df.date[bad].tolist()[:5]}")
    ident = df[COLS].duplicated(keep=False)
    rep["identical_draws_removed"] = df.date[ident].dt.strftime("%F").tolist()
    df = df[~ident].reset_index(drop=True)   # one of them is wrong and we cannot tell which
    miss = pd.date_range(df.date.min(), df.date.max()).difference(df.date)
    rep.update(rows_clean=len(df), first=str(df.date.min().date()), last=str(df.date.max().date()),
               missing_calendar_days=len(miss),
               missing_by_year={int(k): int(v) for k, v in pd.Series(miss.year).value_counts().sort_index().items()})
    return df, rep


def crosscheck(df):
    cc = pd.read_csv(RAW / "crosscheck.csv", dtype=str)
    idx = df.set_index(df.date.dt.strftime("%F"))
    out = []
    for r in cc.itertuples():
        theirs = [r.special, r.prize1] + r.rest.split()
        ours = idx.loc[r.date, COLS].tolist()
        out.append({"date": r.date, "source": r.source, "values": len(theirs),
                    "mismatches": [(c, a, b) for c, a, b in zip(COLS, ours, theirs) if a != b]})
    return out


def load():
    main_, manual = read_csv(RAW / "xsmb_github_khiemdoan.csv"), read_csv(RAW / "manual_updates.csv")
    for f in (main_, manual):
        f["date"] = f.date.str[:10]
    # once the source has a date, it wins over a row typed in by hand
    both = manual[manual.date.isin(main_.date)]
    for r in both.itertuples(index=False):
        if list(main_[main_.date == r.date].iloc[0][COLS]) != [getattr(r, c) for c in COLS]:
            log.warning("kết quả nhập tay ngày %s khác nguồn; dùng số của nguồn", r.date)
    manual = manual[~manual.date.isin(main_.date)].drop_duplicates("date", keep="last")
    df = pd.concat([main_, manual])
    return validate(df)


def arrays(df):
    """two: (T,27) lo to; counts: (T,100); occ: (T,100) bool; digits: (T,107)."""
    two = np.stack([df[c].str[-2:].astype(int).to_numpy() for c in COLS], axis=1)
    counts = np.zeros((len(df), 100), np.int16)
    np.add.at(counts, (np.repeat(np.arange(len(df)), 27), two.ravel()), 1)
    s = df[COLS].agg("".join, axis=1)
    digits = np.frombuffer("".join(s).encode(), np.uint8).reshape(len(df), -1) - ord("0")
    return two, counts, counts > 0, digits.astype(np.int8)


def digit_names():
    return [f"{c}[{i}]" for c, w in zip(COLS, WIDTHS) for i in range(w)]


def export(df):
    """JSON lines in the requested schema plus SQLite."""
    PROC.mkdir(parents=True, exist_ok=True)
    two, counts, _, _ = arrays(df)
    with open(PROC / "xsmb.jsonl", "w") as f:
        for t, row in enumerate(df.itertuples()):
            rec = {"date": row.date.strftime("%F")}
            for k, (name, _, _) in enumerate(GROUPS):
                rec[name] = [getattr(row, c) for c, g in zip(COLS, GROUP_OF) if g == k]
            rec["lottery_numbers"] = [f"{x:02d}" for x in two[t]]
            rec["number_counts"] = {f"{n:02d}": int(counts[t, n]) for n in np.nonzero(counts[t])[0]}
            f.write(json.dumps(rec) + "\n")
    with sqlite3.connect(PROC / "xsmb.sqlite") as con:
        df.assign(date=df.date.dt.strftime("%F")).to_sql("draws", con, index=False, if_exists="replace")
