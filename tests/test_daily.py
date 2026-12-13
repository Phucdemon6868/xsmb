import sys, json, sqlite3
from datetime import datetime, date
from pathlib import Path
import numpy as np, pandas as pd, pytest, yaml
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
import daily, data, engine, backtesting


def at(h, m):
    return datetime(2026, 12, 13, h, m, tzinfo=daily.VN)


def test_target_date_follows_draw_time():
    last = date(2026, 12, 12)
    assert daily.target_date(last, at(0, 30)) == date(2026, 12, 13)
    assert daily.target_date(last, at(18, 14)) == date(2026, 12, 13)
    assert daily.target_date(last, at(18, 15)) == date(2026, 12, 14)
    assert daily.target_date(date(2026, 12, 13), at(10, 0)) == date(2026, 12, 14)   # result already in


def test_set_probabilities_allow_dependence():
    assert engine.set_baseline(1)["ge1"] == pytest.approx(1 - 0.99 ** 27)
    two = engine.set_baseline(2)
    assert two["ge1"] == pytest.approx(1 - 0.98 ** 27)
    assert two["ge2"] == pytest.approx(1 - 2 * 0.99 ** 27 + 0.98 ** 27)
    assert two["ge1"] != pytest.approx(1 - (0.99 ** 27) ** 2, abs=1e-6)


def test_every_strategy_returns_distinct_numbers():
    rng = np.random.default_rng(0)
    occ = rng.random((400, 100)) < 0.24
    scores = {n: rng.random(100) for n in engine.MODEL_SCORES + ["ext_streak", "ext_recent"]}
    for name in engine.STRATEGIES:
        for k in (1, 2, 3, 4):
            picks = engine.select(name, scores, occ, k, "2026-12-13")
            assert len(set(picks)) == k and all(0 <= p < 100 for p in picks)


def test_target_day_is_never_used():
    cfg = yaml.safe_load((data.ROOT / "config.yaml").read_text(encoding="utf-8"))
    s = backtesting.setup(cfg, target="2026-12-10")
    assert s["df"].date.max() < pd.Timestamp("2026-12-10")
    assert s["next_date"] == pd.Timestamp("2026-12-10")


def test_history_is_append_only(tmp_path, monkeypatch):
    monkeypatch.setattr(daily, "DB", tmp_path / "h.sqlite")
    with daily.db() as con:
        con.execute("INSERT INTO predictions VALUES('2026-12-12','song_thu','v','11 99','2026-12-11','x',0,'{}')")
    for sql in ("UPDATE predictions SET numbers='00'", "DELETE FROM predictions"):
        with pytest.raises(sqlite3.DatabaseError):
            with daily.db() as con:
                con.execute(sql)
    row = daily.history()["rows"][0]        # 2026-12-12 had 11 lo to "11" once and no "99"
    two = data.arrays(data.load()[0])[0]
    assert row["actual"] and row["appearances"] == int(np.isin(two[-1], [11, 99]).sum())


@pytest.mark.parametrize("bad", ["1 2 3", "86211 " * 27])
def test_manual_result_is_validated(bad):
    with pytest.raises(ValueError):
        daily.add_result("2026-12-01", bad)


def feed(day, cells):
    names = ["giaidb"] + [f"giai{i}" for i in range(1, 8)]
    body = "".join(f'<td class="{n}">\t{" - ".join(c)}</td>' for n, c in zip(names, cells))
    return f'<td class="ngay">\tNg&agrave;y: {day} </td>' + body


def test_backup_source_parser_rejects_unfinished_draws():
    cells = [["0" * w] * n for _, n, w in data.GROUPS]
    day, numbers = data.parse_backup(feed("13/12/2026", cells))
    assert day == "2026-12-13" and len(numbers) == 27 and numbers[-1] == "00"
    cells[-1] = ["00", "00", "00", ""]                     # last prize not drawn yet
    with pytest.raises(ValueError):
        data.parse_backup(feed("13/12/2026", cells))


def test_backup_adds_a_draw_only_after_it_is_over(monkeypatch):
    added = []
    last = data.load()[0].date.iat[-1].date()
    nxt = last.fromordinal(last.toordinal() + 1)
    monkeypatch.setattr(data, "fetch_backup", lambda url: (nxt.isoformat(), ["1"] * 27))
    monkeypatch.setattr(daily, "add_result", lambda day, text: added.append(day))
    for hour, minute, expected in ((18, 30, 0), (18, 45, 1)):
        monkeypatch.setattr(daily, "now_vn", lambda: datetime(nxt.year, nxt.month, nxt.day, hour, minute, tzinfo=daily.VN))
        daily.backup("x")
        assert len(added) == expected
