import sys
from pathlib import Path
import numpy as np, pandas as pd, pytest
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
import data, feature_engineering as fe
from baseline import P0
from position_patterns import scan, follow, simulate, TENS


@pytest.fixture(scope="module")
def small():
    df = data.load()[0].tail(500).reset_index(drop=True)
    return df, *data.arrays(df)


def build(df):
    two, c, occ, dg = data.arrays(df)
    wd = np.append(df.date.dt.weekday.to_numpy(), 0)
    return fe.build(df, two, c, occ, dg, data.GROUP_OF, wd)


def test_baseline():
    assert P0 == pytest.approx(0.237657, abs=1e-6)


def test_leading_zeros_and_counts(small):
    df, two, counts, occ, digits = small
    assert all(df.prize7_1.str.len() == 2)
    assert (counts.sum(1) == 27).all()
    assert digits.shape[1] == 107


def test_digit_positions_match_lo_to(small):
    df, two, counts, occ, digits = small
    assert (digits[:, TENS] * 10 + digits[:, TENS + 1] == two).all()


def test_no_leakage(small):
    """Changing draw k and later must not change any feature row <= k."""
    df = small[0]
    k = 400
    changed = df.copy()
    rng = np.random.default_rng(0)
    for c, w in zip(data.COLS, data.WIDTHS):
        changed.loc[k:, c] = [str(v).zfill(w) for v in rng.integers(0, 10 ** w, len(df) - k)]
    a, names = build(df)
    b, _ = build(changed)
    bad = [n for i, n in enumerate(names) if not np.allclose(a[:k + 1, :, i], b[:k + 1, :, i])]
    assert not bad


def test_c_scan_matches_numpy():
    d, o = simulate(300, np.random.default_rng(1))
    hits = scan(d, o, 2, 2, 300)
    i, j = 5, 77
    num = d[:-2, i].astype(int) * 10 + d[:-2, j]
    assert hits[i * 107 + j] == o[np.arange(2, 300), num].sum()


def test_follow_is_causal():
    d, o = simulate(600, np.random.default_rng(2))
    d2, o2 = d.copy(), o.copy()
    d3, o3 = simulate(600, np.random.default_rng(3))
    d2[500:], o2[500:] = d3[500:], o3[500:]
    assert (follow(d, o, 100, 500)[0] == follow(d2, o2, 100, 500)[0]).all()


def test_giai_bay_values_are_distinct():
    """Real and simulated draws share this structural property."""
    two = data.arrays(data.load()[0])[0]
    assert all(len(set(r[-4:])) == 4 for r in two)
    d, _ = simulate(2000, np.random.default_rng(4))
    s = d[:, TENS].astype(int) * 10 + d[:, TENS + 1]
    assert all(len(set(r[-4:])) == 4 for r in s)
