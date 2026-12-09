import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import events as E  # noqa: E402


def frame(close, split, adj=None):
    n = len(close)
    return pd.DataFrame({"date": pd.bdate_range("2000-01-03", periods=n), "close": close, "adj_close": close if adj is None else adj,
                         "volume": np.ones(n), "split": split})


def test_nominal_close_undoes_split_adjustment():
    # a 2-for-1 on day 2 and a 3-for-1 on day 4: Yahoo shows adjusted closes 10, 10, 10, 10, 10
    g = frame([10.0] * 5, [0, 0, 2.0, 0, 3.0])
    assert list(E.nominal_close(g)) == [60.0, 60.0, 30.0, 30.0, 10.0]


def test_kind_classification():
    assert E.kind(2.0) == "forward" and E.kind(1.5) == "forward" and E.kind(1.1) == "bonus" and E.kind(0.1) == "reverse"


def synthetic(n_events=200, jump=0.0, beta=1.2, seed=0):
    """Events with a known abnormal return `jump` on day 0 and none elsewhere."""
    rng = np.random.default_rng(seed)
    L = E.POST - E.EST[0] + 1
    evs = []
    for _ in range(n_events):
        rm = rng.normal(0.0004, 0.01, L)
        r = 0.0002 + beta * rm + rng.normal(0, 0.015, L)
        r[-E.EST[0]] += jump
        evs.append({"r": r, "rm": rm})
    return evs


def test_market_model_recovers_beta_and_alpha():
    ev = synthetic(1, beta=1.3, seed=4)[0]
    m = E.market_model(ev)
    assert abs(m["beta"] - 1.3) < 0.15 and m["n_est"] == 250
    assert abs(m["s_mm"] - 0.015) < 0.002


def test_event_study_detects_a_planted_abnormal_return_and_nothing_else():
    evs = synthetic(300, jump=0.02)
    ms = [E.market_model(e) for e in evs]
    AR = np.array([m["ar_mm"] for m in ms]); S = np.array([m["s_mm"] for m in ms])
    day0 = E.window_stats(AR, S, 0, 0, n_boot=500)
    assert abs(day0["mean_car"] - 0.02) < 0.003 and day0["bmp_t"] > 10 and day0["boot_lo"] < 0.02 < day0["boot_hi"]
    pre = E.window_stats(AR, S, -20, -1, n_boot=500)
    assert abs(pre["t"]) < 3 and abs(pre["bmp_t"]) < 3


def test_null_rejection_rate_is_close_to_five_percent():
    rej = 0
    for s in range(200):
        evs = synthetic(40, jump=0.0, seed=1000 + s)
        ms = [E.market_model(e) for e in evs]
        st = E.window_stats(np.array([m["ar_mm"] for m in ms]), np.array([m["s_mm"] for m in ms]), -1, 1, n_boot=10)
        rej += st["p_bmp"] < 0.05
    assert 0.01 < rej / 200 < 0.10


def test_windows_need_complete_data():
    evs = synthetic(5)
    ms = [E.market_model(e) for e in evs]
    AR = np.array([m["ar_mm"] for m in ms]); S = np.array([m["s_mm"] for m in ms])
    AR[0, E.PRE + 3] = np.nan
    assert E.window_stats(AR, S, 0, 5, n_boot=10)["n"] == 4 and E.window_stats(AR, S, -5, 0, n_boot=10)["n"] == 5


def test_bhar_compounds():
    r = np.zeros(E.POST - E.EST[0] + 1); rm = np.zeros_like(r)
    off = -E.EST[0]
    r[off + 1: off + 3] = 0.1; rm[off + 1: off + 3] = 0.05
    assert E.bhar(r, rm, 1, 2) == pytest.approx(1.21 - 1.1025)


def test_thin_estimation_windows_are_rejected():
    ev = synthetic(1)[0]
    ev["r"][:200] = np.nan
    assert E.market_model(ev) is None
