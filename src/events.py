"""Split events, market-model abnormal returns and event-study tests.

Event day 0 is the split's ex-date (the first day the price trades on the new share count, as Yahoo records it).
Returns come from dividend- and split-adjusted closes, so the mechanical price drop on the ex-date is not a return.
"""
from __future__ import annotations

import json
import math
import os
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = Path(os.environ.get("SSE_RAW", ROOT / "data" / "raw"))
CFG = json.load(open(ROOT / "data" / "universe.json"))
EXCL = json.load(open(ROOT / "data" / "excluded_actions.json"))

PRE, POST = 250, 250             # event window [-250, +250] trading days
EST = (-500, -251)               # estimation window, ends before the run-up window starts
MIN_EST = 120                    # minimum valid estimation returns
WINDOWS = {"run-up [-250,-1]": (-250, -1), "month before [-20,-1]": (-20, -1), "ex-date [0,0]": (0, 0),
           "around [-1,+1]": (-1, 1), "week after [0,+5]": (0, 5), "month after [+1,+20]": (1, 20),
           "year after [+1,+250]": (1, 250)}


def excluded(yahoo: str, date: str, ratio: float):
    """Reason to drop a Yahoo 'split' record that is not a split, or None."""
    for x in EXCL["events"]:
        if x["yahoo"] == yahoo and x["date"] == date:
            return x["reason"]
    if abs(ratio - 1.0) < EXCL["min_distance_from_one"]:
        return "ratio within 2% of 1: rights issue or scrip adjustment, not a split"
    return None


def data_problem(r: np.ndarray, e: int, ratio: float):
    """Reason to distrust the adjusted price series around a split, or None.

    1. Mistimed adjustment: a daily return within two days of the ex-date that equals the split ratio itself
       (the adjustment was applied on the wrong day), for splits large enough to tell apart (ratio off 1 by 9%+).
    2. Impossible moves for these companies: a daily return below -75% or above +100% anywhere in the event and
       estimation windows, which in this universe only come from broken adjustments.
    """
    lr = math.log(ratio)
    if abs(lr) > 0.09:
        for d in range(-2, 3):
            i = e + d
            if 1 <= i < len(r) and np.isfinite(r[i]) and r[i] > -1:
                x = math.log1p(r[i])
                if abs(x - lr) < 0.03 or abs(x + lr) < 0.03:
                    return f"split adjustment applied on the wrong day in the price data (day {d:+d} return {r[i]*100:+.0f}%)"
    w = r[max(1, e + EST[0]): min(len(r), e + POST + 1)]
    w = w[np.isfinite(w)]
    if len(w) and (w.min() < -0.75 or w.max() > 1.0):
        return f"implausible daily return in the window ({w.min()*100:+.0f}% / {w.max()*100:+.0f}%): broken adjustment in the price data"
    return None


def kind(ratio: float) -> str:
    if ratio < 1:
        return "reverse"
    if ratio < 1.5:
        return "bonus"   # small stock dividends such as 1.1-for-1 or 1.25-for-1
    return "forward"


def suffix(y):
    return "." + y.split(".")[-1] if "." in y and not y.endswith(("-A", "-B")) else ""


def load():
    df = pd.read_csv(RAW / "prices.csv.gz", parse_dates=["date"])
    log = json.load(open(RAW / "download_log.json"))
    if "downloaded" in log:  # the download day's close may still be intraday
        df = df[df["date"] < pd.Timestamp(log["downloaded"][:10])]
    return df, log


def nominal_close(g: pd.DataFrame) -> np.ndarray:
    """Close as it actually traded: undo the split adjustment of all later splits."""
    s = g["split"].to_numpy(float)
    f = np.where(s > 0, s, 1.0)
    later = np.cumprod(f[::-1])[::-1]          # product of splits on or after each day
    after = np.append(later[1:], 1.0)           # product of splits strictly after each day
    return g["close"].to_numpy(float) * after


def build_events(df: pd.DataFrame, log: dict, skipped: list | None = None):
    """One record per split with returns, market returns and nominal prices on event days -500..+250."""
    idx_by_sfx = log["indices"]
    idx_ret = {}
    for sym in set(idx_by_sfx.values()):
        g = df[df.ticker == sym].sort_values("date")
        idx_ret[sym] = pd.Series(g["adj_close"].to_numpy(float), index=g["date"]).pct_change()
    tickers = {c["yahoo"]: c for c in CFG["companies"]}
    out = []
    for y, c in tickers.items():
        g = df[df.ticker == y].sort_values("date").reset_index(drop=True)
        if g.empty:
            continue
        mk = idx_by_sfx.get(suffix(y) or "US", idx_by_sfx.get("US"))
        r = g["adj_close"].pct_change().to_numpy(float)
        rm = idx_ret[mk].reindex(g["date"]).to_numpy(float)
        nom = nominal_close(g)
        dv = (g["close"] * g["volume"]).to_numpy(float)
        for e in np.where(g["split"].to_numpy(float) > 0)[0]:
            ratio = float(g["split"].iloc[e])
            why = excluded(y, g["date"].iloc[e].strftime("%Y-%m-%d"), ratio)
            if why:
                if skipped is not None:
                    skipped.append({"ticker": c["ticker"], "date": g["date"].iloc[e].strftime("%Y-%m-%d"), "ratio": ratio, "reason": why})
                continue
            lo, hi = e + EST[0], e + POST
            bad = data_problem(r, e, ratio)
            if bad:
                if skipped is not None:
                    skipped.append({"ticker": c["ticker"], "date": g["date"].iloc[e].strftime("%Y-%m-%d"), "ratio": ratio, "reason": bad})
                continue
            take = np.arange(lo, hi + 1)
            ok = (take >= 1) & (take < len(g))
            def pick(a):
                v = np.full(len(take), np.nan)
                v[ok] = a[take[ok]]
                return v
            out.append({"ticker": c["ticker"], "yahoo": y, "date": g["date"].iloc[e].strftime("%Y-%m-%d"), "ratio": ratio, "kind": kind(ratio),
                        "listing": "US-listed" if suffix(y) == "" else "home market", "market": mk,
                        "benchmark_fallback": suffix(y) not in ("",) and mk == idx_by_sfx.get("US") and suffix(y) in (".SR", ".AE", ".QA"),
                        "r": pick(r), "rm": pick(rm), "nominal": pick(nom), "dollar_volume": pick(dv),
                        "price_before": float(nom[e - 1]) if e >= 1 else float("nan"), "price_after": float(nom[e])})
    return out


def market_model(ev: dict):
    """OLS of stock on market over the estimation window; abnormal returns over [-250, +250].

    Returns ar_mm (market model), ar_ba (beta-adjusted: market model with the intercept set to zero),
    ar_ma (market-adjusted r - rm), and the residual standard deviations used to standardise them,
    or None when the estimation window is too thin. The intercept matters over long horizons: estimated
    before a split, it carries the stock's earlier outperformance and, extrapolated a year forward,
    becomes a large negative abnormal return by construction.
    """
    off = -EST[0]
    r, rm = ev["r"], ev["rm"]
    est = slice(0, EST[1] - EST[0] + 1)
    x, y = rm[est], r[est]
    ok = ~np.isnan(x) & ~np.isnan(y)
    if ok.sum() < MIN_EST:
        return None
    X = np.column_stack([np.ones(ok.sum()), x[ok]])
    beta, *_ = np.linalg.lstsq(X, y[ok], rcond=None)
    res = y[ok] - X @ beta
    s_mm = float(np.sqrt(res @ res / (ok.sum() - 2)))
    ma = y[ok] - x[ok]
    s_ma = float(np.std(ma, ddof=1))
    s_ba = float(np.std(y[ok] - beta[1] * x[ok], ddof=1))
    w = slice(off - PRE, off + POST + 1)
    ar_mm = r[w] - (beta[0] + beta[1] * rm[w])
    ar_ma = r[w] - rm[w]
    ar_ba = r[w] - beta[1] * rm[w]
    return {"alpha": float(beta[0]), "beta": float(beta[1]), "n_est": int(ok.sum()), "s_mm": s_mm, "s_ma": s_ma, "s_ba": s_ba,
            "ar_mm": ar_mm, "ar_ma": ar_ma, "ar_ba": ar_ba}


# ------------------------------------------------------------------ aggregation and tests
def window_stats(AR: np.ndarray, S: np.ndarray, a: int, b: int, rng=None, n_boot=10_000) -> dict:
    """AR: events x 501 abnormal returns (day -250..+250), S: residual std per event. Window [a, b] in event days.

    Events need every day of the window. Tests: cross-sectional t, Boehmer-Musumeci-Poulsen (standardised CARs,
    cross-sectional variance), sign test, bootstrap 95% interval of the mean.
    """
    cols = slice(a + PRE, b + PRE + 1)
    W = AR[:, cols]
    keep = ~np.isnan(W).any(axis=1)
    W, s = W[keep], S[keep]
    n = len(W)
    if n < 3:
        return {"n": int(n)}
    car = W.sum(axis=1)
    L = b - a + 1
    scar = car / (s * math.sqrt(L))
    mean, sd = float(car.mean()), float(car.std(ddof=1))
    t = mean / (sd / math.sqrt(n))
    bmp = float(scar.mean() / (scar.std(ddof=1) / math.sqrt(n)))
    pos = int((car > 0).sum())
    z_sign = (pos - 0.5 * n) / math.sqrt(0.25 * n)
    rng = rng or np.random.default_rng(0)
    boots = car[rng.integers(0, n, size=(n_boot, n))].mean(axis=1)
    lo, hi = np.percentile(boots, [2.5, 97.5])
    p = lambda z: math.erfc(abs(z) / math.sqrt(2))
    return {"n": int(n), "mean_car": mean, "median_car": float(np.median(car)), "sd": sd, "t": float(t), "p_t": p(t),
            "bmp_t": bmp, "p_bmp": p(bmp), "positive": pos, "share_positive": pos / n, "z_sign": float(z_sign), "p_sign": p(z_sign),
            "boot_lo": float(lo), "boot_hi": float(hi)}


def caar_path(AR: np.ndarray) -> dict:
    """Average abnormal return per event day and its running sum, over events with data on that day."""
    n = (~np.isnan(AR)).sum(axis=0)
    aar = np.nanmean(AR, axis=0)
    sd = np.nanstd(AR, axis=0, ddof=1)
    return {"day": list(range(-PRE, POST + 1)), "n": n.tolist(), "aar": aar.tolist(), "caar": np.cumsum(aar).tolist(),
            "aar_se": (sd / np.sqrt(n)).tolist()}


def bhar(r: np.ndarray, rm: np.ndarray, a: int, b: int):
    """Buy-and-hold abnormal return over [a, b]: compounded stock return minus compounded market return."""
    off = -EST[0]
    x, y = r[off + a: off + b + 1], rm[off + a: off + b + 1]
    if np.isnan(x).any() or np.isnan(y).any():
        return float("nan")
    return float(np.prod(1 + x) - np.prod(1 + y))
