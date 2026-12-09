"""Run the event study and write outputs/metrics.json (the single source for README numbers).

    python src/report.py
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

import events as E

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs"


def assemble():
    df, log = E.load()
    skipped = []
    evs = E.build_events(df, log, skipped)
    kept, dropped = [], []
    for ev in evs:
        m = E.market_model(ev)
        if m is None:
            dropped.append({"ticker": ev["ticker"], "date": ev["date"], "ratio": ev["ratio"], "reason": "fewer than 120 estimation returns"})
            continue
        ev.update(m)
        off = -E.EST[0]
        ev["bhar_runup"] = E.bhar(ev["r"], ev["rm"], -250, -1)
        ev["bhar_post"] = E.bhar(ev["r"], ev["rm"], 1, 250)
        ar = ev["ar_mm"]
        pre, post = ar[E.PRE - 120: E.PRE], ar[E.PRE + 1: E.PRE + 121]
        ev["vol_ratio"] = float(np.nanstd(post, ddof=1) / np.nanstd(pre, ddof=1)) if np.sum(~np.isnan(post)) > 60 else float("nan")
        dv = ev["dollar_volume"]
        a, b = dv[off - 60: off], dv[off + 1: off + 61]
        ev["dollar_volume_ratio"] = float(np.nanmedian(b) / np.nanmedian(a)) if np.sum(~np.isnan(b)) > 30 and np.nanmedian(a) > 0 else float("nan")
        kept.append(ev)
    return kept, dropped, log, skipped


def clean(x):
    """JSON without NaN: missing values become null (readable by the dashboard and its test)."""
    if isinstance(x, dict):
        return {k: clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [clean(v) for v in x]
    if isinstance(x, (float, np.floating)):
        return None if not np.isfinite(x) else float(x)
    if isinstance(x, np.integer):
        return int(x)
    return x


def group_stats(evs, model="mm"):
    if not evs:
        return None
    AR = np.array([e[f"ar_{model}"] for e in evs])
    S = np.array([e[f"s_{model}"] for e in evs])
    rng = np.random.default_rng(36)
    return {"n_events": len(evs), "windows": {k: E.window_stats(AR, S, a, b, rng) for k, (a, b) in E.WINDOWS.items()},
            "path": E.caar_path(AR)}


def summarise(vals):
    v = np.array([x for x in vals if np.isfinite(x)])
    if len(v) == 0:
        return None
    return {"n": int(len(v)), "mean": float(v.mean()), "median": float(np.median(v)), "share_above": None}


def main():
    OUT.mkdir(exist_ok=True)
    evs, dropped, log, skipped = assemble()
    fwd = [e for e in evs if e["kind"] == "forward"]
    groups = {
        "forward": fwd,
        "bonus": [e for e in evs if e["kind"] == "bonus"],
        "reverse": [e for e in evs if e["kind"] == "reverse"],
        "forward, US-listed": [e for e in fwd if e["listing"] == "US-listed"],
        "forward, home market": [e for e in fwd if e["listing"] == "home market"],
        "forward, before 2000": [e for e in fwd if e["date"] < "2000-01-01"],
        "forward, 2000 and later": [e for e in fwd if e["date"] >= "2000-01-01"],
        "forward, ratio 2 or less": [e for e in fwd if e["ratio"] <= 2],
        "forward, ratio above 2": [e for e in fwd if e["ratio"] > 2],
        "forward, local index benchmark": [e for e in fwd if not e["benchmark_fallback"]],
    }
    res = {m: {k: group_stats(v, m) for k, v in groups.items()} for m in ("mm", "ba", "ma")}
    ev_rows = []
    for e in evs:
        off = -E.EST[0]
        car = lambda a, b, m="ba": float(np.sum(e[f"ar_{m}"][a + E.PRE: b + E.PRE + 1])) if not np.isnan(e[f"ar_{m}"][a + E.PRE: b + E.PRE + 1]).any() else None
        ev_rows.append({"ticker": e["ticker"], "yahoo": e["yahoo"], "date": e["date"], "ratio": e["ratio"], "kind": e["kind"], "listing": e["listing"],
                        "market": e["market"], "price_before": e["price_before"], "price_after": e["price_after"], "beta": e["beta"],
                        "n_est": e["n_est"], "car_runup": car(-250, -1), "car_m1p1": car(-1, 1), "car_0": car(0, 0), "car_post": car(1, 250), "car_post_mm": car(1, 250, "mm"), "car_post_ma": car(1, 250, "ma"), "alpha": e["alpha"],
                        "bhar_runup": e["bhar_runup"], "bhar_post": e["bhar_post"], "vol_ratio": e["vol_ratio"], "dollar_volume_ratio": e["dollar_volume_ratio"]})
    f = [r for r in ev_rows if r["kind"] == "forward"]
    fin = lambda k: [r[k] for r in f if r[k] is not None and np.isfinite(r[k])]
    extra = {
        "vol_ratio": {"median": float(np.median(fin("vol_ratio"))), "share_above_1": float(np.mean(np.array(fin("vol_ratio")) > 1)), "n": len(fin("vol_ratio"))},
        "dollar_volume_ratio": {"median": float(np.median(fin("dollar_volume_ratio"))), "share_above_1": float(np.mean(np.array(fin("dollar_volume_ratio")) > 1)), "n": len(fin("dollar_volume_ratio"))},
        "bhar_runup": {"mean": float(np.mean(fin("bhar_runup"))), "median": float(np.median(fin("bhar_runup"))), "share_positive": float(np.mean(np.array(fin("bhar_runup")) > 0)), "n": len(fin("bhar_runup"))},
        "bhar_post": {"mean": float(np.mean(fin("bhar_post"))), "median": float(np.median(fin("bhar_post"))), "share_positive": float(np.mean(np.array(fin("bhar_post")) > 0)), "n": len(fin("bhar_post"))},
        "price_before_us": {"median": float(np.median([r["price_before"] for r in f if r["listing"] == "US-listed"])),
                            "p25": float(np.percentile([r["price_before"] for r in f if r["listing"] == "US-listed"], 25)),
                            "p75": float(np.percentile([r["price_before"] for r in f if r["listing"] == "US-listed"], 75))},
        "price_after_us": {"median": float(np.median([r["price_after"] for r in f if r["listing"] == "US-listed"]))},
        "alpha_annualised_median": float(np.median([r["alpha"] for r in f]) * 250),
        "beta_median": float(np.median([r["beta"] for r in f])),
    }
    by_decade = {}
    for r in [x for x in f if x["listing"] == "US-listed"]:
        dcd = r["date"][:3] + "0s"
        by_decade.setdefault(dcd, []).append(r)
    decades = {k: {"n": len(v), "median_price_before": float(np.median([x["price_before"] for x in v])),
                   "mean_car_runup": float(np.mean([x["car_runup"] for x in v if x["car_runup"] is not None])) if any(x["car_runup"] is not None for x in v) else None,
                   "mean_car_m1p1": float(np.mean([x["car_m1p1"] for x in v if x["car_m1p1"] is not None])) if any(x["car_m1p1"] is not None for x in v) else None}
               for k, v in sorted(by_decade.items())}
    counts = {"yahoo_split_records": len(evs) + len(dropped) + len(skipped), "not_splits": skipped,
              "events_total": len(evs) + len(dropped), "events_used": len(evs), "dropped": dropped,
              "forward": len(groups["forward"]), "bonus": len(groups["bonus"]), "reverse": len(groups["reverse"]),
              "companies_with_splits": len({e["ticker"] for e in evs}), "companies_downloaded": len(log.get("stocks", {})),
              "first": min(e["date"] for e in evs), "last": max(e["date"] for e in evs)}
    # per-event arrays for the dashboard (and its parity test)
    dash = [{"t": e["ticker"], "d": e["date"], "ratio": e["ratio"], "k": e["kind"], "l": e["listing"], "s_mm": e["s_mm"], "s_ma": e["s_ma"], "s_ba": e["s_ba"],
             "ar_ba": [None if np.isnan(x) else round(float(x), 7) for x in e["ar_ba"]],
             "ar_mm": [None if np.isnan(x) else round(float(x), 7) for x in e["ar_mm"]],
             "ar_ma": [None if np.isnan(x) else round(float(x), 7) for x in e["ar_ma"]],
             "nom": [None if np.isnan(x) else round(float(x), 4) for x in e["nominal"][-E.EST[0] - 120: -E.EST[0] + 121]],
             "pb": e["price_before"], "pa": e["price_after"]} for e in evs]
    parity = []
    combos = [({"k": "forward"}, "mm", -1, 1), ({"k": "forward"}, "ma", -250, -1), ({"k": "forward", "l": "US-listed"}, "mm", 1, 250),
              ({}, "mm", 0, 5), ({"k": "forward", "from": "2000-01-01"}, "ma", 1, 20), ({"k": "bonus"}, "mm", -20, -1),
              ({"k": "forward"}, "ba", 1, 250), ({"k": "reverse"}, "ba", -5, 5)]
    for flt, model, a_, b_ in combos:
        sel = [d for d in dash if all((d["k"] == v) if k == "k" else (d["l"] == v) if k == "l" else (d["d"] >= v) for k, v in flt.items())]
        if len(sel) < 3:
            continue
        AR = np.array([[np.nan if x is None else x for x in d[f"ar_{model}"]] for d in sel], dtype=float)
        S = np.array([d[f"s_{model}"] for d in sel])
        st = E.window_stats(AR, S, a_, b_, n_boot=10)
        st.pop("boot_lo", None); st.pop("boot_hi", None)
        parity.append({"filter": flt, "model": model, "a": a_, "b": b_, "stats": st, "path": E.caar_path(AR)})
    metrics = {"meta": {"pre": E.PRE, "post": E.POST, "estimation": E.EST, "min_est": E.MIN_EST, "windows": E.WINDOWS,
                        "indices": log.get("indices", {}), "missing": log.get("missing", []), "downloaded": log.get("downloaded")},
               "counts": counts, "results": res, "parity": parity, "extra": extra, "decades": decades, "events": ev_rows}
    (OUT / "metrics.json").write_text(json.dumps(clean(metrics), allow_nan=False))
    (OUT / "events_dashboard.json").write_text(json.dumps(dash, separators=(",", ":")))
    return metrics


if __name__ == "__main__":
    m = main()
    c = m["counts"]
    print({k: v for k, v in c.items() if k not in ("dropped", "not_splits")}, len(c["dropped"]), len(c["not_splits"]))
    print(c["dropped"])
    for g, st in m["results"]["mm"].items():
        if st is None:
            continue
        w = st["windows"]
        print(g, st["n_events"], {k: (v.get("n"), round(v.get("mean_car", float("nan")) * 100, 2), round(v.get("t", float("nan")), 2), round(v.get("bmp_t", float("nan")), 2)) for k, v in w.items()})
    print(m["extra"])
    print(m["decades"])
