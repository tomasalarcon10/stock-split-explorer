"""Download full price and split histories for the 85-company universe and their market indices (yfinance).

    python src/download.py

Writes data/raw/prices.csv.gz (long format: date, ticker, close, adj_close, volume, split) and
data/raw/download_log.json. 'close' is Yahoo's split-adjusted close; 'adj_close' also adjusts for dividends;
'split' is the split ratio on its ex-date (0 on other days).
"""
import json
import subprocess
import sys
import time
from pathlib import Path

try:
    import pandas as pd
    import yfinance as yf
except ImportError:
    subprocess.check_call([sys.executable, "-m", "pip", "install", "--quiet", "yfinance", "pandas"])
    import pandas as pd
    import yfinance as yf

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
RAW.mkdir(parents=True, exist_ok=True)
CFG = json.load(open(ROOT / "data" / "universe.json"))


def history(sym):
    for attempt in range(4):
        try:
            h = yf.Ticker(sym).history(start=CFG["start"], auto_adjust=False, actions=True)
            if len(h):
                h.index = h.index.tz_localize(None).normalize()
                return pd.DataFrame({"date": h.index, "ticker": sym, "close": h["Close"].values, "adj_close": h["Adj Close"].values,
                                     "volume": h["Volume"].values, "split": h["Stock Splits"].values})
            return None
        except Exception as e:
            print(f"  retry {attempt + 1} for {sym}: {e}")
            time.sleep(6 * (attempt + 1))
    return None


def suffix(y):
    return "." + y.split(".")[-1] if "." in y and not y.endswith(("-A", "-B")) else ""


if __name__ == "__main__":
    frames, log = [], {"stocks": {}, "indices": {}, "missing": []}
    for c in CFG["companies"]:
        h = history(c["yahoo"])
        if h is None:
            log["missing"].append(c["yahoo"]); print(f"{c['yahoo']:16s} MISSING"); continue
        n_split = int((h["split"] > 0).sum())
        frames.append(h)
        log["stocks"][c["yahoo"]] = {"first": str(h["date"].min().date()), "days": len(h), "splits": n_split}
        print(f"{c['yahoo']:16s} {h['date'].min().date()} to {h['date'].max().date()}  {len(h):6d} days  {n_split} splits")
        time.sleep(0.5)
    needed = sorted({suffix(c["yahoo"]) for c in CFG["companies"]})
    got = {}
    for sfx in needed:
        for sym in CFG["market_index"].get(sfx, []) + [CFG["fallback_index"]]:
            if sym not in got:
                got[sym] = history(sym)
                if got[sym] is not None and len(got[sym]) > 500:
                    frames.append(got[sym])
            h = got[sym]
            if h is not None and len(h) > 500:
                log["indices"][sfx or "US"] = sym
                print(f"index for '{sfx or 'US'}': {sym} from {h['date'].min().date()}")
                break
    df = pd.concat(frames, ignore_index=True)
    df.to_csv(RAW / "prices.csv.gz", index=False, compression="gzip")
    log["downloaded"] = pd.Timestamp.now().isoformat(timespec="seconds")
    log["rows"] = len(df)
    json.dump(log, open(RAW / "download_log.json", "w"), indent=1)
    print(f"\n{len(log['stocks'])}/{len(CFG['companies'])} stocks, {sum(v['splits'] for v in log['stocks'].values())} splits. Missing: {log['missing'] or 'none'}")
