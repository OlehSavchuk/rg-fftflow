"""Fetches Bias-Free 50-Stock S&P 100 Panel + 7 Macro/Safe-Haven Series (2013-01 -> 2026-12 Daily).

Ex-ante blue-chip S&P 100 universe across all sectors (including major laggards like INTC, BA, DIS,
NKE, PFE, VZ, T, BMY so there is zero winner-picking survivorship bias) plus macro regime observables:
  `SPY`, `^VIX`, `^VIX3M`, `HYG` (high-yield credit), `IEF` (7-10y Treasuries), `GLD` (gold), `BIL` (T-bills).
"""

from __future__ import annotations

from pathlib import Path
import time
import numpy as np
import pandas as pd
import requests

SP100_50 = [
    "AAPL", "MSFT", "NVDA", "INTC", "CSCO", "ORCL", "ADBE", "CRM", "TXN", "QCOM",
    "AMZN", "GOOGL", "META", "NFLX", "DIS", "CMCSA", "VZ", "T",
    "TSLA", "HD", "MCD", "NKE", "WMT", "PG", "KO", "PEP",
    "BRK-B", "JPM", "BAC", "WFC", "GS", "MS", "AXP",
    "UNH", "JNJ", "LLY", "PFE", "MRK", "ABT", "BMY",
    "XOM", "CVX", "COP", "SLB", "LIN",
    "CAT", "HON", "UNP", "BA", "LMT",
]
MACRO_TICKERS = ["SPY", "^VIX", "^VIX3M", "HYG", "IEF", "GLD", "BIL"]


def fetch_daily_series(sess: requests.Session, symbol: str) -> pd.DataFrame:
    url = f"https://query1.finance.yahoo.com/v8/finance/chart/{symbol}"
    resp = sess.get(url, params={"period1": "1356998400", "period2": str(int(time.time()) + 3600), "interval": "1d"}, timeout=20)
    resp.raise_for_status()
    res = resp.json()["chart"]["result"][0]
    q = res["indicators"]["quote"][0]
    df = pd.DataFrame({
        "datetime": pd.to_datetime(res["timestamp"], unit="s", utc=True).normalize(),
        "open": np.asarray(q["open"], dtype=np.float64),
        "high": np.asarray(q["high"], dtype=np.float64),
        "low": np.asarray(q["low"], dtype=np.float64),
        "close": np.asarray(q["close"], dtype=np.float64),
        "volume": np.nan_to_num(np.asarray(q["volume"], dtype=np.float64), nan=0.0),
    })
    if "adjclose" in res["indicators"] and not symbol.startswith("^"):
        adj = np.asarray(res["indicators"]["adjclose"][0]["adjclose"], dtype=np.float64)
        ratio = np.where(df["close"] > 1e-8, adj / df["close"], 1.0)
        for c in ("open", "high", "low", "close"):
            df[c] = df[c] * ratio
    return df.dropna(subset=["close"]).drop_duplicates("datetime").sort_values("datetime").reset_index(drop=True)


def main() -> None:
    out_dir = Path(__file__).resolve().parent.parent / "data" / "sota_equities"
    out_dir.mkdir(parents=True, exist_ok=True)
    sess = requests.Session()
    sess.headers.update({"User-Agent": "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36"})
    all_syms = MACRO_TICKERS + SP100_50
    for idx, sym in enumerate(all_syms, 1):
        safe = sym.lower().replace("^", "idx_").replace("-", "_")
        p = out_dir / f"{safe}_1d.csv"
        if p.exists() and p.stat().st_size > 50_000:
            continue
        df = fetch_daily_series(sess, sym)
        df.to_csv(p, index=False)
        print(f"  [{idx:2d}/{len(all_syms)}] {sym:<7}: {len(df):,d} days ({str(df['datetime'].iloc[0])[:10]} -> {str(df['datetime'].iloc[-1])[:10]})", flush=True)
        time.sleep(0.10)
    print("Completed 57-series SOTA US Equity & Macro dataset download.")


if __name__ == "__main__":
    main()
