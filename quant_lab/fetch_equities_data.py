"""Fetches 10-Stock US Equity OHLCV Data (1h Intraday 2y & 1d Multi-Cycle 2013-2026).

Universe includes user-requested anchors (`SPY`, `AAPL`, `TSLA`, `BRK-B`) plus 6 orthogonal
liquid S&P 500 leaders across Tech/AI, Cloud, Consumer/Social, Banking, and Energy:
  `["SPY", "AAPL", "TSLA", "BRK-B", "NVDA", "MSFT", "AMZN", "META", "JPM", "XOM"]`
"""

from __future__ import annotations

from pathlib import Path
import time
import numpy as np
import pandas as pd
import requests

STOCK_UNIVERSE = ["SPY", "AAPL", "TSLA", "BRK-B", "NVDA", "MSFT", "AMZN", "META", "JPM", "XOM"]


def fetch_yahoo_chart(sess: requests.Session, symbol: str, interval: str) -> pd.DataFrame:
    url = f"https://query1.finance.yahoo.com/v8/finance/chart/{symbol}"
    params = (
        {"range": "730d", "interval": "1h", "includePrePost": "false"}
        if interval == "1h"
        else {"period1": "1356998400", "period2": str(int(time.time()) + 3600), "interval": "1d"}
    )
    resp = sess.get(url, params=params, timeout=20)
    resp.raise_for_status()
    res = resp.json()["chart"]["result"][0]
    ts = res["timestamp"]
    q = res["indicators"]["quote"][0]
    df = pd.DataFrame({
        "datetime": pd.to_datetime(ts, unit="s", utc=True),
        "open": np.asarray(q["open"], dtype=np.float64),
        "high": np.asarray(q["high"], dtype=np.float64),
        "low": np.asarray(q["low"], dtype=np.float64),
        "close": np.asarray(q["close"], dtype=np.float64),
        "volume": np.asarray(q["volume"], dtype=np.float64),
    })
    if interval == "1d" and "adjclose" in res["indicators"]:
        adj = np.asarray(res["indicators"]["adjclose"][0]["adjclose"], dtype=np.float64)
        ratio = np.where(df["close"] > 1e-8, adj / df["close"], 1.0)
        for c in ("open", "high", "low", "close"):
            df[c] = df[c] * ratio
    df = df.dropna(subset=["open", "high", "low", "close"]).drop_duplicates("datetime").sort_values("datetime").reset_index(drop=True)
    return df[df["close"] > 0.0].reset_index(drop=True)


def main() -> None:
    out_dir = Path(__file__).resolve().parent.parent / "data" / "equities"
    out_dir.mkdir(parents=True, exist_ok=True)
    sess = requests.Session()
    sess.headers.update({"User-Agent": "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36"})
    for iv in ("1h", "1d"):
        for sym in STOCK_UNIVERSE:
            df = fetch_yahoo_chart(sess, sym, iv)
            p = out_dir / f"{sym.lower().replace('-', '_')}_{iv}.csv"
            df.to_csv(p, index=False)
            print(f"  [{iv}] {sym:<6}: {len(df):,d} bars ({str(df['datetime'].iloc[0])[:10]} -> {str(df['datetime'].iloc[-1])[:10]})")
            time.sleep(0.15)


if __name__ == "__main__":
    main()
