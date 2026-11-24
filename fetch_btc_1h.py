"""Fetch ~3.4 years (30,000 bars) of 1-hour BTC-USD candles from Coinbase for 2h/6h/1d analysis."""

from datetime import datetime, timedelta, timezone
from pathlib import Path
import time

import numpy as np
import pandas as pd
import requests

COINBASE_URL = "https://api.exchange.coinbase.com/products/BTC-USD/candles"


def fetch_btc_1h(csv_path: Path, target_bars: int = 30000) -> pd.DataFrame:
    if csv_path.exists():
        return pd.read_csv(csv_path, parse_dates=["datetime"])

    granularity = 3600  # 1 hour
    step_bars = 295
    end_dt = datetime.now(timezone.utc).replace(minute=0, second=0, microsecond=0)
    session = requests.Session()
    session.headers.update({"User-Agent": "FFTFlow-BTC-Research/1.0"})

    all_rows = []
    cur_end = end_dt
    n_calls = (target_bars + step_bars - 1) // step_bars
    for i in range(n_calls):
        cur_start = cur_end - timedelta(seconds=granularity * step_bars)
        params = {
            "start": cur_start.strftime("%Y-%m-%dT%H:%M:%SZ"),
            "end": cur_end.strftime("%Y-%m-%dT%H:%M:%SZ"),
            "granularity": granularity,
        }
        resp = session.get(COINBASE_URL, params=params, timeout=15)
        resp.raise_for_status()
        batch = resp.json()
        if not batch:
            break
        all_rows.extend(batch)
        cur_end = cur_start - timedelta(seconds=granularity)
        if (i + 1) % 25 == 0:
            print(f"Fetched {len(all_rows):,} 1h BTC-USD bars...")
        time.sleep(0.06)

    df = pd.DataFrame(all_rows, columns=["timestamp", "low", "high", "open", "close", "volume"])
    df = df.drop_duplicates("timestamp").sort_values("timestamp").reset_index(drop=True)
    df["datetime"] = pd.to_datetime(df["timestamp"], unit="s", utc=True)
    df = df[["datetime", "open", "high", "low", "close", "volume"]].set_index("datetime")
    full_idx = pd.date_range(df.index.min(), df.index.max(), freq="1h", tz="UTC")
    df = df.reindex(full_idx)
    df["close"] = df["close"].ffill(limit=6)
    for c in ["open", "high", "low"]:
        df[c] = df[c].fillna(df["close"])
    df["volume"] = df["volume"].fillna(0.0)
    df = df.dropna(subset=["close"]).reset_index().rename(columns={"index": "datetime"})

    csv_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(csv_path, index=False)
    print(f"Saved {len(df):,} 1h bars ({df['datetime'].iloc[0]} -> {df['datetime'].iloc[-1]}) to {csv_path}")
    return df


if __name__ == "__main__":
    root = Path(__file__).resolve().parent
    fetch_btc_1h(root / "data" / "btc_usd_1h.csv", target_bars=30000)
