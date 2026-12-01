"""Fetch ~3.4 years (30,200 bars) of 1-hour candles for the June-2023 Top-10 liquid universe.

Universe selected strictly ex-ante as of June 2023 (top liquid non-stablecoin assets on
Coinbase + major perp venues) to avoid survivorship / hindsight selection bias:
  BTC, ETH, SOL, XRP, DOGE, ADA, AVAX, LINK, DOT, LTC
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timedelta, timezone
from pathlib import Path
import shutil
import time

import pandas as pd
import requests

UNIVERSE = [
    "BTC-USD",
    "ETH-USD",
    "SOL-USD",
    "XRP-USD",
    "DOGE-USD",
    "ADA-USD",
    "AVAX-USD",
    "LINK-USD",
    "DOT-USD",
    "LTC-USD",
]


def fetch_pair_1h(pair: str, out_dir: Path, target_bars: int = 30240) -> tuple[str, int, str, str]:
    csv_path = out_dir / f"{pair.lower().replace('-', '_')}_1h.csv"
    if csv_path.exists():
        df = pd.read_csv(csv_path, parse_dates=["datetime"])
        return pair, len(df), str(df["datetime"].iloc[0]), str(df["datetime"].iloc[-1])

    url = f"https://api.exchange.coinbase.com/products/{pair}/candles"
    granularity = 3600
    step_bars = 295
    end_dt = datetime.now(timezone.utc).replace(minute=0, second=0, microsecond=0)
    session = requests.Session()
    session.headers.update({"User-Agent": "RG-FFTFlow-QuantLab/1.0"})

    all_rows = []
    cur_end = end_dt
    n_calls = (target_bars + step_bars - 1) // step_bars
    for _ in range(n_calls):
        cur_start = cur_end - timedelta(seconds=granularity * step_bars)
        params = {
            "start": cur_start.strftime("%Y-%m-%dT%H:%M:%SZ"),
            "end": cur_end.strftime("%Y-%m-%dT%H:%M:%SZ"),
            "granularity": granularity,
        }
        for attempt in range(4):
            resp = session.get(url, params=params, timeout=15)
            if resp.status_code == 429:
                time.sleep(0.5 * (attempt + 1))
                continue
            resp.raise_for_status()
            break
        batch = resp.json()
        if not batch:
            break
        all_rows.extend(batch)
        cur_end = cur_start - timedelta(seconds=granularity)
        time.sleep(0.08)

    if not all_rows:
        raise RuntimeError(f"No data returned for {pair}")

    df = pd.DataFrame(all_rows, columns=["timestamp", "low", "high", "open", "close", "volume"])
    df = df.drop_duplicates("timestamp").sort_values("timestamp").reset_index(drop=True)
    df["datetime"] = pd.to_datetime(df["timestamp"], unit="s", utc=True)
    df = df[["datetime", "open", "high", "low", "close", "volume"]].set_index("datetime")
    full_idx = pd.date_range(df.index.min(), df.index.max(), freq="1h", tz="UTC")
    df = df.reindex(full_idx)
    df["close"] = df["close"].ffill(limit=12)
    for c in ["open", "high", "low"]:
        df[c] = df[c].fillna(df["close"])
    df["volume"] = df["volume"].fillna(0.0)
    df = df.dropna(subset=["close"]).reset_index().rename(columns={"index": "datetime"})

    out_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(csv_path, index=False)
    return pair, len(df), str(df["datetime"].iloc[0]), str(df["datetime"].iloc[-1])


def main() -> None:
    root = Path(__file__).resolve().parent
    data_dir = root / "data"
    data_dir.mkdir(parents=True, exist_ok=True)

    # Reuse existing BTC-USD if already downloaded in fftflow-btc/data/
    existing_btc = root.parent / "fftflow-btc" / "data" / "btc_usd_1h.csv"
    target_btc = data_dir / "btc_usd_1h.csv"
    if existing_btc.exists() and not target_btc.exists():
        shutil.copy2(existing_btc, target_btc)

    t0 = time.time()
    with ThreadPoolExecutor(max_workers=3) as pool:
        futs = {pool.submit(fetch_pair_1h, p, data_dir): p for p in UNIVERSE}
        for fut in as_completed(futs):
            pair = futs[fut]
            try:
                p, n, s, e = fut.result()
                print(f"[{p:<8}] {n:>6,} bars ({s[:10]} -> {e[:10]})")
            except Exception as exc:
                print(f"[{pair:<8}] FAILED: {exc}")
    print(f"Done in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
