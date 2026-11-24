"""5-minute Bitcoin (BTC-USD) data fetching and strictly causal dataset pipeline."""

from __future__ import annotations

import time
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Optional, Tuple

import numpy as np
import pandas as pd
import requests
import torch
from torch.utils.data import Dataset


COINBASE_CANDLES_URL = "https://api.exchange.coinbase.com/products/BTC-USD/candles"
BINANCE_US_KLINES_URL = "https://api.binance.us/api/v3/klines"


def _fetch_coinbase_5m(target_bars: int = 30000) -> pd.DataFrame:
    """Fetches historical 5-minute BTC-USD OHLCV candles from Coinbase public API."""
    granularity = 300  # 5 minutes in seconds
    step_bars = 295  # Strictly < 300 inclusive limit on Coinbase candles endpoint
    end_dt = datetime.now(timezone.utc).replace(second=0, microsecond=0)
    # Snap down to last completed 5-minute boundary
    end_dt = end_dt - timedelta(minutes=end_dt.minute % 5)

    all_rows = []
    session = requests.Session()
    session.headers.update({"User-Agent": "FFTFlow-BTC-Research/1.0"})

    n_calls = (target_bars + step_bars - 1) // step_bars
    cur_end = end_dt
    for call_idx in range(n_calls):
        cur_start = cur_end - timedelta(seconds=granularity * step_bars)
        params = {
            "start": cur_start.strftime("%Y-%m-%dT%H:%M:%SZ"),
            "end": cur_end.strftime("%Y-%m-%dT%H:%M:%SZ"),
            "granularity": granularity,
        }
        resp = session.get(COINBASE_CANDLES_URL, params=params, timeout=15)
        resp.raise_for_status()
        batch = resp.json()
        if not batch:
            break
        all_rows.extend(batch)
        cur_end = cur_start - timedelta(seconds=granularity)
        if (call_idx + 1) % 20 == 0:
            print(f"Fetched {len(all_rows):,} 5m BTC-USD candles from Coinbase...")
        time.sleep(0.08)

    if not all_rows:
        raise RuntimeError("Coinbase returned no candle data.")

    # Coinbase format: [timestamp, low, high, open, close, volume]
    df = pd.DataFrame(
        all_rows, columns=["timestamp", "low", "high", "open", "close", "volume"]
    )
    df = df.drop_duplicates(subset=["timestamp"]).sort_values("timestamp").reset_index(drop=True)
    df["datetime"] = pd.to_datetime(df["timestamp"], unit="s", utc=True)
    df = df[["datetime", "open", "high", "low", "close", "volume"]]
    for col in ["open", "high", "low", "close", "volume"]:
        df[col] = df[col].astype(np.float64)
    return df


def _fetch_binance_us_5m(target_bars: int = 30000) -> pd.DataFrame:
    """Fallback fetcher using Binance.US public 5-minute BTCUSDT klines."""
    max_per_req = 1000
    end_ms = int(time.time() * 1000)
    all_rows = []
    session = requests.Session()

    n_calls = (target_bars + max_per_req - 1) // max_per_req
    for _ in range(n_calls):
        params = {
            "symbol": "BTCUSDT",
            "interval": "5m",
            "endTime": end_ms,
            "limit": max_per_req,
        }
        resp = session.get(BINANCE_US_KLINES_URL, params=params, timeout=15)
        resp.raise_for_status()
        batch = resp.json()
        if not batch:
            break
        all_rows.extend(batch)
        end_ms = int(batch[0][0]) - 1
        time.sleep(0.08)

    if not all_rows:
        raise RuntimeError("Binance.US returned no kline data.")

    df = pd.DataFrame(
        [
            {
                "timestamp_ms": int(r[0]),
                "open": float(r[1]),
                "high": float(r[2]),
                "low": float(r[3]),
                "close": float(r[4]),
                "volume": float(r[5]),
            }
            for r in all_rows
        ]
    )
    df = df.drop_duplicates(subset=["timestamp_ms"]).sort_values("timestamp_ms").reset_index(drop=True)
    df["datetime"] = pd.to_datetime(df["timestamp_ms"], unit="ms", utc=True)
    return df[["datetime", "open", "high", "low", "close", "volume"]]


def fetch_or_load_btc_5m(
    csv_path: Path = Path("data/btc_usd_5m.csv"),
    target_bars: int = 30000,
    force_refresh: bool = False,
) -> pd.DataFrame:
    """Loads cached 5-minute BTC candles or fetches them from public exchange APIs."""
    if csv_path.exists() and not force_refresh:
        df = pd.read_csv(csv_path, parse_dates=["datetime"])
        return df

    try:
        print(f"Downloading ~{target_bars:,} 5-minute BTC-USD candles from Coinbase...")
        df = _fetch_coinbase_5m(target_bars=target_bars)
    except Exception as exc:
        print(f"Coinbase fetch failed ({exc}), falling back to Binance.US...")
        df = _fetch_binance_us_5m(target_bars=target_bars)

    # Regularize onto continuous 5-minute UTC grid (forward-fill tiny maintenance gaps <= 3 bars)
    df = df.set_index("datetime").sort_index()
    full_idx = pd.date_range(df.index.min(), df.index.max(), freq="5min", tz="UTC")
    df = df.reindex(full_idx)
    df["close"] = df["close"].ffill(limit=6)
    for col in ["open", "high", "low"]:
        df[col] = df[col].fillna(df["close"])
    df["volume"] = df["volume"].fillna(0.0)
    df = df.dropna(subset=["close"]).reset_index().rename(columns={"index": "datetime"})

    csv_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(csv_path, index=False)
    print(
        f"Saved {len(df):,} 5-minute BTC bars ({df['datetime'].iloc[0]} -> "
        f"{df['datetime'].iloc[-1]}) to {csv_path}"
    )
    return df


@dataclass
class PreparedBTCWindows:
    """Chronologically aligned, strictly causal windows for 5m BTC forecasting."""

    timestamps: np.ndarray  # timestamp at decision bar t
    current_price: np.ndarray  # (N,) close price at bar t
    future_prices: np.ndarray  # (N, H) close prices at t+1 .. t+H
    x_past: np.ndarray  # (N, L, 5) causal standardized features over t-L+1 .. t
    realized_vol: np.ndarray  # (N, 1) rolling 5m RMS volatility at bar t
    r_future: np.ndarray  # (N, H) future 5m log-returns


def build_causal_windows(
    df: pd.DataFrame,
    lookback: int = 144,
    horizon: int = 12,
) -> PreparedBTCWindows:
    """Builds strictly causal sliding windows with zero look-ahead bias."""
    close = df["close"].to_numpy(dtype=np.float64)
    open_ = df["open"].to_numpy(dtype=np.float64)
    high = df["high"].to_numpy(dtype=np.float64)
    low = df["low"].to_numpy(dtype=np.float64)
    vol = df["volume"].to_numpy(dtype=np.float64)
    dts = df["datetime"].to_numpy()

    # Bar-to-bar 5m log returns: r[i] = log(close[i] / close[i-1])
    log_close = np.log(close)
    ret = np.zeros_like(close)
    ret[1:] = np.diff(log_close)

    hl_range = np.log(np.maximum(high, low) / np.maximum(low, 1e-8))
    body_ratio = (close - open_) / (np.maximum(high - low, 0.0) + 1e-8 * close)
    log_vol = np.log1p(np.maximum(vol, 0.0))

    # Causal 12-bar (1-hour) exponential moving average of returns
    ema_ret = pd.Series(ret).ewm(span=12, adjust=False).mean().to_numpy()

    total = len(close)
    # Valid decision indices t: need ret[t-lookback+1 .. t] (so t-lookback+1 >= 1 -> t >= lookback)
    # and future returns ret[t+1 .. t+horizon] (so t + horizon < total)
    valid_t = np.arange(lookback, total - horizon)
    n_win = len(valid_t)

    # Vectorized sliding window indices
    past_offsets = np.arange(-lookback + 1, 1)[None, :]  # (1, L)
    fut_offsets = np.arange(1, horizon + 1)[None, :]  # (1, H)
    past_idx = valid_t[:, None] + past_offsets  # (N, L)
    fut_idx = valid_t[:, None] + fut_offsets  # (N, H)

    ret_win = ret[past_idx]  # (N, L)
    rng_win = hl_range[past_idx]  # (N, L)
    body_win = body_ratio[past_idx]  # (N, L)
    lvol_win = log_vol[past_idx]  # (N, L)
    ema_win = ema_ret[past_idx]  # (N, L)

    # Strictly causal per-window volatility & volume normalization (computed ONLY on past_idx)
    realized_vol = np.sqrt(np.mean(ret_win**2, axis=1, keepdims=True) + 1e-10)
    realized_vol = np.maximum(realized_vol, 1e-5)

    vol_mean = lvol_win.mean(axis=1, keepdims=True)
    vol_std = lvol_win.std(axis=1, keepdims=True) + 1e-5

    f_ret = np.clip(ret_win / realized_vol, -10.0, 10.0)
    f_rng = np.clip(rng_win / realized_vol, 0.0, 15.0)
    f_body = np.clip(body_win, -1.0, 1.0)
    f_vol = np.clip((lvol_win - vol_mean) / vol_std, -6.0, 6.0)
    f_ema = np.clip(ema_win / realized_vol, -6.0, 6.0)

    x_past = np.stack([f_ret, f_rng, f_body, f_vol, f_ema], axis=-1).astype(np.float32)
    r_future = ret[fut_idx].astype(np.float32)
    cur_price = close[valid_t].astype(np.float32)
    fut_prices = close[fut_idx].astype(np.float32)

    return PreparedBTCWindows(
        timestamps=dts[valid_t],
        current_price=cur_price,
        future_prices=fut_prices,
        x_past=x_past,
        realized_vol=realized_vol.astype(np.float32),
        r_future=r_future,
    )


def build_latest_inference_input(
    df: pd.DataFrame, lookback: int = 144
) -> Tuple[pd.Timestamp, float, torch.Tensor, torch.Tensor]:
    """Builds the live inference tensors for the very last 5-minute bar in `df`."""
    close = df["close"].to_numpy(dtype=np.float64)
    open_ = df["open"].to_numpy(dtype=np.float64)
    high = df["high"].to_numpy(dtype=np.float64)
    low = df["low"].to_numpy(dtype=np.float64)
    vol = df["volume"].to_numpy(dtype=np.float64)

    ret = np.zeros_like(close)
    ret[1:] = np.diff(np.log(close))
    hl_range = np.log(np.maximum(high, low) / np.maximum(low, 1e-8))
    body_ratio = (close - open_) / (np.maximum(high - low, 0.0) + 1e-8 * close)
    log_vol = np.log1p(np.maximum(vol, 0.0))
    ema_ret = pd.Series(ret).ewm(span=12, adjust=False).mean().to_numpy()

    sl = slice(-lookback, None)
    r_w = ret[sl]
    rv = float(max(np.sqrt(np.mean(r_w**2) + 1e-10), 1e-5))
    lv_w = log_vol[sl]
    lv_norm = (lv_w - lv_w.mean()) / (lv_w.std() + 1e-5)

    x = np.stack(
        [
            np.clip(r_w / rv, -10.0, 10.0),
            np.clip(hl_range[sl] / rv, 0.0, 15.0),
            np.clip(body_ratio[sl], -1.0, 1.0),
            np.clip(lv_norm, -6.0, 6.0),
            np.clip(ema_ret[sl] / rv, -6.0, 6.0),
        ],
        axis=-1,
    ).astype(np.float32)

    last_ts = pd.Timestamp(df["datetime"].iloc[-1])
    last_price = float(close[-1])
    return (
        last_ts,
        last_price,
        torch.from_numpy(x).unsqueeze(0),
        torch.tensor([[rv]], dtype=torch.float32),
    )


class BTCWindowDataset(Dataset):
    """PyTorch Dataset wrapping chronological slices of `PreparedBTCWindows`."""

    def __init__(self, windows: PreparedBTCWindows, start: int, end: int) -> None:
        self.x_past = torch.from_numpy(windows.x_past[start:end])
        self.realized_vol = torch.from_numpy(windows.realized_vol[start:end])
        self.r_future = torch.from_numpy(windows.r_future[start:end])
        self.current_price = torch.from_numpy(windows.current_price[start:end])
        self.future_prices = torch.from_numpy(windows.future_prices[start:end])
        self.timestamps = windows.timestamps[start:end]

    def __len__(self) -> int:
        return len(self.x_past)

    def __getitem__(self, idx: int):
        return (
            self.x_past[idx],
            self.realized_vol[idx],
            self.r_future[idx],
            self.current_price[idx],
            self.future_prices[idx],
        )


def chronological_split(
    windows: PreparedBTCWindows,
    train_frac: float = 0.75,
    val_frac: float = 0.125,
    embargo: int = 12,
) -> Tuple[BTCWindowDataset, BTCWindowDataset, BTCWindowDataset]:
    """Splits windows chronologically with an embargo gap to prevent target overlap."""
    n = len(windows.x_past)
    train_end = int(n * train_frac)
    val_start = train_end + embargo
    val_end = int(n * (train_frac + val_frac))
    test_start = val_end + embargo
    return (
        BTCWindowDataset(windows, 0, train_end),
        BTCWindowDataset(windows, val_start, val_end),
        BTCWindowDataset(windows, test_start, n),
    )


if __name__ == "__main__":
    fetch_or_load_btc_5m()
