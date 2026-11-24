"""Standalone CLI to predict the next 60 minutes of 5m BTC-USD prices from checkpoint."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
import torch

from fftflow import ConditionalFFTFlow
from fftflow.btc_data import build_latest_inference_input, fetch_or_load_btc_5m


def select_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def main() -> None:
    parser = argparse.ArgumentParser(description="Forecast 5-minute BTC-USD prices using trained FFTFlow.")
    parser.add_argument("--refresh-data", action="store_true", help="Fetch latest 5m candles from Coinbase.")
    parser.add_argument("--samples", type=int, default=4096, help="Number of Monte Carlo sample paths.")
    args = parser.parse_args()

    root = Path(__file__).resolve().parent
    ckpt_path = root / "checkpoints" / "btc_5m_fftflow.pt"
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Checkpoint not found at {ckpt_path}. Run `python train_btc.py` first.")

    device = select_device()
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=True)
    lookback = int(ckpt.get("lookback", 144))
    horizon = int(ckpt.get("horizon", 12))

    model = ConditionalFFTFlow(
        lookback=lookback,
        horizon=horizon,
        in_channels=5,
        context_dim=96,
        num_flow_layers=8,
        hidden_dims=(128, 128),
        dropout=0.12,
        base_dist="student_t",
    ).to(device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()

    df = fetch_or_load_btc_5m(
        csv_path=root / "data" / "btc_usd_5m.csv",
        target_bars=600,
        force_refresh=args.refresh_data,
    )
    last_ts, last_price, x_live, v_live = build_latest_inference_input(df, lookback=lookback)
    pred = model.predict_prices(
        torch.tensor([last_price], device=device),
        x_live.to(device),
        v_live.to(device),
        num_samples=args.samples,
    )

    med = pred["median_price"][0].cpu().numpy()
    mean = pred["mean_price"][0].cpu().numpy()
    q10 = pred["q10"][0].cpu().numpy()
    q25 = pred["q25"][0].cpu().numpy()
    q75 = pred["q75"][0].cpu().numpy()
    q90 = pred["q90"][0].cpu().numpy()
    r_paths = pred["return_paths"][0].cpu().numpy()
    cum_r = r_paths.cumsum(axis=-1)

    print(f"\nBTC-USD 5-Minute Forecast | Base Candle: {last_ts.strftime('%Y-%m-%d %H:%M UTC')}")
    print(f"Current Price: ${last_price:,.2f} | Rolling 5m Vol: {float(v_live.item())*10000:.2f} bps\n")
    print(f"{'Step':<6} {'Time (UTC)':<21} {'Median ($)':>12} {'Mean ($)':>12} {'50% Band ($)':>25} {'80% Band ($)':>25} {'P(>Now)':>8}")
    print("-" * 114)
    for k in range(horizon):
        ts_k = (last_ts + pd.Timedelta(minutes=5 * (k + 1))).strftime("%Y-%m-%d %H:%M UTC")
        p_up = float((cum_r[:, k] > 0.0).mean()) * 100.0
        b50 = f"[{q25[k]:,.0f}, {q75[k]:,.0f}]"
        b80 = f"[{q10[k]:,.0f}, {q90[k]:,.0f}]"
        print(
            f"+{5*(k+1):2d}m   {ts_k:<21} {med[k]:>12,.2f} {mean[k]:>12,.2f} {b50:>25} {b80:>25} {p_up:>7.1f}%"
        )


if __name__ == "__main__":
    main()
