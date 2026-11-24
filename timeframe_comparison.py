"""Empirical comparison of ConditionalFFTFlow across 2-hour, 6-hour, and 1-day BTC windows."""

from __future__ import annotations

import copy
import json
import math
from pathlib import Path
from typing import Dict

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
import torch
from torch.utils.data import DataLoader

from fftflow import ConditionalFFTFlow
from fftflow.btc_data import build_causal_windows, chronological_split


def select_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def resample_ohlcv(df_1h: pd.DataFrame, rule: str) -> pd.DataFrame:
    df = df_1h.copy()
    df["datetime"] = pd.to_datetime(df["datetime"], utc=True)
    df = df.set_index("datetime").sort_index()
    agg = (
        df.resample(rule, label="right", closed="right")
        .agg({"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"})
        .dropna(subset=["close"])
        .reset_index()
    )
    return agg


def run_timeframe_experiment(
    df_tf: pd.DataFrame,
    label: str,
    bars_per_year: float,
    lookback: int,
    horizon: int,
    compact: bool = False,
    fee_bps: float = 3.0,
) -> Dict:
    windows = build_causal_windows(df_tf, lookback=lookback, horizon=horizon)
    # Use 70% train, 15% val, 15% out-of-sample test (~6+ months OOS on 3.4y data)
    train_ds, val_ds, test_ds = chronological_split(
        windows, train_frac=0.70, val_frac=0.15, embargo=horizon
    )

    device = select_device()
    torch.manual_seed(42)
    np.random.seed(42)

    bsz = 64 if compact else 128
    train_loader = DataLoader(
        train_ds,
        batch_size=bsz,
        shuffle=True,
        drop_last=False,
        generator=torch.Generator().manual_seed(42),
    )
    val_loader = DataLoader(val_ds, batch_size=256, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=256, shuffle=False)

    model = ConditionalFFTFlow(
        lookback=lookback,
        horizon=horizon,
        in_channels=5,
        context_dim=48 if compact else 80,
        num_flow_layers=4 if compact else 6,
        hidden_dims=(64, 64) if compact else (128, 128),
        dropout=0.20 if compact else 0.15,
        base_dist="student_t",
    ).to(device)

    epochs = 22 if compact else 15
    lr = 6e-4
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=5e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=lr * 0.05)

    best_val = float("inf")
    best_state = copy.deepcopy(model.state_dict())

    for _ in range(epochs):
        model.train()
        for xb, vb, rb, _, _ in train_loader:
            xb, vb, rb = xb.to(device), vb.to(device), rb.to(device)
            opt.zero_grad()
            loss = -model.log_prob(rb, xb, vb).mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
        sched.step()

        model.eval()
        v_nll, v_n = 0.0, 0
        with torch.no_grad():
            for xb, vb, rb, _, _ in val_loader:
                xb, vb, rb = xb.to(device), vb.to(device), rb.to(device)
                v_nll += float((-model.log_prob(rb, xb, vb)).sum().item())
                v_n += len(xb)
        if v_nll / v_n < best_val:
            best_val = v_nll / v_n
            best_state = copy.deepcopy(model.state_dict())

    model.load_state_dict(best_state)
    model.eval()

    # 1. Exact OOS NLL per bar vs Rolling-Vol Gaussian GBM
    flow_nll, gbm_nll, n_te = 0.0, 0.0, 0
    with torch.no_grad():
        for xb, vb, rb, _, _ in test_loader:
            xb, vb, rb = xb.to(device), vb.to(device), rb.to(device)
            flow_nll += float((-model.log_prob(rb, xb, vb)).sum().item())
            g_lp = -0.5 * ((rb / vb).pow(2) + 2.0 * torch.log(vb) + math.log(2.0 * math.pi)).sum(-1)
            gbm_nll += float((-g_lp).sum().item())
            n_te += len(xb)
    ll_gain_per_bar = (gbm_nll - flow_nll) / (n_te * horizon)

    # 2. Step-by-step (1-bar ahead, non-overlapping!) trading & volatility backtest on Test set
    all_r_samples = []
    with torch.no_grad():
        for i in range(0, len(test_ds), 256):
            xb = test_ds.x_past[i : i + 256].to(device)
            vb = test_ds.realized_vol[i : i + 256].to(device)
            s_ret = model.sample_returns(xb, vb, num_samples=2048).cpu().numpy()
            all_r_samples.append(s_ret)
    r_sim = np.concatenate(all_r_samples, axis=0)  # (N_test, S, H)

    # Non-overlapping 1-bar trading steps (each bar IS one 2h / 6h / 1d window!)
    r1_sim = r_sim[:, :, 0]  # next bar return distribution (N_test, S)
    r1_true = test_ds.r_future[:, 0].numpy()

    pred_mean = r1_sim.mean(axis=1)
    pred_std = r1_sim.std(axis=1) + 1e-8
    p_up = (r1_sim > 0.0).mean(axis=1)

    # Volatility correlation (predicted |r_1| std vs realized |r_1|)
    vol_corr, _ = spearmanr(pred_std, np.abs(r1_true))

    # A) Binary sign trading (always +/-1)
    pos_bin = np.where(p_up > 0.5, 1.0, -1.0)
    turnover_bin = np.abs(np.diff(np.concatenate([[0.0], pos_bin])))
    fee = fee_bps * 1e-4
    net_bin = pos_bin * r1_true - turnover_bin * fee
    sharpe_bin = float(net_bin.mean() / (net_bin.std() + 1e-9) * np.sqrt(bars_per_year))

    # B) Distribution-aware fractional sizing (continuous z-score / Kelly-style weight in [-1, 1])
    # Smoothly scales position by signal-to-volatility ratio: z = pred_mean / pred_std
    raw_signal = pred_mean / pred_std
    pos_kelly = np.tanh(4.0 * raw_signal)
    turnover_kelly = np.abs(np.diff(np.concatenate([[0.0], pos_kelly])))
    net_kelly = pos_kelly * r1_true - turnover_kelly * fee
    sharpe_kelly = float(net_kelly.mean() / (net_kelly.std() + 1e-9) * np.sqrt(bars_per_year))

    # C) Volatility-Targeted Long Overlay vs Buy & Hold (uses flow's predicted std to cap risk!)
    target_bar_vol = float(np.median(pred_std))
    vol_wt = np.clip(target_bar_vol / pred_std, 0.25, 1.5)
    turnover_vt = np.abs(np.diff(np.concatenate([[1.0], vol_wt])))
    net_vt = vol_wt * r1_true - turnover_vt * fee
    sharpe_vt = float(net_vt.mean() / (net_vt.std() + 1e-9) * np.sqrt(bars_per_year))
    sharpe_bh = float(r1_true.mean() / (r1_true.std() + 1e-9) * np.sqrt(bars_per_year))

    def max_dd(log_rets: np.ndarray) -> float:
        eq = np.exp(np.cumsum(log_rets))
        peak = np.maximum.accumulate(eq)
        return float(((eq - peak) / peak).min() * 100.0)

    win_rate = float(((p_up > 0.5) == (r1_true > 0.0)).mean() * 100.0)
    bar_move_bps = float(np.mean(np.abs(r1_true)) * 10000.0)

    return {
        "timeframe": label,
        "test_bars": int(len(test_ds)),
        "test_period_start": str(pd.Timestamp(test_ds.timestamps[0]))[:10],
        "test_period_end": str(pd.Timestamp(test_ds.timestamps[-1]))[:10],
        "avg_abs_bar_move_bps": round(bar_move_bps, 1),
        "fee_as_pct_of_move": round((2 * fee_bps) / bar_move_bps * 100.0, 1),
        "ll_gain_per_bar_nats": round(ll_gain_per_bar, 4),
        "vol_spearman_r": round(float(vol_corr), 3),
        "dir_win_rate_pct": round(win_rate, 2),
        "binary_net_cum_pct": round(float((np.exp(net_bin.sum()) - 1.0) * 100.0), 2),
        "binary_net_sharpe": round(sharpe_bin, 2),
        "kelly_net_cum_pct": round(float((np.exp(net_kelly.sum()) - 1.0) * 100.0), 2),
        "kelly_net_sharpe": round(sharpe_kelly, 2),
        "kelly_max_dd_pct": round(max_dd(net_kelly), 2),
        "buy_hold_cum_pct": round(float((np.exp(r1_true.sum()) - 1.0) * 100.0), 2),
        "buy_hold_sharpe": round(sharpe_bh, 2),
        "buy_hold_max_dd_pct": round(max_dd(r1_true), 2),
        "vol_target_cum_pct": round(float((np.exp(net_vt.sum()) - 1.0) * 100.0), 2),
        "vol_target_sharpe": round(sharpe_vt, 2),
        "vol_target_max_dd_pct": round(max_dd(net_vt), 2),
    }


def main() -> None:
    root = Path(__file__).resolve().parent
    df_1h = pd.read_csv(root / "data" / "btc_usd_1h.csv", parse_dates=["datetime"])
    print(f"Loaded {len(df_1h):,} 1-hour BTC-USD bars ({df_1h['datetime'].iloc[0]} -> {df_1h['datetime'].iloc[-1]})")

    configs = [
        ("2-Hour", resample_ohlcv(df_1h, "2h"), 365.25 * 12, 84, 12, False),
        ("6-Hour", resample_ohlcv(df_1h, "6h"), 365.25 * 4, 56, 4, False),
        ("1-Day (24h)", resample_ohlcv(df_1h, "1D"), 365.25, 32, 4, True),
    ]

    summary = {}
    for label, df_tf, bpy, lb, hz, comp in configs:
        res = run_timeframe_experiment(
            df_tf, label=label, bars_per_year=bpy, lookback=lb, horizon=hz, compact=comp, fee_bps=3.0
        )
        summary[label] = res
        print(
            f"[{label:<11}] TestBars={res['test_bars']:>4} ({res['test_period_start']}..{res['test_period_end']}) | "
            f"Move={res['avg_abs_bar_move_bps']:>5.1f}bps (Fee={res['fee_as_pct_of_move']:>4.1f}% of move) | "
            f"Win={res['dir_win_rate_pct']:>5.2f}% | VolCorr={res['vol_spearman_r']:.3f} | "
            f"KellyNet={res['kelly_net_cum_pct']:+6.2f}% (Sharpe {res['kelly_net_sharpe']:+5.2f}) | "
            f"VolTarget Sharpe={res['vol_target_sharpe']:+5.2f} (vs B&H {res['buy_hold_sharpe']:+5.2f}, DD {res['vol_target_max_dd_pct']:.1f}% vs {res['buy_hold_max_dd_pct']:.1f}%)"
        )

    out_path = root / "outputs" / "timeframe_comparison.json"
    out_path.write_text(json.dumps(summary, indent=2))
    print(f"\nSaved timeframe comparison to {out_path}")


if __name__ == "__main__":
    main()
