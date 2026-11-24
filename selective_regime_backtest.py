"""Strict out-of-sample test of selective trading filters:
1. Flow signal only when Flow-predicted volatility is low
2. Obvious momentum only (sit in cash during chop)
3. Combined: Obvious momentum gated & sized by ConditionalFFTFlow predicted volatility/tail-risk

Evaluated across a 2-year walk-forward out-of-sample period (4 semi-annual folds:
bull, chop, rally, and bear regimes) on 6-hour and 2-hour BTC-USD candles with 3 bps/leg fees.
"""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, TensorDataset

from fftflow import ConditionalFFTFlow
from fftflow.btc_data import build_causal_windows
from timeframe_comparison import resample_ohlcv, select_device


def train_flow_fold(
    x_tr: np.ndarray,
    v_tr: np.ndarray,
    r_tr: np.ndarray,
    x_va: np.ndarray,
    v_va: np.ndarray,
    r_va: np.ndarray,
    lookback: int,
    horizon: int,
    device: torch.device,
) -> ConditionalFFTFlow:
    torch.manual_seed(42)
    np.random.seed(42)
    tr_loader = DataLoader(
        TensorDataset(torch.from_numpy(x_tr), torch.from_numpy(v_tr), torch.from_numpy(r_tr)),
        batch_size=128,
        shuffle=True,
        generator=torch.Generator().manual_seed(42),
    )
    va_loader = DataLoader(
        TensorDataset(torch.from_numpy(x_va), torch.from_numpy(v_va), torch.from_numpy(r_va)),
        batch_size=256,
    )
    model = ConditionalFFTFlow(
        lookback=lookback,
        horizon=horizon,
        in_channels=5,
        context_dim=64,
        num_flow_layers=6,
        hidden_dims=(96, 96),
        dropout=0.15,
        base_dist="student_t",
    ).to(device)

    epochs = 14
    lr = 6e-4
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=5e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=lr * 0.05)
    best_val = float("inf")
    best_state = copy.deepcopy(model.state_dict())

    for _ in range(epochs):
        model.train()
        for xb, vb, rb in tr_loader:
            xb, vb, rb = xb.to(device), vb.to(device), rb.to(device)
            opt.zero_grad()
            loss = -model.log_prob(rb, xb, vb).mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
        sched.step()

        model.eval()
        vnll, vn = 0.0, 0
        with torch.no_grad():
            for xb, vb, rb in va_loader:
                xb, vb, rb = xb.to(device), vb.to(device), rb.to(device)
                vnll += float((-model.log_prob(rb, xb, vb)).sum().item())
                vn += len(xb)
        if vnll / vn < best_val:
            best_val = vnll / vn
            best_state = copy.deepcopy(model.state_dict())

    model.load_state_dict(best_state)
    model.eval()
    return model


def eval_strategy(pos: np.ndarray, r_true: np.ndarray, bars_per_year: float, fee_bps: float = 3.0) -> Dict:
    fee = fee_bps * 1e-4
    turnover = np.abs(np.diff(np.concatenate([[0.0], pos])))
    net = pos * r_true - turnover * fee
    gross = pos * r_true

    active_mask = np.abs(pos) > 1e-4
    pct_time_in_mkt = float(active_mask.mean() * 100.0)
    n_flips = int((turnover > 0.05).sum())

    cum_net = float((np.exp(net.sum()) - 1.0) * 100.0)
    cum_gross = float((np.exp(gross.sum()) - 1.0) * 100.0)
    sharpe = float(net.mean() / (net.std() + 1e-9) * np.sqrt(bars_per_year)) if active_mask.sum() > 5 else 0.0

    eq = np.exp(np.cumsum(net))
    peak = np.maximum.accumulate(eq)
    max_dd = float(((eq - peak) / peak).min() * 100.0)
    win_active = float((gross[active_mask] > 0.0).mean() * 100.0) if active_mask.sum() > 0 else 0.0

    return {
        "net_cum_pct": round(cum_net, 2),
        "gross_cum_pct": round(cum_gross, 2),
        "net_sharpe": round(sharpe, 2),
        "max_dd_pct": round(max_dd, 2),
        "time_in_mkt_pct": round(pct_time_in_mkt, 1),
        "active_win_rate_pct": round(win_active, 2),
        "rebalances": n_flips,
    }


def walk_forward_backtest(df_tf: pd.DataFrame, label: str, bars_per_year: float, lookback: int, horizon: int) -> Dict:
    windows = build_causal_windows(df_tf, lookback=lookback, horizon=horizon)
    n = len(windows.x_past)
    device = select_device()

    # Causal multi-horizon momentum score computed strictly from past window returns (ch 0 is r_past / rv)
    # Sum of standardized returns over full lookback / sqrt(lookback) = causal trend t-statistic!
    trend_tstat_all = windows.x_past[:, :, 0].sum(axis=1) / np.sqrt(lookback)
    short_tstat_all = windows.x_past[:, -12:, 0].sum(axis=1) / np.sqrt(12.0)

    # Expanding walk-forward over the second half of the 3.4y dataset (~1.7 years = 4 folds covering Bull + Bear!)
    start_oos = int(n * 0.50)
    n_folds = 4
    fold_size = (n - start_oos) // n_folds

    oos_r_true = []
    oos_pred_mean = []
    oos_pred_std = []
    oos_pred_tail = []
    oos_vol_p40 = []
    oos_vol_p70 = []
    oos_trend_t = []
    oos_short_t = []
    oos_ts = []

    for f in range(n_folds):
        te_s = start_oos + f * fold_size
        te_e = n if f == n_folds - 1 else te_s + fold_size
        va_len = max(int((te_s - horizon) * 0.15), 60)
        tr_e = te_s - horizon - va_len
        va_s = tr_e + horizon
        va_e = te_s - horizon

        model = train_flow_fold(
            windows.x_past[:tr_e],
            windows.realized_vol[:tr_e],
            windows.r_future[:tr_e],
            windows.x_past[va_s:va_e],
            windows.realized_vol[va_s:va_e],
            windows.r_future[va_s:va_e],
            lookback=lookback,
            horizon=horizon,
            device=device,
        )

        # Calibrate predicted volatility quantiles strictly on validation fold (batched for MPS memory)
        def _batched_sample(x_arr: np.ndarray, v_arr: np.ndarray, n_s: int) -> np.ndarray:
            chunks = []
            with torch.no_grad():
                for start in range(0, len(x_arr), 256):
                    xb = torch.from_numpy(x_arr[start : start + 256]).to(device)
                    vb = torch.from_numpy(v_arr[start : start + 256]).to(device)
                    chunks.append(model.sample_returns(xb, vb, num_samples=n_s).cpu().numpy())
            return np.concatenate(chunks, axis=0)

        va_sim = _batched_sample(windows.x_past[va_s:va_e], windows.realized_vol[va_s:va_e], 1024)
        va_std = va_sim[:, :, 0].std(axis=1)
        q40_vol = float(np.percentile(va_std, 40))
        q70_vol = float(np.percentile(va_std, 70))

        te_sim = _batched_sample(windows.x_past[te_s:te_e], windows.realized_vol[te_s:te_e], 1024)

        r1_s = te_sim[:, :, 0]
        oos_r_true.append(windows.r_future[te_s:te_e, 0])
        oos_pred_mean.append(r1_s.mean(axis=1))
        oos_pred_std.append(r1_s.std(axis=1) + 1e-8)
        oos_pred_tail.append(np.percentile(r1_s, 95, axis=1) - np.percentile(r1_s, 5, axis=1))
        oos_vol_p40.append(np.full(te_e - te_s, q40_vol))
        oos_vol_p70.append(np.full(te_e - te_s, q70_vol))
        oos_trend_t.append(trend_tstat_all[te_s:te_e])
        oos_short_t.append(short_tstat_all[te_s:te_e])
        oos_ts.append(windows.timestamps[te_s:te_e])

    r_true = np.concatenate(oos_r_true)
    p_mean = np.concatenate(oos_pred_mean)
    p_std = np.concatenate(oos_pred_std)
    v_p40 = np.concatenate(oos_vol_p40)
    v_p70 = np.concatenate(oos_vol_p70)
    trend_t = np.concatenate(oos_trend_t)
    short_t = np.concatenate(oos_short_t)
    ts_all = np.concatenate(oos_ts)

    flow_z = p_mean / p_std
    # Aligned momentum: both medium lookback trend and recent 12-bar momentum agree & |trend_t| > 1.25
    obvious_mom = (np.abs(trend_t) > 1.25) & (np.sign(trend_t) == np.sign(short_t)) & (np.abs(short_t) > 0.6)
    mom_dir = np.sign(trend_t)

    strategies = {}
    # 0. Buy & Hold benchmark
    strategies["0. Buy & Hold BTC"] = eval_strategy(np.ones_like(r_true), r_true, bars_per_year, fee_bps=0.0)

    # 1. Unfiltered Always-In Flow Kelly
    strategies["1. Flow Always-In (Unfiltered)"] = eval_strategy(np.tanh(4.0 * flow_z), r_true, bars_per_year)

    # 2. Flow Signal ONLY when Flow Predicted Vol is Low (< Val 40th pct)
    low_vol_mask = p_std <= v_p40
    pos_flow_lowvol = np.where(low_vol_mask & (np.abs(flow_z) > 0.04), np.sign(flow_z), 0.0)
    strategies["2. Flow Only in Low Pred-Vol (<P40)"] = eval_strategy(pos_flow_lowvol, r_true, bars_per_year)

    # 3. Obvious Momentum ONLY (Unfiltered by Flow)
    pos_mom_only = np.where(obvious_mom, mom_dir, 0.0)
    strategies["3. Obvious Momentum Only (Cash in Chop)"] = eval_strategy(pos_mom_only, r_true, bars_per_year)

    # 4. Obvious Momentum + Low/Moderate Flow Predicted Vol (< Val 70th pct, avoiding crash/whipsaw spikes!)
    mod_vol_mask = p_std <= v_p70
    # Size inversely to Flow predicted volatility when active
    inv_vol_size = np.clip(np.median(v_p40) / p_std, 0.3, 1.0)
    pos_mom_flow_lowvol = np.where(obvious_mom & mod_vol_mask, mom_dir * inv_vol_size, 0.0)
    strategies["4. Obvious Mom + Flow Low-Vol Gate & Sizing"] = eval_strategy(
        pos_mom_flow_lowvol, r_true, bars_per_year
    )

    # 5. Obvious Momentum + Flow Agreement (Flow drift agrees with Momentum + Vol Gate)
    agree_mask = obvious_mom & mod_vol_mask & (np.sign(flow_z) == mom_dir)
    pos_combined = np.where(agree_mask, mom_dir * inv_vol_size, 0.0)
    strategies["5. Obvious Mom + Flow Drift Agreement + Vol Gate"] = eval_strategy(
        pos_combined, r_true, bars_per_year
    )

    return {
        "timeframe": label,
        "oos_bars": int(len(r_true)),
        "oos_start": str(pd.Timestamp(ts_all[0]))[:10],
        "oos_end": str(pd.Timestamp(ts_all[-1]))[:10],
        "strategies": strategies,
    }


def main() -> None:
    root = Path(__file__).resolve().parent
    df_1h = pd.read_csv(root / "data" / "btc_usd_1h.csv", parse_dates=["datetime"])

    all_res = {}
    for label, rule, bpy, lb, hz in [
        ("6-Hour", "6h", 365.25 * 4, 56, 4),
        ("2-Hour", "2h", 365.25 * 12, 84, 12),
    ]:
        df_tf = resample_ohlcv(df_1h, rule)
        res = walk_forward_backtest(df_tf, label, bpy, lb, hz)
        all_res[label] = res
        print(f"\n=== {label} Walk-Forward Out-of-Sample ({res['oos_start']} -> {res['oos_end']}, {res['oos_bars']} bars, 3 bps/leg fee) ===")
        for s_name, m in res["strategies"].items():
            print(
                f"  {s_name:<48} | Net: {m['net_cum_pct']:+7.2f}% (Gross {m['gross_cum_pct']:+7.2f}%) | "
                f"Sharpe: {m['net_sharpe']:+5.2f} | MaxDD: {m['max_dd_pct']:6.2f}% | "
                f"InMkt: {m['time_in_mkt_pct']:4.1f}% | Win: {m['active_win_rate_pct']:5.1f}%"
            )

    (root / "outputs" / "selective_regime_results.json").write_text(json.dumps(all_res, indent=2))


if __name__ == "__main__":
    main()
