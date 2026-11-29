"""Out-of-sample economic value & walk-forward risk-sizing benchmark for the paper.

Evaluates whether forward volatility distributions from ConditionalFFTFlow and
TF-RG-FFTFlow generate out-of-sample economic utility (Sharpe, Calmar, and
maximum drawdown reduction net of transaction costs) when sizing a sparse
multi-scale time-series momentum filter over a 1.71-year 4-fold expanding
walk-forward period (7,500 two-hour BTC-USD bars, 2025-03 -> 2026-11).
"""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Dict, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, TensorDataset

from fftflow import ConditionalFFTFlow, RGFFTFlow
from fftflow.btc_data import build_causal_windows
from timeframe_comparison import resample_ohlcv, select_device


def build_2h_diurnal_7ch_features(df_2h: pd.DataFrame, lookback: int = 84, horizon: int = 12) -> np.ndarray:
    """Builds strictly causal 7-channel lookback windows (with UTC diurnal harmonics) for TF-RG-FFTFlow."""
    close = df_2h["close"].to_numpy(dtype=np.float64)
    open_ = df_2h["open"].to_numpy(dtype=np.float64)
    high = df_2h["high"].to_numpy(dtype=np.float64)
    low = df_2h["low"].to_numpy(dtype=np.float64)
    vol = df_2h["volume"].to_numpy(dtype=np.float64)
    dts = pd.to_datetime(df_2h["datetime"], utc=True)

    ret = np.zeros_like(close)
    ret[1:] = np.diff(np.log(close))
    hl_range = np.log(np.maximum(high, low) / np.maximum(low, 1e-8))
    body_ratio = (close - open_) / (np.maximum(high - low, 0.0) + 1e-8 * close)
    log_vol = np.log1p(np.maximum(vol, 0.0))
    ema_ret = pd.Series(ret).ewm(span=12, adjust=False).mean().to_numpy()

    mins_utc = (dts.dt.hour * 60 + dts.dt.minute).to_numpy(dtype=np.float64)
    tod_sin = np.sin(2.0 * np.pi * mins_utc / 1440.0)
    tod_cos = np.cos(2.0 * np.pi * mins_utc / 1440.0)

    valid_t = np.arange(lookback, len(close) - horizon)
    past_idx = valid_t[:, None] + np.arange(-lookback + 1, 1)[None, :]

    ret_w = ret[past_idx]
    rng_w = hl_range[past_idx]
    body_w = body_ratio[past_idx]
    lvol_w = log_vol[past_idx]
    ema_w = ema_ret[past_idx]

    rv = np.maximum(np.sqrt(np.mean(ret_w**2, axis=1, keepdims=True) + 1e-10), 1e-5)
    v_mean = lvol_w.mean(axis=1, keepdims=True)
    v_std = lvol_w.std(axis=1, keepdims=True) + 1e-5

    x_7ch = np.stack(
        [
            np.clip(ret_w / rv, -10.0, 10.0),
            np.clip(rng_w / rv, 0.0, 15.0),
            np.clip(body_w, -1.0, 1.0),
            np.clip((lvol_w - v_mean) / v_std, -6.0, 6.0),
            np.clip(ema_w / rv, -6.0, 6.0),
            tod_sin[past_idx],
            tod_cos[past_idx],
        ],
        axis=-1,
    ).astype(np.float32)
    return x_7ch


def train_fold_model(
    model: torch.nn.Module,
    x_tr: np.ndarray,
    v_tr: np.ndarray,
    r_tr: np.ndarray,
    x_va: np.ndarray,
    v_va: np.ndarray,
    r_va: np.ndarray,
    device: torch.device,
    epochs: int = 14,
    lr: float = 6e-4,
) -> torch.nn.Module:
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


def batched_sim_step1(
    model: torch.nn.Module, x_arr: np.ndarray, v_arr: np.ndarray, device: torch.device, is_rg: bool = False
) -> np.ndarray:
    chunks = []
    with torch.no_grad():
        for st in range(0, len(x_arr), 256):
            xb = torch.from_numpy(x_arr[st : st + 256]).to(device)
            vb = torch.from_numpy(v_arr[st : st + 256]).to(device)
            if is_rg:
                sim = model.sample_trajectories(xb, vb, num_samples=1024).cpu().numpy()
            else:
                sim = model.sample_returns(xb, vb, num_samples=1024).cpu().numpy()
            chunks.append(sim[:, :, 0])
    return np.concatenate(chunks, axis=0)


def entry_locked_positions(
    aligned: np.ndarray, mom_dir: np.ndarray, raw_size: np.ndarray, long_only: bool = False
) -> np.ndarray:
    """Locks position size on regime entry so intra-trend volatility noise never churns fees."""
    pos = np.zeros(len(aligned), dtype=np.float64)
    cur = 0.0
    for i in range(len(aligned)):
        if not aligned[i]:
            cur = 0.0
        else:
            d = float(mom_dir[i])
            if long_only and d < 0.0:
                cur = 0.0
            elif cur == 0.0 or np.sign(cur) != d:
                cur = d * float(raw_size[i])
        pos[i] = cur
    return pos


def eval_portfolio(
    pos: np.ndarray, r_true: np.ndarray, bars_per_year: float, span_years: float, fee_bps: float = 3.0
) -> Tuple[Dict, np.ndarray, np.ndarray]:
    fee = fee_bps * 1e-4
    turnover = np.abs(np.diff(np.concatenate([[0.0], pos])))
    net = pos * r_true - turnover * fee
    gross = pos * r_true

    eq = np.exp(np.cumsum(net))
    peak = np.maximum.accumulate(eq)
    dd_series = (eq - peak) / peak * 100.0

    cum_net = float((eq[-1] - 1.0) * 100.0)
    cagr = float((eq[-1] ** (1.0 / span_years) - 1.0) * 100.0)
    cum_gross = float((np.exp(gross.sum()) - 1.0) * 100.0)
    active_mask = np.abs(pos) > 1e-4
    sharpe = float(net.mean() / (net.std() + 1e-9) * np.sqrt(bars_per_year)) if active_mask.sum() > 5 else 0.0
    max_dd = float(dd_series.min())
    calmar = float(cagr / max(abs(max_dd), 1e-6))

    metrics = {
        "net_cum_pct": round(cum_net, 2),
        "cagr_pct": round(cagr, 2),
        "gross_cum_pct": round(cum_gross, 2),
        "net_sharpe": round(sharpe, 2),
        "calmar": round(calmar, 2),
        "max_dd_pct": round(max_dd, 2),
        "time_in_mkt_pct": round(float(active_mask.mean() * 100.0), 1),
        "rebalances": int((turnover > 0.05).sum()),
    }
    return metrics, eq, dd_series


def main() -> None:
    root = Path(__file__).resolve().parent
    device = select_device()
    df_1h = pd.read_csv(root / "data" / "btc_usd_1h.csv", parse_dates=["datetime"])
    df_2h = resample_ohlcv(df_1h, "2h")

    lookback, horizon = 84, 12
    bpy = 365.25 * 12.0
    w5 = build_causal_windows(df_2h, lookback=lookback, horizon=horizon)
    x7 = build_2h_diurnal_7ch_features(df_2h, lookback=lookback, horizon=horizon)
    assert len(x7) == len(w5.x_past)

    n = len(w5.x_past)
    trend_t_all = w5.x_past[:, :, 0].sum(axis=1) / np.sqrt(lookback)
    short_t_all = w5.x_past[:, -12:, 0].sum(axis=1) / np.sqrt(12.0)

    start_oos = int(n * 0.50)
    n_folds = 4
    fold_size = (n - start_oos) // n_folds

    oos_r, oos_ts, oos_tt, oos_st = [], [], [], []
    oos_rv, oos_rv_p40 = [], []
    oos_fft_mean, oos_fft_std, oos_fft_p40 = [], [], []
    oos_rg_std, oos_rg_p40 = [], []

    for f in range(n_folds):
        te_s = start_oos + f * fold_size
        te_e = n if f == n_folds - 1 else te_s + fold_size
        va_len = max(int((te_s - horizon) * 0.15), 60)
        tr_e = te_s - horizon - va_len
        va_s, va_e = tr_e + horizon, te_s - horizon

        # 1. ConditionalFFTFlow (5-ch, 6 layers)
        torch.manual_seed(42)
        np.random.seed(42)
        fft_model = ConditionalFFTFlow(
            lookback=lookback,
            horizon=horizon,
            in_channels=5,
            context_dim=64,
            num_flow_layers=6,
            hidden_dims=(96, 96),
            dropout=0.15,
            base_dist="student_t",
        ).to(device)
        fft_model = train_fold_model(
            fft_model,
            w5.x_past[:tr_e],
            w5.realized_vol[:tr_e],
            w5.r_future[:tr_e],
            w5.x_past[va_s:va_e],
            w5.realized_vol[va_s:va_e],
            w5.r_future[va_s:va_e],
            device,
        )
        va_s1_fft = batched_sim_step1(fft_model, w5.x_past[va_s:va_e], w5.realized_vol[va_s:va_e], device, is_rg=False)
        te_s1_fft = batched_sim_step1(fft_model, w5.x_past[te_s:te_e], w5.realized_vol[te_s:te_e], device, is_rg=False)

        # 2. TF-RG-FFTFlow (7-ch diurnal + IR->UV cascade + interleaved time layers)
        torch.manual_seed(42)
        np.random.seed(42)
        rg_model = RGFFTFlow(
            lookback=lookback,
            horizon=horizon,
            in_channels=7,
            context_dim=64,
            ir_modes=3,
            ir_layers=5,
            uv_layers=2,
            time_layers=2,
            dropout=0.15,
            base_dist="student_t",
        ).to(device)
        rg_model = train_fold_model(
            rg_model,
            x7[:tr_e],
            w5.realized_vol[:tr_e],
            w5.r_future[:tr_e],
            x7[va_s:va_e],
            w5.realized_vol[va_s:va_e],
            w5.r_future[va_s:va_e],
            device,
        )
        va_s1_rg = batched_sim_step1(rg_model, x7[va_s:va_e], w5.realized_vol[va_s:va_e], device, is_rg=True)
        te_s1_rg = batched_sim_step1(rg_model, x7[te_s:te_e], w5.realized_vol[te_s:te_e], device, is_rg=True)

        oos_r.append(w5.r_future[te_s:te_e, 0])
        oos_ts.append(w5.timestamps[te_s:te_e])
        oos_tt.append(trend_t_all[te_s:te_e])
        oos_st.append(short_t_all[te_s:te_e])
        oos_rv.append(w5.realized_vol[te_s:te_e, 0])
        oos_rv_p40.append(np.full(te_e - te_s, float(np.percentile(w5.realized_vol[va_s:va_e, 0], 40))))

        oos_fft_mean.append(te_s1_fft.mean(axis=1))
        oos_fft_std.append(te_s1_fft.std(axis=1) + 1e-8)
        oos_fft_p40.append(np.full(te_e - te_s, float(np.percentile(va_s1_fft.std(axis=1), 40))))

        oos_rg_std.append(te_s1_rg.std(axis=1) + 1e-8)
        oos_rg_p40.append(np.full(te_e - te_s, float(np.percentile(va_s1_rg.std(axis=1), 40))))
        print(f"Completed Walk-Forward Fold {f+1}/{n_folds} ({te_e - te_s} OOS 2h bars)")

    r_true = np.concatenate(oos_r)
    ts = pd.to_datetime(np.concatenate(oos_ts))
    tt = np.concatenate(oos_tt)
    st = np.concatenate(oos_st)
    rv = np.concatenate(oos_rv)
    rv_p40 = np.concatenate(oos_rv_p40)
    fft_mean = np.concatenate(oos_fft_mean)
    fft_std = np.concatenate(oos_fft_std)
    fft_p40 = np.concatenate(oos_fft_p40)
    rg_std = np.concatenate(oos_rg_std)
    rg_p40 = np.concatenate(oos_rg_p40)

    span_years = (ts[-1] - ts[0]).total_seconds() / (365.25 * 86400.0)
    aligned = (np.abs(tt) > 1.25) & (np.sign(tt) == np.sign(st)) & (np.abs(st) > 0.60)
    mdir = np.sign(tt)

    pos_map = {
        "Buy & Hold BTC": np.ones_like(r_true),
        "Unfiltered Flow Mean (Always-In)": np.tanh(4.0 * (fft_mean / fft_std)),
        "Momentum Fixed 1.0x (No Vol Model)": entry_locked_positions(aligned, mdir, np.ones_like(r_true)),
        "Mom + Rolling-Vol Sizing (No ML)": entry_locked_positions(
            aligned, mdir, np.clip(rv_p40 / (rv + 1e-8), 0.50, 1.00)
        ),
        "Mom + Cond. FFT-Flow Sizing (Ours)": entry_locked_positions(
            aligned, mdir, np.clip(fft_p40 / fft_std, 0.50, 1.00)
        ),
        "Mom + TF-RG-FFTFlow Sizing (Ours)": entry_locked_positions(
            aligned, mdir, np.clip(rg_p40 / rg_std, 0.50, 1.00)
        ),
        "Long-Only Spot + Flow Sizing (1.0x)": entry_locked_positions(
            aligned, mdir, np.clip(fft_p40 / fft_std, 0.50, 1.00), long_only=True
        ),
    }

    strategies_out = {}
    eq_curves = {}
    dd_curves = {}
    print(f"\n=== 2h Walk-Forward Economic Value ({str(ts[0])[:10]} -> {str(ts[-1])[:10]}, {len(r_true)} bars, {span_years:.2f}y) ===")
    for name, pos in pos_map.items():
        fee = 0.0 if name == "Buy & Hold BTC" else 3.0
        m, eq, dd = eval_portfolio(pos, r_true, bpy, span_years, fee_bps=fee)
        strategies_out[name] = m
        eq_curves[name] = eq
        dd_curves[name] = dd
        print(
            f"  {name:<36} | Net: {m['net_cum_pct']:+6.2f}% (CAGR {m['cagr_pct']:+5.2f}%) | "
            f"Sharpe: {m['net_sharpe']:+5.2f} | MaxDD: {m['max_dd_pct']:6.2f}% | Calmar: {m['calmar']:+5.2f}"
        )

    fee_tiers = [0.0, 3.0, 5.0, 10.0, 25.0, 40.0]
    fee_curves = {}
    for k in [
        "Momentum Fixed 1.0x (No Vol Model)",
        "Mom + Cond. FFT-Flow Sizing (Ours)",
        "Mom + TF-RG-FFTFlow Sizing (Ours)",
    ]:
        fee_curves[k] = {
            f"{int(fb)}bps": eval_portfolio(pos_map[k], r_true, bpy, span_years, fee_bps=fb)[0]
            for fb in fee_tiers
        }

    report = {
        "oos_start": str(ts[0])[:10],
        "oos_end": str(ts[-1])[:10],
        "oos_bars": int(len(r_true)),
        "span_years": round(span_years, 3),
        "strategies_3bps": strategies_out,
        "fee_sensitivity": fee_curves,
    }
    out_dir = root / "outputs"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "paper_economic_value.json").write_text(json.dumps(report, indent=2))

    # Publication 3-panel figure
    plt.style.use("seaborn-v0_8-whitegrid")
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.8))

    plot_styles = [
        ("Buy & Hold BTC", "#94a3b8", "--", 1.5),
        ("Momentum Fixed 1.0x (No Vol Model)", "#f59e0b", "-", 1.9),
        ("Mom + Cond. FFT-Flow Sizing (Ours)", "#2563eb", "-", 2.1),
        ("Mom + TF-RG-FFTFlow Sizing (Ours)", "#10b981", "-", 2.1),
        ("Long-Only Spot + Flow Sizing (1.0x)", "#8b5cf6", "-.", 1.7),
    ]
    for lbl, col, ls, lw in plot_styles:
        m = strategies_out[lbl]
        short_lbl = f"{lbl.replace(' (Ours)', '')} ({m['net_cum_pct']:+.1f}%, S={m['net_sharpe']:.2f})"
        axes[0].plot(ts, eq_curves[lbl], label=short_lbl, color=col, linestyle=ls, linewidth=lw)
        axes[1].plot(ts, dd_curves[lbl], label=f"{lbl.replace(' (Ours)', '')} ({m['max_dd_pct']:.1f}%)", color=col, linestyle=ls, linewidth=lw)

    axes[0].axhline(1.0, color="#334155", linewidth=0.8, alpha=0.5)
    axes[0].set_title("(a) Walk-Forward Net Equity ($1 Initial, 3 bps/leg)", fontweight="bold")
    axes[0].set_ylabel("Cumulative Portfolio Value ($)")
    axes[0].legend(loc="upper left", fontsize=7.6, frameon=True)
    axes[0].tick_params(axis="x", rotation=25)

    axes[1].set_title("(b) Out-of-Sample Underwater Drawdown (%)", fontweight="bold")
    axes[1].set_ylabel("Drawdown from Peak Equity (%)")
    axes[1].legend(loc="lower left", fontsize=7.6, frameon=True)
    axes[1].tick_params(axis="x", rotation=25)

    for lbl, col, mk in [
        ("Momentum Fixed 1.0x (No Vol Model)", "#f59e0b", "s"),
        ("Mom + Cond. FFT-Flow Sizing (Ours)", "#2563eb", "o"),
        ("Mom + TF-RG-FFTFlow Sizing (Ours)", "#10b981", "^"),
    ]:
        sh_vals = [fee_curves[lbl][f"{int(fb)}bps"]["net_sharpe"] for fb in fee_tiers]
        axes[2].plot(fee_tiers, sh_vals, marker=mk, linewidth=2.0, color=col, label=lbl.replace(" (Ours)", ""))
    axes[2].axhline(0.0, color="#ef4444", linestyle="--", linewidth=1.0, alpha=0.8)
    axes[2].axvspan(0, 5, color="#10b981", alpha=0.08, label="Maker / Perps Zone (≤5 bps)")
    axes[2].set_title("(c) Net Sharpe vs. One-Way Transaction Cost", fontweight="bold")
    axes[2].set_xlabel("Transaction Fee + Slippage (bps / leg)")
    axes[2].set_ylabel("Annualized Out-of-Sample Net Sharpe")
    axes[2].legend(loc="upper right", fontsize=7.8, frameon=True)

    fig.tight_layout()
    fig_path_paper = root / "paper" / "figures" / "walkforward_economic_value.png"
    fig_path_paper.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(fig_path_paper, dpi=200)
    fig.savefig(out_dir / "walkforward_economic_value.png", dpi=200)
    plt.close(fig)
    print(f"\nSaved {fig_path_paper} and outputs/paper_economic_value.json")


if __name__ == "__main__":
    main()
