"""Train and evaluate ConditionalFFTFlow on 5-minute Bitcoin (BTC-USD) prices."""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Dict, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from fftflow import ConditionalFFTFlow
from fftflow.btc_data import (
    BTCWindowDataset,
    build_causal_windows,
    build_latest_inference_input,
    chronological_split,
    fetch_or_load_btc_5m,
)


def select_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


@torch.no_grad()
def evaluate_nll(
    model: ConditionalFFTFlow, loader: DataLoader, device: torch.device
) -> Tuple[float, float]:
    """Returns `(flow_nll, rolling_gaussian_baseline_nll)` in nats per 12-step trajectory."""
    model.eval()
    total_flow_nll = 0.0
    total_gauss_nll = 0.0
    total_count = 0

    for x_past, r_vol, r_fut, _, _ in loader:
        x_past = x_past.to(device)
        r_vol = r_vol.to(device)
        r_fut = r_fut.to(device)

        lp = model.log_prob(r_fut, x_past, r_vol)
        # Rolling-volatility Gaussian GBM baseline: r ~ N(0, r_vol^2 I)
        gauss_lp = -0.5 * (
            (r_fut / r_vol).pow(2) + 2.0 * torch.log(r_vol) + math.log(2.0 * math.pi)
        ).sum(dim=-1)

        bsz = x_past.shape[0]
        total_flow_nll += float((-lp).sum().item())
        total_gauss_nll += float((-gauss_lp).sum().item())
        total_count += bsz

    return total_flow_nll / total_count, total_gauss_nll / total_count


@torch.no_grad()
def evaluate_test_predictions(
    model: ConditionalFFTFlow,
    test_ds: BTCWindowDataset,
    device: torch.device,
    num_samples: int = 1024,
    eval_stride: int = 3,
) -> Dict:
    """Computes full out-of-sample probabilistic & USD price accuracy metrics."""
    model.eval()
    indices = np.arange(0, len(test_ds), eval_stride)
    batch_size = 128

    med_preds, mean_preds = [], []
    q05_all, q10_all, q25_all, q75_all, q90_all, q95_all = [], [], [], [], [], []
    prob_up_h, prob_up_1 = [], []
    true_fut_prices, cur_prices = [], []

    for start in range(0, len(indices), batch_size):
        idx = indices[start : start + batch_size]
        x_b = test_ds.x_past[idx].to(device)
        v_b = test_ds.realized_vol[idx].to(device)
        p_b = test_ds.current_price[idx].to(device)
        fp_b = test_ds.future_prices[idx]

        out = model.predict_prices(p_b, x_b, v_b, num_samples=num_samples)
        med_preds.append(out["median_price"].cpu().numpy())
        mean_preds.append(out["mean_price"].cpu().numpy())
        q05_all.append(out["q05"].cpu().numpy())
        q10_all.append(out["q10"].cpu().numpy())
        q25_all.append(out["q25"].cpu().numpy())
        q75_all.append(out["q75"].cpu().numpy())
        q90_all.append(out["q90"].cpu().numpy())
        q95_all.append(out["q95"].cpu().numpy())
        prob_up_h.append(out["prob_up_horizon"].cpu().numpy())
        prob_up_1.append(out["prob_up_next_5m"].cpu().numpy())
        true_fut_prices.append(fp_b.numpy())
        cur_prices.append(p_b.cpu().numpy())

    med = np.concatenate(med_preds, axis=0)
    q05 = np.concatenate(q05_all, axis=0)
    q10 = np.concatenate(q10_all, axis=0)
    q25 = np.concatenate(q25_all, axis=0)
    q75 = np.concatenate(q75_all, axis=0)
    q90 = np.concatenate(q90_all, axis=0)
    q95 = np.concatenate(q95_all, axis=0)
    p_up_h = np.concatenate(prob_up_h, axis=0)
    p_up_1 = np.concatenate(prob_up_1, axis=0)
    truth = np.concatenate(true_fut_prices, axis=0)
    p0 = np.concatenate(cur_prices, axis=0)

    # Point error metrics at +5m (idx 0), +15m (idx 2), +30m (idx 5), +60m (idx 11)
    steps = {"5m": 0, "15m": 2, "30m": 5, "60m": -1}
    mae_usd = {}
    naive_mae_usd = {}
    mape_pct = {}
    cov_50, cov_80, cov_90 = {}, {}, {}

    for label, s_idx in steps.items():
        err = np.abs(med[:, s_idx] - truth[:, s_idx])
        naive_err = np.abs(p0 - truth[:, s_idx])
        mae_usd[label] = float(err.mean())
        naive_mae_usd[label] = float(naive_err.mean())
        mape_pct[label] = float((err / truth[:, s_idx]).mean() * 100.0)
        cov_50[label] = float(((truth[:, s_idx] >= q25[:, s_idx]) & (truth[:, s_idx] <= q75[:, s_idx])).mean())
        cov_80[label] = float(((truth[:, s_idx] >= q10[:, s_idx]) & (truth[:, s_idx] <= q90[:, s_idx])).mean())
        cov_90[label] = float(((truth[:, s_idx] >= q05[:, s_idx]) & (truth[:, s_idx] <= q95[:, s_idx])).mean())

    # Directional hit rates
    actual_up_1 = truth[:, 0] > p0
    actual_up_h = truth[:, -1] > p0
    dir_acc_5m = float(((p_up_1 > 0.5) == actual_up_1).mean())
    dir_acc_60m = float(((p_up_h > 0.5) == actual_up_h).mean())

    # High-conviction subset where |P(up) - 0.5| >= 0.05
    hc_mask_5m = np.abs(p_up_1 - 0.5) >= 0.05
    hc_acc_5m = (
        float(((p_up_1[hc_mask_5m] > 0.5) == actual_up_1[hc_mask_5m]).mean())
        if hc_mask_5m.sum() >= 20
        else None
    )
    hc_mask_60m = np.abs(p_up_h - 0.5) >= 0.05
    hc_acc_60m = (
        float(((p_up_h[hc_mask_60m] > 0.5) == actual_up_h[hc_mask_60m]).mean())
        if hc_mask_60m.sum() >= 20
        else None
    )

    return {
        "evaluated_windows": int(len(indices)),
        "mae_usd": mae_usd,
        "naive_mae_usd": naive_mae_usd,
        "mape_pct": mape_pct,
        "coverage_50": cov_50,
        "coverage_80": cov_80,
        "coverage_90": cov_90,
        "directional_acc_5m": dir_acc_5m,
        "directional_acc_60m": dir_acc_60m,
        "high_conviction_5m_acc": hc_acc_5m,
        "high_conviction_5m_count": int(hc_mask_5m.sum()),
        "high_conviction_60m_acc": hc_acc_60m,
        "high_conviction_60m_count": int(hc_mask_60m.sum()),
    }


@torch.no_grad()
def plot_backtest_and_live(
    model: ConditionalFFTFlow,
    df: pd.DataFrame,
    test_ds: BTCWindowDataset,
    history_log: list,
    metrics: Dict,
    device: torch.device,
    out_dir: Path,
) -> Dict:
    """Generates diagnostic test-set fan charts + live next-60m BTC-USD forecast."""
    out_dir.mkdir(parents=True, exist_ok=True)
    model.eval()
    plt.style.use("seaborn-v0_8-darkgrid")

    # 1. Select 4 diverse unseen test examples (quiet, uptrend, downtrend, high-volatility)
    vols = test_ds.realized_vol[:, 0].numpy()
    high_vol_idx = int(np.argmax(vols[: len(test_ds) - 50]))
    low_vol_idx = int(np.argmin(vols[: len(test_ds) - 50]))
    mid_idx_1 = len(test_ds) // 3
    mid_idx_2 = (2 * len(test_ds)) // 3
    sample_indices = [low_vol_idx, mid_idx_1, mid_idx_2, high_vol_idx]
    titles = [
        "Low-Volatility Regime (Test)",
        "Mid-Sample Window A (Test)",
        "Mid-Sample Window B (Test)",
        "High-Volatility Spike Regime (Test)",
    ]

    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    for ax, idx, title in zip(axes.flat, sample_indices, titles):
        ts = pd.Timestamp(test_ds.timestamps[idx])
        # Find matching row in df to plot preceding 36 five-minute bars (3 hours)
        match = df.index[df["datetime"] == ts]
        hist_len = 36
        if len(match) > 0 and match[0] >= hist_len:
            row_i = int(match[0])
            past_prices = df["close"].iloc[row_i - hist_len + 1 : row_i + 1].to_numpy()
            past_t = np.arange(-hist_len + 1, 1) * 5
        else:
            p_cur = float(test_ds.current_price[idx])
            past_prices = np.array([p_cur])
            past_t = np.array([0])

        x_b = test_ds.x_past[idx : idx + 1].to(device)
        v_b = test_ds.realized_vol[idx : idx + 1].to(device)
        p_b = test_ds.current_price[idx : idx + 1].to(device)
        true_fut = test_ds.future_prices[idx].numpy()

        pred = model.predict_prices(p_b, x_b, v_b, num_samples=2048)
        fut_t = np.arange(0, 13) * 5
        p0 = float(p_b.item())

        def _prepend(arr_1d):
            return np.concatenate([[p0], arr_1d])

        paths = pred["price_paths"][0, :25].cpu().numpy()
        for s_path in paths:
            ax.plot(fut_t, _prepend(s_path), color="#6366f1", alpha=0.09, lw=0.9)

        ax.fill_between(
            fut_t,
            _prepend(pred["q05"][0].cpu().numpy()),
            _prepend(pred["q95"][0].cpu().numpy()),
            color="#6366f1",
            alpha=0.15,
            label="90% Flow Interval",
        )
        ax.fill_between(
            fut_t,
            _prepend(pred["q25"][0].cpu().numpy()),
            _prepend(pred["q75"][0].cpu().numpy()),
            color="#4f46e5",
            alpha=0.30,
            label="50% Flow Interval",
        )
        ax.plot(past_t, past_prices, color="#1e293b", lw=1.8, label="Observed 5m BTC")
        ax.plot(
            fut_t,
            _prepend(true_fut),
            color="#10b981",
            lw=2.2,
            marker="o",
            ms=3.5,
            label="Actual Future BTC",
        )
        ax.plot(
            fut_t,
            _prepend(pred["median_price"][0].cpu().numpy()),
            color="#ef4444",
            lw=2.0,
            ls="--",
            label="FFTFlow Median",
        )
        ax.axvline(0, color="#64748b", ls=":", lw=1.2)
        ax.set_title(f"{title} — {ts.strftime('%Y-%m-%d %H:%M UTC')}", fontsize=11, fontweight="bold")
        ax.set_xlabel("Minutes from Decision Time (t = 0)")
        ax.set_ylabel("BTC-USD Price ($)")
        ax.legend(loc="best", fontsize=8)

    fig.suptitle(
        "Conditional FFTFlow — Out-of-Sample 5-Minute BTC-USD Trajectory Forecasts",
        fontsize=14,
        fontweight="bold",
    )
    fig.tight_layout()
    test_plot_path = out_dir / "btc_test_forecasts.png"
    fig.savefig(test_plot_path, dpi=160)
    plt.close(fig)

    # 2. Live forecast from the very latest 5m candle in `df`
    last_ts, last_price, x_live, v_live = build_latest_inference_input(
        df, lookback=model.lookback
    )
    pred_live = model.predict_prices(
        torch.tensor([last_price], device=device),
        x_live.to(device),
        v_live.to(device),
        num_samples=4096,
    )

    fig, (ax_main, ax_cal) = plt.subplots(
        1, 2, figsize=(15, 5.8), gridspec_kw={"width_ratios": [1.65, 1.0]}
    )
    recent_bars = 48  # last 4 hours of 5m BTC candles
    past_p = df["close"].iloc[-recent_bars:].to_numpy()
    past_mins = np.arange(-recent_bars + 1, 1) * 5
    fut_mins = np.arange(0, 13) * 5

    def _prep_live(arr):
        return np.concatenate([[last_price], arr])

    sample_paths = pred_live["price_paths"][0, :40].cpu().numpy()
    for sp in sample_paths:
        ax_main.plot(fut_mins, _prep_live(sp), color="#3b82f6", alpha=0.08, lw=0.9)

    q05_l = pred_live["q05"][0].cpu().numpy()
    q10_l = pred_live["q10"][0].cpu().numpy()
    q25_l = pred_live["q25"][0].cpu().numpy()
    med_l = pred_live["median_price"][0].cpu().numpy()
    mean_l = pred_live["mean_price"][0].cpu().numpy()
    q75_l = pred_live["q75"][0].cpu().numpy()
    q90_l = pred_live["q90"][0].cpu().numpy()
    q95_l = pred_live["q95"][0].cpu().numpy()

    ax_main.fill_between(
        fut_mins, _prep_live(q05_l), _prep_live(q95_l), color="#3b82f6", alpha=0.14, label="90% Confidence Band"
    )
    ax_main.fill_between(
        fut_mins, _prep_live(q10_l), _prep_live(q90_l), color="#2563eb", alpha=0.22, label="80% Confidence Band"
    )
    ax_main.fill_between(
        fut_mins, _prep_live(q25_l), _prep_live(q75_l), color="#1d4ed8", alpha=0.34, label="50% Confidence Band"
    )
    ax_main.plot(past_mins, past_p, color="#0f172a", lw=2.0, label="Recent 4h BTC-USD (5m)")
    ax_main.plot(fut_mins, _prep_live(med_l), color="#ef4444", lw=2.3, label="FFTFlow Median Forecast")
    ax_main.axvline(0, color="#475569", ls=":", lw=1.2)
    ax_main.set_title(
        f"Live Next-60m BTC-USD Forecast from {last_ts.strftime('%Y-%m-%d %H:%M UTC')} "
        f"(${last_price:,.2f})",
        fontsize=11.5,
        fontweight="bold",
    )
    ax_main.set_xlabel("Minutes Ahead (5-minute intervals)")
    ax_main.set_ylabel("BTC-USD Price ($)")
    ax_main.legend(loc="best", fontsize=8.5)

    # Right panel: Terminal (+60m) predicted price density (central 99% range for clean display)
    term_prices = pred_live["price_paths"][0, :, -1].cpu().numpy()
    lo_p, hi_p = np.percentile(term_prices, [0.5, 99.5])
    clipped_term = term_prices[(term_prices >= lo_p) & (term_prices <= hi_p)]
    ax_cal.hist(clipped_term, bins=50, density=True, color="#4f46e5", alpha=0.65, edgecolor="white")
    ax_cal.axvline(last_price, color="#0f172a", ls=":", lw=1.8, label=f"Current (${last_price:,.0f})")
    ax_cal.axvline(med_l[-1], color="#ef4444", ls="--", lw=2.0, label=f"+60m Median (${med_l[-1]:,.0f})")
    ax_cal.set_xlim(lo_p, hi_p)
    ax_cal.set_title(
        f"+60m Price Distribution (P(Up) = {float(pred_live['prob_up_horizon'][0])*100:.1f}%)",
        fontsize=11.5,
        fontweight="bold",
    )
    ax_cal.set_xlabel("Predicted BTC-USD Price at +60m ($)")
    ax_cal.set_ylabel("Probability Density")
    ax_cal.legend(loc="best", fontsize=8.5)

    fig.tight_layout()
    live_plot_path = out_dir / "btc_live_forecast.png"
    fig.savefig(live_plot_path, dpi=160)
    plt.close(fig)

    live_table = []
    r_paths = pred_live["return_paths"][0].cpu().numpy()  # (S, H)
    cum_r = np.cumsum(r_paths, axis=-1)
    for k in range(model.horizon):
        ts_k = last_ts + pd.Timedelta(minutes=5 * (k + 1))
        live_table.append(
            {
                "step_min": 5 * (k + 1),
                "timestamp_utc": ts_k.strftime("%Y-%m-%d %H:%M UTC"),
                "median_usd": round(float(med_l[k]), 2),
                "mean_usd": round(float(mean_l[k]), 2),
                "q10_usd": round(float(q10_l[k]), 2),
                "q25_usd": round(float(q25_l[k]), 2),
                "q75_usd": round(float(q75_l[k]), 2),
                "q90_usd": round(float(q90_l[k]), 2),
                "prob_above_now": round(float((cum_r[:, k] > 0.0).mean()), 4),
            }
        )

    return {
        "as_of_utc": last_ts.strftime("%Y-%m-%d %H:%M UTC"),
        "current_price_usd": round(last_price, 2),
        "realized_5m_vol_bps": round(float(v_live.item()) * 10000.0, 2),
        "learned_student_t_df": round(float(model.flow.df.item()), 2),
        "forecast_steps": live_table,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Train ConditionalFFTFlow on 5-minute BTC-USD.")
    parser.add_argument("--epochs", type=int, default=18)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=8e-4)
    parser.add_argument("--lookback", type=int, default=144)
    parser.add_argument("--horizon", type=int, default=12)
    parser.add_argument("--eval-only", action="store_true", help="Skip training and evaluate saved checkpoint.")
    args = parser.parse_args()

    torch.manual_seed(42)
    np.random.seed(42)

    root = Path(__file__).resolve().parent
    df = fetch_or_load_btc_5m(csv_path=root / "data" / "btc_usd_5m.csv")
    print(
        f"Loaded {len(df):,} 5m BTC-USD bars: "
        f"{df['datetime'].iloc[0]} -> {df['datetime'].iloc[-1]}"
    )

    windows = build_causal_windows(df, lookback=args.lookback, horizon=args.horizon)
    train_ds, val_ds, test_ds = chronological_split(windows, embargo=args.horizon)
    print(
        f"Causal splits | Train: {len(train_ds):,} | Val: {len(val_ds):,} | Test: {len(test_ds):,}"
    )

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, drop_last=True)
    val_loader = DataLoader(val_ds, batch_size=512, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=512, shuffle=False)

    device = select_device()
    print(f"Training ConditionalFFTFlow on device: {device}")

    model = ConditionalFFTFlow(
        lookback=args.lookback,
        horizon=args.horizon,
        in_channels=5,
        context_dim=96,
        num_flow_layers=8,
        hidden_dims=(128, 128),
        dropout=0.12,
        base_dist="student_t",
    ).to(device)

    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Trainable parameters: {n_params:,}")

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.epochs, eta_min=args.lr * 0.05
    )

    best_val_nll = float("inf")
    ckpt_path = root / "checkpoints" / "btc_5m_fftflow.pt"
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    history_log = []

    val_flow_0, val_gauss_0 = evaluate_nll(model, val_loader, device)
    print(
        f"Init  | Val Flow NLL: {val_flow_0:.3f} nats | Rolling-Vol Gaussian GBM NLL: {val_gauss_0:.3f} nats"
    )

    for epoch in range(1, (0 if args.eval_only else args.epochs) + 1):
        t0 = time.time()
        model.train()
        running_nll = 0.0
        n_batches = 0

        for x_past, r_vol, r_fut, _, _ in train_loader:
            x_past = x_past.to(device)
            r_vol = r_vol.to(device)
            r_fut = r_fut.to(device)

            optimizer.zero_grad()
            nll = -model.log_prob(r_fut, x_past, r_vol).mean()
            nll.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()

            running_nll += float(nll.item())
            n_batches += 1

        scheduler.step()
        train_nll = running_nll / max(n_batches, 1)
        val_nll, val_gauss = evaluate_nll(model, val_loader, device)
        dt = time.time() - t0

        improved = val_nll < best_val_nll
        if improved:
            best_val_nll = val_nll
            torch.save(
                {
                    "model_state": model.state_dict(),
                    "lookback": args.lookback,
                    "horizon": args.horizon,
                    "best_val_nll": best_val_nll,
                },
                ckpt_path,
            )

        history_log.append(
            {"epoch": epoch, "train_nll": train_nll, "val_nll": val_nll, "val_gauss_nll": val_gauss}
        )
        star = " *" if improved else ""
        print(
            f"Epoch {epoch:02d}/{args.epochs} ({dt:.1f}s) | "
            f"Train NLL: {train_nll:.3f} | Val NLL: {val_nll:.3f} "
            f"(vs GBM {val_gauss:.3f}) | df={model.flow.df.item():.2f}{star}"
        )

    # Restore best validation checkpoint for strictly held-out test evaluation
    best_ckpt = torch.load(ckpt_path, map_location=device, weights_only=True)
    model.load_state_dict(best_ckpt["model_state"])

    test_flow_nll, test_gauss_nll = evaluate_nll(model, test_loader, device)
    nll_gain_nats = test_gauss_nll - test_flow_nll
    print("\n=== Strictly Out-of-Sample Test Results ===")
    print(f"Test FFTFlow NLL:               {test_flow_nll:.3f} nats")
    print(f"Test Rolling-Vol Gaussian NLL:  {test_gauss_nll:.3f} nats")
    print(f"Log-Likelihood Improvement:    +{nll_gain_nats:.3f} nats (+{nll_gain_nats / args.horizon:.4f} nats/step)")

    test_metrics = evaluate_test_predictions(model, test_ds, device, num_samples=1024, eval_stride=2)
    test_metrics["test_flow_nll"] = round(test_flow_nll, 4)
    test_metrics["test_rolling_gaussian_nll"] = round(test_gauss_nll, 4)
    test_metrics["nll_improvement_nats"] = round(nll_gain_nats, 4)

    live_report = plot_backtest_and_live(
        model=model,
        df=df,
        test_ds=test_ds,
        history_log=history_log,
        metrics=test_metrics,
        device=device,
        out_dir=root / "outputs",
    )

    summary = {"test_metrics": test_metrics, "live_forecast": live_report}
    summary_path = root / "outputs" / "btc_evaluation_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2))
    print(f"\nSaved evaluation summary to {summary_path}")
    print("\n=== Live 5-Minute BTC-USD Price Forecast (Next 60 Minutes) ===")
    print(
        f"As of {live_report['as_of_utc']} | Current BTC-USD: ${live_report['current_price_usd']:,.2f} "
        f"| 5m Realized Vol: {live_report['realized_5m_vol_bps']:.2f} bps"
    )
    for row in live_report["forecast_steps"]:
        print(
            f"  +{row['step_min']:2d}m ({row['timestamp_utc']}) | "
            f"Median: ${row['median_usd']:,.2f} | "
            f"50% CI: [${row['q25_usd']:,.2f}, ${row['q75_usd']:,.2f}] | "
            f"80% CI: [${row['q10_usd']:,.2f}, ${row['q90_usd']:,.2f}] | "
            f"P(>Now): {row['prob_above_now']*100:.1f}%"
        )


if __name__ == "__main__":
    main()
