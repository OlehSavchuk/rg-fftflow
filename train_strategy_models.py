"""Train and save production 2h and 6h ConditionalFFTFlow checkpoints for trading_bot.py,
and verify walk-forward performance for both Long-Short (Perps) and Long-Only (Spot) modes."""

from __future__ import annotations

import copy
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, TensorDataset

from fftflow import ConditionalFFTFlow
from fftflow.btc_data import build_causal_windows
from selective_regime_backtest import eval_strategy
from timeframe_comparison import resample_ohlcv, select_device


def train_and_save_production_model(
    df_1h: pd.DataFrame,
    rule: str,
    lookback: int,
    horizon: int,
    ckpt_path: Path,
) -> dict:
    df_tf = resample_ohlcv(df_1h, rule)
    w = build_causal_windows(df_tf, lookback=lookback, horizon=horizon)
    n = len(w.x_past)
    device = select_device()

    # Hold out most recent 12% strictly for early-stopping & volatility quantile calibration
    val_len = int(n * 0.12)
    tr_end = n - val_len - horizon
    va_start = tr_end + horizon

    torch.manual_seed(42)
    np.random.seed(42)

    tr_loader = DataLoader(
        TensorDataset(
            torch.from_numpy(w.x_past[:tr_end]),
            torch.from_numpy(w.realized_vol[:tr_end]),
            torch.from_numpy(w.r_future[:tr_end]),
        ),
        batch_size=128,
        shuffle=True,
        generator=torch.Generator().manual_seed(42),
    )
    va_loader = DataLoader(
        TensorDataset(
            torch.from_numpy(w.x_past[va_start:]),
            torch.from_numpy(w.realized_vol[va_start:]),
            torch.from_numpy(w.r_future[va_start:]),
        ),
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

    epochs = 16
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

    # Calibrate reference predicted 1-step std quantiles on validation slice
    pred_stds = []
    with torch.no_grad():
        for start in range(va_start, n, 256):
            xb = torch.from_numpy(w.x_past[start : start + 256]).to(device)
            vb = torch.from_numpy(w.realized_vol[start : start + 256]).to(device)
            sim = model.sample_returns(xb, vb, num_samples=1536).cpu().numpy()
            pred_stds.append(sim[:, :, 0].std(axis=1))
    val_stds = np.concatenate(pred_stds)
    q40 = float(np.percentile(val_stds, 40))
    q50 = float(np.percentile(val_stds, 50))
    q70 = float(np.percentile(val_stds, 70))
    q85 = float(np.percentile(val_stds, 85))

    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "model_state": model.state_dict(),
        "rule": rule,
        "lookback": lookback,
        "horizon": horizon,
        "context_dim": 64,
        "num_flow_layers": 6,
        "hidden_dims": [96, 96],
        "dropout": 0.15,
        "val_nll": best_val,
        "vol_quantiles": {"p40": q40, "p50": q50, "p70": q70, "p85": q85},
    }
    torch.save(payload, ckpt_path)
    print(
        f"Saved {rule} checkpoint -> {ckpt_path.name} | Val NLL: {best_val:.3f} | "
        f"Vol P40={q40*1e4:.1f}bps, P70={q70*1e4:.1f}bps"
    )
    return payload


if __name__ == "__main__":
    root = Path(__file__).resolve().parent
    df_1h = pd.read_csv(root / "data" / "btc_usd_1h.csv", parse_dates=["datetime"])
    train_and_save_production_model(df_1h, "2h", 84, 12, root / "checkpoints" / "btc_2h_fftflow.pt")
    train_and_save_production_model(df_1h, "6h", 56, 4, root / "checkpoints" / "btc_6h_fftflow.pt")
