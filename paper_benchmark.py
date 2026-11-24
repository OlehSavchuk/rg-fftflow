"""Multi-seed, multi-task paper benchmark for RG-FFTFlow vs SOTA baselines.

Evaluates 24h -> 8h (L=288 -> H=96 five-minute intervals) probabilistic forecasting
across 3 random seeds on two real-world 5-minute BTC-USD tasks:
  - Task A: 96-step fat-tailed return & USD price trajectory forecasting
  - Task B: 96-step cyclical log-volatility (Parkinson range) profile forecasting
"""

from __future__ import annotations

import copy
import json
import math
import time
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, TensorDataset

from fftflow import RGFFTFlow
from fftflow.baselines import (
    ConditionalFlowMatching,
    DenseBaselineFlow,
    FourierFlowICLR2021,
    GARCH11StudentT,
)
from fftflow.btc_data import fetch_or_load_btc_5m


def select_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def empirical_crps(samples: np.ndarray, truth: np.ndarray) -> float:
    """Exact empirical CRPS for `(N, M)` sample matrix against `(N,)` truth."""
    s_sorted = np.sort(samples, axis=1)
    _, m = s_sorted.shape
    term1 = np.mean(np.abs(s_sorted - truth[:, None]), axis=1)
    weights = (2 * np.arange(1, m + 1) - m - 1)[None, :]
    term2 = np.sum(weights * s_sorted, axis=1) / (m * m)
    return float(np.mean(term1 - term2))


def build_diurnal_dataset(df: pd.DataFrame, lookback: int = 288, horizon: int = 96) -> Dict[str, np.ndarray]:
    """Builds 7-channel causal 24h windows including UTC diurnal clock harmonics."""
    close = df["close"].to_numpy(dtype=np.float64)
    open_ = df["open"].to_numpy(dtype=np.float64)
    high = df["high"].to_numpy(dtype=np.float64)
    low = df["low"].to_numpy(dtype=np.float64)
    vol = df["volume"].to_numpy(dtype=np.float64)
    dts = pd.to_datetime(df["datetime"], utc=True)

    ret = np.zeros_like(close)
    ret[1:] = np.diff(np.log(close))
    hl_range = np.log(np.maximum(high, low) / np.maximum(low, 1e-8))
    log_range = np.log(hl_range + 1e-5)
    body_ratio = (close - open_) / (np.maximum(high - low, 0.0) + 1e-8 * close)
    log_vol = np.log1p(np.maximum(vol, 0.0))
    ema_ret = pd.Series(ret).ewm(span=12, adjust=False).mean().to_numpy()

    # UTC time-of-day harmonics (period = 24h = 1440 min)
    mins_utc = (dts.dt.hour * 60 + dts.dt.minute).to_numpy(dtype=np.float64)
    tod_sin = np.sin(2.0 * np.pi * mins_utc / 1440.0)
    tod_cos = np.cos(2.0 * np.pi * mins_utc / 1440.0)

    total = len(close)
    valid_t = np.arange(lookback, total - horizon)
    past_idx = valid_t[:, None] + np.arange(-lookback + 1, 1)[None, :]
    fut_idx = valid_t[:, None] + np.arange(1, horizon + 1)[None, :]

    ret_w = ret[past_idx]
    rng_w = hl_range[past_idx]
    lrng_w = log_range[past_idx]
    body_w = body_ratio[past_idx]
    lvol_w = log_vol[past_idx]
    ema_w = ema_ret[past_idx]

    rv = np.maximum(np.sqrt(np.mean(ret_w**2, axis=1, keepdims=True) + 1e-10), 1e-5)
    v_mean = lvol_w.mean(axis=1, keepdims=True)
    v_std = lvol_w.std(axis=1, keepdims=True) + 1e-5

    lrng_mean = lrng_w.mean(axis=1, keepdims=True)
    lrng_std = np.maximum(lrng_w.std(axis=1, keepdims=True), 0.05)

    x_ret_past = np.stack(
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

    x_vol_past = np.stack(
        [
            np.clip((lrng_w - lrng_mean) / lrng_std, -6.0, 6.0),
            np.clip(np.abs(ret_w) / rv, 0.0, 12.0),
            np.clip(body_w, -1.0, 1.0),
            np.clip((lvol_w - v_mean) / v_std, -6.0, 6.0),
            np.clip(ema_w / rv, -6.0, 6.0),
            tod_sin[past_idx],
            tod_cos[past_idx],
        ],
        axis=-1,
    ).astype(np.float32)

    y_vol_fut = (log_range[fut_idx] - lrng_mean).astype(np.float32)

    return {
        "raw_ret": ret,
        "valid_t": valid_t,
        "raw_ret_past": ret_w,
        "x_ret_past": x_ret_past,
        "scale_ret": rv.astype(np.float32),
        "y_ret_fut": ret[fut_idx].astype(np.float32),
        "p0": close[valid_t].astype(np.float32),
        "p_fut": close[fut_idx].astype(np.float32),
        "x_vol_past": x_vol_past,
        "scale_vol": lrng_std.astype(np.float32),
        "y_vol_fut": y_vol_fut,
    }


def split_indices(n: int, embargo: int = 96, train_stride: int = 4, eval_stride: int = 6):
    tr_end = int(n * 0.72)
    va_start = tr_end + embargo
    va_end = int(n * 0.85)
    te_start = va_end + embargo
    return (
        np.arange(0, tr_end, train_stride),
        np.arange(va_start, va_end, eval_stride),
        np.arange(te_start, n, eval_stride),
    )


def train_model(
    model: torch.nn.Module,
    is_cfm: bool,
    train_loader: DataLoader,
    val_loader: DataLoader,
    device: torch.device,
    epochs: int = 12,
    lr: float = 8e-4,
) -> torch.nn.Module:
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=2e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=lr * 0.05)
    best_val = float("inf")
    best_state = copy.deepcopy(model.state_dict())

    for _ in range(epochs):
        model.train()
        for xb, sb, yb in train_loader:
            xb, sb, yb = xb.to(device), sb.to(device), yb.to(device)
            opt.zero_grad()
            loss = model.cfm_loss(yb, xb, sb) if is_cfm else -model.log_prob(yb, xb, sb).mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
        sched.step()

        model.eval()
        val_loss, val_n = 0.0, 0
        with torch.no_grad():
            for xb, sb, yb in val_loader:
                xb, sb, yb = xb.to(device), sb.to(device), yb.to(device)
                l_val = model.cfm_loss(yb, xb, sb) * len(xb) if is_cfm else -model.log_prob(yb, xb, sb).sum()
                val_loss += float(l_val.item())
                val_n += len(xb)
        avg_val = val_loss / val_n
        if avg_val < best_val:
            best_val = avg_val
            best_state = copy.deepcopy(model.state_dict())

    model.load_state_dict(best_state)
    return model


@torch.no_grad()
def eval_return_task(
    model: torch.nn.Module,
    is_cfm: bool,
    x_te: torch.Tensor,
    s_te: torch.Tensor,
    y_te: torch.Tensor,
    p0_te: np.ndarray,
    pf_te: np.ndarray,
    device: torch.device,
    num_samples: int = 384,
) -> Dict[str, float]:
    model.eval()
    bsz = 128
    total_nll = 0.0
    sim_list = []

    for i in range(0, len(x_te), bsz):
        xb = x_te[i : i + bsz].to(device)
        sb = s_te[i : i + bsz].to(device)
        yb = y_te[i : i + bsz].to(device)
        if not is_cfm:
            total_nll += float((-model.log_prob(yb, xb, sb)).sum().item())
        sim_r = model.sample_trajectories(xb, sb, num_samples=num_samples).cpu().numpy()
        sim_list.append(sim_r)

    sim_ret = np.concatenate(sim_list, axis=0)  # (N, S, H)
    paths = p0_te[:, None, None] * np.exp(np.cumsum(sim_ret, axis=-1))
    term_s = paths[:, :, -1]
    true_term = pf_te[:, -1]

    p_full = np.concatenate([p0_te[:, None, None].repeat(num_samples, axis=1), paths], axis=-1)
    t_full = np.concatenate([p0_te[:, None], pf_te], axis=-1)
    sim_rng = p_full.max(axis=-1) - p_full.min(axis=-1)
    true_rng = t_full.max(axis=-1) - t_full.min(axis=-1)

    q05, q10, q25, _, q75, q90, q95 = np.percentile(term_s, [5, 10, 25, 50, 75, 90, 95], axis=1)
    c50 = float(((true_term >= q25) & (true_term <= q75)).mean())
    c80 = float(((true_term >= q10) & (true_term <= q90)).mean())
    c90 = float(((true_term >= q05) & (true_term <= q95)).mean())
    ece = (abs(c50 - 0.50) + abs(c80 - 0.80) + abs(c90 - 0.90)) / 3.0 * 100.0

    return {
        "nll": float("nan") if is_cfm else total_nll / len(x_te),
        "term_crps": empirical_crps(term_s, true_term),
        "range_crps": empirical_crps(sim_rng, true_rng),
        "ece_pct": ece,
    }


@torch.no_grad()
def eval_volatility_task(
    model: torch.nn.Module,
    is_cfm: bool,
    x_te: torch.Tensor,
    s_te: torch.Tensor,
    y_te: torch.Tensor,
    device: torch.device,
    num_samples: int = 384,
) -> Dict[str, float]:
    model.eval()
    bsz = 128
    total_nll = 0.0
    sim_list = []

    for i in range(0, len(x_te), bsz):
        xb = x_te[i : i + bsz].to(device)
        sb = s_te[i : i + bsz].to(device)
        yb = y_te[i : i + bsz].to(device)
        if not is_cfm:
            total_nll += float((-model.log_prob(yb, xb, sb)).sum().item())
        sim_y = model.sample_trajectories(xb, sb, num_samples=num_samples).cpu().numpy()
        sim_list.append(sim_y)

    sim_all = np.concatenate(sim_list, axis=0)  # (N, S, H)
    y_true = y_te.numpy()  # (N, H)

    # Average per-step profile CRPS across 8 evenly spaced horizons + peak 8h spike CRPS
    probe_steps = [5, 17, 29, 41, 53, 65, 77, 95]
    step_crps = float(np.mean([empirical_crps(sim_all[:, :, k], y_true[:, k]) for k in probe_steps]))
    peak_crps = empirical_crps(sim_all.max(axis=-1), y_true.max(axis=-1))

    # Mean profile (8h average log-volatility) calibration ECE
    sim_mean = sim_all.mean(axis=-1)
    true_mean = y_true.mean(axis=-1)
    q05, q10, q25, _, q75, q90, q95 = np.percentile(sim_mean, [5, 10, 25, 50, 75, 90, 95], axis=1)
    c50 = float(((true_mean >= q25) & (true_mean <= q75)).mean())
    c80 = float(((true_mean >= q10) & (true_mean <= q90)).mean())
    c90 = float(((true_mean >= q05) & (true_mean <= q95)).mean())
    ece = (abs(c50 - 0.50) + abs(c80 - 0.80) + abs(c90 - 0.90)) / 3.0 * 100.0

    return {
        "nll": float("nan") if is_cfm else total_nll / len(x_te),
        "profile_crps": step_crps,
        "peak_crps": peak_crps,
        "ece_pct": ece,
    }


def summarize_seeds(runs: List[Dict[str, float]]) -> Dict[str, Dict[str, float]]:
    keys = runs[0].keys()
    out = {}
    for k in keys:
        vals = [r[k] for r in runs]
        if any(math.isnan(v) for v in vals):
            out[k] = {"mean": None, "std": None}
        else:
            out[k] = {"mean": round(float(np.mean(vals)), 3), "std": round(float(np.std(vals)), 3)}
    return out


def build_models() -> List[Tuple[str, callable, bool]]:
    return [
        ("Fourier Flows (ICLR 2021)", lambda: FourierFlowICLR2021(288, 96, 7), False),
        ("CFM-TS (Flow Matching)", lambda: ConditionalFlowMatching(288, 96, 7), True),
        ("Time-Domain RealNVP (No FFT)", lambda: DenseBaselineFlow(288, 96, 7, use_fft=False), False),
        ("Dense Conditional FFT-Flow", lambda: DenseBaselineFlow(288, 96, 7, use_fft=True), False),
        ("RG-FFTFlow (Ours)", lambda: RGFFTFlow(288, 96, 7, ir_modes=12, ir_layers=6, uv_layers=2), False),
        ("TF-RG-FFTFlow (Ours)", lambda: RGFFTFlow(288, 96, 7, ir_modes=12, ir_layers=4, uv_layers=2, time_layers=3), False),
    ]


def main() -> None:
    root = Path(__file__).resolve().parent
    df = fetch_or_load_btc_5m(root / "data" / "btc_usd_5m.csv")
    data = build_diurnal_dataset(df, lookback=288, horizon=96)
    n_total = len(data["valid_t"])
    tr_idx, va_idx, te_idx = split_indices(n_total, embargo=96, train_stride=4, eval_stride=6)
    print(f"24h->8h (L=288, H=96) Windows | Train: {len(tr_idx)} | Val: {len(va_idx)} | Test: {len(te_idx)}")

    device = select_device()
    seeds = [42, 43, 44]
    report: Dict[str, Dict] = {"task_returns_96": {}, "task_volatility_96": {}}

    # --- 1. Econometric GARCH(1,1)-t Baseline on Task A ---
    t0 = time.time()
    raw_train_end_bar = int(data["valid_t"][tr_idx[-1]])
    garch = GARCH11StudentT().fit(data["raw_ret"][1:raw_train_end_bar])
    garch_runs = []
    p0_te = data["p0"][te_idx]
    pf_te = data["p_fut"][te_idx]
    for sd in seeds:
        g_nll, g_sim = garch.evaluate_and_sample(
            data["raw_ret_past"][te_idx], data["y_ret_fut"][te_idx], num_samples=384, seed=sd
        )
        paths = p0_te[:, None, None] * np.exp(np.cumsum(g_sim, axis=-1))
        term_s = paths[:, :, -1]
        true_term = pf_te[:, -1]
        p_full = np.concatenate([p0_te[:, None, None].repeat(384, axis=1), paths], axis=-1)
        t_full = np.concatenate([p0_te[:, None], pf_te], axis=-1)
        q05, q10, q25, _, q75, q90, q95 = np.percentile(term_s, [5, 10, 25, 50, 75, 90, 95], axis=1)
        ece = (
            abs(((true_term >= q25) & (true_term <= q75)).mean() - 0.50)
            + abs(((true_term >= q10) & (true_term <= q90)).mean() - 0.80)
            + abs(((true_term >= q05) & (true_term <= q95)).mean() - 0.90)
        ) / 3.0 * 100.0
        garch_runs.append(
            {
                "nll": g_nll,
                "term_crps": empirical_crps(term_s, true_term),
                "range_crps": empirical_crps(p_full.max(-1) - p_full.min(-1), t_full.max(-1) - t_full.min(-1)),
                "ece_pct": float(ece),
            }
        )
    report["task_returns_96"]["GARCH(1,1)-Student-t"] = {
        "params": 5,
        "metrics": summarize_seeds(garch_runs),
    }
    print(
        f"[Task A | GARCH(1,1)-Student-t      ] "
        f"NLL: {report['task_returns_96']['GARCH(1,1)-Student-t']['metrics']['nll']['mean']} "
        f"({time.time()-t0:.1f}s)"
    )

    # --- 2. Neural Models on Task A (96-step Return & Price Trajectories) ---
    x_tr_a = torch.from_numpy(data["x_ret_past"][tr_idx])
    s_tr_a = torch.from_numpy(data["scale_ret"][tr_idx])
    y_tr_a = torch.from_numpy(data["y_ret_fut"][tr_idx])
    val_loader_a = DataLoader(
        TensorDataset(
            torch.from_numpy(data["x_ret_past"][va_idx]),
            torch.from_numpy(data["scale_ret"][va_idx]),
            torch.from_numpy(data["y_ret_fut"][va_idx]),
        ),
        batch_size=256,
    )
    x_te_a = torch.from_numpy(data["x_ret_past"][te_idx])
    s_te_a = torch.from_numpy(data["scale_ret"][te_idx])
    y_te_a = torch.from_numpy(data["y_ret_fut"][te_idx])

    for name, factory, is_cfm in build_models():
        t_m = time.time()
        runs = []
        n_params = 0
        for sd in seeds:
            torch.manual_seed(sd)
            np.random.seed(sd)
            tr_loader = DataLoader(
                TensorDataset(x_tr_a, s_tr_a, y_tr_a),
                batch_size=256,
                shuffle=True,
                drop_last=True,
                generator=torch.Generator().manual_seed(sd),
            )
            model = factory().to(device)
            n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
            model = train_model(model, is_cfm, tr_loader, val_loader_a, device, epochs=12, lr=8e-4)
            runs.append(eval_return_task(model, is_cfm, x_te_a, s_te_a, y_te_a, p0_te, pf_te, device))

        summ = summarize_seeds(runs)
        report["task_returns_96"][name] = {"params": n_params, "metrics": summ}
        print(
            f"[Task A | {name:<26}] Params: {n_params:>7,} | "
            f"NLL: {summ['nll']['mean']} | RangeCRPS: ${summ['range_crps']['mean']} ({time.time()-t_m:.1f}s)"
        )

    # --- 3. Neural Models on Task B (96-step Diurnal Log-Volatility Profile) ---
    x_tr_b = torch.from_numpy(data["x_vol_past"][tr_idx])
    s_tr_b = torch.from_numpy(data["scale_vol"][tr_idx])
    y_tr_b = torch.from_numpy(data["y_vol_fut"][tr_idx])
    val_loader_b = DataLoader(
        TensorDataset(
            torch.from_numpy(data["x_vol_past"][va_idx]),
            torch.from_numpy(data["scale_vol"][va_idx]),
            torch.from_numpy(data["y_vol_fut"][va_idx]),
        ),
        batch_size=256,
    )
    x_te_b = torch.from_numpy(data["x_vol_past"][te_idx])
    s_te_b = torch.from_numpy(data["scale_vol"][te_idx])
    y_te_b = torch.from_numpy(data["y_vol_fut"][te_idx])

    for name, factory, is_cfm in build_models():
        t_m = time.time()
        runs = []
        n_params = 0
        for sd in seeds:
            torch.manual_seed(sd)
            np.random.seed(sd)
            tr_loader = DataLoader(
                TensorDataset(x_tr_b, s_tr_b, y_tr_b),
                batch_size=256,
                shuffle=True,
                drop_last=True,
                generator=torch.Generator().manual_seed(sd),
            )
            model = factory().to(device)
            n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
            model = train_model(model, is_cfm, tr_loader, val_loader_b, device, epochs=12, lr=8e-4)
            runs.append(eval_volatility_task(model, is_cfm, x_te_b, s_te_b, y_te_b, device))

        summ = summarize_seeds(runs)
        report["task_volatility_96"][name] = {"params": n_params, "metrics": summ}
        print(
            f"[Task B | {name:<26}] Params: {n_params:>7,} | "
            f"NLL: {summ['nll']['mean']} | ProfCRPS: {summ['profile_crps']['mean']} ({time.time()-t_m:.1f}s)"
        )

    out_dir = root / "outputs"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "paper_benchmark_results.json").write_text(json.dumps(report, indent=2))

    # Generate publication-grade 2x2 summary figure
    plt.style.use("seaborn-v0_8-whitegrid")
    fig, axes = plt.subplots(2, 2, figsize=(15, 9.8))

    # Panel A: Task A Joint NLL (lower is better -> plot -NLL = Joint Log-Likelihood, higher is better)
    ll_models_a = [
        "GARCH(1,1)-Student-t",
        "Fourier Flows (ICLR 2021)",
        "Time-Domain RealNVP (No FFT)",
        "Dense Conditional FFT-Flow",
        "RG-FFTFlow (Ours)",
    ]
    short_a = ["GARCH(1,1)-t", "Fourier Flows\n(ICLR 2021)", "Time RealNVP\n(No FFT)", "Dense\nFFT-Flow", "RG-FFTFlow\n(Ours)"]
    cols_a = ["#94a3b8", "#f59e0b", "#64748b", "#3b82f6", "#10b981"]
    ll_vals_a = [-report["task_returns_96"][m]["metrics"]["nll"]["mean"] for m in ll_models_a]
    ll_stds_a = [report["task_returns_96"][m]["metrics"]["nll"]["std"] for m in ll_models_a]
    b1 = axes[0, 0].bar(short_a, ll_vals_a, yerr=ll_stds_a, capsize=4, color=cols_a, width=0.58)
    axes[0, 0].set_ylim(min(ll_vals_a) - 8, max(ll_vals_a) + 8)
    axes[0, 0].set_title("(a) Task A: 8h BTC Return Joint Log-Likelihood (nats, ↑)", fontweight="bold")
    axes[0, 0].set_ylabel("Out-of-Sample Log-Likelihood (nats)")
    for b, v in zip(b1, ll_vals_a):
        axes[0, 0].text(b.get_x() + b.get_width() / 2, v + 1.2, f"{v:.1f}", ha="center", fontsize=8.5, fontweight="bold")

    # Panel B: Task A 8-Hour Excursion Range CRPS (all 6 models)
    all_models_a = [
        "GARCH(1,1)-Student-t",
        "Fourier Flows (ICLR 2021)",
        "CFM-TS (Flow Matching)",
        "Time-Domain RealNVP (No FFT)",
        "Dense Conditional FFT-Flow",
        "RG-FFTFlow (Ours)",
    ]
    short_all = ["GARCH-t", "FourierFlows\n(ICLR '21)", "CFM-TS\n(ODE)", "Time\nRealNVP", "Dense\nFFT-Flow", "RG-FFTFlow\n(Ours)"]
    cols_all = ["#94a3b8", "#f59e0b", "#a855f7", "#64748b", "#3b82f6", "#10b981"]
    rc_vals = [report["task_returns_96"][m]["metrics"]["range_crps"]["mean"] for m in all_models_a]
    rc_stds = [report["task_returns_96"][m]["metrics"]["range_crps"]["std"] for m in all_models_a]
    b2 = axes[0, 1].bar(short_all, rc_vals, yerr=rc_stds, capsize=4, color=cols_all, width=0.58)
    axes[0, 1].set_ylim(min(rc_vals) * 0.88, max(rc_vals) * 1.06)
    axes[0, 1].set_title("(b) Task A: 8h Price Excursion Range CRPS ($ USD, ↓)", fontweight="bold")
    axes[0, 1].set_ylabel("CRPS ($ USD)")
    for b, v in zip(b2, rc_vals):
        axes[0, 1].text(b.get_x() + b.get_width() / 2, v + 6.0, f"${v:.0f}", ha="center", fontsize=8.5, fontweight="bold")

    # Panel C: Task B Diurnal Log-Volatility Joint Log-Likelihood (higher is better)
    ll_models_b = [
        "Fourier Flows (ICLR 2021)",
        "Time-Domain RealNVP (No FFT)",
        "Dense Conditional FFT-Flow",
        "RG-FFTFlow (Ours)",
    ]
    short_b = ["Fourier Flows\n(ICLR 2021)", "Time RealNVP\n(No FFT)", "Dense\nFFT-Flow", "RG-FFTFlow\n(Ours)"]
    cols_b = ["#f59e0b", "#64748b", "#3b82f6", "#10b981"]
    ll_vals_b = [-report["task_volatility_96"][m]["metrics"]["nll"]["mean"] for m in ll_models_b]
    ll_stds_b = [report["task_volatility_96"][m]["metrics"]["nll"]["std"] for m in ll_models_b]
    b3 = axes[1, 0].bar(short_b, ll_vals_b, yerr=ll_stds_b, capsize=4, color=cols_b, width=0.55)
    axes[1, 0].set_ylim(min(ll_vals_b) - 10, max(ll_vals_b) + 8)
    axes[1, 0].set_title("(c) Task B: 8h Diurnal Log-Volatility Log-Likelihood (nats, ↑)", fontweight="bold")
    axes[1, 0].set_ylabel("Out-of-Sample Log-Likelihood (nats)")
    for b, v in zip(b3, ll_vals_b):
        axes[1, 0].text(b.get_x() + b.get_width() / 2, v + 0.8, f"{v:.1f}", ha="center", fontsize=8.5, fontweight="bold")

    # Panel D: Parameter Efficiency Frontier (Params vs Task B Log-Likelihood)
    for m, col, lbl in zip(ll_models_b, cols_b, ["Fourier Flows (ICLR '21)", "Time-Domain RealNVP", "Dense FFT-Flow", "RG-FFTFlow (Ours)"]):
        p_k = report["task_volatility_96"][m]["params"] / 1e3
        ll_v = -report["task_volatility_96"][m]["metrics"]["nll"]["mean"]
        ll_s = report["task_volatility_96"][m]["metrics"]["nll"]["std"]
        axes[1, 1].errorbar(p_k, ll_v, yerr=ll_s, fmt="o", ms=11, color=col, capsize=4, label=f"{lbl} ({p_k:.0f}k)")
    axes[1, 1].set_title("(d) Parameter Efficiency vs. Out-of-Sample Log-Likelihood", fontweight="bold")
    axes[1, 1].set_xlabel("Trainable Parameters (Thousands, ← Smaller)")
    axes[1, 1].set_ylabel("Task B Test Log-Likelihood (nats, ↑)")
    axes[1, 1].legend(loc="best", fontsize=8.5)

    fig.suptitle(
        "Multi-Seed Benchmark (L=288 → H=96, 3 Seeds): RG-FFTFlow vs. Fourier Flows, CFM-TS, RealNVP & GARCH-t",
        fontsize=13.5,
        fontweight="bold",
    )
    fig.tight_layout()
    fig.savefig(out_dir / "paper_benchmark_figure.png", dpi=180)
    plt.close(fig)
    print("\nSaved complete multi-seed results & figure to outputs/!")


if __name__ == "__main__":
    main()
