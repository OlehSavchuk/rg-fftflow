"""Controlled ablation benchmark: Conditional FFT-Flow vs No-FFT and No-Flow baselines."""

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
import torch
from torch.utils.data import DataLoader

from fftflow import ConditionalFFTFlow
from fftflow.btc_data import (
    BTCWindowDataset,
    build_causal_windows,
    chronological_split,
    fetch_or_load_btc_5m,
)


def select_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def empirical_crps(samples: np.ndarray, truth: np.ndarray) -> float:
    """Computes exact empirical CRPS for `(N, M)` sample matrix against `(N,)` truth."""
    s_sorted = np.sort(samples, axis=1)
    n, m = s_sorted.shape
    term1 = np.mean(np.abs(s_sorted - truth[:, None]), axis=1)
    weights = (2 * np.arange(1, m + 1) - m - 1)[None, :]
    term2 = np.sum(weights * s_sorted, axis=1) / (m * m)
    return float(np.mean(term1 - term2))


@torch.no_grad()
def eval_nll_loader(
    model: ConditionalFFTFlow, loader: DataLoader, device: torch.device
) -> float:
    model.eval()
    total_nll = 0.0
    total_n = 0
    for x_past, r_vol, r_fut, _, _ in loader:
        x_past = x_past.to(device)
        r_vol = r_vol.to(device)
        r_fut = r_fut.to(device)
        lp = model.log_prob(r_fut, x_past, r_vol)
        total_nll += float((-lp).sum().item())
        total_n += x_past.shape[0]
    return total_nll / total_n


def train_variant(
    name: str,
    model: ConditionalFFTFlow,
    train_loader: DataLoader,
    val_loader: DataLoader,
    device: torch.device,
    epochs: int = 10,
    lr: float = 8e-4,
) -> Tuple[ConditionalFFTFlow, List[float]]:
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=epochs, eta_min=lr * 0.05
    )
    best_val = float("inf")
    best_state = copy.deepcopy(model.state_dict())
    val_curve: List[float] = []

    for ep in range(1, epochs + 1):
        model.train()
        for x_past, r_vol, r_fut, _, _ in train_loader:
            x_past = x_past.to(device)
            r_vol = r_vol.to(device)
            r_fut = r_fut.to(device)
            optimizer.zero_grad()
            loss = -model.log_prob(r_fut, x_past, r_vol).mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()
        scheduler.step()

        val_nll = eval_nll_loader(model, val_loader, device)
        val_curve.append(val_nll)
        if val_nll < best_val:
            best_val = val_nll
            best_state = copy.deepcopy(model.state_dict())

    print(f"[{name:<34}] Best Val NLL: {best_val:.3f} nats")
    model.load_state_dict(best_state)
    return model, val_curve


@torch.no_grad()
def evaluate_all_metrics(
    model: ConditionalFFTFlow | None,
    test_ds: BTCWindowDataset,
    test_loader: DataLoader,
    device: torch.device,
    num_samples: int = 512,
    stride: int = 2,
) -> Dict[str, float]:
    """Evaluates joint NLL, terminal CRPS, path-range CRPS, calibration, MAE & hit rate."""
    if model is not None:
        test_nll = eval_nll_loader(model, test_loader, device)
    else:
        # Classical Rolling-Vol Gaussian GBM baseline
        total_nll, total_n = 0.0, 0
        for _, r_vol, r_fut, _, _ in test_loader:
            lp = -0.5 * (
                (r_fut / r_vol).pow(2) + 2.0 * torch.log(r_vol) + math.log(2.0 * math.pi)
            ).sum(dim=-1)
            total_nll += float((-lp).sum().item())
            total_n += r_fut.shape[0]
        test_nll = total_nll / total_n

    indices = np.arange(0, len(test_ds), stride)
    batch_size = 128

    term_samples_list = []
    range_samples_list = []
    med_60m_list = []
    p_up_60m_list = []
    true_60m_list = []
    true_range_list = []
    p0_list = []
    cov50_hits, cov80_hits, cov90_hits = [], [], []
    range_cov90_hits = []

    rng_gen = torch.Generator(device=device).manual_seed(123)

    for start in range(0, len(indices), batch_size):
        idx = indices[start : start + batch_size]
        x_b = test_ds.x_past[idx].to(device)
        v_b = test_ds.realized_vol[idx].to(device)
        p_b = test_ds.current_price[idx].to(device)
        fp_b = test_ds.future_prices[idx].numpy()  # (B, H)
        p0_np = p_b.cpu().numpy()

        if model is not None:
            out = model.predict_prices(p_b, x_b, v_b, num_samples=num_samples)
            paths = out["price_paths"].cpu().numpy()  # (B, S, H)
        else:
            z = torch.randn(
                (len(idx), num_samples, test_ds.r_future.shape[-1]),
                generator=rng_gen,
                device=device,
            )
            r_sim = z * v_b.unsqueeze(1)
            paths = (p_b[:, None, None] * torch.exp(torch.cumsum(r_sim, dim=-1))).cpu().numpy()

        term_s = paths[:, :, -1]  # (B, S)
        # Full 60m path excursion including p0: max(p0..p12) - min(p0..p12)
        paths_with_p0 = np.concatenate([p0_np[:, None, None].repeat(num_samples, axis=1), paths], axis=-1)
        true_with_p0 = np.concatenate([p0_np[:, None], fp_b], axis=-1)
        sim_range = paths_with_p0.max(axis=-1) - paths_with_p0.min(axis=-1)
        true_range = true_with_p0.max(axis=-1) - true_with_p0.min(axis=-1)

        q05, q10, q25, q50, q75, q90, q95 = np.percentile(
            term_s, [5, 10, 25, 50, 75, 90, 95], axis=1
        )
        rq05, rq95 = np.percentile(sim_range, [5, 95], axis=1)

        true_60 = fp_b[:, -1]
        cov50_hits.append((true_60 >= q25) & (true_60 <= q75))
        cov80_hits.append((true_60 >= q10) & (true_60 <= q90))
        cov90_hits.append((true_60 >= q05) & (true_60 <= q95))
        range_cov90_hits.append((true_range >= rq05) & (true_range <= rq95))

        term_samples_list.append(term_s)
        range_samples_list.append(sim_range)
        med_60m_list.append(q50)
        p_up_60m_list.append((term_s > p0_np[:, None]).mean(axis=1))
        true_60m_list.append(true_60)
        true_range_list.append(true_range)
        p0_list.append(p0_np)

    term_samples = np.concatenate(term_samples_list, axis=0)
    range_samples = np.concatenate(range_samples_list, axis=0)
    med_60m = np.concatenate(med_60m_list, axis=0)
    p_up_60m = np.concatenate(p_up_60m_list, axis=0)
    true_60m = np.concatenate(true_60m_list, axis=0)
    true_range_all = np.concatenate(true_range_list, axis=0)
    p0_all = np.concatenate(p0_list, axis=0)

    c50 = float(np.concatenate(cov50_hits).mean())
    c80 = float(np.concatenate(cov80_hits).mean())
    c90 = float(np.concatenate(cov90_hits).mean())
    rc90 = float(np.concatenate(range_cov90_hits).mean())
    ece = (abs(c50 - 0.50) + abs(c80 - 0.80) + abs(c90 - 0.90)) / 3.0

    return {
        "test_nll_nats": round(test_nll, 3),
        "crps_60m_usd": round(empirical_crps(term_samples, true_60m), 2),
        "range_crps_60m_usd": round(empirical_crps(range_samples, true_range_all), 2),
        "mae_60m_usd": round(float(np.abs(med_60m - true_60m).mean()), 2),
        "dir_acc_60m_pct": round(float(((p_up_60m > 0.5) == (true_60m > p0_all)).mean() * 100.0), 2),
        "cov_90_pct": round(c90 * 100.0, 1),
        "range_cov_90_pct": round(rc90 * 100.0, 1),
        "calib_ece_pct": round(ece * 100.0, 2),
    }


def main() -> None:
    root = Path(__file__).resolve().parent
    df = fetch_or_load_btc_5m(csv_path=root / "data" / "btc_usd_5m.csv")
    windows = build_causal_windows(df, lookback=144, horizon=12)
    train_ds, val_ds, test_ds = chronological_split(windows, embargo=12)

    device = select_device()
    val_loader = DataLoader(val_ds, batch_size=512, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=512, shuffle=False)

    specs = [
        ("1. Rolling-Vol GBM (No ML)", None),
        (
            "2. Neural Gaussian (No Flow)",
            dict(num_flow_layers=0, base_dist="normal", use_fft=False),
        ),
        (
            "3. Neural Student-t (No Flow)",
            dict(num_flow_layers=0, base_dist="student_t", use_fft=False),
        ),
        (
            "4. Time-Domain RealNVP (No FFT)",
            dict(num_flow_layers=8, base_dist="student_t", use_fft=False),
        ),
        (
            "5. Conditional FFT-Flow (Full)",
            dict(num_flow_layers=8, base_dist="student_t", use_fft=True),
        ),
    ]

    results: Dict[str, Dict] = {}
    val_curves: Dict[str, List[float]] = {}

    for label, cfg in specs:
        t0 = time.time()
        if cfg is None:
            metrics = evaluate_all_metrics(None, test_ds, test_loader, device)
            metrics["params"] = 0
            results[label] = metrics
            print(f"[{label:<34}] Test NLL: {metrics['test_nll_nats']:.3f} nats")
            continue

        torch.manual_seed(42)
        np.random.seed(42)
        train_loader = DataLoader(
            train_ds,
            batch_size=256,
            shuffle=True,
            drop_last=True,
            generator=torch.Generator().manual_seed(42),
        )
        model = ConditionalFFTFlow(
            lookback=144,
            horizon=12,
            in_channels=5,
            context_dim=96,
            hidden_dims=(128, 128),
            dropout=0.12,
            **cfg,
        ).to(device)
        n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        model, v_curve = train_variant(
            label, model, train_loader, val_loader, device, epochs=10, lr=8e-4
        )
        val_curves[label] = v_curve
        metrics = evaluate_all_metrics(model, test_ds, test_loader, device)
        metrics["params"] = n_params
        metrics["train_sec"] = round(time.time() - t0, 1)
        results[label] = metrics

    out_dir = root / "outputs"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "ablation_results.json").write_text(json.dumps(results, indent=2))

    # Plot clean 3-panel ablation comparison chart
    plt.style.use("seaborn-v0_8-darkgrid")
    fig, axes = plt.subplots(1, 3, figsize=(16, 5.2))
    short_names = [
        "Rolling GBM\n(No ML)",
        "Neural Gauss\n(No Flow)",
        "Neural Stud-t\n(No Flow)",
        "Time RealNVP\n(No FFT)",
        "Cond FFT-Flow\n(Full)",
    ]
    colors = ["#94a3b8", "#64748b", "#f59e0b", "#3b82f6", "#10b981"]

    nlls = [results[k]["test_nll_nats"] for k, _ in specs]
    # Plot log-likelihood gain vs Rolling GBM (higher = better)
    base_nll = nlls[0]
    ll_gains = [base_nll - v for v in nlls]
    bars1 = axes[0].bar(short_names, ll_gains, color=colors, edgecolor="white", width=0.62)
    axes[0].set_title("Out-of-Sample Joint Log-Likelihood Gain\n(vs Rolling GBM, Higher = Better)", fontsize=10.5, fontweight="bold")
    axes[0].set_ylabel("Log-Likelihood Gain (+nats / 12-step path)")
    for b, val in zip(bars1, ll_gains):
        axes[0].text(b.get_x() + b.get_width() / 2, val + 0.08, f"+{val:.2f}", ha="center", fontsize=8.5, fontweight="bold")

    range_crps = [results[k]["range_crps_60m_usd"] for k, _ in specs]
    bars2 = axes[1].bar(short_names, range_crps, color=colors, edgecolor="white", width=0.62)
    axes[1].set_title("60m Path Excursion (High-Low Range) CRPS\n(USD Error, Lower = Better)", fontsize=10.5, fontweight="bold")
    axes[1].set_ylabel("CRPS ($ USD)")
    axes[1].set_ylim(min(range_crps) * 0.90, max(range_crps) * 1.05)
    for b, val in zip(bars2, range_crps):
        axes[1].text(b.get_x() + b.get_width() / 2, val + 1.5, f"${val:.1f}", ha="center", fontsize=8.5, fontweight="bold")

    rcov = [results[k]["range_cov_90_pct"] for k, _ in specs]
    bars3 = axes[2].bar(short_names, rcov, color=colors, edgecolor="white", width=0.62)
    axes[2].axhline(90.0, color="#ef4444", ls="--", lw=1.8, label="Ideal 90% Target")
    axes[2].set_title("60m Path Excursion 90% Interval Coverage\n(Closer to 90% = Better Joint Calibration)", fontsize=10.5, fontweight="bold")
    axes[2].set_ylabel("Empirical Coverage (%)")
    axes[2].set_ylim(50, 100)
    axes[2].legend(loc="lower right", fontsize=8.5)
    for b, val in zip(bars3, rcov):
        axes[2].text(b.get_x() + b.get_width() / 2, val + 1.0, f"{val:.1f}%", ha="center", fontsize=8.5, fontweight="bold")

    for ax in axes:
        ax.tick_params(axis="x", labelsize=8.5)

    fig.suptitle("Ablation Study on 5-Minute BTC-USD: Conditional FFT-Flow vs No-FFT & No-Flow Models", fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_dir / "ablation_comparison.png", dpi=160)
    plt.close(fig)

    print("\n=== Summary Table ===")
    header = f"{'Model':<34} | {'Test NLL':>9} | {'60m CRPS':>9} | {'Range CRPS':>10} | {'60m MAE':>8} | {'Dir%':>6} | {'90%Cov':>7} | {'Rng90%':>7}"
    print(header)
    print("-" * len(header))
    for k, _ in specs:
        r = results[k]
        print(
            f"{k:<34} | {r['test_nll_nats']:>9.3f} | ${r['crps_60m_usd']:>8.2f} | "
            f"${r['range_crps_60m_usd']:>9.2f} | ${r['mae_60m_usd']:>7.2f} | "
            f"{r['dir_acc_60m_pct']:>5.2f}% | {r['cov_90_pct']:>6.1f}% | {r['range_cov_90_pct']:>6.1f}%"
        )


if __name__ == "__main__":
    main()
