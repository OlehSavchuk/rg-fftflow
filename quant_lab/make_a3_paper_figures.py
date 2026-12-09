"""Generates publication figures for the standalone Flow-Free A3 Coherent Group-Delay DMN paper.

Uses Oleh Savchuk's figure conventions (`xtick/ytick direction='in'`, 4-sided box ticks,
minor ticks on, `grid=False`, `legend.frameon=False`).
"""

from __future__ import annotations

import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from quant_lab.spectral_surrogate_dmn import extract_raw_envelopes, fft_long_mode_phase_shift
from quant_lab.stage1_multi_asset import compute_causal_panel_signals
from quant_lab.stage2_asset_time_flow import load_aligned_10asset_panel
from quant_lab.wavelet_group_delay_dmn import coherent_group_delay_surrogate


def apply_oleh_style() -> None:
    plt.rcParams.update({
        "font.size": 10.5,
        "axes.labelsize": 11.5,
        "axes.titlesize": 11.0,
        "axes.linewidth": 1.1,
        "axes.grid": False,
        "xtick.labelsize": 9.8,
        "ytick.labelsize": 9.8,
        "xtick.direction": "in",
        "ytick.direction": "in",
        "xtick.top": True,
        "xtick.bottom": True,
        "ytick.left": True,
        "ytick.right": True,
        "xtick.minor.visible": True,
        "ytick.minor.visible": True,
        "xtick.major.size": 5.0,
        "ytick.major.size": 5.0,
        "xtick.minor.size": 2.6,
        "ytick.minor.size": 2.6,
        "legend.frameon": False,
        "legend.fontsize": 8.4,
    })


def main() -> None:
    apply_oleh_style()
    repo_root = REPO_ROOT
    data_dir = repo_root.parent / "quant_lab" / "data"
    out_paper_figs = repo_root / "paper" / "figures"
    out_guide = repo_root.parent / "quant_lab" / "outputs"
    out_paper_figs.mkdir(parents=True, exist_ok=True)
    out_guide.mkdir(parents=True, exist_ok=True)

    ts_all, rets_raw, _, _, _ = load_aligned_10asset_panel(data_dir, lookback=84, horizon=12)
    sig = compute_causal_panel_signals(rets_raw, lookback=84, horizon=12)
    vs_raw, hl_raw = extract_raw_envelopes(data_dir, ts_all)

    # --- Figure 1: Spectral Phase Dispersion, Wavepacket Localization & Schmitt-Trigger Hysteresis ---
    fig1, axes = plt.subplots(1, 3, figsize=(15.2, 4.4))
    rng = np.random.default_rng(19)
    k_ir = 32
    k_grid = np.arange(0, k_ir + 1, dtype=np.float64)
    u = k_grid / float(k_ir)
    phi_indep = rng.uniform(-np.pi, np.pi, size=len(k_grid))
    phi_indep[0] = 0.0
    phi_coh = 0.40 * np.sin(np.pi * u) - 0.28 * np.sin(2.0 * np.pi * u) + 0.18 * np.sin(3.0 * np.pi * u)

    axes[0].plot(k_grid, phi_indep, color="#d55e00", lw=1.1, ls="--", marker="o", ms=2.6, alpha=0.82, label=r"Indep. $\phi_k \sim \mathcal{U}[-\pi,\pi]$")
    axes[0].plot(k_grid, phi_coh, color="#0072b2", lw=2.2, label=r"Coherent $\phi_{\mathrm{disp}}(\omega_k)$ ($C^0$ at $K_{\mathrm{IR}}$)")
    axes[0].axhline(0.0, color="#666666", lw=0.7, ls=":")
    axes[0].set_xlabel(r"Infrared Wavenumber Index $k$")
    axes[0].set_ylabel(r"Phase Warp $\Delta\phi(\omega_k)$ [rad]")
    axes[0].set_title(r"(a) Spectral Dispersion vs. Random Phase")
    axes[0].legend(loc="lower left")

    r_demo = rets_raw[:6400]
    t_days = np.arange(len(r_demo)) / 12.0
    r_ind, _, _ = fft_long_mode_phase_shift(r_demo, vs_raw[:6400], hl_raw[:6400], np.random.default_rng(19), min_period_bars=60)
    r_c1, _, _ = coherent_group_delay_surrogate(r_demo, vs_raw[:6400], hl_raw[:6400], np.random.default_rng(19), min_period_bars=48)
    r_c2, _, _ = coherent_group_delay_surrogate(r_demo, vs_raw[:6400], hl_raw[:6400], np.random.default_rng(23), min_period_bars=48)
    axes[1].plot(t_days, np.cumsum(r_demo[:, 0]) * 100.0, color="#111111", lw=1.8, label="Real BTC (+Year Drift)")
    axes[1].plot(t_days, np.cumsum(r_ind[:, 0]) * 100.0, color="#d55e00", lw=1.15, ls="--", label="Indep. FFT (Smeared Waves)")
    axes[1].plot(t_days, np.cumsum(r_c1[:, 0]) * 100.0, color="#0072b2", lw=1.55, label=r"A3 Coherent #1 ($X_0=0, \xi=+1$)")
    axes[1].plot(t_days, np.cumsum(r_c2[:, 0]) * 100.0, color="#2ca02c", lw=1.45, label=r"A3 Coherent #2 ($X_0=0, \xi=-1$)")
    axes[1].axhline(0.0, color="#666666", lw=0.7, ls=":")
    axes[1].set_xlabel("Training Horizon [Days]")
    axes[1].set_ylabel("Cumulative Log-Return [%]")
    axes[1].set_title("(b) Preserved Flat Zones & Localized Trends")
    axes[1].legend(loc="upper left")

    u_grid = np.linspace(-2.6, 2.6, 500)
    t_ent, t_ex = 1.460, 0.784
    mag = np.clip(0.75 + 0.25 * (np.abs(u_grid) - t_ent), 0.70, 1.00)
    a_from_flat = np.where(np.abs(u_grid) > t_ent, np.sign(u_grid) * mag, 0.0)
    a_hold_long = np.where(u_grid > t_ex, 0.90, np.where(u_grid < -t_ent, -mag, 0.0))
    a_soft = (1.0 / (1.0 + np.exp(-4.5 * (np.abs(u_grid) - t_ent)))) * np.tanh(1.6 * u_grid)

    axes[2].axvspan(t_ex, t_ent, color="#0072b2", alpha=0.11, label=r"Hysteresis Band $[\theta_{\mathrm{exit}}, \theta_{\mathrm{ent}}]$")
    axes[2].axvspan(-t_ent, -t_ex, color="#0072b2", alpha=0.11)
    axes[2].plot(u_grid, a_from_flat, color="#111111", lw=2.0, label=r"Entry from Cash ($a_{t-1}=0$)")
    axes[2].plot(u_grid, a_hold_long, color="#0072b2", lw=1.8, ls="--", label=r"Hold from Long ($a_{t-1}>0$)")
    axes[2].plot(u_grid, a_soft, color="#d55e00", lw=1.4, ls=":", label=r"BPTT Smooth Gate ($\beta=4.5$)")
    axes[2].set_xlabel(r"Latent Conviction $u_t$")
    axes[2].set_ylabel(r"Regime Action $a_t \in [-1, 1]$")
    axes[2].set_title(r"(c) Trained Schmitt Trigger ($\theta_{\mathrm{ent}}=1.46, \theta_{\mathrm{exit}}=0.78$)")
    axes[2].legend(loc="upper left")

    fig1.tight_layout(pad=1.1)
    for d in (out_paper_figs, out_guide):
        fig1.savefig(d / "fig_a3_dispersion_and_hysteresis.png", dpi=300, bbox_inches="tight")
    plt.close(fig1)

    # --- Figure 2: Calendar-Year Breakdown, Risk-Adjusted Metrics & Fee-Tier Survival ---
    w_res = json.loads((repo_root / "outputs" / "wavelet_group_delay_dmn.json").read_text())
    d_res = json.loads((repo_root / "outputs" / "deep_regime_nn_results.json").read_text())["results"]

    models = [
        ("Naive BCE\nClassifier", d_res["A1. BTC Naive Classifier NN"], "#888888"),
        ("Rule Simple\nTSMOM", w_res["A0. BTC Simple TSMOM (Rule)"], "#e69f00"),
        ("Chronological\nDMN", w_res["A1. BTC DMN (Chronological)"], "#56b4e9"),
        ("Indep. FFT\nSurrogate DMN", w_res["A2. BTC DMN (Indep. Long-FFT)"], "#d55e00"),
        ("A3 Coherent\nGroup-Delay", w_res["A3. BTC DMN (Coherent Group-Delay)"], "#003366"),
    ]
    fig2, ax2 = plt.subplots(1, 3, figsize=(15.2, 4.4))
    x_pos = np.arange(len(models))
    w_bar = 0.25
    for idx_y, (yr, col_y) in enumerate([("2024", "#2ca02c"), ("2025", "#d55e00"), ("2026", "#0072b2")]):
        vals = [m[1]["years"][yr] for m in models]
        ax2[0].bar(x_pos + (idx_y - 1) * w_bar, vals, width=w_bar, color=col_y, edgecolor="#111111", lw=0.6, label=f"{yr} OOS")
    ax2[0].axhline(0.0, color="#111111", lw=0.8)
    ax2[0].set_xticks(x_pos)
    ax2[0].set_xticklabels([m[0] for m in models], fontsize=8.4)
    ax2[0].set_ylabel("Calendar-Year Net Return [%]")
    ax2[0].set_title("(a) OOS Yearly Returns (2024 Bull / 2025 Chop / 2026 Bear)")
    ax2[0].legend(loc="lower right")

    srs = [m[1]["oos_2024_2026"]["net_sharpe"] for m in models]
    cals = [m[1]["oos_2024_2026"]["calmar"] for m in models]
    ax2[1].bar(x_pos - 0.17, srs, width=0.33, color="#0072b2", edgecolor="#111111", lw=0.6, label="Net Sharpe Ratio")
    ax2[1].bar(x_pos + 0.17, cals, width=0.33, color="#2ca02c", edgecolor="#111111", lw=0.6, label="Calmar Ratio (CAGR / |MaxDD|)")
    ax2[1].axhline(0.0, color="#111111", lw=0.8)
    ax2[1].set_xticks(x_pos)
    ax2[1].set_xticklabels([m[0] for m in models], fontsize=8.4)
    ax2[1].set_ylabel("Annualized Risk-Adjusted Ratio")
    ax2[1].set_title("(b) Strictly OOS Sharpe & Calmar (No Flow)")
    ax2[1].legend(loc="upper left")

    fee_grid = np.linspace(0.0, 20.0, 41)
    for lbl, entry, col in models[1:]:
        m_o = entry["oos_2024_2026"]
        eq_3bps = 1.0 + m_o["net_cum_pct"] / 100.0
        turn_x = m_o["total_turnover_x"]
        # Exact multiplicative fee scaling: eq(f) = eq(3bps) * exp(-turn_x * (f - 3.0) * 1e-4)
        net_curve = (eq_3bps * np.exp(-turn_x * (fee_grid - 3.0) * 1e-4) - 1.0) * 100.0
        clean_lbl = lbl.replace("\n", " ")
        ax2[2].plot(fee_grid, net_curve, color=col, lw=2.1 if "A3" in clean_lbl else 1.5, label=f"{clean_lbl} ({turn_x:.0f}x turn)")
    ax2[2].axhline(0.0, color="#111111", lw=0.8, ls=":")
    ax2[2].axvline(3.0, color="#666666", lw=0.8, ls="--")
    ax2[2].set_xlabel("One-Way Execution Cost [bps / leg]")
    ax2[2].set_ylabel("2024–2026 Cumulative Net Return [%]")
    ax2[2].set_title("(c) Transaction-Cost Survival Frontier")
    ax2[2].legend(loc="lower left")

    fig2.tight_layout(pad=1.1)
    for d in (out_paper_figs, out_guide):
        fig2.savefig(d / "fig_a3_calendar_and_fee_frontier.png", dpi=300, bbox_inches="tight")
    plt.close(fig2)
    print("Generated fig_a3_dispersion_and_hysteresis.png and fig_a3_calendar_and_fee_frontier.png")


if __name__ == "__main__":
    main()
