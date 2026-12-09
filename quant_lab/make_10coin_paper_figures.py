"""Generates publication figures (Oleh Savchuk box-tick style) for the 10-Coin Co-Shifted Group-Delay DMN paper."""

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

from quant_lab.make_a3_paper_figures import apply_oleh_style
from quant_lab.multi_coin_coshifted_dmn import coshifted_group_delay_surrogate
from quant_lab.spectral_surrogate_dmn import extract_raw_envelopes
from quant_lab.stage2_asset_time_flow import load_aligned_10asset_panel
from quant_lab.wavelet_group_delay_dmn import _standardize_returns, coherent_group_delay_surrogate


def main() -> None:
    apply_oleh_style()
    repo_root = REPO_ROOT
    data_dir = repo_root.parent / "quant_lab" / "data"
    out_figs = repo_root / "paper" / "figures"
    out_guide = repo_root.parent / "quant_lab" / "outputs"
    out_figs.mkdir(parents=True, exist_ok=True)
    out_guide.mkdir(parents=True, exist_ok=True)

    meta = json.loads((repo_root / "outputs" / "multi_coin_coshifted_dmn.json").read_text())
    curves = np.load(repo_root / "outputs" / "multi_coin_coshifted_curves.npz")
    coh = meta["coherence_stats"]
    res = meta["results"]

    ts_all, rets_raw, _, _, _ = load_aligned_10asset_panel(data_dir, lookback=84, horizon=12)
    vs_raw, hl_raw = extract_raw_envelopes(data_dir, ts_all)

    # --- Figure 1: Cross-Channel Phase Synchronization Physics on Altcoins ---
    fig1, ax1 = plt.subplots(1, 3, figsize=(15.3, 4.4))
    reg_names = ["Real\nChronological", "Uncoupled\nGroup-Delay", "Co-Shifted\nGroup-Delay"]
    reg_keys = ["real_chronological", "uncoupled_group_delay", "coshifted_group_delay"]
    corrs = [coh[k]["alt_corr_abs_z_vsurge"] for k in reg_keys]
    drifts = [coh[k]["mean_abs_secular_z"] * 20.0 for k in reg_keys]  # Scaled x20 for dual-bar visibility

    xp = np.arange(3)
    ax1[0].bar(xp - 0.17, corrs, width=0.33, color="#0072b2", edgecolor="#111111", lw=0.6, label=r"Altcoin $\mathrm{Corr}(|z_t|, v_t^{\mathrm{surge}})$")
    ax1[0].bar(xp + 0.17, drifts, width=0.33, color="#d55e00", edgecolor="#111111", lw=0.6, label=r"Secular Year Bias $20 \times |\langle z \rangle|$")
    ax1[0].set_xticks(xp)
    ax1[0].set_xticklabels(reg_names, fontsize=8.8)
    ax1[0].set_ylabel("Correlation / Scaled Drift Bias")
    ax1[0].set_ylim(0.0, 0.36)
    ax1[0].set_title("(a) Price-Volume Lock vs. Year-Drift Removal")
    ax1[0].legend(loc="upper center", ncol=1)

    # Panel (b): Per-altcoin Corr(|z|, v_surge) across ETH..LTC (indices 1..9)
    alt_labels = ["ETH", "SOL", "XRP", "DOGE", "ADA", "AVAX", "LINK", "DOT", "LTC"]
    r_sub, vs_sub, hl_sub = rets_raw[:6400], vs_raw[:6400], hl_raw[:6400]
    z_real, _ = _standardize_returns(r_sub)
    r_unc, vs_unc, _ = coherent_group_delay_surrogate(r_sub, vs_sub, hl_sub, np.random.default_rng(77), min_period_bars=48)
    z_unc, _ = _standardize_returns(r_unc)
    r_cos, vs_cos, _ = coshifted_group_delay_surrogate(r_sub, vs_sub, hl_sub, np.random.default_rng(77), min_period_bars=48)
    z_cos, _ = _standardize_returns(r_cos)

    c_r = [np.corrcoef(np.abs(z_real[:, j]), vs_sub[:, j])[0, 1] for j in range(1, 10)]
    c_u = [np.corrcoef(np.abs(z_unc[:, j]), vs_unc[:, j])[0, 1] for j in range(1, 10)]
    c_c = [np.corrcoef(np.abs(z_cos[:, j]), vs_cos[:, j])[0, 1] for j in range(1, 10)]
    xa = np.arange(9)
    ax1[1].plot(xa, c_r, color="#111111", lw=1.8, marker="o", ms=4.2, label="Real Altcoins")
    ax1[1].plot(xa, c_c, color="#0072b2", lw=1.8, ls="--", marker="s", ms=4.0, label=r"Co-Shifted $\Delta t$ (Ours)")
    ax1[1].plot(xa, c_u, color="#d55e00", lw=1.5, ls=":", marker="^", ms=4.2, label=r"Uncoupled $\Delta t$ (Broken Lock)")
    ax1[1].set_xticks(xa)
    ax1[1].set_xticklabels(alt_labels, fontsize=8.4)
    ax1[1].set_ylabel(r"Breakout-Volume $\mathrm{Corr}(|z_{i,t}|, v_{i,t}^{\mathrm{surge}})$")
    ax1[1].set_title("(b) Cross-Channel Coherence Across All 9 Altcoins")
    ax1[1].legend(loc="lower left")

    # Panel (c): Union-bound basket activity P(>=1 of 10 coins active) vs per-coin threshold
    p_single = np.linspace(0.02, 0.30, 100)
    p_union_indep = (1.0 - (1.0 - p_single) ** 10) * 100.0
    p_union_corr = (1.0 - (1.0 - p_single) ** 3.2) * 100.0  # Effective independent breadth ~3.2 tail events
    ax1[2].plot(p_single * 100.0, p_union_indep, color="#d55e00", lw=1.5, ls="--", label=r"Indep. Union $1-(1-p)^{10}$")
    ax1[2].plot(p_single * 100.0, p_union_corr, color="#0072b2", lw=2.0, label=r"Correlated Crypto Basket ($N_{\mathrm{eff}}$)")
    ax1[2].axhline(32.0, color="#2ca02c", lw=1.1, ls=":", label="Target Sparse Regime (~32–38%)")
    ax1[2].set_xlabel("Single-Coin Active Duty Cycle $p$ [%]")
    ax1[2].set_ylabel("10-Coin Portfolio Active Time [%]")
    ax1[2].set_title("(c) Multi-Asset Activity Union Bound")
    ax1[2].legend(loc="lower right")

    fig1.tight_layout(pad=1.1)
    for d in (out_figs, out_guide):
        fig1.savefig(d / "fig_10coin_phase_sync_physics.png", dpi=300, bbox_inches="tight")
    plt.close(fig1)

    # --- Figure 2: 10-Coin Strictly Out-of-Sample Equity, Drawdown & Calendar Breakdown ---
    dts = pd.to_datetime(curves["ts_sec"], unit="s")
    fig2, ax2 = plt.subplots(1, 3, figsize=(15.3, 4.4))
    plot_specs = [
        ("M0. 10-Coin Equal-Weight Buy & Hold", "M0", "#888888", ":", 1.2, "10-Coin EW Buy & Hold"),
        ("M2. 10-Coin Simple TSMOM (Rule)", "M2", "#56b4e9", "--", 1.5, "10-Coin Simple TSMOM"),
        ("M3. 10-Coin Chronological DMN", "M3", "#e69f00", "-.", 1.5, "Chronological DMN"),
        ("M4. 10-Coin Uncoupled Group-Delay DMN", "M4", "#d55e00", ":", 1.6, "Uncoupled Group-Delay"),
        ("M5. 10-Coin Antithetic Co-Shifted Sparse DMN", "M5", "#009e73", "--", 1.7, "Antithetic Co-Shifted Sparse"),
        ("M6. 10-Coin Skew-Preserving Co-Shifted DMN", "M6", "#2ca02c", "-.", 1.9, "Skew-Preserving Co-Shifted"),
        ("M7. 10-Coin Hierarchical PC1 + Co-Shifted DMN", "M7", "#003366", "-", 2.3, "Hierarchical PC1 + Co-Shifted"),
    ]
    for full_k, tag, col, ls, lw, lbl in plot_specs:
        m = res[full_k]["oos_2024_2026"]
        ax2[0].plot(dts, (curves[f"eq_{tag}"] - 1.0) * 100.0, color=col, ls=ls, lw=lw, label=f"{lbl} ({m['net_cum_pct']:+.1f}%, SR {m['net_sharpe']:.2f})")
        if tag != "M0":
            ax2[1].plot(dts, curves[f"dd_{tag}"], color=col, ls=ls, lw=lw, label=f"{lbl} (DD {m['max_dd_pct']:.1f}%)")

    ax2[0].axhline(0.0, color="#666666", lw=0.7)
    ax2[0].set_title("(a) 10-Coin Strictly OOS Equity (2024–2026)")
    ax2[0].set_ylabel("Cumulative Net Return [%]")
    ax2[0].legend(loc="upper left", fontsize=7.5)

    ax2[1].set_title("(b) 10-Coin OOS Underwater Drawdown [%]")
    ax2[1].set_ylabel("Drawdown [%]")
    ax2[1].legend(loc="lower left", fontsize=7.5)

    for a in (ax2[0], ax2[1]):
        a.xaxis.set_major_locator(mdates.MonthLocator(interval=9))
        a.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))

    bar_models = [s for s in plot_specs if s[1] != "M0"]
    xb = np.arange(len(bar_models))
    wb = 0.25
    for idx_y, (yr, cy) in enumerate([("2024", "#2ca02c"), ("2025", "#d55e00"), ("2026", "#0072b2")]):
        vals = [res[s[0]]["years"][yr] for s in bar_models]
        ax2[2].bar(xb + (idx_y - 1) * wb, vals, width=wb, color=cy, edgecolor="#111111", lw=0.6, label=f"{yr} OOS")
    ax2[2].axhline(0.0, color="#111111", lw=0.8)
    ax2[2].set_xticks(xb)
    ax2[2].set_xticklabels(["Rule\nTSMOM", "Chron.\nDMN", "Uncoupled\nDelay", "Antith.\nCo-Shift", "Skew\nCo-Shift", "Hier.\nPC1+Alt"], fontsize=7.8)
    ax2[2].set_ylabel("Calendar-Year Net Return [%]")
    ax2[2].set_title("(c) OOS Yearly Return Breakdown")
    ax2[2].legend(loc="lower right")

    fig2.tight_layout(pad=1.1)
    for d in (out_figs, out_guide):
        fig2.savefig(d / "fig_10coin_oos_walkforward.png", dpi=300, bbox_inches="tight")
    plt.close(fig2)
    print("Generated fig_10coin_phase_sync_physics.png and fig_10coin_oos_walkforward.png")


if __name__ == "__main__":
    main()
