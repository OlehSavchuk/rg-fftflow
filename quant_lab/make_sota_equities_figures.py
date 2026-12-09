"""Generates publication-grade figures (Oleh Savchuk box-tick style) for the SOTA US Equities Paper & Guide."""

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


def main() -> None:
    apply_oleh_style()
    out_figs = REPO_ROOT / "paper" / "figures"
    out_guide = REPO_ROOT.parent / "quant_lab" / "outputs"
    out_figs.mkdir(parents=True, exist_ok=True)
    out_guide.mkdir(parents=True, exist_ok=True)

    meta = json.loads((REPO_ROOT / "outputs" / "sota_equities_results.json").read_text())
    curves = np.load(REPO_ROOT / "outputs" / "sota_equities_curves.npz")
    res = meta["results"]
    dts = pd.to_datetime(curves["ts_sec"], unit="s")

    # --- Figure 1: Equity Market Physics & Dynamic Crisis Allocation ---
    fig1, ax1 = plt.subplots(1, 3, figsize=(15.4, 4.5))
    univ_lbls = ["10-Coin\nCrypto", "10-Stock\nEquities", "50-Stock\nS&P 100"]
    neff_vals = [1.92, 3.21, float(meta["n_eff_50"])]
    cols_u = ["#888888", "#56b4e9", "#0072b2"]
    bars = ax1[0].bar(univ_lbls, neff_vals, color=cols_u, width=0.52, edgecolor="black", linewidth=0.8)
    for b, v in zip(bars, neff_vals):
        ax1[0].text(b.get_x() + b.get_width() / 2, v + 0.14, f"$N_{{\\mathrm{{eff}}}}={v:.2f}$", ha="center", va="bottom", fontsize=9.5)
    ax1[0].set_ylim(0, max(neff_vals) * 1.25)
    ax1[0].set_ylabel("Effective Independent Bets ($N_{\\mathrm{eff}}$)")
    ax1[0].set_title("(a) Cross-Sectional Breadth: Crypto vs. Stocks")

    ab_keys = [
        ("S0a. S&P 500 (SPY) Buy & Hold", "SPY\nB&H", "#777777"),
        ("S1. Naive Short-Term (5d) Momentum", "Naive\n5d Mom", "#d55e00"),
        ("S2. 12-1m Residual Momentum (Skip 1m)", "12-1m\nResMom", "#e69f00"),
        ("S3. Multi-Pillar Neural Top-12 (100% Eq)", "Neural\nTop-12", "#56b4e9"),
        ("S4. SOTA Long-Only (Neural + VIX/BIL/GLD)", "SOTA\nLong-Only", "#0072b2"),
        ("S5. SOTA Vol-Targeted 1.2x Institutional", "SOTA 1.2x\nVol-Tgt", "#009e73"),
    ]
    x_pos = np.arange(len(ab_keys))
    sr_v = [res[k]["oos_2022_2026"]["net_sharpe"] for k, _, _ in ab_keys]
    cal_v = [res[k]["oos_2022_2026"]["calmar"] for k, _, _ in ab_keys]
    ax1[1].bar(x_pos - 0.17, sr_v, width=0.33, color="#0072b2", edgecolor="black", linewidth=0.7, label="Net Sharpe")
    ax1[1].bar(x_pos + 0.17, cal_v, width=0.33, color="#009e73", edgecolor="black", linewidth=0.7, label="Calmar Ratio")
    ax1[1].axhline(0.0, color="black", lw=0.7)
    ax1[1].set_xticks(x_pos); ax1[1].set_xticklabels([l for _, l, _ in ab_keys], fontsize=8.3)
    ax1[1].set_ylabel("Risk-Adjusted Ratio (2022-2026 OOS)")
    ax1[1].set_title("(b) Step-by-Step Pillar Ablation")
    ax1[1].legend(loc="upper left", fontsize=8.5)

    g_eq = curves["g_eq"] * 100.0
    gld_w = curves["gld_w"] * 100.0
    bil_w = curves["bil_w"] * 100.0
    ax1[2].stackplot(dts, g_eq, gld_w, bil_w, labels=["Top-12 S&P 100 Stocks", "Gold (GLD)", "US T-Bills (BIL)"], colors=["#0072b2", "#e69f00", "#cccccc"], alpha=0.88)
    ax1[2].set_ylim(0, 100)
    ax1[2].set_ylabel("Portfolio Allocation (%)")
    ax1[2].set_title("(c) Macro Schmitt-Trigger Crisis Shield")
    ax1[2].xaxis.set_major_locator(mdates.YearLocator())
    ax1[2].xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax1[2].legend(loc="lower left", fontsize=8.2)
    fig1.tight_layout(pad=1.1)
    for d in (out_figs, out_guide):
        fig1.savefig(d / "fig_sota_equities_physics.png", dpi=300, bbox_inches="tight")
    plt.close(fig1)

    # --- Figure 2: 5-Year OOS Equity Curves ($10k), Drawdowns, and Yearly Returns ---
    fig2, ax2 = plt.subplots(1, 3, figsize=(15.4, 4.5))
    plot_specs = [
        ("S0a", "S0a. S&P 500 (SPY) Buy & Hold", "SPY Buy & Hold", "#666666", "--", 1.5),
        ("S0b", "S0b. 50-Stock S&P 100 Equal-Weight B&H", "50-Stock Equal-Wt", "#999999", ":", 1.4),
        ("S1", "S1. Naive Short-Term (5d) Momentum", "Naive 5d Mom", "#d55e00", "-.", 1.3),
        ("S3", "S3. Multi-Pillar Neural Top-12 (100% Eq)", "Neural Top-12 (100% Eq)", "#56b4e9", "--", 1.7),
        ("S4", "S4. SOTA Long-Only (Neural + VIX/BIL/GLD)", "SOTA Long-Only", "#0072b2", "-", 2.3),
        ("S5", "S5. SOTA Vol-Targeted 1.2x Institutional", "SOTA 1.2x Vol-Tgt", "#009e73", "-", 2.3),
    ]
    for tag, full_k, lbl, col, ls, lw in plot_specs:
        m_o = res[full_k]["oos_2022_2026"]
        ax2[0].plot(dts, curves[f"eq_{tag}"] * 10000.0, color=col, ls=ls, lw=lw, label=f"{lbl} ({m_o['net_cum_pct']:+.0f}%, SR {m_o['net_sharpe']:.2f})")
        ax2[1].plot(dts, curves[f"dd_{tag}"], color=col, ls=ls, lw=lw, label=f"{lbl} ({m_o['max_dd_pct']:.1f}%)")
    ax2[0].set_ylabel("Portfolio Value (USD)")
    ax2[0].set_title("(a) 5-Year OOS Growth of USD 10,000 (1.5 bps)")
    ax2[0].legend(loc="upper left", fontsize=7.6)
    ax2[1].set_ylabel("Drawdown from Peak (%)")
    ax2[1].set_title("(b) Underwater Drawdown Risk (2022-2026)")
    ax2[1].legend(loc="lower right", fontsize=7.5)
    for a in (ax2[0], ax2[1]):
        a.xaxis.set_major_locator(mdates.YearLocator()); a.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))

    yrs = ["2022", "2023", "2024", "2025", "2026"]
    xy = np.arange(len(yrs))
    for off, (full_k, lbl, col) in zip([-0.26, 0.0, 0.26], [
        ("S0a. S&P 500 (SPY) Buy & Hold", "SPY (S&P 500)", "#777777"),
        ("S4. SOTA Long-Only (Neural + VIX/BIL/GLD)", "SOTA Long-Only", "#0072b2"),
        ("S5. SOTA Vol-Targeted 1.2x Institutional", "SOTA 1.2x Vol-Tgt", "#009e73"),
    ]):
        yv = [res[full_k]["years"][y] for y in yrs]
        ax2[2].bar(xy + off, yv, width=0.25, color=col, edgecolor="black", linewidth=0.6, label=lbl)
    ax2[2].axhline(0.0, color="black", lw=0.7)
    ax2[2].set_xticks(xy); ax2[2].set_xticklabels(yrs)
    ax2[2].set_ylabel("Calendar-Year Net Return (%)")
    ax2[2].set_title("(c) Year-by-Year Bull & Bear Consistency")
    ax2[2].legend(loc="upper left", fontsize=8.0)
    fig2.tight_layout(pad=1.1)
    for d in (out_figs, out_guide):
        fig2.savefig(d / "fig_sota_equities_walkforward.png", dpi=300, bbox_inches="tight")
    plt.close(fig2)
    print("Saved SOTA US Equities figures -> paper/figures/")


if __name__ == "__main__":
    main()
