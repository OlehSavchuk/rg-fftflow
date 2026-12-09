"""Generates Figure 3 (300 DPI) for the formal 2D Spatio-Spectral RG-FFTFlow paper:
  (A) 1.0x (~320k) vs. 1/10th (~30k) Parameter Capacity Scaling (Basket CRPS, VaR Error, 3.4y Calmar)
  (B) Time-Varying Effective Number of Independent Crypto Bets N_eff(t) (Mean ~ 1.92 vs. Nominal N = 10)
  (C) Why Multi-Asset + 2D Flow Wins on 3.4y Calmar/MaxDD (2.7x) Yet Nearly Ties Single-BTC+Flow on OOS Sharpe
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from quant_lab.stage2_asset_time_flow import load_aligned_10asset_panel


plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9.3,
    "axes.titlesize": 10.4,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.2,
    "axes.spines.top": False,
    "axes.spines.right": False,
})


def compute_rolling_neff(rets: np.ndarray, window: int = 252) -> np.ndarray:
    """Computes rolling causal Participation Ratio `N_eff(t) = (Tr C)^2 / ||C||_F^2` over `window` 2h bars (21d)."""
    m, n_a = rets.shape
    out = np.full(m, np.nan, dtype=np.float64)
    for t in range(window, m):
        w = rets[t - window : t]
        std = w.std(axis=0, keepdims=True) + 1e-8
        z = (w - w.mean(axis=0, keepdims=True)) / std
        corr = (z.T @ z) / max(window - 1, 1)
        frob_sq = float(np.sum(corr**2))
        out[t] = (n_a * n_a) / max(frob_sq, 1e-8)
    return out


def main() -> None:
    repo_root = Path(__file__).resolve().parent.parent
    data_dir = repo_root.parent / "quant_lab" / "data"
    out_repo = repo_root / "outputs"
    out_guide = repo_root.parent / "quant_lab" / "outputs"
    out_guide.mkdir(parents=True, exist_ok=True)

    ts_all, rets, _, _, _ = load_aligned_10asset_panel(data_dir, lookback=84, horizon=12)
    neff_ts = compute_rolling_neff(rets, window=252)
    valid = ~np.isnan(neff_ts)
    dts = ts_all[valid].tz_localize(None)
    neff_v = neff_ts[valid]

    hist = json.loads((out_repo / "historic_full_benchmark.json").read_text())
    st2 = json.loads((out_repo / "stage2_asset_time_results.json").read_text())
    tenth = json.loads((out_repo / "tenth_param_ablation.json").read_text())

    fig, axes = plt.subplots(1, 3, figsize=(15.4, 4.7), gridspec_kw={"width_ratios": [1.05, 1.15, 1.05]})
    ax_a, ax_b, ax_c = axes

    # Panel A: 1.0x (~320k) vs 1/10th (~30k) Exact 4-Fold OOS 5% VaR Error & Basket CRPS
    labels_a = [
        "1.0x Time\nRealNVP\n(324k)",
        "1/10th Time\nRealNVP\n(29k)",
        "1/10th Full\nSpectral\n(29k)",
        "1.0x 3-Tier\nRG-Flow\n(319k)",
        "1/10th 3-Tier\nRG-Flow\n(31k)",
    ]
    p_st2 = st2["probabilistic_120d_oos"]
    p_10 = tenth["probabilistic_4fold"]
    var_errs = [
        p_st2["2. 2D Factor Time-Domain RealNVP (No FFT/RG)"]["basket_var05_calib_err_pct"],
        p_10["1/10th Full 2D Time RealNVP"]["basket_var05_calib_err_pct"],
        p_10["1/10th Full 2D Spectral Flow"]["basket_var05_calib_err_pct"],
        p_st2["3. 2D Asset x Time RG-FFTFlow (Ours)"]["basket_var05_calib_err_pct"],
        p_10["1/10th 2D RG-FFTFlow (3-Tier)"]["basket_var05_calib_err_pct"],
    ]
    crps_vals = [
        p_st2["2. 2D Factor Time-Domain RealNVP (No FFT/RG)"]["basket_24h_crps_bps"],
        p_10["1/10th Full 2D Time RealNVP"]["basket_24h_crps_bps"],
        p_10["1/10th Full 2D Spectral Flow"]["basket_24h_crps_bps"],
        p_st2["3. 2D Asset x Time RG-FFTFlow (Ours)"]["basket_24h_crps_bps"],
        p_10["1/10th 2D RG-FFTFlow (3-Tier)"]["basket_24h_crps_bps"],
    ]
    cols_a = ["#8c6bb1", "#bcbddc", "#2b8cbe", "#238b45", "#005a32"]
    bars_a = ax_a.bar(range(5), var_errs, color=cols_a, width=0.58, edgecolor="black", lw=0.8)
    for idx, b in enumerate(bars_a):
        ax_a.text(
            b.get_x() + b.get_width() / 2.0, b.get_height() + 0.08,
            f"{var_errs[idx]:.2f}%\n({crps_vals[idx]:.1f}bp)",
            ha="center", va="bottom", fontsize=7.6, fontweight="bold",
        )
    ax_a.set_xticks(range(5), labels=labels_a, fontsize=7.7)
    ax_a.set_ylim(0, 4.25)
    ax_a.set_ylabel("|Realized 5% VaR Breach − 5.0%| (%)  [↓]")
    ax_a.set_title("A. Capacity Scaling: 5% VaR Error & (Basket CRPS)")
    ax_a.grid(axis="y", alpha=0.25, linestyle="--")


    # Panel B: Rolling Effective Number of Independent Crypto Bets N_eff(t)
    ev = np.array(hist["eigenvalues"], dtype=np.float64)
    static_neff = float((ev.sum() ** 2) / np.sum(ev**2))
    ax_b.plot(dts, neff_v, color="#1f78b4", linewidth=1.35, label="Rolling 21d Participation Ratio $N_{\\mathrm{eff}}(t)$")
    ax_b.fill_between(dts, 1.0, neff_v, color="#1f78b4", alpha=0.14)
    ax_b.axhline(static_neff, color="#d95f02", linestyle="--", linewidth=1.7, label=f"Full-Sample $N_{{\\mathrm{{eff}}}} = {static_neff:.2f}$ (vs. $N=10$)")
    ax_b.axhline(1.0, color="#444444", linestyle=":", linewidth=1.1, label="Single-Factor Limit ($N_{\\mathrm{eff}} = 1.0$)")
    ax_b.set_ylim(0.9, 4.3)
    ax_b.set_ylabel("Effective Independent Assets $N_{\\mathrm{eff}}$")
    ax_b.set_title("B. Cross-Sectional Breadth Collapse ($\\lambda_1 = 71.5\\%$)")
    ax_b.legend(loc="upper right", fontsize=7.6)
    ax_b.grid(alpha=0.25, linestyle="--")
    ax_b.xaxis.set_major_locator(mdates.MonthLocator(interval=8))
    ax_b.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
    ax_b.tick_params(axis="x", labelsize=8.3)

    # Panel C: Single BTC + 1D Flow vs. Multi-Asset + 2D Flow Decomposition
    m_btc_f = hist["full_3_4y"]["1b. Single-Asset BTC TSMOM + 1D RG-Flow"]
    m_2d_rg = hist["full_3_4y"]["4b. 10-Asset Combo + 2D RG-FFTFlow"]
    m_2d_10 = tenth["trading_6fold"]["1/10th Full 2D Spectral Flow"]["full_3_4y"]
    o_btc_f = hist["oos_2025_2026"]["1b. Single-Asset BTC TSMOM + 1D RG-Flow"]
    o_2d_rg = st2["portfolio_oos_3bps"]["5. Combo + 2D Asset x Time RG-FFTFlow"]

    xp = np.arange(4)
    v1 = [m_btc_f["net_sharpe"], m_btc_f["calmar"], abs(m_btc_f["max_dd_pct"]) / 25.0, o_btc_f["net_sharpe"]]
    v2 = [m_2d_rg["net_sharpe"], m_2d_rg["calmar"], abs(m_2d_rg["max_dd_pct"]) / 25.0, o_2d_rg["net_sharpe"]]
    v3 = [m_2d_10["net_sharpe"], m_2d_10["calmar"], abs(m_2d_10["max_dd_pct"]) / 25.0, tenth["trading_6fold"]["1/10th Full 2D Spectral Flow"]["oos_2025_2026"]["net_sharpe"]]
    ax_c.bar(xp - 0.24, v1, 0.23, color="#d55e00", edgecolor="black", lw=0.7, label="Single BTC + 1D RG-Flow")
    ax_c.bar(xp, v2, 0.23, color="#4b0082", edgecolor="black", lw=0.7, label="10-Asset + 2D RG-Flow (319k)")
    ax_c.bar(xp + 0.24, v3, 0.23, color="#2b8cbe", edgecolor="black", lw=0.7, label="10-Asset + 1/10th 2D Spec (29k)")
    ax_c.set_xticks(xp, labels=["3.4y Sharpe\n(↑)", "3.4y Calmar\n(2.7x ↑)", "3.4y |MaxDD|\n(/25 ↓)", "25–26 OOS\nSharpe (≈Tie)"], fontsize=7.8)
    ax_c.set_ylim(0, 1.38)
    ax_c.set_title("C. Single BTC+Flow vs. Multi-Asset 2D Flow")
    ax_c.legend(loc="upper left", fontsize=7.3)
    ax_c.grid(axis="y", alpha=0.25, linestyle="--")

    fig.tight_layout(pad=1.2)
    for d in (out_repo, out_guide):
        fig.savefig(d / "fig3_capacity_and_neff.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved fig3_capacity_and_neff.png (Static N_eff = {static_neff:.3f})")


if __name__ == "__main__":
    main()
