"""Publication-grade 300-DPI figure generator for the updated TSMOM vs. XSMOM & 2D RG-FFTFlow PDF."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9.5,
    "axes.titlesize": 10.8,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "legend.framealpha": 0.92,
    "legend.edgecolor": "#cccccc",
})

PALETTE = {
    "0a. Single-Asset BTC Buy & Hold": ("#9e9e9e", "--", 1.2, "BTC Buy & Hold"),
    "0b. Equal-Weight 10-Coin Buy & Hold": ("#6c757d", ":", 1.3, "10-Coin EW Buy & Hold"),
    "1a. Single-Asset BTC TSMOM": ("#e69f00", "--", 1.5, "BTC TSMOM (Fixed 1.0x)"),
    "1b. Single-Asset BTC TSMOM + 1D RG-Flow": ("#d55e00", "-", 2.2, "BTC TSMOM + 1D RG-Flow"),
    "2a. 10-Asset Independent-Slot TSMOM": ("#56b4e9", "--", 1.6, "10-Asset TSMOM (No Flow)"),
    "2b. 10-Asset TSMOM + 2D RG-FFTFlow": ("#0072b2", "-", 2.3, "10-Asset TSMOM + 2D RG-Flow"),
    "3. 10-Asset Beta-Neutral XSMOM": ("#009e73", "-.", 1.5, "10-Asset Residual XSMOM"),
    "4a. 10-Asset Combo + 1D BTC Flow Gate": ("#cc79a7", "--", 1.6, "10-Asset Combo + 1D BTC Gate"),
    "4b. 10-Asset Combo + 2D RG-FFTFlow": ("#4b0082", "-", 2.5, "10-Asset Combo + 2D RG-Flow"),
}


def format_date_axis(ax: plt.Axes, interval_months: int = 6) -> None:
    ax.xaxis.set_major_locator(mdates.MonthLocator(interval=interval_months))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
    ax.tick_params(axis="x", labelsize=8.5)


def render_fig1_historic(ts: pd.DatetimeIndex, start_wf: int, npz: dict, meta: dict, out_path: Path) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(15.0, 8.8), gridspec_kw={"width_ratios": [1.35, 1.0]})
    ax_eq, ax_rf = axes[0, 0], axes[0, 1]
    ax_dd, ax_hm = axes[1, 0], axes[1, 1]

    plot_keys = [
        "0b. Equal-Weight 10-Coin Buy & Hold",
        "1a. Single-Asset BTC TSMOM",
        "1b. Single-Asset BTC TSMOM + 1D RG-Flow",
        "2a. 10-Asset Independent-Slot TSMOM",
        "2b. 10-Asset TSMOM + 2D RG-FFTFlow",
        "4b. 10-Asset Combo + 2D RG-FFTFlow",
    ]

    # Panel A: 3.4-Year Cumulative Net Return
    ax_eq.axvspan(ts[start_wf], ts[-1], color="#eef4fa", alpha=0.65, label="Expanding Walk-Forward OOS (2024–2026)")
    ax_eq.axhline(0.0, color="#888888", linewidth=0.8)
    for k in plot_keys:
        c, ls, lw, lbl = PALETTE[k]
        eq = npz[f"eq__{k}"]
        m = meta["full_3_4y"][k]
        ax_eq.plot(ts, (eq - 1.0) * 100.0, color=c, linestyle=ls, linewidth=lw, label=f"{lbl} ({m['net_cum_pct']:+.1f}%)")
    ax_eq.set_title("A. Full 3.4-Year Cumulative Net Return (2023-06 → 2026-11, 3 bps/leg)")
    ax_eq.set_ylabel("Cumulative Net Return (%)")
    ax_eq.set_ylim(-22, 135)
    ax_eq.annotate(
        "10-Coin B&H peaks >+300% (2024–25)\nthen crashes -76.1% → ends +36.2%",
        xy=(ts[int(len(ts) * 0.53)], 132), xytext=(ts[int(len(ts) * 0.58)], 96),
        fontsize=7.4, color="#333333", fontstyle="italic",
        bbox={"boxstyle": "round,pad=0.25", "fc": "white", "ec": "#cccccc", "alpha": 0.93},
        arrowprops={"arrowstyle": "->", "color": "#555555", "lw": 0.9},
    )
    ax_eq.grid(alpha=0.25, linestyle="--")
    ax_eq.legend(loc="upper left", fontsize=7.6, ncol=2)
    format_date_axis(ax_eq, interval_months=6)

    # Panel B: 3.4-Year Underwater Drawdown
    ax_dd.axvspan(ts[start_wf], ts[-1], color="#eef4fa", alpha=0.65)
    ax_dd.axhline(-15.0, color="#2ca02c", linestyle=":", linewidth=1.0, alpha=0.8)
    ax_dd.axhline(-30.0, color="#d62728", linestyle=":", linewidth=1.0, alpha=0.8)
    for k in plot_keys:
        c, ls, lw, _ = PALETTE[k]
        dd = npz[f"dd__{k}"]
        ax_dd.plot(ts, dd, color=c, linestyle=ls, linewidth=lw * 0.9)
    ax_dd.fill_between(ts, npz["dd__4b. 10-Asset Combo + 2D RG-FFTFlow"], 0, color="#4b0082", alpha=0.10)
    ax_dd.set_title("B. Underwater Drawdown Profile (%) — Institutional Tail Compression")
    ax_dd.set_ylabel("Drawdown from Peak (%)")
    ax_dd.set_ylim(-82, 3)
    ax_dd.grid(alpha=0.25, linestyle="--")
    format_date_axis(ax_dd, interval_months=6)

    # Panel C: Risk-Return Frontier (|MaxDD| vs. CAGR)
    frontier_keys = [
        ("0b. Equal-Weight 10-Coin Buy & Hold", (-108, -6)),
        ("1a. Single-Asset BTC TSMOM", (7, -10)),
        ("1b. Single-Asset BTC TSMOM + 1D RG-Flow", (7, 4)),
        ("2a. 10-Asset Independent-Slot TSMOM", (8, 2)),
        ("2b. 10-Asset TSMOM + 2D RG-FFTFlow", (8, -14)),
        ("3. 10-Asset Beta-Neutral XSMOM", (7, -3)),
        ("4b. 10-Asset Combo + 2D RG-FFTFlow", (7, 4)),
    ]
    for k, offset in frontier_keys:
        c, _, _, lbl = PALETTE[k]
        m = meta["full_3_4y"][k]
        x_dd = abs(m["max_dd_pct"])
        y_cg = m["cagr_pct"]
        sz = max(m["net_sharpe"], 0.15) * 190.0
        ax_rf.scatter(x_dd, y_cg, s=sz, color=c, alpha=0.88, edgecolors="black", linewidths=0.9, zorder=4)
        ax_rf.annotate(
            f"{lbl}\n(SR {m['net_sharpe']:.2f}, Cal {m['calmar']:.2f})",
            (x_dd, y_cg), xytext=offset, textcoords="offset points", fontsize=7.4,
        )
    for k_src, k_dst in [
        ("1a. Single-Asset BTC TSMOM", "1b. Single-Asset BTC TSMOM + 1D RG-Flow"),
        ("2a. 10-Asset Independent-Slot TSMOM", "2b. 10-Asset TSMOM + 2D RG-FFTFlow"),
    ]:
        ms, md = meta["full_3_4y"][k_src], meta["full_3_4y"][k_dst]
        ax_rf.annotate(
            "", xy=(abs(md["max_dd_pct"]), md["cagr_pct"]),
            xytext=(abs(ms["max_dd_pct"]), ms["cagr_pct"]),
            arrowprops={"arrowstyle": "->", "color": "#444444", "lw": 1.3, "ls": "--"},
        )
    ax_rf.set_title("C. 3.4-Year Risk–Return Frontier (Bubble Size = Net Sharpe)")
    ax_rf.set_xlabel("Maximum Drawdown Magnitude |MaxDD| (%)  [Lower is Safer ←]")
    ax_rf.set_ylabel("Annualized Net CAGR (%)")
    ax_rf.set_xlim(8, 84)
    ax_rf.grid(alpha=0.25, linestyle="--")

    # Panel D: Calendar-Year Net Return Heatmap
    hm_keys = [
        "0b. Equal-Weight 10-Coin Buy & Hold",
        "1a. Single-Asset BTC TSMOM",
        "1b. Single-Asset BTC TSMOM + 1D RG-Flow",
        "2a. 10-Asset Independent-Slot TSMOM",
        "2b. 10-Asset TSMOM + 2D RG-FFTFlow",
        "3. 10-Asset Beta-Neutral XSMOM",
        "4b. 10-Asset Combo + 2D RG-FFTFlow",
    ]
    cols = ["2023", "2024", "2025", "2026"]
    mat = np.array([[meta["calendar_years"][yr][k] for yr in cols] for k in hm_keys])
    im = ax_hm.imshow(np.clip(mat, -45, 55), cmap="RdYlGn", aspect="auto", vmin=-45, vmax=55)
    ax_hm.set_xticks(range(len(cols)), labels=cols, fontsize=9)
    ax_hm.set_yticks(range(len(hm_keys)), labels=[PALETTE[k][3] for k in hm_keys], fontsize=8.0)
    for r in range(len(hm_keys)):
        for c_i in range(len(cols)):
            val = mat[r, c_i]
            txt_c = "white" if abs(val) > 34 else "#111111"
            ax_hm.text(c_i, r, f"{val:+.1f}%", ha="center", va="center", fontsize=8.2, fontweight="bold", color=txt_c)
    ax_hm.set_title("D. Calendar-Year Net Return Breakdown (%)")
    fig.colorbar(im, ax=ax_hm, fraction=0.035, pad=0.02, label="Net Return (%)")

    fig.tight_layout(pad=1.3)
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def render_fig2_2d_diagnostics(
    ts: pd.DatetimeIndex, start_50: int, npz: dict, meta: dict, stage2: dict, out_path: Path
) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(15.4, 4.9), gridspec_kw={"width_ratios": [1.08, 0.95, 1.25]})
    ax_lat, ax_cal, ax_oos = axes

    # Panel A: 2D (Asset Eigenmode x Fourier Frequency) RG Energy Lattice
    spec_grid = np.log10(np.maximum(npz["spec_var_grid"], 1e-4))
    im = ax_lat.imshow(spec_grid, cmap="magma", aspect="auto")
    freq_lbls = ["DC", "Re1", "Im1", "Re2", "Im2", "Re3", "Im3", "Re4", "Im4", "Re5", "Im5", "Nyq"]
    ax_lat.set_xticks(range(12), labels=freq_lbls, rotation=40, ha="right", fontsize=7.8)
    ev = npz["eigenvalues"]
    ev_pct = ev / ev.sum() * 100.0
    ax_lat.set_yticks(range(10), labels=[f"m={i+1} ({ev_pct[i]:.1f}%)" for i in range(10)], fontsize=8.0)
    ax_lat.add_patch(patches.Rectangle((-0.48, -0.48), 4.96, 2.96, fill=False, edgecolor="#00ffcc", lw=2.2))
    ax_lat.add_patch(patches.Rectangle((-0.48, 2.52), 4.96, 6.96, fill=False, edgecolor="#ffd700", lw=1.9, ls="--"))
    ax_lat.axvline(4.5, color="white", linestyle=":", linewidth=1.6)
    ax_lat.text(2.0, 0.9, "Tier 1: Macro IR\n(15D Core)", color="#00ffcc", ha="center", va="center", fontsize=8.3, fontweight="bold")
    ax_lat.text(2.0, 6.2, "Tier 2: Idio IR\n(35D Spreads)", color="#ffd700", ha="center", va="center", fontsize=8.1, fontweight="bold")
    ax_lat.text(8.0, 4.5, "Tier 3: Joint UV\n(70D Cascade)", color="white", ha="center", va="center", fontsize=8.3, fontweight="bold")
    ax_lat.set_title("A. 2D (Asset Mode × Frequency) Log-Power & RG Tiers")
    ax_lat.set_xlabel("Temporal RealFFT Mode (Low → High Freq)")
    ax_lat.set_ylabel("Asset Eigenmode (Variance Share)")
    fig.colorbar(im, ax=ax_lat, fraction=0.04, pad=0.02, label="log10(Spectral Power)")

    # Panel B: 120D Multi-Asset 5% VaR Calibration & Dispersion CRPS
    p_dict = stage2["probabilistic_120d_oos"]
    m_names = ["1D Pooled\nRG-Flow\n(Indep.)", "2D Factor\nRealNVP\n(No FFT/RG)", "2D Asset×Time\nRG-FFTFlow\n(Ours)"]
    m_keys = [
        "1. Pooled 1D Per-Asset RG-FFTFlow",
        "2. 2D Factor Time-Domain RealNVP (No FFT/RG)",
        "3. 2D Asset x Time RG-FFTFlow (Ours)",
    ]
    var_vals = [p_dict[k]["basket_var05_breach_pct"] for k in m_keys]
    bar_cols = ["#d95f02", "#7570b3", "#1b9e77"]
    bars = ax_cal.bar(range(3), var_vals, color=bar_cols, width=0.54, alpha=0.9, edgecolor="black", linewidth=0.8)
    ax_cal.axhline(5.0, color="#111111", linestyle="--", linewidth=1.5, label="Exact Nominal Target (5.00%)")
    for idx, b in enumerate(bars):
        disp_v = p_dict[m_keys[idx]]["disp_24h_crps_bps"]
        ax_cal.text(
            b.get_x() + b.get_width() / 2.0, b.get_height() + 0.6,
            f"{var_vals[idx]:.2f}%\n(Disp {disp_v:.0f}bp)", ha="center", va="bottom", fontsize=8.0, fontweight="bold",
        )
    ax_cal.set_xticks(range(3), labels=m_names, fontsize=8.3)
    ax_cal.set_ylim(0, 29.5)
    ax_cal.set_ylabel("Realized 24h Basket 5% VaR Breach Rate (%)")
    ax_cal.set_title("B. 10-Asset Tail Calibration & Dispersion Error")
    ax_cal.legend(loc="upper right", fontsize=8.0)
    ax_cal.grid(axis="y", alpha=0.25, linestyle="--")

    # Panel C: Strict 1.71-Year OOS Walk-Forward Zoom (2025-03 -> 2026-11)
    ts_oos = ts[start_50:]
    oos_keys = [
        "0a. Single-Asset BTC Buy & Hold",
        "1a. Single-Asset BTC TSMOM",
        "1b. Single-Asset BTC TSMOM + 1D RG-Flow",
        "2b. 10-Asset TSMOM + 2D RG-FFTFlow",
        "4b. 10-Asset Combo + 2D RG-FFTFlow",
    ]
    ax_oos.axhline(0.0, color="#888888", linewidth=0.8)
    for k in oos_keys:
        c, ls, lw, lbl = PALETTE[k]
        eq_sub = npz[f"eq__{k}"][start_50:] / npz[f"eq__{k}"][start_50]
        m = meta["oos_2025_2026"][k]
        ax_oos.plot(
            ts_oos, (eq_sub - 1.0) * 100.0, color=c, linestyle=ls, linewidth=lw,
            label=f"{lbl} ({m['net_cum_pct']:+.1f}%, SR {m['net_sharpe']:.2f})",
        )
    ax_oos.set_title("C. Strict OOS Walk-Forward (2025-03 → 2026-11, 3 bps/leg)")
    ax_oos.set_ylabel("OOS Net Cumulative Return (%)")
    ax_oos.legend(loc="upper left", fontsize=7.6)
    ax_oos.grid(alpha=0.25, linestyle="--")
    format_date_axis(ax_oos, interval_months=4)

    fig.tight_layout(pad=1.3)
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def render_fig0_single_btc(ts: pd.DatetimeIndex, start_wf: int, npz: dict, meta: dict, out_path: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(15.2, 4.4), gridspec_kw={"width_ratios": [1.22, 1.18, 0.85]})
    ax_e, ax_d, ax_b = axes
    btc_keys = [
        "0a. Single-Asset BTC Buy & Hold",
        "1a. Single-Asset BTC TSMOM",
        "1b. Single-Asset BTC TSMOM + 1D RG-Flow",
    ]
    ax_e.axvspan(ts[start_wf], ts[-1], color="#eef4fa", alpha=0.65, label="Walk-Forward OOS (2024–2026)")
    ax_d.axvspan(ts[start_wf], ts[-1], color="#eef4fa", alpha=0.65)
    for k in btc_keys:
        c, ls, lw, lbl = PALETTE[k]
        m = meta["full_3_4y"][k]
        ax_e.plot(ts, (npz[f"eq__{k}"] - 1.0) * 100.0, color=c, ls=ls, lw=lw, label=f"{lbl} ({m['net_cum_pct']:+.1f}%)")
        ax_d.plot(ts, npz[f"dd__{k}"], color=c, ls=ls, lw=lw)
    ax_d.fill_between(ts, npz["dd__1b. Single-Asset BTC TSMOM + 1D RG-Flow"], 0, color="#d55e00", alpha=0.12)
    ax_e.set_title("A. Single-Asset BTC Cumulative Return (2023–2026)")
    ax_e.set_ylabel("Net Cumulative Return (%)")
    ax_e.legend(loc="upper left", fontsize=7.7)
    ax_e.grid(alpha=0.25, linestyle="--")
    format_date_axis(ax_e, interval_months=8)
    ax_d.set_title("B. Single-Asset BTC Underwater Drawdown (%)")
    ax_d.set_ylabel("Drawdown (%)")
    ax_d.grid(alpha=0.25, linestyle="--")
    format_date_axis(ax_d, interval_months=8)

    m_ts = meta["full_3_4y"]["1a. Single-Asset BTC TSMOM"]
    m_fl = meta["full_3_4y"]["1b. Single-Asset BTC TSMOM + 1D RG-Flow"]
    x_pos = np.arange(3)
    v_ts = [m_ts["net_sharpe"], m_ts["calmar"], abs(m_ts["max_dd_pct"]) / 30.0]
    v_fl = [m_fl["net_sharpe"], m_fl["calmar"], abs(m_fl["max_dd_pct"]) / 30.0]
    b1 = ax_b.bar(x_pos - 0.17, v_ts, 0.32, color="#e69f00", edgecolor="black", lw=0.7, label="BTC TSMOM (1.0x)")
    b2 = ax_b.bar(x_pos + 0.17, v_fl, 0.32, color="#d55e00", edgecolor="black", lw=0.7, label="BTC + 1D RG-Flow")
    lbls_ts = [f"{m_ts['net_sharpe']:.2f}", f"{m_ts['calmar']:.2f}", f"{m_ts['max_dd_pct']:.1f}%"]
    lbls_fl = [f"{m_fl['net_sharpe']:.2f}", f"{m_fl['calmar']:.2f}", f"{m_fl['max_dd_pct']:.1f}%"]
    for bars, txts in ((b1, lbls_ts), (b2, lbls_fl)):
        for b, t_s in zip(bars, txts):
            ax_b.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.03, t_s, ha="center", fontsize=7.8, fontweight="bold")
    ax_b.set_xticks(x_pos, labels=["Net Sharpe\n(Higher ↑)", "Calmar Ratio\n(Higher ↑)", "|MaxDD|\n(Scaled /30 ↓)"], fontsize=8.2)
    ax_b.set_ylim(0, 1.48)
    ax_b.set_title("C. 3.4y BTC Flow Sizing Gain")
    ax_b.legend(loc="upper left", fontsize=7.8)
    ax_b.grid(axis="y", alpha=0.25, linestyle="--")
    fig.tight_layout(pad=1.2)
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    repo_root = Path(__file__).resolve().parent.parent
    out_repo = repo_root / "outputs"
    out_guide = repo_root.parent / "quant_lab" / "outputs"
    out_guide.mkdir(parents=True, exist_ok=True)

    meta = json.loads((out_repo / "historic_full_benchmark.json").read_text())
    stage2 = json.loads((out_repo / "stage2_asset_time_results.json").read_text())
    npz = dict(np.load(out_repo / "historic_full_benchmark.npz"))
    raw_ts = npz["ts_epoch_s"]
    epoch_s = raw_ts * 1000 if int(raw_ts[0]) < 10**8 else raw_ts
    ts = pd.to_datetime(epoch_s, unit="s", utc=True).tz_localize(None)

    for target_dir in (out_repo, out_guide):
        render_fig0_single_btc(ts, int(npz["start_wf"][0]), npz, meta, target_dir / "fig0_single_btc_flow.png")
        render_fig1_historic(ts, int(npz["start_wf"][0]), npz, meta, target_dir / "fig1_single_vs_multi_historic.png")
        render_fig2_2d_diagnostics(ts, int(npz["start_50"][0]), npz, meta, stage2, target_dir / "fig2_asset_time_2d_architecture.png")
    print(f"Rendered 300-DPI figures to {out_guide}")


if __name__ == "__main__":
    main()
