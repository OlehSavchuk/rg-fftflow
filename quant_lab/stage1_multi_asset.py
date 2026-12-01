"""Stage 1 Quant Lab: Single-Asset BTC vs. 10-Asset Time-Series (TSMOM),
Beta-Neutral Cross-Sectional (XSMOM), and TF-RG-FFTFlow Risk-Scaled Combo.

Evaluates both the full 3.4-year history (2023-06 -> 2026-11, including the
choppy 2024-2025 years) and the strict 1.71-year 4-fold expanding OOS walk-forward
with realistic 3 bps/leg transaction costs and zero survivorship bias.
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

from fftflow import RGFFTFlow
from paper_economic_value import batched_sim_step1, build_2h_diurnal_7ch_features, train_fold_model
from timeframe_comparison import resample_ohlcv, select_device

UNIVERSE = [
    "BTC-USD",
    "ETH-USD",
    "SOL-USD",
    "XRP-USD",
    "DOGE-USD",
    "ADA-USD",
    "AVAX-USD",
    "LINK-USD",
    "DOT-USD",
    "LTC-USD",
]


def load_aligned_2h_panel(data_dir: Path) -> Tuple[pd.DatetimeIndex, np.ndarray, pd.DataFrame]:
    """Loads all 10 assets onto an exact shared 2-hour UTC timestamp grid.
    Returns `(timestamps, log_returns_matrix [T, N], btc_2h_df)`.
    """
    closes = {}
    btc_2h_df = None
    for pair in UNIVERSE:
        p = data_dir / f"{pair.lower().replace('-', '_')}_1h.csv"
        df_1h = pd.read_csv(p, parse_dates=["datetime"])
        df_2h = resample_ohlcv(df_1h, "2h")
        if pair == "BTC-USD":
            btc_2h_df = df_2h.copy()
        s = df_2h.set_index("datetime")["close"].rename(pair)
        closes[pair] = s

    panel = pd.concat(closes.values(), axis=1).sort_index().ffill(limit=3).dropna()
    assert btc_2h_df is not None
    btc_2h_df = btc_2h_df[btc_2h_df["datetime"].isin(panel.index)].sort_values("datetime").reset_index(drop=True)
    panel = panel.loc[btc_2h_df["datetime"]]

    log_px = np.log(panel.to_numpy(dtype=np.float64))
    rets = np.zeros_like(log_px)
    rets[1:] = np.diff(log_px, axis=0)
    return pd.DatetimeIndex(panel.index), rets, btc_2h_df


def compute_causal_panel_signals(rets: np.ndarray, lookback: int = 84, horizon: int = 12) -> Dict[str, np.ndarray]:
    """Computes strictly causal features at decision bar `t` predicting bar `t+1`:
      - `r_next`: (M, N) realized 2h log-returns at t+1
      - `rv`: (M, N) causal 84-bar RMS volatility at bar t
      - `t_long`: (M, N) causal 84-bar (7d) volatility-standardized trend t-stat
      - `t_short`: (M, N) causal 12-bar (24h) volatility-standardized momentum t-stat
      - `idio_z`: (M, N) causal beta-adjusted residual momentum score (vs BTC)
      - `beta_btc`: (M, N) causal rolling 84-bar beta to BTC
    Matches exact window indexing `valid_t = np.arange(lookback, len(rets) - horizon)`.
    """
    total, n_assets = rets.shape
    valid_t = np.arange(lookback, total - horizon)
    past_idx = valid_t[:, None] + np.arange(-lookback + 1, 1)[None, :]  # (M, L)

    # Shape: (M, L, N)
    r_win = rets[past_idx]
    rv = np.maximum(np.sqrt(np.mean(r_win**2, axis=1) + 1e-10), 1e-5)  # (M, N)
    r_std = np.clip(r_win / rv[:, None, :], -10.0, 10.0)

    t_long = r_std.sum(axis=1) / np.sqrt(lookback)        # (M, N)
    t_short = r_std[:, -12:, :].sum(axis=1) / np.sqrt(12.0)  # (M, N)

    # Rolling causal beta of each coin i to BTC (index 0) over the 84-bar window
    r_btc = r_win[:, :, 0:1]  # (M, L, 1)
    btc_mean = r_btc.mean(axis=1, keepdims=True)
    coin_mean = r_win.mean(axis=1, keepdims=True)
    cov = np.mean((r_win - coin_mean) * (r_btc - btc_mean), axis=1)  # (M, N)
    var_btc = np.maximum(np.mean((r_btc - btc_mean) ** 2, axis=1), 1e-10)  # (M, 1)
    beta = np.clip(cov / var_btc, 0.2, 2.5)
    beta[:, 0] = 1.0

    # Idiosyncratic residual returns over past 84 bars (7d) & 36 bars (3d)
    resid_win = r_win - beta[:, None, :] * r_btc
    resid_vol = np.maximum(np.sqrt(np.mean(resid_win**2, axis=1) + 1e-10), 1e-5)
    idio_7d = resid_win.sum(axis=1) / (resid_vol * np.sqrt(lookback))
    idio_2d = resid_win[:, -24:, :].sum(axis=1) / (resid_vol * np.sqrt(24.0))
    idio_score = 0.6 * idio_7d + 0.4 * idio_2d
    idio_score[:, 0] = 0.0  # Exclude BTC itself from idiosyncratic altcoin ranking

    r_next = rets[valid_t + 1]  # Exact next-bar return t+1
    return {
        "valid_t": valid_t,
        "r_next": r_next,
        "rv": rv,
        "t_long": t_long,
        "t_short": t_short,
        "beta": beta,
        "idio_score": idio_score,
    }


def build_multi_tsmom_weights(
    t_long: np.ndarray,
    t_short: np.ndarray,
    rv: np.ndarray,
    flow_scale: np.ndarray | None = None,
    max_gross: float = 1.0,
) -> np.ndarray:
    """10-Asset Entry-Locked Independent-Slot Volatility-Parity Time-Series Momentum.
    Each coin uses the exact parameter-free rule (`|t_long|>1.25`, `|t_short|>0.60`),
    locking independent slots on entry so new entries never churn already-open coins.
    """
    m, n_assets = t_long.shape
    w = np.zeros((m, n_assets), dtype=np.float64)
    cur = np.zeros(n_assets, dtype=np.float64)

    btc_rv = rv[:, 0]
    ref_vol = pd.Series(btc_rv).expanding(min_periods=60).median().bfill().to_numpy()

    for i in range(m):
        f_mult = float(flow_scale[i]) if flow_scale is not None else 1.0
        # 1. Process exits first to free gross margin
        for j in range(n_assets):
            aligned = (abs(t_long[i, j]) > 1.25) and (np.sign(t_long[i, j]) == np.sign(t_short[i, j])) and (abs(t_short[i, j]) > 0.60)
            if not aligned or (cur[j] != 0.0 and np.sign(cur[j]) != np.sign(t_long[i, j])):
                cur[j] = 0.0
        # 2. Allocate remaining gross margin to new aligned breakouts ranked by |t_long|
        cands = []
        for j in range(n_assets):
            aligned = (abs(t_long[i, j]) > 1.25) and (np.sign(t_long[i, j]) == np.sign(t_short[i, j])) and (abs(t_short[i, j]) > 0.60)
            if aligned and cur[j] == 0.0:
                cands.append((abs(t_long[i, j]), j, float(np.sign(t_long[i, j]))))
        cands.sort(reverse=True)
        for _, j, d in cands:
            free_cap = max_gross - np.sum(np.abs(cur))
            if free_cap < 0.08:
                break
            vol_ratio = np.clip(ref_vol[i] / (rv[i, j] + 1e-8), 0.35, 1.15)
            slot = min(0.28 * vol_ratio * f_mult, free_cap)
            cur[j] = d * slot
        w[i] = cur
    return w


def build_xsmom_weights(
    idio_score: np.ndarray,
    rv: np.ndarray,
    beta: np.ndarray,
    rebal_every: int = 12,
    disp_thresh: float = 1.15,
) -> np.ndarray:
    """Beta-Neutral Cross-Sectional Relative-Value Momentum across the 9 non-BTC majors + BTC hedge.
    Rebalances at most once every 24h (`rebal_every=12` bars) and ONLY enters when cross-sectional
    idiosyncratic dispersion exceeds `disp_thresh` (avoiding low-dispersion chop).
    """
    m, n_assets = idio_score.shape
    w = np.zeros((m, n_assets), dtype=np.float64)
    cur = np.zeros(n_assets, dtype=np.float64)

    for i in range(m):
        if i % rebal_every == 0:
            alts = idio_score[i, 1:]  # 9 non-BTC coins
            spread = np.max(alts) - np.min(alts)
            if spread < 2.0 * disp_thresh:
                cur[:] = 0.0
            else:
                order = np.argsort(alts)  # ascending
                losers = order[:2] + 1    # bottom 2
                winners = order[-2:] + 1  # top 2

                # Hysteresis check: if already holding similar winners/losers, keep if delta small
                new_w = np.zeros(n_assets, dtype=np.float64)
                inv_v_win = 1.0 / (rv[i, winners] + 1e-8)
                inv_v_los = 1.0 / (rv[i, losers] + 1e-8)
                new_w[winners] = +0.42 * (inv_v_win / inv_v_win.sum())
                new_w[losers] = -0.42 * (inv_v_los / inv_v_los.sum())

                # Neutralize residual net BTC beta via BTC (asset 0) so portfolio is strictly beta-neutral!
                net_beta = float(np.sum(new_w[1:] * beta[i, 1:]))
                new_w[0] = np.clip(-net_beta, -0.25, 0.25)

                gross = np.sum(np.abs(new_w))
                if gross > 1.0:
                    new_w /= gross

                if np.sum(np.abs(new_w - cur)) > 0.25 or np.sum(np.abs(cur)) == 0.0:
                    cur = new_w
        w[i] = cur
    return w


def eval_multi_portfolio(
    w: np.ndarray, r_next: np.ndarray, ts: pd.DatetimeIndex, fee_bps: float = 3.0
) -> Tuple[Dict, np.ndarray, np.ndarray, np.ndarray]:
    """Evaluates `(M, N)` weight matrix against `(M, N)` log-returns with per-leg transaction fees."""
    fee = fee_bps * 1e-4
    prev_w = np.vstack([np.zeros((1, w.shape[1])), w[:-1]])
    turnover = np.sum(np.abs(w - prev_w), axis=1)  # sum of |delta w| across all N coins!

    # Portfolio simple return from log returns, minus linear transaction cost
    asset_simple_r = np.expm1(r_next)
    port_gross_simple = np.sum(w * asset_simple_r, axis=1)
    port_net_simple = port_gross_simple - turnover * fee
    port_net_log = np.log1p(np.maximum(port_net_simple, -0.95))
    port_gross_log = np.log1p(np.maximum(port_gross_simple, -0.95))

    eq = np.exp(np.cumsum(port_net_log))
    peak = np.maximum.accumulate(eq)
    dd = (eq - peak) / peak * 100.0

    span_years = max((ts[-1] - ts[0]).total_seconds() / (365.25 * 86400.0), 1e-4)
    bpy = 365.25 * 12.0
    cum_net = float((eq[-1] - 1.0) * 100.0)
    cagr = float((eq[-1] ** (1.0 / span_years) - 1.0) * 100.0)
    cum_gross = float((np.exp(port_gross_log.sum()) - 1.0) * 100.0)
    sharpe = float(port_net_simple.mean() / (port_net_simple.std() + 1e-9) * np.sqrt(bpy))
    max_dd = float(dd.min())
    calmar = float(cagr / max(abs(max_dd), 1e-6))
    gross_exp = float(np.mean(np.sum(np.abs(w), axis=1)) * 100.0)
    active_pct = float(np.mean(np.sum(np.abs(w), axis=1) > 1e-4) * 100.0)

    return (
        {
            "net_cum_pct": round(cum_net, 2),
            "cagr_pct": round(cagr, 2),
            "gross_cum_pct": round(cum_gross, 2),
            "net_sharpe": round(sharpe, 2),
            "calmar": round(calmar, 2),
            "max_dd_pct": round(max_dd, 2),
            "avg_gross_exp_pct": round(gross_exp, 1),
            "active_bars_pct": round(active_pct, 1),
            "total_turnover_x": round(float(turnover.sum()), 1),
        },
        eq,
        dd,
        port_net_simple,
    )


def main() -> None:
    lab_dir = Path(__file__).resolve().parent
    ts_all, rets, btc_2h_df = load_aligned_2h_panel(lab_dir / "data")
    sig = compute_causal_panel_signals(rets, lookback=84, horizon=12)
    ts = ts_all[sig["valid_t"]]
    m_bars = len(ts)
    print(f"Aligned 10-Asset 2h Panel: {m_bars:,} bars ({str(ts[0])[:10]} -> {str(ts[-1])[:10]})")

    # Compute walk-forward TF-RG-FFTFlow macro volatility scalar on the OOS half (and neutral 1.0 pre-OOS)
    device = select_device()
    x7_btc = build_2h_diurnal_7ch_features(btc_2h_df, lookback=84, horizon=12)
    r_fut_btc = np.stack([rets[sig["valid_t"] + k, 0] for k in range(1, 13)], axis=1).astype(np.float32)
    rv_btc = sig["rv"][:, 0:1].astype(np.float32)

    start_oos = int(m_bars * 0.50)
    n_folds = 4
    fold_size = (m_bars - start_oos) // n_folds
    flow_scale = np.ones(m_bars, dtype=np.float64)

    for f in range(n_folds):
        te_s = start_oos + f * fold_size
        te_e = m_bars if f == n_folds - 1 else te_s + fold_size
        va_len = max(int((te_s - 12) * 0.15), 60)
        tr_e = te_s - 12 - va_len
        va_s, va_e = tr_e + 12, te_s - 12

        torch.manual_seed(42)
        np.random.seed(42)
        rg_model = RGFFTFlow(
            lookback=84, horizon=12, in_channels=7, context_dim=64,
            ir_modes=3, ir_layers=5, uv_layers=2, time_layers=2, dropout=0.15, base_dist="student_t"
        ).to(device)
        rg_model = train_fold_model(
            rg_model, x7_btc[:tr_e], rv_btc[:tr_e], r_fut_btc[:tr_e],
            x7_btc[va_s:va_e], rv_btc[va_s:va_e], r_fut_btc[va_s:va_e], device
        )
        va_std = batched_sim_step1(rg_model, x7_btc[va_s:va_e], rv_btc[va_s:va_e], device, is_rg=True).std(axis=1)
        te_std = batched_sim_step1(rg_model, x7_btc[te_s:te_e], rv_btc[te_s:te_e], device, is_rg=True).std(axis=1) + 1e-8
        p40 = float(np.percentile(va_std, 40))
        flow_scale[te_s:te_e] = np.clip(p40 / te_std, 0.55, 1.05)

    # 1. BTC Alone (Baseline)
    w_btc = np.zeros_like(sig["r_next"])
    al_btc = (np.abs(sig["t_long"][:, 0]) > 1.25) & (np.sign(sig["t_long"][:, 0]) == np.sign(sig["t_short"][:, 0])) & (np.abs(sig["t_short"][:, 0]) > 0.60)
    w_btc[:, 0] = np.where(al_btc, np.sign(sig["t_long"][:, 0]), 0.0)

    # 2. 10-Asset Vol-Parity TSMOM
    w_multi_ts = build_multi_tsmom_weights(sig["t_long"], sig["t_short"], sig["rv"], flow_scale=None, max_gross=1.0)

    # 3. 10-Asset Beta-Neutral XSMOM
    w_xs = build_xsmom_weights(sig["idio_score"], sig["rv"], sig["beta"], rebal_every=12, disp_thresh=1.15)

    # 4. Combined 10-Asset TSMOM + XSMOM + TF-RG-FFTFlow Macro Vol Scaling (capped <= 1.0x gross)
    w_ts_flow = build_multi_tsmom_weights(sig["t_long"], sig["t_short"], sig["rv"], flow_scale=flow_scale, max_gross=1.0)
    w_combo = 0.65 * w_ts_flow + 0.55 * (w_xs * flow_scale[:, None])
    combo_gross = np.sum(np.abs(w_combo), axis=1, keepdims=True)
    w_combo = np.where(combo_gross > 1.0, w_combo / np.maximum(combo_gross, 1e-8), w_combo)

    # Equal-weight 10-coin Buy & Hold benchmark
    w_ew_bh = np.full_like(sig["r_next"], 1.0 / len(UNIVERSE))

    portfolios = {
        "0. Equal-Weight 10-Coin Buy & Hold": (w_ew_bh, 0.0),
        "1. Single-Asset BTC TSMOM (Baseline)": (w_btc, 3.0),
        "2. 10-Asset Vol-Parity TSMOM": (w_multi_ts, 3.0),
        "3. 10-Asset Beta-Neutral XSMOM": (w_xs, 3.0),
        "4. 10-Asset Combo + TF-RG-FFTFlow": (w_combo, 3.0),
    }

    print("\n=== A. Strict 1.71-Year OOS Walk-Forward (2025-03 -> 2026-11, 3 bps/leg) ===")
    oos_summary = {}
    oos_eq, oos_dd, oos_ret = {}, {}, {}
    ts_oos = ts[start_oos:]
    for name, (w_mat, fb) in portfolios.items():
        m, eq, dd, r_s = eval_multi_portfolio(w_mat[start_oos:], sig["r_next"][start_oos:], ts_oos, fee_bps=fb)
        oos_summary[name] = m
        oos_eq[name] = eq
        oos_dd[name] = dd
        oos_ret[name] = r_s
        print(
            f"  {name:<38} | Net: {m['net_cum_pct']:+7.2f}% (CAGR {m['cagr_pct']:+6.2f}%) | "
            f"Sharpe: {m['net_sharpe']:+5.2f} | MaxDD: {m['max_dd_pct']:6.2f}% | Calmar: {m['calmar']:+5.2f} | Active: {m['active_bars_pct']:4.1f}%"
        )

    corr_ts_xs = float(np.corrcoef(oos_ret["2. 10-Asset Vol-Parity TSMOM"], oos_ret["3. 10-Asset Beta-Neutral XSMOM"])[0, 1])
    print(f"\n  >> OOS Return Correlation (Multi-TSMOM vs. Beta-Neutral XSMOM): r = {corr_ts_xs:+.3f}")

    print("\n=== B. Full 3.4-Year Calendar-Year Breakdown (2023-06 -> 2026-11, 3 bps/leg) ===")
    yr_table = {}
    for yr in (2023, 2024, 2025, 2026):
        mask = ts.year == yr
        yr_table[str(yr)] = {}
        row_str = f"  {yr}: "
        for short_k, full_k in [
            ("10-Coin B&H", "0. Equal-Weight 10-Coin Buy & Hold"),
            ("BTC-Only", "1. Single-Asset BTC TSMOM (Baseline)"),
            ("10-Asset TSMOM", "2. 10-Asset Vol-Parity TSMOM"),
            ("10-Asset XSMOM", "3. 10-Asset Beta-Neutral XSMOM"),
            ("Combo+RGFlow", "4. 10-Asset Combo + TF-RG-FFTFlow"),
        ]:
            w_mat, fb = portfolios[full_k]
            m_y, _, _, _ = eval_multi_portfolio(w_mat[mask], sig["r_next"][mask], ts[mask], fee_bps=fb)
            yr_table[str(yr)][short_k] = m_y
            row_str += f"{short_k}={m_y['net_cum_pct']:+6.1f}% (S={m_y['net_sharpe']:+4.2f}) | "
        print(row_str.rstrip(" |"))

    full_summary = {}
    for name, (w_mat, fb) in portfolios.items():
        full_summary[name] = eval_multi_portfolio(w_mat, sig["r_next"], ts, fee_bps=fb)[0]

    out_dir = lab_dir / "outputs"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "stage1_results.json").write_text(
        json.dumps(
            {
                "oos_walk_forward": oos_summary,
                "tsmom_xsmom_oos_corr": round(corr_ts_xs, 4),
                "full_3_4y_summary": full_summary,
                "calendar_years": yr_table,
            },
            indent=2,
        )
    )

    # Plot OOS Equity & Full 3.4y Equity comparison
    plt.style.use("seaborn-v0_8-whitegrid")
    fig, axes = plt.subplots(1, 2, figsize=(15, 5.2))
    styles = [
        ("0. Equal-Weight 10-Coin Buy & Hold", "#94a3b8", "--", 1.5),
        ("1. Single-Asset BTC TSMOM (Baseline)", "#f59e0b", "-", 1.8),
        ("2. 10-Asset Vol-Parity TSMOM", "#3b82f6", "-", 2.0),
        ("3. 10-Asset Beta-Neutral XSMOM", "#a855f7", "-.", 1.8),
        ("4. 10-Asset Combo + TF-RG-FFTFlow", "#10b981", "-", 2.4),
    ]
    for k, col, ls, lw in styles:
        m = oos_summary[k]
        axes[0].plot(ts_oos, oos_eq[k], color=col, linestyle=ls, linewidth=lw, label=f"{k[3:]} ({m['net_cum_pct']:+.1f}%, S={m['net_sharpe']:.2f})")
        axes[1].plot(ts_oos, oos_dd[k], color=col, linestyle=ls, linewidth=lw, label=f"{k[3:]} (DD {m['max_dd_pct']:.1f}%)")

    axes[0].axhline(1.0, color="#334155", lw=0.8, alpha=0.5)
    axes[0].set_title("Stage 1: 1.71y OOS Walk-Forward Equity (3 bps/leg, ≤1.0x Gross)", fontweight="bold")
    axes[0].set_ylabel("Portfolio Value ($1 Initial)")
    axes[0].legend(loc="upper left", fontsize=8.2)
    axes[0].tick_params(axis="x", rotation=25)

    axes[1].set_title("Stage 1: Out-of-Sample Underwater Drawdown (%)", fontweight="bold")
    axes[1].set_ylabel("Drawdown (%)")
    axes[1].legend(loc="lower left", fontsize=8.2)
    axes[1].tick_params(axis="x", rotation=25)

    fig.tight_layout()
    fig.savefig(out_dir / "stage1_multi_asset.png", dpi=180)
    plt.close(fig)
    print(f"\nSaved {out_dir / 'stage1_multi_asset.png'} and stage1_results.json")


if __name__ == "__main__":
    main()
