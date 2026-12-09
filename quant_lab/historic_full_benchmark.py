"""Full 3.4-Year Historical & 6-Fold Expanding Walk-Forward Benchmark (2023-06 -> 2026-11).

Evaluates all single-asset and 10-asset momentum & flow-sized architectures side by side:
  0a. Single-Asset BTC Buy & Hold
  0b. Equal-Weight 10-Coin Buy & Hold
  1a. Single-Asset BTC TSMOM (Fixed 1.0x)
  1b. Single-Asset BTC TSMOM + 1D TF-RG-FFTFlow (Entry-Locked Vol Sizing)
  2a. 10-Asset Independent-Slot TSMOM (No Flow)
  2b. 10-Asset Independent-Slot TSMOM + 2D Asset x Time RG-FFTFlow (Joint CVaR Sizing)
  3.  10-Asset Beta-Neutral Residual XSMOM
  4a. 10-Asset Combo (TSMOM + XSMOM) + 1D BTC Macro Gate
  4b. 10-Asset Combo (TSMOM + XSMOM) + 2D Asset x Time RG-FFTFlow (Joint CVaR Sizing)
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import torch

from fftflow import AssetTimeRGFFTFlow, RGFFTFlow
from paper_economic_value import batched_sim_step1, entry_locked_positions, train_fold_model
from quant_lab.stage1_multi_asset import (
    UNIVERSE,
    build_multi_tsmom_weights,
    build_xsmom_weights,
    compute_causal_panel_signals,
    eval_multi_portfolio,
)
from quant_lab.stage2_asset_time_flow import (
    direction_matched_cvar_scale,
    eval_2d_samples,
    load_aligned_10asset_panel,
    subsample_va_sims,
    train_2d_fold,
)
from timeframe_comparison import select_device


def build_multi_tsmom_2d_cvar(
    t_long: np.ndarray,
    t_short: np.ndarray,
    rv: np.ndarray,
    sims_2d: np.ndarray,
    fold_refs: List[Tuple[int, int, np.ndarray]],
    max_gross: float = 1.0,
) -> np.ndarray:
    """10-Asset Independent-Slot TSMOM with marginal joint `2D CVaR_95` entry sizing."""
    m, n_a = t_long.shape
    w = np.zeros((m, n_a), dtype=np.float64)
    cur = np.zeros(n_a, dtype=np.float64)
    ref_vol = pd.Series(rv[:, 0]).expanding(min_periods=60).median().bfill().to_numpy()

    va_lookup: List[np.ndarray | None] = [None] * m
    for s_idx, e_idx, va_ref in fold_refs:
        for k in range(s_idx, e_idx):
            va_lookup[k] = va_ref

    for i in range(m):
        for j in range(n_a):
            al = (abs(t_long[i, j]) > 1.25) and (np.sign(t_long[i, j]) == np.sign(t_short[i, j])) and (abs(t_short[i, j]) > 0.60)
            if not al or (cur[j] != 0.0 and np.sign(cur[j]) != np.sign(t_long[i, j])):
                cur[j] = 0.0
        cands = []
        for j in range(n_a):
            al = (abs(t_long[i, j]) > 1.25) and (np.sign(t_long[i, j]) == np.sign(t_short[i, j])) and (abs(t_short[i, j]) > 0.60)
            if al and cur[j] == 0.0:
                cands.append((abs(t_long[i, j]), j, float(np.sign(t_long[i, j]))))
        cands.sort(reverse=True)
        for _, j, d in cands:
            free_cap = max_gross - np.sum(np.abs(cur))
            if free_cap < 0.08:
                break
            vr = np.clip(ref_vol[i] / (rv[i, j] + 1e-8), 0.35, 1.15)
            base_slot = min(0.28 * vr, free_cap)
            va_ref = va_lookup[i]
            if va_ref is not None:
                cand_w = cur.copy()
                cand_w[j] = d * base_slot
                mult = float(np.clip(direction_matched_cvar_scale(cand_w, sims_2d[i], va_ref), 0.50, 1.00))
            else:
                mult = 1.0
            cur[j] = d * min(base_slot * mult, free_cap)
        w[i] = cur
    return w


def apply_rebalance_cvar_overlay(
    w_base: np.ndarray,
    sims_2d: np.ndarray,
    fold_refs: List[Tuple[int, int, np.ndarray]],
) -> np.ndarray:
    """Applies entry/rebalance-locked direction-matched `2D CVaR_95` scaling across OOS folds."""
    w_out = w_base.copy()
    for s_idx, e_idx, va_ref in fold_refs:
        cur_mult = 1.0
        for i in range(s_idx, e_idx):
            wi = w_base[i]
            if np.sum(np.abs(wi)) < 1e-6:
                cur_mult = 1.0
                w_out[i] = 0.0
                continue
            prev_wi = w_base[i - 1] if i > 0 else np.zeros_like(wi)
            if np.sum(np.abs(wi - prev_wi)) > 1e-5 or i == s_idx:
                cur_mult = float(np.clip(direction_matched_cvar_scale(wi, sims_2d[i], va_ref), 0.50, 1.02))
            scaled = wi * cur_mult
            g = float(np.sum(np.abs(scaled)))
            w_out[i] = scaled / g if g > 1.0 else scaled
    return w_out


def main() -> None:
    repo_root = Path(__file__).resolve().parent.parent
    data_dir = repo_root.parent / "quant_lab" / "data"
    device = select_device()

    ts_all, rets, x_panel, rv_panel, y_panel = load_aligned_10asset_panel(data_dir, lookback=84, horizon=12)
    sig = compute_causal_panel_signals(rets, lookback=84, horizon=12)
    ts = ts_all[sig["valid_t"]]
    m_bars, n_assets = len(ts), len(UNIVERSE)

    # Start expanding walk-forward at 2024-01-01 so all of 2024, 2025, and 2026 are strictly OOS!
    start_wf = int(np.searchsorted(ts, pd.Timestamp("2024-01-01", tz="UTC")))
    n_folds = 6
    fold_size = (m_bars - start_wf) // n_folds
    print(f"Panel: {m_bars:,} bars ({str(ts[0])[:10]} -> {str(ts[-1])[:10]}), WF start={str(ts[start_wf])[:10]} (bar {start_wf})")

    btc_flow_scale = np.ones(m_bars, dtype=np.float64)
    btc_single_size = np.ones(m_bars, dtype=np.float64)
    sims_2d_all = np.zeros((m_bars, 384, n_assets), dtype=np.float32)
    fold_refs_2d: List[Tuple[int, int, np.ndarray]] = []
    last_2d_model: AssetTimeRGFFTFlow | None = None

    x_btc = x_panel[:, 0]
    v_btc = rv_panel[:, 0]
    y_btc = y_panel[:, 0]

    for f in range(n_folds):
        te_s = start_wf + f * fold_size
        te_e = m_bars if f == n_folds - 1 else te_s + fold_size
        va_len = max(int((te_s - 12) * 0.15), 120)
        tr_e = te_s - 12 - va_len
        va_s, va_e = tr_e + 12, te_s - 12

        # 1. Single-Asset 1D BTC TF-RG-FFTFlow
        torch.manual_seed(42 + f)
        np.random.seed(42 + f)
        m_btc = RGFFTFlow(
            lookback=84, horizon=12, in_channels=7, context_dim=64,
            ir_modes=3, ir_layers=5, uv_layers=2, time_layers=2, dropout=0.15, base_dist="student_t",
        ).to(device)
        m_btc = train_fold_model(
            m_btc, x_btc[:tr_e], v_btc[:tr_e], y_btc[:tr_e],
            x_btc[va_s:va_e], v_btc[va_s:va_e], y_btc[va_s:va_e], device,
        )
        va_btc_std = batched_sim_step1(m_btc, x_btc[va_s:va_e], v_btc[va_s:va_e], device, is_rg=True).std(axis=1)
        te_btc_std = batched_sim_step1(m_btc, x_btc[te_s:te_e], v_btc[te_s:te_e], device, is_rg=True).std(axis=1) + 1e-8
        p40_b = float(np.percentile(va_btc_std, 40))
        btc_single_size[te_s:te_e] = np.clip(p40_b / te_btc_std, 0.50, 1.00)
        btc_flow_scale[te_s:te_e] = np.clip(p40_b / te_btc_std, 0.55, 1.05)

        # 2. Multi-Asset 2D Asset x Time RG-FFTFlow
        torch.manual_seed(42 + f)
        np.random.seed(42 + f)
        m_2d = AssetTimeRGFFTFlow(
            n_assets=n_assets, lookback=84, horizon=12, in_channels=7, context_dim=64,
            macro_asset_modes=3, ir_time_modes=2, macro_ir_layers=4, idio_ir_layers=2, uv_layers=2,
            use_spectral_rg=True,
        )
        m_2d = train_2d_fold(
            m_2d, x_panel[:tr_e], rv_panel[:tr_e], y_panel[:tr_e],
            x_panel[va_s:va_e], rv_panel[va_s:va_e], y_panel[va_s:va_e], device,
        )
        _, va_s1_2d, _ = eval_2d_samples(m_2d, x_panel[va_s:va_e], rv_panel[va_s:va_e], y_panel[va_s:va_e], device)
        ll_2d_f, te_s1_2d, _ = eval_2d_samples(m_2d, x_panel[te_s:te_e], rv_panel[te_s:te_e], y_panel[te_s:te_e], device)
        sims_2d_all[te_s:te_e] = te_s1_2d
        fold_refs_2d.append((te_s, te_e, subsample_va_sims(va_s1_2d)))
        last_2d_model = m_2d
        print(f"  [Fold {f+1}/{n_folds}] {str(ts[te_s])[:10]} -> {str(ts[te_e-1])[:10]} | 2D Joint LL: {ll_2d_f.mean():+7.2f} nats")

    # Build all portfolio weight matrices (M, 10)
    w_btc_bh = np.zeros_like(sig["r_next"])
    w_btc_bh[:, 0] = 1.0
    w_ew_bh = np.full_like(sig["r_next"], 1.0 / n_assets)

    al_btc = (
        (np.abs(sig["t_long"][:, 0]) > 1.25)
        & (np.sign(sig["t_long"][:, 0]) == np.sign(sig["t_short"][:, 0]))
        & (np.abs(sig["t_short"][:, 0]) > 0.60)
    )
    dir_btc = np.sign(sig["t_long"][:, 0])
    w_btc_ts = np.zeros_like(sig["r_next"])
    w_btc_ts[:, 0] = entry_locked_positions(al_btc, dir_btc, np.ones(m_bars))

    w_btc_flow = np.zeros_like(sig["r_next"])
    w_btc_flow[:, 0] = entry_locked_positions(al_btc, dir_btc, btc_single_size)

    w_multi_ts = build_multi_tsmom_weights(sig["t_long"], sig["t_short"], sig["rv"], flow_scale=None, max_gross=1.0)
    w_multi_ts_2d = build_multi_tsmom_2d_cvar(
        sig["t_long"], sig["t_short"], sig["rv"], sims_2d_all, fold_refs_2d, max_gross=1.0
    )

    w_xs = build_xsmom_weights(sig["idio_score"], sig["rv"], sig["beta"], rebal_every=12, disp_thresh=1.15)

    w_combo_static = 0.65 * w_multi_ts + 0.55 * w_xs
    g_cs = np.sum(np.abs(w_combo_static), axis=1, keepdims=True)
    w_combo_static = np.where(g_cs > 1.0, w_combo_static / np.maximum(g_cs, 1e-8), w_combo_static)

    w_ts_1d = build_multi_tsmom_weights(sig["t_long"], sig["t_short"], sig["rv"], flow_scale=btc_flow_scale, max_gross=1.0)
    w_combo_1d = 0.65 * w_ts_1d + 0.55 * (w_xs * btc_flow_scale[:, None])
    g_c1 = np.sum(np.abs(w_combo_1d), axis=1, keepdims=True)
    w_combo_1d = np.where(g_c1 > 1.0, w_combo_1d / np.maximum(g_c1, 1e-8), w_combo_1d)

    w_combo_2d = apply_rebalance_cvar_overlay(w_combo_static, sims_2d_all, fold_refs_2d)

    portfolios = {
        "0a. Single-Asset BTC Buy & Hold": (w_btc_bh, 0.0),
        "0b. Equal-Weight 10-Coin Buy & Hold": (w_ew_bh, 0.0),
        "1a. Single-Asset BTC TSMOM": (w_btc_ts, 3.0),
        "1b. Single-Asset BTC TSMOM + 1D RG-Flow": (w_btc_flow, 3.0),
        "2a. 10-Asset Independent-Slot TSMOM": (w_multi_ts, 3.0),
        "2b. 10-Asset TSMOM + 2D RG-FFTFlow": (w_multi_ts_2d, 3.0),
        "3. 10-Asset Beta-Neutral XSMOM": (w_xs, 3.0),
        "4a. 10-Asset Combo + 1D BTC Flow Gate": (w_combo_1d, 3.0),
        "4b. 10-Asset Combo + 2D RG-FFTFlow": (w_combo_2d, 3.0),
    }

    full_metrics, wf24_metrics, wf25_metrics, yr_metrics = {}, {}, {}, {str(y): {} for y in (2023, 2024, 2025, 2026)}
    eq_full, dd_full = {}, {}
    start_50 = int(m_bars * 0.50)

    print("\n=== Full 3.4-Year Historical Benchmark (2023-06 -> 2026-11, 3 bps/leg) ===")
    for name, (w_mat, fb) in portfolios.items():
        m_all, eq, dd, _ = eval_multi_portfolio(w_mat, sig["r_next"], ts, fee_bps=fb)
        m_wf24, _, _, _ = eval_multi_portfolio(w_mat[start_wf:], sig["r_next"][start_wf:], ts[start_wf:], fee_bps=fb)
        m_wf25, _, _, _ = eval_multi_portfolio(w_mat[start_50:], sig["r_next"][start_50:], ts[start_50:], fee_bps=fb)
        full_metrics[name] = m_all
        wf24_metrics[name] = m_wf24
        wf25_metrics[name] = m_wf25
        eq_full[name] = eq
        dd_full[name] = dd
        for yr in (2023, 2024, 2025, 2026):
            ym = ts.year == yr
            my, _, _, _ = eval_multi_portfolio(w_mat[ym], sig["r_next"][ym], ts[ym], fee_bps=fb)
            yr_metrics[str(yr)][name] = my["net_cum_pct"]
        print(
            f"  {name:<40} | 3.4y Net: {m_all['net_cum_pct']:+7.2f}% (CAGR {m_all['cagr_pct']:+5.2f}%, "
            f"Sharpe {m_all['net_sharpe']:+4.2f}, MaxDD {m_all['max_dd_pct']:6.2f}%, Calmar {m_all['calmar']:+4.2f}) | "
            f"2024: {yr_metrics['2024'][name]:+6.1f}% | 2025: {yr_metrics['2025'][name]:+6.1f}% | 2026: {yr_metrics['2026'][name]:+6.1f}%"
        )

    # Compute 2D (Asset Eigenmode x Sorted Fourier Frequency) empirical variance grid (10 x 12)
    assert last_2d_model is not None
    q_mat = last_2d_model.whitener.eigvecs.detach().cpu().numpy()  # (10, 10)
    eigvals = last_2d_model.whitener.eigvals.detach().cpu().numpy()
    u_std = np.clip(y_panel / np.maximum(rv_panel, 1e-6), -8.0, 8.0)  # (M, 10, 12)
    factor_t = np.einsum("ij,mjh->mih", q_mat.T, u_std)                # (M, 10, 12)
    row_fft = last_2d_model.bijector.bijectors[0]
    with torch.no_grad():
        spec_flat, _ = row_fft.forward(torch.from_numpy(factor_t.reshape(m_bars, -1).astype(np.float32)).to(device))
    spec_2d = spec_flat.cpu().numpy().reshape(m_bars, n_assets, 12)
    spec_var_grid = np.mean(spec_2d**2, axis=0)  # (10, 12) variance per (eigenmode, sorted freq)

    out_dir = repo_root / "outputs"
    out_dir.mkdir(parents=True, exist_ok=True)
    summary = {
        "panel_span": f"{str(ts[0])[:10]} -> {str(ts[-1])[:10]}",
        "walkforward_2024_span": f"{str(ts[start_wf])[:10]} -> {str(ts[-1])[:10]}",
        "walkforward_2025_span": f"{str(ts[start_50])[:10]} -> {str(ts[-1])[:10]}",
        "total_bars": int(m_bars),
        "start_wf_idx": int(start_wf),
        "start_50_idx": int(start_50),
        "full_3_4y": full_metrics,
        "oos_2024_2026": wf24_metrics,
        "oos_2025_2026": wf25_metrics,
        "calendar_years": yr_metrics,
        "eigenvalues": eigvals.tolist(),
    }
    (out_dir / "historic_full_benchmark.json").write_text(json.dumps(summary, indent=2))

    npz_dict = {
        "ts_epoch_s": ts.tz_localize(None).astype("datetime64[s]").astype(np.int64),
        "start_wf": np.array([start_wf], dtype=np.int64),
        "start_50": np.array([start_50], dtype=np.int64),
        "spec_var_grid": spec_var_grid.astype(np.float64),
        "eigenvalues": eigvals.astype(np.float64),
    }
    for k in portfolios:
        npz_dict[f"eq__{k}"] = eq_full[k]
        npz_dict[f"dd__{k}"] = dd_full[k]
    np.savez_compressed(out_dir / "historic_full_benchmark.npz", **npz_dict)
    print(f"\nSaved full historic benchmark -> {out_dir / 'historic_full_benchmark.json'}")


if __name__ == "__main__":
    main()
