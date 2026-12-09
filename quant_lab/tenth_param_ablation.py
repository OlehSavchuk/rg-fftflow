"""1/10th-Parameter (~32k vs. 319k) 2D Asset x Time Flow Benchmark (Probabilistic + 3.4y Trading).

Evaluates whether shrinking the 120D (10-Asset x 12-Step) flow models by 10x (~31.8k params)
improves out-of-sample generalization across three matched-parameter 2D architectures:
  1. `1/10th Full 2D Time-Domain RealNVP` (Whitened Asset Axis + Dense 120D Time Coupling)
  2. `1/10th Full 2D Spectral FFTFlow`    (Whitened Asset Axis + Temporal RealFFT + Dense 120D Coupling)
  3. `1/10th 2D Asset x Time RG-FFTFlow`  (Whitened Asset Axis + Temporal RealFFT + 3-Tier RG Cascade)
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Callable, Dict, List, Tuple

import numpy as np
import pandas as pd
import torch

from fftflow import AssetTimeRGFFTFlow
from quant_lab.historic_full_benchmark import apply_rebalance_cvar_overlay
from quant_lab.stage1_multi_asset import (
    UNIVERSE,
    build_multi_tsmom_weights,
    build_xsmom_weights,
    compute_causal_panel_signals,
    eval_multi_portfolio,
)
from quant_lab.stage2_asset_time_flow import (
    crps_ensemble_1d,
    eval_2d_samples,
    load_aligned_10asset_panel,
    subsample_va_sims,
    train_2d_fold,
)
from timeframe_comparison import select_device


def make_tenth_models(n_assets: int = 10) -> Dict[str, Callable[[], AssetTimeRGFFTFlow]]:
    return {
        "1/10th Full 2D Time RealNVP": lambda: AssetTimeRGFFTFlow(
            n_assets=n_assets, lookback=84, horizon=12, in_channels=7, context_dim=16,
            macro_ir_layers=3, idio_ir_layers=1, dropout=0.10, use_spectral_rg=False,
            width_scale=0.22, full_spectral_flow=False,
        ),
        "1/10th Full 2D Spectral Flow": lambda: AssetTimeRGFFTFlow(
            n_assets=n_assets, lookback=84, horizon=12, in_channels=7, context_dim=16,
            macro_ir_layers=3, idio_ir_layers=1, dropout=0.10, use_spectral_rg=False,
            width_scale=0.22, full_spectral_flow=True,
        ),
        "1/10th 2D RG-FFTFlow (3-Tier)": lambda: AssetTimeRGFFTFlow(
            n_assets=n_assets, lookback=84, horizon=12, in_channels=7, context_dim=16,
            macro_asset_modes=3, ir_time_modes=2, macro_ir_layers=4, idio_ir_layers=2, uv_layers=2,
            dropout=0.10, use_spectral_rg=True, width_scale=0.21,
        ),
    }


def run_4fold_probabilistic(
    builders: Dict[str, Callable[[], AssetTimeRGFFTFlow]],
    x_panel: np.ndarray,
    rv_panel: np.ndarray,
    y_panel: np.ndarray,
    device: torch.device,
) -> Dict[str, Dict]:
    m_bars, n_assets = x_panel.shape[0], x_panel.shape[1]
    start_oos = int(m_bars * 0.50)
    n_folds = 4
    fold_size = (m_bars - start_oos) // n_folds
    n_oos = m_bars - start_oos

    y24_true = y_panel[start_oos:].sum(axis=-1)
    basket24_true = y24_true.mean(axis=1) * 1e4
    disp24_true = y24_true.std(axis=1) * 1e4
    out: Dict[str, Dict] = {}

    for name, fn in builders.items():
        ll_all = np.zeros(n_oos)
        s24_all = np.zeros((n_oos, 384, n_assets), dtype=np.float32)
        n_params = sum(p.numel() for p in fn().parameters())
        for f in range(n_folds):
            te_s = start_oos + f * fold_size
            te_e = m_bars if f == n_folds - 1 else te_s + fold_size
            rel_s, rel_e = te_s - start_oos, te_e - start_oos
            va_len = max(int((te_s - 12) * 0.15), 80)
            tr_e = te_s - 12 - va_len
            va_s, va_e = tr_e + 12, te_s - 12

            torch.manual_seed(42 + f)
            np.random.seed(42 + f)
            model = train_2d_fold(
                fn(), x_panel[:tr_e], rv_panel[:tr_e], y_panel[:tr_e],
                x_panel[va_s:va_e], rv_panel[va_s:va_e], y_panel[va_s:va_e], device, lr=1e-3,
            )
            ll_all[rel_s:rel_e], _, s24_all[rel_s:rel_e] = eval_2d_samples(
                model, x_panel[te_s:te_e], rv_panel[te_s:te_e], y_panel[te_s:te_e], device
            )
        b_sim = s24_all.mean(axis=-1) * 1e4
        d_sim = s24_all.std(axis=-1) * 1e4
        q05 = np.percentile(b_sim, 5, axis=1)
        breach = float(np.mean(basket24_true < q05) * 100.0)
        out[name] = {
            "params": int(n_params),
            "param_ratio_vs_319k": round(n_params / 319288.0, 3),
            "joint_120d_ll_nats": round(float(ll_all.mean()), 2),
            "basket_24h_crps_bps": round(crps_ensemble_1d(basket24_true, b_sim), 2),
            "disp_24h_crps_bps": round(crps_ensemble_1d(disp24_true, d_sim), 2),
            "basket_var05_breach_pct": round(breach, 2),
            "basket_var05_calib_err_pct": round(abs(breach - 5.0), 2),
        }
    return out


def run_6fold_historic_trading(
    builders: Dict[str, Callable[[], AssetTimeRGFFTFlow]],
    ts: pd.DatetimeIndex,
    sig: Dict[str, np.ndarray],
    x_panel: np.ndarray,
    rv_panel: np.ndarray,
    y_panel: np.ndarray,
    device: torch.device,
) -> Dict[str, Dict]:
    m_bars, n_assets = x_panel.shape[0], x_panel.shape[1]
    start_wf = int(np.searchsorted(ts, pd.Timestamp("2024-01-01", tz="UTC")))
    start_50 = int(m_bars * 0.50)
    n_folds = 6
    fold_size = (m_bars - start_wf) // n_folds

    w_multi_ts = build_multi_tsmom_weights(sig["t_long"], sig["t_short"], sig["rv"], flow_scale=None, max_gross=1.0)
    w_xs = build_xsmom_weights(sig["idio_score"], sig["rv"], sig["beta"], rebal_every=12, disp_thresh=1.15)
    w_combo_static = 0.65 * w_multi_ts + 0.55 * w_xs
    g_cs = np.sum(np.abs(w_combo_static), axis=1, keepdims=True)
    w_combo_static = np.where(g_cs > 1.0, w_combo_static / np.maximum(g_cs, 1e-8), w_combo_static)

    trade_out: Dict[str, Dict] = {}
    for name, fn in builders.items():
        sims_all = np.zeros((m_bars, 384, n_assets), dtype=np.float32)
        fold_refs: List[Tuple[int, int, np.ndarray]] = []
        for f in range(n_folds):
            te_s = start_wf + f * fold_size
            te_e = m_bars if f == n_folds - 1 else te_s + fold_size
            va_len = max(int((te_s - 12) * 0.15), 120)
            tr_e = te_s - 12 - va_len
            va_s, va_e = tr_e + 12, te_s - 12

            torch.manual_seed(42 + f)
            np.random.seed(42 + f)
            model = train_2d_fold(
                fn(), x_panel[:tr_e], rv_panel[:tr_e], y_panel[:tr_e],
                x_panel[va_s:va_e], rv_panel[va_s:va_e], y_panel[va_s:va_e], device, lr=1e-3,
            )
            _, va_s1, _ = eval_2d_samples(model, x_panel[va_s:va_e], rv_panel[va_s:va_e], y_panel[va_s:va_e], device)
            _, te_s1, _ = eval_2d_samples(model, x_panel[te_s:te_e], rv_panel[te_s:te_e], y_panel[te_s:te_e], device)
            sims_all[te_s:te_e] = te_s1
            fold_refs.append((te_s, te_e, subsample_va_sims(va_s1)))

        w_c = apply_rebalance_cvar_overlay(w_combo_static, sims_all, fold_refs)
        m_full, _, _, _ = eval_multi_portfolio(w_c, sig["r_next"], ts, fee_bps=3.0)
        m_oos25, _, _, _ = eval_multi_portfolio(w_c[start_50:], sig["r_next"][start_50:], ts[start_50:], fee_bps=3.0)
        yrs = {}
        for yr in (2023, 2024, 2025, 2026):
            ym = ts.year == yr
            my, _, _, _ = eval_multi_portfolio(w_c[ym], sig["r_next"][ym], ts[ym], fee_bps=3.0)
            yrs[str(yr)] = my["net_cum_pct"]
        trade_out[name] = {"full_3_4y": m_full, "oos_2025_2026": m_oos25, "years": yrs}
    return trade_out


def main() -> None:
    repo_root = Path(__file__).resolve().parent.parent
    data_dir = repo_root.parent / "quant_lab" / "data"
    device = select_device()

    ts_all, rets, x_panel, rv_panel, y_panel = load_aligned_10asset_panel(data_dir, lookback=84, horizon=12)
    sig = compute_causal_panel_signals(rets, lookback=84, horizon=12)
    ts = ts_all[sig["valid_t"]]
    builders = make_tenth_models(len(UNIVERSE))

    print("=== Running 4-Fold 120D Probabilistic Benchmark (1/10th Params) ===")
    prob_res = run_4fold_probabilistic(builders, x_panel, rv_panel, y_panel, device)
    for k, m in prob_res.items():
        print(
            f"  {k:<32} | Params: {m['params']:6,d} ({m['param_ratio_vs_319k']:.3f}x) | "
            f"Joint LL: {m['joint_120d_ll_nats']:+7.2f} | Basket CRPS: {m['basket_24h_crps_bps']:6.2f} | "
            f"Disp CRPS: {m['disp_24h_crps_bps']:5.2f} | 5% VaR Breach: {m['basket_var05_breach_pct']:5.2f}%"
        )

    print("\n=== Running 6-Fold 3.4-Year Historical Trading Benchmark (1/10th Params, 3 bps/leg) ===")
    trade_res = run_6fold_historic_trading(builders, ts, sig, x_panel, rv_panel, y_panel, device)
    for k, d in trade_res.items():
        mf = d["full_3_4y"]
        mo = d["oos_2025_2026"]
        y = d["years"]
        print(
            f"  {k:<32} | 3.4y Net: {mf['net_cum_pct']:+6.2f}% (SR {mf['net_sharpe']:+4.2f}, "
            f"MaxDD {mf['max_dd_pct']:6.2f}%, Calmar {mf['calmar']:+4.2f}) | "
            f"2024: {y['2024']:+5.1f}% | 2025: {y['2025']:+5.1f}% | 2026: {y['2026']:+5.1f}% | "
            f"OOS25-26 SR: {mo['net_sharpe']:+4.2f}"
        )

    out_path = repo_root / "outputs" / "tenth_param_ablation.json"
    out_path.write_text(json.dumps({"probabilistic_4fold": prob_res, "trading_6fold": trade_res}, indent=2))
    print(f"\nSaved -> {out_path}")


if __name__ == "__main__":
    main()
