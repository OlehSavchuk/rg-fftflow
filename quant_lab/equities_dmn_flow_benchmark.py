"""Real US Equities Benchmark (10-Stock S&P 500 Universe: SPY, AAPL, TSLA, BRK-B + 6 Leaders).

Tests the exact RG-FFTFlow + Co-Shifted Group-Delay Schmitt-Trigger DMN model hierarchy on:
  1. `1d` Multi-Cycle Total-Return Daily Bars (`2013-2026`, strictly OOS `2022-01 -> 2026-12`, 5 full years)
  2. `1h` Intraday Regular-Session Bars (`2024-2026`, strictly OOS `2025-01 -> 2026-12`, ~2 full years)
"""

from __future__ import annotations

import json
from pathlib import Path
import sys
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from fftflow import AssetTimeRGFFTFlow
from paper_economic_value import build_2h_diurnal_7ch_features
from quant_lab.deep_regime_nn import actions_to_portfolio_weights, apply_cvar_to_dmn
from quant_lab.fetch_equities_data import STOCK_UNIVERSE
from quant_lab.multi_coin_coshifted_dmn import (
    measure_cross_channel_coherence,
    make_10coin_paths,
    train_10coin_ensemble_from_paths,
)
from quant_lab.stage1_multi_asset import build_multi_tsmom_weights, compute_causal_panel_signals
from quant_lab.stage2_asset_time_flow import eval_2d_samples, subsample_va_sims, train_2d_fold
from quant_lab.wavelet_group_delay_dmn import train_and_eval_from_paths


def load_equities_panel(eq_dir: Path, interval: str, lookback: int = 84, horizon: int = 12):
    dfs = {}
    for sym in STOCK_UNIVERSE:
        p = eq_dir / f"{sym.lower().replace('-', '_')}_{interval}.csv"
        d = pd.read_csv(p, parse_dates=["datetime"]).drop_duplicates("datetime").sort_values("datetime").set_index("datetime")
        dfs[sym] = d
    common_idx = dfs["SPY"].index
    for sym in STOCK_UNIVERSE[1:]:
        common_idx = common_idx.intersection(dfs[sym].index)
    common_idx = pd.DatetimeIndex(sorted(common_idx))
    n_tot, n_a = len(common_idx), len(STOCK_UNIVERSE)

    closes = np.zeros((n_tot, n_a), dtype=np.float64)
    opens, highs, lows, vols = (np.zeros_like(closes) for _ in range(4))
    x_list = []
    for j, sym in enumerate(STOCK_UNIVERSE):
        sub = dfs[sym].reindex(common_idx).ffill().bfill()
        closes[:, j], opens[:, j] = sub["close"].to_numpy(), sub["open"].to_numpy()
        highs[:, j], lows[:, j], vols[:, j] = sub["high"].to_numpy(), sub["low"].to_numpy(), np.maximum(sub["volume"].to_numpy(), 0.0)
        x_list.append(build_2h_diurnal_7ch_features(sub.reset_index().rename(columns={"index": "datetime"}), lookback=lookback, horizon=horizon))

    rets = np.zeros_like(closes)
    rets[1:] = np.diff(np.log(np.maximum(closes, 1e-8)), axis=0)
    sig = compute_causal_panel_signals(rets, lookback=lookback, horizon=horizon)
    vt = sig["valid_t"]

    t_6, t_36, t_168, macd, vs_raw, rng_exp, body_c, hl_raw = (np.zeros_like(rets) for _ in range(8))
    for j in range(n_a):
        rs = pd.Series(rets[:, j])
        rvs = np.maximum(np.sqrt(rs.pow(2).rolling(84, min_periods=12).mean().bfill().to_numpy() + 1e-10), 1e-5)
        rns = pd.Series(np.clip(rets[:, j] / rvs, -10.0, 10.0))
        t_6[:, j] = rns.rolling(3, min_periods=1).sum().to_numpy() / np.sqrt(3.0)
        t_36[:, j] = rns.rolling(36, min_periods=6).sum().to_numpy() / np.sqrt(36.0)
        t_168[:, j] = rns.rolling(168, min_periods=24).sum().to_numpy() / np.sqrt(168.0)
        macd[:, j] = (rs.ewm(span=12, adjust=False).mean() - rs.ewm(span=48, adjust=False).mean()).to_numpy() / rvs * np.sqrt(12.0)
        lv = pd.Series(np.log1p(vols[:, j]))
        vs_raw[:, j] = ((lv.ewm(span=6, adjust=False).mean() - lv.rolling(84, min_periods=12).mean().bfill()) / (lv.rolling(84, min_periods=12).std().bfill().fillna(1.0) + 1e-4)).to_numpy()
        hl_raw[:, j] = np.log(np.maximum(highs[:, j], lows[:, j]) / np.maximum(lows[:, j], 1e-8))
        rng_exp[:, j] = pd.Series(hl_raw[:, j]).ewm(span=12, adjust=False).mean().to_numpy() / rvs - 1.2
        body = (closes[:, j] - opens[:, j]) / (np.maximum(highs[:, j] - lows[:, j], 0.0) + 1e-8 * closes[:, j])
        body_c[:, j] = pd.Series(body).rolling(12, min_periods=2).mean().fillna(0.0).to_numpy() * 2.5

    spy_l = np.broadcast_to(sig["t_long"][:, 0:1], sig["t_long"].shape)
    spy_s = np.broadcast_to(sig["t_short"][:, 0:1], sig["t_short"].shape)
    feats = np.clip(np.stack([t_6[vt], sig["t_short"], t_36[vt], sig["t_long"], t_168[vt], macd[vt], vs_raw[vt], rng_exp[vt], body_c[vt], spy_l, spy_s, sig["idio_score"]], axis=-1), -6.0, 6.0).astype(np.float32)

    past_idx = vt[:, None] + np.arange(-lookback + 1, 1)[None, :]
    rv_p = np.maximum(np.sqrt(np.mean(rets[past_idx] ** 2, axis=1) + 1e-10), 1e-5).astype(np.float32)[:, :, None]
    x_p = np.nan_to_num(np.stack(x_list, axis=1).astype(np.float32), nan=0.0)
    y_p = np.stack([rets[vt + k] for k in range(1, horizon + 1)], axis=-1).astype(np.float32)
    return common_idx, rets, vs_raw, hl_raw, sig, feats, x_p, rv_p, y_p


def eval_equity_portfolio(w: np.ndarray, r_next: np.ndarray, ts: pd.DatetimeIndex, bpy: float, fee_bps: float = 1.5) -> Dict[str, float]:
    prev_w = np.vstack([np.zeros((1, w.shape[1])), w[:-1]])
    turn = np.sum(np.abs(w - prev_w), axis=1)
    gross_r = np.sum(w * np.expm1(r_next), axis=1)
    net_r = gross_r - turn * (fee_bps * 1e-4)
    eq = np.exp(np.cumsum(np.log1p(np.maximum(net_r, -0.95))))
    peak = np.maximum.accumulate(eq)
    dd = (eq - peak) / peak * 100.0
    span_yr = max((ts[-1] - ts[0]).total_seconds() / (365.25 * 86400.0), 1e-4)
    cagr = float((eq[-1] ** (1.0 / span_yr) - 1.0) * 100.0)
    max_dd = float(dd.min())
    return {
        "net_cum_pct": round(float((eq[-1] - 1.0) * 100.0), 2),
        "cagr_pct": round(cagr, 2),
        "net_sharpe": round(float(net_r.mean() / (net_r.std() + 1e-9) * np.sqrt(bpy)), 2),
        "max_dd_pct": round(max_dd, 2),
        "calmar": round(float(cagr / max(abs(max_dd), 1e-6)), 2),
        "avg_gross_pct": round(float(np.mean(np.sum(np.abs(w), axis=1)) * 100.0), 1),
        "turnover_x": round(float(turn.sum()), 1),
    }

def run_interval_benchmark(eq_dir: Path, interval: str, wf_start_iso: str, n_folds: int, bpy: float, fee_bps: float = 1.5) -> Dict[str, object]:
    ts_all, rets, vs_raw, hl_raw, sig, feats, x_p, rv_p, y_p = load_equities_panel(eq_dir, interval)
    ts = ts_all[sig["valid_t"]]
    m_bars, n_a = len(ts), len(STOCK_UNIVERSE)
    ref_vol = pd.Series(sig["rv"][:, 0]).expanding(min_periods=60).median().bfill().to_numpy()
    vr_all = np.clip(ref_vol[:, None] / (sig["rv"] + 1e-8), 0.35, 1.15).astype(np.float32)
    rn_f32 = sig["r_next"].astype(np.float32)
    start_wf = int(np.searchsorted(ts, pd.Timestamp(wf_start_iso, tz="UTC")))
    fold_size = (m_bars - start_wf) // n_folds

    # Effective cross-sectional breadth N_eff & Price-Volume Coherence on training history
    corr = np.corrcoef(rets[1 : int(sig["valid_t"][start_wf])].T)
    ev = np.linalg.eigvalsh(corr)[::-1]
    n_eff = float((ev.sum() ** 2) / np.sum(ev ** 2))
    pc1_pct = float(ev[0] / ev.sum() * 100.0)
    coh = measure_cross_channel_coherence(rets[: int(sig["valid_t"][start_wf])], vs_raw[: int(sig["valid_t"][start_wf])], hl_raw[: int(sig["valid_t"][start_wf])])

    dev = torch.device("cpu")
    torch.set_num_threads(6)
    act_chr = np.zeros((m_bars, n_a))
    act_unc = np.zeros((m_bars, n_a))
    act_m6 = np.zeros((m_bars, n_a))
    act_a3 = np.zeros((m_bars, 1))
    sims_2d = np.zeros((m_bars, 256, n_a), dtype=np.float32)
    refs_2d = []

    for f in range(n_folds):
        te_s = start_wf + f * fold_size
        te_e = m_bars if f == n_folds - 1 else te_s + fold_size
        va_len = max(int((te_s - 12) * 0.16), 120)
        tr_e = te_s - 12 - va_len
        va_s, va_e = tr_e + 12, te_s - 12
        raw_end = int(sig["valid_t"][tr_e - 1]) + 1

        p_chr = {sd: [(feats[:tr_e], rn_f32[:tr_e], vr_all[:tr_e])] for sd in (42, 43, 44)}
        p_unc = {sd: make_10coin_paths("uncoupled_delay", feats[:tr_e], rn_f32[:tr_e], vr_all[:tr_e], rets[:raw_end], vs_raw[:raw_end], hl_raw[:raw_end], sd) for sd in (42, 43, 44)}
        p_skw = {sd: make_10coin_paths("skew_coshifted", feats[:tr_e], rn_f32[:tr_e], vr_all[:tr_e], rets[:raw_end], vs_raw[:raw_end], hl_raw[:raw_end], sd) for sd in (42, 43, 44)}

        act_chr[te_s:te_e], _ = train_10coin_ensemble_from_paths("chronological", p_chr, feats, rn_f32, vr_all, va_s, va_e, te_s, te_e, dev, sparse_alt=False, epochs=22)
        act_unc[te_s:te_e], _ = train_10coin_ensemble_from_paths("uncoupled_delay", p_unc, feats, rn_f32, vr_all, va_s, va_e, te_s, te_e, dev, sparse_alt=False, epochs=22)
        act_m6[te_s:te_e], _ = train_10coin_ensemble_from_paths("chronological", p_skw, feats, rn_f32, vr_all, va_s, va_e, te_s, te_e, dev, sparse_alt=False, epochs=22)
        act_a3[te_s:te_e] = train_and_eval_from_paths("coherent_delay", p_unc, feats, rn_f32, vr_all, va_s, va_e, te_s, te_e, dev, single_asset=True, epochs=22)

        m2d = train_2d_fold(AssetTimeRGFFTFlow(n_assets=n_a, lookback=84, horizon=12, in_channels=7, context_dim=16, macro_ir_layers=3, idio_ir_layers=1, dropout=0.10, use_spectral_rg=True, width_scale=0.23), x_p[:tr_e], rv_p[:tr_e], y_p[:tr_e], x_p[va_s:va_e], rv_p[va_s:va_e], y_p[va_s:va_e], dev, epochs=10, lr=1e-3)
        _, va_s1, _ = eval_2d_samples(m2d, x_p[va_s:va_e], rv_p[va_s:va_e], y_p[va_s:va_e], dev, num_samples=256)
        _, te_s1, _ = eval_2d_samples(m2d, x_p[te_s:te_e], rv_p[te_s:te_e], y_p[te_s:te_e], dev, num_samples=256)
        sims_2d[te_s:te_e] = te_s1
        refs_2d.append((te_s, te_e, subsample_va_sims(va_s1)))
        print(f"  [{interval} Fold {f+1}/{n_folds}] {str(ts[te_s])[:10]} -> {str(ts[te_e-1])[:10]} done", flush=True)

    w_spy = np.zeros_like(sig["r_next"]); w_spy[:, 0] = 1.0
    w_ew = np.full_like(sig["r_next"], 1.0 / float(n_a))
    w_rule = build_multi_tsmom_weights(sig["t_long"], sig["t_short"], sig["rv"], flow_scale=None, max_gross=1.0)
    w_a3 = actions_to_portfolio_weights(act_a3, sig["rv"], ref_vol, single_asset=True)
    w_chr = actions_to_portfolio_weights(act_chr, sig["rv"], ref_vol, single_asset=False)
    w_unc = actions_to_portfolio_weights(act_unc, sig["rv"], ref_vol, single_asset=False)
    w_m6 = actions_to_portfolio_weights(act_m6, sig["rv"], ref_vol, single_asset=False, independent_slots=True)
    w_m6_flow = apply_cvar_to_dmn(w_m6, sims_2d, refs_2d)
    wh = 0.50 * w_a3 + 0.50 * w_m6
    w_m7 = np.where(np.sum(np.abs(wh), axis=1, keepdims=True) > 1.0, wh / np.maximum(np.sum(np.abs(wh), axis=1, keepdims=True), 1e-8), wh)
    w_m7_flow = apply_cvar_to_dmn(w_m7, sims_2d, refs_2d)
    w_m6_lo = np.maximum(w_m6, 0.0)
    w_core_sat = 0.50 * w_spy + 0.50 * w_m6_flow

    strats = {
        "E0a. SPY (S&P 500) Buy & Hold": w_spy,
        "E0b. 10-Stock Equal-Weight B&H": w_ew,
        "E1. 10-Stock Simple TSMOM (Rule L/S)": w_rule,
        "E2. SPY Setup A3 (Group-Delay DMN L/S)": w_a3,
        "E3. 10-Stock Chronological DMN (L/S)": w_chr,
        "E4. 10-Stock Uncoupled Group-Delay DMN": w_unc,
        "E5. 10-Stock Model M6 Co-Shifted (L/S)": w_m6,
        "E6. 10-Stock M6 + 2D RG-FFTFlow (Bot #1)": w_m6_flow,
        "E7. 10-Stock M7 + 2D RG-FFTFlow (Bot #4)": w_m7_flow,
        "E8. 10-Stock M6 Long-Only Rotation": w_m6_lo,
        "E9. Core-Satellite (50% SPY + 50% Bot #1)": w_core_sat,
    }
    ts_oos, rn_oos = ts[start_wf:], sig["r_next"][start_wf:]
    yrs_all = sorted(list(set(ts_oos.year)))
    res = {}
    print(f"\n=== [{interval.upper()}] Strictly OOS {str(ts_oos[0])[:10]} -> {str(ts_oos[-1])[:10]} ({len(ts_oos)} bars, N_eff={n_eff:.2f}, PC1={pc1_pct:.1f}%, {fee_bps} bps) ===", flush=True)
    for k, wa in strats.items():
        ws = wa[start_wf:]
        mo = eval_equity_portfolio(ws, rn_oos, ts_oos, bpy=bpy, fee_bps=fee_bps)
        yr_map = {str(y): eval_equity_portfolio(ws[ts_oos.year == y], rn_oos[ts_oos.year == y], ts_oos[ts_oos.year == y], bpy=bpy, fee_bps=fee_bps)["net_cum_pct"] for y in yrs_all}
        res[k] = {"oos": mo, "years": yr_map}
        yr_str = " / ".join(f"{y}:{yr_map[str(y)]:+5.1f}%" for y in yrs_all)
        print(f"  {k:<42} | Net:{mo['net_cum_pct']:+7.2f}% (CAGR {mo['cagr_pct']:+5.2f}%) | SR:{mo['net_sharpe']:+5.2f} | MaxDD:{mo['max_dd_pct']:6.2f}% | Calmar:{mo['calmar']:+5.2f} | Turn:{mo['turnover_x']:5.1f}x | {yr_str}", flush=True)
    return {"n_eff": round(n_eff, 3), "pc1_pct": round(pc1_pct, 2), "coherence": coh, "results": res}


def main() -> None:
    eq_dir = REPO_ROOT / "data" / "equities"
    out = {
        "universe": STOCK_UNIVERSE,
        "daily_2022_2026": run_interval_benchmark(eq_dir, "1d", "2022-01-01", n_folds=5, bpy=252.0, fee_bps=1.5),
        "hourly_2025_2026": run_interval_benchmark(eq_dir, "1h", "2025-01-01", n_folds=4, bpy=1750.0, fee_bps=1.5),
    }
    (REPO_ROOT / "outputs" / "equities_dmn_flow_results.json").write_text(json.dumps(out, indent=2))
    print("\nSaved -> outputs/equities_dmn_flow_results.json", flush=True)


if __name__ == "__main__":
    main()
