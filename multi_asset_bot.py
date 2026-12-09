"""Multi-Asset Paper & Live-Data Portfolio Engine powered by 2D Asset x Time RG-FFTFlow.

Loads `checkpoints/asset_time_rg_2h.pt` and executes the 10-Asset Entry-Locked
`TSMOM + Beta-Neutral XSMOM` strategy with Joint `CVaR_95` tail-correlation risk budgeting.
Supports `--source coinbase` (live Coinbase REST candles) and `--source local` (cached CSVs).
"""

from __future__ import annotations

import argparse
import csv
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import time
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import requests
import torch

from fftflow import AssetTimeRGFFTFlow
from paper_economic_value import build_2h_diurnal_7ch_features
from quant_lab.stage1_multi_asset import UNIVERSE, compute_causal_panel_signals
from quant_lab.stage2_asset_time_flow import direction_matched_cvar_scale, portfolio_cvar95
from timeframe_comparison import resample_ohlcv, select_device


def fetch_coinbase_10asset_2h(min_hours: int = 240) -> Dict[str, pd.DataFrame]:
    """Fetches completed 1h candles for all 10 universe pairs from Coinbase and resamples to 2h."""
    sess = requests.Session()
    sess.headers.update({"User-Agent": "AssetTime-RGFFTFlow-Bot/1.0"})
    now_utc = datetime.now(timezone.utc)
    end_hr = now_utc.replace(minute=0, second=0, microsecond=0) - timedelta(hours=1)
    start_hr = end_hr - timedelta(hours=min_hours)
    out: Dict[str, pd.DataFrame] = {}

    for pair in UNIVERSE:
        url = f"https://api.exchange.coinbase.com/products/{pair}/candles"
        resp = sess.get(
            url,
            params={
                "start": start_hr.strftime("%Y-%m-%dT%H:%M:%SZ"),
                "end": end_hr.strftime("%Y-%m-%dT%H:%M:%SZ"),
                "granularity": 3600,
            },
            timeout=15,
        )
        resp.raise_for_status()
        rows = resp.json()
        df = pd.DataFrame(rows, columns=["timestamp", "low", "high", "open", "close", "volume"])
        df = df.drop_duplicates("timestamp").sort_values("timestamp").reset_index(drop=True)
        df["datetime"] = pd.to_datetime(df["timestamp"] + 3600, unit="s", utc=True)
        out[pair] = resample_ohlcv(df[["datetime", "open", "high", "low", "close", "volume"]], "2h")
        time.sleep(0.05)
    return out


def load_local_10asset_2h(data_dir: Path, tail_bars: int = 160) -> Dict[str, pd.DataFrame]:
    out: Dict[str, pd.DataFrame] = {}
    for pair in UNIVERSE:
        p = data_dir / f"{pair.lower().replace('-', '_')}_1h.csv"
        df_1h = pd.read_csv(p, parse_dates=["datetime"]).tail(tail_bars * 2 + 24)
        out[pair] = resample_ohlcv(df_1h, "2h")
    return out


def build_latest_10asset_snapshot(
    dfs_2h: Dict[str, pd.DataFrame], lookback: int = 84
) -> Tuple[pd.Timestamp, np.ndarray, np.ndarray, np.ndarray, Dict[str, np.ndarray]]:
    """Extracts causal latest-bar `(1, 10, 84, 7)` features, `(1, 10, 1)` vol, and momentum signals."""
    aligned = {}
    idx_sets = []
    for pair in UNIVERSE:
        d = dfs_2h[pair].drop_duplicates("datetime").sort_values("datetime").set_index("datetime")
        aligned[pair] = d
        idx_sets.append(set(d.index))
    common_idx = pd.DatetimeIndex(sorted(set.intersection(*idx_sets)))
    if len(common_idx) < lookback + 5:
        raise RuntimeError(f"Need >= {lookback + 5} aligned 2h bars, got {len(common_idx)}.")

    n_a = len(UNIVERSE)
    closes = np.zeros((len(common_idx), n_a), dtype=np.float64)
    x_latest_list = []
    for j, pair in enumerate(UNIVERSE):
        sub = aligned[pair].loc[common_idx].reset_index()
        closes[:, j] = sub["close"].to_numpy(dtype=np.float64)
        # horizon=0 includes exact latest bar `len(sub) - 1`
        x7 = build_2h_diurnal_7ch_features(sub, lookback=lookback, horizon=0)
        x_latest_list.append(x7[-1])

    rets = np.zeros_like(closes)
    rets[1:] = np.diff(np.log(closes), axis=0)
    r_win = rets[-lookback:]  # (84, 10)
    rv = np.maximum(np.sqrt(np.mean(r_win**2, axis=0) + 1e-10), 1e-5)  # (10,)
    r_std = np.clip(r_win / rv[None, :], -10.0, 10.0)
    t_long = r_std.sum(axis=0) / np.sqrt(lookback)
    t_short = r_std[-12:].sum(axis=0) / np.sqrt(12.0)

    r_btc = r_win[:, 0:1]
    cov = np.mean((r_win - r_win.mean(axis=0, keepdims=True)) * (r_btc - r_btc.mean()), axis=0)
    beta = np.clip(cov / max(float(np.var(r_btc)), 1e-10), 0.2, 2.5)
    beta[0] = 1.0
    resid = r_win - beta[None, :] * r_btc
    rvol = np.maximum(np.sqrt(np.mean(resid**2, axis=0) + 1e-10), 1e-5)
    idio = 0.6 * (resid.sum(axis=0) / (rvol * np.sqrt(lookback))) + 0.4 * (resid[-24:].sum(axis=0) / (rvol * np.sqrt(24.0)))
    idio[0] = 0.0

    x_snap = np.stack(x_latest_list, axis=0)[None, ...].astype(np.float32)  # (1, 10, 84, 7)
    rv_snap = rv[None, :, None].astype(np.float32)                          # (1, 10, 1)
    spot = closes[-1]
    return common_idx[-1], spot, x_snap, rv_snap, {"t_long": t_long, "t_short": t_short, "beta": beta, "idio": idio, "rv": rv}


def compute_target_portfolio(
    ckpt_path: Path,
    bar_ts: pd.Timestamp,
    spot: np.ndarray,
    x_snap: np.ndarray,
    rv_snap: np.ndarray,
    sig: Dict[str, np.ndarray],
    state: Dict,
    device: torch.device,
) -> Tuple[np.ndarray, Dict]:
    payload = torch.load(ckpt_path, map_location=device, weights_only=False)
    model = AssetTimeRGFFTFlow(**payload["model_config"], use_spectral_rg=True).to(device)
    model.load_state_dict(payload["state_dict"])
    model.eval()

    with torch.no_grad():
        sims = model.sample_trajectories(
            torch.from_numpy(x_snap).to(device),
            torch.from_numpy(rv_snap).to(device),
            num_samples=1024,
        )[0].cpu().numpy()  # (1024, 10, 12)

    s1 = sims[:, :, 0]        # (1024, 10)
    s24 = sims.sum(axis=-1)   # (1024, 10)
    pred_vol = np.maximum(s1.std(axis=0), 1e-5)
    va_sims_ref = np.asarray(payload["va_sims_ref"], dtype=np.float32)

    n_a = len(UNIVERSE)
    cur_ts = np.array(state.get("ts_slots", [0.0] * n_a), dtype=np.float64)
    cur_xs = np.array(state.get("xs_slots", [0.0] * n_a), dtype=np.float64)
    t_long, t_short, idio, beta, rv = sig["t_long"], sig["t_short"], sig["idio"], sig["beta"], sig["rv"]

    for j in range(n_a):
        aligned = (abs(t_long[j]) > 1.25) and (np.sign(t_long[j]) == np.sign(t_short[j])) and (abs(t_short[j]) > 0.60)
        if not aligned:
            cur_ts[j] = 0.0
        else:
            d = float(np.sign(t_long[j]))
            if cur_ts[j] == 0.0 or np.sign(cur_ts[j]) != d:
                cur_ts[j] = d * 0.25 * float(np.clip(rv[0] / (rv[j] + 1e-8), 0.35, 1.15))
    ts_g = float(np.sum(np.abs(cur_ts)))
    w_ts = cur_ts / ts_g if ts_g > 1.0 else cur_ts.copy()

    # Rebalance XSMOM on 00:00 UTC 24h boundary or initial cold start
    if bar_ts.hour == 0 or not state.get("initialized", False):
        alts = idio[1:]
        if (np.max(alts) - np.min(alts)) < 2.30:
            cur_xs[:] = 0.0
        else:
            order = np.argsort(alts)
            los, win = order[:2] + 1, order[-2:] + 1
            nw = np.zeros(n_a, dtype=np.float64)
            iw, il = 1.0 / (rv[win] + 1e-8), 1.0 / (rv[los] + 1e-8)
            nw[win] = +0.42 * (iw / iw.sum())
            nw[los] = -0.42 * (il / il.sum())
            nw[0] = np.clip(-float(np.sum(nw[1:] * beta[1:])), -0.25, 0.25)
            xg = float(np.sum(np.abs(nw)))
            if xg > 1.0:
                nw /= xg
            if np.sum(np.abs(nw - cur_xs)) > 0.25 or np.sum(np.abs(cur_xs)) == 0.0:
                cur_xs = nw

    w_raw = 0.65 * w_ts + 0.55 * cur_xs
    rg = float(np.sum(np.abs(w_raw)))
    if rg > 1.0:
        w_raw /= rg

    prev_raw = np.array(state.get("prev_raw_w", [0.0] * n_a), dtype=np.float64)
    w_final = np.array(state.get("weights", [0.0] * n_a), dtype=np.float64)
    cvar_mult = float(state.get("cvar_mult", 1.0))
    pred_cvar = 0.0

    if rg < 1e-6:
        w_final[:] = 0.0
        cvar_mult = 1.0
        cvar_ref = 0.0
    elif np.sum(np.abs(w_raw - prev_raw)) > 1e-5 or not state.get("initialized", False):
        pred_cvar = portfolio_cvar95(s1, w_raw)
        cvar_mult = direction_matched_cvar_scale(w_raw, s1, va_sims_ref)
        cvar_ref = pred_cvar * cvar_mult
        w_final = w_raw * cvar_mult
        fg = float(np.sum(np.abs(w_final)))
        if fg > 1.0:
            w_final /= fg
    else:
        pred_cvar = portfolio_cvar95(s1, w_raw)
        cvar_ref = pred_cvar * cvar_mult

    # Joint 2D flow cross-asset correlation & 24h dispersion forecast
    corr_sim = np.corrcoef(s24.T)
    mean_pair_corr = float((corr_sim.sum() - n_a) / (n_a * (n_a - 1)))
    disp_24h_bps = float(np.median(s24.std(axis=1)) * 1e4)

    diag = {
        "bar_utc": str(bar_ts),
        "pred_vol_2h_bps": (pred_vol * 1e4).round(1).tolist(),
        "pred_24h_q05_pct": (np.percentile(s24, 5, axis=0) * 100.0).round(2).tolist(),
        "pred_24h_q95_pct": (np.percentile(s24, 95, axis=0) * 100.0).round(2).tolist(),
        "mean_24h_pair_corr": round(mean_pair_corr, 3),
        "median_24h_disp_bps": round(disp_24h_bps, 1),
        "portfolio_2h_cvar95_bps": round(pred_cvar * 1e4, 1),
        "cvar_budget_bps": round(cvar_ref * 1e4, 1),
        "cvar_scale_mult": round(cvar_mult, 3),
        "ts_slots": cur_ts.tolist(),
        "xs_slots": cur_xs.tolist(),
        "prev_raw_w": w_raw.tolist(),
    }
    return w_final, diag


def main() -> None:
    parser = argparse.ArgumentParser(description="10-Asset Portfolio Engine powered by 2D Asset x Time RG-FFTFlow")
    parser.add_argument("--source", choices=["local", "coinbase"], default="local")
    parser.add_argument("--checkpoint", type=str, default="checkpoints/asset_time_rg_2h.pt")
    parser.add_argument("--equity-usd", type=float, default=10000.0)
    parser.add_argument("--state-dir", type=str, default="bot_state")
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parent
    ckpt_path = repo_root / args.checkpoint
    state_dir = repo_root / args.state_dir
    state_dir.mkdir(parents=True, exist_ok=True)
    state_file = state_dir / "multi_asset_2d_state.json"
    state = json.loads(state_file.read_text()) if state_file.exists() else {"initialized": False}

    dfs_2h = (
        fetch_coinbase_10asset_2h()
        if args.source == "coinbase"
        else load_local_10asset_2h(repo_root.parent / "quant_lab" / "data")
    )
    bar_ts, spot, x_snap, rv_snap, sig = build_latest_10asset_snapshot(dfs_2h, lookback=84)
    w_target, diag = compute_target_portfolio(ckpt_path, bar_ts, spot, x_snap, rv_snap, sig, state, select_device())

    print(f"=== 2D Asset x Time RG-FFTFlow Multi-Asset Engine ({diag['bar_utc']}) ===")
    print(
        f"Pred 24h Cross-Corr: {diag['mean_24h_pair_corr']:.3f} | 24h Dispersion: {diag['median_24h_disp_bps']:.1f} bps | "
        f"Book 2h CVaR95: {diag['portfolio_2h_cvar95_bps']:.1f} / {diag['cvar_budget_bps']:.1f} bps (Scale {diag['cvar_scale_mult']:.2f}x)"
    )
    print(f"{'Asset':<10} {'Spot ($)':>10} {'t_7d':>7} {'t_24h':>7} {'IdioZ':>7} {'Vol2h(bp)':>10} {'24h [q05,q95]':>17} {'Weight':>8} {'Target ($)':>11}")
    for j, pair in enumerate(UNIVERSE):
        q_rng = f"[{diag['pred_24h_q05_pct'][j]:+5.1f}%,{diag['pred_24h_q95_pct'][j]:+5.1f}%]"
        notional = w_target[j] * args.equity_usd
        print(
            f"{pair:<10} {spot[j]:10.4f} {sig['t_long'][j]:+7.2f} {sig['t_short'][j]:+7.2f} "
            f"{sig['idio'][j]:+7.2f} {diag['pred_vol_2h_bps'][j]:10.1f} {q_rng:>17} {w_target[j]:+8.3f} {notional:+11.2f}"
        )
    gross = float(np.sum(np.abs(w_target)))
    net = float(np.sum(w_target))
    print(f"Portfolio Gross Exposure: {gross*100:.1f}% | Net Exposure: {net*100:+.1f}% | Cash Reserve: {(1.0-gross)*100:.1f}%")

    new_state = {"initialized": True, "weights": w_target.tolist(), **diag}
    state_file.write_text(json.dumps(new_state, indent=2))


if __name__ == "__main__":
    main()
