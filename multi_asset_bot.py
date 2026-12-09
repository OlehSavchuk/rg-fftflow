"""Bot #2 (`Model M6`): Flow-Free 10-Asset Portfolio Engine via Skew-Preserving Co-Shifted Schmitt-Trigger DMN.

Replaces the heavy 319k-param 2D Flow Monte Carlo sizer with `checkpoints/m6_10coin_dmn_2h.pt`
(~24 KB 3-seed x 871-param `CostAwareRegimeDMN` ensemble trained on Skew-Preserving Price-Volume
Co-Shifted Group-Delay Surrogates: +84.27% strictly OOS 2024-2026, Sharpe 0.90, Calmar 0.94;
or `--engine m7` Hierarchical 50% A3-BTC + 50% M6: +73.54% OOS, Sharpe 1.05, Calmar 1.15).

Supports:
  - `--source coinbase` (default for daemon) and `--source local` (offline CSV verification)
  - Persistent Independent Entry-Locked Volatility-Parity Slots (`bot_state/multi_asset_m6_state.json`)
  - Paper equity accounting, `-15%` max-drawdown kill-switch, CSV trade ledger, and `--loop` 2h UTC daemon.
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
from quant_lab.deep_regime_nn import CostAwareRegimeDMN
from quant_lab.stage1_multi_asset import UNIVERSE, compute_causal_panel_signals
from trading_bot import resample_completed_bars


def fetch_coinbase_10asset_2h(min_hours: int = 560) -> Dict[str, pd.DataFrame]:
    """Fetches completed 1h candles for all 10 universe pairs from Coinbase and resamples strictly closed 2h bars."""
    sess = requests.Session()
    sess.headers.update({"User-Agent": "M6-MultiAsset-DMN-Bot/2.0"})
    now_utc = datetime.now(timezone.utc)
    end_hr = now_utc.replace(minute=0, second=0, microsecond=0) - timedelta(hours=1)
    step = 295
    n_calls = (min_hours + step - 1) // step
    out: Dict[str, pd.DataFrame] = {}

    for pair in UNIVERSE:
        url = f"https://api.exchange.coinbase.com/products/{pair}/candles"
        rows = []
        cur_end = end_hr
        for _ in range(n_calls):
            cur_start = cur_end - timedelta(hours=step)
            resp = sess.get(url, params={"start": cur_start.strftime("%Y-%m-%dT%H:%M:%SZ"), "end": cur_end.strftime("%Y-%m-%dT%H:%M:%SZ"), "granularity": 3600}, timeout=15)
            resp.raise_for_status()
            batch = resp.json()
            if not batch:
                break
            rows.extend(batch)
            cur_end = cur_start - timedelta(hours=1)
            time.sleep(0.04)
        df = pd.DataFrame(rows, columns=["timestamp", "low", "high", "open", "close", "volume"])
        df = df.drop_duplicates("timestamp").sort_values("timestamp").reset_index(drop=True)
        df["datetime"] = pd.to_datetime(df["timestamp"] + 3600, unit="s", utc=True)
        out[pair] = resample_completed_bars(df[["datetime", "open", "high", "low", "close", "volume"]], "2h")
    return out


def load_local_10asset_2h(data_dir: Path, tail_hours: int = 580) -> Dict[str, pd.DataFrame]:
    out: Dict[str, pd.DataFrame] = {}
    for pair in UNIVERSE:
        p = data_dir / f"{pair.lower().replace('-', '_')}_1h.csv"
        df_1h = pd.read_csv(p, parse_dates=["datetime"]).tail(tail_hours)
        out[pair] = resample_completed_bars(df_1h, "2h")
    return out


def build_10asset_12ch_dmn_panel(
    dfs_2h: Dict[str, pd.DataFrame], lookback: int = 84
) -> Tuple[pd.DatetimeIndex, np.ndarray, np.ndarray, Dict[str, np.ndarray]]:
    """Builds causal `(M, 10, 12)` DMN feature tensor, latest spot `(10,)`, and signal dict."""
    btc_idx = pd.DatetimeIndex(dfs_2h[UNIVERSE[0]].drop_duplicates("datetime").sort_values("datetime")["datetime"])
    if len(btc_idx) < lookback + 40:
        raise RuntimeError(f"Need >= {lookback + 40} aligned 2h bars, got {len(btc_idx)}.")

    n_tot, n_a = len(btc_idx), len(UNIVERSE)
    closes = np.zeros((n_tot, n_a), dtype=np.float64)
    opens = np.zeros_like(closes)
    highs = np.zeros_like(closes)
    lows = np.zeros_like(closes)
    vols = np.zeros_like(closes)

    for j, pair in enumerate(UNIVERSE):
        d = dfs_2h[pair].drop_duplicates("datetime").sort_values("datetime").set_index("datetime").reindex(btc_idx)
        d["close"] = d["close"].ffill().bfill()
        for c in ("open", "high", "low"):
            d[c] = d[c].fillna(d["close"])
        d["volume"] = np.maximum(d["volume"].fillna(0.0).to_numpy(dtype=np.float64), 0.0)
        closes[:, j] = d["close"].to_numpy(dtype=np.float64)
        opens[:, j] = d["open"].to_numpy(dtype=np.float64)
        highs[:, j] = d["high"].to_numpy(dtype=np.float64)
        lows[:, j] = d["low"].to_numpy(dtype=np.float64)
        vols[:, j] = d["volume"].to_numpy(dtype=np.float64)

    rets = np.zeros_like(closes)
    rets[1:] = np.diff(np.log(np.maximum(closes, 1e-8)), axis=0)
    # Pad 1 dummy future row with horizon=1 so `valid_t` includes exact latest closed bar `n_tot - 1`
    sig = compute_causal_panel_signals(np.vstack([rets, np.zeros((1, n_a))]), lookback=lookback, horizon=1)
    vt = sig["valid_t"]

    t_6h, t_3d, t_14d = np.zeros_like(rets), np.zeros_like(rets), np.zeros_like(rets)
    macd, v_surge, rng_exp, body_conv = (np.zeros_like(rets) for _ in range(4))
    for j in range(n_a):
        r_s = pd.Series(rets[:, j])
        rv_s = np.maximum(np.sqrt(r_s.pow(2).rolling(84, min_periods=12).mean().bfill().to_numpy() + 1e-10), 1e-5)
        rn_s = pd.Series(np.clip(rets[:, j] / rv_s, -10.0, 10.0))
        t_6h[:, j] = rn_s.rolling(3, min_periods=1).sum().to_numpy() / np.sqrt(3.0)
        t_3d[:, j] = rn_s.rolling(36, min_periods=6).sum().to_numpy() / np.sqrt(36.0)
        t_14d[:, j] = rn_s.rolling(168, min_periods=24).sum().to_numpy() / np.sqrt(168.0)
        macd[:, j] = (r_s.ewm(span=12, adjust=False).mean() - r_s.ewm(span=48, adjust=False).mean()).to_numpy() / rv_s * np.sqrt(12.0)
        lv = pd.Series(np.log1p(vols[:, j]))
        v_surge[:, j] = ((lv.ewm(span=6, adjust=False).mean() - lv.rolling(84, min_periods=12).mean().bfill()) / (lv.rolling(84, min_periods=12).std().bfill().fillna(1.0) + 1e-4)).to_numpy()
        hl = np.log(np.maximum(highs[:, j], lows[:, j]) / np.maximum(lows[:, j], 1e-8))
        rng_exp[:, j] = pd.Series(hl).ewm(span=12, adjust=False).mean().to_numpy() / rv_s - 1.2
        body = (closes[:, j] - opens[:, j]) / (np.maximum(highs[:, j] - lows[:, j], 0.0) + 1e-8 * closes[:, j])
        body_conv[:, j] = pd.Series(body).rolling(12, min_periods=2).mean().fillna(0.0).to_numpy() * 2.5

    btc_7d = np.broadcast_to(sig["t_long"][:, 0:1], sig["t_long"].shape)
    btc_24h = np.broadcast_to(sig["t_short"][:, 0:1], sig["t_short"].shape)
    feats = np.stack([t_6h[vt], sig["t_short"], t_3d[vt], sig["t_long"], t_14d[vt], macd[vt], v_surge[vt], rng_exp[vt], body_conv[vt], btc_7d, btc_24h, sig["idio_score"]], axis=-1)
    return btc_idx[vt], closes[-1], np.clip(feats, -6.0, 6.0).astype(np.float32), sig


def _rollout_dmn_hysteresis(ckpt_path: Path, f_seq_np: np.ndarray) -> Tuple[np.ndarray, float]:
    """Rolls out 3-seed CostAwareRegimeDMN checkpoint over `(W, N_a, 12)` and applies hysteresis lock."""
    payload = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    f_seq = torch.from_numpy(f_seq_np)
    preds = []
    for sd_state in payload["state_dicts"]:
        m = CostAwareRegimeDMN(
            in_dim=int(payload.get("in_dim", 12)),
            hidden=int(payload.get("hidden", 24)),
            dropout=float(payload.get("dropout", 0.15)),
            symmetric=False,
        )
        m.load_state_dict(sd_state)
        m.eval()
        with torch.no_grad():
            preds.append(m.rollout(f_seq, soft=False).cpu().numpy())
    ens = np.mean(preds, axis=0)
    out = np.zeros_like(ens, dtype=np.float64)
    cur = np.zeros(ens.shape[1], dtype=np.float64)
    for i in range(len(ens)):
        cand = np.where(np.abs(ens[i]) < 0.14, 0.0, ens[i])
        cur = np.where((cand != 0.0) & (np.abs(cand - cur) < 0.09), cur, cand)
        out[i] = cur
    return out, float(payload.get("ref_btc_vol", 0.008))


def step_independent_slots(clean_a_row: np.ndarray, vr_row: np.ndarray, prev_slots: np.ndarray) -> np.ndarray:
    """Single-bar Independent Entry-Locked Inverse-Volatility Slot update (zero cross-coin churn)."""
    cur = prev_slots.astype(np.float64).copy()
    n_a = len(cur)
    for j in range(n_a):
        if clean_a_row[j] == 0.0 or (cur[j] != 0.0 and np.sign(cur[j]) != np.sign(clean_a_row[j])):
            cur[j] = 0.0
    cands = [(abs(float(clean_a_row[j])), j, float(np.sign(clean_a_row[j]))) for j in range(n_a) if clean_a_row[j] != 0.0 and cur[j] == 0.0]
    cands.sort(reverse=True)
    for mag, j, d in cands:
        free_cap = 1.0 - float(np.sum(np.abs(cur)))
        if free_cap < 0.08:
            break
        cur[j] = d * min(0.28 * float(vr_row[j]) * min(mag, 1.0), free_cap)
    return cur


def sample_latest_2d_flow_step1(
    repo_root: Path, dfs_2h: Dict[str, pd.DataFrame], rv_latest: np.ndarray, num_samples: int = 384
) -> Tuple[np.ndarray, np.ndarray]:
    """Samples `(num_samples, 10)` joint next-2h returns from `checkpoints/asset_time_rg_2h.pt`."""
    ckpt_2d = repo_root / "checkpoints" / "asset_time_rg_2h.pt"
    if not ckpt_2d.exists():
        raise FileNotFoundError(f"Missing {ckpt_2d}; run `python quant_lab/stage2_asset_time_flow.py` first.")
    btc_idx = pd.DatetimeIndex(dfs_2h[UNIVERSE[0]].drop_duplicates("datetime").sort_values("datetime")["datetime"])
    x_latest = []
    for pair in UNIVERSE:
        d = dfs_2h[pair].drop_duplicates("datetime").sort_values("datetime").set_index("datetime").reindex(btc_idx)
        d["close"] = d["close"].ffill().bfill()
        for c in ("open", "high", "low"):
            d[c] = d[c].fillna(d["close"])
        d["volume"] = np.maximum(d["volume"].fillna(0.0).to_numpy(dtype=np.float64), 0.0)
        sub = d.reset_index().rename(columns={"index": "datetime"})
        x_latest.append(np.nan_to_num(build_2h_diurnal_7ch_features(sub, lookback=84, horizon=0)[-1], nan=0.0))

    xb = torch.from_numpy(np.stack(x_latest, axis=0)[None, ...].astype(np.float32))  # (1, 10, 84, 7)
    vb = torch.from_numpy(rv_latest[None, :, None].astype(np.float32))  # (1, 10, 1)
    payload = torch.load(ckpt_2d, map_location="cpu", weights_only=False)
    model = AssetTimeRGFFTFlow(**payload["model_config"])
    model.load_state_dict(payload["state_dict"])
    model.eval()
    with torch.no_grad():
        sims_s1 = model.sample_trajectories(xb, vb, num_samples=num_samples)[:, :, :, 0].squeeze(0).cpu().numpy()
    return sims_s1, np.asarray(payload["va_sims_ref"], dtype=np.float32)


def cvar95_direction_scale(weights: np.ndarray, sims_row: np.ndarray, va_sims_ref: np.ndarray) -> float:
    """Direction-matched 2D Flow `CVaR_95` tail-risk multiplier in `[0.50, 1.02]`."""
    pnl = sims_row @ weights
    k = max(int(len(pnl) * 0.05), 1)
    pred_cvar = float(max(-np.partition(pnl, k - 1)[:k].mean(), 1e-6))
    pnl_va = va_sims_ref @ weights
    kv = max(int(pnl_va.shape[1] * 0.05), 1)
    va_cvars = -np.partition(pnl_va, kv - 1, axis=1)[:, :kv].mean(axis=1)
    ref_cvar = float(max(np.percentile(va_cvars, 40), 1e-6))
    return float(np.clip(ref_cvar / pred_cvar, 0.50, 1.02))


def infer_m6_portfolio(
    repo_root: Path,
    dfs_2h: Dict[str, pd.DataFrame],
    engine: str = "m6",
    use_2d_flow: bool = False,
    prev_slots: List[float] | None = None,
    prev_base_w: List[float] | None = None,
    prev_cvar_mult: float = 1.0,
    is_new_bar: bool = True,
    long_only: bool = False,
    warmup_bars: int = 96,
    precomputed_2d: Tuple[np.ndarray, np.ndarray] | None = None,
) -> Dict[str, object]:
    """Computes M6/M7 10-coin target weights with optional entry-locked 2D RG-FFTFlow CVaR_95 tail sizing."""
    m6_ckpt = repo_root / "checkpoints" / "m6_10coin_dmn_2h.pt"
    if not m6_ckpt.exists():
        raise FileNotFoundError(f"Missing {m6_ckpt}; run `python train_m6_bot_model.py` first.")

    ts_idx, spot_10, feats, sig = build_10asset_12ch_dmn_panel(dfs_2h, lookback=84)
    f_win = feats[-warmup_bars:]
    act_m6, ref_vol = _rollout_dmn_hysteresis(m6_ckpt, f_win)
    rv_win = sig["rv"][-len(act_m6) :]
    vr_win = np.clip(ref_vol / (rv_win + 1e-8), 0.35, 1.15)
    clean_m6 = np.where(np.abs(act_m6) < 0.14, 0.0, act_m6)

    if prev_slots is None or len(prev_slots) != len(UNIVERSE):
        slots = np.zeros(len(UNIVERSE), dtype=np.float64)
        for i in range(len(clean_m6)):
            slots = step_independent_slots(clean_m6[i], vr_win[i], slots)
    elif is_new_bar:
        slots = step_independent_slots(clean_m6[-1], vr_win[-1], np.asarray(prev_slots, dtype=np.float64))
    else:
        slots = np.asarray(prev_slots, dtype=np.float64)

    w_base = slots.copy()
    a3_btc_w = 0.0
    if engine == "m7":
        a3_ckpt = repo_root / "checkpoints" / "a3_coherent_dmn_2h.pt"
        act_a3, _ = _rollout_dmn_hysteresis(a3_ckpt, f_win[:, 0:1, :])
        a3_btc_w = 0.0 if abs(float(act_a3[-1, 0])) < 0.12 else float(np.clip(act_a3[-1, 0], -1.0, 1.0))
        w_a3 = np.zeros(len(UNIVERSE), dtype=np.float64)
        w_a3[0] = a3_btc_w
        w_raw = 0.50 * w_a3 + 0.50 * slots
        w_base = w_raw / max(1.0, float(np.sum(np.abs(w_raw))))

    cvar_mult = 1.0
    w_tgt = w_base.copy()
    if use_2d_flow:
        if float(np.sum(np.abs(w_base))) < 1e-6:
            cvar_mult = 1.0
        elif prev_base_w is None or len(prev_base_w) != len(UNIVERSE) or float(np.sum(np.abs(w_base - np.asarray(prev_base_w)))) > 0.03:
            sims_row, va_ref = precomputed_2d if precomputed_2d is not None else sample_latest_2d_flow_step1(repo_root, dfs_2h, sig["rv"][-1])
            cvar_mult = cvar95_direction_scale(w_base, sims_row, va_ref)
        else:
            cvar_mult = float(prev_cvar_mult)
        w_sc = w_base * cvar_mult
        g_sc = float(np.sum(np.abs(w_sc)))
        w_tgt = w_sc / g_sc if g_sc > 1.0 else w_sc

    if long_only:
        w_tgt = np.maximum(w_tgt, 0.0)

    eng_lbl = f"{engine.upper()}+2DFlow" if use_2d_flow else f"{engine.upper()}-FlowFree"
    return {
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "bar_close_utc": str(ts_idx[-1]),
        "engine": eng_lbl,
        "spots": [float(x) for x in spot_10],
        "t_long_7d": [float(x) for x in sig["t_long"][-1]],
        "t_short_24h": [float(x) for x in sig["t_short"][-1]],
        "idio_z": [float(x) for x in sig["idio_score"][-1]],
        "dmn_actions": [round(float(x), 4) for x in clean_m6[-1]],
        "m6_slots": [round(float(x), 4) for x in slots],
        "base_weights": [round(float(x), 4) for x in w_base],
        "cvar_mult": round(float(cvar_mult), 4),
        "a3_btc_weight": round(a3_btc_w, 4),
        "target_weights": [round(float(x), 4) for x in w_tgt],
    }


def load_m6_state(state_dir: Path, capital_usd: float, state_prefix: str = "multi_asset_m6") -> Dict[str, object]:
    state_file = state_dir / f"{state_prefix}_state.json"
    if state_file.exists():
        return json.loads(state_file.read_text())
    return {
        "equity_usd": float(capital_usd),
        "peak_equity_usd": float(capital_usd),
        "current_weights": [0.0] * len(UNIVERSE),
        "m6_slots": None,
        "base_weights": None,
        "cvar_mult": 1.0,
        "last_spots": [0.0] * len(UNIVERSE),
        "last_bar_utc": "",
        "total_fees_usd": 0.0,
        "rebalances_count": 0,
        "halted": False,
    }


def update_m6_paper_state(
    state_dir: Path,
    st: Dict[str, object],
    dec: Dict[str, object],
    fee_bps: float,
    state_prefix: str = "multi_asset_m6",
    max_dd_kill_pct: float = 15.0,
) -> Dict[str, object]:
    """Marks 10-asset paper portfolio to market, enforces -15% MaxDD kill-switch, and logs CSV rebalances."""
    state_dir.mkdir(parents=True, exist_ok=True)
    state_file = state_dir / f"{state_prefix}_state.json"
    ledger_file = state_dir / f"{state_prefix}_trades.csv"

    eq = float(st["equity_usd"])
    prev_w = np.asarray(st["current_weights"], dtype=np.float64)
    prev_px = np.asarray(st["last_spots"], dtype=np.float64)
    cur_px = np.asarray(dec["spots"], dtype=np.float64)

    if st["last_bar_utc"] and st["last_bar_utc"] != dec["bar_close_utc"] and np.all(prev_px > 0.0):
        eq *= 1.0 + float(np.sum(prev_w * ((cur_px - prev_px) / prev_px)))

    peak_eq = max(float(st["peak_equity_usd"]), eq)
    dd_pct = (peak_eq - eq) / max(peak_eq, 1e-8) * 100.0
    halted = bool(st.get("halted", False)) or (dd_pct >= max_dd_kill_pct)
    tgt_w = np.zeros(len(UNIVERSE), dtype=np.float64) if halted else np.asarray(dec["target_weights"], dtype=np.float64)

    turn = float(np.sum(np.abs(tgt_w - prev_w)))
    if turn > 0.02:
        fee_usd = eq * turn * (fee_bps * 1e-4)
        eq -= fee_usd
        st["current_weights"] = [round(float(x), 4) for x in tgt_w]
        st["total_fees_usd"] = round(float(st["total_fees_usd"]) + fee_usd, 4)
        st["rebalances_count"] = int(st["rebalances_count"]) + 1
        write_hdr = not ledger_file.exists()
        with ledger_file.open("a", newline="") as fp:
            w = csv.writer(fp)
            if write_hdr:
                w.writerow(["timestamp_utc", "bar_close_utc", "engine", "turnover_l1", "gross_exp", "net_exp", "fee_usd", "equity_usd"])
            w.writerow([dec["timestamp_utc"], dec["bar_close_utc"], dec["engine"], round(turn, 4), round(float(np.sum(np.abs(tgt_w))), 4), round(float(np.sum(tgt_w)), 4), round(fee_usd, 4), round(eq, 2)])

    st.update({"equity_usd": round(eq, 2), "peak_equity_usd": round(peak_eq, 2), "drawdown_pct": round(dd_pct, 3), "m6_slots": [0.0] * len(UNIVERSE) if halted else dec["m6_slots"], "base_weights": [0.0] * len(UNIVERSE) if halted else dec.get("base_weights"), "cvar_mult": 1.0 if halted else float(dec.get("cvar_mult", 1.0)), "last_spots": [float(x) for x in cur_px], "last_bar_utc": dec["bar_close_utc"], "halted": halted, "latest_decision": dec})
    state_file.write_text(json.dumps(st, indent=2))
    return st


def print_m6_report(dec: Dict[str, object], st: Dict[str, object], title: str = "Bot #2") -> None:
    eq = float(st["equity_usd"])
    w = np.asarray(st["current_weights"], dtype=np.float64)
    gross = float(np.sum(np.abs(w)))
    net = float(np.sum(w))
    print(f"\n=== {title} [{dec['engine']} | CVaR_Mult={dec.get('cvar_mult', 1.0):.3f}] @ {dec['bar_close_utc']} ===")
    print(f"{'Asset':<10} {'Spot ($)':>11} {'t_7d':>7} {'t_24h':>7} {'IdioZ':>7} {'DMN_Act':>8} {'M6_Slot':>8} {'Weight':>8} {'Target ($)':>11}")
    print("-" * 86)
    for j, pair in enumerate(UNIVERSE):
        px = dec["spots"][j]
        t7 = dec["t_long_7d"][j]
        t24 = dec["t_short_24h"][j]
        iz = dec["idio_z"][j]
        da = dec["dmn_actions"][j]
        sl = dec["m6_slots"][j]
        wj = float(w[j])
        print(f"{pair:<10} {px:11.3f} {t7:+7.2f} {t24:+7.2f} {iz:+7.2f} {da:+8.3f} {sl:+8.3f} {wj:+7.2%} {wj * eq:+11.2f}")
    print("-" * 86)
    print(f"Gross={gross:.2%} | Net={net:+.2%} | Cash={max(0.0, 1.0 - gross):.2%} | PaperEq=${eq:,.2f} (DD={st['drawdown_pct']:.2f}%, Fees=${st['total_fees_usd']:.2f})")


def main() -> None:
    parser = argparse.ArgumentParser(description="10-Coin Co-Shifted DMN Portfolio Bot (M6 / M7 + optional 2D RG-FFTFlow CVaR_95)")
    parser.add_argument("--source", choices=["coinbase", "local"], default="coinbase")
    parser.add_argument("--engine", choices=["m6", "m7"], default="m6", help="m6=10-coin Co-Shifted DMN; m7=50%% A3-BTC + 50%% M6")
    parser.add_argument("--use-2d-flow", action="store_true", help="Enable entry-locked 2D RG-FFTFlow CVaR_95 tail sizing")
    parser.add_argument("--state-prefix", default="multi_asset_m6", help="Prefix for JSON state and CSV ledger files")
    parser.add_argument("--capital-usd", type=float, default=10000.0)
    parser.add_argument("--fee-bps", type=float, default=3.0)
    parser.add_argument("--long-only", action="store_true")
    parser.add_argument("--data-dir", default="", help="Optional override for local 1h CSV directory")
    parser.add_argument("--state-dir", default="bot_state")
    parser.add_argument("--loop", action="store_true", help="Poll continuously after each 2h UTC candle close")
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parent
    state_dir = repo_root / args.state_dir
    local_dir = Path(args.data_dir) if args.data_dir else (repo_root.parent / "quant_lab" / "data")
    if not local_dir.exists():
        local_dir = repo_root / "data"

    while True:
        try:
            dfs_2h = fetch_coinbase_10asset_2h(min_hours=560) if args.source == "coinbase" else load_local_10asset_2h(local_dir)
            st = load_m6_state(state_dir, args.capital_usd, state_prefix=args.state_prefix)
            last_closed = str(dfs_2h[UNIVERSE[0]]["datetime"].iloc[-1])
            is_new = (st["last_bar_utc"] != last_closed)
            dec = infer_m6_portfolio(
                repo_root, dfs_2h, engine=args.engine, use_2d_flow=args.use_2d_flow,
                prev_slots=st.get("m6_slots"), prev_base_w=st.get("base_weights"),  # type: ignore[arg-type]
                prev_cvar_mult=float(st.get("cvar_mult", 1.0)), is_new_bar=is_new, long_only=args.long_only,  # type: ignore[arg-type]
            )
            st = update_m6_paper_state(state_dir, st, dec, fee_bps=args.fee_bps, state_prefix=args.state_prefix)
            print_m6_report(dec, st, title=args.state_prefix)
        except Exception as exc:
            print(f"[M6-BOT ERROR] {exc}")
            if not args.loop:
                raise
        if not args.loop:
            break
        now_s = int(time.time())
        sleep_s = max(7200 - (now_s % 7200) + 25, 30)
        print(f"  Sleeping {sleep_s}s until next 2h UTC candle close...")
        time.sleep(sleep_s)


if __name__ == "__main__":
    main()





