"""Bot #3 (`A3`): Standalone Flow-Free BTC Execution Engine via Coherent Group-Delay Schmitt-Trigger DMN.

Loads `checkpoints/a3_coherent_dmn_2h.pt` (3-seed x 871-param `CostAwareRegimeDMN` ensemble, ~15 KB,
zero normalizing flow required) trained on Coherent Group-Delay Dispersion Surrogates (`DC = 0`).
Supports:
  - `--source coinbase` (default): Live completed 2h UTC Coinbase candles & real-time bid/ask spread
  - `--source local`: Offline replay / smoke-test on `data/btc_1h_coinbase.csv` (or `quant_lab/data/btc_usd_1h.csv`)
  - `--mode paper` (default): Persistent state (`bot_state/a3_dmn_paper_state.json`) & CSV ledger (`bot_state/a3_dmn_trades.csv`)
  - `--mode live --confirm-live`: CCXT Perps/Spot execution with `-15%` max-drawdown kill-switch
  - `--loop`: Continuous 24/7 daemon polling every completed 2-hour UTC bar close.
"""

from __future__ import annotations

import argparse
import csv
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import json
from pathlib import Path
import time
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch

from quant_lab.deep_regime_nn import CostAwareRegimeDMN
from trading_bot import fetch_recent_completed_1h_bars, resample_completed_bars


@dataclass
class A3Decision:
    timestamp_utc: str
    bar_close_utc: str
    spot_price: float
    bid: float
    ask: float
    t_long_7d: float
    t_short_24h: float
    t_14d: float
    macd_norm: float
    seed_actions: List[float]
    ensemble_raw: float
    locked_action: float
    target_weight: float
    reason: str


def build_btc_12ch_dmn_features(df_2h: pd.DataFrame, lookback: int = 84) -> Tuple[pd.DatetimeIndex, np.ndarray, np.ndarray]:
    """Computes exact 12-channel causal `(M, 1, 12)` DMN feature tensor on `BTC-USD` 2h candles."""
    d = df_2h.drop_duplicates("datetime").sort_values("datetime").reset_index(drop=True)
    if len(d) < lookback + 40:
        raise RuntimeError(f"Need >= {lookback + 40} completed 2h bars, got {len(d)}.")
    cl = d["close"].to_numpy(dtype=np.float64)
    op = d["open"].to_numpy(dtype=np.float64)
    hi = d["high"].to_numpy(dtype=np.float64)
    lo = d["low"].to_numpy(dtype=np.float64)
    vol = np.maximum(d["volume"].to_numpy(dtype=np.float64), 0.0)

    rets = np.zeros_like(cl)
    rets[1:] = np.diff(np.log(cl))
    valid_t = np.arange(lookback, len(d))
    past_idx = valid_t[:, None] + np.arange(-lookback + 1, 1)[None, :]
    r_win = rets[past_idx]
    rv_84 = np.maximum(np.sqrt(np.mean(r_win**2, axis=1) + 1e-10), 1e-5)
    r_win_std = np.clip(r_win / rv_84[:, None], -10.0, 10.0)
    t_long = r_win_std.sum(axis=1) / np.sqrt(float(lookback))
    t_short = r_win_std[:, -12:].sum(axis=1) / np.sqrt(12.0)

    r_s = pd.Series(rets)
    rv_s = np.maximum(np.sqrt(r_s.pow(2).rolling(84, min_periods=12).mean().bfill().to_numpy() + 1e-10), 1e-5)
    rn_s = pd.Series(np.clip(rets / rv_s, -10.0, 10.0))
    t_6h = (rn_s.rolling(3, min_periods=1).sum().to_numpy() / np.sqrt(3.0))[valid_t]
    t_3d = (rn_s.rolling(36, min_periods=6).sum().to_numpy() / np.sqrt(36.0))[valid_t]
    t_14d = (rn_s.rolling(168, min_periods=24).sum().to_numpy() / np.sqrt(168.0))[valid_t]
    macd = ((r_s.ewm(span=12, adjust=False).mean() - r_s.ewm(span=48, adjust=False).mean()).to_numpy() / rv_s * np.sqrt(12.0))[valid_t]

    lv = pd.Series(np.log1p(vol))
    v_surge = (((lv.ewm(span=6, adjust=False).mean() - lv.rolling(84, min_periods=12).mean().bfill()) / (lv.rolling(84, min_periods=12).std().bfill().fillna(1.0) + 1e-4)).to_numpy())[valid_t]
    hl = np.log(np.maximum(hi, lo) / np.maximum(lo, 1e-8))
    rng_exp = (pd.Series(hl).ewm(span=12, adjust=False).mean().to_numpy() / rv_s - 1.2)[valid_t]
    body = (cl - op) / (np.maximum(hi - lo, 0.0) + 1e-8 * cl)
    body_conv = (pd.Series(body).rolling(12, min_periods=2).mean().fillna(0.0).to_numpy() * 2.5)[valid_t]

    feats = np.stack([t_6h, t_short, t_3d, t_long, t_14d, macd, v_surge, rng_exp, body_conv, t_long, t_short, np.zeros_like(t_long)], axis=-1)
    feats_f32 = np.clip(feats, -6.0, 6.0).astype(np.float32)[:, None, :]  # (M, 1, 12)
    return pd.DatetimeIndex(pd.to_datetime(d["datetime"].iloc[valid_t], utc=True)), cl[valid_t], feats_f32


def infer_a3_decision(
    ckpt_path: Path,
    df_2h: pd.DataFrame,
    bid_ask: Tuple[float, float],
    max_leverage: float = 1.0,
    long_only: bool = False,
    warmup_bars: int = 96,
) -> A3Decision:
    """Runs 3-seed Coherent Group-Delay Schmitt-Trigger rollout with causal warmup and hysteresis lock."""
    payload = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    ts_idx, closes, feats = build_btc_12ch_dmn_features(df_2h, lookback=84)
    f_seq = torch.from_numpy(feats[-warmup_bars:])

    seed_seqs = []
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
            seed_seqs.append(m.rollout(f_seq, soft=False).squeeze(-1).numpy())

    ens_seq = np.mean(seed_seqs, axis=0)
    cur = 0.0
    for val in ens_seq:
        cand = 0.0 if abs(float(val)) < 0.14 else float(val)
        if cand != 0.0 and abs(cand - cur) < 0.09:
            continue
        cur = cand

    w_raw = 0.0 if abs(cur) < 0.12 else float(np.clip(cur, -1.0, 1.0)) * max_leverage
    if long_only and w_raw < 0.0:
        w_target = 0.0
        reason = f"Long-only spot filter blocked short ({w_raw:+.2f} -> 0.00)"
    else:
        w_target = float(np.clip(w_raw, -max_leverage, max_leverage))
        reason = "Cash (Schmitt-trigger deadband)" if abs(w_target) < 1e-6 else f"Active A3 regime ({w_target:+.2f}x)"

    last_f = feats[-1, 0]
    return A3Decision(
        timestamp_utc=datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        bar_close_utc=str(ts_idx[-1]),
        spot_price=float(closes[-1]),
        bid=float(bid_ask[0]),
        ask=float(bid_ask[1]),
        t_long_7d=float(last_f[3]),
        t_short_24h=float(last_f[1]),
        t_14d=float(last_f[4]),
        macd_norm=float(last_f[5]),
        seed_actions=[round(float(s[-1]), 4) for s in seed_seqs],
        ensemble_raw=round(float(ens_seq[-1]), 4),
        locked_action=round(float(cur), 4),
        target_weight=round(w_target, 4),
        reason=reason,
    )


def update_a3_paper_state(
    state_dir: Path, decision: A3Decision, capital_usd: float, fee_bps: float, max_dd_kill_pct: float = 15.0
) -> Dict[str, object]:
    """Updates persistent A3 paper portfolio state (`a3_dmn_paper_state.json`) & trade CSV ledger."""
    state_dir.mkdir(parents=True, exist_ok=True)
    state_file = state_dir / "a3_dmn_paper_state.json"
    ledger_file = state_dir / "a3_dmn_trades.csv"

    if state_file.exists():
        st = json.loads(state_file.read_text())
    else:
        st = {
            "equity_usd": float(capital_usd),
            "peak_equity_usd": float(capital_usd),
            "current_weight": 0.0,
            "last_price": decision.spot_price,
            "last_bar_utc": "",
            "total_fees_usd": 0.0,
            "trades_count": 0,
            "halted": False,
        }

    eq = float(st["equity_usd"])
    prev_w = float(st["current_weight"])
    prev_px = float(st["last_price"])

    if st["last_bar_utc"] and st["last_bar_utc"] != decision.bar_close_utc and prev_px > 0.0:
        eq *= 1.0 + prev_w * ((decision.spot_price - prev_px) / prev_px)

    peak_eq = max(float(st["peak_equity_usd"]), eq)
    dd_pct = (peak_eq - eq) / max(peak_eq, 1e-8) * 100.0
    halted = bool(st.get("halted", False)) or (dd_pct >= max_dd_kill_pct)
    tgt_w = 0.0 if halted else decision.target_weight

    dw = abs(tgt_w - prev_w)
    half_spread_rate = max(decision.ask - decision.bid, 0.0) / max(2.0 * decision.spot_price, 1e-8)
    fee_usd = 0.0
    if dw > 0.02:
        fee_usd = eq * dw * (fee_bps * 1e-4 + half_spread_rate)
        eq -= fee_usd
        st["current_weight"] = tgt_w
        st["total_fees_usd"] = round(float(st["total_fees_usd"]) + fee_usd, 4)
        st["trades_count"] = int(st["trades_count"]) + 1
        write_hdr = not ledger_file.exists()
        with ledger_file.open("a", newline="") as fp:
            w = csv.writer(fp)
            if write_hdr:
                w.writerow(["timestamp_utc", "bar_close_utc", "spot_usd", "prev_w", "new_w", "fee_usd", "equity_usd", "reason"])
            w.writerow([decision.timestamp_utc, decision.bar_close_utc, round(decision.spot_price, 2), round(prev_w, 4), round(tgt_w, 4), round(fee_usd, 4), round(eq, 2), decision.reason])

    st.update({"equity_usd": round(eq, 2), "peak_equity_usd": round(peak_eq, 2), "drawdown_pct": round(dd_pct, 3), "last_price": decision.spot_price, "last_bar_utc": decision.bar_close_utc, "halted": halted, "latest_decision": asdict(decision)})
    state_file.write_text(json.dumps(st, indent=2))
    return st


def load_local_btc_2h(repo_root: Path, tail_hours: int = 560) -> Tuple[pd.DataFrame, Tuple[float, float]]:
    candidates = [
        repo_root / "data" / "btc_1h_coinbase.csv",
        repo_root.parent / "quant_lab" / "data" / "btc_usd_1h.csv",
    ]
    for p in candidates:
        if p.exists():
            df_1h = pd.read_csv(p, parse_dates=["datetime"]).tail(tail_hours)
            df_2h = resample_completed_bars(df_1h, "2h")
            px = float(df_2h["close"].iloc[-1])
            return df_2h, (px * 0.99995, px * 1.00005)
    raise FileNotFoundError("No local BTC 1h CSV found in data/ or ../quant_lab/data/.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Bot #3 (A3): Coherent Group-Delay Schmitt-Trigger DMN BTC Bot")
    parser.add_argument("--source", choices=["coinbase", "local"], default="coinbase")
    parser.add_argument("--mode", choices=["paper", "live"], default="paper")
    parser.add_argument("--confirm-live", action="store_true")
    parser.add_argument("--symbol", default="BTC/USDC:USDC")
    parser.add_argument("--capital-usd", type=float, default=1000.0)
    parser.add_argument("--max-notional-usd", type=float, default=1000.0)
    parser.add_argument("--fee-bps", type=float, default=3.0)
    parser.add_argument("--max-leverage", type=float, default=1.0)
    parser.add_argument("--long-only", action="store_true")
    parser.add_argument("--loop", action="store_true", help="Poll continuously after each 2h UTC bar close")
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parent
    ckpt_path = repo_root / "checkpoints" / "a3_coherent_dmn_2h.pt"
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Missing {ckpt_path}; run `python train_a3_bot_model.py` first.")

    live_broker = None
    if args.mode == "live":
        if not args.confirm_live:
            raise SystemExit("Refusing live orders without `--confirm-live`.")
        from trading_bot import LiveCCXTBroker
        live_broker = LiveCCXTBroker(symbol=args.symbol, max_notional_usd=args.max_notional_usd)

    while True:
        try:
            if args.source == "coinbase":
                df_1h, bid_ask = fetch_recent_completed_1h_bars(min_hours=560)
                df_2h = resample_completed_bars(df_1h, "2h")
            else:
                df_2h, bid_ask = load_local_btc_2h(repo_root)
            dec = infer_a3_decision(ckpt_path, df_2h, bid_ask, max_leverage=args.max_leverage, long_only=args.long_only)
            st = update_a3_paper_state(repo_root / "bot_state", dec, args.capital_usd, args.fee_bps)
            print(
                f"[A3-DMN {dec.bar_close_utc}] BTC=${dec.spot_price:,.2f} | t7d={dec.t_long_7d:+.2f} t24h={dec.t_short_24h:+.2f} | "
                f"Seeds={dec.seed_actions} -> Target={dec.target_weight:+.2f}x | PaperEq=${st['equity_usd']:,.2f} ({dec.reason})"
            )
            if live_broker is not None and not st.get("halted", False):
                print("  [LIVE]", live_broker.execute_decision(dec, dec.bid, dec.ask))  # type: ignore[arg-type]
        except Exception as exc:
            print(f"[A3-DMN ERROR] {exc}")
            if not args.loop:
                raise
        if not args.loop:
            break
        now_s = int(time.time())
        sleep_s = max(7200 - (now_s % 7200) + 20, 30)
        print(f"  Sleeping {sleep_s}s until next 2h UTC candle close...")
        time.sleep(sleep_s)


if __name__ == "__main__":
    main()
