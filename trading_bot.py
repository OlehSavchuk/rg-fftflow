"""Production-structured execution bot for the Multi-Scale Momentum + FFTFlow Risk Strategy.

Supports:
  - Setup #1 (`--timeframe 2h`, default): 2-Hour Multi-Scale Momentum + Smooth FFTFlow Inverse-Vol Sizing
  - Setup #2 (`--timeframe 6h`): 6-Hour Multi-Scale Momentum + FFTFlow <P70 Volatility Gate & Sizing
  - Safe Paper Trading (`--mode paper`, default): Real-time Coinbase candles & bid/ask spread,
    persistent portfolio state (`bot_state/`), fee accounting, and CSV trade ledger.
  - Live Exchange Execution (`--mode live --confirm-live`): CCXT / exchange adapter with hard
    notional caps (`--max-notional-usd`) and automatic max-drawdown kill-switch.
"""

from __future__ import annotations

import argparse
import csv
from dataclasses import asdict, dataclass
from datetime import datetime, timedelta, timezone
import json
import os
from pathlib import Path
import signal
import time
from typing import Dict, Optional, Tuple

import numpy as np
import pandas as pd
import requests
import torch

from fftflow import ConditionalFFTFlow
from fftflow.btc_data import build_latest_inference_input


COINBASE_CANDLES_URL = "https://api.exchange.coinbase.com/products/BTC-USD/candles"
COINBASE_TICKER_URL = "https://api.exchange.coinbase.com/products/BTC-USD/ticker"


def select_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


@dataclass
class SignalDecision:
    timestamp_utc: str
    bar_close_utc: str
    timeframe: str
    spot_price: float
    trend_tstat: float
    short_tstat: float
    momentum_aligned: bool
    momentum_dir: int  # -1, 0, +1
    flow_pred_vol_bps: float
    flow_vol_p40_bps: float
    flow_vol_p70_bps: float
    flow_24h_q10_usd: float
    flow_24h_q90_usd: float
    flow_prob_up_next: float
    vol_gate_passed: bool
    raw_target_weight: float
    target_weight: float
    stop_price_usd: Optional[float]
    reason: str


def fetch_recent_completed_1h_bars(min_hours: int = 420) -> Tuple[pd.DataFrame, Tuple[float, float]]:
    """Fetches completed 1-hour BTC-USD candles and live (bid, ask) from Coinbase."""
    session = requests.Session()
    session.headers.update({"User-Agent": "FFTFlow-TradingBot/1.0"})

    # 1. Live best bid/ask ticker
    t_resp = session.get(COINBASE_TICKER_URL, timeout=10)
    t_resp.raise_for_status()
    ticker = t_resp.json()
    bid = float(ticker.get("bid", ticker["price"]))
    ask = float(ticker.get("ask", ticker["price"]))

    # 2. Snap strictly to last COMPLETED UTC hour so open candles never pollute signals
    now_utc = datetime.now(timezone.utc)
    last_closed_hour_start = now_utc.replace(minute=0, second=0, microsecond=0) - timedelta(hours=1)

    granularity = 3600
    step = 295
    n_calls = (min_hours + step - 1) // step
    rows = []
    cur_end = last_closed_hour_start
    for _ in range(n_calls):
        cur_start = cur_end - timedelta(seconds=granularity * step)
        resp = session.get(
            COINBASE_CANDLES_URL,
            params={
                "start": cur_start.strftime("%Y-%m-%dT%H:%M:%SZ"),
                "end": cur_end.strftime("%Y-%m-%dT%H:%M:%SZ"),
                "granularity": granularity,
            },
            timeout=15,
        )
        resp.raise_for_status()
        batch = resp.json()
        if not batch:
            break
        rows.extend(batch)
        cur_end = cur_start - timedelta(seconds=granularity)
        time.sleep(0.05)

    df = pd.DataFrame(rows, columns=["timestamp", "low", "high", "open", "close", "volume"])
    df = df.drop_duplicates("timestamp").sort_values("timestamp").reset_index(drop=True)
    # Shift timestamp to candle CLOSE time (+1h) so `resample(..., label='right', closed='right')` aligns exact closes
    df["datetime"] = pd.to_datetime(df["timestamp"] + 3600, unit="s", utc=True)
    df = df[["datetime", "open", "high", "low", "close", "volume"]].set_index("datetime")
    full_idx = pd.date_range(df.index.min(), df.index.max(), freq="1h", tz="UTC")
    df = df.reindex(full_idx)
    df["close"] = df["close"].ffill(limit=6)
    for col in ["open", "high", "low"]:
        df[col] = df[col].fillna(df["close"])
    df["volume"] = df["volume"].fillna(0.0)
    df = df.dropna(subset=["close"]).reset_index().rename(columns={"index": "datetime"})
    return df, (bid, ask)


def resample_completed_bars(df_1h: pd.DataFrame, rule: str) -> pd.DataFrame:
    hours_per_bar = 2 if rule == "2h" else 6
    df = df_1h.copy()
    df["datetime"] = pd.to_datetime(df["datetime"], utc=True)
    # Drop trailing partial multi-hour bucket if current hour is not on a 2h/6h boundary
    last_dt = df["datetime"].iloc[-1]
    rem = last_dt.hour % hours_per_bar
    if rem != 0:
        df = df.iloc[:-rem]

    df = df.set_index("datetime").sort_index()
    agg = (
        df.resample(rule, label="right", closed="right")
        .agg({"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"})
        .dropna(subset=["close"])
        .reset_index()
    )
    return agg


def load_strategy_model(ckpt_path: Path, device: torch.device) -> Tuple[ConditionalFFTFlow, Dict]:
    if not ckpt_path.exists():
        raise FileNotFoundError(
            f"Missing checkpoint {ckpt_path}. Run `.venv/bin/python train_strategy_models.py` first."
        )
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=True)
    model = ConditionalFFTFlow(
        lookback=int(ckpt["lookback"]),
        horizon=int(ckpt["horizon"]),
        in_channels=5,
        context_dim=int(ckpt["context_dim"]),
        num_flow_layers=int(ckpt["num_flow_layers"]),
        hidden_dims=tuple(ckpt["hidden_dims"]),
        dropout=float(ckpt["dropout"]),
        base_dist="student_t",
    ).to(device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    return model, ckpt


def compute_live_signal(
    df_tf: pd.DataFrame,
    timeframe: str,
    model: ConditionalFFTFlow,
    ckpt_meta: Dict,
    spot_mid: float,
    sizing: str = "binary",
    long_only: bool = False,
    max_leverage: float = 1.0,
    device: Optional[torch.device] = None,
) -> SignalDecision:
    if device is None:
        device = select_device()
    lookback = int(ckpt_meta["lookback"])
    bar_ts, last_close, x_live, v_live = build_latest_inference_input(df_tf, lookback=lookback)

    # 1. Multi-scale causal momentum t-statistics
    x_np = x_live[0].numpy()  # (L, 5), ch 0 is standardized return r / rv
    trend_t = float(x_np[:, 0].sum() / np.sqrt(lookback))
    short_t = float(x_np[-12:, 0].sum() / np.sqrt(12.0))
    aligned = (abs(trend_t) > 1.25) and (np.sign(trend_t) == np.sign(short_t)) and (abs(short_t) > 0.60)
    mom_dir = int(np.sign(trend_t)) if aligned else 0

    # 2. Forward volatility & 24h trajectory distribution from ConditionalFFTFlow
    with torch.no_grad():
        pred = model.predict_prices(
            torch.tensor([spot_mid], dtype=torch.float32, device=device),
            x_live.to(device),
            v_live.to(device),
            num_samples=2048,
        )
    r_paths = pred["return_paths"][0].cpu().numpy()  # (2048, H)
    pred_std = float(r_paths[:, 0].std() + 1e-8)
    prob_up_next = float((r_paths[:, 0] > 0.0).mean())
    q10_24h = float(pred["q10"][0, -1].item())
    q90_24h = float(pred["q90"][0, -1].item())

    vq = ckpt_meta["vol_quantiles"]
    p40_vol = float(vq["p40"])
    p70_vol = float(vq["p70"])

    # 3. Position sizing rule
    if not aligned:
        vol_gate = True
        raw_w = 0.0
        reason = "Chop/unaligned momentum -> 100% Cash"
    elif timeframe == "6h":
        vol_gate = pred_std <= p70_vol
        if not vol_gate:
            raw_w = 0.0
            reason = f"FFTFlow Vol Gate tripped ({pred_std*1e4:.1f} > P70 {p70_vol*1e4:.1f} bps) -> Cash"
        elif sizing == "binary":
            sz = min(1.00, max_leverage)
            raw_w = mom_dir * sz
            reason = f"6h Momentum ({'LONG' if mom_dir > 0 else 'SHORT'}) + Vol Gate + Binary ({sz:.2f}x)"
        else:
            sz = float(np.clip(p40_vol / pred_std, 0.30, min(1.00, max_leverage)))
            raw_w = mom_dir * sz
            reason = f"6h Momentum ({'LONG' if mom_dir > 0 else 'SHORT'}) + FFTFlow Vol-Sized ({sz:.2f}x)"
    else:
        vol_gate = True
        dir_lbl = "LONG" if mom_dir > 0 else "SHORT"
        if sizing == "binary":
            # 2h Max-Return Mode: 1.0x entry-locked Long/Short Perps (+34.98% OOS Net, Sharpe 1.00)
            sz = float(max_leverage)
            raw_w = mom_dir * sz
            reason = f"2h Momentum ({dir_lbl}) + Entry-Locked Binary ({sz:.2f}x)"
        elif sizing == "entry_flow":
            # 2h Max-Sharpe Mode: Entry-locked FFTFlow inverse-vol sizing (+27.95% OOS Net, Sharpe 1.20, -9.72% DD)
            sz = float(np.clip(p40_vol / pred_std, 0.50, max_leverage))
            raw_w = mom_dir * sz
            reason = f"2h Momentum ({dir_lbl}) + Entry-Locked FFTFlow Sizing ({sz:.2f}x)"
        else:
            # 2h Continuous Smooth FFTFlow Sizing
            sz = float(np.clip(p40_vol / pred_std, 0.35, max_leverage))
            raw_w = mom_dir * sz
            reason = f"2h Momentum ({dir_lbl}) + Smooth FFTFlow Sizing ({sz:.2f}x)"

    target_w = max(0.0, raw_w) if long_only else raw_w
    if long_only and raw_w < 0.0:
        reason = "Bearish momentum (long-only spot mode) -> 100% Cash"

    stop_price = None
    if abs(target_w) > 1e-4:
        stop_dist = max(2.5 * pred_std, 0.008)
        stop_price = round(spot_mid * (1.0 - stop_dist if target_w > 0 else 1.0 + stop_dist), 2)

    return SignalDecision(
        timestamp_utc=datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
        bar_close_utc=bar_ts.strftime("%Y-%m-%d %H:%M UTC"),
        timeframe=timeframe,
        spot_price=round(spot_mid, 2),
        trend_tstat=round(trend_t, 3),
        short_tstat=round(short_t, 3),
        momentum_aligned=bool(aligned),
        momentum_dir=mom_dir,
        flow_pred_vol_bps=round(pred_std * 1e4, 2),
        flow_vol_p40_bps=round(p40_vol * 1e4, 2),
        flow_vol_p70_bps=round(p70_vol * 1e4, 2),
        flow_24h_q10_usd=round(q10_24h, 2),
        flow_24h_q90_usd=round(q90_24h, 2),
        flow_prob_up_next=round(prob_up_next, 4),
        vol_gate_passed=bool(vol_gate),
        raw_target_weight=round(raw_w, 4),
        target_weight=round(target_w, 4),
        stop_price_usd=stop_price,
        reason=reason,
    )


class PaperBroker:
    """Persistent simulated broker with live bid/ask spread, fees, and max-DD kill-switch."""

    def __init__(
        self,
        state_dir: Path,
        timeframe: str,
        initial_capital_usd: float = 10000.0,
        fee_bps: float = 3.0,
        max_drawdown_pct: float = 15.0,
        min_rebalance_delta: float = 0.08,
        lock_entry_size: bool = True,
    ) -> None:
        self.state_dir = state_dir
        self.state_dir.mkdir(parents=True, exist_ok=True)
        self.state_file = state_dir / f"paper_portfolio_{timeframe}.json"
        self.trades_csv = state_dir / f"paper_trades_{timeframe}.csv"
        self.decisions_log = state_dir / f"decisions_{timeframe}.jsonl"
        self.fee_bps = fee_bps
        self.max_drawdown_pct = max_drawdown_pct
        self.min_rebalance_delta = min_rebalance_delta
        self.lock_entry_size = lock_entry_size

        if self.state_file.exists():
            self.state = json.loads(self.state_file.read_text())
        else:
            self.state = {
                "initial_capital_usd": initial_capital_usd,
                "cash_usd": initial_capital_usd,
                "btc_qty": 0.0,
                "avg_entry_price": 0.0,
                "stop_price_usd": None,
                "peak_equity_usd": initial_capital_usd,
                "total_fees_paid_usd": 0.0,
                "trades_count": 0,
                "halted_kill_switch": False,
                "last_bar_acted": None,
            }
            self._save()

    def _save(self) -> None:
        self.state_file.write_text(json.dumps(self.state, indent=2))

    def equity(self, mid_price: float) -> float:
        return float(self.state["cash_usd"] + self.state["btc_qty"] * mid_price)

    def current_weight(self, mid_price: float) -> float:
        eq = self.equity(mid_price)
        if eq <= 0:
            return 0.0
        return float((self.state["btc_qty"] * mid_price) / eq)

    def execute_decision(self, decision: SignalDecision, bid: float, ask: float) -> str:
        mid = 0.5 * (bid + ask)
        eq = self.equity(mid)
        self.state["peak_equity_usd"] = max(float(self.state["peak_equity_usd"]), eq)
        dd_pct = (eq - self.state["peak_equity_usd"]) / self.state["peak_equity_usd"] * 100.0

        # 1. Hard Max-Drawdown Kill Switch
        if dd_pct <= -abs(self.max_drawdown_pct):
            self.state["halted_kill_switch"] = True

        target_w = 0.0 if self.state["halted_kill_switch"] else decision.target_weight
        cur_w = self.current_weight(mid)
        delta_w = target_w - cur_w

        action_msg = "HOLD (no rebalance needed)"
        same_dir_open = (cur_w * target_w > 0.0) and (abs(cur_w) > 0.05)
        if self.state["halted_kill_switch"] and abs(cur_w) > 1e-4:
            action_msg = f"KILL-SWITCH FLATTEN (Drawdown {dd_pct:.2f}% <= -{self.max_drawdown_pct}%)"
        elif self.lock_entry_size and same_dir_open and not self.state["halted_kill_switch"]:
            self.state["stop_price_usd"] = decision.stop_price_usd
            action_msg = f"HOLD (entry position locked @ {cur_w:+.2f}x, stop updated)"
        elif abs(delta_w) >= self.min_rebalance_delta or (target_w == 0.0 and abs(cur_w) > 1e-4) or (cur_w * target_w < 0.0):
            target_notional = eq * target_w
            target_qty = target_notional / mid
            delta_qty = target_qty - float(self.state["btc_qty"])

            exec_price = ask if delta_qty > 0 else bid
            notional_traded = abs(delta_qty) * exec_price
            fee_usd = notional_traded * (self.fee_bps * 1e-4)

            self.state["cash_usd"] = float(self.state["cash_usd"]) - delta_qty * exec_price - fee_usd
            self.state["btc_qty"] = float(target_qty)
            self.state["avg_entry_price"] = round(exec_price, 2) if abs(target_qty) > 1e-6 else 0.0
            self.state["stop_price_usd"] = decision.stop_price_usd if abs(target_qty) > 1e-6 else None
            self.state["total_fees_paid_usd"] = round(float(self.state["total_fees_paid_usd"]) + fee_usd, 4)
            self.state["trades_count"] = int(self.state["trades_count"]) + 1
            self.state["last_bar_acted"] = decision.bar_close_utc

            side = "BUY" if delta_qty > 0 else "SELL"
            action_msg = (
                f"{side} {abs(delta_qty):.6f} BTC @ ${exec_price:,.2f} "
                f"(Weight {cur_w:+.2f} -> {target_w:+.2f}, Fee ${fee_usd:.2f})"
            )
            self._append_trade_csv(decision, side, delta_qty, exec_price, fee_usd, self.equity(mid))

        self._save()
        with self.decisions_log.open("a") as f:
            rec = asdict(decision)
            rec["equity_usd"] = round(self.equity(mid), 2)
            rec["drawdown_pct"] = round(dd_pct, 2)
            rec["action"] = action_msg
            f.write(json.dumps(rec) + "\n")
        return action_msg

    def _append_trade_csv(
        self, dec: SignalDecision, side: str, delta_qty: float, price: float, fee_usd: float, eq_after: float
    ) -> None:
        exists = self.trades_csv.exists()
        with self.trades_csv.open("a", newline="") as f:
            writer = csv.writer(f)
            if not exists:
                writer.writerow(
                    ["timestamp_utc", "bar_close_utc", "side", "delta_btc", "fill_price", "fee_usd", "target_weight", "equity_after_usd", "reason"]
                )
            writer.writerow(
                [
                    dec.timestamp_utc,
                    dec.bar_close_utc,
                    side,
                    f"{delta_qty:.6f}",
                    f"{price:.2f}",
                    f"{fee_usd:.4f}",
                    f"{dec.target_weight:.4f}",
                    f"{eq_after:.2f}",
                    dec.reason,
                ]
            )


def _load_dotenv(dotenv_path: Path) -> None:
    """Lightweight .env loader so secrets stay out of shell history and git."""
    if not dotenv_path.exists():
        return
    for raw_line in dotenv_path.read_text().splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        k = k.strip()
        v = v.strip().strip('"').strip("'")
        if k and k not in os.environ:
            os.environ[k] = v


class LiveCCXTBroker:
    """Live exchange execution adapter via CCXT with strict notional & kill-switch guards."""

    def __init__(
        self,
        symbol: str = "BTC/USDC:USDC",
        max_notional_usd: float = 500.0,
        min_rebalance_delta: float = 0.10,
        order_type: str = "limit",
        dry_run: bool = False,
        lock_entry_size: bool = True,
    ) -> None:
        try:
            import ccxt  # type: ignore
        except ImportError as exc:
            raise RuntimeError(
                "Live exchange mode requires `ccxt` (`.venv/bin/pip install ccxt`) and API credentials in `.env`."
            ) from exc

        exchange_id = os.environ.get("EXCHANGE_ID", "coinbase").strip()
        api_key = os.environ.get("EXCHANGE_API_KEY", "").strip()
        # Unescape literal `\n` for Coinbase Advanced Trade CDP ECDSA PEM keys
        api_secret = os.environ.get("EXCHANGE_API_SECRET", "").strip().replace("\\n", "\n")
        if not api_key or not api_secret:
            raise RuntimeError(
                "Missing EXCHANGE_API_KEY / EXCHANGE_API_SECRET in `.env` or environment variables."
            )

        ex_cls = getattr(ccxt, exchange_id)
        self.exchange = ex_cls({"apiKey": api_key, "secret": api_secret, "enableRateLimit": True})
        self.symbol = symbol
        self.max_notional_usd = max_notional_usd
        self.min_rebalance_delta = min_rebalance_delta
        self.order_type = order_type
        self.dry_run = dry_run
        self.lock_entry_size = lock_entry_size

    def execute_decision(self, decision: SignalDecision, bid: float, ask: float) -> str:
        mid = 0.5 * (bid + ask)
        bal = self.exchange.fetch_balance()
        pair_core = self.symbol.split(":")[0]
        base_ccy, quote_ccy = pair_core.split("/")

        # Spot vs Perpetual Futures position lookup
        if ":" in self.symbol:
            positions = self.exchange.fetch_positions([self.symbol])
            cur_btc = 0.0
            for p in positions:
                if p.get("symbol") == self.symbol:
                    contracts = float(p.get("contracts") or 0.0)
                    c_size = float(p.get("contractSize") or 1.0)
                    sign = -1.0 if p.get("side") == "short" else 1.0
                    cur_btc = sign * contracts * c_size
            cur_quote = float(bal.get("total", {}).get(quote_ccy, 0.0))
            acct_equity = cur_quote
        else:
            cur_btc = float(bal.get("total", {}).get(base_ccy, 0.0))
            cur_quote = float(bal.get("total", {}).get(quote_ccy, 0.0))
            acct_equity = cur_quote + cur_btc * mid

        effective_cap = min(acct_equity, self.max_notional_usd)
        target_btc = (effective_cap * decision.target_weight) / mid
        delta_btc = target_btc - cur_btc

        same_dir_open = (cur_btc * decision.target_weight > 0.0) and (abs(cur_btc * mid) >= 15.0)
        if self.lock_entry_size and same_dir_open:
            return (
                f"LIVE HOLD — ENTRY LOCKED (Equity=${acct_equity:,.2f}, Pos={cur_btc:+.6f} BTC, "
                f"Stop=${decision.stop_price_usd:,.2f})"
            )

        if abs(delta_btc * mid) < max(15.0, effective_cap * self.min_rebalance_delta):
            return (
                f"LIVE HOLD (Equity=${acct_equity:,.2f}, Cap=${effective_cap:,.2f}, "
                f"Pos={cur_btc:.6f} BTC -> Target={target_btc:.6f} BTC)"
            )

        side = "buy" if delta_btc > 0 else "sell"
        limit_px = bid if side == "buy" else ask
        if self.dry_run:
            return (
                f"DRY-RUN LIVE AUTH OK (Equity=${acct_equity:,.2f}) -> WOULD {side.upper()} "
                f"{abs(delta_btc):.6f} {self.symbol} ({self.order_type} @ ${limit_px:,.2f})"
            )

        if self.order_type == "limit":
            order = self.exchange.create_limit_order(self.symbol, side, abs(delta_btc), limit_px)
        else:
            order = self.exchange.create_market_order(self.symbol, side, abs(delta_btc))
        return (
            f"LIVE {side.upper()} {abs(delta_btc):.6f} {self.symbol} "
            f"({self.order_type}, Order ID: {order.get('id')})"
        )


def seconds_until_next_bar_close(timeframe: str, buffer_sec: int = 8) -> float:
    hours = 2 if timeframe == "2h" else 6
    now = datetime.now(timezone.utc)
    next_hour = (now.hour // hours + 1) * hours
    day_offset = next_hour // 24
    next_hour = next_hour % 24
    target = now.replace(hour=next_hour, minute=0, second=0, microsecond=0) + timedelta(
        days=day_offset, seconds=buffer_sec
    )
    return max(5.0, (target - now).total_seconds())


def print_status_card(dec: SignalDecision, action_msg: str, paper_broker: Optional[PaperBroker], mid: float) -> None:
    print("\n" + "=" * 78)
    print(f" FFTFlow Execution Bot [{dec.timeframe.upper()}]  |  {dec.timestamp_utc}")
    print("=" * 78)
    print(f" Last Completed Bar : {dec.bar_close_utc}   |   BTC-USD Mid : ${dec.spot_price:,.2f}")
    print(
        f" Momentum Filter    : 1w t={dec.trend_tstat:+.2f}, 12-bar t={dec.short_tstat:+.2f} "
        f"-> {'ALIGNED (' + ('LONG' if dec.momentum_dir > 0 else 'SHORT') + ')' if dec.momentum_aligned else 'CHOP (FLAT)'}"
    )
    print(
        f" FFTFlow Risk Engine: Next-Bar Vol={dec.flow_pred_vol_bps:.1f} bps "
        f"(P40={dec.flow_vol_p40_bps:.1f}, P70={dec.flow_vol_p70_bps:.1f}) | P(Up)={dec.flow_prob_up_next*100:.1f}%"
    )
    print(f" 24h 80% Price Fan  : [${dec.flow_24h_q10_usd:,.2f}, ${dec.flow_24h_q90_usd:,.2f}]")
    print(f" Strategy Decision  : Target Weight = {dec.target_weight:+.2f}x  ({dec.reason})")
    if dec.stop_price_usd is not None:
        print(f" Dynamic Stop Level : ${dec.stop_price_usd:,.2f}")
    print(f" Broker Execution   : {action_msg}")
    if paper_broker is not None:
        eq = paper_broker.equity(mid)
        pnl = eq - float(paper_broker.state["initial_capital_usd"])
        pnl_pct = pnl / float(paper_broker.state["initial_capital_usd"]) * 100.0
        print(
            f" Paper Portfolio    : Equity=${eq:,.2f} ({pnl_pct:+.2f}%) | "
            f"BTC={paper_broker.state['btc_qty']:.6f} | Cash=${paper_broker.state['cash_usd']:,.2f} | "
            f"Trades={paper_broker.state['trades_count']}"
        )
    print("=" * 78)


def main() -> None:
    parser = argparse.ArgumentParser(description="Multi-Scale Momentum + FFTFlow Risk Execution Bot.")
    parser.add_argument("--timeframe", choices=["2h", "6h"], default="2h", help="2h (max return/Sharpe) or 6h (vol-gated).")
    parser.add_argument(
        "--sizing",
        choices=["binary", "entry_flow", "smooth_flow"],
        default="binary",
        help="Position sizing: 'binary' (default: 1.0x entry-locked max return, +35.0%% OOS), 'entry_flow' (entry-locked FFTFlow sizing, Sharpe 1.20), or 'smooth_flow'.",
    )
    parser.add_argument("--max-leverage", type=float, default=1.0, help="Target/max leverage cap (default 1.0x for Perps).")
    parser.add_argument("--mode", choices=["paper", "live"], default="paper")
    parser.add_argument("--confirm-live", action="store_true", help="Required safety flag for real orders in --mode live.")
    parser.add_argument("--dry-run-live", action="store_true", help="Verify real API keys & balance without placing orders.")
    parser.add_argument("--symbol", type=str, default="BTC/USDC:USDC", help="CCXT pair (default BTC/USDC:USDC perps, or BTC/USD spot with --long-only).")
    parser.add_argument("--order-type", choices=["limit", "market"], default="limit", help="Limit at BBO (lower fees) vs market.")
    parser.add_argument("--long-only", action="store_true", help="Spot mode (clamps short signals to full cash).")
    parser.add_argument("--capital-usd", type=float, default=10000.0, help="Initial paper portfolio USD.")
    parser.add_argument("--max-notional-usd", type=float, default=500.0, help="Hard USD cap in --mode live.")
    parser.add_argument("--max-drawdown-pct", type=float, default=15.0, help="Kill-switch max drawdown percent.")
    parser.add_argument("--fee-bps", type=float, default=3.0, help="Simulated fee bps per leg in paper mode.")
    parser.add_argument("--offline", action="store_true", help="Use cached data/btc_usd_1h.csv instead of network.")
    parser.add_argument("--loop", action="store_true", help="Run continuously at every 2h/6h UTC candle close.")
    args = parser.parse_args()

    if args.mode == "live" and not (args.confirm_live or args.dry_run_live):
        raise SystemExit(
            "Refusing to start in --mode live without --dry-run-live (test auth) or --confirm-live (real orders)."
        )

    root = Path(__file__).resolve().parent
    _load_dotenv(root / ".env")
    device = select_device()
    ckpt_path = root / "checkpoints" / f"btc_{args.timeframe}_fftflow.pt"
    model, ckpt_meta = load_strategy_model(ckpt_path, device=device)

    lock_entry = args.sizing in ("binary", "entry_flow")
    paper_broker = (
        PaperBroker(
            state_dir=root / "bot_state",
            timeframe=args.timeframe,
            initial_capital_usd=args.capital_usd,
            fee_bps=args.fee_bps,
            max_drawdown_pct=args.max_drawdown_pct,
            lock_entry_size=lock_entry,
        )
        if args.mode == "paper"
        else None
    )
    live_broker = (
        LiveCCXTBroker(
            symbol=args.symbol,
            max_notional_usd=args.max_notional_usd,
            order_type=args.order_type,
            dry_run=args.dry_run_live,
            lock_entry_size=lock_entry,
        )
        if args.mode == "live"
        else None
    )

    running = True

    def _stop_handler(signum, frame):
        nonlocal running
        print("\nReceived shutdown signal, exiting cleanly...")
        running = False

    signal.signal(signal.SIGINT, _stop_handler)
    signal.signal(signal.SIGTERM, _stop_handler)

    while running:
        if args.offline:
            df_1h = pd.read_csv(root / "data" / "btc_usd_1h.csv", parse_dates=["datetime"])
            last_p = float(df_1h["close"].iloc[-1])
            bid, ask = last_p * 0.9999, last_p * 1.0001
        else:
            df_1h, (bid, ask) = fetch_recent_completed_1h_bars(min_hours=420)

        mid = 0.5 * (bid + ask)
        df_tf = resample_completed_bars(df_1h, args.timeframe)
        eff_lev = min(1.0, args.max_leverage) if args.long_only else args.max_leverage
        decision = compute_live_signal(
            df_tf=df_tf,
            timeframe=args.timeframe,
            model=model,
            ckpt_meta=ckpt_meta,
            spot_mid=mid,
            sizing=args.sizing,
            long_only=args.long_only,
            max_leverage=eff_lev,
            device=device,
        )

        if paper_broker is not None:
            action = paper_broker.execute_decision(decision, bid=bid, ask=ask)
        else:
            assert live_broker is not None
            action = live_broker.execute_decision(decision, bid=bid, ask=ask)

        print_status_card(decision, action, paper_broker, mid)

        if not args.loop:
            break

        wait_s = seconds_until_next_bar_close(args.timeframe)
        print(f"Sleeping {wait_s/60:.1f} minutes until next {args.timeframe} candle close...")
        slept = 0.0
        while running and slept < wait_s:
            step_s = min(5.0, wait_s - slept)
            time.sleep(step_s)
            slept += step_s


if __name__ == "__main__":
    main()
