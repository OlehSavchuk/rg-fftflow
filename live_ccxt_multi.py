"""Hardened Multi-Asset CCXT Live Execution Broker for `four_bot_fleet.py` (Spot & Perps).

Features mandatory real-cash safety rails:
  - Reads `EXCHANGE_ID`, `EXCHANGE_API_KEY`, `EXCHANGE_API_SECRET` from `.env`
  - Persistent `-12.0%` live account drawdown kill-switch (`bot_state/ccxt_live_guard.json`)
  - Cancels stale open orders per symbol, fetches live BBO (`bid`/`ask`), enforces `amount_to_precision` & `price_to_precision`,
    and caps total deployed capital to `min(free_plus_used_equity, max_notional_usd)`.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Dict, List

from s2_s4_stocks_bot import _load_dotenv_if_present


class MultiAssetCCXTLiveBroker:
    def __init__(self, repo_root: Path, quote: str = "USDC", perps: bool = True, max_notional_usd: float = 1000.0, kill_dd_pct: float = 12.0) -> None:
        _load_dotenv_if_present(repo_root / ".env")
        import ccxt  # type: ignore[import-not-found]

        ex_id = os.environ.get("EXCHANGE_ID", "coinbase").strip()
        api_k = os.environ.get("EXCHANGE_API_KEY", "").strip()
        api_s = os.environ.get("EXCHANGE_API_SECRET", "").strip().replace("\\n", "\n")
        if not api_k or not api_s or "your-key-id" in api_k:
            raise RuntimeError("Missing EXCHANGE_API_KEY / EXCHANGE_API_SECRET in `.env`.")
        ex_cls = getattr(ccxt, ex_id)
        self.ex = ex_cls({"apiKey": api_k, "secret": api_s, "enableRateLimit": True})
        self.ex.load_markets()
        self.quote = quote
        self.perps = perps
        self.max_usd = max_notional_usd
        self.kill_dd_pct = kill_dd_pct
        self.guard_file = repo_root / "bot_state" / "ccxt_live_guard.json"

    def _map_symbol(self, pair_usd: str) -> str:
        base = pair_usd.split("-")[0]
        perp_sym = f"{base}/{self.quote}:{self.quote}"
        if self.perps and perp_sym in self.ex.markets:
            return perp_sym
        for cand in (f"{base}/{self.quote}", f"{base}/USD", f"{base}/USDT"):
            if cand in self.ex.markets:
                return cand
        raise KeyError(f"No matching market on {self.ex.id} for {pair_usd}")


    def rebalance_10coin_weights(self, pairs: List[str], target_weights: List[float]) -> Dict[str, object]:
        bal = self.ex.fetch_balance()
        tot_q = float(bal.get("total", {}).get(self.quote, 0.0) or bal.get("total", {}).get("USD", 0.0) or 0.0)
        g = json.loads(self.guard_file.read_text()) if self.guard_file.exists() else {"peak_equity": tot_q, "halted": False}
        peak = max(float(g["peak_equity"]), tot_q)
        dd = (peak - tot_q) / max(peak, 1e-8) * 100.0 if peak > 0 else 0.0
        halted = bool(g.get("halted", False)) or (dd >= self.kill_dd_pct)
        self.guard_file.parent.mkdir(parents=True, exist_ok=True)
        self.guard_file.write_text(json.dumps({"peak_equity": round(peak, 2), "equity": round(tot_q, 2), "dd_pct": round(dd, 3), "halted": halted}, indent=2))
        if halted:
            return {"status": "HALTED_KILL_SWITCH", "equity_quote": tot_q, "dd_pct": round(dd, 2)}

        deploy = min(max(tot_q, 0.0), self.max_usd) * 0.98
        cur_pos: Dict[str, float] = {}
        if self.perps and self.ex.has.get("fetchPositions"):
            for p in self.ex.fetch_positions():
                s = p.get("symbol", "")
                contracts = float(p.get("contracts") or 0.0) * (1.0 if p.get("side") != "short" else -1.0)
                cur_pos[s] = contracts * float(p.get("contractSize") or 1.0)

        orders_placed = []
        for pair, w in zip(pairs, target_weights):
            sym = self._map_symbol(pair)
            is_swap = ":" in sym
            if not is_swap:
                w = max(float(w), 0.0)  # Spot markets cannot short!
                base_c = sym.split("/")[0]
                cur_qty = float(bal.get("total", {}).get(base_c, 0.0) or 0.0)
            else:
                cur_qty = cur_pos.get(sym, 0.0)
            tkr = self.ex.fetch_ticker(sym)
            bid = float(tkr.get("bid") or tkr["last"])
            ask = float(tkr.get("ask") or tkr["last"])
            mid = 0.5 * (bid + ask)
            tgt_qty = (deploy * float(w)) / max(mid, 1e-8)
            delta_qty = tgt_qty - cur_qty
            if abs(delta_qty) * mid < max(12.0, 0.025 * max(deploy, 100.0)):
                continue
            try:
                self.ex.cancel_all_orders(sym)
            except Exception:
                pass
            side = "buy" if delta_qty > 0 else "sell"
            px = float(self.ex.price_to_precision(sym, bid if side == "buy" else ask))
            amt = float(self.ex.amount_to_precision(sym, abs(delta_qty)))
            if amt > 0:
                o = self.ex.create_limit_order(sym, side, amt, px)
                orders_placed.append({"symbol": sym, "side": side, "amount": amt, "price": px, "id": o.get("id")})
        return {"status": "EXECUTED", "deploy_usd": round(deploy, 2), "orders": orders_placed}
