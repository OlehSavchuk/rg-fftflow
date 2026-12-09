"""Unified Shared-Memory 4-Bot Production Fleet Runner (~240 MB total RAM on AWS Lightsail).

Evaluates all 4 bots inside a single Python/PyTorch process on every closed 2h UTC candle,
fetching Coinbase 1h candles once and sharing 2D RG-FFTFlow Monte Carlo simulations:
  - Bot #1 (`bot1_m6_2dflow`):   10-Coin Model M6 + 2D RG-FFTFlow CVaR_95 Tail Sizing
  - Bot #2 (`bot2_m6_flowfree`): 10-Coin Model M6 Flow-Free Co-Shifted Schmitt-Trigger DMN
  - Bot #3 (`a3_dmn`):           Single-Asset BTC Setup A3 Flow-Free Coherent Group-Delay DMN
  - Bot #4 (`bot4_m7_2dflow`):   10-Coin Model M7 (50% A3-BTC + 50% M6) + 2D RG-FFTFlow CVaR_95
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import time
from typing import Dict, List

import numpy as np

from a3_dmn_bot import infer_a3_decision, update_a3_paper_state
from multi_asset_bot import (
    build_10asset_12ch_dmn_panel,
    fetch_coinbase_10asset_2h,
    infer_m6_portfolio,
    load_local_10asset_2h,
    load_m6_state,
    sample_latest_2d_flow_step1,
    update_m6_paper_state,
)
from quant_lab.stage1_multi_asset import UNIVERSE


def run_fleet_cycle(
    repo_root: Path, state_dir: Path, source: str, local_dir: Path, capital_usd: float, fee_bps: float, long_only: bool
) -> Dict[str, object]:
    dfs_2h = fetch_coinbase_10asset_2h(min_hours=560) if source == "coinbase" else load_local_10asset_2h(local_dir)
    _, _, _, sig = build_10asset_12ch_dmn_panel(dfs_2h, lookback=84)
    pre_2d = sample_latest_2d_flow_step1(repo_root, dfs_2h, sig["rv"][-1])
    last_closed = str(dfs_2h[UNIVERSE[0]]["datetime"].iloc[-1])

    specs = [
        ("Bot #1", "bot1_m6_2dflow", "m6", True),
        ("Bot #2", "bot2_m6_flowfree", "m6", False),
        ("Bot #4", "bot4_m7_2dflow", "m7", True),
    ]
    rows: List[Dict[str, object]] = []
    for label, prefix, eng, use_flow in specs:
        st = load_m6_state(state_dir, capital_usd, state_prefix=prefix)
        is_new = (st["last_bar_utc"] != last_closed)
        dec = infer_m6_portfolio(
            repo_root, dfs_2h, engine=eng, use_2d_flow=use_flow,
            prev_slots=st.get("m6_slots"), prev_base_w=st.get("base_weights"),  # type: ignore[arg-type]
            prev_cvar_mult=float(st.get("cvar_mult", 1.0)), is_new_bar=is_new,  # type: ignore[arg-type]
            long_only=long_only, precomputed_2d=pre_2d if use_flow else None,
        )
        st = update_m6_paper_state(state_dir, st, dec, fee_bps=fee_bps, state_prefix=prefix)
        w = np.asarray(st["current_weights"], dtype=np.float64)
        rows.append({"bot": label, "id": prefix, "strategy": dec["engine"], "cvar_mult": dec["cvar_mult"], "gross_pct": round(float(np.sum(np.abs(w))) * 100.0, 2), "net_pct": round(float(np.sum(w)) * 100.0, 2), "equity_usd": st["equity_usd"], "dd_pct": st["drawdown_pct"], "fees_usd": st["total_fees_usd"], "rebalances": st["rebalances_count"]})

    btc_df = dfs_2h[UNIVERSE[0]]
    btc_px = float(btc_df["close"].iloc[-1])
    dec_a3 = infer_a3_decision(repo_root / "checkpoints" / "a3_coherent_dmn_2h.pt", btc_df, (btc_px * 0.99995, btc_px * 1.00005), max_leverage=1.0, long_only=long_only)
    st_a3 = update_a3_paper_state(state_dir, dec_a3, capital_usd=capital_usd, fee_bps=fee_bps)
    w_a3 = float(st_a3["current_weight"])
    rows.insert(2, {"bot": "Bot #3", "id": "a3_dmn", "strategy": "A3-BTC-FlowFree", "cvar_mult": 1.0, "gross_pct": round(abs(w_a3) * 100.0, 2), "net_pct": round(w_a3 * 100.0, 2), "equity_usd": st_a3["equity_usd"], "dd_pct": st_a3["drawdown_pct"], "fees_usd": st_a3["total_fees_usd"], "rebalances": st_a3["trades_count"]})

    summary = {"timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"), "bar_close_utc": last_closed, "btc_spot_usd": btc_px, "bots": rows}
    state_dir.mkdir(parents=True, exist_ok=True)
    (state_dir / "fleet_summary.json").write_text(json.dumps(summary, indent=2))

    print(f"\n=== 4-Bot Production Fleet Leaderboard @ {last_closed} (BTC=${btc_px:,.2f}) ===")
    print(f"{'Bot':<8} {'Strategy':<18} {'CVaR_x':>7} {'Gross':>8} {'Net':>9} {'Equity ($)':>12} {'DD%':>7} {'Fees ($)':>9} {'Trades':>7}")
    print("-" * 92)
    for r in rows:
        print(f"{r['bot']:<8} {r['strategy']:<18} {r['cvar_mult']:7.3f} {r['gross_pct']:7.2f}% {r['net_pct']:+8.2f}% {r['equity_usd']:12,.2f} {r['dd_pct']:6.2f}% {r['fees_usd']:9.2f} {r['rebalances']:7d}")
    print("-" * 92)
    summary["weights_map"] = {
        "bot1": load_m6_state(state_dir, capital_usd, "bot1_m6_2dflow")["current_weights"],
        "bot2": load_m6_state(state_dir, capital_usd, "bot2_m6_flowfree")["current_weights"],
        "bot3": [w_a3] + [0.0] * (len(UNIVERSE) - 1),
        "bot4": load_m6_state(state_dir, capital_usd, "bot4_m7_2dflow")["current_weights"],
    }
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Shared-Memory 4-Bot Production Fleet Runner")
    parser.add_argument("--source", choices=["coinbase", "local"], default="coinbase")
    parser.add_argument("--live-bot", choices=["none", "bot1", "bot2", "bot3", "bot4"], default="none", help="Route real-cash CCXT orders from selected bot")
    parser.add_argument("--confirm-live", action="store_true", help="Mandatory safety flag when --live-bot != none")
    parser.add_argument("--max-notional-usd", type=float, default=1000.0)
    parser.add_argument("--spot-only", action="store_true", help="Execute on Spot markets instead of Perpetual Swaps")
    parser.add_argument("--capital-usd", type=float, default=10000.0)
    parser.add_argument("--fee-bps", type=float, default=3.0)
    parser.add_argument("--long-only", action="store_true")
    parser.add_argument("--data-dir", default="")
    parser.add_argument("--state-dir", default="bot_state")
    parser.add_argument("--loop", action="store_true", help="Poll continuously after each 2h UTC candle close")
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parent
    state_dir = repo_root / args.state_dir
    local_dir = Path(args.data_dir) if args.data_dir else (repo_root.parent / "quant_lab" / "data")
    if not local_dir.exists():
        local_dir = repo_root / "data"

    live_ccxt = None
    if args.live_bot != "none":
        if not args.confirm_live:
            raise SystemExit("Refusing real-cash crypto orders without `--confirm-live`.")
        from live_ccxt_multi import MultiAssetCCXTLiveBroker
        live_ccxt = MultiAssetCCXTLiveBroker(repo_root, perps=(not args.spot_only), max_notional_usd=args.max_notional_usd)

    while True:
        try:
            sm = run_fleet_cycle(repo_root, state_dir, args.source, local_dir, args.capital_usd, args.fee_bps, args.long_only or args.spot_only)
            if live_ccxt is not None:
                w_live = sm["weights_map"][args.live_bot]  # type: ignore[index]
                print(f"  [LIVE CCXT -> {args.live_bot.upper()}]", live_ccxt.rebalance_10coin_weights(list(UNIVERSE), w_live))
        except Exception as exc:
            print(f"[FLEET ERROR] {exc}")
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
