"""Bots #5 (`Strategy S2`) & #6 (`Strategy S4`): S&P 100 US Equities Weekly/Daily Runner + Alpaca Live Broker.

Runs both winning US stock strategies on a zero-background-RAM weekday schedule (`3:55 PM ET` / `20:55 UTC`):
  - Bot #5 (`S2`): `12-1m` Beta-Stripped Residual Momentum + Top-12 / Keep-20 Rank Buffer (+112.9% OOS, SR 1.06)
  - Bot #6 (`S4`): Multi-Pillar Neural (`ResMom + PEAD + Dip-Entry`) + `VIX/Covariance` Airbag -> `BIL` & `GLD` (+103.5% OOS, SR 1.05, MaxDD -17.58%)

Supports:
  - `--mode paper` (internal JSON/CSV tracking on Yahoo live closes)
  - `--mode alpaca-paper` (executes real fractional dollar orders on Alpaca's free Paper Exchange)
  - `--mode alpaca-live --confirm-live` (executes real-cash fractional dollar orders on Alpaca Live with -12% kill-switch)
"""

from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import time
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import requests
import torch

from quant_lab.fetch_sota_equities import SP100_50
from quant_lab.sota_equities_engine import (
    CrossSectionalAlphaNet,
    _cross_sectional_rank_z,
    compute_cov_vix_crisis_shield,
    hysteresis_topk_weights,
)

LIVE_MACRO = ["SPY", "^VIX", "^VIX3M", "GLD", "BIL"]


def fetch_yahoo_50stock_recent(range_str: str = "2y") -> Dict[str, pd.DataFrame]:
    sess = requests.Session()
    sess.headers.update({"User-Agent": "Mozilla/5.0 (X11; Linux x86_64) SOTA-Stocks-Bot/1.0"})
    out: Dict[str, pd.DataFrame] = {}
    for sym in LIVE_MACRO + SP100_50:
        resp = sess.get(f"https://query1.finance.yahoo.com/v8/finance/chart/{sym}", params={"range": range_str, "interval": "1d"}, timeout=15)
        resp.raise_for_status()
        res = resp.json()["chart"]["result"][0]
        q = res["indicators"]["quote"][0]
        df = pd.DataFrame({"datetime": pd.to_datetime(res["timestamp"], unit="s", utc=True).normalize(), "close": np.asarray(q["close"], dtype=np.float64), "volume": np.nan_to_num(np.asarray(q["volume"], dtype=np.float64), nan=0.0)})
        if "adjclose" in res["indicators"] and not sym.startswith("^"):
            adj = np.asarray(res["indicators"]["adjclose"][0]["adjclose"], dtype=np.float64)
            df["raw_close"] = df["close"]
            df["close"] = np.where(df["close"] > 1e-8, adj, df["close"])
        else:
            df["raw_close"] = df["close"]
        out[sym] = df.dropna(subset=["close"]).drop_duplicates("datetime").sort_values("datetime").reset_index(drop=True)
        time.sleep(0.05)
    return out


def load_local_50stock_recent(data_dir: Path, tail_days: int = 520) -> Dict[str, pd.DataFrame]:
    out: Dict[str, pd.DataFrame] = {}
    for sym in LIVE_MACRO + SP100_50:
        safe = sym.lower().replace("^", "idx_").replace("-", "_")
        df = pd.read_csv(data_dir / f"{safe}_1d.csv", parse_dates=["datetime"]).tail(tail_days).reset_index(drop=True)
        df["raw_close"] = df["close"]
        out[sym] = df
    return out


def infer_live_s2_and_s4(repo_root: Path, dfs: Dict[str, pd.DataFrame]) -> Dict[str, object]:
    idx = pd.DatetimeIndex(dfs["SPY"]["datetime"])
    for s in ["BIL", "GLD"]:
        idx = idx.intersection(pd.DatetimeIndex(dfs[s]["datetime"]))
    idx = pd.DatetimeIndex(sorted(idx))
    n_t, n_s = len(idx), len(SP100_50)
    if n_t < 275:
        raise RuntimeError(f"Need >=275 trading days for 12-1m features, got {n_t}.")

    closes = np.column_stack([dfs[s].set_index("datetime")["close"].reindex(idx).ffill().bfill().to_numpy() for s in SP100_50])
    raw_px = np.column_stack([dfs[s].set_index("datetime")["raw_close"].reindex(idx).ffill().bfill().to_numpy() for s in SP100_50 + ["GLD", "BIL"]])
    vols = np.column_stack([np.maximum(dfs[s].set_index("datetime")["volume"].reindex(idx).fillna(0.0).to_numpy(), 0.0) for s in SP100_50])
    rets = np.vstack([np.zeros((1, n_s)), np.diff(np.log(np.maximum(closes, 1e-8)), axis=0)])

    c_spy = dfs["SPY"].set_index("datetime")["close"].reindex(idx).ffill().bfill().to_numpy()
    c_gld = dfs["GLD"].set_index("datetime")["close"].reindex(idx).ffill().bfill().to_numpy()
    r_spy = np.concatenate([[0.0], np.diff(np.log(np.maximum(c_spy, 1e-8)))])
    r_gld = np.concatenate([[0.0], np.diff(np.log(np.maximum(c_gld, 1e-8)))])
    vix = dfs["^VIX"].set_index("datetime")["close"].reindex(idx).ffill().bfill().to_numpy()
    vix3m = dfs["^VIX3M"].set_index("datetime")["close"].reindex(idx).ffill().bfill().to_numpy()

    spy_s = pd.Series(r_spy)
    var_spy = spy_s.rolling(126, min_periods=30).var().bfill().to_numpy() + 1e-8
    rv_tot = np.zeros_like(rets)
    f_12_1, f_6_1, f_3_05, f_pead, f_rev5, f_cons = (np.zeros_like(rets) for _ in range(6))
    for j in range(n_s):
        rj = pd.Series(rets[:, j])
        bj = np.clip(rj.rolling(126, min_periods=30).cov(spy_s).bfill().fillna(1.0).to_numpy() / var_spy, 0.20, 2.50)
        ej = rets[:, j] - bj * r_spy
        es = pd.Series(ej)
        rv_tot[:, j] = np.maximum(np.sqrt(rj.pow(2).rolling(63, min_periods=20).mean().bfill().to_numpy() + 1e-10), 3e-3)
        sig_e = np.maximum(np.sqrt(es.pow(2).rolling(63, min_periods=20).mean().bfill().to_numpy() + 1e-10), 2e-3)
        el21, el10 = es.shift(21).fillna(0.0), es.shift(10).fillna(0.0)
        f_12_1[:, j] = (el21.rolling(231, min_periods=60).sum() / np.sqrt(el21.pow(2).rolling(231, min_periods=60).sum() + 1e-8)).fillna(0.0).to_numpy()
        f_6_1[:, j] = (el21.rolling(105, min_periods=40).sum() / np.sqrt(el21.pow(2).rolling(105, min_periods=40).sum() + 1e-8)).fillna(0.0).to_numpy()
        f_3_05[:, j] = (el10.rolling(53, min_periods=25).sum() / np.sqrt(el10.pow(2).rolling(53, min_periods=25).sum() + 1e-8)).fillna(0.0).to_numpy()
        lv = pd.Series(np.log1p(vols[:, j]))
        vs = ((lv - lv.rolling(63, min_periods=20).mean().bfill()) / (lv.rolling(63, min_periods=20).std().bfill().fillna(1.0) + 1e-4)).to_numpy()
        ze = np.clip(ej / sig_e, -8.0, 8.0)
        f_pead[:, j] = pd.Series(np.where((np.abs(ze) > 1.75) & (vs > 1.15), ze * (1.0 + 0.45 * np.minimum(vs, 3.0)), 0.0)).ewm(halflife=25, adjust=False).mean().to_numpy()
        shk = pd.Series((np.abs(ze) > 2.2) & (vs > 1.5)).rolling(5, min_periods=1).max().to_numpy() > 0.5
        f_rev5[:, j] = np.where(shk, 0.0, np.clip(-(es.rolling(5, min_periods=2).sum().to_numpy() / (np.sqrt(5.0) * sig_e)), -4.0, 4.0))
        f_cons[:, j] = pd.Series((el21 > 0.0).astype(np.float64)).rolling(231, min_periods=60).mean().fillna(0.5).to_numpy() - 0.50

    vt = np.arange(260, n_t)  # Includes exact latest market close n_t - 1!
    x_nn = np.stack([_cross_sectional_rank_z(m)[vt] for m in [f_12_1, f_6_1, f_3_05, f_pead, f_cons]], axis=-1)
    rev5_rk = _cross_sectional_rank_z(f_rev5)[vt]
    rv_sub = rv_tot[vt]
    vix_rat = (vix / np.maximum(vix3m, 1.0))[vt]

    ckpt = torch.load(repo_root / "checkpoints" / "s4_equities_alpha_1d.pt", map_location="cpu", weights_only=False)
    xt = torch.from_numpy(x_nn)
    preds = []
    for sd_st in ckpt["state_dicts"]:
        net = CrossSectionalAlphaNet(in_dim=int(ckpt["in_dim"]), hidden=int(ckpt["hidden"]), dropout=float(ckpt["dropout"]))
        net.load_state_dict(sd_st); net.eval()
        with torch.no_grad():
            preds.append(net(xt).numpy())
    sc_s4 = np.mean(preds, axis=0)

    w_s2_50 = hysteresis_topk_weights(x_nn[:, :, 0], rv_sub)[-1]
    w_nn_seq = hysteresis_topk_weights(sc_s4, rv_sub, entry_bonus=rev5_rk)
    g_eq, gld_sh = compute_cov_vix_crisis_shield(w_nn_seq, rets, vt, vix_rat, r_gld[vt], target_vol=0.175, max_lev=1.0)
    ge_last, gs_last = float(g_eq[-1]), float(gld_sh[-1])

    w_s2_52 = np.concatenate([w_s2_50, [0.0, 0.0]])
    w_s4_52 = np.concatenate([w_nn_seq[-1] * ge_last, [(1.0 - ge_last) * gs_last, (1.0 - ge_last) * (1.0 - gs_last)]])
    return {
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "bar_date": str(idx[-1])[:10],
        "tickers": list(SP100_50) + ["GLD", "BIL"],
        "vix": round(float(vix[-1]), 2),
        "vix3m": round(float(vix3m[-1]), 2),
        "vix_ratio": round(float(vix[-1] / max(vix3m[-1], 1.0)), 3),
        "airbag_stocks_pct": round(ge_last * 100.0, 1),
        "airbag_gld_pct": round((1.0 - ge_last) * gs_last * 100.0, 1),
        "airbag_bil_pct": round((1.0 - ge_last) * (1.0 - gs_last) * 100.0, 1),
        "spots_52": [round(float(x), 4) for x in raw_px[-1]],
        "adj_spots_52": [round(float(x), 4) for x in np.concatenate([closes[-1], [c_gld[-1], dfs["BIL"].set_index("datetime")["close"].reindex(idx).ffill().bfill().iloc[-1]]])],
        "s2_weights": [round(float(x), 4) for x in w_s2_52],
        "s4_weights": [round(float(x), 4) for x in w_s4_52],
    }


def update_stocks_paper_state(state_dir: Path, prefix: str, weights_key: str, dec: Dict[str, object], capital_usd: float, fee_bps: float = 1.5) -> Dict[str, object]:
    state_dir.mkdir(parents=True, exist_ok=True)
    sf = state_dir / f"{prefix}_state.json"
    lf = state_dir / f"{prefix}_trades.csv"
    n_tot = len(dec["tickers"])  # type: ignore[arg-type]
    st = json.loads(sf.read_text()) if sf.exists() else {"equity_usd": capital_usd, "peak_equity_usd": capital_usd, "current_weights": [0.0] * n_tot, "last_adj_spots": [0.0] * n_tot, "last_date": "", "total_fees_usd": 0.0, "rebalances": 0, "halted": False}
    eq = float(st["equity_usd"])
    pw = np.asarray(st["current_weights"], dtype=np.float64)
    ppx = np.asarray(st["last_adj_spots"], dtype=np.float64)
    cpx = np.asarray(dec["adj_spots_52"], dtype=np.float64)
    if st["last_date"] and st["last_date"] != dec["bar_date"] and np.all(ppx > 0):
        eq *= 1.0 + float(np.sum(pw * ((cpx - ppx) / ppx)))
    peak = max(float(st["peak_equity_usd"]), eq)
    dd = (peak - eq) / max(peak, 1e-8) * 100.0
    halted = bool(st.get("halted", False)) or (dd >= 15.0)
    tw = np.zeros(n_tot) if halted else np.asarray(dec[weights_key], dtype=np.float64)  # type: ignore[index]
    turn = float(np.sum(np.abs(tw - pw)))
    if turn > 0.03:
        fee = eq * turn * (fee_bps * 1e-4); eq -= fee
        st["current_weights"] = [round(float(x), 4) for x in tw]
        st["total_fees_usd"] = round(float(st["total_fees_usd"]) + fee, 4)
        st["rebalances"] = int(st["rebalances"]) + 1
        whdr = not lf.exists()
        with lf.open("a", newline="") as fp:
            w = csv.writer(fp)
            if whdr: w.writerow(["timestamp_utc", "bar_date", "turnover_l1", "fee_usd", "equity_usd"])
            w.writerow([dec["timestamp_utc"], dec["bar_date"], round(turn, 4), round(fee, 4), round(eq, 2)])
    st.update({"equity_usd": round(eq, 2), "peak_equity_usd": round(peak, 2), "drawdown_pct": round(dd, 3), "last_adj_spots": [float(x) for x in cpx], "last_date": dec["bar_date"], "halted": halted})
    sf.write_text(json.dumps(st, indent=2))
    return st


def _load_dotenv_if_present(env_path: Path) -> None:
    if not env_path.exists():
        return
    for raw in env_path.read_text().splitlines():
        line = raw.strip()
        if line and not line.startswith("#") and "=" in line:
            k, v = line.split("=", 1)
            os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


class AlpacaLiveStockBroker:
    """Production-hardened Alpaca v2 REST broker for fractional US stock/ETF rebalancing (Paper & Real Cash)."""

    def __init__(self, repo_root: Path, paper: bool = True, max_account_usd: float = 10000.0, kill_dd_pct: float = 12.0) -> None:
        _load_dotenv_if_present(repo_root / ".env")
        key = os.environ.get("ALPACA_API_KEY", "").strip()
        sec = os.environ.get("ALPACA_SECRET_KEY", "").strip()
        if not key or not sec or "your-alpaca" in key:
            raise RuntimeError("Missing ALPACA_API_KEY / ALPACA_SECRET_KEY in `.env` or environment.")
        self.base = "https://paper-api.alpaca.markets/v2" if paper else "https://api.alpaca.markets/v2"
        self.paper = paper
        self.max_usd = max_account_usd
        self.kill_dd_pct = kill_dd_pct
        self.guard_file = repo_root / "bot_state" / ("alpaca_paper_guard.json" if paper else "alpaca_live_guard.json")
        self.sess = requests.Session()
        self.sess.headers.update({"APCA-API-KEY-ID": key, "APCA-API-SECRET-KEY": sec})

    def rebalance_to_weights(self, tickers: List[str], weights: List[float]) -> Dict[str, object]:
        acct = self.sess.get(f"{self.base}/account", timeout=15); acct.raise_for_status()
        eq = float(acct.json()["equity"])
        g = json.loads(self.guard_file.read_text()) if self.guard_file.exists() else {"peak_equity": eq, "halted": False}
        peak = max(float(g["peak_equity"]), eq)
        dd = (peak - eq) / max(peak, 1e-8) * 100.0
        halted = bool(g.get("halted", False)) or (dd >= self.kill_dd_pct)
        self.guard_file.parent.mkdir(parents=True, exist_ok=True)
        self.guard_file.write_text(json.dumps({"peak_equity": round(peak, 2), "equity": round(eq, 2), "dd_pct": round(dd, 3), "halted": halted}, indent=2))
        if halted:
            return {"status": "HALTED_KILL_SWITCH", "equity_usd": eq, "dd_pct": round(dd, 2)}

        clk = self.sess.get(f"{self.base}/clock", timeout=15); clk.raise_for_status()
        if not bool(clk.json().get("is_open", False)):
            return {"status": "MARKET_CLOSED_SKIPPED", "equity_usd": eq, "next_open": clk.json().get("next_open")}

        self.sess.delete(f"{self.base}/orders", timeout=15)
        pos_resp = self.sess.get(f"{self.base}/positions", timeout=15); pos_resp.raise_for_status()
        cur_val = {p["symbol"]: float(p["market_value"]) for p in pos_resp.json()}
        deploy_usd = min(eq, self.max_usd) * 0.985
        tgt_val = {t.replace("-", "."): deploy_usd * float(w) for t, w in zip(tickers, weights) if w > 0.002}

        actions = []
        # 1. Close exited holdings and trim overweight positions FIRST so buying power frees immediately
        for sym, cv in cur_val.items():
            tv = tgt_val.get(sym, 0.0)
            if tv < 5.0:
                r = self.sess.delete(f"{self.base}/positions/{sym}", timeout=15)
                if r.ok: actions.append(f"CLOSE {sym} (${cv:.2f})")
            elif cv - tv > max(10.0, 0.02 * deploy_usd):
                diff = round(cv - tv, 2)
                r = self.sess.post(f"{self.base}/orders", json={"symbol": sym, "notional": str(diff), "side": "sell", "type": "market", "time_in_force": "day"}, timeout=15)
                if r.ok: actions.append(f"SELL {sym} ${diff:.2f}")
        if actions:
            time.sleep(1.5)
        # 2. Buy new and underweight holdings via fractional dollar notional orders
        for sym, tv in tgt_val.items():
            cv = cur_val.get(sym, 0.0)
            if tv - cv > max(10.0, 0.02 * deploy_usd):
                diff = round(tv - cv, 2)
                r = self.sess.post(f"{self.base}/orders", json={"symbol": sym, "notional": str(diff), "side": "buy", "type": "market", "time_in_force": "day"}, timeout=15)
                if r.ok: actions.append(f"BUY {sym} ${diff:.2f}")
        return {"status": "EXECUTED", "equity_usd": round(eq, 2), "deploy_usd": round(deploy_usd, 2), "orders": actions}


def main() -> None:
    p = argparse.ArgumentParser(description="Bots #5 (S2) & #6 (S4): S&P 100 Stock Runner + Alpaca Paper/Live Execution")
    p.add_argument("--source", choices=["yahoo", "local"], default="yahoo")
    p.add_argument("--mode", choices=["paper", "alpaca-paper", "alpaca-live"], default="paper")
    p.add_argument("--live-strategy", choices=["s4", "s2"], default="s4", help="Which stock strategy executes on Alpaca")
    p.add_argument("--confirm-live", action="store_true", help="Required safety flag for --mode alpaca-live real cash")
    p.add_argument("--capital-usd", type=float, default=10000.0)
    p.add_argument("--max-account-usd", type=float, default=10000.0)
    p.add_argument("--state-dir", default="bot_state")
    args = p.parse_args()

    if args.mode == "alpaca-live" and not args.confirm_live:
        raise SystemExit("Refusing real-cash Alpaca orders without `--confirm-live`.")

    repo = Path(__file__).resolve().parent
    sdir = repo / args.state_dir
    dfs = fetch_yahoo_50stock_recent("2y") if args.source == "yahoo" else load_local_50stock_recent(repo / "data" / "sota_equities")
    dec = infer_live_s2_and_s4(repo, dfs)
    st_s2 = update_stocks_paper_state(sdir, "bot5_s2_stocks", "s2_weights", dec, args.capital_usd)
    st_s4 = update_stocks_paper_state(sdir, "bot6_s4_stocks", "s4_weights", dec, args.capital_usd)

    tks: List[str] = dec["tickers"]  # type: ignore[assignment]
    w2, w4 = dec["s2_weights"], dec["s4_weights"]  # type: ignore[assignment]
    top2 = [(tks[i], round(w2[i] * 100, 2)) for i in np.argsort(-np.asarray(w2)) if w2[i] > 0.002]
    top4 = [(tks[i], round(w4[i] * 100, 2)) for i in np.argsort(-np.asarray(w4)) if w4[i] > 0.002]
    print(f"\n=== US Equities Bots #5 (S2) & #6 (S4) @ {dec['bar_date']} | VIX/VIX3M={dec['vix_ratio']} (Airbag Stocks={dec['airbag_stocks_pct']}%) ===")
    print(f"  Bot #5 [S2 12-1m ResMom] PaperEq=${st_s2['equity_usd']:,.2f} | Holdings: {top2}")
    print(f"  Bot #6 [S4 SOTA+Airbag ] PaperEq=${st_s4['equity_usd']:,.2f} | Holdings: {top4}")

    live_res = None
    if args.mode in ("alpaca-paper", "alpaca-live"):
        broker = AlpacaLiveStockBroker(repo, paper=(args.mode == "alpaca-paper"), max_account_usd=args.max_account_usd)
        live_res = broker.rebalance_to_weights(tks, w4 if args.live_strategy == "s4" else w2)
        print(f"  [{args.mode.upper()} -> {args.live_strategy.upper()}] {live_res}")
    (sdir / "stocks_fleet_summary.json").write_text(json.dumps({"bar_date": dec["bar_date"], "vix_ratio": dec["vix_ratio"], "bot5_s2_eq": st_s2["equity_usd"], "bot6_s4_eq": st_s4["equity_usd"], "s2_holdings": top2, "s4_holdings": top4, "alpaca_execution": live_res}, indent=2))


if __name__ == "__main__":
    main()
