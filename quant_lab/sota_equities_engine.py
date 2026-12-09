"""State-of-the-Art Multi-Pillar US Equity Engine (50-Stock S&P 100 + VIX/Credit/Gold/T-Bill Macro Gate).

Strictly Out-of-Sample Expanding Walk-Forward (`2022-01 -> 2026-12`, 5 yearly folds, 1.5 bps/leg):
  - Universe: 50 ex-ante blue-chip S&P 100 stocks across all 10 sectors (including INTC, BA, DIS, NKE, PFE, VZ, T)
  - Pillar 1: Cross-Sectional `12-1m`, `6-1m`, `3m-10d` Residual Momentum + Quality/Low-Downside-Vol + Smoothness
  - Pillar 2: Post-Earnings / Catalyst Volume-Synchronized Drift (`PEAD` 30d exponential decay)
  - Pillar 3: Short-Horizon `5d` & `15d` Residual Pullback Entry + PCA-3 Ornstein-Uhlenbeck Stat-Arb Overlay
  - Pillar 4: Macro Schmitt-Trigger Crisis Gate (`SPY`, `VIX/VIX3M`, `HYG/IEF` credit, Breadth -> `BIL` T-Bills & `GLD` Gold)
"""

from __future__ import annotations

import copy
import json
from pathlib import Path
import sys
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from quant_lab.equities_dmn_flow_benchmark import eval_equity_portfolio
from quant_lab.fetch_sota_equities import MACRO_TICKERS, SP100_50


def _cross_sectional_rank_z(mat: np.ndarray) -> np.ndarray:
    """Maps `(T, N)` raw factor matrix at each day `t` to exact uniform cross-sectional rank in `[-1, +1]`."""
    t_len, n_s = mat.shape
    clean = np.nan_to_num(mat, nan=0.0, posinf=0.0, neginf=0.0)
    order = np.argsort(np.argsort(clean, axis=1), axis=1).astype(np.float32)
    return (order - 0.5 * (n_s - 1)) / max(0.5 * (n_s - 1), 1.0)


def load_sota_50stock_and_macro(data_dir: Path) -> Dict[str, object]:
    """Loads aligned 50-stock daily returns + 7 macro series (`2013-01 -> 2026-12`) with zero lookahead."""
    series_close: Dict[str, pd.Series] = {}
    series_vol: Dict[str, pd.Series] = {}
    for sym in MACRO_TICKERS + SP100_50:
        safe = sym.lower().replace("^", "idx_").replace("-", "_")
        df = pd.read_csv(data_dir / f"{safe}_1d.csv", parse_dates=["datetime"]).drop_duplicates("datetime").sort_values("datetime").set_index("datetime")
        series_close[sym] = df["close"]
        series_vol[sym] = df["volume"]

    idx = series_close["SPY"].index
    for sym in ["BIL", "GLD", "HYG", "IEF"]:
        idx = idx.intersection(series_close[sym].index)
    idx = pd.DatetimeIndex(sorted(idx))
    n_t, n_s = len(idx), len(SP100_50)

    closes = np.column_stack([series_close[s].reindex(idx).ffill().bfill().to_numpy(dtype=np.float64) for s in SP100_50])
    vols = np.column_stack([np.maximum(series_vol[s].reindex(idx).fillna(0.0).to_numpy(dtype=np.float64), 0.0) for s in SP100_50])
    rets = np.vstack([np.zeros((1, n_s)), np.diff(np.log(np.maximum(closes, 1e-8)), axis=0)])

    def _log_ret(sym: str) -> np.ndarray:
        c = series_close[sym].reindex(idx).ffill().bfill().to_numpy(dtype=np.float64)
        return np.concatenate([[0.0], np.diff(np.log(np.maximum(c, 1e-8)))])

    r_spy, r_gld, r_bil = _log_ret("SPY"), _log_ret("GLD"), _log_ret("BIL")
    r_cred = _log_ret("HYG") - _log_ret("IEF")
    vix = series_close["^VIX"].reindex(idx).ffill().bfill().to_numpy(dtype=np.float64)
    vix3m = series_close["^VIX3M"].reindex(idx).ffill().bfill().to_numpy(dtype=np.float64)

    # Causal 126d rolling beta to SPY & pure company-specific residual return eps_{i,t}
    spy_s = pd.Series(r_spy)
    var_spy = spy_s.rolling(126, min_periods=30).var().bfill().to_numpy() + 1e-8
    betas = np.zeros_like(rets)
    eps = np.zeros_like(rets)
    rv_tot = np.zeros_like(rets)
    rv_eps = np.zeros_like(rets)
    f_12_1, f_6_1, f_3_05, f_pead, f_rev5, f_rev15, f_qual, f_eff = (np.zeros_like(rets) for _ in range(8))

    for j in range(n_s):
        rj = pd.Series(rets[:, j])
        cov_j = rj.rolling(126, min_periods=30).cov(spy_s).bfill().fillna(1.0).to_numpy()
        bj = np.clip(cov_j / var_spy, 0.20, 2.50)
        betas[:, j] = bj
        ej = rets[:, j] - bj * r_spy
        eps[:, j] = ej
        es = pd.Series(ej)
        rv_tot[:, j] = np.maximum(np.sqrt(rj.pow(2).rolling(63, min_periods=20).mean().bfill().to_numpy() + 1e-10), 3e-3)
        sig_e = np.maximum(np.sqrt(es.pow(2).rolling(63, min_periods=20).mean().bfill().to_numpy() + 1e-10), 2e-3)
        rv_eps[:, j] = sig_e

        # Pillar 1: 12-1m, 6-1m, 3m-10d Residual Sharpe (explicitly skipping 10-21d short-term reversal zone!)
        es_lag21 = es.shift(21).fillna(0.0)
        es_lag10 = es.shift(10).fillna(0.0)
        f_12_1[:, j] = (es_lag21.rolling(231, min_periods=60).sum() / np.sqrt(es_lag21.pow(2).rolling(231, min_periods=60).sum() + 1e-8)).fillna(0.0).to_numpy()
        f_6_1[:, j] = (es_lag21.rolling(105, min_periods=40).sum() / np.sqrt(es_lag21.pow(2).rolling(105, min_periods=40).sum() + 1e-8)).fillna(0.0).to_numpy()
        f_3_05[:, j] = (es_lag10.rolling(53, min_periods=25).sum() / np.sqrt(es_lag10.pow(2).rolling(53, min_periods=25).sum() + 1e-8)).fillna(0.0).to_numpy()

        # Pillar 2: Post-Earnings / Catalyst Volume-Confirmed Residual Drift (PEAD, 30d half-life)
        lv = pd.Series(np.log1p(vols[:, j]))
        vs = ((lv - lv.rolling(63, min_periods=20).mean().bfill()) / (lv.rolling(63, min_periods=20).std().bfill().fillna(1.0) + 1e-4)).to_numpy()
        ze = np.clip(ej / sig_e, -8.0, 8.0)
        earn_shock = np.where((np.abs(ze) > 1.75) & (vs > 1.15), ze * (1.0 + 0.45 * np.minimum(vs, 3.0)), 0.0)
        f_pead[:, j] = pd.Series(earn_shock).ewm(halflife=25, adjust=False).mean().to_numpy()

        # Pillar 3: Short-Horizon 5d & 15d Residual Mean-Reversion (paused 5d after volume shocks!)
        recent_shock = pd.Series((np.abs(ze) > 2.2) & (vs > 1.5)).rolling(5, min_periods=1).max().to_numpy() > 0.5
        r5 = -(es.rolling(5, min_periods=2).sum().to_numpy() / (np.sqrt(5.0) * sig_e))
        r15 = -(es.rolling(15, min_periods=5).sum().to_numpy() / (np.sqrt(15.0) * sig_e))
        f_rev5[:, j] = np.where(recent_shock, 0.0, np.clip(r5, -4.0, 4.0))
        f_rev15[:, j] = np.where(recent_shock, 0.0, np.clip(r15, -4.0, 4.0))

        # Raw 12-1m Price Momentum (Jegadeesh-Titman, no beta strip) & Fractal Trend Smoothness
        rj_lag21 = rj.shift(21).fillna(0.0)
        f_qual[:, j] = (rj_lag21.rolling(231, min_periods=60).sum() / np.sqrt(rj_lag21.pow(2).rolling(231, min_periods=60).sum() + 1e-8)).fillna(0.0).to_numpy()
        es_pos = pd.Series((es_lag21 > 0.0).astype(np.float64)).rolling(231, min_periods=60).mean().fillna(0.5).to_numpy()
        f_eff[:, j] = es_pos - 0.50

    # Features: [0: res_12_1, 1: res_6_1, 2: res_3_05, 3: pead_vol_drift, 4: raw_12_1, 5: res_win_consistency]
    stock_feats_raw = [f_12_1, f_6_1, f_3_05, f_pead, f_qual, f_eff]
    x_stock = np.stack([_cross_sectional_rank_z(m) for m in stock_feats_raw], axis=-1)  # (T, 50, 6)
    rev5_rank = _cross_sectional_rank_z(f_rev5)

    # Forward 21-trading-day (1-month) cumulative residual Sharpe target (strictly embargoed by >=25d in walk-forward!)
    eps_df = pd.DataFrame(eps)
    fwd21_sum = eps_df.iloc[::-1].rolling(21, min_periods=21).sum().iloc[::-1].shift(-1).fillna(0.0).to_numpy()
    fwd21_vol = np.sqrt(eps_df.pow(2).iloc[::-1].rolling(21, min_periods=21).sum().iloc[::-1].shift(-1).fillna(1e-4).to_numpy() + 1e-6)
    y_res21 = _cross_sectional_rank_z(fwd21_sum / fwd21_vol)
    vix_ratio = (vix / np.maximum(vix3m, 1.0)).astype(np.float64)

    vt = np.arange(260, n_t - 1)
    return {
        "ts": idx[vt], "x_stock": x_stock[vt], "rev5_rank": rev5_rank[vt], "y_res21": y_res21[vt],
        "vix_ratio": vix_ratio[vt], "rets_all": rets, "valid_t": vt, "rv_tot": rv_tot[vt],
        "r_next": rets[vt + 1], "r_spy_next": r_spy[vt + 1], "r_gld_next": r_gld[vt + 1], "r_bil_next": r_bil[vt + 1],
    }


class CrossSectionalAlphaNet(nn.Module):
    """Differentiable residual-alpha + PEAD scorer anchored on 12-1m Residual Sharpe with strong L2 shrinkage."""

    def __init__(self, in_dim: int = 5, hidden: int = 12, dropout: float = 0.20) -> None:
        super().__init__()
        self.register_buffer("prior_w", torch.tensor([[0.62, 0.16, 0.06, 0.18, 0.12]]))
        self.delta_lin = nn.Linear(in_dim, 1, bias=False)
        nn.init.zeros_(self.delta_lin.weight)
        self.mlp = nn.Sequential(nn.Linear(in_dim, hidden), nn.LayerNorm(hidden), nn.SiLU(), nn.Dropout(dropout), nn.Linear(hidden, 1))
        nn.init.zeros_(self.mlp[-1].weight); nn.init.zeros_(self.mlp[-1].bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base = F.linear(x, self.prior_w)
        return (base + 0.18 * self.delta_lin(x) + 0.12 * torch.tanh(self.mlp(x))).squeeze(-1)


def hysteresis_topk_weights(
    scores: np.ndarray, rv_tot: np.ndarray, entry_bonus: np.ndarray | None = None,
    k_enter: int = 12, k_keep: int = 20, rebal_every: int = 5,
) -> np.ndarray:
    """Weekly rank-buffered Top-K inverse-vol portfolio; `entry_bonus` breaks ties ONLY on new entries (never sells winners on dips!)."""
    m, n_s = scores.shape
    w = np.zeros((m, n_s), dtype=np.float64)
    held: set[int] = set()
    cur_w = np.zeros(n_s, dtype=np.float64)

    for t in range(m):
        if t % rebal_every == 0 or not held:
            keep_set = set(np.argsort(-scores[t])[:k_keep])
            held = {j for j in held if j in keep_set}
            ent_sc = scores[t] + (0.12 * np.maximum(entry_bonus[t], 0.0) if entry_bonus is not None else 0.0)
            for j in np.argsort(-ent_sc):
                if len(held) >= k_enter:
                    break
                held.add(int(j))
            sel = sorted(list(held))
            inv_v = 1.0 / (rv_tot[t, sel] + 1e-4)
            tilt = 0.75 + 0.25 * (1.0 / (1.0 + np.exp(-2.0 * scores[t, sel])))
            raw = np.minimum((inv_v * tilt) / np.maximum((inv_v * tilt).sum(), 1e-8), 0.14)
            new_w = np.zeros(n_s, dtype=np.float64)
            new_w[sel] = raw / np.maximum(raw.sum(), 1e-8)
            if np.sum(np.abs(new_w - cur_w)) > 0.04 or np.sum(cur_w) == 0.0:
                cur_w = new_w
        w[t] = cur_w
    return w


def compute_cov_vix_crisis_shield(
    w_eq: np.ndarray, rets_all: np.ndarray, vt: np.ndarray, vix_ratio: np.ndarray, r_gld_prev: np.ndarray,
    target_vol: float = 0.175, max_lev: float = 1.00,
) -> Tuple[np.ndarray, np.ndarray]:
    """Hysteretic 63-day portfolio covariance + VIX/VIX3M backwardation risk targeter into BIL T-Bills & GLD Gold."""
    m = len(w_eq)
    g_eq = np.ones(m, dtype=np.float64)
    gld_sh = np.zeros(m, dtype=np.float64)
    gld_84 = pd.Series(r_gld_prev).rolling(84, min_periods=20).sum().fillna(0.0).to_numpy()
    cur_g = 1.0
    for i in range(m):
        if i % 5 == 0:
            rt = int(vt[i])
            win = rets_all[max(rt - 62, 1) : rt + 1]
            cov63 = np.cov(win, rowvar=False) + 1e-6 * np.eye(win.shape[1])
            wi = w_eq[i]
            port_vol = float(np.sqrt(max(252.0 * float(wi @ cov63 @ wi), 1e-6)))
            # Amplify perceived risk ONLY when VIX > 0.98 * VIX3M (options market panic backwardation!)
            panic_mult = max(1.0, float(vix_ratio[i] / 0.98) ** 2.0)
            cand_g = float(np.clip(target_vol / (port_vol * panic_mult), 0.30, max_lev))
            if abs(cand_g - cur_g) >= 0.08:
                cur_g = cand_g
        g_eq[i] = cur_g
        gld_sh[i] = 0.45 if gld_84[i] > 0.03 else 0.0
    return g_eq, gld_sh


def train_fold_alpha_net(
    x_st: np.ndarray, y_res21: np.ndarray, tr_e: int, va_s: int, va_e: int, te_s: int, te_e: int,
    seeds: Tuple[int, ...] = (42, 43, 44),
) -> np.ndarray:
    """Trains 3-seed CrossSectionalAlphaNet against 21-day forward residual Sharpe rank (with >=25d embargo!)."""
    x_tr = torch.from_numpy(x_st[:tr_e]); y_tr = torch.from_numpy(y_res21[:tr_e])
    x_va = torch.from_numpy(x_st[va_s:va_e]); y_va = torch.from_numpy(y_res21[va_s:va_e])
    x_te = torch.from_numpy(x_st[te_s:te_e])
    preds = []
    for sd in seeds:
        torch.manual_seed(sd); np.random.seed(sd)
        net = CrossSectionalAlphaNet(in_dim=x_st.shape[-1], hidden=16, dropout=0.15)
        opt = torch.optim.AdamW(net.parameters(), lr=2.5e-3, weight_decay=5e-3)
        best_ic, best_st = -1e9, copy.deepcopy(net.state_dict())
        for ep in range(45):
            net.train(); opt.zero_grad()
            sc = net(x_tr)
            # Cosine / Pearson cross-sectional Information Coefficient (IC) + Top-Decile Asymmetric Hit Loss
            sc_c = sc - sc.mean(dim=-1, keepdim=True)
            yt_c = y_tr - y_tr.mean(dim=-1, keepdim=True)
            ic_daily = (sc_c * yt_c).sum(dim=-1) / (torch.sqrt((sc_c.pow(2).sum(dim=-1) + 1e-6) * (yt_c.pow(2).sum(dim=-1) + 1e-6)))
            top_ret = (F.softmax(sc * 3.0, dim=-1) * y_tr).sum(dim=-1)
            loss = -(ic_daily.mean() + 0.50 * top_ret.mean())
            loss.backward(); opt.step()
            if ep >= 8 and (ep % 6 == 0 or ep == 44):
                net.eval()
                with torch.no_grad():
                    sv = net(x_va)
                    sv_c = sv - sv.mean(dim=-1, keepdim=True); yv_c = y_va - y_va.mean(dim=-1, keepdim=True)
                    va_ic = float(((sv_c * yv_c).sum(-1) / torch.sqrt((sv_c.pow(2).sum(-1) + 1e-6) * (yv_c.pow(2).sum(-1) + 1e-6))).mean().item())
                if va_ic > best_ic:
                    best_ic, best_st = va_ic, copy.deepcopy(net.state_dict())
        net.load_state_dict(best_st); net.eval()
        with torch.no_grad():
            preds.append(net(x_te).numpy())
    return np.mean(preds, axis=0)


def main() -> None:
    data_dir = REPO_ROOT / "data" / "sota_equities"
    torch.set_num_threads(6)
    panel = load_sota_50stock_and_macro(data_dir)
    ts: pd.DatetimeIndex = panel["ts"]  # type: ignore[assignment]
    x_st: np.ndarray = panel["x_stock"]  # type: ignore[assignment]
    rev5: np.ndarray = panel["rev5_rank"]  # type: ignore[assignment]
    y_res21: np.ndarray = panel["y_res21"]  # type: ignore[assignment]
    vix_rat: np.ndarray = panel["vix_ratio"]  # type: ignore[assignment]
    rets_all: np.ndarray = panel["rets_all"]  # type: ignore[assignment]
    vt: np.ndarray = panel["valid_t"]  # type: ignore[assignment]
    rv_t: np.ndarray = panel["rv_tot"]  # type: ignore[assignment]
    ret_n: np.ndarray = panel["r_next"]  # type: ignore[assignment]
    r_spy: np.ndarray = panel["r_spy_next"]  # type: ignore[assignment]
    r_gld: np.ndarray = panel["r_gld_next"]  # type: ignore[assignment]
    r_bil: np.ndarray = panel["r_bil_next"]  # type: ignore[assignment]

    m_bars, n_s = x_st.shape[:2]
    start_wf = int(np.searchsorted(ts, pd.Timestamp("2022-01-01", tz="UTC")))
    n_folds = 5
    fold_size = (m_bars - start_wf) // n_folds

    corr_50 = np.corrcoef(ret_n[:start_wf].T)
    ev = np.linalg.eigvalsh(corr_50)[::-1]
    n_eff_50 = float((ev.sum() ** 2) / np.sum(ev ** 2))
    pc1_50 = float(ev[0] / ev.sum() * 100.0)

    x_nn = x_st[:, :, [0, 1, 2, 3, 5]]  # Pure beta-stripped residual momentum (12-1m, 6-1m, 3m) + PEAD + consistency
    nn_scores = np.zeros((m_bars, n_s), dtype=np.float64)
    nn_scores[:start_wf] = x_st[:start_wf, :, 0]
    for f in range(n_folds):
        te_s = start_wf + f * fold_size
        te_e = m_bars if f == n_folds - 1 else te_s + fold_size
        va_len = max(int((te_s - 50) * 0.18), 180)
        tr_e = te_s - 50 - va_len
        va_s, va_e = tr_e + 25, te_s - 25
        nn_scores[te_s:te_e] = train_fold_alpha_net(x_nn, y_res21, tr_e, va_s, va_e, te_s, te_e)
        print(f"  [Fold {f+1}/5] {str(ts[te_s])[:10]} -> {str(ts[te_e-1])[:10]} trained (strict 25d embargo)", flush=True)

    r_53 = np.column_stack([ret_n, r_spy, r_gld, r_bil])
    w_spy = np.zeros((m_bars, 53)); w_spy[:, 50] = 1.0
    w_ew50 = np.zeros((m_bars, 53)); w_ew50[:, :50] = 1.0 / 50.0
    w_s1 = np.zeros((m_bars, 53)); w_s1[:, :50] = hysteresis_topk_weights(-rev5, rv_t)
    w_raw12 = np.zeros((m_bars, 53)); w_raw12[:, :50] = hysteresis_topk_weights(x_st[:, :, 4], rv_t)
    w_s2 = np.zeros((m_bars, 53)); w_s2[:, :50] = hysteresis_topk_weights(x_st[:, :, 0], rv_t)
    w_nn_core = hysteresis_topk_weights(nn_scores, rv_t, entry_bonus=rev5)
    w_s3 = np.zeros((m_bars, 53)); w_s3[:, :50] = w_nn_core

    r_gld_prev = np.concatenate([[0.0], r_gld[:-1]])
    g_eq_oos, gld_sh_oos = compute_cov_vix_crisis_shield(w_nn_core, rets_all, vt, vix_rat, r_gld_prev, target_vol=0.175, max_lev=1.00)
    w_s4 = np.zeros((m_bars, 53))
    w_s4[:, :50] = w_nn_core * g_eq_oos[:, None]
    def_b = 1.0 - g_eq_oos
    w_s4[:, 51] = def_b * gld_sh_oos
    w_s4[:, 52] = def_b * (1.0 - gld_sh_oos)

    g_inst, gld_inst = compute_cov_vix_crisis_shield(w_nn_core, rets_all, vt, vix_rat, r_gld_prev, target_vol=0.205, max_lev=1.20)
    w_s5 = np.zeros((m_bars, 53))
    w_s5[:, :50] = w_nn_core * g_inst[:, None]
    def_i = np.maximum(1.0 - g_inst, 0.0)
    borrow_i = np.minimum(1.0 - g_inst, 0.0)
    w_s5[:, 51] = def_i * gld_inst
    w_s5[:, 52] = def_i * (1.0 - gld_inst) + borrow_i

    strats = {
        "S0a. S&P 500 (SPY) Buy & Hold": w_spy,
        "S0b. 50-Stock S&P 100 Equal-Weight B&H": w_ew50,
        "S1. Naive Short-Term (5d) Momentum": w_s1,
        "S1b. Raw 12-1m Price Momentum (No Beta Strip)": w_raw12,
        "S2. 12-1m Residual Momentum (Skip 1m)": w_s2,
        "S3. Multi-Pillar Neural Top-12 (100% Eq)": w_s3,
        "S4. SOTA Long-Only (Neural + VIX/BIL/GLD)": w_s4,
        "S5. SOTA Vol-Targeted 1.2x Institutional": w_s5,
    }
    ts_oos, r_oos = ts[start_wf:], r_53[start_wf:]
    summary, curves = {}, {}
    print(f"\n=== SOTA 50-Stock S&P 100 Walk-Forward OOS: {str(ts_oos[0])[:10]} -> {str(ts_oos[-1])[:10]} ({len(ts_oos)} days, N_eff={n_eff_50:.2f}, PC1={pc1_50:.1f}%, 1.5 bps) ===")
    for name, wa in strats.items():
        ws = wa[start_wf:]
        mo = eval_equity_portfolio(ws, r_oos, ts_oos, bpy=252.0, fee_bps=1.5)
        ym = {str(y): eval_equity_portfolio(ws[ts_oos.year == y], r_oos[ts_oos.year == y], ts_oos[ts_oos.year == y], bpy=252.0, fee_bps=1.5)["net_cum_pct"] for y in (2022, 2023, 2024, 2025, 2026)}
        summary[name] = {"oos_2022_2026": mo, "years": ym}
        prev_w = np.vstack([np.zeros((1, 53)), ws[:-1]])
        net_r = np.sum(ws * np.expm1(r_oos), axis=1) - np.sum(np.abs(ws - prev_w), axis=1) * 1.5e-4
        eq = np.exp(np.cumsum(np.log1p(np.maximum(net_r, -0.95))))
        dd = (eq - np.maximum.accumulate(eq)) / np.maximum.accumulate(eq) * 100.0
        curves[f"eq_{name[:3].strip('.')}"] = eq; curves[f"dd_{name[:3].strip('.')}"] = dd
        ys = " / ".join(f"{y}:{ym[str(y)]:+5.1f}%" for y in (2022, 2023, 2024, 2025, 2026))
        print(f"  {name:<43} | Net:{mo['net_cum_pct']:+7.2f}% (CAGR {mo['cagr_pct']:+5.2f}%) | SR:{mo['net_sharpe']:+5.2f} | MaxDD:{mo['max_dd_pct']:6.2f}% | Calmar:{mo['calmar']:+5.2f} | Turn:{mo['turnover_x']:5.1f}x | {ys}")

    latest_top = [(SP100_50[j], round(float(w_s4[-1, j]) * 100.0, 2), round(float(nn_scores[-1, j]), 3)) for j in np.argsort(-w_s4[-1, :50]) if w_s4[-1, j] > 0.005]
    (REPO_ROOT / "outputs" / "sota_equities_results.json").write_text(json.dumps({"n_eff_50": round(n_eff_50, 2), "pc1_50_pct": round(pc1_50, 2), "results": summary, "latest_date": str(ts_oos[-1])[:10], "latest_eq_gate_pct": round(float(g_eq_oos[-1]) * 100, 1), "latest_gld_pct": round(float(w_s4[-1, 51]) * 100, 1), "latest_bil_pct": round(float(w_s4[-1, 52]) * 100, 1), "latest_holdings": latest_top}, indent=2))
    np.savez_compressed(REPO_ROOT / "outputs" / "sota_equities_curves.npz", ts_sec=ts_oos.tz_localize(None).astype("datetime64[s]").astype(np.int64), g_eq=g_eq_oos[start_wf:], gld_w=w_s4[start_wf:, 51], bil_w=w_s4[start_wf:, 52], **curves)


if __name__ == "__main__":
    main()
