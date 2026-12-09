"""Stage 2 Quant Lab: 2D `(Asset x Time)` Spatio-Spectral RG-FFTFlow Benchmark & Portfolio Sizing.

Compares on the aligned 10-asset 2-hour crypto panel (4-fold expanding OOS walk-forward):
  1. `Pooled 1D Per-Asset RG-FFTFlow` (shared 1D spectral RG flow, independent across assets)
  2. `2D Factor Time-Domain RealNVP` (asset eigenmode whitening + dense 120D RealNVP, no FFT/RG)
  3. `2D Asset x Time RG-FFTFlow` (asset eigenmode whitening x temporal RealFFT + 3-tier RG cascade)
And trains the production `checkpoints/asset_time_rg_2h.pt` checkpoint for live/paper portfolio use.
"""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Dict, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, TensorDataset

from fftflow import AssetTimeRGFFTFlow, RGFFTFlow
from paper_economic_value import build_2h_diurnal_7ch_features
from quant_lab.stage1_multi_asset import (
    UNIVERSE,
    build_multi_tsmom_weights,
    build_xsmom_weights,
    compute_causal_panel_signals,
    eval_multi_portfolio,
)
from timeframe_comparison import resample_ohlcv, select_device


def load_aligned_10asset_panel(
    data_dir: Path, lookback: int = 84, horizon: int = 12
) -> Tuple[pd.DatetimeIndex, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Builds aligned `(M, 10, 84, 7)` features, `(M, 10, 1)` vol anchors, and `(M, 10, 12)` targets."""
    dfs_2h = {}
    close_cols = []
    for pair in UNIVERSE:
        p = data_dir / f"{pair.lower().replace('-', '_')}_1h.csv"
        df_2h = resample_ohlcv(pd.read_csv(p, parse_dates=["datetime"]), "2h")
        df_2h = df_2h.drop_duplicates("datetime").sort_values("datetime").set_index("datetime")
        dfs_2h[pair] = df_2h
        close_cols.append(df_2h["close"].rename(pair))

    panel = pd.concat(close_cols, axis=1).sort_index().ffill(limit=3).dropna()
    btc_valid = dfs_2h["BTC-USD"].index.intersection(panel.index)
    common_idx = pd.DatetimeIndex(sorted(btc_valid))
    n_total = len(common_idx)
    n_assets = len(UNIVERSE)

    closes = np.zeros((n_total, n_assets), dtype=np.float64)
    x_list = []
    for j, pair in enumerate(UNIVERSE):
        sub_df = dfs_2h[pair].reindex(common_idx)
        sub_df["close"] = sub_df["close"].ffill(limit=3)
        for c in ("open", "high", "low"):
            sub_df[c] = sub_df[c].fillna(sub_df["close"])
        sub_df["volume"] = sub_df["volume"].fillna(0.0)
        sub = sub_df.reset_index().rename(columns={"index": "datetime"})
        closes[:, j] = sub["close"].to_numpy(dtype=np.float64)
        x_list.append(build_2h_diurnal_7ch_features(sub, lookback=lookback, horizon=horizon))

    rets = np.zeros_like(closes)
    rets[1:] = np.diff(np.log(closes), axis=0)
    valid_t = np.arange(lookback, n_total - horizon)
    past_idx = valid_t[:, None] + np.arange(-lookback + 1, 1)[None, :]
    r_win = rets[past_idx]  # (M, L, N)
    rv = np.maximum(np.sqrt(np.mean(r_win**2, axis=1) + 1e-10), 1e-5).astype(np.float32)[:, :, None]

    x_panel = np.stack(x_list, axis=1).astype(np.float32)  # (M, N, L, 7)
    y_panel = np.stack([rets[valid_t + k] for k in range(1, horizon + 1)], axis=-1).astype(np.float32)
    return common_idx, rets, x_panel, rv, y_panel


def crps_ensemble_1d(obs: np.ndarray, samples: np.ndarray) -> float:
    """Exact empirical CRPS `E|X - y| - 0.5 E|X - X'|` via sorted ensemble `O(S log S)`."""
    s_sorted = np.sort(samples, axis=1)
    n_s = s_sorted.shape[1]
    term1 = np.mean(np.abs(s_sorted - obs[:, None]), axis=1)
    weights = (2.0 * np.arange(1, n_s + 1) - n_s - 1.0)[None, :]
    term2 = np.sum(weights * s_sorted, axis=1) / (n_s * n_s)
    return float(np.mean(term1 - term2))


def train_2d_fold(
    model: AssetTimeRGFFTFlow,
    x_tr: np.ndarray,
    v_tr: np.ndarray,
    y_tr: np.ndarray,
    x_va: np.ndarray,
    v_va: np.ndarray,
    y_va: np.ndarray,
    device: torch.device,
    epochs: int = 14,
    lr: float = 7e-4,
) -> AssetTimeRGFFTFlow:
    model.fit_asset_basis(y_tr, v_tr, shrinkage=0.05)
    model = model.to(device)
    tr_loader = DataLoader(
        TensorDataset(torch.from_numpy(x_tr), torch.from_numpy(v_tr), torch.from_numpy(y_tr)),
        batch_size=128,
        shuffle=True,
        generator=torch.Generator().manual_seed(42),
    )
    va_loader = DataLoader(
        TensorDataset(torch.from_numpy(x_va), torch.from_numpy(v_va), torch.from_numpy(y_va)),
        batch_size=256,
    )
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=6e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=lr * 0.05)
    best_val = float("inf")
    best_state = copy.deepcopy(model.state_dict())

    for _ in range(epochs):
        model.train()
        for xb, vb, yb in tr_loader:
            xb, vb, yb = xb.to(device), vb.to(device), yb.to(device)
            opt.zero_grad()
            loss = -model.log_prob(yb, xb, vb).mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
        sched.step()

        model.eval()
        vnll, vn = 0.0, 0
        with torch.no_grad():
            for xb, vb, yb in va_loader:
                xb, vb, yb = xb.to(device), vb.to(device), yb.to(device)
                vnll += float((-model.log_prob(yb, xb, vb)).sum().item())
                vn += len(xb)
        if vnll / vn < best_val:
            best_val = vnll / vn
            best_state = copy.deepcopy(model.state_dict())

    model.load_state_dict(best_state)
    model.eval()
    return model


def train_pooled_1d_fold(
    x_tr: np.ndarray,
    v_tr: np.ndarray,
    y_tr: np.ndarray,
    x_va: np.ndarray,
    v_va: np.ndarray,
    y_va: np.ndarray,
    device: torch.device,
    epochs: int = 10,
    lr: float = 8e-4,
) -> RGFFTFlow:
    model = RGFFTFlow(
        lookback=84, horizon=12, in_channels=7, context_dim=64,
        ir_modes=3, ir_layers=5, uv_layers=2, time_layers=2, dropout=0.15, base_dist="student_t",
    ).to(device)
    tr_loader = DataLoader(
        TensorDataset(
            torch.from_numpy(x_tr.reshape(-1, 84, 7)),
            torch.from_numpy(v_tr.reshape(-1, 1)),
            torch.from_numpy(y_tr.reshape(-1, 12)),
        ),
        batch_size=512,
        shuffle=True,
        generator=torch.Generator().manual_seed(42),
    )
    va_loader = DataLoader(
        TensorDataset(
            torch.from_numpy(x_va.reshape(-1, 84, 7)),
            torch.from_numpy(v_va.reshape(-1, 1)),
            torch.from_numpy(y_va.reshape(-1, 12)),
        ),
        batch_size=1024,
    )
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=5e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=lr * 0.05)
    best_val = float("inf")
    best_state = copy.deepcopy(model.state_dict())

    for _ in range(epochs):
        model.train()
        for xb, vb, yb in tr_loader:
            xb, vb, yb = xb.to(device), vb.to(device), yb.to(device)
            opt.zero_grad()
            loss = -model.log_prob(yb, xb, vb).mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
        sched.step()
        model.eval()
        vnll, vn = 0.0, 0
        with torch.no_grad():
            for xb, vb, yb in va_loader:
                xb, vb, yb = xb.to(device), vb.to(device), yb.to(device)
                vnll += float((-model.log_prob(yb, xb, vb)).sum().item())
                vn += len(xb)
        if vnll / vn < best_val:
            best_val = vnll / vn
            best_state = copy.deepcopy(model.state_dict())
    model.load_state_dict(best_state)
    model.eval()
    return model


def eval_2d_samples(
    model: AssetTimeRGFFTFlow,
    x_arr: np.ndarray,
    v_arr: np.ndarray,
    y_arr: np.ndarray,
    device: torch.device,
    num_samples: int = 384,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    lls, s1_list, s24_list = [], [], []
    with torch.no_grad():
        for st in range(0, len(x_arr), 128):
            xb = torch.from_numpy(x_arr[st : st + 128]).to(device)
            vb = torch.from_numpy(v_arr[st : st + 128]).to(device)
            yb = torch.from_numpy(y_arr[st : st + 128]).to(device)
            lls.append(model.log_prob(yb, xb, vb).cpu().numpy())
            sims = model.sample_trajectories(xb, vb, num_samples=num_samples)
            s1_list.append(sims[:, :, :, 0].cpu().numpy())
            s24_list.append(sims.sum(dim=-1).cpu().numpy())
    return np.concatenate(lls), np.concatenate(s1_list), np.concatenate(s24_list)


def eval_pooled_1d_samples(
    model: RGFFTFlow,
    x_arr: np.ndarray,
    v_arr: np.ndarray,
    y_arr: np.ndarray,
    device: torch.device,
    num_samples: int = 384,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    lls, s1_list, s24_list = [], [], []
    n_a = x_arr.shape[1]
    with torch.no_grad():
        for st in range(0, len(x_arr), 64):
            xb = torch.from_numpy(x_arr[st : st + 64]).to(device)
            vb = torch.from_numpy(v_arr[st : st + 64]).to(device)
            yb = torch.from_numpy(y_arr[st : st + 64]).to(device)
            b = xb.shape[0]
            lp = model.log_prob(yb.reshape(b * n_a, 12), xb.reshape(b * n_a, 84, 7), vb.reshape(b * n_a, 1))
            lls.append(lp.reshape(b, n_a).sum(dim=1).cpu().numpy())
            sims = model.sample_trajectories(
                xb.reshape(b * n_a, 84, 7), vb.reshape(b * n_a, 1), num_samples=num_samples
            ).reshape(b, n_a, num_samples, 12).permute(0, 2, 1, 3)
            s1_list.append(sims[:, :, :, 0].cpu().numpy())
            s24_list.append(sims.sum(dim=-1).cpu().numpy())
    return np.concatenate(lls), np.concatenate(s1_list), np.concatenate(s24_list)


def portfolio_cvar95(sims_step1_row: np.ndarray, weights: np.ndarray) -> float:
    """Computes 5% Expected Shortfall (`CVaR_95`) of `weights @ r_step1` from `(S, N)` joint samples."""
    pnl = sims_step1_row @ weights
    k = max(int(len(pnl) * 0.05), 1)
    worst = np.partition(pnl, k - 1)[:k]
    return float(max(-worst.mean(), 1e-6))


def direction_matched_cvar_scale(
    weights: np.ndarray, sims_cur_row: np.ndarray, va_sims_ref: np.ndarray
) -> float:
    """Scale-invariant conditional tail risk multiplier `P40_val(CVaR95(w)) / Cond_CVaR95(w | X_t)`."""
    pred_cvar = portfolio_cvar95(sims_cur_row, weights)
    pnl_va = va_sims_ref @ weights  # (K_va, S_sub)
    k = max(int(pnl_va.shape[1] * 0.05), 1)
    va_cvars = -np.partition(pnl_va, k - 1, axis=1)[:, :k].mean(axis=1)
    ref_cvar = float(np.maximum(np.percentile(va_cvars, 40), 1e-6))
    return float(np.clip(ref_cvar / pred_cvar, 0.55, 1.05))


def apply_direction_matched_cvar_sizing(
    w_base: np.ndarray,
    sims_oos: np.ndarray,
    fold_va_refs: list[Tuple[int, int, np.ndarray]],
) -> np.ndarray:
    """Locks direction-matched joint `CVaR_95` risk multiplier on portfolio entry/rebalance events."""
    w_out = np.zeros_like(w_base)
    for rel_s, rel_e, va_ref in fold_va_refs:
        cur_mult = 1.0
        for i in range(rel_s, rel_e):
            wi = w_base[i]
            if np.sum(np.abs(wi)) < 1e-6:
                cur_mult = 1.0
                w_out[i] = 0.0
                continue
            prev_wi = np.zeros_like(wi) if i == 0 else w_base[i - 1]
            if np.sum(np.abs(wi - prev_wi)) > 1e-5 or i == rel_s:
                cur_mult = direction_matched_cvar_scale(wi, sims_oos[i], va_ref)
            scaled = wi * cur_mult
            g = float(np.sum(np.abs(scaled)))
            w_out[i] = scaled / g if g > 1.0 else scaled
    return w_out


def subsample_va_sims(va_s1: np.ndarray, max_bars: int = 128, max_s: int = 128) -> np.ndarray:
    idx = np.linspace(0, len(va_s1) - 1, num=min(max_bars, len(va_s1)), dtype=int)
    return va_s1[idx, :max_s, :].astype(np.float32)


def main() -> None:
    repo_root = Path(__file__).resolve().parent.parent
    data_dir = repo_root.parent / "quant_lab" / "data"
    device = select_device()

    ts_all, rets, x_panel, rv_panel, y_panel = load_aligned_10asset_panel(data_dir, lookback=84, horizon=12)
    sig = compute_causal_panel_signals(rets, lookback=84, horizon=12)
    ts = ts_all[sig["valid_t"]]
    m_bars, n_assets = len(ts), len(UNIVERSE)
    print(f"Loaded 2D Asset x Time Panel: {m_bars:,} windows x {n_assets} assets x 12 steps on {device}")

    start_oos = int(m_bars * 0.50)
    n_folds = 4
    fold_size = (m_bars - start_oos) // n_folds
    n_oos = m_bars - start_oos

    ll_1d, ll_2d_nvp, ll_2d_rg = np.zeros(n_oos), np.zeros(n_oos), np.zeros(n_oos)
    s1_1d = np.zeros((n_oos, 384, n_assets), dtype=np.float32)
    s1_2d_nvp = np.zeros((n_oos, 384, n_assets), dtype=np.float32)
    s1_2d_rg = np.zeros((n_oos, 384, n_assets), dtype=np.float32)
    s24_1d = np.zeros((n_oos, 384, n_assets), dtype=np.float32)
    s24_2d_nvp = np.zeros((n_oos, 384, n_assets), dtype=np.float32)
    s24_2d_rg = np.zeros((n_oos, 384, n_assets), dtype=np.float32)

    fold_va_1d, fold_va_2d_nvp, fold_va_2d_rg = [], [], []
    btc_1d_scale = np.ones(n_oos, dtype=np.float64)
    last_eigvals, last_dfs = None, None

    for f in range(n_folds):
        te_s = start_oos + f * fold_size
        te_e = m_bars if f == n_folds - 1 else te_s + fold_size
        rel_s, rel_e = te_s - start_oos, te_e - start_oos
        va_len = max(int((te_s - 12) * 0.15), 80)
        tr_e = te_s - 12 - va_len
        va_s, va_e = tr_e + 12, te_s - 12

        # 1. Pooled 1D Per-Asset RG-FFTFlow (No Asset Axis)
        torch.manual_seed(42 + f)
        np.random.seed(42 + f)
        m_1d = train_pooled_1d_fold(
            x_panel[:tr_e], rv_panel[:tr_e], y_panel[:tr_e],
            x_panel[va_s:va_e], rv_panel[va_s:va_e], y_panel[va_s:va_e], device,
        )
        _, va_s1_1d, _ = eval_pooled_1d_samples(m_1d, x_panel[va_s:va_e], rv_panel[va_s:va_e], y_panel[va_s:va_e], device)
        ll_1d[rel_s:rel_e], s1_1d[rel_s:rel_e], s24_1d[rel_s:rel_e] = eval_pooled_1d_samples(
            m_1d, x_panel[te_s:te_e], rv_panel[te_s:te_e], y_panel[te_s:te_e], device
        )
        fold_va_1d.append((rel_s, rel_e, subsample_va_sims(va_s1_1d)))
        p40_btc = float(np.percentile(va_s1_1d[:, :, 0].std(axis=1), 40))
        btc_1d_scale[rel_s:rel_e] = np.clip(
            p40_btc / (s1_1d[rel_s:rel_e, :, 0].std(axis=1) + 1e-8), 0.55, 1.05
        )

        # 2. 2D Whitened Factor Time-Domain RealNVP (Asset Axis, No FFT/RG)
        torch.manual_seed(42 + f)
        np.random.seed(42 + f)
        m_2d_nvp = AssetTimeRGFFTFlow(
            n_assets=n_assets, lookback=84, horizon=12, in_channels=7, context_dim=64, use_spectral_rg=False
        )
        m_2d_nvp = train_2d_fold(
            m_2d_nvp, x_panel[:tr_e], rv_panel[:tr_e], y_panel[:tr_e],
            x_panel[va_s:va_e], rv_panel[va_s:va_e], y_panel[va_s:va_e], device,
        )
        _, va_s1_nvp, _ = eval_2d_samples(m_2d_nvp, x_panel[va_s:va_e], rv_panel[va_s:va_e], y_panel[va_s:va_e], device)
        ll_2d_nvp[rel_s:rel_e], s1_2d_nvp[rel_s:rel_e], s24_2d_nvp[rel_s:rel_e] = eval_2d_samples(
            m_2d_nvp, x_panel[te_s:te_e], rv_panel[te_s:te_e], y_panel[te_s:te_e], device
        )
        fold_va_2d_nvp.append((rel_s, rel_e, subsample_va_sims(va_s1_nvp)))

        # 3. 2D Asset x Time RG-FFTFlow (Full Spatio-Spectral 3-Tier RG Cascade)
        torch.manual_seed(42 + f)
        np.random.seed(42 + f)
        m_2d_rg = AssetTimeRGFFTFlow(
            n_assets=n_assets, lookback=84, horizon=12, in_channels=7, context_dim=64,
            macro_asset_modes=3, ir_time_modes=2, macro_ir_layers=4, idio_ir_layers=2, uv_layers=2,
            use_spectral_rg=True,
        )
        m_2d_rg = train_2d_fold(
            m_2d_rg, x_panel[:tr_e], rv_panel[:tr_e], y_panel[:tr_e],
            x_panel[va_s:va_e], rv_panel[va_s:va_e], y_panel[va_s:va_e], device,
        )
        _, va_s1_2d, _ = eval_2d_samples(m_2d_rg, x_panel[va_s:va_e], rv_panel[va_s:va_e], y_panel[va_s:va_e], device)
        ll_2d_rg[rel_s:rel_e], s1_2d_rg[rel_s:rel_e], s24_2d_rg[rel_s:rel_e] = eval_2d_samples(
            m_2d_rg, x_panel[te_s:te_e], rv_panel[te_s:te_e], y_panel[te_s:te_e], device
        )
        fold_va_2d_rg.append((rel_s, rel_e, subsample_va_sims(va_s1_2d)))
        last_eigvals = m_2d_rg.whitener.eigvals.detach().cpu().numpy().tolist()
        last_dfs = m_2d_rg.df.detach().cpu().numpy().tolist()
        print(
            f"  [Fold {f+1}/4] 120D Joint LL | 1D-Pooled: {ll_1d[rel_s:rel_e].mean():+7.2f} | "
            f"2D-RealNVP: {ll_2d_nvp[rel_s:rel_e].mean():+7.2f} | 2D-RG-FFTFlow: {ll_2d_rg[rel_s:rel_e].mean():+7.2f}"
        )

    # A. Out-of-Sample Joint Probabilistic & Multi-Asset Tail Metrics
    y24_true = y_panel[start_oos:].sum(axis=-1)  # (N_oos, 10)
    basket24_true = y24_true.mean(axis=1) * 1e4  # in bps
    disp24_true = y24_true.std(axis=1) * 1e4     # in bps

    prob_metrics = {}
    for label, ll_arr, s24_arr in [
        ("1. Pooled 1D Per-Asset RG-FFTFlow", ll_1d, s24_1d),
        ("2. 2D Factor Time-Domain RealNVP (No FFT/RG)", ll_2d_nvp, s24_2d_nvp),
        ("3. 2D Asset x Time RG-FFTFlow (Ours)", ll_2d_rg, s24_2d_rg),
    ]:
        b_sim = s24_arr.mean(axis=-1) * 1e4  # (N_oos, S)
        d_sim = s24_arr.std(axis=-1) * 1e4   # (N_oos, S)
        q05 = np.percentile(b_sim, 5, axis=1)
        var5_breach = float(np.mean(basket24_true < q05) * 100.0)
        prob_metrics[label] = {
            "joint_120d_ll_nats": round(float(ll_arr.mean()), 2),
            "basket_24h_crps_bps": round(crps_ensemble_1d(basket24_true, b_sim), 2),
            "disp_24h_crps_bps": round(crps_ensemble_1d(disp24_true, d_sim), 2),
            "basket_var05_breach_pct": round(var5_breach, 2),
            "basket_var05_calib_err_pct": round(abs(var5_breach - 5.0), 2),
        }

    print("\n=== A. 10-Asset x 12-Step (120D) Probabilistic OOS Benchmark ===")
    for k, m in prob_metrics.items():
        print(
            f"  {k:<45} | Joint LL: {m['joint_120d_ll_nats']:+7.2f} nats | "
            f"Basket CRPS: {m['basket_24h_crps_bps']:6.2f} bps | Disp CRPS: {m['disp_24h_crps_bps']:5.2f} bps | "
            f"5% VaR Breach: {m['basket_var05_breach_pct']:5.2f}%"
        )

    # B. OOS Portfolio Sizing Comparison (2025-03 -> 2026-11, 3 bps/leg)
    tl_oos = sig["t_long"][start_oos:]
    ts_oos_sig = sig["t_short"][start_oos:]
    rv_oos = sig["rv"][start_oos:]
    id_oos = sig["idio_score"][start_oos:]
    bt_oos = sig["beta"][start_oos:]
    rn_oos = sig["r_next"][start_oos:]
    dt_oos = ts[start_oos:]

    w_ts_base = build_multi_tsmom_weights(tl_oos, ts_oos_sig, rv_oos, flow_scale=None, max_gross=1.0)
    w_xs_base = build_xsmom_weights(id_oos, rv_oos, bt_oos, rebal_every=12, disp_thresh=1.15)
    w_static = 0.65 * w_ts_base + 0.55 * w_xs_base
    g_st = np.sum(np.abs(w_static), axis=1, keepdims=True)
    w_static = np.where(g_st > 1.0, w_static / np.maximum(g_st, 1e-8), w_static)

    w_ts_btc1d = build_multi_tsmom_weights(tl_oos, ts_oos_sig, rv_oos, flow_scale=btc_1d_scale, max_gross=1.0)
    w_btc1d = 0.65 * w_ts_btc1d + 0.55 * (w_xs_base * btc_1d_scale[:, None])
    g_b1 = np.sum(np.abs(w_btc1d), axis=1, keepdims=True)
    w_btc1d = np.where(g_b1 > 1.0, w_btc1d / np.maximum(g_b1, 1e-8), w_btc1d)

    w_indep_1d = apply_direction_matched_cvar_sizing(w_static, s1_1d, fold_va_1d)
    w_nvp_2d = apply_direction_matched_cvar_sizing(w_static, s1_2d_nvp, fold_va_2d_nvp)
    w_joint_2d = apply_direction_matched_cvar_sizing(w_static, s1_2d_rg, fold_va_2d_rg)

    portfolios = {
        "1. 10-Asset Combo (No Flow Sizing)": w_static,
        "2. Combo + 1D BTC Macro Gate (Stage 1)": w_btc1d,
        "3. Combo + Pooled 1D Flow (Indep CVaR)": w_indep_1d,
        "4. Combo + 2D RealNVP (No FFT/RG)": w_nvp_2d,
        "5. Combo + 2D Asset x Time RG-FFTFlow": w_joint_2d,
    }

    print("\n=== B. OOS Multi-Asset Portfolio Risk-Sizing (2025-03 -> 2026-11, 3 bps/leg) ===")
    trade_summary, eq_curves, dd_curves = {}, {}, {}
    for name, w_mat in portfolios.items():
        m, eq, dd, _ = eval_multi_portfolio(w_mat, rn_oos, dt_oos, fee_bps=3.0)
        trade_summary[name] = m
        eq_curves[name] = eq
        dd_curves[name] = dd
        print(
            f"  {name:<42} | Net: {m['net_cum_pct']:+6.2f}% (CAGR {m['cagr_pct']:+5.2f}%) | "
            f"Sharpe: {m['net_sharpe']:+5.2f} | MaxDD: {m['max_dd_pct']:6.2f}% | "
            f"Calmar: {m['calmar']:+5.2f} | Turn: {m['total_turnover_x']:5.1f}x"
        )

    # C. Train Full-History Production 2D Asset x Time RG-FFTFlow Checkpoint
    va_prod_len = max(int(m_bars * 0.12), 200)
    tr_prod_e = m_bars - 12 - va_prod_len
    va_prod_s = tr_prod_e + 12
    torch.manual_seed(2026)
    np.random.seed(2026)
    prod_model = AssetTimeRGFFTFlow(
        n_assets=n_assets, lookback=84, horizon=12, in_channels=7, context_dim=64,
        macro_asset_modes=3, ir_time_modes=2, macro_ir_layers=4, idio_ir_layers=2, uv_layers=2,
        use_spectral_rg=True,
    )
    prod_model = train_2d_fold(
        prod_model, x_panel[:tr_prod_e], rv_panel[:tr_prod_e], y_panel[:tr_prod_e],
        x_panel[va_prod_s:], rv_panel[va_prod_s:], y_panel[va_prod_s:], device, epochs=15,
    )
    _, va_prod_s1, _ = eval_2d_samples(
        prod_model, x_panel[va_prod_s:], rv_panel[va_prod_s:], y_panel[va_prod_s:], device
    )
    ckpt_dir = repo_root / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = ckpt_dir / "asset_time_rg_2h.pt"
    torch.save(
        {
            "universe": UNIVERSE,
            "model_config": {
                "n_assets": n_assets, "lookback": 84, "horizon": 12, "in_channels": 7, "context_dim": 64,
                "macro_asset_modes": 3, "ir_time_modes": 2, "macro_ir_layers": 4, "idio_ir_layers": 2, "uv_layers": 2,
            },
            "state_dict": prod_model.state_dict(),
            "val_btc_p40": float(np.percentile(va_prod_s1[:, :, 0].std(axis=1), 40)),
            "va_sims_ref": subsample_va_sims(va_prod_s1),
            "eigvals": prod_model.whitener.eigvals.detach().cpu().numpy().tolist(),
            "student_t_dfs": prod_model.df.detach().cpu().numpy().tolist(),
        },
        ckpt_path,
    )
    print(f"\nSaved production 2D Asset x Time RG-FFTFlow checkpoint -> {ckpt_path}")

    out_dir = repo_root / "outputs"
    out_dir.mkdir(parents=True, exist_ok=True)
    res_json = {
        "oos_period": f"{str(dt_oos[0])[:10]} -> {str(dt_oos[-1])[:10]}",
        "oos_bars": int(n_oos),
        "probabilistic_120d_oos": prob_metrics,
        "portfolio_oos_3bps": trade_summary,
        "learned_eigenvalues": last_eigvals,
        "learned_student_t_dfs": last_dfs,
    }
    (out_dir / "stage2_asset_time_results.json").write_text(json.dumps(res_json, indent=2))

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6))
    for name, eq in eq_curves.items():
        lw = 2.2 if "2D Asset" in name else 1.4
        axes[0].plot(dt_oos, (eq - 1.0) * 100.0, label=name, linewidth=lw)
    axes[0].set_title("OOS Cumulative Net Return (3 bps/leg)")
    axes[0].set_ylabel("Return (%)")
    axes[0].grid(alpha=0.3)
    axes[0].legend(fontsize=7.5)

    for name, dd in dd_curves.items():
        lw = 2.2 if "2D Asset" in name else 1.3
        axes[1].plot(dt_oos, dd, label=name, linewidth=lw)
    axes[1].set_title("OOS Underwater Drawdown (%)")
    axes[1].set_ylabel("Drawdown (%)")
    axes[1].grid(alpha=0.3)

    modes = np.arange(1, n_assets + 1)
    ev = np.array(prod_model.whitener.eigvals.detach().cpu().numpy())
    axes[2].bar(modes, ev / ev.sum() * 100.0, color="#1f77b4", alpha=0.85)
    axes[2].axvline(3.5, color="#d62728", linestyle="--", label="Macro IR / Idio IR Cutoff")
    axes[2].set_title("Asset Axis Eigenmode Variance Share (%)")
    axes[2].set_xlabel("Orthogonal Asset Eigenmode m")
    axes[2].set_ylabel("Cross-Sectional Variance (%)")
    axes[2].legend(fontsize=8)
    axes[2].grid(alpha=0.3)

    fig.tight_layout()
    fig.savefig(out_dir / "stage2_asset_time_flow.png", dpi=160)
    plt.close(fig)
    print(f"Saved results & figure -> {out_dir / 'stage2_asset_time_flow.png'}")


if __name__ == "__main__":
    main()
