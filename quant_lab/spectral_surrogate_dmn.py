"""1-Month Block Mixing & Long-Mode FFT Phase-Randomized Surrogate Training for Regime DMNs.

Tests whether breaking secular calendar-year drift via:
  (1) 1-Month (360-bar = 30d) block-permuted regime mixing,
  (2) Long-mode Fourier phase randomization (`rfft` phase shifts on periods >= 5d + zeroed DC mode,
      preserving cross-asset coherence and high-frequency UV jump/volatility phases), and
  (3) Hybrid Long-Mode FFT phase shifts + 1-Month volatility-envelope block mixing
improves strictly out-of-sample 2024-2026 walk-forward generalization on BTC and 10-Coin portfolios.
"""

from __future__ import annotations

import copy
import json
from pathlib import Path
import sys
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from paper_economic_value import entry_locked_positions
from quant_lab.deep_regime_nn import (
    CostAwareRegimeDMN,
    actions_to_portfolio_weights,
    build_regime_features,
)
from quant_lab.stage1_multi_asset import (
    UNIVERSE,
    build_multi_tsmom_weights,
    compute_causal_panel_signals,
    eval_multi_portfolio,
)
from quant_lab.stage2_asset_time_flow import load_aligned_10asset_panel
from timeframe_comparison import resample_ohlcv, select_device

def extract_raw_envelopes(data_dir: Path, common_idx: pd.DatetimeIndex) -> Tuple[np.ndarray, np.ndarray]:
    """Extracts strictly causal volume-surge and unsigned high-low log-range envelopes `(N_total, N_a)`."""
    n_tot, n_a = len(common_idx), len(UNIVERSE)
    v_surge = np.zeros((n_tot, n_a), dtype=np.float64)
    hl_raw = np.zeros((n_tot, n_a), dtype=np.float64)
    for j, pair in enumerate(UNIVERSE):
        p = data_dir / f"{pair.lower().replace('-', '_')}_1h.csv"
        df_2h = resample_ohlcv(pd.read_csv(p, parse_dates=["datetime"]), "2h")
        df_2h = df_2h.drop_duplicates("datetime").sort_values("datetime").set_index("datetime").reindex(common_idx)
        df_2h["close"] = df_2h["close"].ffill(limit=3)
        for c in ("open", "high", "low"):
            df_2h[c] = df_2h[c].fillna(df_2h["close"])
        df_2h["volume"] = df_2h["volume"].fillna(0.0)
        lv = pd.Series(np.log1p(np.maximum(df_2h["volume"].to_numpy(dtype=np.float64), 0.0)))
        lv_m = lv.rolling(84, min_periods=12).mean().bfill()
        lv_sd = lv.rolling(84, min_periods=12).std().bfill().fillna(1.0) + 1e-4
        v_surge[:, j] = ((lv.ewm(span=6, adjust=False).mean() - lv_m) / lv_sd).to_numpy()
        hi, lo = df_2h["high"].to_numpy(dtype=np.float64), df_2h["low"].to_numpy(dtype=np.float64)
        hl_raw[:, j] = np.log(np.maximum(hi, lo) / np.maximum(lo, 1e-8))
    return v_surge, hl_raw


def features_from_synthetic_path(
    rets_sub: np.ndarray, v_surge_sub: np.ndarray, hl_sub: np.ndarray, lookback: int = 84
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Computes exact 12-channel causal DMN features `(M, N_a, 12)`, `r_next`, and `vr` on a synthetic path."""
    sig = compute_causal_panel_signals(rets_sub, lookback=lookback, horizon=1)
    vt = sig["valid_t"]
    n_tot, n_a = rets_sub.shape
    t_6h, t_3d, t_14d = np.zeros_like(rets_sub), np.zeros_like(rets_sub), np.zeros_like(rets_sub)
    macd, rng_exp, body_conv = np.zeros_like(rets_sub), np.zeros_like(rets_sub), np.zeros_like(rets_sub)
    for j in range(n_a):
        r_s = pd.Series(rets_sub[:, j])
        rv_s = np.maximum(np.sqrt(r_s.pow(2).rolling(84, min_periods=12).mean().bfill().to_numpy() + 1e-10), 1e-5)
        rn_s = pd.Series(np.clip(rets_sub[:, j] / rv_s, -10.0, 10.0))
        t_6h[:, j] = rn_s.rolling(3, min_periods=1).sum().to_numpy() / np.sqrt(3.0)
        t_3d[:, j] = rn_s.rolling(36, min_periods=6).sum().to_numpy() / np.sqrt(36.0)
        t_14d[:, j] = rn_s.rolling(168, min_periods=24).sum().to_numpy() / np.sqrt(168.0)
        macd[:, j] = (r_s.ewm(span=12, adjust=False).mean() - r_s.ewm(span=48, adjust=False).mean()).to_numpy() / rv_s * np.sqrt(12.0)
        hl_c = np.maximum(hl_sub[:, j], np.abs(rets_sub[:, j]) * 1.05)
        rng_exp[:, j] = pd.Series(hl_c).ewm(span=12, adjust=False).mean().to_numpy() / rv_s - 1.2
        body = rets_sub[:, j] / (hl_c + 1e-8)
        body_conv[:, j] = pd.Series(body).rolling(12, min_periods=2).mean().fillna(0.0).to_numpy() * 2.5
    btc_7d = np.broadcast_to(sig["t_long"][:, 0:1], sig["t_long"].shape)
    btc_24h = np.broadcast_to(sig["t_short"][:, 0:1], sig["t_short"].shape)
    feats = np.stack(
        [t_6h[vt], sig["t_short"], t_3d[vt], sig["t_long"], t_14d[vt], macd[vt],
         v_surge_sub[vt], rng_exp[vt], body_conv[vt], btc_7d, btc_24h, sig["idio_score"]],
        axis=-1,
    )
    ref_v = pd.Series(sig["rv"][:, 0]).expanding(min_periods=60).median().bfill().to_numpy()
    vr = np.clip(ref_v[:, None] / (sig["rv"] + 1e-8), 0.35, 1.15).astype(np.float32)
    return np.clip(feats, -6.0, 6.0).astype(np.float32), sig["r_next"].astype(np.float32), vr

def permute_monthly_blocks(
    arrs: List[np.ndarray], rng: np.random.Generator, block_bars: int = 360, random_sign_first: bool = False
) -> List[np.ndarray]:
    """Splits arrays `(T, N)` into 1-month (`360 x 2h = 30d`) intervals and shuffles month order."""
    n_t = arrs[0].shape[0]
    blocks = [(s, min(s + block_bars, n_t)) for s in range(0, n_t, block_bars) if min(s + block_bars, n_t) - s >= 96]
    if len(blocks) <= 1:
        return [a.copy() for a in arrs]
    order = rng.permutation(len(blocks))
    signs = rng.choice([-1.0, 1.0], size=len(blocks)) if random_sign_first else np.ones(len(blocks))
    outs = []
    for idx_a, a in enumerate(arrs):
        segs = []
        for k_pos, b_idx in enumerate(order):
            s, e = blocks[b_idx]
            seg = a[s:e].copy()
            if idx_a == 0 and random_sign_first:
                seg = (seg - seg.mean(axis=0, keepdims=True)) * signs[k_pos]
            segs.append(seg)
        outs.append(np.concatenate(segs, axis=0))
    return outs


def fft_long_mode_phase_shift(
    rets_tr: np.ndarray,
    vs_tr: np.ndarray,
    hl_tr: np.ndarray,
    rng: np.random.Generator,
    min_period_bars: int = 60,
    mix_month_vol: bool = False,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Randomizes Fourier phases of long macro modes (`period >= 5d = 60 bars`) and zeroes DC year drift."""
    n_t, n_a = rets_tr.shape
    sig_env = np.zeros_like(rets_tr)
    for j in range(n_a):
        r_s = pd.Series(rets_tr[:, j])
        sig_env[:, j] = np.maximum(np.sqrt(r_s.pow(2).rolling(48, min_periods=12).mean().bfill().to_numpy() + 1e-10), 1e-5)
    z_std = np.clip(rets_tr / sig_env, -8.0, 8.0)

    z_hat = np.fft.rfft(z_std, axis=0)
    z_hat[0, :] = 0.0  # Zero DC secular drift so good vs. bad calendar years carry zero bias
    k_max = max(n_t // min_period_bars, 3)
    k_max = min(k_max, z_hat.shape[0] - 1)
    # Shared macro phase shift across all assets preserves exact cross-spectral correlation matrix
    phi_macro = rng.uniform(-np.pi, np.pi, size=(k_max, 1))
    z_hat[1 : k_max + 1, :] = z_hat[1 : k_max + 1, :] * np.exp(1j * phi_macro)
    # Random global parity reflection on remaining UV microstructure so jump asymmetry doesn't bias long/short
    uv_sign = float(rng.choice([-1.0, 1.0]))
    z_hat[k_max + 1 :, :] = z_hat[k_max + 1 :, :] * uv_sign
    z_surr = np.fft.irfft(z_hat, n=n_t, axis=0)

    if mix_month_vol:
        sig_env, vs_use, hl_use = permute_monthly_blocks([sig_env, vs_tr, hl_tr], rng, block_bars=360)
        z_surr = z_surr[: len(sig_env)]
    else:
        vs_use, hl_use = vs_tr, hl_tr
    return z_surr * sig_env, vs_use, hl_use

def build_training_chunks(
    mode: str,
    f_real: np.ndarray,
    r_real: np.ndarray,
    vr_real: np.ndarray,
    rets_raw_tr: np.ndarray,
    vs_raw_tr: np.ndarray,
    hl_raw_tr: np.ndarray,
    seed: int,
    single_asset: bool,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Builds `(L=128, K_total, N_use, F)` chunk bank for chronological, month-mixed, or FFT-surrogate modes."""
    rng = np.random.default_rng(seed * 97 + 13)
    seq_len, stride = 96, 64
    paths: List[Tuple[np.ndarray, np.ndarray, np.ndarray]] = (
        [(f_real, r_real, vr_real)] if mode == "chronological" else []
    )

    if mode == "month_mix":
        for _ in range(5):
            r_m, vs_m, hl_m = permute_monthly_blocks(
                [rets_raw_tr, vs_raw_tr, hl_raw_tr], rng, block_bars=360, random_sign_first=True
            )
            paths.append(features_from_synthetic_path(r_m, vs_m, hl_m))
    elif mode in ("fft_long", "hybrid_fft_month"):
        mix_v = mode == "hybrid_fft_month"
        for _ in range(5):
            r_s, vs_s, hl_s = fft_long_mode_phase_shift(
                rets_raw_tr, vs_raw_tr, hl_raw_tr, rng, min_period_bars=60, mix_month_vol=mix_v
            )
            paths.append(features_from_synthetic_path(r_s, vs_s, hl_s))

    f_all, r_all, vr_all = [], [], []
    for fp, rp, vrp in paths:
        if single_asset:
            fp, rp, vrp = fp[:, 0:1, :], rp[:, 0:1], np.ones_like(rp[:, 0:1], dtype=np.float32)
        n_p = len(fp)
        starts = list(range(0, max(n_p - seq_len, 1), stride)) or [0]
        if n_p < seq_len:
            continue
        for s in starts:
            f_all.append(fp[s : s + seq_len])
            r_all.append(rp[s : s + seq_len])
            vr_all.append(vrp[s : s + seq_len])
    return np.stack(f_all, axis=1), np.stack(r_all, axis=1), np.stack(vr_all, axis=1)

def train_and_predict_surrogate_fold(
    mode: str,
    feats_all: np.ndarray,
    r_next_all: np.ndarray,
    vr_all: np.ndarray,
    rets_raw: np.ndarray,
    vs_raw: np.ndarray,
    hl_raw: np.ndarray,
    valid_t: np.ndarray,
    tr_e: int,
    va_s: int,
    va_e: int,
    te_s: int,
    te_e: int,
    device: torch.device,
    single_asset: bool = False,
    epochs: int = 26,
) -> np.ndarray:
    """Trains a 3-seed unconstrained 871-param DMN under `mode` and predicts strictly OOS `[te_s:te_e]`."""
    raw_tr_end = int(valid_t[tr_e - 1]) + 1
    f_va = feats_all[va_s:va_e, 0:1, :] if single_asset else feats_all[va_s:va_e]
    r_va = r_next_all[va_s:va_e, 0:1] if single_asset else r_next_all[va_s:va_e]
    vr_va = np.ones_like(r_va, dtype=np.float32) if single_asset else vr_all[va_s:va_e]
    f_va_t, r_va_t, vr_va_t = (torch.from_numpy(x).to(device) for x in (f_va, r_va, vr_va))

    warm_s = max(te_s - 32, 0)
    f_eval_np = feats_all[warm_s:te_e, 0:1, :] if single_asset else feats_all[warm_s:te_e]
    f_eval_t = torch.from_numpy(f_eval_np).to(device)
    slot_scale = 1.0 if single_asset else 0.32
    preds = []

    for sd in (42, 43, 44):
        fc_np, rc_np, vrc_np = build_training_chunks(
            mode, feats_all[:tr_e], r_next_all[:tr_e], vr_all[:tr_e],
            rets_raw[:raw_tr_end], vs_raw[:raw_tr_end], hl_raw[:raw_tr_end], sd, single_asset,
        )
        torch.manual_seed(sd)
        np.random.seed(sd)
        model = CostAwareRegimeDMN(in_dim=feats_all.shape[-1], hidden=24, dropout=0.15, symmetric=False).to(device)
        fc, rc, vrc = (torch.from_numpy(x).to(device) for x in (fc_np, rc_np, vrc_np))
        seq_l, n_k, n_a, d_f = fc.shape

        opt = torch.optim.AdamW(model.parameters(), lr=2.8e-3, weight_decay=2e-3)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=2e-4)
        best_va_sr = -1e9
        best_state = copy.deepcopy(model.state_dict())

        for ep in range(epochs):
            model.train()
            opt.zero_grad()
            # Subsample up to 96 chunks per step so surrogate modes take identical compute & batch variance
            if n_k > 96:
                idx_k = torch.randperm(n_k, device=device)[:96]
                fc_b, rc_b, vrc_b = fc[:, idx_k], rc[:, idx_k], vrc[:, idx_k]
            else:
                fc_b, rc_b, vrc_b = fc, rc, vrc
            kb = fc_b.shape[1]
            a = model.rollout(fc_b.reshape(seq_l, kb * n_a, d_f), soft=True).reshape(seq_l, kb, n_a)
            w_raw = slot_scale * a * vrc_b
            w = w_raw / torch.clamp(w_raw.abs().sum(dim=-1, keepdim=True), min=1.0)
            turn = (w - torch.cat([w[:1].detach(), w[:-1]], dim=0)).abs().sum(dim=-1)
            rp = ((w * rc_b).sum(dim=-1) - 5.5e-4 * turn)[8:].reshape(-1)
            sr = rp.mean() / torch.sqrt(rp.var() + 1e-8)
            so = rp.mean() / torch.sqrt(F.relu(-rp).pow(2).mean() + 1e-8)
            min_act, max_act = (0.06, 0.35) if single_asset else (0.04, 0.24)
            loss = -(sr + 0.30 * so) + 6.0 * F.relu(min_act - a.abs().mean()) + 2.5 * F.relu(a.abs().mean() - max_act)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.5)
            opt.step()
            sched.step()

            if ep >= 5 and (ep % 5 == 0 or ep == epochs - 1):
                model.eval()
                with torch.no_grad():
                    if mode != "chronological":
                        f_both = torch.cat([f_va_t, f_va_t * model.flip_sign.view(1, 1, -1)], dim=1)
                        a_both = model.rollout(f_both, soft=False)
                        av, av_m = a_both[:, :n_a], a_both[:, n_a:]
                    else:
                        av = model.rollout(f_va_t, soft=False)
                    act_v = float((av.abs() > 0.05).float().mean().item())
                    wv_raw = slot_scale * av * vr_va_t
                    wv = wv_raw / torch.clamp(wv_raw.abs().sum(dim=-1, keepdim=True), min=1.0)
                    tv = (wv - torch.cat([torch.zeros_like(wv[:1]), wv[:-1]], dim=0)).abs().sum(dim=-1)
                    rv_net = (wv * r_va_t).sum(dim=-1) - 3.0e-4 * tv
                    if mode != "chronological":
                        wvm_raw = slot_scale * av_m * vr_va_t
                        wvm = wvm_raw / torch.clamp(wvm_raw.abs().sum(dim=-1, keepdim=True), min=1.0)
                        tvm = (wvm - torch.cat([torch.zeros_like(wvm[:1]), wvm[:-1]], dim=0)).abs().sum(dim=-1)
                        rv_net = torch.cat([rv_net, (wvm * (-r_va_t)).sum(dim=-1) - 3.0e-4 * tvm], dim=0)
                    va_sr = float((rv_net.mean() / (rv_net.std() + 1e-8)).item())
                    if act_v < 0.03 or act_v > (0.55 if single_asset else 0.38):
                        va_sr -= 3.0
                if va_sr > best_va_sr:
                    best_va_sr = va_sr
                    best_state = copy.deepcopy(model.state_dict())

        model.load_state_dict(best_state)
        model.eval()
        with torch.no_grad():
            a_seq = model.rollout(f_eval_t, soft=False).cpu().numpy()
        preds.append(a_seq[te_s - warm_s :])

    ens = np.mean(preds, axis=0)
    out = np.zeros_like(ens)
    cur = np.zeros(ens.shape[1], dtype=np.float64)
    for i in range(len(ens)):
        cand = np.where(np.abs(ens[i]) < 0.14, 0.0, ens[i])
        cur = np.where((cand != 0.0) & (np.abs(cand - cur) < 0.09), cur, cand)
        out[i] = cur
    return out


def main() -> None:
    repo_root = Path(__file__).resolve().parent.parent
    data_dir = repo_root.parent / "quant_lab" / "data"
    # 871-param sequential Schmitt-trigger cell fits in 3.5 KB L1 cache (much faster on CPU than tiny CUDA launches)
    torch.set_num_threads(6)
    device = torch.device("cpu")

    ts_all, rets_raw, _, _, _ = load_aligned_10asset_panel(data_dir, lookback=84, horizon=12)
    sig = compute_causal_panel_signals(rets_raw, lookback=84, horizon=12)
    feats = build_regime_features(data_dir, ts_all, sig["valid_t"], rets_raw, sig)
    vs_raw, hl_raw = extract_raw_envelopes(data_dir, ts_all)

    ts = ts_all[sig["valid_t"]]
    m_bars, n_a = len(ts), len(UNIVERSE)
    ref_vol = pd.Series(sig["rv"][:, 0]).expanding(min_periods=60).median().bfill().to_numpy()
    vr_all = np.clip(ref_vol[:, None] / (sig["rv"] + 1e-8), 0.35, 1.15).astype(np.float32)
    r_next_f32 = sig["r_next"].astype(np.float32)

    start_wf = int(np.searchsorted(ts, pd.Timestamp("2024-01-01", tz="UTC")))
    n_folds = 6
    fold_size = (m_bars - start_wf) // n_folds
    modes = ["chronological", "month_mix", "fft_long", "hybrid_fft_month"]

    act_btc = {m: np.zeros((m_bars, 1), dtype=np.float64) for m in modes}
    act_10 = {m: np.zeros((m_bars, n_a), dtype=np.float64) for m in modes}

    print(f"Testing Month-Mixing & Long-Mode FFT Surrogates on {m_bars - start_wf:,} OOS bars ({device})...")
    for f in range(n_folds):
        te_s = start_wf + f * fold_size
        te_e = m_bars if f == n_folds - 1 else te_s + fold_size
        va_len = max(int((te_s - 12) * 0.16), 140)
        tr_e = te_s - 12 - va_len
        va_s, va_e = tr_e + 12, te_s - 12

        for m in modes:
            act_btc[m][te_s:te_e] = train_and_predict_surrogate_fold(
                m, feats, r_next_f32, vr_all, rets_raw, vs_raw, hl_raw, sig["valid_t"],
                tr_e, va_s, va_e, te_s, te_e, device, single_asset=True,
            )
            act_10[m][te_s:te_e] = train_and_predict_surrogate_fold(
                m, feats, r_next_f32, vr_all, rets_raw, vs_raw, hl_raw, sig["valid_t"],
                tr_e, va_s, va_e, te_s, te_e, device, single_asset=False,
            )
        print(f"  [Fold {f+1}/6] {str(ts[te_s])[:10]} -> {str(ts[te_e-1])[:10]} complete")

    al_btc = (
        (np.abs(sig["t_long"][:, 0]) > 1.25)
        & (np.sign(sig["t_long"][:, 0]) == np.sign(sig["t_short"][:, 0]))
        & (np.abs(sig["t_short"][:, 0]) > 0.60)
    )
    w_btc_rule = np.zeros_like(sig["r_next"])
    w_btc_rule[:, 0] = entry_locked_positions(al_btc, np.sign(sig["t_long"][:, 0]), np.ones(m_bars))
    w_10_rule = build_multi_tsmom_weights(sig["t_long"], sig["t_short"], sig["rv"], flow_scale=None, max_gross=1.0)

    strategies = {
        "A0. BTC Simple TSMOM (Rule)": w_btc_rule,
        "A1. BTC DMN (Chronological)": actions_to_portfolio_weights(act_btc["chronological"], sig["rv"], ref_vol, single_asset=True),
        "A2. BTC DMN (1-Month Block Mix)": actions_to_portfolio_weights(act_btc["month_mix"], sig["rv"], ref_vol, single_asset=True),
        "A3. BTC DMN (Long-Mode FFT Shift)": actions_to_portfolio_weights(act_btc["fft_long"], sig["rv"], ref_vol, single_asset=True),
        "A4. BTC DMN (Hybrid FFT + Month Vol)": actions_to_portfolio_weights(act_btc["hybrid_fft_month"], sig["rv"], ref_vol, single_asset=True),
        "B0. 10-Coin Simple TSMOM (Rule)": w_10_rule,
        "B1. 10-Coin DMN (Chronological)": actions_to_portfolio_weights(act_10["chronological"], sig["rv"], ref_vol, single_asset=False),
        "B2. 10-Coin DMN (1-Month Block Mix)": actions_to_portfolio_weights(act_10["month_mix"], sig["rv"], ref_vol, single_asset=False),
        "B3. 10-Coin DMN (Long-Mode FFT Shift)": actions_to_portfolio_weights(act_10["fft_long"], sig["rv"], ref_vol, single_asset=False),
        "B4. 10-Coin DMN (Hybrid FFT + Month Vol)": actions_to_portfolio_weights(act_10["hybrid_fft_month"], sig["rv"], ref_vol, single_asset=False),
    }

    ts_oos = ts[start_wf:]
    rn_oos = sig["r_next"][start_wf:]
    summary, eq_map = {}, {}

    print("\n=== Strictly OOS 2024-01 -> 2026-11 Surrogate DMN Ablation (12,745 bars, 3 bps/leg) ===")
    for name, w_all in strategies.items():
        w_sub = w_all[start_wf:]
        m_oos, eq, _, _ = eval_multi_portfolio(w_sub, rn_oos, ts_oos, fee_bps=3.0)
        yrs = {}
        for yr in (2024, 2025, 2026):
            ym = ts_oos.year == yr
            my, _, _, _ = eval_multi_portfolio(w_sub[ym], rn_oos[ym], ts_oos[ym], fee_bps=3.0)
            yrs[str(yr)] = my["net_cum_pct"]
        summary[name] = {"oos_2024_2026": m_oos, "years": yrs}
        eq_map[name] = eq
        print(
            f"  {name:<39} | Net: {m_oos['net_cum_pct']:+7.2f}% | SR: {m_oos['net_sharpe']:+5.2f} | "
            f"MaxDD: {m_oos['max_dd_pct']:6.2f}% | Calmar: {m_oos['calmar']:+5.2f} | "
            f"Act: {m_oos['active_bars_pct']:4.1f}% | Turn: {m_oos['total_turnover_x']:5.1f}x | "
            f"24/25/26: {yrs['2024']:+5.1f}%/{yrs['2025']:+5.1f}%/{yrs['2026']:+5.1f}%"
        )

    out_repo = repo_root / "outputs"
    out_guide = repo_root.parent / "quant_lab" / "outputs"
    out_repo.mkdir(parents=True, exist_ok=True)
    out_guide.mkdir(parents=True, exist_ok=True)
    (out_repo / "spectral_surrogate_dmn.json").write_text(json.dumps(summary, indent=2))

    # Plot Panel A (Real vs Long-Mode FFT Phase-Randomized Surrogates), Panel B (BTC OOS), Panel C (10-Coin OOS)
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.7))
    plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False})

    raw_cut = int(sig["valid_t"][start_wf + 2 * fold_size])
    r_demo = rets_raw[:raw_cut]
    t_days = np.arange(len(r_demo)) / 12.0
    axes[0].plot(t_days, np.cumsum(r_demo[:, 0]) * 100.0, color="#111111", lw=2.0, label="Real BTC Log-Price (+Bull Drift)")
    rng_vis = np.random.default_rng(7)
    for idx_s, col in enumerate(("#0072b2", "#d55e00", "#2ca02c")):
        rs_demo, _, _ = fft_long_mode_phase_shift(r_demo, vs_raw[:raw_cut], hl_raw[:raw_cut], rng_vis, min_period_bars=60)
        axes[0].plot(t_days, np.cumsum(rs_demo[:, 0]) * 100.0, color=col, lw=1.25, alpha=0.85, label=f"Long-Mode FFT Surrogate #{idx_s+1} (DC=0)")
    axes[0].axhline(0.0, color="#777777", lw=0.8, ls=":")
    axes[0].set_title("A. Real Year Drift vs. Long-Mode FFT Surrogates", fontweight="bold")
    axes[0].set_xlabel("Training Days (2023–2024)")
    axes[0].set_ylabel("Cumulative Log-Return (%)")
    axes[0].legend(loc="upper left", fontsize=7.3)
    axes[0].grid(alpha=0.25, ls="--")

    dts = ts_oos.tz_localize(None)
    for ax, pref, title in (
        (axes[1], "A", "B. Single-Asset BTC OOS Equity (2024–2026)"),
        (axes[2], "B", "C. 10-Coin Multi-Asset OOS Equity (2024–2026)"),
    ):
        styles = [
            (f"{pref}0. {'BTC' if pref=='A' else '10-Coin'} Simple TSMOM (Rule)", "#888888", ":", 1.4, "Simple TSMOM (Rule)"),
            (f"{pref}1. {'BTC' if pref=='A' else '10-Coin'} DMN (Chronological)", "#e69f00", "--", 1.6, "Chronological DMN"),
            (f"{pref}2. {'BTC' if pref=='A' else '10-Coin'} DMN (1-Month Block Mix)", "#2ca02c", "-.", 1.7, "1-Month Block-Mixed DMN"),
            (f"{pref}3. {'BTC' if pref=='A' else '10-Coin'} DMN (Long-Mode FFT Shift)", "#0072b2", "-", 2.2, "Long-Mode FFT Surrogate DMN"),
            (f"{pref}4. {'BTC' if pref=='A' else '10-Coin'} DMN (Hybrid FFT + Month Vol)", "#4b0082", "-", 2.2, "Hybrid FFT + Month-Vol DMN"),
        ]
        for k, c, ls, lw, lbl in styles:
            m = summary[k]["oos_2024_2026"]
            ax.plot(dts, (eq_map[k] - 1.0) * 100.0, color=c, ls=ls, lw=lw, label=f"{lbl} ({m['net_cum_pct']:+.1f}%, SR {m['net_sharpe']:.2f})")
        ax.axhline(0.0, color="#777777", lw=0.8)
        ax.set_title(title, fontweight="bold")
        ax.legend(loc="upper left", fontsize=7.3)
        ax.grid(alpha=0.25, ls="--")
        ax.xaxis.set_major_locator(mdates.MonthLocator(interval=8))
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
    axes[1].set_ylabel("Cumulative Net Return (%)")
    fig.tight_layout(pad=1.2)
    for d in (out_repo, out_guide):
        fig.savefig(d / "fig5_spectral_surrogate_dmn.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved -> {out_guide / 'fig5_spectral_surrogate_dmn.png'}")


if __name__ == "__main__":
    main()
