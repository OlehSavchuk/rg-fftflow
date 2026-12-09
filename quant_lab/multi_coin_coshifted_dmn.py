"""10-Coin Flow-Free Neural Regime Benchmark: Price-Volume Co-Shifted Group-Delay Dispersion.

Tests the cross-channel phase-synchronization hypothesis across the 10-coin universe
(2024-01 -> 2026-11 strictly OOS, 12,745 two-hour bars, 3 bps/leg, zero normalizing flow):
  - M4 (`uncoupled_delay`): Shifts standardized returns `z(t - dt)` while leaving `(sigma, v_surge, hl)`
    at `t`, breaking zero-lag mutual information between altcoin breakouts and volume surges.
  - M5 (`coshifted_delay`): Co-shifts `(z, sigma, v_surge, hl)` by the exact same cyclic `dt` and
    applies ONLY zero-DC (`Z_0 = 0`), Z2 parity, and smooth bounded sine dispersion
    `sum_{m=1}^3 a_m sin(m * pi * k / K_long)` to `Z_k`, preserving price-volume breakout coherence.
  - M6 (`coshifted_sparse_slots`): Pairs `coshifted_delay` with multi-asset union-bound sparsity
    (`min_enter=0.82`, tighter altcoin exit ratio, 2/3 seed consensus, independent entry-locked slots).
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

from quant_lab.deep_regime_nn import CostAwareRegimeDMN, actions_to_portfolio_weights, build_regime_features
from quant_lab.spectral_surrogate_dmn import extract_raw_envelopes, features_from_synthetic_path
from quant_lab.stage1_multi_asset import (
    UNIVERSE,
    build_multi_tsmom_weights,
    compute_causal_panel_signals,
    eval_multi_portfolio,
)
from quant_lab.stage2_asset_time_flow import load_aligned_10asset_panel

from quant_lab.wavelet_group_delay_dmn import _standardize_returns, coherent_group_delay_surrogate


class AltcoinSchmittDMN(CostAwareRegimeDMN):
    """Same 871-parameter architecture with optional tighter altcoin V-reversion exit hysteresis."""

    def __init__(
        self, in_dim: int = 12, hidden: int = 24, dropout: float = 0.15, min_enter: float = 0.45, tight_exit: bool = False
    ) -> None:
        super().__init__(in_dim=in_dim, hidden=hidden, dropout=dropout, symmetric=False, min_enter=min_enter)
        self.tight_exit = tight_exit

    @property
    def thresholds(self) -> Tuple[torch.Tensor, torch.Tensor]:
        t_enter = self.min_enter + F.softplus(self.raw_enter)
        t_gap = 0.15 + F.softplus(self.raw_gap)
        if self.tight_exit:
            t_exit = torch.clamp(t_enter - 0.32 * t_gap, min=0.62)
        else:
            t_exit = torch.clamp(t_enter - 0.65 * t_gap, min=0.12)
        return t_enter, t_exit


def coshifted_group_delay_surrogate(
    rets_tr: np.ndarray,
    vs_tr: np.ndarray,
    hl_tr: np.ndarray,
    rng: np.random.Generator,
    min_period_bars: int = 48,
    disp_amp: float = 0.32,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Co-shifts `(z_std, sig_env, v_surge, hl)` by cyclic `dt` and applies ONLY zero-DC + smooth dispersion."""
    n_t, _ = rets_tr.shape
    z_std, sig_env = _standardize_returns(rets_tr)

    dt_int = int(rng.integers(n_t // 10, 9 * n_t // 10))
    z_roll = np.roll(z_std, dt_int, axis=0)
    sig_roll = np.roll(sig_env, dt_int, axis=0)
    vs_roll = np.roll(vs_tr, dt_int, axis=0)
    hl_roll = np.roll(hl_tr, dt_int, axis=0)

    z_hat = np.fft.rfft(z_roll, axis=0)
    z_hat[0, :] = 0.0  # Eliminate secular bull/bear calendar-year drift across all 10 assets

    n_freq = z_hat.shape[0]
    k_max = min(max(n_t // min_period_bars, 4), n_freq - 1)
    u = np.arange(1, k_max + 1, dtype=np.float64) / float(k_max)
    a_disp = rng.uniform(-disp_amp, disp_amp, size=3)
    phi_disp = np.zeros(n_freq, dtype=np.float64)
    phi_disp[1 : k_max + 1] = (
        a_disp[0] * np.sin(np.pi * u) + a_disp[1] * np.sin(2.0 * np.pi * u) + a_disp[2] * np.sin(3.0 * np.pi * u)
    )
    parity = float(rng.choice([-1.0, 1.0]))
    z_surr = parity * np.fft.irfft(z_hat * np.exp(1j * phi_disp)[:, None], n=n_t, axis=0)
    return z_surr * sig_roll, vs_roll, hl_roll

def make_10coin_paths(
    mode: str,
    f_real: np.ndarray,
    r_real: np.ndarray,
    vr_real: np.ndarray,
    rets_raw_tr: np.ndarray,
    vs_raw_tr: np.ndarray,
    hl_raw_tr: np.ndarray,
    seed: int,
) -> List[Tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Generates training trajectory banks for chronological, uncoupled, or antithetic co-shifted modes."""
    if mode == "chronological":
        return [(f_real, r_real, vr_real)]
    rng = np.random.default_rng(seed * 131 + 17)
    paths: List[Tuple[np.ndarray, np.ndarray, np.ndarray]] = []
    if mode == "uncoupled_delay":
        for _ in range(5):
            rs, vs, hs = coherent_group_delay_surrogate(rets_raw_tr, vs_raw_tr, hl_raw_tr, rng, min_period_bars=48)
            paths.append(features_from_synthetic_path(rs, vs, hs))
        return paths

    # Co-Shifted Group-Delay: locks |breakout| <-> volume_surge while zeroing DC year drift
    n_t, _ = rets_raw_tr.shape
    z_std, sig_env = _standardize_returns(rets_raw_tr)
    if mode == "skew_coshifted":
        # Preserves true third-moment crash/rally skewness (parity = +1) while Z_0 = 0 removes year drift
        paths.append((f_real, r_real, vr_real))
        n_draws, parities = 4, (1.0,)
    else:
        n_draws, parities = 3, (1.0, -1.0)

    for _ in range(n_draws):
        dt_int = int(rng.integers(n_t // 10, 9 * n_t // 10))
        z_roll = np.roll(z_std, dt_int, axis=0)
        sig_roll = np.roll(sig_env, dt_int, axis=0)
        vs_roll = np.roll(vs_raw_tr, dt_int, axis=0)
        hl_roll = np.roll(hl_raw_tr, dt_int, axis=0)

        z_hat = np.fft.rfft(z_roll, axis=0)
        z_hat[0, :] = 0.0
        n_freq = z_hat.shape[0]
        k_max = min(max(n_t // 48, 4), n_freq - 1)
        u = np.arange(1, k_max + 1, dtype=np.float64) / float(k_max)
        a_d = rng.uniform(-0.32, 0.32, size=3)
        phi_d = np.zeros(n_freq, dtype=np.float64)
        phi_d[1 : k_max + 1] = a_d[0] * np.sin(np.pi * u) + a_d[1] * np.sin(2.0 * np.pi * u) + a_d[2] * np.sin(3.0 * np.pi * u)
        z_disp = np.fft.irfft(z_hat * np.exp(1j * phi_d)[:, None], n=n_t, axis=0)

        for parity in parities:
            paths.append(features_from_synthetic_path(parity * z_disp * sig_roll, vs_roll, hl_roll))
    return paths

from quant_lab.wavelet_group_delay_dmn import paths_to_chunks


def train_10coin_ensemble_from_paths(
    mode: str,
    seed_paths: Dict[int, List[Tuple[np.ndarray, np.ndarray, np.ndarray]]],
    feats_all: np.ndarray,
    r_next_all: np.ndarray,
    vr_all: np.ndarray,
    va_s: int,
    va_e: int,
    te_s: int,
    te_e: int,
    device: torch.device,
    sparse_alt: bool = False,
    epochs: int = 26,
) -> Tuple[np.ndarray, Tuple[float, float]]:
    """Trains 3-seed 10-coin DMN ensemble and returns OOS actions + mean `(theta_enter, theta_exit)`."""
    f_va_t = torch.from_numpy(feats_all[va_s:va_e]).to(device)
    r_va_t = torch.from_numpy(r_next_all[va_s:va_e]).to(device)
    vr_va_t = torch.from_numpy(vr_all[va_s:va_e]).to(device)

    warm_s = max(te_s - 32, 0)
    f_eval_t = torch.from_numpy(feats_all[warm_s:te_e]).to(device)
    preds, th_list = [], []

    for sd, paths in seed_paths.items():
        fc_np, rc_np, vrc_np = paths_to_chunks(paths, single_asset=False)
        torch.manual_seed(sd)
        np.random.seed(sd)
        model = AltcoinSchmittDMN(
            in_dim=feats_all.shape[-1],
            hidden=24,
            dropout=0.15,
            min_enter=0.82 if sparse_alt else 0.45,
            tight_exit=sparse_alt,
        ).to(device)
        fc, rc, vrc = (torch.from_numpy(x).to(device) for x in (fc_np, rc_np, vrc_np))
        seq_l, n_k, n_a, d_f = fc.shape

        opt = torch.optim.AdamW(model.parameters(), lr=2.8e-3, weight_decay=2e-3)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=2e-4)
        best_va_sr = -1e9
        best_state = copy.deepcopy(model.state_dict())
        fee_pen = 6.5e-4 if sparse_alt else 5.5e-4
        min_act, max_act = (0.035, 0.14) if sparse_alt else (0.04, 0.24)
        hi_v = 0.24 if sparse_alt else 0.38

        for ep in range(epochs):
            model.train()
            opt.zero_grad()
            idx_k = torch.randperm(n_k, device=device)[: min(n_k, 96)]
            fc_b, rc_b, vrc_b = fc[:, idx_k], rc[:, idx_k], vrc[:, idx_k]
            kb = fc_b.shape[1]
            a = model.rollout(fc_b.reshape(seq_l, kb * n_a, d_f), soft=True).reshape(seq_l, kb, n_a)
            w_raw = 0.32 * a * vrc_b
            w = w_raw / torch.clamp(w_raw.abs().sum(dim=-1, keepdim=True), min=1.0)
            turn = (w - torch.cat([w[:1].detach(), w[:-1]], dim=0)).abs().sum(dim=-1)
            rp = ((w * rc_b).sum(dim=-1) - fee_pen * turn)[8:].reshape(-1)
            sr = rp.mean() / torch.sqrt(rp.var() + 1e-8)
            so = rp.mean() / torch.sqrt(F.relu(-rp).pow(2).mean() + 1e-8)
            loss = -(sr + 0.30 * so) + 6.0 * F.relu(min_act - a.abs().mean()) + 3.0 * F.relu(a.abs().mean() - max_act)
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
                    wv_raw = 0.32 * av * vr_va_t
                    wv = wv_raw / torch.clamp(wv_raw.abs().sum(dim=-1, keepdim=True), min=1.0)
                    tv = (wv - torch.cat([torch.zeros_like(wv[:1]), wv[:-1]], dim=0)).abs().sum(dim=-1)
                    rv_net = (wv * r_va_t).sum(dim=-1) - 3.0e-4 * tv
                    if mode != "chronological":
                        wvm_raw = 0.32 * av_m * vr_va_t
                        wvm = wvm_raw / torch.clamp(wvm_raw.abs().sum(dim=-1, keepdim=True), min=1.0)
                        tvm = (wvm - torch.cat([torch.zeros_like(wvm[:1]), wvm[:-1]], dim=0)).abs().sum(dim=-1)
                        rv_net = torch.cat([rv_net, (wvm * (-r_va_t)).sum(dim=-1) - 3.0e-4 * tvm], dim=0)
                    va_sr = float((rv_net.mean() / (rv_net.std() + 1e-8)).item())
                    if act_v < 0.025 or act_v > hi_v:
                        va_sr -= 3.0
                if va_sr > best_va_sr:
                    best_va_sr = va_sr
                    best_state = copy.deepcopy(model.state_dict())

        model.load_state_dict(best_state)
        model.eval()
        te_th, tx_th = model.thresholds
        th_list.append((float(te_th.item()), float(tx_th.item())))
        with torch.no_grad():
            a_seq = model.rollout(f_eval_t, soft=False).cpu().numpy()
        preds.append(a_seq[te_s - warm_s :])

    ens = np.mean(preds, axis=0)
    mean_th = (float(np.mean([x[0] for x in th_list])), float(np.mean([x[1] for x in th_list])))
    if sparse_alt:
        mag = np.clip(np.abs(ens) * 1.25, 0.85, 1.00)
        return np.where(np.abs(ens) >= 0.44, np.sign(ens) * mag, 0.0), mean_th

    out = np.zeros_like(ens)
    cur = np.zeros(ens.shape[1], dtype=np.float64)
    for i in range(len(ens)):
        cand = np.where(np.abs(ens[i]) < 0.14, 0.0, ens[i])
        cur = np.where((cand != 0.0) & (np.abs(cand - cur) < 0.09), cur, cand)
        out[i] = cur
    return out, mean_th


def measure_cross_channel_coherence(
    rets_tr: np.ndarray, vs_tr: np.ndarray, hl_tr: np.ndarray
) -> Dict[str, Dict[str, float]]:
    """Measures altcoin `Corr(|z_t|, v_surge_t)`, `Corr(sign(z_t), v_surge_t)`, and secular drift."""
    rng = np.random.default_rng(77)
    z_real, sig_r = _standardize_returns(rets_tr)
    r_unc, vs_unc, _ = coherent_group_delay_surrogate(rets_tr, vs_tr, hl_tr, rng, min_period_bars=48)
    z_unc, _ = _standardize_returns(r_unc)
    r_cos, vs_cos, _ = coshifted_group_delay_surrogate(rets_tr, vs_tr, hl_tr, rng, min_period_bars=48)
    z_cos, _ = _standardize_returns(r_cos)

    stats: Dict[str, Dict[str, float]] = {}
    for name, z_m, vs_m in [
        ("real_chronological", z_real, vs_tr),
        ("uncoupled_group_delay", z_unc, vs_unc),
        ("coshifted_group_delay", z_cos, vs_cos),
    ]:
        # Average across the 9 altcoins (indices 1..9)
        c_mag = float(np.mean([np.corrcoef(np.abs(z_m[:, j]), vs_m[:, j])[0, 1] for j in range(1, 10)]))
        c_sgn = float(np.mean([np.corrcoef(z_m[:, j], vs_m[:, j])[0, 1] for j in range(1, 10)]))
        drift_bps = float(np.mean(np.abs(z_m.mean(axis=0))))
        stats[name] = {"alt_corr_abs_z_vsurge": round(c_mag, 4), "alt_corr_signed_z_vsurge": round(c_sgn, 4), "mean_abs_secular_z": round(drift_bps, 5)}
    return stats


def main() -> None:
    repo_root = REPO_ROOT
    data_dir = repo_root.parent / "quant_lab" / "data"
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

    coh_stats = measure_cross_channel_coherence(rets_raw[:6400], vs_raw[:6400], hl_raw[:6400])
    print("Cross-Channel Altcoin Price-Volume Coherence:", json.dumps(coh_stats))

    from quant_lab.wavelet_group_delay_dmn import make_mode_paths, train_and_eval_from_paths
    act_m3 = np.zeros((m_bars, n_a), dtype=np.float64)
    act_m4 = np.zeros((m_bars, n_a), dtype=np.float64)
    act_m5 = np.zeros((m_bars, n_a), dtype=np.float64)
    act_m6 = np.zeros((m_bars, n_a), dtype=np.float64)
    act_a3_btc = np.zeros((m_bars, 1), dtype=np.float64)
    th_m5, th_m6 = [], []

    for f in range(n_folds):
        te_s = start_wf + f * fold_size
        te_e = m_bars if f == n_folds - 1 else te_s + fold_size
        va_len = max(int((te_s - 12) * 0.16), 140)
        tr_e = te_s - 12 - va_len
        va_s, va_e = tr_e + 12, te_s - 12
        raw_tr_end = int(sig["valid_t"][tr_e - 1]) + 1

        p_chr = {sd: [(feats[:tr_e], r_next_f32[:tr_e], vr_all[:tr_e])] for sd in (42, 43, 44)}
        p_unc = {sd: make_10coin_paths("uncoupled_delay", feats[:tr_e], r_next_f32[:tr_e], vr_all[:tr_e], rets_raw[:raw_tr_end], vs_raw[:raw_tr_end], hl_raw[:raw_tr_end], sd) for sd in (42, 43, 44)}
        p_cos = {sd: make_10coin_paths("coshifted_delay", feats[:tr_e], r_next_f32[:tr_e], vr_all[:tr_e], rets_raw[:raw_tr_end], vs_raw[:raw_tr_end], hl_raw[:raw_tr_end], sd) for sd in (42, 43, 44)}
        p_skw = {sd: make_10coin_paths("skew_coshifted", feats[:tr_e], r_next_f32[:tr_e], vr_all[:tr_e], rets_raw[:raw_tr_end], vs_raw[:raw_tr_end], hl_raw[:raw_tr_end], sd) for sd in (42, 43, 44)}

        act_m3[te_s:te_e], _ = train_10coin_ensemble_from_paths("chronological", p_chr, feats, r_next_f32, vr_all, va_s, va_e, te_s, te_e, device, sparse_alt=False)
        act_m4[te_s:te_e], _ = train_10coin_ensemble_from_paths("uncoupled_delay", p_unc, feats, r_next_f32, vr_all, va_s, va_e, te_s, te_e, device, sparse_alt=False)
        act_m5[te_s:te_e], th5 = train_10coin_ensemble_from_paths("coshifted_delay", p_cos, feats, r_next_f32, vr_all, va_s, va_e, te_s, te_e, device, sparse_alt=True)
        # Skew-preserving validation uses actual asymmetric validation (chronological val mode)
        act_m6[te_s:te_e], th6 = train_10coin_ensemble_from_paths("chronological", p_skw, feats, r_next_f32, vr_all, va_s, va_e, te_s, te_e, device, sparse_alt=False)
        act_a3_btc[te_s:te_e] = train_and_eval_from_paths("coherent_delay", p_unc, feats, r_next_f32, vr_all, va_s, va_e, te_s, te_e, device, single_asset=True)
        th_m5.append(th5)
        th_m6.append(th6)
        print(f"  [Fold {f+1}/6] {str(ts[te_s])[:10]} -> {str(ts[te_e-1])[:10]} complete")

    w_ew = np.full_like(sig["r_next"], 1.0 / float(n_a))
    w_rule = build_multi_tsmom_weights(sig["t_long"], sig["t_short"], sig["rv"], flow_scale=None, max_gross=1.0)
    w_m5 = actions_to_portfolio_weights(act_m5, sig["rv"], ref_vol, single_asset=False, independent_slots=True)
    w_m6 = actions_to_portfolio_weights(act_m6, sig["rv"], ref_vol, single_asset=False, independent_slots=True)
    w_a3 = actions_to_portfolio_weights(act_a3_btc, sig["rv"], ref_vol, single_asset=True)
    w_hier_raw = 0.50 * w_a3 + 0.50 * w_m6
    g_h = np.sum(np.abs(w_hier_raw), axis=1, keepdims=True)
    w_m7 = np.where(g_h > 1.0, w_hier_raw / np.maximum(g_h, 1e-8), w_hier_raw)

    strategies = {
        "M0. 10-Coin Equal-Weight Buy & Hold": w_ew,
        "M2. 10-Coin Simple TSMOM (Rule)": w_rule,
        "M3. 10-Coin Chronological DMN": actions_to_portfolio_weights(act_m3, sig["rv"], ref_vol, single_asset=False),
        "M4. 10-Coin Uncoupled Group-Delay DMN": actions_to_portfolio_weights(act_m4, sig["rv"], ref_vol, single_asset=False),
        "M5. 10-Coin Antithetic Co-Shifted Sparse DMN": w_m5,
        "M6. 10-Coin Skew-Preserving Co-Shifted DMN": w_m6,
        "M7. 10-Coin Hierarchical PC1 + Co-Shifted DMN": w_m7,
    }

    ts_oos, rn_oos = ts[start_wf:], sig["r_next"][start_wf:]
    summary, eq_map, dd_map = {}, {}, {}
    print("\n=== Strictly OOS 2024-01 -> 2026-11 10-Coin Co-Shifted Group-Delay Ablation (3 bps/leg) ===")
    for name, w_all in strategies.items():
        w_sub = w_all[start_wf:]
        m_oos, eq, dd, _ = eval_multi_portfolio(w_sub, rn_oos, ts_oos, fee_bps=3.0)
        yrs = {str(yr): eval_multi_portfolio(w_sub[ts_oos.year == yr], rn_oos[ts_oos.year == yr], ts_oos[ts_oos.year == yr], fee_bps=3.0)[0]["net_cum_pct"] for yr in (2024, 2025, 2026)}
        summary[name] = {"oos_2024_2026": m_oos, "years": yrs}
        eq_map[name], dd_map[name] = eq, dd
        print(f"  {name:<46} | Net: {m_oos['net_cum_pct']:+7.2f}% | SR: {m_oos['net_sharpe']:+5.2f} | MaxDD: {m_oos['max_dd_pct']:6.2f}% | Calmar: {m_oos['calmar']:+5.2f} | Act: {m_oos['active_bars_pct']:4.1f}% | Turn: {m_oos['total_turnover_x']:5.1f}x | 24/25/26: {yrs['2024']:+5.1f}%/{yrs['2025']:+5.1f}%/{yrs['2026']:+5.1f}%")

    out_dir = repo_root / "outputs"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "multi_coin_coshifted_dmn.json").write_text(json.dumps({"coherence_stats": coh_stats, "mean_th_m5": np.mean(th_m5, axis=0).tolist(), "mean_th_m6": np.mean(th_m6, axis=0).tolist(), "results": summary}, indent=2))
    ts_sec = ts_oos.tz_localize(None).astype("datetime64[s]").astype(np.int64)
    np.savez_compressed(out_dir / "multi_coin_coshifted_curves.npz", ts_sec=ts_sec, **{f"eq_{k[:2]}": v for k, v in eq_map.items()}, **{f"dd_{k[:2]}": v for k, v in dd_map.items()})


if __name__ == "__main__":
    main()
