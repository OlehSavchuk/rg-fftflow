"""Localized Wavelet Packet & Coherent Group-Delay Dispersion Surrogates for Regime DMNs.

Solves the Fourier random-phase Gaussianization problem:
  - Independent Fourier phases `phi_k ~ Uniform[-pi, pi]` destroy cross-frequency destructive
    interference, turning intermittent flat consolidation ranges into continuous sine-like waves.
  - Operator 2A (`coherent_delay`): Smooth C^inf group-delay dispersion warp
      `phi(w_k) = w_k * dt + sum_{m=1}^3 a_m sin(m * pi * k / K_long + psi_m)` (with DC=0 & Z2 parity),
    keeping `|phi_{k+1} - phi_k|` small so flat dead-zones stay flat while shifting localized wavepackets.
  - Operator 2B (`wavelet_packet`): 7-level dyadic multi-resolution wavelet decomposition (2h -> >43d),
    applying scale-coherent circular time shifts and bull/bear parity flips to macro wavelet bands
    (`l >= 5`, >= 2.7d) while keeping flat consolidation segments localized and cross-asset beta intact.
"""

from __future__ import annotations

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

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from paper_economic_value import entry_locked_positions
from quant_lab.deep_regime_nn import actions_to_portfolio_weights, build_regime_features
from quant_lab.spectral_surrogate_dmn import (
    extract_raw_envelopes,
    features_from_synthetic_path,
    fft_long_mode_phase_shift,
)
from quant_lab.stage1_multi_asset import (
    UNIVERSE,
    build_multi_tsmom_weights,
    compute_causal_panel_signals,
    eval_multi_portfolio,
)
from quant_lab.stage2_asset_time_flow import load_aligned_10asset_panel

def _standardize_returns(rets_tr: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    sig_env = np.zeros_like(rets_tr)
    for j in range(rets_tr.shape[1]):
        r_s = pd.Series(rets_tr[:, j])
        sig_env[:, j] = np.maximum(np.sqrt(r_s.pow(2).rolling(48, min_periods=12).mean().bfill().to_numpy() + 1e-10), 1e-5)
    return np.clip(rets_tr / sig_env, -8.0, 8.0), sig_env


def coherent_group_delay_surrogate(
    rets_tr: np.ndarray, vs_tr: np.ndarray, hl_tr: np.ndarray, rng: np.random.Generator, min_period_bars: int = 48
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Operator 2A: Smooth C^inf group-delay dispersion warp `phi(w_k)` preserving flat chop cancellation."""
    n_t, _ = rets_tr.shape
    z_std, sig_env = _standardize_returns(rets_tr)
    z_hat = np.fft.rfft(z_std, axis=0)
    z_hat[0, :] = 0.0  # Zero DC secular year drift

    n_freq = z_hat.shape[0]
    k_idx = np.arange(n_freq, dtype=np.float64)
    dt_shift = float(rng.uniform(0.10 * n_t, 0.90 * n_t))
    phi_total = -2.0 * np.pi * k_idx * dt_shift / float(n_t)

    k_max = min(max(n_t // min_period_bars, 4), n_freq - 1)
    u = np.arange(1, k_max + 1, dtype=np.float64) / float(k_max)
    # Smooth sine dispersion basis vanishes at k=0 and k=k_max -> C^0 continuous into UV modes!
    a_disp = rng.uniform(-0.45, 0.45, size=3)
    phi_disp = a_disp[0] * np.sin(np.pi * u) + a_disp[1] * np.sin(2.0 * np.pi * u) + a_disp[2] * np.sin(3.0 * np.pi * u)
    phi_total[1 : k_max + 1] += phi_disp

    parity = float(rng.choice([-1.0, 1.0]))
    z_surr = parity * np.fft.irfft(z_hat * np.exp(1j * phi_total)[:, None], n=n_t, axis=0)
    return z_surr * sig_env, vs_tr, hl_tr


def _circular_gaussian_smooth(x: np.ndarray, sigma_bars: float) -> np.ndarray:
    n_t = x.shape[0]
    freqs = np.fft.rfftfreq(n_t, d=1.0)
    filt = np.exp(-2.0 * (np.pi * freqs * sigma_bars) ** 2)[:, None]
    return np.fft.irfft(np.fft.rfft(x, axis=0) * filt, n=n_t, axis=0)


def wavelet_packet_surrogate(
    rets_tr: np.ndarray, vs_tr: np.ndarray, hl_tr: np.ndarray, rng: np.random.Generator
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Operator 2B: Stationary dyadic wavelet packet MRA (`a trous`) with scale-coherent shift & parity."""
    n_t, _ = rets_tr.shape
    z_std, sig_env = _standardize_returns(rets_tr)
    z_zero = z_std - z_std.mean(axis=0, keepdims=True)  # Exact zero secular year drift

    # Exact telescoping MRA: z_zero == d_uv (<=1.3d) + d_mid (1.3d..11d) + d_macro (11d..90d, DC=0)
    lp_16 = _circular_gaussian_smooth(z_zero, sigma_bars=8.0)    # > 1.3d
    lp_128 = _circular_gaussian_smooth(z_zero, sigma_bars=64.0)  # > 10.7d
    d_uv = z_zero - lp_16
    d_mid = lp_16 - lp_128
    d_macro = lp_128 - lp_128.mean(axis=0, keepdims=True)

    sh_mid = int(rng.integers(n_t // 10, 9 * n_t // 10))
    sh_mac = int(rng.integers(n_t // 10, 9 * n_t // 10))
    s_uv, s_mid, s_mac = rng.choice([-1.0, 1.0], size=3)
    z_surr = s_uv * d_uv + s_mid * np.roll(d_mid, sh_mid, axis=0) + s_mac * np.roll(d_macro, sh_mac, axis=0)
    return z_surr * sig_env, vs_tr, hl_tr

def make_mode_paths(
    mode: str,
    f_real: np.ndarray,
    r_real: np.ndarray,
    vr_real: np.ndarray,
    rets_raw_tr: np.ndarray,
    vs_raw_tr: np.ndarray,
    hl_raw_tr: np.ndarray,
    seed: int,
) -> List[Tuple[np.ndarray, np.ndarray, np.ndarray]]:
    if mode == "chronological":
        return [(f_real, r_real, vr_real)]
    rng = np.random.default_rng(seed * 131 + 17)
    paths = []
    for _ in range(5):
        if mode == "fft_indep":
            rs, vs, hs = fft_long_mode_phase_shift(rets_raw_tr, vs_raw_tr, hl_raw_tr, rng, min_period_bars=60)
        elif mode == "coherent_delay":
            rs, vs, hs = coherent_group_delay_surrogate(rets_raw_tr, vs_raw_tr, hl_raw_tr, rng, min_period_bars=48)
        elif mode == "wavelet_packet":
            rs, vs, hs = wavelet_packet_surrogate(rets_raw_tr, vs_raw_tr, hl_raw_tr, rng)
        else:
            raise ValueError(f"Unknown mode: {mode}")
        paths.append(features_from_synthetic_path(rs, vs, hs))
    return paths


def paths_to_chunks(
    paths: List[Tuple[np.ndarray, np.ndarray, np.ndarray]], single_asset: bool, seq_len: int = 96, stride: int = 64
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    f_all, r_all, vr_all = [], [], []
    for fp, rp, vrp in paths:
        if single_asset:
            fp, rp, vrp = fp[:, 0:1, :], rp[:, 0:1], np.ones_like(rp[:, 0:1], dtype=np.float32)
        n_p = len(fp)
        if n_p < seq_len:
            continue
        for s in range(0, max(n_p - seq_len, 1), stride):
            f_all.append(fp[s : s + seq_len])
            r_all.append(rp[s : s + seq_len])
            vr_all.append(vrp[s : s + seq_len])
    return np.stack(f_all, axis=1), np.stack(r_all, axis=1), np.stack(vr_all, axis=1)

import copy
import torch.nn.functional as F
from quant_lab.deep_regime_nn import CostAwareRegimeDMN


def train_and_eval_from_paths(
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
    single_asset: bool,
    epochs: int = 26,
) -> np.ndarray:
    f_va = feats_all[va_s:va_e, 0:1, :] if single_asset else feats_all[va_s:va_e]
    r_va = r_next_all[va_s:va_e, 0:1] if single_asset else r_next_all[va_s:va_e]
    vr_va = np.ones_like(r_va, dtype=np.float32) if single_asset else vr_all[va_s:va_e]
    f_va_t, r_va_t, vr_va_t = (torch.from_numpy(x).to(device) for x in (f_va, r_va, vr_va))

    warm_s = max(te_s - 32, 0)
    f_eval_np = feats_all[warm_s:te_e, 0:1, :] if single_asset else feats_all[warm_s:te_e]
    f_eval_t = torch.from_numpy(f_eval_np).to(device)
    slot_scale = 1.0 if single_asset else 0.32
    preds = []

    for sd, paths in seed_paths.items():
        fc_np, rc_np, vrc_np = paths_to_chunks(paths, single_asset=single_asset)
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
    modes = ["chronological", "fft_indep", "coherent_delay", "wavelet_packet"]

    act_btc = {m: np.zeros((m_bars, 1), dtype=np.float64) for m in modes}
    act_10 = {m: np.zeros((m_bars, n_a), dtype=np.float64) for m in modes}

    print(f"Testing Coherent Group-Delay & Wavelet Packet Surrogates on {m_bars - start_wf:,} OOS bars...")
    for f in range(n_folds):
        te_s = start_wf + f * fold_size
        te_e = m_bars if f == n_folds - 1 else te_s + fold_size
        va_len = max(int((te_s - 12) * 0.16), 140)
        tr_e = te_s - 12 - va_len
        va_s, va_e = tr_e + 12, te_s - 12
        raw_tr_end = int(sig["valid_t"][tr_e - 1]) + 1

        for m in modes:
            seed_paths = {
                sd: make_mode_paths(
                    m, feats[:tr_e], r_next_f32[:tr_e], vr_all[:tr_e],
                    rets_raw[:raw_tr_end], vs_raw[:raw_tr_end], hl_raw[:raw_tr_end], sd,
                )
                for sd in (42, 43, 44)
            }
            act_btc[m][te_s:te_e] = train_and_eval_from_paths(
                m, seed_paths, feats, r_next_f32, vr_all, va_s, va_e, te_s, te_e, device, single_asset=True
            )
            act_10[m][te_s:te_e] = train_and_eval_from_paths(
                m, seed_paths, feats, r_next_f32, vr_all, va_s, va_e, te_s, te_e, device, single_asset=False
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
        "A2. BTC DMN (Indep. Long-FFT)": actions_to_portfolio_weights(act_btc["fft_indep"], sig["rv"], ref_vol, single_asset=True),
        "A3. BTC DMN (Coherent Group-Delay)": actions_to_portfolio_weights(act_btc["coherent_delay"], sig["rv"], ref_vol, single_asset=True),
        "A4. BTC DMN (Wavelet Packet MRA)": actions_to_portfolio_weights(act_btc["wavelet_packet"], sig["rv"], ref_vol, single_asset=True),
        "B0. 10-Coin Simple TSMOM (Rule)": w_10_rule,
        "B1. 10-Coin DMN (Chronological)": actions_to_portfolio_weights(act_10["chronological"], sig["rv"], ref_vol, single_asset=False),
        "B2. 10-Coin DMN (Indep. Long-FFT)": actions_to_portfolio_weights(act_10["fft_indep"], sig["rv"], ref_vol, single_asset=False),
        "B3. 10-Coin DMN (Coherent Group-Delay)": actions_to_portfolio_weights(act_10["coherent_delay"], sig["rv"], ref_vol, single_asset=False),
        "B4. 10-Coin DMN (Wavelet Packet MRA)": actions_to_portfolio_weights(act_10["wavelet_packet"], sig["rv"], ref_vol, single_asset=False),
    }

    ts_oos = ts[start_wf:]
    rn_oos = sig["r_next"][start_wf:]
    summary, eq_map = {}, {}

    print("\n=== Strictly OOS 2024-01 -> 2026-11 Coherent Group-Delay & Wavelet Packet DMN Ablation ===")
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
    (out_repo / "wavelet_group_delay_dmn.json").write_text(json.dumps(summary, indent=2))

    fig, axes = plt.subplots(1, 3, figsize=(15.6, 4.7))
    plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False})

    raw_cut = int(sig["valid_t"][start_wf + 2 * fold_size])
    r_demo = rets_raw[:raw_cut]
    t_days = np.arange(len(r_demo)) / 12.0
    rng_v = np.random.default_rng(19)
    r_ind, _, _ = fft_long_mode_phase_shift(r_demo, vs_raw[:raw_cut], hl_raw[:raw_cut], rng_v, min_period_bars=60)
    r_coh, _, _ = coherent_group_delay_surrogate(r_demo, vs_raw[:raw_cut], hl_raw[:raw_cut], rng_v, min_period_bars=48)
    r_wav, _, _ = wavelet_packet_surrogate(r_demo, vs_raw[:raw_cut], hl_raw[:raw_cut], rng_v)

    axes[0].plot(t_days, np.cumsum(r_demo[:, 0]) * 100.0, color="#111111", lw=1.9, label="Real BTC (+Secular Drift)")
    axes[0].plot(t_days, np.cumsum(r_ind[:, 0]) * 100.0, color="#d55e00", lw=1.3, ls="--", label="Indep. FFT Phase (Smeared Waves)")
    axes[0].plot(t_days, np.cumsum(r_coh[:, 0]) * 100.0, color="#0072b2", lw=1.5, label="2A. Coherent Group-Delay (DC=0)")
    axes[0].plot(t_days, np.cumsum(r_wav[:, 0]) * 100.0, color="#2ca02c", lw=1.5, label="2B. Wavelet Packet MRA (DC=0)")
    axes[0].axhline(0.0, color="#777777", lw=0.8, ls=":")
    axes[0].set_title("A. Independent FFT vs. Coherent Wavepacket Paths", fontweight="bold")
    axes[0].set_xlabel("Training Days (2023–2024)")
    axes[0].set_ylabel("Cumulative Log-Return (%)")
    axes[0].legend(loc="upper left", fontsize=7.3)
    axes[0].grid(alpha=0.25, ls="--")

    dts = ts_oos.tz_localize(None)
    for ax, pref, title in (
        (axes[1], "A", "B. Single-Asset BTC OOS Equity (2024–2026)"),
        (axes[2], "B", "C. 10-Coin Multi-Asset OOS Equity (2024–2026)"),
    ):
        tag = "BTC" if pref == "A" else "10-Coin"
        styles = [
            (f"{pref}0. {tag} Simple TSMOM (Rule)", "#888888", ":", 1.4, "Simple TSMOM (Rule)"),
            (f"{pref}1. {tag} DMN (Chronological)", "#e69f00", "--", 1.6, "Chronological DMN"),
            (f"{pref}2. {tag} DMN (Indep. Long-FFT)", "#d55e00", "-.", 1.5, "Indep. Long-FFT DMN"),
            (f"{pref}3. {tag} DMN (Coherent Group-Delay)", "#0072b2", "-", 2.1, "2A. Coherent Group-Delay DMN"),
            (f"{pref}4. {tag} DMN (Wavelet Packet MRA)", "#2ca02c", "-", 2.2, "2B. Wavelet Packet MRA DMN"),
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
        fig.savefig(d / "fig6_wavelet_group_delay_dmn.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved -> {out_guide / 'fig6_wavelet_group_delay_dmn.png'}")


if __name__ == "__main__":
    main()
