"""Trains and saves the production 3-seed Model M6 10-Coin Skew-Preserving Co-Shifted DMN checkpoint.

Produces `checkpoints/m6_10coin_dmn_2h.pt` (~24 KB, zero normalizing flow required) for Bot #2 (`multi_asset_bot.py`):
  - 3 trained `AltcoinSchmittDMN` (`CostAwareRegimeDMN`) state dicts (`seeds = [42, 43, 44]`, 871 params each)
  - Trained on Skew-Preserving Price-Volume Co-Shifted Group-Delay Surrogates (`Z_0 = 0`, `parity = +1`)
  - Includes reference median BTC 84-bar realized volatility anchor (`ref_btc_vol`) for inverse-vol slot sizing.
"""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from quant_lab.deep_regime_nn import build_regime_features
from quant_lab.multi_coin_coshifted_dmn import AltcoinSchmittDMN, make_10coin_paths
from quant_lab.spectral_surrogate_dmn import extract_raw_envelopes
from quant_lab.stage1_multi_asset import UNIVERSE, compute_causal_panel_signals
from quant_lab.stage2_asset_time_flow import load_aligned_10asset_panel
from quant_lab.wavelet_group_delay_dmn import paths_to_chunks


def train_production_m6_ensemble(
    repo_root: Path, epochs: int = 28, seeds: Tuple[int, ...] = (42, 43, 44)
) -> Path:
    data_dir = repo_root.parent / "quant_lab" / "data"
    torch.set_num_threads(6)
    device = torch.device("cpu")

    ts_all, rets_raw, _, _, _ = load_aligned_10asset_panel(data_dir, lookback=84, horizon=12)
    sig = compute_causal_panel_signals(rets_raw, lookback=84, horizon=12)
    feats = build_regime_features(data_dir, ts_all, sig["valid_t"], rets_raw, sig)
    vs_raw, hl_raw = extract_raw_envelopes(data_dir, ts_all)

    m_bars = len(feats)
    ref_vol_series = pd.Series(sig["rv"][:, 0]).expanding(min_periods=60).median().bfill().to_numpy()
    vr_all = np.clip(ref_vol_series[:, None] / (sig["rv"] + 1e-8), 0.35, 1.15).astype(np.float32)
    r_next_f32 = sig["r_next"].astype(np.float32)

    va_len = max(int(m_bars * 0.14), 1000)
    tr_e = m_bars - 12 - va_len
    va_s, va_e = tr_e + 12, m_bars
    raw_tr_end = int(sig["valid_t"][tr_e - 1]) + 1

    f_va_t = torch.from_numpy(feats[va_s:va_e]).to(device)
    r_va_t = torch.from_numpy(r_next_f32[va_s:va_e]).to(device)
    vr_va_t = torch.from_numpy(vr_all[va_s:va_e]).to(device)

    ensemble_states: List[Dict[str, torch.Tensor]] = []
    thresholds_info: List[Dict[str, float]] = []

    for sd in seeds:
        paths = make_10coin_paths(
            "skew_coshifted", feats[:tr_e], r_next_f32[:tr_e], vr_all[:tr_e],
            rets_raw[:raw_tr_end], vs_raw[:raw_tr_end], hl_raw[:raw_tr_end], sd,
        )
        fc_np, rc_np, vrc_np = paths_to_chunks(paths, single_asset=False)
        torch.manual_seed(sd)
        np.random.seed(sd)
        model = AltcoinSchmittDMN(in_dim=12, hidden=24, dropout=0.15, min_enter=0.45, tight_exit=False).to(device)
        fc, rc, vrc = (torch.from_numpy(x).to(device) for x in (fc_np, rc_np, vrc_np))
        seq_l, n_k, n_a, d_f = fc.shape

        opt = torch.optim.AdamW(model.parameters(), lr=2.8e-3, weight_decay=2e-3)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=2e-4)
        best_va_sr = -1e9
        best_state = copy.deepcopy(model.state_dict())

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
            rp = ((w * rc_b).sum(dim=-1) - 5.5e-4 * turn)[8:].reshape(-1)
            sr = rp.mean() / torch.sqrt(rp.var() + 1e-8)
            so = rp.mean() / torch.sqrt(F.relu(-rp).pow(2).mean() + 1e-8)
            loss = -(sr + 0.30 * so) + 6.0 * F.relu(0.04 - a.abs().mean()) + 3.0 * F.relu(a.abs().mean() - 0.24)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.5)
            opt.step()
            sched.step()

            if ep >= 5 and (ep % 5 == 0 or ep == epochs - 1):
                model.eval()
                with torch.no_grad():
                    av = model.rollout(f_va_t, soft=False)
                    act_v = float((av.abs() > 0.05).float().mean().item())
                    wv_raw = 0.32 * av * vr_va_t
                    wv = wv_raw / torch.clamp(wv_raw.abs().sum(dim=-1, keepdim=True), min=1.0)
                    tv = (wv - torch.cat([torch.zeros_like(wv[:1]), wv[:-1]], dim=0)).abs().sum(dim=-1)
                    rv_net = (wv * r_va_t).sum(dim=-1) - 3.0e-4 * tv
                    va_sr = float((rv_net.mean() / (rv_net.std() + 1e-8)).item())
                    if act_v < 0.025 or act_v > 0.38:
                        va_sr -= 3.0
                if va_sr > best_va_sr:
                    best_va_sr = va_sr
                    best_state = copy.deepcopy(model.state_dict())

        model.load_state_dict(best_state)
        model.eval()
        t_ent, t_ex = model.thresholds
        ensemble_states.append({k: v.cpu() for k, v in model.state_dict().items()})
        thresholds_info.append({"seed": sd, "theta_enter": float(t_ent.item()), "theta_exit": float(t_ex.item()), "val_sr": best_va_sr})
        print(f"  [M6 Seed {sd}] theta_enter={t_ent.item():.3f} | theta_exit={t_ex.item():.3f} | val_SR={best_va_sr:+.4f}")

    ckpt_dir = repo_root / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    out_path = ckpt_dir / "m6_10coin_dmn_2h.pt"
    torch.save(
        {
            "architecture": "CostAwareRegimeDMN_M6_SkewPreserving_CoShifted",
            "universe": list(UNIVERSE),
            "in_dim": 12,
            "hidden": 24,
            "dropout": 0.15,
            "params_per_model": 871,
            "seeds": list(seeds),
            "ref_btc_vol": float(ref_vol_series[-1]),
            "thresholds": thresholds_info,
            "state_dicts": ensemble_states,
        },
        out_path,
    )
    print(f"Saved production M6 10-coin checkpoint ({out_path.stat().st_size / 1024:.1f} KB) -> {out_path}")
    return out_path


if __name__ == "__main__":
    train_production_m6_ensemble(Path(__file__).resolve().parent)
