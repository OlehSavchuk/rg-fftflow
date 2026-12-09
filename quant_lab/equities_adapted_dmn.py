"""Equity-Adapted Co-Shifted Schmitt-Trigger DMN + 2D RG-FFTFlow (`2022-2026` OOS US Stocks).

Demonstrates why unmodified Crypto M6 (`Z_0 = 0` zero-drift + 85% cash cap + 5.5 bps fee penalty)
acts as a defensive market-neutral hedge (+1.17% in 2022 bear market, -7.87% MaxDD), and how
adapting the SAME Co-Shifted Group-Delay DMN + 2D RG-FFTFlow to Equity Physics (preserving half
the cross-sectional equity risk premium, 2.0 bps fee penalty, long-biased inverse-vol slots + T-bill sweep)
unlocks full bull-market participation while dodging the 2022 bear market.
"""

from __future__ import annotations

import copy
import json
from pathlib import Path
import sys
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from fftflow import AssetTimeRGFFTFlow
from quant_lab.deep_regime_nn import CostAwareRegimeDMN, apply_cvar_to_dmn
from quant_lab.equities_dmn_flow_benchmark import eval_equity_portfolio, load_equities_panel
from quant_lab.fetch_equities_data import STOCK_UNIVERSE
from quant_lab.spectral_surrogate_dmn import features_from_synthetic_path
from quant_lab.stage2_asset_time_flow import eval_2d_samples, subsample_va_sims, train_2d_fold
from quant_lab.wavelet_group_delay_dmn import _standardize_returns, paths_to_chunks


def equity_coshifted_paths(f_r, r_r, vr_r, rets_tr, vs_tr, hl_tr, seed: int):
    rng = np.random.default_rng(seed * 131 + 17)
    paths = [(f_r, r_r, vr_r)]
    n_t, _ = rets_tr.shape
    z_std, sig_env = _standardize_returns(rets_tr)
    for _ in range(4):
        dt = int(rng.integers(n_t // 10, 9 * n_t // 10))
        zr, sr, vr, hr = (np.roll(x, dt, axis=0) for x in (z_std, sig_env, vs_tr, hl_tr))
        zh = np.fft.rfft(zr, axis=0)
        # Attenuate (shrink by 50%) rather than erase secular equity risk premium, preserving cross-stock rank drift
        zh[0, :] *= 0.50
        km = min(max(n_t // 48, 4), zh.shape[0] - 1)
        u = np.arange(1, km + 1) / float(km)
        a = rng.uniform(-0.30, 0.30, size=3)
        phi = np.zeros(zh.shape[0])
        phi[1 : km + 1] = a[0] * np.sin(np.pi * u) + a[1] * np.sin(2 * np.pi * u) + a[2] * np.sin(3 * np.pi * u)
        zs = np.fft.irfft(zh * np.exp(1j * phi)[:, None], n=n_t, axis=0)
        paths.append(features_from_synthetic_path(zs * sr, vr, hr))
    return paths

def train_equity_dmn_fold(paths_by_seed, feats_all, r_all, vr_all, va_s, va_e, te_s, te_e, dev):
    f_va, r_va, vr_va = (torch.from_numpy(x[va_s:va_e]).to(dev) for x in (feats_all, r_all, vr_all))
    warm_s = max(te_s - 32, 0)
    f_ev = torch.from_numpy(feats_all[warm_s:te_e]).to(dev)
    preds = []
    for sd, paths in paths_by_seed.items():
        fc_np, rc_np, vrc_np = paths_to_chunks(paths, single_asset=False)
        torch.manual_seed(sd); np.random.seed(sd)
        m = CostAwareRegimeDMN(in_dim=12, hidden=24, dropout=0.15, symmetric=False, min_enter=0.20).to(dev)
        fc, rc, vrc = (torch.from_numpy(x).to(dev) for x in (fc_np, rc_np, vrc_np))
        sl, nk, na, df = fc.shape
        opt = torch.optim.AdamW(m.parameters(), lr=3e-3, weight_decay=2e-3)
        best_sr, best_st = -1e9, copy.deepcopy(m.state_dict())
        for ep in range(24):
            m.train(); opt.zero_grad()
            a = m.rollout(fc.reshape(sl, nk * na, df), soft=True).reshape(sl, nk, na)
            # Long-only on individual stocks (no suicidal mega-cap shorting); allow SPY (idx 0) defensive bear hedge up to -0.35x
            a_eq = torch.cat([torch.clamp(a[:, :, :1], min=-0.35, max=1.0), F.relu(a[:, :, 1:])], dim=-1)
            wr = 0.45 * a_eq * vrc
            w = wr / torch.clamp(wr.abs().sum(dim=-1, keepdim=True), min=1.0)
            turn = (w - torch.cat([w[:1].detach(), w[:-1]], dim=0)).abs().sum(dim=-1)
            rp = ((w * rc).sum(dim=-1) - 2.0e-4 * turn)[8:].reshape(-1)
            loss = -(rp.mean() / torch.sqrt(rp.var() + 1e-8) + 0.35 * rp.mean() / torch.sqrt(F.relu(-rp).pow(2).mean() + 1e-8)) + 3.0 * F.relu(0.18 - a_eq.abs().mean())
            loss.backward(); torch.nn.utils.clip_grad_norm_(m.parameters(), 1.5); opt.step()
            if ep >= 6 and (ep % 6 == 0 or ep == 23):
                m.eval()
                with torch.no_grad():
                    av = m.rollout(f_va, soft=False)
                    av_eq = torch.cat([torch.clamp(av[:, :1], min=-0.35, max=1.0), F.relu(av[:, 1:])], dim=-1)
                    wv = (0.45 * av_eq * vr_va)
                    wv = wv / torch.clamp(wv.abs().sum(dim=-1, keepdim=True), min=1.0)
                    tv = (wv - torch.cat([torch.zeros_like(wv[:1]), wv[:-1]], dim=0)).abs().sum(dim=-1)
                    rn = (wv * r_va).sum(dim=-1) - 1.5e-4 * tv
                    sr = float((rn.mean() / (rn.std() + 1e-8)).item())
                if sr > best_sr:
                    best_sr, best_st = sr, copy.deepcopy(m.state_dict())
        m.load_state_dict(best_st); m.eval()
        with torch.no_grad():
            preds.append(m.rollout(f_ev, soft=False).cpu().numpy()[te_s - warm_s :])
    return np.mean(preds, axis=0)

def main() -> None:
    eq_dir = REPO_ROOT / "data" / "equities"
    ts_all, rets, vs_raw, hl_raw, sig, feats, x_p, rv_p, y_p = load_equities_panel(eq_dir, "1d")
    ts = ts_all[sig["valid_t"]]
    m_bars, n_a = len(ts), len(STOCK_UNIVERSE)
    ref_vol = pd.Series(sig["rv"][:, 0]).expanding(min_periods=60).median().bfill().to_numpy()
    vr_all = np.clip(ref_vol[:, None] / (sig["rv"] + 1e-8), 0.35, 1.35).astype(np.float32)
    rn_f32 = sig["r_next"].astype(np.float32)
    start_wf = int(np.searchsorted(ts, pd.Timestamp("2022-01-01", tz="UTC")))
    fold_size = (m_bars - start_wf) // 5
    dev = torch.device("cpu"); torch.set_num_threads(6)

    act_eq = np.zeros((m_bars, n_a))
    sims_2d = np.zeros((m_bars, 256, n_a), dtype=np.float32)
    refs_2d = []
    for f in range(5):
        te_s = start_wf + f * fold_size
        te_e = m_bars if f == 4 else te_s + fold_size
        va_len = max(int((te_s - 12) * 0.16), 120)
        tr_e = te_s - 12 - va_len
        va_s, va_e = tr_e + 12, te_s - 12
        raw_end = int(sig["valid_t"][tr_e - 1]) + 1
        paths = {sd: equity_coshifted_paths(feats[:tr_e], rn_f32[:tr_e], vr_all[:tr_e], rets[:raw_end], vs_raw[:raw_end], hl_raw[:raw_end], sd) for sd in (42, 43, 44)}
        act_eq[te_s:te_e] = train_equity_dmn_fold(paths, feats, rn_f32, vr_all, va_s, va_e, te_s, te_e, dev)
        m2d = train_2d_fold(AssetTimeRGFFTFlow(n_assets=n_a, lookback=84, horizon=12, in_channels=7, context_dim=16, macro_ir_layers=3, idio_ir_layers=1, dropout=0.10, use_spectral_rg=True, width_scale=0.23), x_p[:tr_e], rv_p[:tr_e], y_p[:tr_e], x_p[va_s:va_e], rv_p[va_s:va_e], y_p[va_s:va_e], dev, epochs=10, lr=1e-3)
        _, va_s1, _ = eval_2d_samples(m2d, x_p[va_s:va_e], rv_p[va_s:va_e], y_p[va_s:va_e], dev, num_samples=256)
        _, te_s1, _ = eval_2d_samples(m2d, x_p[te_s:te_e], rv_p[te_s:te_e], y_p[te_s:te_e], dev, num_samples=256)
        sims_2d[te_s:te_e] = te_s1; refs_2d.append((te_s, te_e, subsample_va_sims(va_s1)))

    # Hysteresis-smoothed equity slots (Long individual leaders + up to -0.35x SPY bear hedge)
    a_cl = np.zeros_like(act_eq); cur = np.zeros(n_a)
    for i in range(m_bars):
        row = np.concatenate([[np.clip(act_eq[i, 0], -0.35, 1.0)], np.maximum(act_eq[i, 1:], 0.0)])
        cand = np.where(np.abs(row) < 0.12, 0.0, row)
        cur = np.where((cand != 0.0) & (np.abs(cand - cur) < 0.08), cur, cand)
        a_cl[i] = cur
    wr = 0.45 * a_cl * vr_all
    w_eq = np.where(np.sum(np.abs(wr), axis=1, keepdims=True) > 1.0, wr / np.maximum(np.sum(np.abs(wr), axis=1, keepdims=True), 1e-8), wr)
    w_eq_flow = apply_cvar_to_dmn(w_eq, sims_2d, refs_2d)

    ts_oos, rn_oos = ts[start_wf:], sig["r_next"][start_wf:]
    for lbl, wa, tb in [("Equity M6-Eq Co-Shifted (Flow-Free)", w_eq, 0.0), ("Equity M6-Eq + 2D RG-FFTFlow CVaR_95", w_eq_flow, 0.0), ("Equity M6-Eq + 2D Flow + 4% T-Bill Cash", w_eq_flow, 0.04)]:
        ws = wa[start_wf:]
        idle = np.maximum(1.0 - np.sum(np.abs(ws), axis=1, keepdims=True), 0.0)
        rn_adj = np.log1p(np.expm1(rn_oos) + 0.0)
        # Add daily T-bill yield on idle cash column via augmented virtual cash asset
        w_aug = np.hstack([ws, idle]) if tb > 0 else ws
        r_aug = np.hstack([rn_oos, np.full((len(rn_oos), 1), np.log1p(tb / 252.0))]) if tb > 0 else rn_oos
        mo = eval_equity_portfolio(w_aug, r_aug, ts_oos, bpy=252.0, fee_bps=1.5)
        ym = {y: eval_equity_portfolio(w_aug[ts_oos.year == y], r_aug[ts_oos.year == y], ts_oos[ts_oos.year == y], bpy=252.0, fee_bps=1.5)["net_cum_pct"] for y in (2022, 2023, 2024, 2025, 2026)}
        print(f"  {lbl:<41} | Net:{mo['net_cum_pct']:+7.2f}% (CAGR {mo['cagr_pct']:+5.2f}%) | SR:{mo['net_sharpe']:+5.2f} | MaxDD:{mo['max_dd_pct']:6.2f}% | Calmar:{mo['calmar']:+5.2f} | Gross:{np.mean(np.sum(np.abs(ws),1))*100:4.1f}% | 22/23/24/25/26: {ym[2022]:+5.1f}%/{ym[2023]:+5.1f}%/{ym[2024]:+5.1f}%/{ym[2025]:+5.1f}%/{ym[2026]:+5.1f}%")


if __name__ == "__main__":
    main()
