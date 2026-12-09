"""Learned Neural Regime Detection vs. Rule-Based TSMOM (Single-Asset BTC & 10-Asset Universe).

Benchmarks across 6 expanding walk-forward folds (2024-01 -> 2026-11 strictly OOS, 3 bps/leg):
  1. `Naive Direction Classifier NN` (Cross-Entropy on next-bar sign -> demonstrates fee churn trap)
  2. `Rule-Based Simple TSMOM`       (Hand-crafted 7d + 24h t-stat baseline)
  3. `Cost-Aware Deep Regime DMN`    (~1.5k-param recurrent hysteresis policy NN trained directly on
                                      differentiable net-of-fee Sharpe/Sortino with 6 bps training penalty)
  4. `Deep Regime DMN + 1D/2D Flow`  (100% learned stack: DMN steering + 2D Spectral/RG Flow CVaR sizing)
"""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

from fftflow import AssetTimeRGFFTFlow, RGFFTFlow
from paper_economic_value import batched_sim_step1, entry_locked_positions, train_fold_model
from quant_lab.stage1_multi_asset import (
    UNIVERSE,
    build_multi_tsmom_weights,
    compute_causal_panel_signals,
    eval_multi_portfolio,
)
from quant_lab.stage2_asset_time_flow import (
    direction_matched_cvar_scale,
    eval_2d_samples,
    load_aligned_10asset_panel,
    subsample_va_sims,
    train_2d_fold,
)
from timeframe_comparison import resample_ohlcv, select_device


def build_regime_features(
    data_dir: Path,
    common_idx: pd.DatetimeIndex,
    valid_t: np.ndarray,
    rets: np.ndarray,
    sig: Dict[str, np.ndarray],
) -> np.ndarray:
    """Builds strictly causal, dimensionless `(M, 10, 12)` multi-scale & cross-asset regime features."""
    n_total, n_a = rets.shape
    t_6h = np.zeros_like(rets)
    t_3d = np.zeros_like(rets)
    t_14d = np.zeros_like(rets)
    macd = np.zeros_like(rets)
    v_surge = np.zeros_like(rets)
    rng_exp = np.zeros_like(rets)
    body_conv = np.zeros_like(rets)

    for j, pair in enumerate(UNIVERSE):
        p = data_dir / f"{pair.lower().replace('-', '_')}_1h.csv"
        df_2h = resample_ohlcv(pd.read_csv(p, parse_dates=["datetime"]), "2h")
        df_2h = df_2h.drop_duplicates("datetime").sort_values("datetime").set_index("datetime").reindex(common_idx)
        df_2h["close"] = df_2h["close"].ffill(limit=3)
        for c in ("open", "high", "low"):
            df_2h[c] = df_2h[c].fillna(df_2h["close"])
        df_2h["volume"] = df_2h["volume"].fillna(0.0)

        r_s = pd.Series(rets[:, j])
        rv_s = np.maximum(np.sqrt(r_s.pow(2).rolling(84, min_periods=12).mean().bfill().to_numpy() + 1e-10), 1e-5)
        r_norm = np.clip(rets[:, j] / rv_s, -10.0, 10.0)
        rn_s = pd.Series(r_norm)

        t_6h[:, j] = rn_s.rolling(3, min_periods=1).sum().to_numpy() / np.sqrt(3.0)
        t_3d[:, j] = rn_s.rolling(36, min_periods=6).sum().to_numpy() / np.sqrt(36.0)
        t_14d[:, j] = rn_s.rolling(168, min_periods=24).sum().to_numpy() / np.sqrt(168.0)
        ema12 = r_s.ewm(span=12, adjust=False).mean().to_numpy()
        ema48 = r_s.ewm(span=48, adjust=False).mean().to_numpy()
        macd[:, j] = (ema12 - ema48) / rv_s * np.sqrt(12.0)

        lv = pd.Series(np.log1p(np.maximum(df_2h["volume"].to_numpy(dtype=np.float64), 0.0)))
        lv_m = lv.rolling(84, min_periods=12).mean().bfill()
        lv_sd = lv.rolling(84, min_periods=12).std().bfill().fillna(1.0) + 1e-4
        v_surge[:, j] = ((lv.ewm(span=6, adjust=False).mean() - lv_m) / lv_sd).to_numpy()

        hi, lo, op, cl = (df_2h[c].to_numpy(dtype=np.float64) for c in ("high", "low", "open", "close"))
        hl = np.log(np.maximum(hi, lo) / np.maximum(lo, 1e-8))
        rng_exp[:, j] = pd.Series(hl).ewm(span=12, adjust=False).mean().to_numpy() / rv_s - 1.2
        body = (cl - op) / (np.maximum(hi - lo, 0.0) + 1e-8 * cl)
        body_conv[:, j] = pd.Series(body).rolling(12, min_periods=2).mean().fillna(0.0).to_numpy() * 2.5

    btc_7d = np.broadcast_to(sig["t_long"][:, 0:1], sig["t_long"].shape)
    btc_24h = np.broadcast_to(sig["t_short"][:, 0:1], sig["t_short"].shape)
    feats = np.stack(
        [
            t_6h[valid_t], sig["t_short"], t_3d[valid_t], sig["t_long"], t_14d[valid_t],
            macd[valid_t], v_surge[valid_t], rng_exp[valid_t], body_conv[valid_t],
            btc_7d, btc_24h, sig["idio_score"],
        ],
        axis=-1,
    )
    return np.clip(feats, -6.0, 6.0).astype(np.float32)


class NaiveClassifierNN(nn.Module):
    """Standard BCE next-bar direction classifier (`P(r_{t+1} > 0)`), blind to turnover fees."""

    def __init__(self, in_dim: int = 12, hidden: int = 24, dropout: float = 0.15) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.LayerNorm(hidden),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, hidden),
            nn.LayerNorm(hidden),
            nn.SiLU(),
            nn.Linear(hidden, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


class CostAwareRegimeDMN(nn.Module):
    """Compact (~871-param) Differentiable Schmitt-Trigger Residual Deep Momentum Network.

    When `symmetric=True`, enforces exact Z2 Bull <-> Bear sign-reflection equivariance
    `u(-x_dir, +x_even, -a) == -u(+x_dir, +x_even, +a)`, eliminating bull-market training bias.
    """

    flip_sign: torch.Tensor
    odd_mask: torch.Tensor

    def __init__(
        self, in_dim: int = 12, hidden: int = 24, dropout: float = 0.15, symmetric: bool = False, min_enter: float = 0.45
    ) -> None:
        super().__init__()
        self.symmetric = symmetric
        self.min_enter = min_enter
        # Features 6 (vol_surge) and 7 (range_exp) are EVEN under Bull<->Bear reflection; all others are ODD
        f_sign = torch.tensor([-1.0, -1.0, -1.0, -1.0, -1.0, -1.0, 1.0, 1.0, -1.0, -1.0, -1.0, -1.0])[:in_dim]
        o_mask = (f_sign < 0.0).float()
        self.register_buffer("flip_sign", f_sign)
        self.register_buffer("odd_mask", o_mask)

        self.lin = nn.Linear(in_dim, 1, bias=False)
        with torch.no_grad():
            self.lin.weight.zero_()
            self.lin.weight[0, 1] = 0.30  # t_24h prior
            self.lin.weight[0, 3] = 0.55  # t_7d prior
            self.lin.weight[0, 4] = 0.20  # t_14d prior
        self.trunk = nn.Sequential(
            nn.Linear(in_dim + 2, hidden),
            nn.LayerNorm(hidden),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, 16),
            nn.LayerNorm(16),
            nn.SiLU(),
        )
        self.res_head = nn.Linear(16, 1)
        nn.init.normal_(self.res_head.weight, std=0.04)
        nn.init.zeros_(self.res_head.bias)
        self.raw_enter = nn.Parameter(torch.tensor(0.55, dtype=torch.float32))
        self.raw_gap = nn.Parameter(torch.tensor(0.35, dtype=torch.float32))

    @property
    def thresholds(self) -> Tuple[torch.Tensor, torch.Tensor]:
        t_enter = self.min_enter + F.softplus(self.raw_enter)
        t_gap = 0.15 + F.softplus(self.raw_gap)
        t_exit = torch.clamp(t_enter - 0.65 * t_gap, min=0.12)
        return t_enter, t_exit

    def rollout(self, feats: torch.Tensor, soft: bool = True) -> torch.Tensor:
        """Sequential Schmitt-trigger rollout over `(T_seq, B_assets, 12)` -> `(T_seq, B_assets)`."""
        t_len, b_a, _ = feats.shape
        prev_a = torch.zeros((b_a, 1), device=feats.device, dtype=feats.dtype)
        t_enter, t_exit = self.thresholds
        outs = []
        for t in range(t_len):
            inp = torch.cat([feats[t], prev_a, prev_a.abs()], dim=-1)
            if self.symmetric:
                f_odd = feats[t] * self.odd_mask
                inp_neg = torch.cat([feats[t] * self.flip_sign, -prev_a, prev_a.abs()], dim=-1)
                res = 0.5 * (self.res_head(self.trunk(inp)) - self.res_head(self.trunk(inp_neg)))
                u = F.linear(f_odd, self.lin.weight) + 0.65 * torch.tanh(res)
            else:
                u = self.lin(feats[t]) + 0.65 * torch.tanh(self.res_head(self.trunk(inp)))
            if soft:
                g_ent = torch.sigmoid(4.5 * (u.abs() - t_enter))
                new_p = g_ent * torch.tanh(1.6 * u)
                g_hold = torch.sigmoid(4.5 * (torch.sign(prev_a) * u - t_exit))
                is_op = torch.clamp(prev_a.abs() * 2.5, 0.0, 1.0)
                cur_a = is_op * (g_hold * prev_a + (1.0 - g_hold) * new_p) + (1.0 - is_op) * new_p
            else:
                mag = torch.clamp(0.75 + 0.25 * (u.abs() - t_enter), 0.70, 1.00)
                ent_p = torch.where(u.abs() > t_enter, torch.sign(u) * mag, torch.zeros_like(u))
                hold_ok = (prev_a.abs() > 0.0) & ((torch.sign(prev_a) * u) > t_exit)
                cur_a = torch.where(hold_ok, prev_a, ent_p)
            prev_a = cur_a
            outs.append(cur_a.squeeze(-1))
        return torch.stack(outs, dim=0)


def train_naive_classifier_fold(
    f_tr: np.ndarray,
    r_tr: np.ndarray,
    f_va: np.ndarray,
    r_va: np.ndarray,
    device: torch.device,
    epochs: int = 16,
) -> NaiveClassifierNN:
    """Trains standard Cross-Entropy next-bar direction classifier `P(r_{t+1} > 0)`."""
    model = NaiveClassifierNN(in_dim=f_tr.shape[-1], hidden=24, dropout=0.15).to(device)
    x_t = torch.from_numpy(f_tr.reshape(-1, f_tr.shape[-1])).to(device)
    y_t = torch.from_numpy((r_tr.reshape(-1) > 0.0).astype(np.float32)).to(device)
    xv = torch.from_numpy(f_va.reshape(-1, f_va.shape[-1])).to(device)
    yv = torch.from_numpy((r_va.reshape(-1) > 0.0).astype(np.float32)).to(device)

    opt = torch.optim.AdamW(model.parameters(), lr=1.5e-3, weight_decay=1e-3)
    best_loss = float("inf")
    best_state = copy.deepcopy(model.state_dict())
    bsz = 1024
    for _ in range(epochs):
        model.train()
        perm = torch.randperm(len(x_t), device=device)
        for st in range(0, len(x_t), bsz):
            idx = perm[st : st + bsz]
            opt.zero_grad()
            loss = F.binary_cross_entropy_with_logits(model(x_t[idx]), y_t[idx])
            loss.backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            vloss = float(F.binary_cross_entropy_with_logits(model(xv), yv).item())
        if vloss < best_loss:
            best_loss = vloss
            best_state = copy.deepcopy(model.state_dict())
    model.load_state_dict(best_state)
    model.eval()
    return model


def actions_to_portfolio_weights(
    actions: np.ndarray, rv: np.ndarray, ref_vol: np.ndarray, single_asset: bool = False, independent_slots: bool = False
) -> np.ndarray:
    """Maps neural regime actions `a in [-1, 1]` to volatility-parity portfolio weights `<= 1.0x` gross."""
    if single_asset:
        w = np.zeros_like(rv)
        a0 = actions[:, 0]
        w[:, 0] = np.where(np.abs(a0) < 0.12, 0.0, np.clip(a0, -1.0, 1.0))
        return w
    vr = np.clip(ref_vol[:, None] / (rv + 1e-8), 0.35, 1.15)
    clean_a = np.where(np.abs(actions) < 0.14, 0.0, actions)
    if not independent_slots:
        w_raw = 0.32 * clean_a * vr
        g = np.sum(np.abs(w_raw), axis=1, keepdims=True)
        return np.where(g > 1.0, w_raw / np.maximum(g, 1e-8), w_raw)

    # Independent entry-locked slots (zero cross-coin rebalancing churn)
    m, n_a = clean_a.shape
    w_out = np.zeros_like(clean_a)
    cur = np.zeros(n_a, dtype=np.float64)
    for i in range(m):
        for j in range(n_a):
            if clean_a[i, j] == 0.0 or (cur[j] != 0.0 and np.sign(cur[j]) != np.sign(clean_a[i, j])):
                cur[j] = 0.0
        cands = [(abs(clean_a[i, j]), j, float(np.sign(clean_a[i, j]))) for j in range(n_a) if clean_a[i, j] != 0.0 and cur[j] == 0.0]
        cands.sort(reverse=True)
        for mag, j, d in cands:
            free_cap = 1.0 - float(np.sum(np.abs(cur)))
            if free_cap < 0.08:
                break
            cur[j] = d * min(0.28 * vr[i, j] * min(mag, 1.0), free_cap)
        w_out[i] = cur
    return w_out


def train_dmn_single_seed(
    f_tr: np.ndarray,
    r_tr: np.ndarray,
    vr_tr: np.ndarray,
    f_va: np.ndarray,
    r_va: np.ndarray,
    vr_va: np.ndarray,
    device: torch.device,
    seed: int = 42,
    single_asset: bool = False,
    epochs: int = 42,
    symmetric: bool = False,
    min_enter: float = 0.45,
) -> CostAwareRegimeDMN:
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = CostAwareRegimeDMN(
        in_dim=f_tr.shape[-1], hidden=24, dropout=0.15, symmetric=symmetric, min_enter=min_enter
    ).to(device)

    seq_len, stride = 128, 64
    n_tr, n_a, d_f = f_tr.shape
    starts = list(range(0, max(n_tr - seq_len, 1), stride))
    if not starts:
        starts = [0]
        seq_len = n_tr

    f_chunks = torch.from_numpy(np.stack([f_tr[s : s + seq_len] for s in starts], axis=1)).to(device)
    r_chunks = torch.from_numpy(np.stack([r_tr[s : s + seq_len] for s in starts], axis=1)).to(device)
    vr_chunks = torch.from_numpy(np.stack([vr_tr[s : s + seq_len] for s in starts], axis=1)).to(device)
    if symmetric:
        fl = model.flip_sign.view(1, 1, 1, -1)
        f_chunks = torch.cat([f_chunks, f_chunks * fl], dim=1)
        r_chunks = torch.cat([r_chunks, -r_chunks], dim=1)
        vr_chunks = torch.cat([vr_chunks, vr_chunks], dim=1)
    n_k = f_chunks.shape[1]

    f_va_t = torch.from_numpy(f_va).to(device)
    r_va_t = torch.from_numpy(r_va).to(device)
    vr_va_t = torch.from_numpy(vr_va).to(device)

    opt = torch.optim.AdamW(model.parameters(), lr=2.2e-3, weight_decay=2e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=2e-4)
    best_va_sr = -1e9
    best_state = copy.deepcopy(model.state_dict())
    slot_scale = 1.0 if single_asset else 0.32

    for ep in range(epochs):
        model.train()
        opt.zero_grad()
        a_flat = model.rollout(f_chunks.reshape(seq_len, n_k * n_a, d_f), soft=True)
        a = a_flat.reshape(seq_len, n_k, n_a)
        w_raw = slot_scale * a * vr_chunks
        gross = w_raw.abs().sum(dim=-1, keepdim=True)
        w = w_raw / torch.clamp(gross, min=1.0)
        prev_w = torch.cat([w[:1].detach(), w[:-1]], dim=0)
        turn = (w - prev_w).abs().sum(dim=-1)
        fee_pen = 6.5e-4 if (symmetric and not single_asset) else 5.0e-4
        rp = ((w * r_chunks).sum(dim=-1) - fee_pen * turn)[8:].reshape(-1)
        sr = rp.mean() / torch.sqrt(rp.var() + 1e-8)
        so = rp.mean() / torch.sqrt(F.relu(-rp).pow(2).mean() + 1e-8)
        min_act = 0.06 if single_asset else (0.045 if symmetric else 0.04)
        max_act = 0.20 if (symmetric and not single_asset) else 0.35
        act_pen = 6.0 * F.relu(min_act - a.abs().mean()) + 3.0 * F.relu(a.abs().mean() - max_act)
        loss = -(sr + 0.30 * so) + act_pen
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.5)
        opt.step()
        sched.step()

        if ep >= 4 and ep % 3 == 0:
            model.eval()
            with torch.no_grad():
                av = model.rollout(f_va_t, soft=False)
                act_v = float((av.abs() > 0.05).float().mean().item())
                wv_raw = slot_scale * av * vr_va_t
                wv = wv_raw / torch.clamp(wv_raw.abs().sum(dim=-1, keepdim=True), min=1.0)
                pwv = torch.cat([torch.zeros_like(wv[:1]), wv[:-1]], dim=0)
                tv = (wv - pwv).abs().sum(dim=-1)
                rv_net = (wv * r_va_t).sum(dim=-1) - 3.0e-4 * tv
                va_sr = float((rv_net.mean() / (rv_net.std() + 1e-8)).item())
                hi_v = 0.28 if (symmetric and not single_asset) else 0.55
                if act_v < 0.03 or act_v > hi_v:
                    va_sr -= 3.0
            if va_sr > best_va_sr:
                best_va_sr = va_sr
                best_state = copy.deepcopy(model.state_dict())

    model.load_state_dict(best_state)
    model.eval()
    return model


def predict_dmn_ensemble_fold(
    feats_all: np.ndarray,
    r_next_all: np.ndarray,
    vr_all: np.ndarray,
    tr_e: int,
    va_s: int,
    va_e: int,
    te_s: int,
    te_e: int,
    device: torch.device,
    single_asset: bool = False,
    symmetric: bool = False,
    min_enter: float = 0.45,
) -> np.ndarray:
    """Trains a 3-seed Cost-Aware Regime DMN ensemble on `[:tr_e]` and predicts `[te_s:te_e]` with causal warmup."""
    warm_s = max(te_s - 32, 0)
    f_eval = torch.from_numpy(feats_all[warm_s:te_e]).to(device)
    preds = []
    for sd in (42, 43, 44):
        m = train_dmn_single_seed(
            feats_all[:tr_e], r_next_all[:tr_e], vr_all[:tr_e],
            feats_all[va_s:va_e], r_next_all[va_s:va_e], vr_all[va_s:va_e],
            device, seed=sd, single_asset=single_asset, symmetric=symmetric, min_enter=min_enter,
        )
        with torch.no_grad():
            a_seq = m.rollout(f_eval, soft=False).cpu().numpy()
        preds.append(a_seq[te_s - warm_s :])
    ens = np.mean(preds, axis=0)
    if symmetric:
        # Require >= 2/3 seed consensus (`|ens| >= 0.44`) and normalize conviction into `[0.85, 1.0]`
        mag = np.clip(np.abs(ens) * 1.25, 0.85, 1.00)
        return np.where(np.abs(ens) >= 0.44, np.sign(ens) * mag, 0.0)
    out = np.zeros_like(ens)
    cur = np.zeros(ens.shape[1], dtype=np.float64)
    for i in range(len(ens)):
        cand = np.where(np.abs(ens[i]) < 0.14, 0.0, ens[i])
        cur = np.where((cand != 0.0) & (np.abs(cand - cur) < 0.09), cur, cand)
        out[i] = cur
    return out


def apply_cvar_to_dmn(
    w_dmn: np.ndarray, sims_2d: np.ndarray, fold_refs: List[Tuple[int, int, np.ndarray]]
) -> np.ndarray:
    """Scales learned DMN portfolio weights on rebalance events via direction-matched 2D Flow `CVaR_95`."""
    w_out = w_dmn.copy()
    for s_idx, e_idx, va_ref in fold_refs:
        cur_m = 1.0
        for i in range(s_idx, e_idx):
            wi = w_dmn[i]
            if np.sum(np.abs(wi)) < 1e-6:
                cur_m = 1.0
                w_out[i] = 0.0
                continue
            prev_wi = w_dmn[i - 1] if i > 0 else np.zeros_like(wi)
            if np.sum(np.abs(wi - prev_wi)) > 0.03 or i == s_idx:
                cur_m = float(np.clip(direction_matched_cvar_scale(wi, sims_2d[i], va_ref), 0.50, 1.02))
            sc = wi * cur_m
            g = float(np.sum(np.abs(sc)))
            w_out[i] = sc / g if g > 1.0 else sc
    return w_out


def main() -> None:
    repo_root = Path(__file__).resolve().parent.parent
    data_dir = repo_root.parent / "quant_lab" / "data"
    device = select_device()

    ts_all, rets, x_panel, rv_panel, y_panel = load_aligned_10asset_panel(data_dir, lookback=84, horizon=12)
    sig = compute_causal_panel_signals(rets, lookback=84, horizon=12)
    feats = build_regime_features(data_dir, ts_all, sig["valid_t"], rets, sig)
    ts = ts_all[sig["valid_t"]]
    m_bars, n_a = len(ts), len(UNIVERSE)

    ref_vol = pd.Series(sig["rv"][:, 0]).expanding(min_periods=60).median().bfill().to_numpy()
    vr_all = np.clip(ref_vol[:, None] / (sig["rv"] + 1e-8), 0.35, 1.15).astype(np.float32)
    r_next_f32 = sig["r_next"].astype(np.float32)

    start_wf = int(np.searchsorted(ts, pd.Timestamp("2024-01-01", tz="UTC")))
    n_folds = 6
    fold_size = (m_bars - start_wf) // n_folds
    n_dmn_params = sum(p.numel() for p in CostAwareRegimeDMN().parameters())
    print(f"Panel: {m_bars:,} bars | Strictly OOS 2024-2026: {m_bars - start_wf:,} bars | DMN params: {n_dmn_params:,}")

    a_naive_10 = np.zeros((m_bars, n_a), dtype=np.float64)
    a_dmn_btc = np.zeros((m_bars, 1), dtype=np.float64)
    a_dmn_10 = np.zeros((m_bars, n_a), dtype=np.float64)
    a_dmn_10_sym = np.zeros((m_bars, n_a), dtype=np.float64)
    btc_1d_mult = np.ones(m_bars, dtype=np.float64)
    sims_2d = np.zeros((m_bars, 384, n_a), dtype=np.float32)
    fold_refs_2d: List[Tuple[int, int, np.ndarray]] = []

    for f in range(n_folds):
        te_s = start_wf + f * fold_size
        te_e = m_bars if f == n_folds - 1 else te_s + fold_size
        va_len = max(int((te_s - 12) * 0.16), 140)
        tr_e = te_s - 12 - va_len
        va_s, va_e = tr_e + 12, te_s - 12

        # 1. Naive Cross-Entropy Direction Classifier NN
        torch.manual_seed(42 + f)
        clf = train_naive_classifier_fold(
            feats[:tr_e], r_next_f32[:tr_e], feats[va_s:va_e], r_next_f32[va_s:va_e], device
        )
        with torch.no_grad():
            p_up = torch.sigmoid(clf(torch.from_numpy(feats[te_s:te_e]).to(device))).cpu().numpy()
        a_naive_10[te_s:te_e] = np.where(p_up > 0.525, 1.0, np.where(p_up < 0.475, -1.0, 0.0))

        # 2. Cost-Aware Regime DMN (Single-Asset BTC, Unconstrained 10-Coin, and Z2-Symmetric 10-Coin)
        a_dmn_btc[te_s:te_e] = predict_dmn_ensemble_fold(
            feats[:, 0:1, :], r_next_f32[:, 0:1], np.ones((m_bars, 1), dtype=np.float32),
            tr_e, va_s, va_e, te_s, te_e, device, single_asset=True,
        )
        a_dmn_10[te_s:te_e] = predict_dmn_ensemble_fold(
            feats, r_next_f32, vr_all, tr_e, va_s, va_e, te_s, te_e, device, single_asset=False,
        )
        a_dmn_10_sym[te_s:te_e] = predict_dmn_ensemble_fold(
            feats, r_next_f32, vr_all, tr_e, va_s, va_e, te_s, te_e, device,
            single_asset=False, symmetric=True, min_enter=0.78,
        )

        # 3. 1D BTC RG-FFTFlow & Compact 1/10th 2D Spectral Flow Risk Engines
        torch.manual_seed(42 + f)
        np.random.seed(42 + f)
        m_1d = RGFFTFlow(
            lookback=84, horizon=12, in_channels=7, context_dim=64,
            ir_modes=3, ir_layers=5, uv_layers=2, time_layers=2, dropout=0.15, base_dist="student_t",
        ).to(device)
        m_1d = train_fold_model(
            m_1d, x_panel[:tr_e, 0], rv_panel[:tr_e, 0], y_panel[:tr_e, 0],
            x_panel[va_s:va_e, 0], rv_panel[va_s:va_e, 0], y_panel[va_s:va_e, 0], device,
        )
        va_std1 = batched_sim_step1(m_1d, x_panel[va_s:va_e, 0], rv_panel[va_s:va_e, 0], device, is_rg=True).std(axis=1)
        te_std1 = batched_sim_step1(m_1d, x_panel[te_s:te_e, 0], rv_panel[te_s:te_e, 0], device, is_rg=True).std(axis=1) + 1e-8
        btc_1d_mult[te_s:te_e] = np.clip(float(np.percentile(va_std1, 40)) / te_std1, 0.50, 1.00)

        m_2d = AssetTimeRGFFTFlow(
            n_assets=n_a, lookback=84, horizon=12, in_channels=7, context_dim=16,
            macro_ir_layers=3, idio_ir_layers=1, dropout=0.10, use_spectral_rg=False,
            width_scale=0.22, full_spectral_flow=True,
        )
        m_2d = train_2d_fold(
            m_2d, x_panel[:tr_e], rv_panel[:tr_e], y_panel[:tr_e],
            x_panel[va_s:va_e], rv_panel[va_s:va_e], y_panel[va_s:va_e], device, lr=1e-3,
        )
        _, va_s1, _ = eval_2d_samples(m_2d, x_panel[va_s:va_e], rv_panel[va_s:va_e], y_panel[va_s:va_e], device)
        _, te_s1, _ = eval_2d_samples(m_2d, x_panel[te_s:te_e], rv_panel[te_s:te_e], y_panel[te_s:te_e], device)
        sims_2d[te_s:te_e] = te_s1
        fold_refs_2d.append((te_s, te_e, subsample_va_sims(va_s1)))
        print(f"  [Fold {f+1}/6] {str(ts[te_s])[:10]} -> {str(ts[te_e-1])[:10]} complete")

    # Assemble portfolio weights across the strictly OOS 2024-2026 window (`[start_wf:]`)
    al_btc = (
        (np.abs(sig["t_long"][:, 0]) > 1.25)
        & (np.sign(sig["t_long"][:, 0]) == np.sign(sig["t_short"][:, 0]))
        & (np.abs(sig["t_short"][:, 0]) > 0.60)
    )
    dir_btc = np.sign(sig["t_long"][:, 0])

    w_btc_naive = np.zeros_like(sig["r_next"])
    w_btc_naive[:, 0] = a_naive_10[:, 0]

    w_btc_tsmom = np.zeros_like(sig["r_next"])
    w_btc_tsmom[:, 0] = entry_locked_positions(al_btc, dir_btc, np.ones(m_bars))

    w_btc_ts_flow = np.zeros_like(sig["r_next"])
    w_btc_ts_flow[:, 0] = entry_locked_positions(al_btc, dir_btc, btc_1d_mult)

    w_btc_dmn = actions_to_portfolio_weights(a_dmn_btc, sig["rv"], ref_vol, single_asset=True)

    # Lock 1D RG-Flow entry sizing onto BTC DMN regime changes
    w_btc_dmn_flow = w_btc_dmn.copy()
    cur_bm = 1.0
    for i in range(start_wf, m_bars):
        v = w_btc_dmn[i, 0]
        pv = w_btc_dmn[i - 1, 0]
        if abs(v) < 1e-6:
            cur_bm = 1.0
            w_btc_dmn_flow[i, 0] = 0.0
        else:
            if abs(v - pv) > 0.05:
                cur_bm = float(btc_1d_mult[i])
            w_btc_dmn_flow[i, 0] = v * cur_bm

    w_10_naive = actions_to_portfolio_weights(a_naive_10, sig["rv"], ref_vol, single_asset=False)
    w_10_tsmom = build_multi_tsmom_weights(sig["t_long"], sig["t_short"], sig["rv"], flow_scale=None, max_gross=1.0)
    w_10_ts_flow = apply_cvar_to_dmn(w_10_tsmom, sims_2d, fold_refs_2d)
    w_10_dmn = actions_to_portfolio_weights(a_dmn_10, sig["rv"], ref_vol, single_asset=False)
    w_10_dmn_flow = apply_cvar_to_dmn(w_10_dmn, sims_2d, fold_refs_2d)
    w_10_sym = actions_to_portfolio_weights(a_dmn_10_sym, sig["rv"], ref_vol, single_asset=False, independent_slots=True)
    w_10_sym_flow = apply_cvar_to_dmn(w_10_sym, sims_2d, fold_refs_2d)

    strategies = {
        "A1. BTC Naive Classifier NN": w_btc_naive,
        "A2. BTC Simple TSMOM (Rule)": w_btc_tsmom,
        "A3. BTC Simple TSMOM + 1D Flow": w_btc_ts_flow,
        "A4. BTC Cost-Aware Regime DMN": w_btc_dmn,
        "A5. BTC Regime DMN + 1D Flow": w_btc_dmn_flow,
        "B1. 10-Coin Naive Classifier NN": w_10_naive,
        "B2. 10-Coin Simple TSMOM (Rule)": w_10_tsmom,
        "B3. 10-Coin TSMOM + 2D Flow": w_10_ts_flow,
        "B4. 10-Coin Unconstrained DMN": w_10_dmn,
        "B5. 10-Coin Unconstr. DMN + 2D Flow": w_10_dmn_flow,
        "B6. 10-Coin Z2-Sym DMN (Indep)": w_10_sym,
        "B7. 10-Coin Z2-Sym DMN + 2D Flow": w_10_sym_flow,
    }

    ts_oos = ts[start_wf:]
    rn_oos = sig["r_next"][start_wf:]
    summary, eq_map, dd_map = {}, {}, {}

    print("\n=== Strictly Out-of-Sample 2024-01 -> 2026-11 Walk-Forward (12,745 bars, 3 bps/leg) ===")
    for name, w_all in strategies.items():
        w_sub = w_all[start_wf:]
        m_oos, eq, dd, _ = eval_multi_portfolio(w_sub, rn_oos, ts_oos, fee_bps=3.0)
        yrs = {}
        for yr in (2024, 2025, 2026):
            ym = ts_oos.year == yr
            my, _, _, _ = eval_multi_portfolio(w_sub[ym], rn_oos[ym], ts_oos[ym], fee_bps=3.0)
            yrs[str(yr)] = my["net_cum_pct"]
        summary[name] = {"oos_2024_2026": m_oos, "years": yrs}
        eq_map[name] = eq
        dd_map[name] = dd
        print(
            f"  {name:<34} | Net: {m_oos['net_cum_pct']:+7.2f}% (CAGR {m_oos['cagr_pct']:+6.2f}%) | "
            f"SR: {m_oos['net_sharpe']:+5.2f} | MaxDD: {m_oos['max_dd_pct']:6.2f}% | "
            f"Calmar: {m_oos['calmar']:+5.2f} | Active: {m_oos['active_bars_pct']:4.1f}% | "
            f"Turn: {m_oos['total_turnover_x']:6.1f}x | 24/25/26: {yrs['2024']:+5.1f}%/{yrs['2025']:+5.1f}%/{yrs['2026']:+5.1f}%"
        )

    out_repo = repo_root / "outputs"
    out_guide = repo_root.parent / "quant_lab" / "outputs"
    out_repo.mkdir(parents=True, exist_ok=True)
    out_guide.mkdir(parents=True, exist_ok=True)
    (out_repo / "deep_regime_nn_results.json").write_text(
        json.dumps({"dmn_params": int(n_dmn_params), "results": summary}, indent=2)
    )

    dts = ts_oos.tz_localize(None)
    fig, axes = plt.subplots(1, 3, figsize=(15.4, 4.8))
    plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False})

    btc_styles = [
        ("A1. BTC Naive Classifier NN", "#999999", ":", 1.3, "Naive BCE Classifier NN"),
        ("A2. BTC Simple TSMOM (Rule)", "#e69f00", "--", 1.5, "Simple TSMOM (Rule)"),
        ("A3. BTC Simple TSMOM + 1D Flow", "#d55e00", "-.", 1.7, "TSMOM + 1D Flow"),
        ("A4. BTC Cost-Aware Regime DMN", "#0072b2", "--", 1.9, "Cost-Aware Regime DMN"),
        ("A5. BTC Regime DMN + 1D Flow", "#003366", "-", 2.3, "Regime DMN + 1D Flow"),
    ]
    for k, c, ls, lw, lbl in btc_styles:
        m = summary[k]["oos_2024_2026"]
        axes[0].plot(dts, (eq_map[k] - 1.0) * 100.0, color=c, ls=ls, lw=lw, label=f"{lbl} ({m['net_cum_pct']:+.1f}%, SR {m['net_sharpe']:.2f})")
    axes[0].axhline(0.0, color="#777777", lw=0.8)
    axes[0].set_title("A. Single-Asset BTC OOS Equity (2024–2026)", fontweight="bold")
    axes[0].set_ylabel("Cumulative Net Return (%)")
    axes[0].legend(loc="upper left", fontsize=7.4)
    axes[0].grid(alpha=0.25, ls="--")

    m10_styles = [
        ("B1. 10-Coin Naive Classifier NN", "#999999", ":", 1.2, "10-Coin Naive BCE NN"),
        ("B2. 10-Coin Simple TSMOM (Rule)", "#56b4e9", "--", 1.5, "10-Coin Simple TSMOM"),
        ("B3. 10-Coin TSMOM + 2D Flow", "#0072b2", "-.", 1.7, "10-Coin TSMOM + 2D Flow"),
        ("B4. 10-Coin Unconstrained DMN", "#d55e00", ":", 1.6, "10-Coin Unconstr. DMN"),
        ("B6. 10-Coin Z2-Sym DMN (Indep)", "#2ca02c", "--", 1.9, "10-Coin Z2-Sym DMN"),
        ("B7. 10-Coin Z2-Sym DMN + 2D Flow", "#4b0082", "-", 2.4, "10-Coin Z2-Sym DMN + 2D Flow"),
    ]
    for k, c, ls, lw, lbl in m10_styles:
        m = summary[k]["oos_2024_2026"]
        axes[1].plot(dts, (eq_map[k] - 1.0) * 100.0, color=c, ls=ls, lw=lw, label=f"{lbl} ({m['net_cum_pct']:+.1f}%, SR {m['net_sharpe']:.2f})")
        if k != "B1. 10-Coin Naive Classifier NN":
            axes[2].plot(dts, dd_map[k], color=c, ls=ls, lw=lw, label=f"{lbl} (DD {m['max_dd_pct']:.1f}%)")
    axes[1].axhline(0.0, color="#777777", lw=0.8)
    axes[1].set_title("B. 10-Coin Multi-Asset OOS Equity (2024–2026)", fontweight="bold")
    axes[1].legend(loc="upper left", fontsize=7.4)
    axes[1].grid(alpha=0.25, ls="--")
    axes[2].set_title("C. 10-Coin OOS Underwater Drawdown (%)", fontweight="bold")
    axes[2].set_ylabel("Drawdown (%)")
    axes[2].legend(loc="lower left", fontsize=7.4)
    axes[2].grid(alpha=0.25, ls="--")
    for ax in axes:
        ax.xaxis.set_major_locator(mdates.MonthLocator(interval=8))
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
        ax.tick_params(axis="x", labelsize=8.3)
    fig.tight_layout(pad=1.2)
    for d in (out_repo, out_guide):
        fig.savefig(d / "fig4_deep_regime_nn.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved -> {out_guide / 'fig4_deep_regime_nn.png'}")


if __name__ == "__main__":
    main()
