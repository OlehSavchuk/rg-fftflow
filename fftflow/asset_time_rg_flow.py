"""2D Spatio-Spectral Renormalization-Group Flow (Asset x Time RG-FFTFlow).

Models the joint multi-asset, multi-horizon return distribution `Y in R^{N x H}` by
combining two orthogonal domain transforms suited to each axis's geometry:
  1. Asset Axis (`N`): Empirical correlation eigenbasis whitening (`Q, Lambda`),
     separating systemic market/sector eigenmodes (`m < M_ir`) from dollar/beta-neutral
     idiosyncratic altcoin spread modes (`m >= M_ir`) with exact closed-form `log|det J|`.
  2. Time Axis (`H`): Exact orthonormal `1D RealFFT` sorted by frequency, separating
     slow multi-hour drift (`w < d_t_ir`) from fast microstructure chop (`w >= d_t_ir`).

In the resulting 2D `(Asset Mode x Frequency)` lattice, coordinates partition into a
3-tier Wilsonian RG cascade:
  - Tier 1 (`Macro IR`): Systemic market/sector low-frequency modes (`M_ir x d_t_ir`).
  - Tier 2 (`Idio IR`): Cross-sectional dispersion low-frequency modes (`(N - M_ir) x d_t_ir`),
    cascading from `Macro IR` energy (`[s_macro, s_macro^2]`).
  - Tier 3 (`Joint UV`): High-frequency modes across all `N` eigenmodes (`N x (H - d_t_ir)`),
    cascading from `[Macro IR, Idio IR]` energy.
"""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .bijectors import Bijector, Chain, Invert, Permute, RealFFT, RealNVP
from .rg_flow import CrossScaleCascade, SubspaceFlow, build_frequency_sorted_permutation


def build_2d_rg_permutation(
    n_assets: int,
    horizon: int,
    macro_modes: int,
    d_t_ir: int,
) -> Tuple[List[int], int, int, int]:
    """Builds coordinate permutation partitioning flattened `(N, H_freq)` into:
      `[Macro_IR (d_macro), Idio_IR (d_idio), Joint_UV (d_uv)]`.
    """
    macro_idx: List[int] = []
    idio_idx: List[int] = []
    uv_idx: List[int] = []

    for m in range(n_assets):
        for w in range(horizon):
            flat = m * horizon + w
            if w < d_t_ir:
                if m < macro_modes:
                    macro_idx.append(flat)
                else:
                    idio_idx.append(flat)
            else:
                uv_idx.append(flat)

    perm = macro_idx + idio_idx + uv_idx
    return perm, len(macro_idx), len(idio_idx), len(uv_idx)


class AssetSpectralWhiteningBijector(Bijector):
    """Invertible cross-asset factor rotation & eigenvalue scaling on flattened `(N * H)`.

    `forward` (`v -> u`, whitened factor space to standardized asset space):
        `U = Q @ diag(sqrt(eigvals)) @ V`,  `log|det J| = +(H / 2) * sum(log(eigvals))`
    `inverse` (`u -> v`, standardized asset space to whitened factor space):
        `V = diag(1 / sqrt(eigvals)) @ Q^T @ U`,  `log|det J| = -(H / 2) * sum(log(eigvals))`
    """

    eigvecs: torch.Tensor
    eigvals: torch.Tensor

    def __init__(self, n_assets: int, horizon: int) -> None:
        super().__init__()
        self.n_assets = n_assets
        self.horizon = horizon
        self.register_buffer("eigvecs", torch.eye(n_assets, dtype=torch.float32))
        self.register_buffer("eigvals", torch.ones(n_assets, dtype=torch.float32))

    def set_basis(self, eigvecs: torch.Tensor, eigvals: torch.Tensor) -> None:
        if eigvecs.shape != (self.n_assets, self.n_assets):
            raise ValueError(f"Expected eigvecs {(self.n_assets, self.n_assets)}, got {eigvecs.shape}.")
        if eigvals.shape != (self.n_assets,):
            raise ValueError(f"Expected eigvals {(self.n_assets,)}, got {eigvals.shape}.")
        self.eigvecs.copy_(eigvecs.to(device=self.eigvecs.device, dtype=self.eigvecs.dtype))
        self.eigvals.copy_(eigvals.clamp(min=1e-4).to(device=self.eigvals.device, dtype=self.eigvals.dtype))

    def forward(
        self, x: torch.Tensor, context: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        lead = x.shape[:-1]
        v = x.reshape(*lead, self.n_assets, self.horizon)
        q = self.eigvecs.to(dtype=x.dtype, device=x.device)
        scale = torch.sqrt(self.eigvals.to(dtype=x.dtype, device=x.device)).unsqueeze(-1)
        u = torch.einsum("ij,...jh->...ih", q, v * scale)
        ldj = (0.5 * self.horizon * torch.log(self.eigvals.to(dtype=x.dtype, device=x.device)).sum()).expand(lead)
        return u.reshape(*lead, self.n_assets * self.horizon), ldj

    def inverse(
        self, y: torch.Tensor, context: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        lead = y.shape[:-1]
        u = y.reshape(*lead, self.n_assets, self.horizon)
        q = self.eigvecs.to(dtype=y.dtype, device=y.device)
        inv_scale = torch.rsqrt(self.eigvals.to(dtype=y.dtype, device=y.device)).unsqueeze(-1)
        v = torch.einsum("ji,...jh->...ih", q, u) * inv_scale
        ldj = (-0.5 * self.horizon * torch.log(self.eigvals.to(dtype=y.dtype, device=y.device)).sum()).expand(lead)
        return v.reshape(*lead, self.n_assets * self.horizon), ldj


class RowRealFFT2D(Bijector):
    """Applies exact orthonormal `RealFFT(H)` + ascending frequency sort along each of `N` rows."""

    freq_perm: torch.Tensor
    inv_freq_perm: torch.Tensor

    def __init__(self, n_assets: int, horizon: int) -> None:
        super().__init__()
        self.n_assets = n_assets
        self.horizon = horizon
        self.rfft = RealFFT(horizon)
        order = torch.tensor(build_frequency_sorted_permutation(horizon), dtype=torch.long)
        self.register_buffer("freq_perm", order)
        self.register_buffer("inv_freq_perm", torch.argsort(order))

    def forward(
        self, x: torch.Tensor, context: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        lead = x.shape[:-1]
        mat = x.reshape(*lead, self.n_assets, self.horizon)
        spec, _ = self.rfft.forward(mat)
        spec_sorted = spec[..., self.freq_perm]
        ldj = torch.zeros(lead, dtype=x.dtype, device=x.device)
        return spec_sorted.reshape(*lead, self.n_assets * self.horizon), ldj

    def inverse(
        self, y: torch.Tensor, context: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        lead = y.shape[:-1]
        spec_sorted = y.reshape(*lead, self.n_assets, self.horizon)
        spec = spec_sorted[..., self.inv_freq_perm]
        mat, _ = self.rfft.inverse(spec)
        ldj = torch.zeros(lead, dtype=y.dtype, device=y.device)
        return mat.reshape(*lead, self.n_assets * self.horizon), ldj


class CrossAssetSpectralEncoder(nn.Module):
    """Weight-shared per-asset spectral-temporal encoder + Cross-Asset Attention fusion.

    Maps `x_past` `(B, N, L, C)` and `scale_anchor` `(B, N, 1)` to:
      - `context`: `(B, context_dim)` global market + cross-sectional dispersion state
      - `cond_mu`: `(B, N, H)` heteroskedastic conditional drift per asset & step
      - `cond_sigma`: `(B, N, H)` heteroskedastic conditional vol scale per asset & step
    """

    hist_ir_idx: torch.Tensor

    def __init__(
        self,
        n_assets: int = 10,
        lookback: int = 84,
        horizon: int = 12,
        in_channels: int = 7,
        token_dim: int = 64,
        context_dim: int = 64,
        k_hist_modes: int = 16,
        dropout: float = 0.15,
        width_scale: float = 1.0,
    ) -> None:
        super().__init__()
        self.n_assets = n_assets
        self.lookback = lookback
        self.horizon = horizon
        self.token_dim = token_dim

        self.fft = RealFFT(lookback)
        k_hist = min(k_hist_modes, lookback // 2 - 1)
        n_sub = 2 * k_hist + 1
        freq_order = build_frequency_sorted_permutation(lookback)
        self.register_buffer("hist_ir_idx", torch.tensor(freq_order[:n_sub], dtype=torch.long))

        emb_dim = 16 if width_scale == 1.0 else max(4, round(16 * width_scale))
        c_dim = 32 if width_scale == 1.0 else max(8, round(32 * width_scale))
        g_dim = 48 if width_scale == 1.0 else max(8, round(48 * width_scale))
        sp_mid = 64 if width_scale == 1.0 else max(12, round(64 * width_scale))
        tok_mid = 96 if width_scale == 1.0 else max(16, round(96 * width_scale))
        glob_mid = 128 if width_scale == 1.0 else max(16, round(128 * width_scale))

        self.asset_emb = nn.Embedding(n_assets, emb_dim)

        self.temporal_conv = nn.Sequential(
            nn.Conv1d(in_channels, c_dim, kernel_size=5, padding=2),
            nn.SiLU(),
            nn.Conv1d(c_dim, c_dim, kernel_size=5, dilation=3, padding=6),
            nn.SiLU(),
            nn.Conv1d(c_dim, c_dim, kernel_size=5, dilation=9, padding=18),
            nn.SiLU(),
        )
        self.gru = nn.GRU(input_size=c_dim, hidden_size=g_dim, num_layers=1, batch_first=True)

        self.spec_proj = nn.Sequential(
            nn.Linear(n_sub * 3, sp_mid),
            nn.LayerNorm(sp_mid),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(sp_mid, g_dim),
            nn.SiLU(),
        )

        self.recent_lags = min(6, lookback)
        per_asset_in = g_dim + g_dim + self.recent_lags * in_channels + emb_dim
        self.token_proj = nn.Sequential(
            nn.Linear(per_asset_in, tok_mid),
            nn.LayerNorm(tok_mid),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(tok_mid, token_dim),
            nn.LayerNorm(token_dim),
        )

        # Permutation-equivariant cross-asset interaction layer
        n_heads = 4 if token_dim % 4 == 0 else (2 if token_dim % 2 == 0 else 1)
        self.attn_norm = nn.LayerNorm(token_dim)
        self.cross_attn = nn.MultiheadAttention(
            embed_dim=token_dim, num_heads=n_heads, dropout=dropout, batch_first=True
        )
        self.ffn = nn.Sequential(
            nn.LayerNorm(token_dim),
            nn.Linear(token_dim, token_dim * 2),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(token_dim * 2, token_dim),
        )

        # Global context combines anchor asset (BTC), cross-sectional mean, and cross-sectional dispersion (std)
        self.global_proj = nn.Sequential(
            nn.Linear(token_dim * 3, glob_mid),
            nn.LayerNorm(glob_mid),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(glob_mid, context_dim),
            nn.LayerNorm(context_dim),
            nn.SiLU(),
        )

        self.drift_head = nn.Linear(token_dim + context_dim, horizon)
        self.log_vol_head = nn.Linear(token_dim + context_dim, horizon)
        nn.init.zeros_(self.drift_head.weight)
        nn.init.zeros_(self.drift_head.bias)
        nn.init.zeros_(self.log_vol_head.weight)
        nn.init.zeros_(self.log_vol_head.bias)

    def forward(
        self, x_past: torch.Tensor, scale_anchor: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        bsz, n_a, look, ch = x_past.shape
        if n_a != self.n_assets or look != self.lookback:
            raise ValueError(f"Expected (B, {self.n_assets}, {self.lookback}, C), got {x_past.shape}.")

        flat = x_past.reshape(bsz * n_a, look, ch)
        conv_out = self.temporal_conv(flat.transpose(1, 2))[:, :, :look].transpose(1, 2)
        _, h_last = self.gru(conv_out)
        h_temp = h_last.squeeze(0)

        f0 = self.fft.forward(flat[:, :, 0])[0][..., self.hist_ir_idx]
        f1 = self.fft.forward(flat[:, :, 1])[0][..., self.hist_ir_idx]
        f3 = self.fft.forward(flat[:, :, 3])[0][..., self.hist_ir_idx]
        h_spec = self.spec_proj(torch.cat([f0, f1, f3], dim=-1))

        h_rec = flat[:, -self.recent_lags :, :].reshape(bsz * n_a, -1)
        ids = torch.arange(n_a, device=x_past.device).unsqueeze(0).expand(bsz, n_a).reshape(bsz * n_a)
        h_emb = self.asset_emb(ids)

        tokens = self.token_proj(torch.cat([h_temp, h_spec, h_rec, h_emb], dim=-1)).reshape(bsz, n_a, self.token_dim)
        normed = self.attn_norm(tokens)
        attn_out, _ = self.cross_attn(normed, normed, normed, need_weights=False)
        tokens = tokens + attn_out
        tokens = tokens + self.ffn(tokens)

        t_anchor = tokens[:, 0, :]
        t_mean = tokens.mean(dim=1)
        t_disp = tokens.std(dim=1, unbiased=False)
        context = self.global_proj(torch.cat([t_anchor, t_mean, t_disp], dim=-1))

        ctx_per_asset = context.unsqueeze(1).expand(bsz, n_a, context.shape[-1])
        joint_tok = torch.cat([tokens, ctx_per_asset], dim=-1)

        vol_mult = torch.exp(1.1 * torch.tanh(self.log_vol_head(joint_tok)))
        cond_sigma = scale_anchor * vol_mult + 1e-6
        cond_mu = scale_anchor * 0.5 * torch.tanh(self.drift_head(joint_tok))
        return context, cond_mu, cond_sigma


class AssetTimeRGFFTFlow(nn.Module):
    """Joint 2D `(Asset x Time)` Wilsonian Renormalization-Group Spectral Normalizing Flow.

    Supports `use_spectral_rg=True` (default 2D `(Asset Eigenmode x Fourier Frequency)`
    3-tier `Macro IR -> Idio IR -> UV` cascade) as well as `use_spectral_rg=False`
    (matched whitened factor-space `120D` time-domain RealNVP ablation).
    """

    def __init__(
        self,
        n_assets: int = 10,
        lookback: int = 84,
        horizon: int = 12,
        in_channels: int = 7,
        context_dim: int = 64,
        macro_asset_modes: int = 3,
        ir_time_modes: int = 2,
        macro_ir_layers: int = 4,
        idio_ir_layers: int = 2,
        uv_layers: int = 2,
        dropout: float = 0.15,
        base_dist: str = "student_t",
        init_df: float = 4.5,
        use_spectral_rg: bool = True,
        width_scale: float = 1.0,
        full_spectral_flow: bool = False,
    ) -> None:
        super().__init__()
        self.n_assets = n_assets
        self.lookback = lookback
        self.horizon = horizon
        self.total_dim = n_assets * horizon
        self.base_dist_type = base_dist
        self.use_spectral_rg = use_spectral_rg
        self.full_spectral_flow = full_spectral_flow

        self.encoder = CrossAssetSpectralEncoder(
            n_assets=n_assets,
            lookback=lookback,
            horizon=horizon,
            in_channels=in_channels,
            token_dim=context_dim,
            context_dim=context_dim,
            dropout=dropout,
            width_scale=width_scale,
        )

        self.whitener = AssetSpectralWhiteningBijector(n_assets=n_assets, horizon=horizon)
        h_macro = 96 if width_scale == 1.0 else max(10, round(96 * width_scale))
        h_idio = 64 if width_scale == 1.0 else max(8, round(64 * width_scale))
        h_casc1 = 80 if width_scale == 1.0 else max(10, round(80 * width_scale))
        h_casc2 = 96 if width_scale == 1.0 else max(10, round(96 * width_scale))

        if use_spectral_rg:
            d_t_ir = min(2 * ir_time_modes + 1, horizon - 2)
            m_ir = min(macro_asset_modes, n_assets - 1)
            perm_2d, d_macro, d_idio, d_uv = build_2d_rg_permutation(
                n_assets=n_assets, horizon=horizon, macro_modes=m_ir, d_t_ir=d_t_ir
            )
            self.d_macro = d_macro
            self.d_idio = d_idio
            self.d_uv = d_uv
            d_all_ir = d_macro + d_idio

            # Tier 1: Macro IR flow (`d_macro`)
            p_macro = [(i + max(d_macro // 2, 1)) % d_macro for i in range(d_macro)]
            macro_steps: List[Bijector] = []
            for _ in range(macro_ir_layers):
                macro_steps.append(
                    RealNVP(
                        dim=d_macro,
                        hidden_dims=(h_macro, h_macro),
                        context_dim=context_dim,
                        dropout=dropout,
                        scale_bound=1.1,
                    )
                )
                macro_steps.append(Permute(p_macro))
            macro_chain = Chain(macro_steps)

            # Tier 2: Idio IR cascade & flow (`d_idio` conditioned on `d_macro`)
            p_idio = [(i + max(d_idio // 2, 1)) % d_idio for i in range(d_idio)]
            idio_steps: List[Bijector] = []
            for _ in range(idio_ir_layers):
                idio_steps.append(
                    RealNVP(
                        dim=d_idio,
                        hidden_dims=(h_idio, h_idio),
                        context_dim=context_dim + d_macro,
                        dropout=dropout,
                        scale_bound=0.9,
                    )
                )
                idio_steps.append(Permute(p_idio))
            idio_chain = Chain(idio_steps)

            # Combined IR block (`d_all_ir = d_macro + d_idio`): Macro IR -> Cascade -> Idio IR
            all_ir_chain = Chain(
                [
                    SubspaceFlow(d_macro, d_idio, macro_chain, target="ir", condition_on_ir=False),
                    CrossScaleCascade(
                        d_ir=d_macro, d_uv=d_idio, context_dim=context_dim, hidden_dim=h_casc1, dropout=dropout, scale_bound=1.0
                    ),
                    SubspaceFlow(d_macro, d_idio, idio_chain, target="uv", condition_on_ir=True),
                ]
            )

            # Tier 3: Joint UV cascade & flow (`d_uv` conditioned on `d_all_ir`)
            p_uv = [(i + max(d_uv // 2, 1)) % d_uv for i in range(d_uv)]
            uv_steps: List[Bijector] = []
            for _ in range(uv_layers):
                uv_steps.append(
                    RealNVP(
                        dim=d_uv,
                        hidden_dims=(h_idio, h_idio),
                        context_dim=context_dim + d_all_ir,
                        dropout=dropout,
                        scale_bound=0.8,
                    )
                )
                uv_steps.append(Permute(p_uv))
            uv_chain = Chain(uv_steps)

            chain_steps: List[Bijector] = [
                RowRealFFT2D(n_assets=n_assets, horizon=horizon),
                Permute(perm_2d),
                SubspaceFlow(d_all_ir, d_uv, all_ir_chain, target="ir", condition_on_ir=False),
                CrossScaleCascade(
                    d_ir=d_all_ir, d_uv=d_uv, context_dim=context_dim, hidden_dim=h_casc2, dropout=dropout, scale_bound=0.9
                ),
                SubspaceFlow(d_all_ir, d_uv, uv_chain, target="uv", condition_on_ir=True),
                Invert(Permute(perm_2d)),
                Invert(RowRealFFT2D(n_assets=n_assets, horizon=horizon)),
                self.whitener,
            ]
        else:
            # Dense 120D 2D Flow: either Full Spectral (`full_spectral_flow=True`) or Time-Domain RealNVP
            self.d_macro = 0
            self.d_idio = 0
            self.d_uv = self.total_dim
            shift = self.total_dim // 3
            p_dense = [(i + shift) % self.total_dim for i in range(self.total_dim)]
            chain_steps = []
            if full_spectral_flow:
                chain_steps.append(RowRealFFT2D(n_assets=n_assets, horizon=horizon))
            n_dense = macro_ir_layers + idio_ir_layers
            for _ in range(n_dense):
                chain_steps.append(
                    RealNVP(
                        dim=self.total_dim,
                        hidden_dims=(h_macro, h_macro),
                        context_dim=context_dim,
                        dropout=dropout,
                        scale_bound=0.9,
                    )
                )
                chain_steps.append(Permute(p_dense))
            if full_spectral_flow:
                chain_steps.append(Invert(RowRealFFT2D(n_assets=n_assets, horizon=horizon)))
            chain_steps.append(self.whitener)

        self.bijector = Chain(chain_steps)

        if base_dist == "student_t":
            # Per-eigenmode heavy-tail degrees of freedom `df_m > 2.1` (length N)
            raw_df = math.log(math.exp(max(init_df - 2.1, 0.5)) - 1.0)
            self.raw_df = nn.Parameter(torch.full((n_assets,), raw_df, dtype=torch.float32))
        else:
            self.register_parameter("raw_df", None)

    @property
    def df(self) -> torch.Tensor:
        assert self.raw_df is not None
        return 2.1 + F.softplus(self.raw_df)

    @torch.no_grad()
    def fit_asset_basis(
        self,
        y_train: np.ndarray | torch.Tensor,
        scale_train: np.ndarray | torch.Tensor,
        shrinkage: float = 0.05,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Fits the orthonormal cross-asset correlation eigenbasis `(Q, Lambda)` strictly on training data.

        Args:
            y_train: `(M_train, N, H)` future return windows in the training fold.
            scale_train: `(M_train, N, 1)` causal realized vol anchors in the training fold.
            shrinkage: Ledoit-style shrinkage toward identity (`0.05`) for OOS eigenvalue stability.
        """
        y_t = torch.as_tensor(y_train, dtype=torch.float64)
        s_t = torch.as_tensor(scale_train, dtype=torch.float64).clamp(min=1e-6)
        # Use step-1 standardized returns `(M_train, N)` so overlapping H-step windows aren't double-counted
        u1 = (y_t[:, :, 0] / s_t[:, :, 0]).clamp(-8.0, 8.0)
        u1 = u1 - u1.mean(dim=0, keepdim=True)
        std = u1.std(dim=0, keepdim=True).clamp(min=1e-6)
        u_norm = u1 / std
        corr = (u_norm.T @ u_norm) / max(u_norm.shape[0] - 1, 1)
        eye = torch.eye(self.n_assets, dtype=torch.float64)
        corr_reg = (1.0 - shrinkage) * corr + shrinkage * eye

        evals, evecs = torch.linalg.eigh(corr_reg)
        order = torch.argsort(evals, descending=True)
        evals = evals[order].clamp(min=1e-3)
        evecs = evecs[:, order]
        # Deterministic sign convention: anchor asset (index 0, BTC) loading non-negative
        signs = torch.where(evecs[0, :] >= 0.0, 1.0, -1.0)
        evecs = evecs * signs.unsqueeze(0)

        self.whitener.set_basis(evecs, evals)
        return self.whitener.eigvecs.clone(), self.whitener.eigvals.clone()

    def _base_log_prob(self, z_flat: torch.Tensor) -> torch.Tensor:
        if self.base_dist_type == "normal":
            return -0.5 * (z_flat.pow(2) + math.log(2.0 * math.pi)).sum(dim=-1)
        lead = z_flat.shape[:-1]
        z = z_flat.reshape(*lead, self.n_assets, self.horizon)
        df = self.df.to(dtype=z.dtype, device=z.device).unsqueeze(-1)  # (N, 1)
        dist = torch.distributions.StudentT(df=df)
        std_scale = torch.sqrt(df / (df - 2.0))
        lp = dist.log_prob(z * std_scale) + torch.log(std_scale)
        return lp.reshape(*lead, self.total_dim).sum(dim=-1)

    def _base_sample(
        self, sample_shape: Tuple[int, ...], device: torch.device, dtype: torch.dtype
    ) -> torch.Tensor:
        if self.base_dist_type == "normal":
            return torch.randn((*sample_shape, self.total_dim), device=device, dtype=dtype)
        df = self.df.detach().to(device=device, dtype=dtype).view(
            *([1] * len(sample_shape)), self.n_assets, 1
        ).expand(*sample_shape, self.n_assets, self.horizon)
        dist = torch.distributions.StudentT(df=df)
        std_scale = torch.sqrt(df / (df - 2.0))
        z = dist.sample().to(device=device, dtype=dtype) / std_scale
        return z.reshape(*sample_shape, self.total_dim)

    def log_prob(
        self, y_future: torch.Tensor, x_past: torch.Tensor, scale_anchor: torch.Tensor
    ) -> torch.Tensor:
        """Exact joint log-density `log p(Y_{t+1:t+H} | X_{<=t})` in nats over `R^{N x H}`."""
        context, cond_mu, cond_sigma = self.encoder(x_past, scale_anchor)
        u = ((y_future - cond_mu) / cond_sigma).reshape(y_future.shape[0], self.total_dim)
        z, ldj = self.bijector.inverse(u, context=context)
        log_scale = torch.log(cond_sigma).reshape(y_future.shape[0], self.total_dim).sum(dim=-1)
        return self._base_log_prob(z) + ldj - log_scale

    @torch.no_grad()
    def sample_trajectories(
        self, x_past: torch.Tensor, scale_anchor: torch.Tensor, num_samples: int = 512
    ) -> torch.Tensor:
        """Samples joint `(B, num_samples, N, H)` future log-return paths."""
        context, cond_mu, cond_sigma = self.encoder(x_past, scale_anchor)
        bsz = context.shape[0]
        z_flat = self._base_sample((bsz, num_samples), device=context.device, dtype=context.dtype)
        ctx_exp = context.unsqueeze(1).expand(bsz, num_samples, context.shape[-1])
        u_flat, _ = self.bijector.forward(z_flat, context=ctx_exp)
        u = u_flat.reshape(bsz, num_samples, self.n_assets, self.horizon)
        return cond_mu.unsqueeze(1) + cond_sigma.unsqueeze(1) * u
