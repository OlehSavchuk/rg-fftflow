"""Wilsonian IR-UV Multi-Scale Conditional Spectral Flow (RG-FFTFlow).

Separates Fourier modes of a long future horizon `H` into:
  - Infrared (IR) low-frequency modes (`k <= K_ir`): macro drift, session seasonality,
    and multi-hour trends, modeled with expressive Conditional RealNVP layers.
  - Ultraviolet (UV) high-frequency modes (`k > K_ir`): microstructure fluctuations
    whose spectral amplitude & skew cascade from IR mode energy (`u_ir^2`) and
    historical market context `c_t`, followed by lightweight UV coupling.
"""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .bijectors import Bijector, Chain, Invert, Permute, RealFFT, RealNVP


def build_frequency_sorted_permutation(dim: int) -> List[int]:
    """Maps `RealFFT` layout `[DC, Re(1..M-1), Im(1..M-1), Nyq]` to ascending frequency order.

    Output order: `[DC(0), Re(1), Im(1), Re(2), Im(2), ..., Re(M-1), Im(M-1), Nyq(M)]`
    so slicing `[:d_ir]` cleanly extracts the lowest Fourier modes.
    """
    if dim % 2 != 0:
        raise ValueError(f"Expected even dim, got {dim}.")
    half_mid = dim // 2 - 1
    order = [0]
    for k in range(half_mid):
        order.append(1 + k)             # Re(k+1)
        order.append(1 + half_mid + k)  # Im(k+1)
    order.append(dim - 1)               # Nyquist
    return order


class CrossScaleCascade(Bijector):
    """Triangular IR -> UV cross-scale spectral coupling bijector.

    Transforms UV modes conditioned on `[context, u_ir, u_ir^2]`, directly coupling
    low-frequency trend/energy to high-frequency volatility cascades while keeping
    `u_ir` unchanged (`log|det J| = sum(s_uv)` is exact in one pass).
    """

    def __init__(
        self,
        d_ir: int,
        d_uv: int,
        context_dim: int,
        hidden_dim: int = 96,
        dropout: float = 0.1,
        scale_bound: float = 1.5,
    ) -> None:
        super().__init__()
        self.d_ir = d_ir
        self.d_uv = d_uv
        self.scale_bound = scale_bound

        in_dim = context_dim + 2 * d_ir
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
        )
        self.s_head = nn.Linear(hidden_dim, d_uv)
        self.t_head = nn.Linear(hidden_dim, d_uv)
        nn.init.zeros_(self.s_head.weight)
        nn.init.zeros_(self.s_head.bias)
        nn.init.zeros_(self.t_head.weight)
        nn.init.zeros_(self.t_head.bias)

    def _params(
        self, u_ir: torch.Tensor, context: Optional[torch.Tensor]
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        ir_energy = u_ir.pow(2)
        parts = [u_ir, ir_energy]
        if context is not None:
            if context.shape[:-1] != u_ir.shape[:-1]:
                context = context.expand(*u_ir.shape[:-1], context.shape[-1])
            parts.append(context)
        h = self.net(torch.cat(parts, dim=-1))
        s = self.scale_bound * torch.tanh(self.s_head(h))
        t = self.t_head(h)
        return s, t

    def forward(
        self, x: torch.Tensor, context: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        x_ir, x_uv = torch.split(x, [self.d_ir, self.d_uv], dim=-1)
        s, t = self._params(x_ir, context)
        y_uv = x_uv * torch.exp(s) + t
        ldj = s.sum(dim=-1)
        return torch.cat([x_ir, y_uv], dim=-1), ldj

    def inverse(
        self, y: torch.Tensor, context: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        y_ir, y_uv = torch.split(y, [self.d_ir, self.d_uv], dim=-1)
        s, t = self._params(y_ir, context)
        x_uv = (y_uv - t) * torch.exp(-s)
        ldj = -s.sum(dim=-1)
        return torch.cat([y_ir, x_uv], dim=-1), ldj


class SubspaceFlow(Bijector):
    """Applies a bijector strictly to either the IR (`[:d_ir]`) or UV (`[d_ir:]`) slice."""

    def __init__(
        self,
        d_ir: int,
        d_uv: int,
        sub_bijector: Bijector,
        target: str = "ir",
        condition_on_ir: bool = False,
    ) -> None:
        super().__init__()
        self.d_ir = d_ir
        self.d_uv = d_uv
        self.sub_bijector = sub_bijector
        self.target = target
        self.condition_on_ir = condition_on_ir

    def _aug_context(
        self, ir_part: torch.Tensor, context: Optional[torch.Tensor]
    ) -> Optional[torch.Tensor]:
        if not self.condition_on_ir:
            return context
        if context is None:
            return ir_part
        if context.shape[:-1] != ir_part.shape[:-1]:
            context = context.expand(*ir_part.shape[:-1], context.shape[-1])
        return torch.cat([context, ir_part], dim=-1)

    def forward(
        self, x: torch.Tensor, context: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        x_ir, x_uv = torch.split(x, [self.d_ir, self.d_uv], dim=-1)
        if self.target == "ir":
            y_ir, ldj = self.sub_bijector.forward(x_ir, context=context)
            return torch.cat([y_ir, x_uv], dim=-1), ldj
        aug_ctx = self._aug_context(x_ir, context)
        y_uv, ldj = self.sub_bijector.forward(x_uv, context=aug_ctx)
        return torch.cat([x_ir, y_uv], dim=-1), ldj

    def inverse(
        self, y: torch.Tensor, context: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        y_ir, y_uv = torch.split(y, [self.d_ir, self.d_uv], dim=-1)
        if self.target == "ir":
            x_ir, ldj = self.sub_bijector.inverse(y_ir, context=context)
            return torch.cat([x_ir, y_uv], dim=-1), ldj
        aug_ctx = self._aug_context(y_ir, context)
        x_uv, ldj = self.sub_bijector.inverse(y_uv, context=aug_ctx)
        return torch.cat([y_ir, x_uv], dim=-1), ldj


class DiurnalSpectralEncoder(nn.Module):
    """Causal multi-scale temporal + IR-filtered spectral encoder for 24h lookbacks."""

    def __init__(
        self,
        lookback: int = 288,
        in_channels: int = 7,
        context_dim: int = 96,
        horizon: int = 96,
        k_hist_modes: int = 24,
        dropout: float = 0.12,
        use_fft: bool = True,
    ) -> None:
        super().__init__()
        self.lookback = lookback
        self.horizon = horizon
        self.use_fft = use_fft
        self.fft = RealFFT(lookback) if use_fft else None
        k_hist = min(k_hist_modes, lookback // 2 - 1)
        self.n_sub = 2 * k_hist + 1
        freq_order = build_frequency_sorted_permutation(lookback)
        self.register_buffer("hist_ir_idx", torch.tensor(freq_order[: self.n_sub], dtype=torch.long))
        self.register_buffer(
            "time_sub_idx",
            torch.linspace(0, lookback - 1, steps=self.n_sub).long(),
        )
        ir_feat_dim = self.n_sub * 3  # IR modes (or subsampled time points) of ch 0, 1, 3

        self.temporal_conv = nn.Sequential(
            nn.Conv1d(in_channels, 48, kernel_size=5, padding=2),
            nn.SiLU(),
            nn.Conv1d(48, 48, kernel_size=5, dilation=3, padding=6),
            nn.SiLU(),
            nn.Conv1d(48, 48, kernel_size=5, dilation=9, padding=18),
            nn.SiLU(),
        )
        self.gru = nn.GRU(input_size=48, hidden_size=64, num_layers=1, batch_first=True)

        self.spec_proj = nn.Sequential(
            nn.Linear(ir_feat_dim, 96),
            nn.LayerNorm(96),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(96, 64),
            nn.SiLU(),
        )

        self.recent_lags = min(8, lookback)
        fusion_in = 64 + 64 + self.recent_lags * in_channels
        self.fusion = nn.Sequential(
            nn.Linear(fusion_in, 128),
            nn.LayerNorm(128),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(128, context_dim),
            nn.LayerNorm(context_dim),
            nn.SiLU(),
        )

        self.drift_head = nn.Linear(context_dim, horizon)
        self.log_vol_head = nn.Linear(context_dim, horizon)
        nn.init.zeros_(self.drift_head.weight)
        nn.init.zeros_(self.drift_head.bias)
        nn.init.zeros_(self.log_vol_head.weight)
        nn.init.zeros_(self.log_vol_head.bias)

    def forward(
        self, x_past: torch.Tensor, scale_anchor: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        conv_out = self.temporal_conv(x_past.transpose(1, 2))[:, :, : self.lookback].transpose(1, 2)
        _, h_last = self.gru(conv_out)
        h_temp = h_last.squeeze(0)

        # Low-pass IR Fourier features (or matched-dim time-domain subsampling when use_fft=False)
        if self.fft is not None:
            f0 = self.fft.forward(x_past[:, :, 0])[0][..., self.hist_ir_idx]
            f1 = self.fft.forward(x_past[:, :, 1])[0][..., self.hist_ir_idx]
            f3 = self.fft.forward(x_past[:, :, 3])[0][..., self.hist_ir_idx]
        else:
            f0 = x_past[:, :, 0][..., self.time_sub_idx]
            f1 = x_past[:, :, 1][..., self.time_sub_idx]
            f3 = x_past[:, :, 3][..., self.time_sub_idx]
        h_spec = self.spec_proj(torch.cat([f0, f1, f3], dim=-1))

        h_rec = x_past[:, -self.recent_lags :, :].reshape(x_past.shape[0], -1)
        context = self.fusion(torch.cat([h_temp, h_spec, h_rec], dim=-1))

        vol_mult = torch.exp(1.2 * torch.tanh(self.log_vol_head(context)))
        cond_sigma = scale_anchor * vol_mult + 1e-6
        cond_mu = scale_anchor * 0.8 * torch.tanh(self.drift_head(context))
        return context, cond_mu, cond_sigma


class RGFFTFlow(nn.Module):
    """Renormalization-Group (IR-UV) Conditional Heteroskedastic Student-t FFT-Flow."""

    def __init__(
        self,
        lookback: int = 288,
        horizon: int = 96,
        in_channels: int = 7,
        context_dim: int = 96,
        ir_modes: int = 12,
        ir_layers: int = 6,
        uv_layers: int = 2,
        time_layers: int = 0,
        dropout: float = 0.12,
        base_dist: str = "student_t",
        init_df: float = 4.5,
    ) -> None:
        super().__init__()
        self.lookback = lookback
        self.horizon = horizon
        self.base_dist_type = base_dist

        # DC mode + `ir_modes` lowest complex pairs -> d_ir = 2 * ir_modes + 1
        d_ir = min(2 * ir_modes + 1, horizon - 4)
        d_uv = horizon - d_ir
        self.d_ir = d_ir
        self.d_uv = d_uv

        self.encoder = DiurnalSpectralEncoder(
            lookback=lookback,
            in_channels=in_channels,
            context_dim=context_dim,
            horizon=horizon,
            dropout=dropout,
        )

        freq_order = build_frequency_sorted_permutation(horizon)

        # Cyclic shift permutations mix all coordinates cleanly even for odd dimensions
        shift_ir = d_ir // 2
        perm_ir = [(i + shift_ir) % d_ir for i in range(d_ir)]
        shift_uv = d_uv // 2
        perm_uv = [(i + shift_uv) % d_uv for i in range(d_uv)]

        ir_steps: List[Bijector] = []
        for _ in range(ir_layers):
            ir_steps.append(
                RealNVP(
                    dim=d_ir,
                    hidden_dims=(96, 96),
                    context_dim=context_dim,
                    dropout=dropout,
                    scale_bound=1.2,
                )
            )
            ir_steps.append(Permute(perm_ir))
        ir_chain = Chain(ir_steps)

        uv_steps: List[Bijector] = []
        for _ in range(uv_layers):
            uv_steps.append(
                RealNVP(
                    dim=d_uv,
                    hidden_dims=(64, 64),
                    context_dim=context_dim + d_ir,
                    dropout=dropout,
                    scale_bound=1.0,
                )
            )
            uv_steps.append(Permute(perm_uv))
        uv_chain = Chain(uv_steps)

        # Latent -> Data (`forward`):
        # z -> RealFFT -> FreqSort -> IR Flow -> IR-to-UV Cascade -> UV Flow -> InvFreqSort -> InvRealFFT
        # In Data -> Latent (`inverse` / `log_prob`), RealFFT + FreqSort run FIRST on data `u`,
        # UV modes are decoupled conditioned on exact data IR modes, then IR modes are mapped to `z_ir`!
        chain_steps: List[Bijector] = [
            RealFFT(horizon),
            Permute(freq_order),
            SubspaceFlow(d_ir, d_uv, ir_chain, target="ir", condition_on_ir=False),
            CrossScaleCascade(d_ir, d_uv, context_dim=context_dim, hidden_dim=96, dropout=dropout),
            SubspaceFlow(d_ir, d_uv, uv_chain, target="uv", condition_on_ir=True),
            Invert(Permute(freq_order)),
            Invert(RealFFT(horizon)),
        ]
        if time_layers > 0:
            half_h = horizon // 2
            # Interleave even/odd time indices so adjacent 5m bars directly couple locally
            even_odd_time = list(range(0, horizon, 2)) + list(range(1, horizon, 2))
            swap_halves = list(range(half_h, horizon)) + list(range(0, half_h))
            chain_steps.append(Permute(even_odd_time))
            for _ in range(time_layers):
                chain_steps.append(
                    RealNVP(
                        dim=horizon,
                        hidden_dims=(128, 128),
                        context_dim=context_dim,
                        dropout=dropout,
                        scale_bound=1.2,
                    )
                )
                chain_steps.append(Permute(swap_halves))
            chain_steps.append(Invert(Permute(even_odd_time)))

        self.bijector = Chain(chain_steps)

        if base_dist == "student_t":
            raw_df = math.log(math.exp(max(init_df - 2.1, 0.5)) - 1.0)
            self.raw_df = nn.Parameter(torch.tensor(raw_df, dtype=torch.float32))
        else:
            self.register_parameter("raw_df", None)

    @property
    def df(self) -> torch.Tensor:
        assert self.raw_df is not None
        return 2.1 + F.softplus(self.raw_df)

    def _base_log_prob(self, z: torch.Tensor) -> torch.Tensor:
        if self.base_dist_type == "normal":
            return -0.5 * (z.pow(2) + math.log(2.0 * math.pi)).sum(dim=-1)
        df = self.df
        dist = torch.distributions.StudentT(df=df)
        std_scale = torch.sqrt(df / (df - 2.0))
        return (dist.log_prob(z * std_scale) + torch.log(std_scale)).sum(dim=-1)

    def _base_sample(
        self, sample_shape: Tuple[int, ...], device: torch.device, dtype: torch.dtype
    ) -> torch.Tensor:
        full_shape = (*sample_shape, self.horizon)
        if self.base_dist_type == "normal":
            return torch.randn(full_shape, device=device, dtype=dtype)
        df = self.df.detach()
        dist = torch.distributions.StudentT(df=df)
        std_scale = torch.sqrt(df / (df - 2.0))
        return dist.sample(full_shape).to(device=device, dtype=dtype) / std_scale

    def log_prob(
        self, y_future: torch.Tensor, x_past: torch.Tensor, scale_anchor: torch.Tensor
    ) -> torch.Tensor:
        context, cond_mu, cond_sigma = self.encoder(x_past, scale_anchor)
        u = (y_future - cond_mu) / cond_sigma
        z, ldj = self.bijector.inverse(u, context=context)
        return self._base_log_prob(z) + ldj - torch.log(cond_sigma).sum(dim=-1)

    @torch.no_grad()
    def sample_trajectories(
        self, x_past: torch.Tensor, scale_anchor: torch.Tensor, num_samples: int = 512
    ) -> torch.Tensor:
        context, cond_mu, cond_sigma = self.encoder(x_past, scale_anchor)
        bsz = context.shape[0]
        z = self._base_sample((bsz, num_samples), device=context.device, dtype=context.dtype)
        ctx_exp = context.unsqueeze(1).expand(bsz, num_samples, context.shape[-1])
        u, _ = self.bijector.forward(z, context=ctx_exp)
        return cond_mu.unsqueeze(1) + cond_sigma.unsqueeze(1) * u
