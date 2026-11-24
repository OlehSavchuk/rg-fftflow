"""FFTFlow and ConditionalFFTFlow models in PyTorch."""

from __future__ import annotations

import math
from typing import Dict, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .bijectors import (
    Chain,
    Invert,
    Permute,
    RealFFT,
    RealNVP,
    build_spectral_permutations,
)


class FFTFlow(nn.Module):
    """Spectral Normalizing Flow (`RealFFT` + stacked `RealNVP` coupling layers).

    In the data -> latent (`inverse` / `log_prob`) direction:
      1. `RealFFT` transforms the signal `x` into orthonormal Fourier modes.
      2. `Permute(perm1)` groups `[Re_k, Im_k]` pairs and separates even/odd modes.
      3. `num_layers` affine `RealNVP` coupling layers interleaved with half-swaps
         (`Permute(perm2)`) model nonlinear cross-frequency dependencies.
      4. `Invert(Permute(perm1))` and `Invert(RealFFT)` map back to latent coordinates.

    In the latent -> data (`forward` / `sample`) direction, the exact inverse chain
    runs from `z` to `x`.
    """

    def __init__(
        self,
        dim: int = 144,
        num_layers: int = 16,
        hidden_dims: Sequence[int] = (256, 256),
        context_dim: int = 0,
        dropout: float = 0.0,
        scale_bound: float = 1.5,
        base_dist: str = "normal",
        init_df: float = 5.0,
        use_fft: bool = True,
    ) -> None:
        super().__init__()
        if dim < 4 or dim % 2 != 0:
            raise ValueError(f"FFTFlow requires an even dim >= 4, got {dim}.")
        self.dim = dim
        self.context_dim = context_dim
        self.base_dist_type = base_dist
        self.use_fft = use_fft

        perm1, perm2 = build_spectral_permutations(dim)

        # Build latent -> data (`forward`) chain so that `inverse` (data -> latent)
        # applies RealFFT first, then RealNVP in spectral space, then Invert(RealFFT).
        forward_steps = []
        if use_fft:
            forward_steps.append(RealFFT(dim))
        forward_steps.append(Permute(perm1))
        for _ in range(num_layers):
            forward_steps.append(
                RealNVP(
                    dim=dim,
                    hidden_dims=hidden_dims,
                    context_dim=context_dim,
                    dropout=dropout,
                    scale_bound=scale_bound,
                )
            )
            forward_steps.append(Permute(perm2))
        forward_steps.append(Invert(Permute(perm1)))
        if use_fft:
            forward_steps.append(Invert(RealFFT(dim)))

        self.bijector = Chain(forward_steps)

        if base_dist == "student_t":
            # Parameterize degrees of freedom > 2.1 so variance is always finite
            raw_df = math.log(math.exp(max(init_df - 2.1, 0.5)) - 1.0)
            self.raw_df = nn.Parameter(torch.tensor(raw_df, dtype=torch.float32))
        elif base_dist == "normal":
            self.register_parameter("raw_df", None)
        else:
            raise ValueError(f"Unsupported base_dist='{base_dist}'.")

    @property
    def df(self) -> torch.Tensor:
        assert self.raw_df is not None
        return 2.1 + F.softplus(self.raw_df)

    def _base_log_prob(self, z: torch.Tensor) -> torch.Tensor:
        if self.base_dist_type == "normal":
            return -0.5 * (z.pow(2) + math.log(2.0 * math.pi)).sum(dim=-1)
        df = self.df
        dist = torch.distributions.StudentT(df=df)
        # Standardize Student-t to unit variance so scale matches N(0, I)
        std_scale = torch.sqrt(df / (df - 2.0))
        return (dist.log_prob(z * std_scale) + torch.log(std_scale)).sum(dim=-1)

    def _base_sample(
        self, sample_shape: Tuple[int, ...], device: torch.device, dtype: torch.dtype
    ) -> torch.Tensor:
        full_shape = (*sample_shape, self.dim)
        if self.base_dist_type == "normal":
            return torch.randn(full_shape, device=device, dtype=dtype)
        df = self.df.detach()
        dist = torch.distributions.StudentT(df=df)
        std_scale = torch.sqrt(df / (df - 2.0))
        z = dist.sample(full_shape).to(device=device, dtype=dtype) / std_scale
        return z

    def forward_transform(
        self, z: torch.Tensor, context: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        return self.bijector.forward(z, context=context)

    def inverse_transform(
        self, x: torch.Tensor, context: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        return self.bijector.inverse(x, context=context)

    def log_prob(
        self, x: torch.Tensor, context: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        z, ldj = self.bijector.inverse(x, context=context)
        return self._base_log_prob(z) + ldj

    def sample(
        self,
        num_samples: int,
        context: Optional[torch.Tensor] = None,
        device: Optional[torch.device] = None,
        dtype: torch.dtype = torch.float32,
    ) -> torch.Tensor:
        if device is None:
            if context is not None:
                device = context.device
            else:
                param_or_buf = next(iter(self.parameters()), next(iter(self.buffers()), None))
                device = param_or_buf.device if param_or_buf is not None else torch.device("cpu")
        if context is None:
            z = self._base_sample((num_samples,), device=device, dtype=dtype)
            x, _ = self.bijector.forward(z, context=None)
            return x
        # context shape: (B, C) -> sample shape: (B, num_samples, dim)
        batch_size = context.shape[0]
        z = self._base_sample((batch_size, num_samples), device=device, dtype=context.dtype)
        ctx_expanded = context.unsqueeze(1).expand(batch_size, num_samples, context.shape[-1])
        x, _ = self.bijector.forward(z, context=ctx_expanded)
        return x

    def sample_with_log_prob(
        self,
        num_samples: int,
        device: Optional[torch.device] = None,
        dtype: torch.dtype = torch.float32,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Reparameterized sample + exact log_prob for Reverse-KL / physics training."""
        if device is None:
            param_or_buf = next(iter(self.parameters()), next(iter(self.buffers()), None))
            device = param_or_buf.device if param_or_buf is not None else torch.device("cpu")
        if self.base_dist_type != "normal":
            raise ValueError("Reparameterized Reverse-KL requires base_dist='normal'.")
        z = torch.randn((num_samples, self.dim), device=device, dtype=dtype)
        x, ldj = self.bijector.forward(z, context=None)
        log_pz = self._base_log_prob(z)
        log_px = log_pz - ldj
        return x, log_px


class MarketContextEncoder(nn.Module):
    """Encodes causal 5-minute OHLCV history + lookback FFT spectrum into context `c_t`.

    Input tensor `x_past` has shape `(B, L, F)` where channels are:
      0: volatility-standardized 5m log-return
      1: standardized intrabar log high/low range (Parkinson volatility)
      2: signed candle body ratio `(close - open) / (high - low + eps)`
      3: standardized relative log-volume
      4: multi-horizon rolling return / momentum indicator
    """

    def __init__(
        self,
        lookback: int = 144,
        in_channels: int = 5,
        context_dim: int = 96,
        horizon: int = 12,
        dropout: float = 0.1,
        use_fft: bool = True,
    ) -> None:
        super().__init__()
        self.lookback = lookback
        self.horizon = horizon
        self.use_fft = use_fft
        self.fft = RealFFT(lookback) if use_fft else None

        # Temporal convolutional + GRU branch for local microstructure & recent bars
        self.temporal_conv = nn.Sequential(
            nn.Conv1d(in_channels, 48, kernel_size=5, padding=2),
            nn.SiLU(),
            nn.Conv1d(48, 48, kernel_size=5, dilation=2, padding=4),
            nn.SiLU(),
        )
        self.gru = nn.GRU(
            input_size=48,
            hidden_size=64,
            num_layers=1,
            batch_first=True,
        )

        # Causal spectral branch on historical returns & intrabar volatility
        self.spectral_proj = nn.Sequential(
            nn.Linear(lookback * 2, 96),
            nn.LayerNorm(96),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(96, 64),
            nn.SiLU(),
        )

        # Recent raw lags (most recent 8 standardized returns & ranges)
        recent_lags = min(8, lookback) * in_channels
        self.recent_lags = min(8, lookback)

        fusion_in = 64 + 64 + recent_lags
        self.fusion = nn.Sequential(
            nn.Linear(fusion_in, 128),
            nn.LayerNorm(128),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(128, context_dim),
            nn.LayerNorm(context_dim),
            nn.SiLU(),
        )

        # Conditional heteroskedastic drift & log-volatility adjustment heads
        # Initialized to zero so initial distribution has zero drift and vol == realized_vol
        self.drift_head = nn.Linear(context_dim, horizon)
        self.log_vol_head = nn.Linear(context_dim, horizon)
        nn.init.zeros_(self.drift_head.weight)
        nn.init.zeros_(self.drift_head.bias)
        nn.init.zeros_(self.log_vol_head.weight)
        nn.init.zeros_(self.log_vol_head.bias)

    def forward(
        self, x_past: torch.Tensor, realized_vol: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        # x_past: (B, L, F), realized_vol: (B, 1)
        conv_in = x_past.transpose(1, 2)  # (B, F, L)
        conv_out = self.temporal_conv(conv_in)[:, :, : self.lookback].transpose(1, 2)
        _, h_last = self.gru(conv_out)
        h_temporal = h_last.squeeze(0)  # (B, 64)

        # Causal FFT strictly inside x_past window (or raw time-domain when use_fft=False)
        if self.fft is not None:
            ret_feat, _ = self.fft.forward(x_past[:, :, 0])
            rng_feat, _ = self.fft.forward(x_past[:, :, 1])
        else:
            ret_feat = x_past[:, :, 0]
            rng_feat = x_past[:, :, 1]
        h_spec = self.spectral_proj(torch.cat([ret_feat, rng_feat], dim=-1))

        h_recent = x_past[:, -self.recent_lags :, :].reshape(x_past.shape[0], -1)
        context = self.fusion(torch.cat([h_temporal, h_spec, h_recent], dim=-1))

        # Anchor drift and volatility proportionally to current realized 5m volatility
        # so predictions remain scale-calibrated across all BTC price/vol regimes.
        vol_mult = torch.exp(1.2 * torch.tanh(self.log_vol_head(context)))
        cond_sigma = realized_vol * vol_mult + 1e-6
        cond_mu = realized_vol * 0.5 * torch.tanh(self.drift_head(context))
        return context, cond_mu, cond_sigma


class ConditionalFFTFlow(nn.Module):
    """End-to-end Conditional Spectral Normalizing Flow for market price paths.

    Models `p(r_{t+1:t+H} | x_{t-L+1:t})` as an exact invertible composition:
      1. `MarketContextEncoder` summarizes causal 5m OHLCV + lookback FFT features
         into `(context, cond_mu, cond_sigma)`.
      2. Conditional affine standardization `u = (r - cond_mu) / cond_sigma`
         handles GARCH-like volatility clustering with exact Jacobian `-sum(log cond_sigma)`.
      3. Heavy-tailed `FFTFlow` (`Student-t` base + `RealFFT` + `RealNVP`) models
         the standardized spectral return path `p(u | context)`.
    """

    def __init__(
        self,
        lookback: int = 144,
        horizon: int = 12,
        in_channels: int = 5,
        context_dim: int = 96,
        num_flow_layers: int = 8,
        hidden_dims: Sequence[int] = (128, 128),
        dropout: float = 0.1,
        base_dist: str = "student_t",
        use_fft: bool = True,
    ) -> None:
        super().__init__()
        self.lookback = lookback
        self.horizon = horizon
        self.use_fft = use_fft
        self.encoder = MarketContextEncoder(
            lookback=lookback,
            in_channels=in_channels,
            context_dim=context_dim,
            horizon=horizon,
            dropout=dropout,
            use_fft=use_fft,
        )
        self.flow = FFTFlow(
            dim=horizon,
            num_layers=num_flow_layers,
            hidden_dims=hidden_dims,
            context_dim=context_dim,
            dropout=dropout,
            scale_bound=1.2,
            base_dist=base_dist,
            init_df=4.5,
            use_fft=use_fft,
        )

    def log_prob(
        self,
        r_future: torch.Tensor,
        x_past: torch.Tensor,
        realized_vol: torch.Tensor,
    ) -> torch.Tensor:
        context, cond_mu, cond_sigma = self.encoder(x_past, realized_vol)
        u = (r_future - cond_mu) / cond_sigma
        log_pu = self.flow.log_prob(u, context=context)
        return log_pu - torch.log(cond_sigma).sum(dim=-1)

    @torch.no_grad()
    def sample_returns(
        self,
        x_past: torch.Tensor,
        realized_vol: torch.Tensor,
        num_samples: int = 1024,
    ) -> torch.Tensor:
        """Samples `(B, num_samples, H)` future 5-minute log-return paths."""
        context, cond_mu, cond_sigma = self.encoder(x_past, realized_vol)
        u = self.flow.sample(num_samples=num_samples, context=context)
        return cond_mu.unsqueeze(1) + cond_sigma.unsqueeze(1) * u

    @torch.no_grad()
    def predict_prices(
        self,
        current_price: torch.Tensor,
        x_past: torch.Tensor,
        realized_vol: torch.Tensor,
        num_samples: int = 2048,
    ) -> Dict[str, torch.Tensor]:
        """Generates calibrated multi-step BTC price predictions & fan quantiles.

        Args:
            current_price: `(B,)` current close price in USD.
            x_past: `(B, L, F)` causal feature history.
            realized_vol: `(B, 1)` current rolling 5m volatility.
            num_samples: Monte Carlo sample paths drawn from the flow.
        """
        r_samples = self.sample_returns(x_past, realized_vol, num_samples=num_samples)
        cum_log_ret = torch.cumsum(r_samples, dim=-1)  # (B, S, H)
        price_paths = current_price[:, None, None] * torch.exp(cum_log_ret)

        quantiles = torch.tensor(
            [0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95],
            device=price_paths.device,
            dtype=price_paths.dtype,
        )
        q_prices = torch.quantile(price_paths, quantiles, dim=1)  # (7, B, H)
        prob_up = (r_samples.sum(dim=-1) > 0.0).float().mean(dim=1)  # P(P_{t+H} > P_t)
        step1_prob_up = (r_samples[:, :, 0] > 0.0).float().mean(dim=1)

        return {
            "price_paths": price_paths,
            "return_paths": r_samples,
            "mean_price": price_paths.mean(dim=1),
            "median_price": q_prices[3],
            "q05": q_prices[0],
            "q10": q_prices[1],
            "q25": q_prices[2],
            "q75": q_prices[4],
            "q90": q_prices[5],
            "q95": q_prices[6],
            "prob_up_horizon": prob_up,
            "prob_up_next_5m": step1_prob_up,
            "expected_return_horizon": cum_log_ret[:, :, -1].mean(dim=1),
        }
