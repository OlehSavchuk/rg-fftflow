"""Literature & econometric baselines for long-horizon probabilistic market forecasting:
1. `FourierFlowICLR2021`: Conditional adaptation of Alaa, Chan & van der Schaar (ICLR 2021)
   using repeated `FFT -> BiGRU Spectral Filter Coupling -> IFFT` blocks & Gaussian base.
2. `ConditionalFlowMatching`: Optimal-Transport Conditional Flow Matching (CFM-TS style)
   continuous ODE generative model integrated via 2nd-order Midpoint solver.
3. `GARCH11StudentT`: Maximum-Likelihood GARCH(1,1) with Student-t innovations.
4. `DenseBaselineFlow`: Wrapper around `DiurnalSpectralEncoder` + dense `FFTFlow`
   (`use_fft=True` for Dense FFT-Flow, `use_fft=False` for Time-Domain RealNVP).
"""

from __future__ import annotations

import math
from typing import Optional, Tuple

import numpy as np
from scipy.optimize import minimize
from scipy.special import gammaln
import torch
import torch.nn as nn
import torch.nn.functional as F

from .bijectors import Bijector, Chain, Invert, Permute, RealFFT, build_spectral_permutations
from .flow import FFTFlow
from .rg_flow import DiurnalSpectralEncoder


class BiGRUSpectralFilter(Bijector):
    """ICLR 2021 Fourier Flows spectral filtering layer (BiGRU across frequency bins)."""

    def __init__(
        self,
        dim: int,
        context_dim: int,
        rnn_hidden: int = 48,
        flip: bool = False,
        scale_bound: float = 1.2,
    ) -> None:
        super().__init__()
        self.dim = dim
        self.half = dim // 2
        self.flip = flip
        self.scale_bound = scale_bound

        # Treat the `half` conditioning frequencies as a sequence of length `half`
        self.in_proj = nn.Linear(1 + context_dim, rnn_hidden)
        self.bigru = nn.GRU(
            input_size=rnn_hidden,
            hidden_size=rnn_hidden,
            num_layers=1,
            batch_first=True,
            bidirectional=True,
        )
        self.s_head = nn.Linear(2 * rnn_hidden, 1)
        self.t_head = nn.Linear(2 * rnn_hidden, 1)
        nn.init.zeros_(self.s_head.weight)
        nn.init.zeros_(self.s_head.bias)
        nn.init.zeros_(self.t_head.weight)
        nn.init.zeros_(self.t_head.bias)

    def _filter_params(
        self, x_cond: torch.Tensor, context: Optional[torch.Tensor]
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        orig_lead = x_cond.shape[:-1]
        seq_len = x_cond.shape[-1]
        flat_x = x_cond.reshape(-1, seq_len, 1)
        if context is not None:
            if context.shape[:-1] != orig_lead:
                context = context.expand(*orig_lead, context.shape[-1])
            flat_c = context.reshape(-1, 1, context.shape[-1]).expand(-1, seq_len, -1)
            inp = torch.cat([flat_x, flat_c], dim=-1)
        else:
            inp = flat_x
        h = F.silu(self.in_proj(inp))
        out, _ = self.bigru(h)
        s = self.scale_bound * torch.tanh(self.s_head(out).squeeze(-1)).reshape(*orig_lead, seq_len)
        t = self.t_head(out).squeeze(-1).reshape(*orig_lead, seq_len)
        return s, t

    def forward(
        self, x: torch.Tensor, context: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        x_a, x_b = torch.split(x, [self.half, self.dim - self.half], dim=-1)
        if self.flip:
            s, t = self._filter_params(x_b, context)
            y_a = x_a * torch.exp(s) + t
            return torch.cat([y_a, x_b], dim=-1), s.sum(dim=-1)
        s, t = self._filter_params(x_a, context)
        y_b = x_b * torch.exp(s) + t
        return torch.cat([x_a, y_b], dim=-1), s.sum(dim=-1)

    def inverse(
        self, y: torch.Tensor, context: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        y_a, y_b = torch.split(y, [self.half, self.dim - self.half], dim=-1)
        if self.flip:
            s, t = self._filter_params(y_b, context)
            x_a = (y_a - t) * torch.exp(-s)
            return torch.cat([x_a, y_b], dim=-1), -s.sum(dim=-1)
        s, t = self._filter_params(y_a, context)
        x_b = (y_b - t) * torch.exp(-s)
        return torch.cat([y_a, x_b], dim=-1), -s.sum(dim=-1)


class FourierFlowICLR2021(nn.Module):
    """Conditional Fourier Flows baseline following Alaa, Chan & van der Schaar (ICLR 2021).

    Key structural characteristics from ICLR 2021:
      - Repeats `FFT -> BiGRU Spectral Filter -> IFFT` inside every flow block.
      - Uses an isotropic Gaussian base distribution without Student-t heavy tails
        or learned heteroskedastic per-step volatility head.
    """

    def __init__(
        self,
        lookback: int = 288,
        horizon: int = 96,
        in_channels: int = 7,
        context_dim: int = 96,
        num_blocks: int = 4,
        rnn_hidden: int = 40,
        dropout: float = 0.12,
    ) -> None:
        super().__init__()
        self.lookback = lookback
        self.horizon = horizon
        self.encoder = DiurnalSpectralEncoder(
            lookback=lookback,
            in_channels=in_channels,
            context_dim=context_dim,
            horizon=horizon,
            dropout=dropout,
            use_fft=True,
        )
        perm1, _ = build_spectral_permutations(horizon)
        blocks = []
        for k in range(num_blocks):
            blocks.extend(
                [
                    RealFFT(horizon),
                    Permute(perm1),
                    BiGRUSpectralFilter(
                        dim=horizon,
                        context_dim=context_dim,
                        rnn_hidden=rnn_hidden,
                        flip=(k % 2 == 1),
                    ),
                    Invert(Permute(perm1)),
                    Invert(RealFFT(horizon)),
                ]
            )
        self.bijector = Chain(blocks)

    def log_prob(
        self, y_future: torch.Tensor, x_past: torch.Tensor, scale_anchor: torch.Tensor
    ) -> torch.Tensor:
        context, _, _ = self.encoder(x_past, scale_anchor)
        u = y_future / (scale_anchor + 1e-6)
        z, ldj = self.bijector.inverse(u, context=context)
        base_lp = -0.5 * (z.pow(2) + math.log(2.0 * math.pi)).sum(dim=-1)
        return base_lp + ldj - self.horizon * torch.log(scale_anchor.squeeze(-1) + 1e-6)

    @torch.no_grad()
    def sample_trajectories(
        self, x_past: torch.Tensor, scale_anchor: torch.Tensor, num_samples: int = 512
    ) -> torch.Tensor:
        context, _, _ = self.encoder(x_past, scale_anchor)
        bsz = context.shape[0]
        z = torch.randn((bsz, num_samples, self.horizon), device=context.device, dtype=context.dtype)
        ctx_exp = context.unsqueeze(1).expand(bsz, num_samples, context.shape[-1])
        u, _ = self.bijector.forward(z, context=ctx_exp)
        return u * (scale_anchor.unsqueeze(1) + 1e-6)


class DenseBaselineFlow(nn.Module):
    """Shared-encoder dense normalizing flow (`use_fft=True` or `use_fft=False`)."""

    def __init__(
        self,
        lookback: int = 288,
        horizon: int = 96,
        in_channels: int = 7,
        context_dim: int = 96,
        num_layers: int = 8,
        hidden_dims: Tuple[int, int] = (160, 160),
        dropout: float = 0.12,
        base_dist: str = "student_t",
        use_fft: bool = False,
    ) -> None:
        super().__init__()
        self.lookback = lookback
        self.horizon = horizon
        self.encoder = DiurnalSpectralEncoder(
            lookback=lookback,
            in_channels=in_channels,
            context_dim=context_dim,
            horizon=horizon,
            dropout=dropout,
            use_fft=use_fft,
        )
        self.flow = FFTFlow(
            dim=horizon,
            num_layers=num_layers,
            hidden_dims=hidden_dims,
            context_dim=context_dim,
            dropout=dropout,
            scale_bound=1.2,
            base_dist=base_dist,
            init_df=4.5,
            use_fft=use_fft,
        )

    def log_prob(
        self, y_future: torch.Tensor, x_past: torch.Tensor, scale_anchor: torch.Tensor
    ) -> torch.Tensor:
        context, cond_mu, cond_sigma = self.encoder(x_past, scale_anchor)
        u = (y_future - cond_mu) / cond_sigma
        return self.flow.log_prob(u, context=context) - torch.log(cond_sigma).sum(dim=-1)

    @torch.no_grad()
    def sample_trajectories(
        self, x_past: torch.Tensor, scale_anchor: torch.Tensor, num_samples: int = 512
    ) -> torch.Tensor:
        context, cond_mu, cond_sigma = self.encoder(x_past, scale_anchor)
        u = self.flow.sample(num_samples=num_samples, context=context)
        return cond_mu.unsqueeze(1) + cond_sigma.unsqueeze(1) * u


class ConditionalFlowMatching(nn.Module):
    """Optimal-Transport Conditional Flow Matching (CFM-TS style ODE generative model)."""

    def __init__(
        self,
        lookback: int = 288,
        horizon: int = 96,
        in_channels: int = 7,
        context_dim: int = 96,
        hidden_dim: int = 256,
        dropout: float = 0.12,
    ) -> None:
        super().__init__()
        self.lookback = lookback
        self.horizon = horizon
        self.encoder = DiurnalSpectralEncoder(
            lookback=lookback,
            in_channels=in_channels,
            context_dim=context_dim,
            horizon=horizon,
            dropout=dropout,
            use_fft=False,
        )
        # Velocity field v_theta(u_t, tau, context)
        self.vel_net = nn.Sequential(
            nn.Linear(horizon + context_dim + 16, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, horizon),
        )

    def _time_embed(self, tau: torch.Tensor) -> torch.Tensor:
        freqs = torch.arange(1, 9, device=tau.device, dtype=tau.dtype) * math.pi
        ang = tau * freqs
        return torch.cat([torch.sin(ang), torch.cos(ang)], dim=-1)

    def cfm_loss(
        self, y_future: torch.Tensor, x_past: torch.Tensor, scale_anchor: torch.Tensor
    ) -> torch.Tensor:
        context, _, _ = self.encoder(x_past, scale_anchor)
        u1 = y_future / (scale_anchor + 1e-6)
        u0 = torch.randn_like(u1)
        tau = torch.rand((u1.shape[0], 1), device=u1.device, dtype=u1.dtype)
        u_tau = (1.0 - tau) * u0 + tau * u1
        target_v = u1 - u0
        t_emb = self._time_embed(tau)
        pred_v = self.vel_net(torch.cat([u_tau, context, t_emb], dim=-1))
        return F.mse_loss(pred_v, target_v)

    @torch.no_grad()
    def sample_trajectories(
        self,
        x_past: torch.Tensor,
        scale_anchor: torch.Tensor,
        num_samples: int = 512,
        n_steps: int = 16,
    ) -> torch.Tensor:
        context, _, _ = self.encoder(x_past, scale_anchor)
        bsz = context.shape[0]
        u = torch.randn((bsz, num_samples, self.horizon), device=context.device, dtype=context.dtype)
        ctx_exp = context.unsqueeze(1).expand(bsz, num_samples, context.shape[-1])
        dt = 1.0 / n_steps

        for step in range(n_steps):
            t_cur = torch.full((bsz, num_samples, 1), step * dt, device=u.device, dtype=u.dtype)
            t_mid = torch.full((bsz, num_samples, 1), (step + 0.5) * dt, device=u.device, dtype=u.dtype)
            v1 = self.vel_net(torch.cat([u, ctx_exp, self._time_embed(t_cur)], dim=-1))
            u_mid = u + 0.5 * dt * v1
            v_mid = self.vel_net(torch.cat([u_mid, ctx_exp, self._time_embed(t_mid)], dim=-1))
            u = u + dt * v_mid

        return u * (scale_anchor.unsqueeze(1) + 1e-6)


class GARCH11StudentT:
    """Econometric GARCH(1,1) with standardized Student-t innovations fit via MLE."""

    def __init__(self) -> None:
        self.mu = 0.0
        self.omega = 1e-7
        self.alpha = 0.08
        self.beta = 0.90
        self.df = 4.5

    def fit(self, train_returns: np.ndarray) -> "GARCH11StudentT":
        # Work in basis-point units (x1e4) for numerical conditioning during L-BFGS
        r = train_returns.astype(np.float64) * 1e4
        var0 = float(np.var(r))

        def nll(params: np.ndarray) -> float:
            mu, log_omega, logit_a, logit_b, raw_df = params
            omega = np.exp(log_omega)
            a = 0.45 / (1.0 + np.exp(-logit_a))
            b = (0.999 - a) / (1.0 + np.exp(-logit_b))
            df = 2.2 + np.exp(raw_df)

            eps = r - mu
            eps2 = eps * eps
            sigma2 = np.empty_like(r)
            sigma2[0] = var0
            for t in range(1, len(r)):
                sigma2[t] = omega + a * eps2[t - 1] + b * sigma2[t - 1]

            # Standardized Student-t (variance = sigma2)
            s_adj = sigma2 * (df - 2.0) / df
            ll = (
                gammaln(0.5 * (df + 1.0))
                - gammaln(0.5 * df)
                - 0.5 * np.log(np.pi * df * s_adj)
                - 0.5 * (df + 1.0) * np.log1p(eps2 / (df * s_adj))
            )
            return float(-np.sum(ll))

        init = np.array([0.0, np.log(var0 * 0.02), -1.2, 2.2, np.log(2.5)])
        res = minimize(nll, init, method="L-BFGS-B", options={"maxiter": 80})
        mu, log_omega, logit_a, logit_b, raw_df = res.x
        a = float(0.45 / (1.0 + np.exp(-logit_a)))
        b = float((0.999 - a) / (1.0 + np.exp(-logit_b)))
        self.mu = float(mu) * 1e-4
        self.omega = float(np.exp(log_omega)) * 1e-8
        self.alpha = a
        self.beta = b
        self.df = float(2.2 + np.exp(raw_df))
        return self

    def evaluate_and_sample(
        self,
        lookback_returns: np.ndarray,  # (N, L) raw returns
        future_returns: np.ndarray,    # (N, H) raw returns
        num_samples: int = 512,
        seed: int = 42,
    ) -> Tuple[float, np.ndarray]:
        """Filters GARCH variance through lookback, then computes exact NLL & MC paths."""
        n, l_len = lookback_returns.shape
        h_len = future_returns.shape[1]

        # Filter through lookback window to obtain causal sigma2_{t+1}
        sigma2 = np.mean(lookback_returns**2, axis=1) + 1e-10
        for j in range(l_len):
            eps2 = (lookback_returns[:, j] - self.mu) ** 2
            sigma2 = self.omega + self.alpha * eps2 + self.beta * sigma2

        # Exact autoregressive joint log-likelihood over future_returns[:, 0..H-1]
        df = self.df
        s2_cur = sigma2.copy()
        total_ll = np.zeros(n, dtype=np.float64)
        const_term = gammaln(0.5 * (df + 1.0)) - gammaln(0.5 * df) - 0.5 * np.log(np.pi * df)
        for k in range(h_len):
            eps = future_returns[:, k] - self.mu
            eps2 = eps * eps
            s_adj = np.maximum(s2_cur * (df - 2.0) / df, 1e-14)
            ll_k = const_term - 0.5 * np.log(s_adj) - 0.5 * (df + 1.0) * np.log1p(eps2 / (df * s_adj))
            total_ll += ll_k
            s2_cur = self.omega + self.alpha * eps2 + self.beta * s2_cur

        # Monte Carlo multi-step simulation with path-dependent GARCH volatility feedback
        rng = np.random.default_rng(seed)
        std_t = rng.standard_t(df=df, size=(n, num_samples, h_len)) * np.sqrt((df - 2.0) / df)
        sim_ret = np.empty((n, num_samples, h_len), dtype=np.float32)
        s2_sim = np.repeat(sigma2[:, None], num_samples, axis=1)
        for k in range(h_len):
            eps_sim = np.sqrt(np.maximum(s2_sim, 1e-14)) * std_t[:, :, k]
            sim_ret[:, :, k] = self.mu + eps_sim
            s2_sim = self.omega + self.alpha * (eps_sim**2) + self.beta * s2_sim

        return float(-np.mean(total_ll)), sim_ret
