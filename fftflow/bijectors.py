"""Core invertible bijectors for FFTFlow in PyTorch.

Rewrites and fixes the original TensorFlow Probability implementation:
1. Exact orthogonal RealFFT bijector (`norm="ortho"` with sqrt(2) real/imag scaling)
   so log|det J| = 0 identically without arbitrary placeholder constants.
2. Explicit sequential `Chain` ordering (`forward` runs b_0 -> b_1 -> ... -> b_k)
   and proper `Invert(Permute(perm1))` so coupling layers operate genuinely on
   paired real/imaginary Fourier modes.
3. Optional conditioning context `c` in `RealNVP` so the same architecture supports
   both unconditional physics sampling and conditional time-series forecasting.
"""

from __future__ import annotations

import math
from typing import Iterable, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn


class Bijector(nn.Module):
    """Base class for invertible transformations with tractable log-det Jacobians."""

    def forward(
        self, x: torch.Tensor, context: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        raise NotImplementedError

    def inverse(
        self, y: torch.Tensor, context: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        raise NotImplementedError


class Invert(Bijector):
    """Swaps forward and inverse passes of a wrapped Bijector."""

    def __init__(self, bijector: Bijector) -> None:
        super().__init__()
        self.bijector = bijector

    def forward(
        self, x: torch.Tensor, context: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        return self.bijector.inverse(x, context=context)

    def inverse(
        self, y: torch.Tensor, context: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        return self.bijector.forward(y, context=context)


class Chain(Bijector):
    """Applies a sequence of bijectors in intuitive left-to-right order.

    `forward(x)` computes `b_{n-1}(... b_1(b_0(x)))`.
    `inverse(y)` computes `b_0^{-1}(b_1^{-1}(... b_{n-1}^{-1}(y)))`.
    """

    def __init__(self, bijectors: Iterable[Bijector]) -> None:
        super().__init__()
        self.bijectors = nn.ModuleList(list(bijectors))

    def forward(
        self, x: torch.Tensor, context: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        total_ldj = torch.zeros(x.shape[:-1], dtype=x.dtype, device=x.device)
        h = x
        for bij in self.bijectors:
            h, ldj = bij.forward(h, context=context)
            total_ldj = total_ldj + ldj
        return h, total_ldj

    def inverse(
        self, y: torch.Tensor, context: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        total_ldj = torch.zeros(y.shape[:-1], dtype=y.dtype, device=y.device)
        h = y
        for bij in reversed(self.bijectors):
            h, ldj = bij.inverse(h, context=context)
            total_ldj = total_ldj + ldj
        return h, total_ldj


class Permute(Bijector):
    """Volume-preserving coordinate permutation along the last dimension."""

    perm: torch.Tensor
    inv_perm: torch.Tensor

    def __init__(self, permutation: Sequence[int]) -> None:
        super().__init__()
        perm = torch.tensor(list(permutation), dtype=torch.long)
        inv_perm = torch.argsort(perm)
        self.register_buffer("perm", perm)
        self.register_buffer("inv_perm", inv_perm)

    def forward(
        self, x: torch.Tensor, context: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        ldj = torch.zeros(x.shape[:-1], dtype=x.dtype, device=x.device)
        return x[..., self.perm], ldj

    def inverse(
        self, y: torch.Tensor, context: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        ldj = torch.zeros(y.shape[:-1], dtype=y.dtype, device=y.device)
        return y[..., self.inv_perm], ldj


class RealFFT(Bijector):
    """Exact orthogonal Real Fast Fourier Transform bijector on R^N (N even).

    Maps a real signal `x` of even length `N` into a real spectral vector:
        `[DC, sqrt(2)*Re(X[1:N/2]), sqrt(2)*Im(X[1:N/2]), Nyquist]`
    using `norm="ortho"`. By Parseval's theorem, `||y||_2 == ||x||_2`, making
    this map strictly orthogonal (`det J = +-1`, `log|det J| = 0` everywhere).
    """

    def __init__(self, dim: int) -> None:
        super().__init__()
        if dim < 2 or dim % 2 != 0:
            raise ValueError(f"RealFFT requires an even dimension >= 2, got {dim}.")
        self.dim = dim
        self._sqrt2 = math.sqrt(2.0)

    def forward(
        self, x: torch.Tensor, context: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        spec = torch.fft.rfft(x, n=self.dim, dim=-1, norm="ortho")
        dc = spec[..., :1].real
        nyq = spec[..., -1:].real
        mid = spec[..., 1:-1]
        re = mid.real * self._sqrt2
        im = mid.imag * self._sqrt2
        y = torch.cat([dc, re, im, nyq], dim=-1)
        ldj = torch.zeros(x.shape[:-1], dtype=x.dtype, device=x.device)
        return y, ldj

    def inverse(
        self, y: torch.Tensor, context: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        half_mid = self.dim // 2 - 1
        dc, re, im, nyq = torch.split(y, [1, half_mid, half_mid, 1], dim=-1)
        mid = torch.complex(re / self._sqrt2, im / self._sqrt2)
        zero = torch.zeros_like(dc)
        spec = torch.cat(
            [torch.complex(dc, zero), mid, torch.complex(nyq, zero)], dim=-1
        )
        x = torch.fft.irfft(spec, n=self.dim, dim=-1, norm="ortho")
        ldj = torch.zeros(y.shape[:-1], dtype=y.dtype, device=y.device)
        return x, ldj


class CouplingMLP(nn.Module):
    """Scale-and-shift network used inside RealNVP coupling layers.

    Initializes output heads (`s` and `t`) to zero so the flow starts as an
    exact identity transformation, ensuring stable early training.
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        hidden_dims: Sequence[int] = (256, 256),
        context_dim: int = 0,
        dropout: float = 0.0,
        scale_bound: float = 1.5,
    ) -> None:
        super().__init__()
        self.scale_bound = scale_bound
        total_in = in_features + context_dim

        layers: List[nn.Module] = []
        prev = total_in
        for h in hidden_dims:
            layers.append(nn.Linear(prev, h))
            layers.append(nn.LayerNorm(h))
            layers.append(nn.SiLU())
            if dropout > 0.0:
                layers.append(nn.Dropout(dropout))
            prev = h
        self.trunk = nn.Sequential(*layers)

        self.s_head = nn.Linear(prev, out_features)
        self.t_head = nn.Linear(prev, out_features)
        nn.init.zeros_(self.s_head.weight)
        nn.init.zeros_(self.s_head.bias)
        nn.init.zeros_(self.t_head.weight)
        nn.init.zeros_(self.t_head.bias)

    def forward(
        self, x_cond: torch.Tensor, context: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        if context is not None:
            if context.shape[:-1] != x_cond.shape[:-1]:
                context = context.expand(*x_cond.shape[:-1], context.shape[-1])
            inp = torch.cat([x_cond, context], dim=-1)
        else:
            inp = x_cond
        h = self.trunk(inp)
        s = self.scale_bound * torch.tanh(self.s_head(h))
        t = self.t_head(h)
        return s, t


class RealNVP(Bijector):
    """Affine coupling layer (`y_b = x_b * exp(s(x_a, c)) + t(x_a, c)`)."""

    def __init__(
        self,
        dim: int,
        split: Optional[Tuple[int, int]] = None,
        hidden_dims: Sequence[int] = (256, 256),
        context_dim: int = 0,
        dropout: float = 0.0,
        scale_bound: float = 1.5,
    ) -> None:
        super().__init__()
        if split is None:
            d_a = dim // 2
            split = (d_a, dim - d_a)
        if sum(split) != dim:
            raise ValueError(f"Split {split} does not sum to dim={dim}.")
        self.split = split
        self.net = CouplingMLP(
            in_features=split[0],
            out_features=split[1],
            hidden_dims=hidden_dims,
            context_dim=context_dim,
            dropout=dropout,
            scale_bound=scale_bound,
        )

    def forward(
        self, x: torch.Tensor, context: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        x_a, x_b = torch.split(x, self.split, dim=-1)
        s, t = self.net(x_a, context=context)
        y_b = x_b * torch.exp(s) + t
        ldj = s.sum(dim=-1)
        return torch.cat([x_a, y_b], dim=-1), ldj

    def inverse(
        self, y: torch.Tensor, context: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        y_a, y_b = torch.split(y, self.split, dim=-1)
        s, t = self.net(y_a, context=context)
        x_b = (y_b - t) * torch.exp(-s)
        ldj = -s.sum(dim=-1)
        return torch.cat([y_a, x_b], dim=-1), ldj


def build_spectral_permutations(dim: int) -> Tuple[List[int], List[int]]:
    """Builds the mode-pairing and half-swapping permutations from FFTFlow.

    After `RealFFT`, indices are `[DC(0), Re(1..N/2-1), Im(N/2..N-2), Nyq(N-1)]`.
    - `perm1` pairs `[i, N/2 + i]` for even `i` in the first half and odd `i` in
      the second half, so RealNVP splits even frequency modes vs odd frequency modes
      while keeping real and imaginary parts of each frequency grouped together.
    - `perm2` swaps the first and second halves between coupling layers.
    """
    if dim % 4 != 0:
        # General fallback when dim is even but not divisible by 4
        half = dim // 2
        perm1: List[int] = []
        even_pairs: List[int] = []
        odd_pairs: List[int] = []
        for i in range(half):
            target = even_pairs if (i % 2 == 0) else odd_pairs
            target.extend([i, half + i])
        perm1 = even_pairs + odd_pairs
        perm2 = list(range(half, dim)) + list(range(0, half))
        return perm1, perm2

    half = dim // 2
    perm1 = []
    for i in range(0, half, 2):
        perm1.extend([i, half + i])
    for i in range(1, half, 2):
        perm1.extend([i, half + i])
    perm2 = list(range(half, dim)) + list(range(0, half))
    return perm1, perm2
