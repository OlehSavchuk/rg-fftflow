"""PyTorch rewrite of the original FFTFlow double-well lattice physics sampler.

Minimizes Reverse-KL divergence against the 1D Euclidean anharmonic double-well
action on a periodic lattice of size N=144, using curriculum annealing on `f`.
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import torch

from fftflow import FFTFlow


def double_well_energy(
    y: torch.Tensor, f: float, lam: float = 1.0, a: float = 0.1, m: float = 0.5
) -> torch.Tensor:
    kinetic = (m / (2.0 * a)) * (y - torch.roll(y, shifts=-1, dims=-1)).pow(2).sum(dim=-1)
    potential = lam * (y.pow(2) - f**2).pow(2).sum(dim=-1)
    return kinetic + a * potential


def select_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def train_physics(
    dim: int = 144,
    num_layers: int = 16,
    steps_per_phase: int = 500,
    batch_size: int = 1024,
    lr: float = 1e-4,
    save_path: Path | None = None,
) -> FFTFlow:
    if save_path is None:
        save_path = Path(__file__).resolve().parent / "checkpoints" / "physics_fftflow.pt"
    device = select_device()
    model = FFTFlow(
        dim=dim,
        num_layers=num_layers,
        hidden_dims=(256, 256),
        base_dist="normal",
    ).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    f_schedule = [math.sqrt(v) for v in (1.2, 1.4, 1.6, 2.0)]
    for phase_idx, f_val in enumerate(f_schedule, start=1):
        for step in range(1, steps_per_phase + 1):
            optimizer.zero_grad()
            xs, log_px = model.sample_with_log_prob(batch_size, device=device)
            energy = double_well_energy(xs, f=f_val)
            free_energy = log_px + energy
            # Reparameterized Reverse-KL gradient with variance-stabilized scaling
            scale = free_energy.mean().detach().abs().clamp(min=1.0)
            loss = (free_energy / scale).mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()

            if step % 100 == 0 or step == 1:
                print(
                    f"[Phase {phase_idx}/{len(f_schedule)} | f^2={f_val**2:.1f}] "
                    f"step {step:4d}/{steps_per_phase} | J={free_energy.mean().item():.3f}"
                )

    save_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model_state": model.state_dict(), "dim": dim}, save_path)
    print(f"Saved physics checkpoint to {save_path}")
    return model


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train PyTorch FFTFlow on 1D double-well lattice.")
    parser.add_argument("--steps-per-phase", type=int, default=500)
    parser.add_argument("--batch-size", type=int, default=1024)
    args = parser.parse_args()
    train_physics(steps_per_phase=args.steps_per_phase, batch_size=args.batch_size)
