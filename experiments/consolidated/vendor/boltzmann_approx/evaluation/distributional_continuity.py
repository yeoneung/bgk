from __future__ import annotations

import math
from typing import Any

import torch


def canonical_fourier_modes(dim: int) -> torch.Tensor:
    """Low-frequency torus modes used by the pre-R43 continuity diagnostic."""
    if dim < 1:
        raise ValueError("dim must be positive")
    modes: list[list[int]] = []
    for axis in range(dim):
        first = [0] * dim
        first[axis] = 1
        modes.append(first)
        second = [0] * dim
        second[axis] = 2
        modes.append(second)
    if dim >= 2:
        diagonal = [0] * dim
        diagonal[0] = 1
        diagonal[1] = 1
        modes.append(diagonal)
        anti_diagonal = [0] * dim
        anti_diagonal[0] = 1
        anti_diagonal[1] = -1
        modes.append(anti_diagonal)
    return torch.tensor(modes, dtype=torch.float64)


def fourier_density_and_flux(
    positions: torch.Tensor,
    velocities: torch.Tensor,
    modes: torch.Tensor,
    *,
    period: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Estimate Fourier density and velocity flux from empirical particles.

    Inputs may have arbitrary leading sample axes and must end in ``dim``. All
    leading axes are flattened into one empirical distribution. The density has
    shape ``[mode]`` and the flux has shape ``[mode, dim]``.
    """
    if period <= 0.0:
        raise ValueError("period must be positive")
    if positions.shape != velocities.shape:
        raise ValueError("positions and velocities must have matching shapes")
    if positions.ndim < 2:
        raise ValueError("positions must contain a sample and coordinate axis")
    dim = positions.shape[-1]
    modes = torch.as_tensor(modes, device=positions.device, dtype=positions.dtype)
    if modes.ndim != 2 or modes.shape[1] != dim:
        raise ValueError("modes must have shape [mode, dim]")
    x = positions.reshape(-1, dim)
    v = velocities.reshape(-1, dim)
    wavevectors = 2.0 * math.pi * modes / float(period)
    phase = x @ wavevectors.T
    basis = torch.polar(torch.ones_like(phase), phase)
    density = basis.mean(dim=0)
    flux = (basis.unsqueeze(2) * v.unsqueeze(1)).mean(dim=0)
    return density, flux


def wrapped_gaussian_fourier_multiplier(
    modes: torch.Tensor,
    *,
    epsilon: float,
    period: float,
) -> torch.Tensor:
    """Characteristic multiplier of a wrapped isotropic Gaussian jump."""
    if epsilon <= 0.0:
        raise ValueError("epsilon must be positive")
    if period <= 0.0:
        raise ValueError("period must be positive")
    modes = torch.as_tensor(modes)
    wavevectors = 2.0 * math.pi * modes / float(period)
    return torch.exp(-0.5 * float(epsilon) ** 2 * wavevectors.square().sum(dim=1))


def central_time_derivative(
    values: torch.Tensor,
    times: torch.Tensor,
) -> torch.Tensor:
    """Central derivative at interior times for a possibly nonuniform grid."""
    times = torch.as_tensor(times, device=values.device, dtype=values.real.dtype).reshape(
        -1
    )
    if values.shape[0] != times.numel():
        raise ValueError("values time axis does not match times")
    if times.numel() < 3 or torch.any(times[1:] <= times[:-1]):
        raise ValueError("at least three strictly increasing times are required")
    left_dt = times[1:-1] - times[:-2]
    right_dt = times[2:] - times[1:-1]
    total_dt = left_dt + right_dt
    shape = (-1,) + (1,) * (values.ndim - 1)
    left_weight = (-right_dt / (left_dt * total_dt)).reshape(shape)
    center_weight = ((right_dt - left_dt) / (left_dt * right_dt)).reshape(shape)
    right_weight = (left_dt / (right_dt * total_dt)).reshape(shape)
    return (
        left_weight * values[:-2]
        + center_weight * values[1:-1]
        + right_weight * values[2:]
    )


def fourier_continuity_residual(
    density: torch.Tensor,
    flux: torch.Tensor,
    times: torch.Tensor,
    modes: torch.Tensor,
    *,
    period: float,
    jump_rate: float,
    jump_multiplier: torch.Tensor | None = None,
) -> dict[str, torch.Tensor]:
    """Weak residual for streaming plus a position-jump collision operator.

    The returned arrays are evaluated at interior physical times. ``density`` has
    shape ``[time, mode]`` and ``flux`` has shape ``[time, mode, dim]``.
    """
    if density.ndim != 2 or flux.ndim != 3:
        raise ValueError("density/flux must have shapes [time,mode] and [time,mode,dim]")
    if density.shape[:2] != flux.shape[:2]:
        raise ValueError("density and flux time/mode axes must match")
    modes = torch.as_tensor(modes, device=flux.device, dtype=flux.real.dtype)
    if modes.shape != flux.shape[1:]:
        raise ValueError("modes must match flux mode/dimension axes")
    if jump_multiplier is None:
        jump_multiplier = torch.ones(density.shape[1], device=density.device)
    jump_multiplier = torch.as_tensor(
        jump_multiplier,
        device=density.device,
        dtype=density.real.dtype,
    ).reshape(-1)
    if jump_multiplier.numel() != density.shape[1]:
        raise ValueError("jump_multiplier must contain one value per mode")
    wavevectors = 2.0 * math.pi * modes / float(period)
    density_dt = central_time_derivative(density, times)
    streaming = 1j * (flux[1:-1] * wavevectors.unsqueeze(0)).sum(dim=2)
    jump = float(jump_rate) * (jump_multiplier - 1.0).unsqueeze(0) * density[1:-1]
    residual = density_dt - streaming - jump
    scale = density_dt.abs() + streaming.abs() + jump.abs()
    normalized = residual.abs() / scale.clamp_min(1e-8)
    return {
        "density_dt": density_dt,
        "streaming": streaming,
        "jump": jump,
        "residual": residual,
        "absolute": residual.abs(),
        "normalized": normalized,
        "times": torch.as_tensor(times)[1:-1],
    }


def complex_summary(values: torch.Tensor) -> dict[str, Any]:
    """Summarize a complex residual by its finite magnitudes."""
    magnitude = values.abs().reshape(-1).float()
    magnitude = magnitude[torch.isfinite(magnitude)]
    if magnitude.numel() == 0:
        return {
            "count": 0,
            "mean": math.nan,
            "rms": math.nan,
            "median": math.nan,
            "p90": math.nan,
            "p95": math.nan,
            "max": math.nan,
        }
    quantiles = torch.quantile(magnitude, torch.tensor([0.5, 0.9, 0.95]))
    return {
        "count": int(magnitude.numel()),
        "mean": float(magnitude.mean()),
        "rms": float(magnitude.square().mean().sqrt()),
        "median": float(quantiles[0]),
        "p90": float(quantiles[1]),
        "p95": float(quantiles[2]),
        "max": float(magnitude.max()),
    }

