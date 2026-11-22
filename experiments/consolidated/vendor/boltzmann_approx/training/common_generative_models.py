from __future__ import annotations

import math
import time
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any, cast

import torch
from torch import nn, optim

from boltzmann_approx.data.distribution_sets import prepare_distribution_sets
from boltzmann_approx.evaluation.distribution_metrics import rbf_mmd, sliced_wasserstein
from boltzmann_approx.evaluation.distributional_continuity import (
    fourier_density_and_flux,
    wrapped_gaussian_fourier_multiplier,
)
from boltzmann_approx.evaluation.gmm import (
    distribution_row_metrics,
    summarize_distribution_rows,
)
from boltzmann_approx.plotting.metrics import (
    plot_distribution_summary_bars,
    plot_domain_summary_bars,
    plot_joint_phase_space_error_curves,
    plot_moment_energy_temperature,
    plot_position_marginal_histograms,
    plot_position_phase_scatter,
    plot_position_support_evolution_scatter,
    plot_training_validation_curve,
    plot_true_vs_model_scatter,
    plot_velocity_marginal_histograms,
    plot_velocity_phase_scatter,
    position_coordinate_w1,
    spatial_support_overlap,
)
from boltzmann_approx.training.checkpoint import write_manifest
from boltzmann_approx.training.particle_relaxation_net import (
    EnsembleCollection,
    _batch_sw,
    _collection_for_entries,
    _entry_result,
    _group_indices,
    _plot_entry_result,
)
from boltzmann_approx.training.relaxation_flow import _slug
from boltzmann_approx.utils.atomic import atomic_torch_save, atomic_write_json
from boltzmann_approx.utils.device import resolve_device, synchronize_if_cuda
from boltzmann_approx.utils.random import seed_everything

COMMON_GENERATIVE_FAMILIES = (
    "implicit_sw",
    "cvae",
    "wgan",
    "flow_matching",
)


@dataclass(frozen=True)
class CommonGenerativeModelConfig:
    """Configuration shared by the mechanism-neutral particle generators."""

    model_family: str = "implicit_sw"
    run_dir: str = "rough/runs/common_generative_model_latest"
    checkpoint_name: str = "model_latest.pt"
    hidden_dim: int = 64
    depth: int = 2
    context_dim: int = 64
    latent_dim: int = 8
    position_fourier_frequencies: int = 2
    time_fourier_frequencies: int = 4
    ensemble_batch_size: int = 16
    max_updates: int = 20000
    eval_every: int = 500
    lr: float = 7e-4
    critic_lr: float = 2e-4
    weight_decay: float = 1e-5
    grad_clip_norm: float | None = 5.0
    aggregate_training_group: bool = True
    conserve_ensemble_moments: bool = True
    predict_positions: bool = False
    generation_architecture: str = "joint"
    position_hidden_dim: int | None = None
    position_context_dim: int | None = None
    velocity_hidden_dim: int | None = None
    velocity_context_dim: int | None = None
    position_period: float = 1.0
    min_thermal_scale: float = 1e-3
    # "zeros" matches the added capacity without exposing physical statistics.
    initial_velocity_statistics: str = "none"
    position_output_coordinates: str = "absolute"
    sw_directions: int = 48
    moment_weight: float = 0.1
    raw_sw_weight: float = 0.3
    position_sw_weight: float = 1.0
    joint_phase_space_sw_weight: float = 1.0
    cvae_reconstruction_weight: float = 0.2
    cvae_kl_weight: float = 0.01
    wgan_adversarial_weight: float = 0.05
    wgan_gradient_penalty_weight: float = 10.0
    wgan_critic_steps: int = 1
    flow_matching_weight: float = 0.2
    flow_train_steps: int = 4
    flow_eval_steps: int = 12
    position_spectral_weight: float = 0.0
    position_spectral_max_mode: int = 2
    position_spectral_spatial_dims: int = 2
    distributional_continuity_weight: float = 0.0
    distributional_continuity_every: int = 4
    distributional_continuity_max_mode: int = 2
    distributional_continuity_spatial_dims: int = 2
    distributional_continuity_epsilon: float = 0.06
    distributional_continuity_jump_rate: float = 1.0
    distributional_continuity_scale_floor: float = 0.05
    max_train_ensembles: int = 0
    max_eval_ensembles: int = 0
    evaluation_repeats: int = 1
    adaptive_barycenter_scale_threshold: float = 0.0
    adaptive_barycenter_repeats: int = 5
    adaptive_barycenter_steps: int = 40
    adaptive_barycenter_directions: int = 64
    adaptive_barycenter_lr: float = 0.025
    inference_aggregation_mode: str = "adaptive"
    plot_distribution_details: bool = False
    plot_distribution_roles: tuple[str, ...] = ("train", "validation", "test")
    plot_velocity_distribution_roles: tuple[str, ...] = ()
    source_checkpoint_path: str | None = None
    seed: int = 1234
    device: str = "auto"
    fixed_scale: float = 10.0
    restore_best_checkpoint: bool = True
    best_checkpoint_name: str = "model_best_after_10000.pt"
    best_after_step: int = 10000
    distribution_sets: dict | None = None


def _mlp(
    input_dim: int,
    output_dim: int,
    *,
    hidden_dim: int,
    depth: int,
) -> nn.Sequential:
    layers: list[nn.Module] = []
    width = int(input_dim)
    for _ in range(max(1, int(depth))):
        layers.extend([nn.Linear(width, int(hidden_dim)), nn.SiLU()])
        width = int(hidden_dim)
    layers.append(nn.Linear(width, int(output_dim)))
    return nn.Sequential(*layers)


def _time_features(t: torch.Tensor, frequencies: int) -> torch.Tensor:
    values = [t.reshape(-1, 1)]
    for index in range(max(0, int(frequencies))):
        phase = 2.0 * math.pi * (2**index) * t.reshape(-1, 1)
        values.extend([torch.sin(phase), torch.cos(phase)])
    return torch.cat(values, dim=1)


def _position_features(x: torch.Tensor, frequencies: int) -> torch.Tensor:
    values: list[torch.Tensor] = []
    for index in range(1, max(0, int(frequencies)) + 1):
        phase = 2.0 * math.pi * index * x
        values.extend([torch.sin(phase), torch.cos(phase)])
    if not values:
        return x.new_zeros((*x.shape[:2], 0))
    return torch.cat(values, dim=2)


def _initial_statistics(
    v0: torch.Tensor,
    *,
    minimum: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    mean = v0.mean(dim=1, keepdim=True)
    temperature = (
        (v0 - mean).square().sum(dim=2).mean(dim=1, keepdim=True) / v0.shape[2]
    ).clamp_min(float(minimum) ** 2)
    scale = temperature.sqrt().unsqueeze(2)
    return mean, temperature, scale


def _unit_cloud(value: torch.Tensor, *, minimum: float) -> torch.Tensor:
    mean = value.mean(dim=1, keepdim=True)
    temperature = (
        (value - mean).square().sum(dim=2).mean(dim=1, keepdim=True) / value.shape[2]
    ).clamp_min(float(minimum) ** 2)
    return (value - mean) / temperature.sqrt().unsqueeze(2)


def _periodic_position_state(
    position: torch.Tensor,
    *,
    period: float,
) -> torch.Tensor:
    if float(period) <= 0.0:
        raise ValueError("position_period must be positive")
    phase = 2.0 * math.pi * position / float(period)
    return torch.cat([torch.sin(phase), torch.cos(phase)], dim=2)


def _position_from_periodic_state(
    state: torch.Tensor,
    *,
    dim: int,
    period: float,
) -> torch.Tensor:
    if state.shape[2] < 2 * int(dim):
        raise ValueError("periodic position state has too few channels")
    sine = state[:, :, :dim]
    cosine = state[:, :, dim : 2 * dim]
    phase = torch.atan2(sine, cosine)
    return torch.remainder(float(period) * phase / (2.0 * math.pi), float(period))


def _normalized_periodic_state(
    state: torch.Tensor,
    *,
    dim: int,
) -> torch.Tensor:
    sine = state[:, :, :dim]
    cosine = state[:, :, dim : 2 * dim]
    radius = torch.sqrt(sine.square() + cosine.square()).clamp_min(1e-6)
    return torch.cat([sine / radius, cosine / radius], dim=2)


class EnsembleConditionEncoder(nn.Module):
    """Learn an equivariant particle condition and invariant ensemble summary."""

    def __init__(self, dim: int, cfg: CommonGenerativeModelConfig) -> None:
        super().__init__()
        self.dim = int(dim)
        self.position_fourier_frequencies = int(cfg.position_fourier_frequencies)
        self.time_fourier_frequencies = int(cfg.time_fourier_frequencies)
        self.initial_velocity_statistics = cfg.initial_velocity_statistics
        if self.initial_velocity_statistics not in {"none", "zeros", "physical"}:
            raise ValueError("initial_velocity_statistics must be none, zeros, or physical")
        statistics_dim = self.dim + 1 if self.initial_velocity_statistics != "none" else 0
        self.time_dim = 1 + 2 * self.time_fourier_frequencies
        particle_input_dim = (
            2 * self.dim * self.position_fourier_frequencies + self.dim + self.time_dim
            + statistics_dim
        )
        self.particle_encoder = _mlp(
            particle_input_dim,
            cfg.context_dim,
            hidden_dim=cfg.hidden_dim,
            depth=cfg.depth,
        )
        self.condition_dim = (
            2 * int(cfg.context_dim) + self.dim + self.time_dim + statistics_dim
        )
        self.minimum = float(cfg.min_thermal_scale)

    def forward(
        self,
        x0: torch.Tensor,
        v0: torch.Tensor,
        t: torch.Tensor,
    ) -> torch.Tensor:
        if x0.ndim != 3 or v0.ndim != 3 or x0.shape != v0.shape:
            raise ValueError(
                "x0 and v0 must have matching [ensemble, particle, dim] shapes"
            )
        if x0.shape[2] != self.dim:
            raise ValueError(f"Expected dimension {self.dim}, got {x0.shape[2]}")
        t = t.reshape(-1).to(device=v0.device, dtype=v0.dtype)
        if t.shape[0] != v0.shape[0]:
            raise ValueError("t must contain one value per ensemble")
        mean, _, scale = _initial_statistics(v0, minimum=self.minimum)
        standardized_velocity = (v0 - mean) / scale
        time = _time_features(t, self.time_fourier_frequencies)
        broadcast_time = time.unsqueeze(1).expand(-1, v0.shape[1], -1)
        statistics: list[torch.Tensor] = []
        if self.initial_velocity_statistics != "none":
            physical_statistics = torch.cat([mean, scale.log()], dim=2)
            if self.initial_velocity_statistics == "zeros":
                physical_statistics = torch.zeros_like(physical_statistics)
            statistics = [physical_statistics.expand(-1, v0.shape[1], -1)]
        particle_input = torch.cat(
            [
                _position_features(x0, self.position_fourier_frequencies),
                standardized_velocity,
                broadcast_time,
            ] + statistics,
            dim=2,
        )
        particle_embedding = self.particle_encoder(particle_input)
        ensemble_embedding = particle_embedding.mean(dim=1, keepdim=True)
        return torch.cat(
            [
                particle_embedding,
                ensemble_embedding.expand(-1, v0.shape[1], -1),
                standardized_velocity,
                broadcast_time,
            ] + statistics,
            dim=2,
        )


class GeneratedPositionConditionEncoder(nn.Module):
    """Condition velocity generation on a detached generated position."""

    def __init__(self, dim: int, cfg: CommonGenerativeModelConfig) -> None:
        super().__init__()
        self.dim = int(dim)
        self.position_fourier_frequencies = int(cfg.position_fourier_frequencies)
        self.time_fourier_frequencies = int(cfg.time_fourier_frequencies)
        self.time_dim = 1 + 2 * self.time_fourier_frequencies
        particle_input_dim = (
            4 * self.dim * self.position_fourier_frequencies + self.dim + self.time_dim
        )
        self.particle_encoder = _mlp(
            particle_input_dim,
            cfg.context_dim,
            hidden_dim=cfg.hidden_dim,
            depth=cfg.depth,
        )
        self.condition_dim = 2 * int(cfg.context_dim) + self.dim + self.time_dim
        self.minimum = float(cfg.min_thermal_scale)

    def forward(
        self,
        x0: torch.Tensor,
        v0: torch.Tensor,
        generated_position: torch.Tensor,
        t: torch.Tensor,
    ) -> torch.Tensor:
        if x0.ndim != 3 or v0.ndim != 3 or x0.shape != v0.shape:
            raise ValueError(
                "x0 and v0 must have matching [ensemble, particle, dim] shapes"
            )
        if generated_position.shape != x0.shape:
            raise ValueError("generated_position must match x0 shape")
        t = t.reshape(-1).to(device=v0.device, dtype=v0.dtype)
        if t.shape[0] != v0.shape[0]:
            raise ValueError("t must contain one value per ensemble")
        mean, _, scale = _initial_statistics(v0, minimum=self.minimum)
        standardized_velocity = (v0 - mean) / scale
        time = _time_features(t, self.time_fourier_frequencies)
        broadcast_time = time.unsqueeze(1).expand(-1, v0.shape[1], -1)
        particle_input = torch.cat(
            [
                _position_features(x0, self.position_fourier_frequencies),
                _position_features(
                    generated_position.detach(),
                    self.position_fourier_frequencies,
                ),
                standardized_velocity,
                broadcast_time,
            ],
            dim=2,
        )
        particle_embedding = self.particle_encoder(particle_input)
        ensemble_embedding = particle_embedding.mean(dim=1, keepdim=True)
        return torch.cat(
            [
                particle_embedding,
                ensemble_embedding.expand(-1, v0.shape[1], -1),
                standardized_velocity,
                broadcast_time,
            ],
            dim=2,
        )


class CommonParticleGenerator(nn.Module):
    """One interface for implicit, variational, adversarial, and ODE generators."""

    def __init__(self, dim: int, cfg: CommonGenerativeModelConfig) -> None:
        super().__init__()
        if cfg.model_family not in COMMON_GENERATIVE_FAMILIES:
            raise ValueError(
                f"model_family must be one of {COMMON_GENERATIVE_FAMILIES}, "
                f"got {cfg.model_family!r}"
            )
        self.dim = int(dim)
        self.model_family = cfg.model_family
        self.latent_dim = int(cfg.latent_dim)
        self.predict_positions = bool(cfg.predict_positions)
        self.state_dim = 3 * self.dim if self.predict_positions else self.dim
        self.conditioner = EnsembleConditionEncoder(self.dim, cfg)
        condition_dim = self.conditioner.condition_dim

        if self.model_family in {"implicit_sw", "cvae", "wgan"}:
            self.decoder = _mlp(
                condition_dim + self.latent_dim,
                self.state_dim,
                hidden_dim=cfg.hidden_dim,
                depth=cfg.depth,
            )
        else:
            self.decoder = None

        if self.model_family == "cvae":
            self.posterior = _mlp(
                condition_dim + self.state_dim,
                2 * self.latent_dim,
                hidden_dim=cfg.hidden_dim,
                depth=cfg.depth,
            )
        else:
            self.posterior = None

        if self.model_family == "wgan":
            self.critic = _mlp(
                condition_dim + self.state_dim,
                1,
                hidden_dim=cfg.hidden_dim,
                depth=cfg.depth,
            )
        else:
            self.critic = None

        if self.model_family == "flow_matching":
            flow_time_dim = 3
            self.flow_field = _mlp(
                condition_dim + self.state_dim + flow_time_dim,
                self.state_dim,
                hidden_dim=cfg.hidden_dim,
                depth=cfg.depth,
            )
        else:
            self.flow_field = None

    def noise_shape(self, v0: torch.Tensor) -> tuple[int, int, int]:
        noise_dim = (
            self.state_dim if self.model_family == "flow_matching" else self.latent_dim
        )
        return int(v0.shape[0]), int(v0.shape[1]), int(noise_dim)

    def family_parameters(self) -> list[nn.Parameter]:
        modules: list[nn.Module] = []
        if self.decoder is not None:
            modules.append(self.decoder)
        if self.posterior is not None:
            modules.append(self.posterior)
        if self.flow_field is not None:
            modules.append(self.flow_field)
        return [parameter for module in modules for parameter in module.parameters()]

    def generator_parameters(self) -> list[nn.Parameter]:
        critic_ids = (
            {id(parameter) for parameter in self.critic.parameters()}
            if self.critic is not None
            else set()
        )
        return [
            parameter
            for parameter in self.parameters()
            if parameter.requires_grad and id(parameter) not in critic_ids
        ]

    def target_standardized(
        self,
        v0: torch.Tensor,
        target: torch.Tensor,
        cfg: CommonGenerativeModelConfig,
    ) -> torch.Tensor:
        mean, _, scale = _initial_statistics(
            v0,
            minimum=cfg.min_thermal_scale,
        )
        return (target - mean) / scale

    def target_state(
        self,
        v0: torch.Tensor,
        target_velocity: torch.Tensor,
        cfg: CommonGenerativeModelConfig,
        *,
        target_position: torch.Tensor | None = None,
        initial_position: torch.Tensor | None = None,
        physical_time: torch.Tensor | None = None,
    ) -> torch.Tensor:
        velocity = self.target_standardized(v0, target_velocity, cfg)
        if not self.predict_positions:
            return velocity
        if target_position is None:
            raise ValueError(
                "joint position-velocity training requires target_position"
            )
        if cfg.position_output_coordinates == "ballistic_residual":
            if initial_position is None or physical_time is None:
                raise ValueError("Residual target requires initial position and time")
            target_position = torch.remainder(
                target_position - initial_position - physical_time.reshape(-1, 1, 1) * v0,
                cfg.position_period,
            )
        elif cfg.position_output_coordinates != "absolute":
            raise ValueError("Unknown position output coordinates")
        position = _periodic_position_state(
            target_position,
            period=cfg.position_period,
        )
        return torch.cat([position, velocity], dim=2)

    def state_from_physical(
        self,
        v0: torch.Tensor,
        position: torch.Tensor | None,
        velocity: torch.Tensor,
        cfg: CommonGenerativeModelConfig,
    ) -> torch.Tensor:
        return self.target_state(
            v0,
            velocity,
            cfg,
            target_position=position,
        )

    def _physical_from_standardized(
        self,
        v0: torch.Tensor,
        standardized: torch.Tensor,
        cfg: CommonGenerativeModelConfig,
    ) -> torch.Tensor:
        if cfg.conserve_ensemble_moments:
            standardized = _unit_cloud(
                standardized,
                minimum=cfg.min_thermal_scale,
            )
        mean, _, scale = _initial_statistics(
            v0,
            minimum=cfg.min_thermal_scale,
        )
        return mean + scale * standardized

    def _physical_from_state(
        self,
        v0: torch.Tensor,
        state: torch.Tensor,
        cfg: CommonGenerativeModelConfig,
    ) -> tuple[torch.Tensor | None, torch.Tensor]:
        if not self.predict_positions:
            return None, self._physical_from_standardized(v0, state, cfg)
        expected = 3 * self.dim
        if state.shape[2] != expected:
            raise ValueError(
                f"joint generator state must have {expected} channels, "
                f"got {state.shape[2]}"
            )
        position = _position_from_periodic_state(
            state[:, :, : 2 * self.dim],
            dim=self.dim,
            period=cfg.position_period,
        )
        velocity = self._physical_from_standardized(
            v0,
            state[:, :, 2 * self.dim :],
            cfg,
        )
        return position, velocity

    def critic_state(
        self, state: torch.Tensor, cfg: CommonGenerativeModelConfig
    ) -> torch.Tensor:
        if not self.predict_positions:
            return _unit_cloud(state, minimum=cfg.min_thermal_scale)
        position = _normalized_periodic_state(
            state[:, :, : 2 * self.dim],
            dim=self.dim,
        )
        velocity = _unit_cloud(
            state[:, :, 2 * self.dim :],
            minimum=cfg.min_thermal_scale,
        )
        return torch.cat([position, velocity], dim=2)

    def _flow_time_features(
        self,
        tau: torch.Tensor,
        particle_count: int,
    ) -> torch.Tensor:
        tau = tau.reshape(-1, 1)
        features = torch.cat(
            [tau, torch.sin(math.pi * tau), torch.cos(math.pi * tau)],
            dim=1,
        )
        return features.unsqueeze(1).expand(-1, particle_count, -1)

    def flow_velocity(
        self,
        condition: torch.Tensor,
        state: torch.Tensor,
        tau: torch.Tensor,
    ) -> torch.Tensor:
        if self.flow_field is None:
            raise RuntimeError("flow_velocity is only available for flow_matching")
        return self.flow_field(
            torch.cat(
                [
                    condition,
                    state,
                    self._flow_time_features(tau, state.shape[1]),
                ],
                dim=2,
            )
        )

    def integrate_flow(
        self,
        condition: torch.Tensor,
        base: torch.Tensor,
        *,
        steps: int,
    ) -> torch.Tensor:
        state = base
        step_count = max(1, int(steps))
        step_size = 1.0 / step_count
        for index in range(step_count):
            tau = state.new_full((state.shape[0],), index / step_count)
            first = self.flow_velocity(condition, state, tau)
            next_tau = state.new_full(
                (state.shape[0],),
                (index + 1) / step_count,
            )
            second = self.flow_velocity(
                condition,
                state + step_size * first,
                next_tau,
            )
            state = state + 0.5 * step_size * (first + second)
        return state

    def standardized_from_noise(
        self,
        condition: torch.Tensor,
        noise: torch.Tensor,
        cfg: CommonGenerativeModelConfig,
    ) -> torch.Tensor:
        if self.model_family == "flow_matching":
            steps = cfg.flow_train_steps if self.training else cfg.flow_eval_steps
            return self.integrate_flow(condition, noise, steps=steps)
        if self.decoder is None:
            raise RuntimeError("decoder is unavailable")
        return self.decoder(torch.cat([condition, noise], dim=2))

    def generate_from_noise(
        self,
        x0: torch.Tensor,
        v0: torch.Tensor,
        t: torch.Tensor,
        noise: torch.Tensor,
        cfg: CommonGenerativeModelConfig,
    ) -> torch.Tensor:
        _, velocity = self.generate_joint_from_noise(x0, v0, t, noise, cfg)
        return velocity

    def generate_joint_from_noise(
        self,
        x0: torch.Tensor,
        v0: torch.Tensor,
        t: torch.Tensor,
        noise: torch.Tensor,
        cfg: CommonGenerativeModelConfig,
    ) -> tuple[torch.Tensor | None, torch.Tensor]:
        expected_shape = self.noise_shape(v0)
        if tuple(noise.shape) != expected_shape:
            raise ValueError(
                f"noise must have shape {expected_shape}, got {tuple(noise.shape)}"
            )
        condition = self.conditioner(x0, v0, t)
        state = self.standardized_from_noise(condition, noise, cfg)
        position, velocity = self._physical_from_state(v0, state, cfg)
        if cfg.position_output_coordinates == "ballistic_residual":
            if position is None:
                raise ValueError("Residual coordinates require joint position prediction")
            position = torch.remainder(x0 + t.reshape(-1, 1, 1) * v0 + position, cfg.position_period)
        elif cfg.position_output_coordinates != "absolute":
            raise ValueError("Unknown position output coordinates")
        return position, velocity

    def posterior_parameters(
        self,
        condition: torch.Tensor,
        target_standardized: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if self.posterior is None:
            raise RuntimeError("posterior is only available for cvae")
        raw = self.posterior(torch.cat([condition, target_standardized], dim=2))
        mean, log_variance = raw.chunk(2, dim=2)
        return mean, log_variance.clamp(-12.0, 8.0)

    def critic_particle_scores(
        self,
        condition: torch.Tensor,
        standardized: torch.Tensor,
    ) -> torch.Tensor:
        if self.critic is None:
            raise RuntimeError("critic is only available for wgan")
        return self.critic(torch.cat([condition, standardized], dim=2)).squeeze(2)

    def forward(
        self,
        x0: torch.Tensor,
        v0: torch.Tensor,
        t: torch.Tensor,
        cfg: CommonGenerativeModelConfig,
        *,
        seed: int,
        straight_through: bool = False,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        del straight_through
        generator = torch.Generator(device=v0.device).manual_seed(int(seed))
        noise = torch.randn(
            self.noise_shape(v0),
            generator=generator,
            device=v0.device,
            dtype=v0.dtype,
        )
        position_prediction, prediction = self.generate_joint_from_noise(
            x0,
            v0,
            t,
            noise,
            cfg,
        )
        diagnostics = {
            "generated_mean_norm": prediction.mean(dim=1).norm(dim=1).mean(),
            "generated_temperature": (
                (prediction - prediction.mean(dim=1, keepdim=True))
                .square()
                .sum(dim=2)
                .mean()
                / prediction.shape[2]
            ),
        }
        if position_prediction is not None:
            diagnostics["position_prediction"] = position_prediction
        return prediction, diagnostics


class ConditionalSeparateParticleGenerator(nn.Module):
    """Factorized flow model: generate position, then velocity given position."""

    def __init__(self, dim: int, cfg: CommonGenerativeModelConfig) -> None:
        super().__init__()
        if cfg.model_family != "flow_matching":
            raise ValueError("conditional_separate currently requires flow_matching")
        if not cfg.predict_positions:
            raise ValueError("conditional_separate requires predict_positions=true")
        branch_values = {
            "position_hidden_dim": cfg.position_hidden_dim,
            "position_context_dim": cfg.position_context_dim,
            "velocity_hidden_dim": cfg.velocity_hidden_dim,
            "velocity_context_dim": cfg.velocity_context_dim,
        }
        if any(value is None or int(value) < 1 for value in branch_values.values()):
            raise ValueError(
                "conditional_separate requires positive position/velocity "
                "hidden/context dimensions"
            )

        self.dim = int(dim)
        self.model_family = cfg.model_family
        self.predict_positions = True
        self.state_dim = 3 * self.dim
        self.critic = None
        self.decoder = None
        self.posterior = None
        position_cfg = replace(
            cfg,
            hidden_dim=int(cfg.position_hidden_dim),
            context_dim=int(cfg.position_context_dim),
        )
        velocity_cfg = replace(
            cfg,
            hidden_dim=int(cfg.velocity_hidden_dim),
            context_dim=int(cfg.velocity_context_dim),
        )
        self.position_conditioner = EnsembleConditionEncoder(self.dim, position_cfg)
        self.position_flow_field = _mlp(
            self.position_conditioner.condition_dim + 2 * self.dim + 3,
            2 * self.dim,
            hidden_dim=int(cfg.position_hidden_dim),
            depth=cfg.depth,
        )
        self.velocity_conditioner = GeneratedPositionConditionEncoder(
            self.dim,
            velocity_cfg,
        )
        self.velocity_flow_field = _mlp(
            self.velocity_conditioner.condition_dim + self.dim + 3,
            self.dim,
            hidden_dim=int(cfg.velocity_hidden_dim),
            depth=cfg.depth,
        )

    def noise_shape(self, v0: torch.Tensor) -> tuple[int, int, int]:
        return int(v0.shape[0]), int(v0.shape[1]), 3 * self.dim

    def generator_parameters(self) -> list[nn.Parameter]:
        return [parameter for parameter in self.parameters() if parameter.requires_grad]

    @staticmethod
    def _flow_time_features(
        tau: torch.Tensor,
        particle_count: int,
    ) -> torch.Tensor:
        tau = tau.reshape(-1, 1)
        features = torch.cat(
            [tau, torch.sin(math.pi * tau), torch.cos(math.pi * tau)],
            dim=1,
        )
        return features.unsqueeze(1).expand(-1, particle_count, -1)

    def _flow_velocity(
        self,
        field: nn.Module,
        condition: torch.Tensor,
        state: torch.Tensor,
        tau: torch.Tensor,
    ) -> torch.Tensor:
        return field(
            torch.cat(
                [
                    condition,
                    state,
                    self._flow_time_features(tau, state.shape[1]),
                ],
                dim=2,
            )
        )

    def position_flow_velocity(
        self,
        condition: torch.Tensor,
        state: torch.Tensor,
        tau: torch.Tensor,
    ) -> torch.Tensor:
        return self._flow_velocity(self.position_flow_field, condition, state, tau)

    def velocity_flow_velocity(
        self,
        condition: torch.Tensor,
        state: torch.Tensor,
        tau: torch.Tensor,
    ) -> torch.Tensor:
        return self._flow_velocity(self.velocity_flow_field, condition, state, tau)

    def _integrate(
        self,
        field: nn.Module,
        condition: torch.Tensor,
        base: torch.Tensor,
        *,
        steps: int,
    ) -> torch.Tensor:
        state = base
        step_count = max(1, int(steps))
        step_size = 1.0 / step_count
        for index in range(step_count):
            tau = state.new_full((state.shape[0],), index / step_count)
            first = self._flow_velocity(field, condition, state, tau)
            next_tau = state.new_full(
                (state.shape[0],),
                (index + 1) / step_count,
            )
            second = self._flow_velocity(
                field,
                condition,
                state + step_size * first,
                next_tau,
            )
            state = state + 0.5 * step_size * (first + second)
        return state

    def _physical_velocity(
        self,
        v0: torch.Tensor,
        standardized: torch.Tensor,
        cfg: CommonGenerativeModelConfig,
    ) -> torch.Tensor:
        if cfg.conserve_ensemble_moments:
            standardized = _unit_cloud(
                standardized,
                minimum=cfg.min_thermal_scale,
            )
        mean, _, scale = _initial_statistics(
            v0,
            minimum=cfg.min_thermal_scale,
        )
        return mean + scale * standardized

    def generate_joint_from_noise(
        self,
        x0: torch.Tensor,
        v0: torch.Tensor,
        t: torch.Tensor,
        noise: torch.Tensor,
        cfg: CommonGenerativeModelConfig,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if tuple(noise.shape) != self.noise_shape(v0):
            raise ValueError(
                f"noise must have shape {self.noise_shape(v0)}, got {tuple(noise.shape)}"
            )
        steps = cfg.flow_train_steps if self.training else cfg.flow_eval_steps
        position_condition = self.position_conditioner(x0, v0, t)
        position_state = self._integrate(
            self.position_flow_field,
            position_condition,
            noise[:, :, : 2 * self.dim],
            steps=steps,
        )
        position = _position_from_periodic_state(
            position_state,
            dim=self.dim,
            period=cfg.position_period,
        )
        velocity_condition = self.velocity_conditioner(
            x0,
            v0,
            position.detach(),
            t,
        )
        velocity_state = self._integrate(
            self.velocity_flow_field,
            velocity_condition,
            noise[:, :, 2 * self.dim :],
            steps=steps,
        )
        return position, self._physical_velocity(v0, velocity_state, cfg)

    def forward(
        self,
        x0: torch.Tensor,
        v0: torch.Tensor,
        t: torch.Tensor,
        cfg: CommonGenerativeModelConfig,
        *,
        seed: int,
        straight_through: bool = False,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        del straight_through
        x_generator = torch.Generator(device=v0.device).manual_seed(int(seed) + 101)
        v_generator = torch.Generator(device=v0.device).manual_seed(int(seed) + 203)
        position_noise = torch.randn(
            (*v0.shape[:2], 2 * self.dim),
            generator=x_generator,
            device=v0.device,
            dtype=v0.dtype,
        )
        velocity_noise = torch.randn(
            (*v0.shape[:2], self.dim),
            generator=v_generator,
            device=v0.device,
            dtype=v0.dtype,
        )
        position, velocity = self.generate_joint_from_noise(
            x0,
            v0,
            t,
            torch.cat([position_noise, velocity_noise], dim=2),
            cfg,
        )
        return velocity, {
            "position_prediction": position,
            "generated_mean_norm": velocity.mean(dim=1).norm(dim=1).mean(),
            "generated_temperature": (
                (velocity - velocity.mean(dim=1, keepdim=True))
                .square()
                .sum(dim=2)
                .mean()
                / velocity.shape[2]
            ),
        }


def _loss_clouds(
    prediction: torch.Tensor,
    target: torch.Tensor,
    initial: torch.Tensor,
    *,
    aggregate_ensembles: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    if aggregate_ensembles:
        return (
            prediction.reshape(1, -1, prediction.shape[2]),
            target.reshape(1, -1, target.shape[2]),
            initial.reshape(1, -1, initial.shape[2]),
        )
    return prediction, target, initial


def _common_distribution_loss(
    prediction: torch.Tensor,
    target: torch.Tensor,
    initial: torch.Tensor,
    cfg: CommonGenerativeModelConfig,
    *,
    seed: int,
    aggregate_ensembles: bool,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    prediction, target, initial = _loss_clouds(
        prediction,
        target,
        initial,
        aggregate_ensembles=aggregate_ensembles,
    )
    initial_mean = initial.mean(dim=1, keepdim=True)
    scale = (
        (initial - initial_mean)
        .square()
        .sum(dim=2)
        .mean(dim=1)
        .div(initial.shape[2])
        .clamp_min(float(cfg.min_thermal_scale) ** 2)
        .sqrt()
    )
    raw_sw = _batch_sw(
        prediction,
        target,
        directions=cfg.sw_directions,
        seed=seed + 17,
    ).mean()
    normalized_sw = _batch_sw(
        prediction / scale.reshape(-1, 1, 1),
        target / scale.reshape(-1, 1, 1),
        directions=cfg.sw_directions,
        seed=seed + 17,
    ).mean()
    mean_error = (prediction.mean(dim=1) - target.mean(dim=1)) / scale.reshape(-1, 1)
    prediction_temperature = (
        prediction - prediction.mean(dim=1, keepdim=True)
    ).square().sum(dim=2).mean(dim=1) / prediction.shape[2]
    target_temperature = (target - target.mean(dim=1, keepdim=True)).square().sum(
        dim=2
    ).mean(dim=1) / target.shape[2]
    temperature_error = (prediction_temperature - target_temperature) / scale.square()
    moment_loss = (
        mean_error.square().sum(dim=1).mean() + temperature_error.square().mean()
    )
    objective = (
        normalized_sw
        + float(cfg.raw_sw_weight) * raw_sw
        + float(cfg.moment_weight) * moment_loss
    )
    return objective, {
        "raw_sw": raw_sw,
        "normalized_sw": normalized_sw,
        "moment": moment_loss,
    }


def _joint_distribution_loss(
    position_prediction: torch.Tensor,
    position_target: torch.Tensor,
    velocity_prediction: torch.Tensor,
    velocity_target: torch.Tensor,
    initial_velocity: torch.Tensor,
    cfg: CommonGenerativeModelConfig,
    *,
    seed: int,
    aggregate_ensembles: bool,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    initial_mean, _, initial_scale = _initial_statistics(
        initial_velocity,
        minimum=cfg.min_thermal_scale,
    )
    predicted_position_state = _periodic_position_state(
        position_prediction,
        period=cfg.position_period,
    )
    target_position_state = _periodic_position_state(
        position_target,
        period=cfg.position_period,
    )
    predicted_velocity_state = (velocity_prediction - initial_mean) / initial_scale
    target_velocity_state = (velocity_target - initial_mean) / initial_scale

    if aggregate_ensembles:
        predicted_position_state = predicted_position_state.reshape(
            1,
            -1,
            predicted_position_state.shape[2],
        )
        target_position_state = target_position_state.reshape(
            1,
            -1,
            target_position_state.shape[2],
        )
        predicted_velocity_state = predicted_velocity_state.reshape(
            1,
            -1,
            predicted_velocity_state.shape[2],
        )
        target_velocity_state = target_velocity_state.reshape(
            1,
            -1,
            target_velocity_state.shape[2],
        )

    position_sw = _batch_sw(
        predicted_position_state,
        target_position_state,
        directions=cfg.sw_directions,
        seed=seed + 29,
    ).mean()
    phase_space_sw = _batch_sw(
        torch.cat([predicted_position_state, predicted_velocity_state], dim=2),
        torch.cat([target_position_state, target_velocity_state], dim=2),
        directions=cfg.sw_directions,
        seed=seed + 43,
    ).mean()
    objective = (
        float(cfg.position_sw_weight) * position_sw
        + float(cfg.joint_phase_space_sw_weight) * phase_space_sw
    )
    return objective, {
        "position_sw": position_sw,
        "phase_space_sw": phase_space_sw,
    }


def _spatial_fourier_modes(
    dim: int,
    *,
    spatial_dims: int,
    max_mode: int,
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    active_dims = min(max(1, int(spatial_dims)), int(dim))
    order = max(1, int(max_mode))
    modes: list[list[int]] = []
    for axis in range(active_dims):
        for frequency in range(1, order + 1):
            mode = [0] * dim
            mode[axis] = frequency
            modes.append(mode)
    if active_dims >= 2:
        diagonal = [0] * dim
        diagonal[0] = 1
        diagonal[1] = 1
        modes.append(diagonal)
        anti_diagonal = [0] * dim
        anti_diagonal[0] = 1
        anti_diagonal[1] = -1
        modes.append(anti_diagonal)
    return torch.tensor(modes, device=device, dtype=dtype)


def _position_spectral_loss(
    prediction: torch.Tensor,
    target: torch.Tensor,
    cfg: CommonGenerativeModelConfig,
) -> torch.Tensor:
    modes = _spatial_fourier_modes(
        prediction.shape[-1],
        spatial_dims=cfg.position_spectral_spatial_dims,
        max_mode=cfg.position_spectral_max_mode,
        device=prediction.device,
        dtype=prediction.dtype,
    )
    zero_velocity = torch.zeros_like(prediction)
    predicted_density, _ = fourier_density_and_flux(
        prediction,
        zero_velocity,
        modes,
        period=cfg.position_period,
    )
    target_density, _ = fourier_density_and_flux(
        target,
        zero_velocity,
        modes,
        period=cfg.position_period,
    )
    return (predicted_density - target_density).abs().square().mean()


def _training_loss(
    model: Any,
    x0: torch.Tensor,
    v0: torch.Tensor,
    vt: torch.Tensor,
    t: torch.Tensor,
    cfg: CommonGenerativeModelConfig,
    *,
    xt: torch.Tensor | None = None,
    seed: int,
    aggregate_ensembles: bool,
) -> tuple[torch.Tensor, dict[str, float]]:
    prediction, diagnostics = model(x0, v0, t, cfg, seed=seed)
    common_loss, common = _common_distribution_loss(
        prediction,
        vt,
        v0,
        cfg,
        seed=seed,
        aggregate_ensembles=aggregate_ensembles,
    )
    loss = common_loss
    position_sw_loss = prediction.new_zeros(())
    phase_space_sw_loss = prediction.new_zeros(())
    position_spectral_loss = prediction.new_zeros(())
    position_prediction = diagnostics.get("position_prediction")
    if cfg.predict_positions:
        if xt is None or position_prediction is None:
            raise ValueError("joint position-velocity training requires xt")
        joint_loss, joint = _joint_distribution_loss(
            position_prediction,
            xt,
            prediction,
            vt,
            v0,
            cfg,
            seed=seed,
            aggregate_ensembles=aggregate_ensembles,
        )
        position_sw_loss = joint["position_sw"]
        phase_space_sw_loss = joint["phase_space_sw"]
        loss = loss + joint_loss
        if float(cfg.position_spectral_weight) != 0.0:
            position_spectral_loss = _position_spectral_loss(
                position_prediction,
                xt,
                cfg,
            )
            loss = loss + float(cfg.position_spectral_weight) * position_spectral_loss
    reconstruction_loss = prediction.new_zeros(())
    kl_loss = prediction.new_zeros(())
    adversarial_loss = prediction.new_zeros(())
    flow_matching_loss = prediction.new_zeros(())
    if isinstance(model, ConditionalSeparateParticleGenerator):
        if xt is None or position_prediction is None:
            raise ValueError("conditional separate training requires xt")
        position_target = _periodic_position_state(
            xt,
            period=cfg.position_period,
        )
        initial_mean, _, initial_scale = _initial_statistics(
            v0,
            minimum=cfg.min_thermal_scale,
        )
        velocity_target = (vt - initial_mean) / initial_scale
        x_generator = torch.Generator(device=v0.device).manual_seed(int(seed) + 101)
        v_generator = torch.Generator(device=v0.device).manual_seed(int(seed) + 203)
        position_base = torch.randn(
            position_target.shape,
            generator=x_generator,
            device=v0.device,
            dtype=v0.dtype,
        )
        velocity_base = torch.randn(
            velocity_target.shape,
            generator=v_generator,
            device=v0.device,
            dtype=v0.dtype,
        )
        position_tau = torch.rand(
            (v0.shape[0], 1, 1),
            generator=x_generator,
            device=v0.device,
            dtype=v0.dtype,
        )
        velocity_tau = torch.rand(
            (v0.shape[0], 1, 1),
            generator=v_generator,
            device=v0.device,
            dtype=v0.dtype,
        )
        position_condition = model.position_conditioner(x0, v0, t)
        position_interpolated = (
            1.0 - position_tau
        ) * position_base + position_tau * position_target
        position_vector_target = position_target - position_base
        position_vector_prediction = model.position_flow_velocity(
            position_condition,
            position_interpolated,
            position_tau.reshape(-1),
        )
        velocity_condition = model.velocity_conditioner(
            x0,
            v0,
            position_prediction.detach(),
            t,
        )
        velocity_interpolated = (
            1.0 - velocity_tau
        ) * velocity_base + velocity_tau * velocity_target
        velocity_vector_target = velocity_target - velocity_base
        velocity_vector_prediction = model.velocity_flow_velocity(
            velocity_condition,
            velocity_interpolated,
            velocity_tau.reshape(-1),
        )
        position_flow_loss = (
            (position_vector_prediction - position_vector_target).square().mean()
        )
        velocity_flow_loss = (
            (velocity_vector_prediction - velocity_vector_target).square().mean()
        )
        flow_matching_loss = (2.0 * position_flow_loss + velocity_flow_loss) / 3.0
        loss = loss + float(cfg.flow_matching_weight) * flow_matching_loss
        raw_sw = float(common["raw_sw"].detach().cpu())
        normalized_sw = float(common["normalized_sw"].detach().cpu())
        return loss, {
            "loss": float(loss.detach().cpu()),
            "common_objective": normalized_sw + float(cfg.raw_sw_weight) * raw_sw,
            "sw_loss": raw_sw,
            "objective_sw_loss": normalized_sw,
            "moment_loss": float(common["moment"].detach().cpu()),
            "position_sw_loss": float(position_sw_loss.detach().cpu()),
            "phase_space_sw_loss": float(phase_space_sw_loss.detach().cpu()),
            "position_spectral_loss": float(position_spectral_loss.detach().cpu()),
            "reconstruction_loss": 0.0,
            "kl_loss": 0.0,
            "adversarial_loss": 0.0,
            "flow_matching_loss": float(flow_matching_loss.detach().cpu()),
            "position_flow_matching_loss": float(position_flow_loss.detach().cpu()),
            "velocity_flow_matching_loss": float(velocity_flow_loss.detach().cpu()),
        }

    condition = model.conditioner(x0, v0, t)

    if model.model_family == "cvae":
        target_standardized = model.target_state(
            v0,
            vt,
            cfg,
            target_position=xt,
        )
        posterior_mean, posterior_log_variance = model.posterior_parameters(
            condition,
            target_standardized,
        )
        generator = torch.Generator(device=v0.device).manual_seed(int(seed) + 101)
        posterior_noise = torch.randn(
            posterior_mean.shape,
            generator=generator,
            device=v0.device,
            dtype=v0.dtype,
        )
        posterior_sample = (
            posterior_mean + torch.exp(0.5 * posterior_log_variance) * posterior_noise
        )
        if model.decoder is None:
            raise AssertionError("CVAE decoder unexpectedly missing")
        reconstruction = model.decoder(torch.cat([condition, posterior_sample], dim=2))
        reconstruction_loss = (reconstruction - target_standardized).square().mean()
        kl_loss = (
            0.5
            * (
                posterior_mean.square()
                + posterior_log_variance.exp()
                - 1.0
                - posterior_log_variance
            ).mean()
        )
        loss = (
            loss
            + float(cfg.cvae_reconstruction_weight) * reconstruction_loss
            + float(cfg.cvae_kl_weight) * kl_loss
        )
    elif model.model_family == "wgan" and float(cfg.wgan_adversarial_weight) != 0.0:
        generated_standardized = model.state_from_physical(
            v0,
            position_prediction,
            prediction,
            cfg,
        )
        adversarial_loss = -model.critic_particle_scores(
            # The critic may use the condition to interpret a generated sample,
            # but the generator must not lower its loss by changing the
            # condition-only branch.  Gradients still reach the conditioner
            # through ``generated_standardized``.
            condition.detach(),
            generated_standardized,
        ).mean()
        loss = loss + float(cfg.wgan_adversarial_weight) * adversarial_loss
    elif model.model_family == "flow_matching":
        target_standardized = model.target_state(
            v0,
            vt,
            cfg,
            target_position=xt,
            initial_position=x0,
            physical_time=t,
        )
        generator = torch.Generator(device=v0.device).manual_seed(int(seed) + 211)
        base = torch.randn(
            target_standardized.shape,
            generator=generator,
            device=v0.device,
            dtype=v0.dtype,
        )
        tau = torch.rand(
            (v0.shape[0], 1, 1),
            generator=generator,
            device=v0.device,
            dtype=v0.dtype,
        )
        interpolated = (1.0 - tau) * base + tau * target_standardized
        velocity_target = target_standardized - base
        velocity_prediction = model.flow_velocity(
            condition,
            interpolated,
            tau.reshape(-1),
        )
        flow_matching_loss = (velocity_prediction - velocity_target).square().mean()
        loss = loss + float(cfg.flow_matching_weight) * flow_matching_loss

    raw_sw = float(common["raw_sw"].detach().cpu())
    normalized_sw = float(common["normalized_sw"].detach().cpu())
    return loss, {
        "loss": float(loss.detach().cpu()),
        # The subset of the objective that ``_validation_metrics`` also reports,
        # so training and validation can be plotted on one axis.  ``loss`` above
        # additionally carries the moment and family-specific auxiliary terms and
        # is therefore NOT comparable with the validation number.
        "common_objective": normalized_sw + float(cfg.raw_sw_weight) * raw_sw,
        "sw_loss": raw_sw,
        "objective_sw_loss": normalized_sw,
        "moment_loss": float(common["moment"].detach().cpu()),
        "position_sw_loss": float(position_sw_loss.detach().cpu()),
        "phase_space_sw_loss": float(phase_space_sw_loss.detach().cpu()),
        "position_spectral_loss": float(position_spectral_loss.detach().cpu()),
        "reconstruction_loss": float(reconstruction_loss.detach().cpu()),
        "kl_loss": float(kl_loss.detach().cpu()),
        "adversarial_loss": float(adversarial_loss.detach().cpu()),
        "flow_matching_loss": float(flow_matching_loss.detach().cpu()),
    }


def _critic_training_loss(
    model: CommonParticleGenerator,
    x0: torch.Tensor,
    v0: torch.Tensor,
    vt: torch.Tensor,
    t: torch.Tensor,
    cfg: CommonGenerativeModelConfig,
    *,
    xt: torch.Tensor | None = None,
    seed: int,
) -> tuple[torch.Tensor, dict[str, float]]:
    if model.model_family != "wgan" or model.critic is None:
        raise ValueError("critic training requires model_family='wgan'")
    with torch.no_grad():
        condition = model.conditioner(x0, v0, t)
        generator = torch.Generator(device=v0.device).manual_seed(int(seed))
        noise = torch.randn(
            model.noise_shape(v0),
            generator=generator,
            device=v0.device,
            dtype=v0.dtype,
        )
        generated = model.critic_state(
            model.standardized_from_noise(condition, noise, cfg),
            cfg,
        )
        reference = model.critic_state(
            model.target_state(
                v0,
                vt,
                cfg,
                target_position=xt,
            ),
            cfg,
        )
    real_score = model.critic_particle_scores(condition, reference).mean()
    fake_score = model.critic_particle_scores(condition, generated).mean()
    generator = torch.Generator(device=v0.device).manual_seed(int(seed) + 307)
    interpolation_weight = torch.rand(
        (v0.shape[0], v0.shape[1], 1),
        generator=generator,
        device=v0.device,
        dtype=v0.dtype,
    )
    interpolated = (
        interpolation_weight * reference + (1.0 - interpolation_weight) * generated
    ).requires_grad_(True)
    interpolated_score = model.critic_particle_scores(
        condition,
        interpolated,
    )
    gradient = torch.autograd.grad(
        outputs=interpolated_score.sum(),
        inputs=interpolated,
        create_graph=True,
        retain_graph=True,
        only_inputs=True,
    )[0]
    gradient_penalty = gradient.norm(dim=2).sub(1.0).square().mean()
    wasserstein = fake_score - real_score
    loss = wasserstein + float(cfg.wgan_gradient_penalty_weight) * gradient_penalty
    return loss, {
        "critic_loss": float(loss.detach().cpu()),
        "critic_wasserstein": float(wasserstein.detach().cpu()),
        "critic_real_score": float(real_score.detach().cpu()),
        "critic_fake_score": float(fake_score.detach().cpu()),
        "critic_gradient_penalty": float(gradient_penalty.detach().cpu()),
    }


@torch.no_grad()
def _generate_common_collection(
    model: Any,
    collection: EnsembleCollection,
    cfg: CommonGenerativeModelConfig,
    *,
    seed: int,
) -> tuple[torch.Tensor | None, torch.Tensor]:
    model.eval()
    positions: list[torch.Tensor] = []
    velocities: list[torch.Tensor] = []
    chunk_size = max(1, int(cfg.ensemble_batch_size))
    for start in range(0, collection.size, chunk_size):
        stop = min(start + chunk_size, collection.size)
        prediction, diagnostics = model(
            collection.x0[start:stop].to(cfg.device),
            collection.v0[start:stop].to(cfg.device),
            collection.t[start:stop].to(cfg.device),
            cfg,
            seed=seed + 1009 * start,
        )
        velocities.append(prediction.cpu().float())
        if cfg.predict_positions:
            position = diagnostics.get("position_prediction")
            if position is None:
                raise RuntimeError("joint generator did not return positions")
            positions.append(position.cpu().float())
    return (
        torch.cat(positions, dim=0) if positions else None,
        torch.cat(velocities, dim=0),
    )


@torch.no_grad()
def _validation_metrics(
    model: Any,
    collection: EnsembleCollection,
    cfg: CommonGenerativeModelConfig,
    *,
    seed: int,
) -> dict[str, float]:
    position_prediction, prediction = _generate_common_collection(
        model,
        collection,
        cfg,
        seed=seed,
    )
    raw_values: list[float] = []
    normalized_values: list[float] = []
    position_values: list[float] = []
    phase_space_values: list[float] = []
    for position, indices in enumerate(_group_indices(collection)):
        reference = collection.vt.index_select(0, indices).reshape(
            1,
            -1,
            collection.dim,
        )
        generated = prediction.index_select(0, indices).reshape(
            1,
            -1,
            collection.dim,
        )
        initial = collection.v0.index_select(0, indices).reshape(
            1,
            -1,
            collection.dim,
        )
        projection_seed = seed + 7919 * (position + 1)
        raw = _batch_sw(
            generated,
            reference,
            directions=cfg.sw_directions,
            seed=projection_seed,
        ).mean()
        initial_mean = initial.mean(dim=1, keepdim=True)
        scale = (
            (initial - initial_mean)
            .square()
            .sum(dim=2)
            .mean(dim=1)
            .div(collection.dim)
            .clamp_min(float(cfg.min_thermal_scale) ** 2)
            .sqrt()
        )
        normalized = _batch_sw(
            generated / scale.reshape(-1, 1, 1),
            reference / scale.reshape(-1, 1, 1),
            directions=cfg.sw_directions,
            seed=projection_seed,
        ).mean()
        raw_values.append(float(raw.cpu()))
        normalized_values.append(float(normalized.cpu()))
        if cfg.predict_positions:
            if position_prediction is None:
                raise AssertionError("joint validation positions unexpectedly missing")
            joint_loss, joint = _joint_distribution_loss(
                position_prediction.index_select(0, indices),
                collection.xt.index_select(0, indices),
                prediction.index_select(0, indices),
                collection.vt.index_select(0, indices),
                collection.v0.index_select(0, indices),
                cfg,
                seed=projection_seed,
                aggregate_ensembles=True,
            )
            del joint_loss
            position_values.append(float(joint["position_sw"].cpu()))
            phase_space_values.append(float(joint["phase_space_sw"].cpu()))
    raw_mean = sum(raw_values) / len(raw_values)
    normalized_mean = sum(normalized_values) / len(normalized_values)
    position_mean = (
        sum(position_values) / len(position_values) if position_values else 0.0
    )
    phase_space_mean = (
        sum(phase_space_values) / len(phase_space_values) if phase_space_values else 0.0
    )
    return {
        "loss": (
            normalized_mean
            + float(cfg.raw_sw_weight) * raw_mean
            + float(cfg.position_sw_weight) * position_mean
            + float(cfg.joint_phase_space_sw_weight) * phase_space_mean
        ),
        "sw_loss": raw_mean,
        "objective_sw_loss": normalized_mean,
        "position_sw_loss": position_mean,
        "phase_space_sw_loss": phase_space_mean,
    }


def _phase_space_evaluation_state(
    position: torch.Tensor,
    velocity: torch.Tensor,
    initial_velocity: torch.Tensor,
    cfg: CommonGenerativeModelConfig,
) -> torch.Tensor:
    initial_mean, _, initial_scale = _initial_statistics(
        initial_velocity,
        minimum=cfg.min_thermal_scale,
    )
    return torch.cat(
        [
            _periodic_position_state(position, period=cfg.position_period),
            (velocity - initial_mean) / initial_scale,
        ],
        dim=2,
    )


def _joint_candidate_medoid_index(
    candidates: list[torch.Tensor],
    *,
    directions: int,
    seed: int,
) -> int:
    if len(candidates) == 1:
        return 0
    scores: list[float] = []
    for left in range(len(candidates)):
        score = 0.0
        for right in range(len(candidates)):
            if left == right:
                continue
            score += float(
                _batch_sw(
                    candidates[left].unsqueeze(0),
                    candidates[right].unsqueeze(0),
                    directions=directions,
                    seed=seed,
                )[0].cpu()
            )
        scores.append(score)
    return min(range(len(candidates)), key=scores.__getitem__)


def _summarize_joint_rows(rows: list[dict]) -> dict:
    summary = summarize_distribution_rows(rows)
    for key in (
        "position_periodic_sliced_wasserstein",
        "position_periodic_rbf_mmd",
        "joint_phase_space_sliced_wasserstein",
        "joint_phase_space_rbf_mmd",
    ):
        if rows and key in rows[0]:
            values = [float(row[key]) for row in rows]
            summary[f"mean_{key}"] = sum(values) / len(values)
            summary[f"max_{key}"] = max(values)
    for key in (
        "position_support_overlap",
        "position_support_overlap_x1_x2",
        "position_support_overlap_x1_x3",
        "position_support_overlap_x2_x3",
        "position_w1_x1",
        "position_w1_x2",
        "position_w1_x3",
    ):
        values = [
            float(row[key])
            for row in rows
            if key in row and math.isfinite(float(row[key]))
        ]
        if values:
            summary[f"mean_{key}"] = sum(values) / len(values)
            summary[f"min_{key}"] = min(values)
            summary[f"max_{key}"] = max(values)
    return summary


@torch.no_grad()
def _joint_entry_result(
    entry: Any,
    model: Any,
    cfg: CommonGenerativeModelConfig,
    *,
    role: str,
    entry_seed: int,
) -> dict:
    collection = _collection_for_entries(
        [entry],
        max_ensembles=cfg.max_eval_ensembles,
        seed=entry_seed,
    )
    repeat_count = max(1, int(cfg.evaluation_repeats))
    predictions = [
        _generate_common_collection(
            model,
            collection,
            cfg,
            seed=entry_seed + 400003 + 1000003 * repeat,
        )
        for repeat in range(repeat_count)
    ]
    if any(position is None for position, _ in predictions):
        raise RuntimeError("joint evaluation requires position predictions")

    rows: list[dict] = []
    reference_by_time: list[torch.Tensor] = []
    model_by_time: list[torch.Tensor] = []
    reference_position_by_time: list[torch.Tensor] = []
    model_position_by_time: list[torch.Tensor] = []
    times: list[float] = []
    for position_index, time_id in enumerate(
        torch.unique(collection.time_index).sort().values
    ):
        indices = torch.where(collection.time_index == time_id)[0]
        initial_velocity = collection.v0.index_select(0, indices)
        reference_position_block = collection.xt.index_select(0, indices)
        reference_velocity_block = collection.vt.index_select(0, indices)
        candidate_position_blocks = [
            cast(torch.Tensor, position).index_select(0, indices)
            for position, _ in predictions
        ]
        candidate_velocity_blocks = [
            velocity.index_select(0, indices) for _, velocity in predictions
        ]
        candidate_states = [
            _phase_space_evaluation_state(
                position,
                velocity,
                initial_velocity,
                cfg,
            ).reshape(-1, 3 * collection.dim)
            for position, velocity in zip(
                candidate_position_blocks,
                candidate_velocity_blocks,
            )
        ]
        selected = _joint_candidate_medoid_index(
            candidate_states,
            directions=cfg.sw_directions,
            seed=entry_seed + 700001 + position_index,
        )
        generated_position_block = candidate_position_blocks[selected]
        generated_velocity_block = candidate_velocity_blocks[selected]
        reference_position = reference_position_block.reshape(-1, collection.dim)
        generated_position = generated_position_block.reshape(-1, collection.dim)
        reference_velocity = reference_velocity_block.reshape(-1, collection.dim)
        generated_velocity = generated_velocity_block.reshape(-1, collection.dim)

        t_value = float(collection.t[indices[0]])
        row = distribution_row_metrics(
            reference_velocity,
            generated_velocity,
            t=t_value,
            time_idx=position_index,
            reference_kind=f"{role}_distribution",
            evaluation_kind=role,
            seed=entry_seed + position_index,
        )
        reference_position_state = _periodic_position_state(
            reference_position_block,
            period=cfg.position_period,
        ).reshape(-1, 2 * collection.dim)
        generated_position_state = _periodic_position_state(
            generated_position_block,
            period=cfg.position_period,
        ).reshape(-1, 2 * collection.dim)
        reference_phase_space = _phase_space_evaluation_state(
            reference_position_block,
            reference_velocity_block,
            initial_velocity,
            cfg,
        ).reshape(-1, 3 * collection.dim)
        generated_phase_space = _phase_space_evaluation_state(
            generated_position_block,
            generated_velocity_block,
            initial_velocity,
            cfg,
        ).reshape(-1, 3 * collection.dim)
        row.update(
            {
                "role": role,
                "distribution_name": entry.name,
                "distribution_kind": entry.distribution_kind,
                "source_time_idx": int(time_id),
                "dataset_path": str(entry.path),
                "inference_aggregation": (
                    "single_sample"
                    if repeat_count == 1
                    else "joint_target_blind_medoid"
                ),
                "inference_repeats": repeat_count,
                "position_period": float(cfg.position_period),
                "position_periodic_sliced_wasserstein": float(
                    sliced_wasserstein(
                        reference_position_state,
                        generated_position_state,
                        seed=entry_seed + 1009 + position_index,
                    ).cpu()
                ),
                "position_periodic_rbf_mmd": float(
                    rbf_mmd(
                        reference_position_state,
                        generated_position_state,
                        seed=entry_seed + 2003 + position_index,
                    ).cpu()
                ),
                "joint_phase_space_sliced_wasserstein": float(
                    sliced_wasserstein(
                        reference_phase_space,
                        generated_phase_space,
                        seed=entry_seed + 3001 + position_index,
                    ).cpu()
                ),
                "joint_phase_space_rbf_mmd": float(
                    rbf_mmd(
                        reference_phase_space,
                        generated_phase_space,
                        seed=entry_seed + 4001 + position_index,
                    ).cpu()
                ),
            }
        )
        position_w1 = position_coordinate_w1(
            reference_position.numpy(),
            generated_position.numpy(),
            period=cfg.position_period,
        )
        support = spatial_support_overlap(
            reference_position.numpy(),
            generated_position.numpy(),
            period=cfg.position_period,
            bins=32,
        )
        row.update(
            {
                "position_w1_x1": float(position_w1[0]),
                "position_w1_x2": float(position_w1[1]),
                "position_w1_x3": float(position_w1[2]),
                "position_support_overlap": float(support["mean"]),
                "position_support_overlap_x1_x2": float(support["x1_x2"]),
                "position_support_overlap_x1_x3": float(support["x1_x3"]),
                "position_support_overlap_x2_x3": float(support["x2_x3"]),
            }
        )
        rows.append(row)
        reference_by_time.append(reference_velocity)
        model_by_time.append(generated_velocity)
        reference_position_by_time.append(reference_position)
        model_position_by_time.append(generated_position)
        times.append(t_value)
    return {
        "rows": rows,
        "summary": _summarize_joint_rows(rows),
        "reference_by_time": reference_by_time,
        "model_by_time": model_by_time,
        "reference_position_by_time": reference_position_by_time,
        "model_position_by_time": model_position_by_time,
        "times": times,
        "particles_per_ensemble": collection.particles,
    }


def _r42_entry_metadata(entry: Any, *, role: str) -> dict[str, Any]:
    """Best-effort factor/provenance fields for R42-style pair reports."""
    metadata = dict(getattr(entry.dataset, "metadata", {}) or {})
    aliases = {
        "spatial_family": (
            "spatial_family",
            "initial_position_component",
            "position_component",
            "position_family",
            "spatial_kind",
        ),
        "velocity_family": (
            "velocity_family",
            "initial_velocity_component",
            "velocity_component",
            "velocity_family",
            "velocity_kind",
        ),
        "fold": ("fold", "fold_index", "r42_fold"),
        "pair_block": ("pair_block", "r42_pair_block"),
        "pair_id": ("pair_id", "r42_pair_id"),
        "spatial_index": ("spatial_index", "spatial_family_index"),
        "velocity_index": ("velocity_index", "velocity_family_index"),
    }

    def first(names: tuple[str, ...]) -> Any | None:
        for name in names:
            value = metadata.get(name)
            if value not in (None, ""):
                return value
        return None

    out: dict[str, Any] = {"role": role}
    for key, names in aliases.items():
        value = first(names)
        if value not in (None, ""):
            out[key] = value
    if "spatial_family" in out and "velocity_family" in out:
        out.setdefault("pair_id", f"{out['spatial_family']}::{out['velocity_family']}")
    pair_block = out.get("pair_block")
    fold = out.get("fold")
    out["heldout"] = bool(
        role == "test"
        or (
            pair_block is not None and fold is not None and str(pair_block) == str(fold)
        )
    )
    return out


def _filter_learned_plot_times(result: dict) -> dict:
    """Exclude learned model t=0 rows from plot inputs while preserving metrics."""
    rows = list(result.get("rows", []))
    keep = [index for index, row in enumerate(rows) if float(row.get("t", 0.0)) > 0.0]
    if len(keep) == len(rows):
        return result
    filtered = dict(result)
    filtered["rows"] = [rows[index] for index in keep]
    for key in (
        "reference_by_time",
        "model_by_time",
        "reference_position_by_time",
        "model_position_by_time",
        "times",
    ):
        if key in filtered:
            filtered[key] = [filtered[key][index] for index in keep]
    return filtered


def _checkpoint_policy(cfg: CommonGenerativeModelConfig) -> dict[str, Any]:
    policy = (
        "validation_best_restored" if cfg.restore_best_checkpoint else "latest_only"
    )
    return {
        "checkpoint_policy": policy,
        "latest_checkpoint_name": cfg.checkpoint_name,
        "best_checkpoint_enabled": bool(cfg.restore_best_checkpoint),
        "best_checkpoint_name": (
            cfg.best_checkpoint_name if cfg.restore_best_checkpoint else None
        ),
        "restart_policy": "restart_from_manifest_only",
        "optimizer_resume_supported": False,
        "rng_resume_supported": False,
        "partial_checkpoint_resume_supported": False,
    }


def _checkpoint_family(cfg: CommonGenerativeModelConfig) -> str:
    suffix = "_joint_phase_space" if cfg.predict_positions else ""
    if cfg.generation_architecture == "conditional_separate":
        suffix = "_conditional_separate_joint_phase_space"
    return f"common_ensemble_conditioned_{cfg.model_family}{suffix}"


def _save_checkpoint(
    path: Path,
    model: Any,
    generator_optimizer: optim.Optimizer | None,
    critic_optimizer: optim.Optimizer | None,
    cfg: CommonGenerativeModelConfig,
    history: list[dict],
    summary: dict | None = None,
) -> None:
    atomic_torch_save(
        path,
        {
            "model_family": _checkpoint_family(cfg),
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": (
                generator_optimizer.state_dict()
                if generator_optimizer is not None
                else None
            ),
            "critic_optimizer_state_dict": (
                critic_optimizer.state_dict() if critic_optimizer is not None else None
            ),
            "config": asdict(cfg),
            "dim": model.dim,
            "history": history,
            "summary": summary,
        },
    )


def _load_source_checkpoint(
    model: Any,
    cfg: CommonGenerativeModelConfig,
) -> list[dict]:
    if not cfg.source_checkpoint_path:
        return []
    source = Path(cfg.source_checkpoint_path)
    if not source.is_file():
        raise FileNotFoundError(f"source checkpoint does not exist: {source}")
    checkpoint = torch.load(source, map_location=cfg.device, weights_only=False)
    expected = _checkpoint_family(cfg)
    if checkpoint.get("model_family") != expected:
        raise ValueError(
            f"source checkpoint model_family must be {expected!r}, "
            f"got {checkpoint.get('model_family')!r}"
        )
    model.load_state_dict(checkpoint["model_state_dict"])
    return list(checkpoint.get("history") or [])


def _entry_time_group_map(
    collection: EnsembleCollection,
) -> dict[tuple[int, int], torch.Tensor]:
    keys = torch.stack([collection.entry_index, collection.time_index], dim=1)
    groups: dict[tuple[int, int], torch.Tensor] = {}
    for key in torch.unique(keys, dim=0):
        entry = int(key[0])
        time_index = int(key[1])
        indices = torch.where((keys == key).all(dim=1))[0]
        # R89: endpoint targets use the dense grid, but continuity retains
        # the original physical stencil {0, .2, .4, .6, .8, 1}.
        actual_time = collection.t.index_select(0, indices).reshape(-1)[0]
        anchors = actual_time.new_tensor([.2, .4, .6, .8, 1.])
        if torch.min(torch.abs(anchors - actual_time)) > 1e-6:
            continue
        identity = (
            collection.ic_index.index_select(0, indices) * 1000003
            + collection.repeat_index.index_select(0, indices)
        )
        groups[(entry, time_index)] = indices[torch.argsort(identity)]
    return groups


def _distributional_continuity_loss(
    model: CommonParticleGenerator,
    collection: EnsembleCollection,
    groups: dict[tuple[int, int], torch.Tensor],
    cfg: CommonGenerativeModelConfig,
    *,
    seed: int,
) -> tuple[torch.Tensor, dict[str, float]]:
    entries = sorted({entry for entry, _ in groups})
    generator = torch.Generator(device="cpu").manual_seed(int(seed))
    entry = entries[int(torch.randint(len(entries), (1,), generator=generator)[0])]
    time_indices = sorted(time_index for candidate, time_index in groups if candidate == entry)
    interval = int(torch.randint(len(time_indices), (1,), generator=generator)[0])
    right_time_index = time_indices[interval]
    right_indices = groups[(entry, right_time_index)]
    right_x0 = collection.x0.index_select(0, right_indices).to(cfg.device)
    right_v0 = collection.v0.index_select(0, right_indices).to(cfg.device)
    right_reference_x = collection.xt.index_select(0, right_indices).to(cfg.device)
    right_reference_v = collection.vt.index_select(0, right_indices).to(cfg.device)
    right_time = collection.t.index_select(0, right_indices).to(cfg.device)
    device = right_v0.device
    noise_generator = torch.Generator(device=device).manual_seed(int(seed) + 104729)
    noise = torch.randn(
        model.noise_shape(right_v0),
        generator=noise_generator,
        device=device,
        dtype=right_v0.dtype,
    )
    right_position, right_velocity = model.generate_joint_from_noise(
        right_x0,
        right_v0,
        right_time,
        noise,
        cfg,
    )
    if right_position is None:
        raise RuntimeError("distributional continuity requires joint position prediction")

    if interval == 0:
        left_time = right_time.new_zeros(())
        left_position = right_x0
        left_velocity = right_v0
        left_reference_x = right_x0
        left_reference_v = right_v0
    else:
        left_time_index = time_indices[interval - 1]
        left_indices = groups[(entry, left_time_index)]
        if left_indices.numel() != right_indices.numel():
            raise ValueError("continuity interval endpoints have different ensemble counts")
        left_x0 = collection.x0.index_select(0, left_indices).to(device)
        left_v0 = collection.v0.index_select(0, left_indices).to(device)
        left_time_values = collection.t.index_select(0, left_indices).to(device)
        left_time = left_time_values[0]
        left_position, left_velocity = model.generate_joint_from_noise(
            left_x0,
            left_v0,
            left_time_values,
            noise,
            cfg,
        )
        if left_position is None:
            raise RuntimeError("distributional continuity requires joint position prediction")
        left_reference_x = collection.xt.index_select(0, left_indices).to(device)
        left_reference_v = collection.vt.index_select(0, left_indices).to(device)

    modes = _spatial_fourier_modes(
        collection.dim,
        spatial_dims=cfg.distributional_continuity_spatial_dims,
        max_mode=cfg.distributional_continuity_max_mode,
        device=device,
        dtype=right_v0.dtype,
    )

    def moments(position: torch.Tensor, velocity: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return fourier_density_and_flux(
            position,
            velocity,
            modes,
            period=cfg.position_period,
        )

    model_left_density, model_left_flux = moments(left_position, left_velocity)
    model_right_density, model_right_flux = moments(right_position, right_velocity)
    reference_left_density, reference_left_flux = moments(
        left_reference_x,
        left_reference_v,
    )
    reference_right_density, reference_right_flux = moments(
        right_reference_x,
        right_reference_v,
    )
    wavevectors = 2.0 * math.pi * modes / float(cfg.position_period)
    multiplier = wrapped_gaussian_fourier_multiplier(
        modes,
        epsilon=cfg.distributional_continuity_epsilon,
        period=cfg.position_period,
    ).to(device=device, dtype=right_v0.dtype)

    def generator_terms(
        density: torch.Tensor,
        flux: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        streaming = 1j * (flux * wavevectors).sum(dim=1)
        jump = (
            float(cfg.distributional_continuity_jump_rate)
            * (multiplier - 1.0)
            * density
        )
        return streaming + jump, streaming, jump

    model_left_generator, model_left_streaming, model_left_jump = generator_terms(
        model_left_density,
        model_left_flux,
    )
    model_right_generator, model_right_streaming, model_right_jump = generator_terms(
        model_right_density,
        model_right_flux,
    )
    reference_left_generator, reference_left_streaming, reference_left_jump = (
        generator_terms(reference_left_density, reference_left_flux)
    )
    reference_right_generator, reference_right_streaming, reference_right_jump = (
        generator_terms(reference_right_density, reference_right_flux)
    )
    dt = right_time[0] - left_time
    model_residual = (
        model_right_density
        - model_left_density
        - 0.5 * dt * (model_left_generator + model_right_generator)
    )
    reference_residual = (
        reference_right_density
        - reference_left_density
        - 0.5 * dt * (reference_left_generator + reference_right_generator)
    )
    reference_scale = (
        (reference_right_density - reference_left_density).abs()
        + 0.5
        * dt
        * (
            reference_left_streaming.abs()
            + reference_left_jump.abs()
            + reference_right_streaming.abs()
            + reference_right_jump.abs()
        )
    ).clamp_min(float(cfg.distributional_continuity_scale_floor))
    loss = ((model_residual - reference_residual).abs() / reference_scale).square().mean()
    model_scale = (
        (model_right_density - model_left_density).abs()
        + 0.5
        * dt
        * (
            model_left_streaming.abs()
            + model_left_jump.abs()
            + model_right_streaming.abs()
            + model_right_jump.abs()
        )
    ).clamp_min(float(cfg.distributional_continuity_scale_floor))
    return loss, {
        "distributional_continuity_loss": float(loss.detach().cpu()),
        "distributional_continuity_model_normalized": float(
            (model_residual.abs() / model_scale).square().mean().sqrt().detach().cpu()
        ),
        "distributional_continuity_reference_normalized": float(
            (reference_residual.abs() / reference_scale)
            .square()
            .mean()
            .sqrt()
            .detach()
            .cpu()
        ),
        "distributional_continuity_interval": float(interval),
    }


def _train_model(
    cfg: CommonGenerativeModelConfig,
    train: EnsembleCollection,
    validation: EnsembleCollection,
) -> tuple[Any, list[dict]]:
    model: Any
    if cfg.generation_architecture == "conditional_separate":
        model = ConditionalSeparateParticleGenerator(train.dim, cfg).to(cfg.device)
    elif cfg.generation_architecture == "joint":
        model = CommonParticleGenerator(train.dim, cfg).to(cfg.device)
    else:
        raise ValueError(
            "generation_architecture must be 'joint' or 'conditional_separate'"
        )
    history = _load_source_checkpoint(model, cfg)
    run_dir = Path(cfg.run_dir)
    if int(cfg.max_updates) <= 0:
        if not history:
            raise ValueError(
                "max_updates=0 requires a source checkpoint containing history"
            )
        atomic_write_json(run_dir / "history.json", history)
        return model, history
    if history:
        raise ValueError(
            "source_checkpoint_path supports evaluation-only runs; set max_updates=0"
        )

    generator_optimizer = optim.AdamW(
        model.generator_parameters(),
        lr=cfg.lr,
        weight_decay=cfg.weight_decay,
    )
    critic_optimizer = (
        optim.AdamW(
            model.critic.parameters(),
            lr=cfg.critic_lr,
            betas=(0.0, 0.9),
            weight_decay=cfg.weight_decay,
        )
        if (
            model.critic is not None
            and int(cfg.wgan_critic_steps) > 0
            and float(cfg.wgan_adversarial_weight) != 0.0
        )
        else None
    )
    best_path = run_dir / cfg.best_checkpoint_name
    best_validation = math.inf
    started = time.perf_counter()
    batch_generator = torch.Generator(device="cpu").manual_seed(cfg.seed + 911)
    training_groups = _group_indices(train)
    continuity_groups = (
        _entry_time_group_map(train)
        if float(cfg.distributional_continuity_weight) != 0.0
        else {}
    )
    window: list[dict[str, float]] = []

    for step in range(1, int(cfg.max_updates) + 1):
        if cfg.aggregate_training_group:
            group_position = int(
                torch.randint(
                    len(training_groups),
                    (1,),
                    generator=batch_generator,
                )[0]
            )
            indices = training_groups[group_position]
        else:
            indices = torch.randint(
                train.size,
                (int(cfg.ensemble_batch_size),),
                generator=batch_generator,
            )
        x0 = train.x0.index_select(0, indices).to(cfg.device)
        v0 = train.v0.index_select(0, indices).to(cfg.device)
        xt = train.xt.index_select(0, indices).to(cfg.device)
        vt = train.vt.index_select(0, indices).to(cfg.device)
        t = train.t.index_select(0, indices).to(cfg.device)
        model.train()

        critic_metrics: dict[str, float] = {}
        if critic_optimizer is not None:
            for critic_index in range(int(cfg.wgan_critic_steps)):
                critic_optimizer.zero_grad(set_to_none=True)
                critic_loss, critic_metrics = _critic_training_loss(
                    model,
                    x0,
                    v0,
                    vt,
                    t,
                    cfg,
                    xt=xt,
                    seed=cfg.seed + 200003 * step + critic_index,
                )
                critic_loss.backward()
                if cfg.grad_clip_norm is not None:
                    torch.nn.utils.clip_grad_norm_(
                        model.critic.parameters(),
                        float(cfg.grad_clip_norm),
                    )
                critic_optimizer.step()

        generator_optimizer.zero_grad(set_to_none=True)
        if model.critic is not None:
            for parameter in model.critic.parameters():
                parameter.requires_grad_(False)
        synchronize_if_cuda(cfg.device)
        loss, train_metrics = _training_loss(
            model,
            x0,
            v0,
            vt,
            t,
            cfg,
            xt=xt,
            seed=cfg.seed + 100003 * step,
            aggregate_ensembles=cfg.aggregate_training_group,
        )
        continuity_metrics = {
            "distributional_continuity_loss": 0.0,
            "distributional_continuity_model_normalized": 0.0,
            "distributional_continuity_reference_normalized": 0.0,
            "distributional_continuity_interval": -1.0,
        }
        if (
            float(cfg.distributional_continuity_weight) != 0.0
            and step % max(1, int(cfg.distributional_continuity_every)) == 0
        ):
            continuity_loss, continuity_metrics = _distributional_continuity_loss(
                model,
                train,
                continuity_groups,
                cfg,
                seed=cfg.seed + 300007 * step,
            )
            loss = loss + float(cfg.distributional_continuity_weight) * continuity_loss
        train_metrics.update(continuity_metrics)
        train_metrics["loss"] = float(loss.detach().cpu())
        loss.backward()
        if cfg.grad_clip_norm is not None:
            torch.nn.utils.clip_grad_norm_(
                model.generator_parameters(),
                float(cfg.grad_clip_norm),
            )
        generator_optimizer.step()
        if model.critic is not None:
            for parameter in model.critic.parameters():
                parameter.requires_grad_(True)
        synchronize_if_cuda(cfg.device)
        train_metrics.update(critic_metrics)
        window.append(train_metrics)

        if step == 1 or step % int(cfg.eval_every) == 0 or step == int(cfg.max_updates):
            validation_metrics = _validation_metrics(
                model,
                validation,
                cfg,
                seed=cfg.seed + 800003,
            )
            selected_best = (
                cfg.restore_best_checkpoint
                and step >= int(cfg.best_after_step)
                and float(validation_metrics["sw_loss"]) < best_validation
            )
            event = {
                "step": step,
                "elapsed_sec": time.perf_counter() - started,
                # A single update sees one uniformly drawn (distribution, time)
                # group, and groups differ severalfold in intrinsic difficulty,
                # so the last batch is dominated by which group was drawn.  The
                # window mean is the quantity to plot; ``train_recent`` is kept
                # for readers of older histories.
                "train_recent": train_metrics,
                "train_window": _window_mean(window),
                "train_window_spread": _window_spread(window),
                "train_window_updates": len(window),
                "val": validation_metrics,
                "selected_best": selected_best,
            }
            window = []
            history.append(event)
            if selected_best:
                best_validation = float(validation_metrics["sw_loss"])
                _save_checkpoint(
                    best_path,
                    model,
                    generator_optimizer,
                    critic_optimizer,
                    cfg,
                    history,
                )
            _save_checkpoint(
                run_dir / cfg.checkpoint_name,
                model,
                generator_optimizer,
                critic_optimizer,
                cfg,
                history,
            )
            print(
                f"family={cfg.model_family} step={step:06d} "
                f"train_sw={train_metrics['sw_loss']:.6f} "
                f"val_sw={validation_metrics['sw_loss']:.6f}",
                flush=True,
            )

    atomic_write_json(run_dir / "history.json", history)
    if cfg.restore_best_checkpoint and best_path.is_file():
        checkpoint = torch.load(
            best_path,
            map_location=cfg.device,
            weights_only=False,
        )
        model.load_state_dict(checkpoint["model_state_dict"])
    return model, history


WINDOW_SPREAD_METRICS = ("common_objective", "sw_loss", "loss")


def _window_mean(window: list[dict[str, float]]) -> dict[str, float]:
    """Mean of each metric over the updates since the previous evaluation."""
    if not window:
        return {}
    keys = set(window[0])
    for entry in window[1:]:
        keys &= set(entry)
    return {
        key: sum(float(entry[key]) for entry in window) / len(window) for key in keys
    }


def _window_spread(window: list[dict[str, float]]) -> dict[str, list[float]]:
    """Min/max of the plotted metrics, so a curve can carry a batch-noise band."""
    if not window:
        return {}
    spread: dict[str, list[float]] = {}
    for key in WINDOW_SPREAD_METRICS:
        values = [float(entry[key]) for entry in window if key in entry]
        if values:
            spread[key] = [min(values), max(values)]
    return spread


def _mechanism_audit(
    cfg: CommonGenerativeModelConfig | None = None,
) -> dict[str, bool]:
    return {
        "independent_ensemble_reconstruction": True,
        "global_velocity_standardization": True,
        "initial_physical_velocity_statistics": (
            cfg is not None and cfg.initial_velocity_statistics == "physical"
        ),
        "zero_statistics_capacity_control": (
            cfg is not None and cfg.initial_velocity_statistics == "zeros"
        ),
        "learned_permutation_invariant_context": True,
        "periodic_position_embedding": True,
        "predicts_periodic_positions": (
            False if cfg is None else bool(cfg.predict_positions)
        ),
        "generic_time_embedding": True,
        "standard_gaussian_latent": True,
        "exact_ensemble_conservation": (
            True if cfg is None else bool(cfg.conserve_ensemble_moments)
        ),
        "target_conditioned_inference": False,
        "distribution_family_conditioning": False,
        "collision_gate": False,
        "collision_rate": False,
        "local_neighborhood_statistics": False,
        "prescribed_relaxation_path": False,
        "recurrent_kinetic_update": False,
    }


def _plot_joint_entry_result(
    result: dict,
    out_dir: Path,
    *,
    role: str,
    name: str,
    model_label: str,
    position_period: float,
    include_position_phase_scatter: bool,
) -> list[Path]:
    slug = _slug(f"{role}_{name}")
    title = f"Joint common generator: {role}:{name}"
    reference_position = [
        value.numpy() for value in result["reference_position_by_time"]
    ]
    model_position = [value.numpy() for value in result["model_position_by_time"]]
    paths = [
        plot_joint_phase_space_error_curves(
            result["rows"],
            out_dir / f"{slug}_joint_phase_space_error_curves.png",
            title=title,
        ),
        plot_position_marginal_histograms(
            reference_position,
            model_position,
            result["times"],
            out_dir / f"{slug}_position_marginals.png",
            reference_label=f"{role} data",
            model_label=model_label,
            title=title,
            period=position_period,
        ),
        plot_position_support_evolution_scatter(
            reference_position,
            model_position,
            result["times"],
            out_dir / f"{slug}_position_support_evolution_scatter.png",
            reference_label=f"{role} data",
            model_label=model_label,
            title=title,
            period=position_period,
        ),
    ]
    if include_position_phase_scatter:
        paths.append(
            plot_position_phase_scatter(
                reference_position,
                model_position,
                result["times"],
                out_dir / f"{slug}_position_phase_scatter.png",
                reference_label=f"{role} data",
                model_label=model_label,
                title=title,
                period=position_period,
            )
        )
    return paths


def _plot_velocity_entry_result(
    result: dict,
    out_dir: Path,
    *,
    role: str,
    name: str,
    model_label: str,
    fixed_scale: float,
) -> list[Path]:
    slug = _slug(f"{role}_{name}")
    title = f"Velocity diagnostics: {role}:{name}"
    reference = [value.numpy() for value in result["reference_by_time"]]
    generated = [value.numpy() for value in result["model_by_time"]]
    return [
        plot_velocity_marginal_histograms(
            reference,
            generated,
            result["times"],
            out_dir / f"{slug}_velocity_marginals.png",
            reference_label=f"{role} data",
            model_label=model_label,
            title=title,
            fixed_scale=fixed_scale,
        ),
        plot_velocity_phase_scatter(
            reference,
            generated,
            result["times"],
            out_dir / f"{slug}_velocity_phase_scatter.png",
            reference_label=f"{role} data",
            model_label=model_label,
            title=title,
        ),
        plot_true_vs_model_scatter(
            torch.cat(result["reference_by_time"]).numpy(),
            torch.cat(result["model_by_time"]).numpy(),
            out_dir / f"{slug}_true_vs_model_velocity_scatter.png",
            title=title,
        ),
    ]


def _write_readme(
    run_dir: Path,
    cfg: CommonGenerativeModelConfig,
    summary: dict,
) -> Path:
    path = run_dir / "plots" / "README_common_generative_model.md"
    family_descriptions = {
        "implicit_sw": "implicit neural sampler trained by sliced Wasserstein",
        "cvae": "conditional variational autoencoder",
        "wgan": "conditional Wasserstein GAN with gradient penalty",
        "flow_matching": "conditional flow-matching continuous ODE generator",
    }
    conservation_description = (
        "Exact initial-ensemble mean and temperature are restored after generation."
        if cfg.conserve_ensemble_moments
        else (
            "The output remains in the initial ensemble's location-scale "
            "coordinate, but no exact mean/temperature projection is applied."
        )
    )
    output_description = (
        "The generator predicts periodic positions and velocities jointly. "
        "Positions use sine/cosine torus coordinates internally."
        if cfg.predict_positions
        else "The generator predicts velocities only."
    )
    lines = [
        "# Common ensemble-conditioned generative model",
        "",
        f"Run directory: `{run_dir}`",
        f"Family: `{cfg.model_family}` ({family_descriptions[cfg.model_family]})",
        "",
        (
            "The network uses periodic initial-position features, globally "
            "standardized initial velocities, time, a learned DeepSets summary, "
            "and ordinary Gaussian latent noise. "
            + (
                "Initial velocity mean and log thermal scale are also supplied. "
                if cfg.initial_velocity_statistics == "physical"
                else ""
            )
            + f"{conservation_description} "
            f"{output_description} "
            "No distribution label or target sample is used during inference."
        ),
        "",
        "## Objective controls",
        "",
        f"- grouped pooled loss: `{cfg.aggregate_training_group}`",
        "- normalized sliced-Wasserstein weight: `1.0`",
        f"- raw sliced-Wasserstein weight: `{cfg.raw_sw_weight}`",
        f"- soft moment weight: `{cfg.moment_weight}`",
        f"- periodic-position SW weight: `{cfg.position_sw_weight}`",
        f"- joint phase-space SW weight: `{cfg.joint_phase_space_sw_weight}`",
        f"- WGAN adversarial weight: `{cfg.wgan_adversarial_weight}`",
        f"- WGAN critic steps: `{cfg.wgan_critic_steps}`",
        f"- flow-matching weight: `{cfg.flow_matching_weight}`",
        "",
        "## Aggregate summary",
        "",
    ]
    for key, value in summary.items():
        if isinstance(value, (int, float)):
            lines.append(f"- `{key}`: `{float(value):.6f}`")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n")
    return path


def run_common_generative_model_experiment(
    cfg: CommonGenerativeModelConfig,
) -> tuple[dict, list[dict]]:
    if cfg.model_family not in COMMON_GENERATIVE_FAMILIES:
        raise ValueError(f"model_family must be one of {COMMON_GENERATIVE_FAMILIES}")
    if not cfg.distribution_sets:
        raise ValueError("Common generative experiments require distribution_sets")
    resolved_device = resolve_device(cfg.device)
    if resolved_device != cfg.device:
        cfg = CommonGenerativeModelConfig(**(asdict(cfg) | {"device": resolved_device}))
    distribution_sets = cfg.distribution_sets
    if distribution_sets is None:
        raise AssertionError("distribution_sets unexpectedly became None")
    seed_everything(cfg.seed)
    run_dir = Path(cfg.run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    atomic_write_json(run_dir / "config.json", asdict(cfg))

    prepared = prepare_distribution_sets(
        distribution_sets,
        run_dir=run_dir,
        progress=True,
        materialize=True,
        roles=("train", "validation"),
    )
    atomic_write_json(
        run_dir / "distribution_sets_resolved.json",
        prepared.resolved_spec,
    )
    train = _collection_for_entries(
        prepared.role_datasets.get("train", []),
        max_ensembles=cfg.max_train_ensembles,
        seed=cfg.seed + 1000,
    )
    validation_entries = prepared.role_datasets.get("validation", [])
    validation = _collection_for_entries(
        validation_entries or prepared.role_datasets.get("train", []),
        max_ensembles=cfg.max_eval_ensembles,
        seed=cfg.seed + 2000,
    )
    print(
        f"common generator family={cfg.model_family} "
        f"train_ensembles={train.size} validation_ensembles={validation.size} "
        f"N={train.particles} device={cfg.device}",
        flush=True,
    )
    model, history = _train_model(cfg, train, validation)
    validation_curve = plot_training_validation_curve(
        history,
        run_dir / "plots" / "validation_curve.png",
        title=f"{cfg.model_family}: training and validation curves",
    )

    prepared.role_datasets.clear()
    all_rows: list[dict] = []
    summary_entries: list[dict] = []
    paths: list[Path] = [validation_curve]
    plot_dir = run_dir / "plots" / "distribution_sets"
    metrics_dir = run_dir / "distribution_metrics"
    for role_position, role in enumerate(("train", "validation", "test")):
        role_prepared = prepare_distribution_sets(
            distribution_sets,
            run_dir=run_dir,
            progress=True,
            materialize=True,
            roles=(role,),
        )
        for entry_position, entry in enumerate(
            role_prepared.role_datasets.get(role, [])
        ):
            entry_result = (
                _joint_entry_result if cfg.predict_positions else _entry_result
            )
            result = cast(Any, entry_result)(
                entry,
                model,
                cfg,
                role=role,
                entry_seed=(
                    cfg.seed
                    + 10000019 * (role_position + 1)
                    + 100003 * (entry_position + 1)
                ),
            )
            entry_metadata = _r42_entry_metadata(entry, role=role)
            for row in result["rows"]:
                row.update(entry_metadata)
            all_rows.extend(result["rows"])
            summary_entry = {
                "role": role,
                "name": entry.name,
                "path": str(entry.path),
                "distribution_kind": entry.distribution_kind,
                "summary": result["summary"],
                "r42_metadata": entry_metadata,
            }
            summary_entries.append(summary_entry)
            atomic_write_json(
                metrics_dir / f"{role}_{entry.name}.json",
                summary_entry | {"rows": result["rows"]},
            )
            should_plot = role in cfg.plot_distribution_roles
            plot_result = _filter_learned_plot_times(result)
            if should_plot and not plot_result.get("rows"):
                should_plot = False
            if should_plot and cfg.plot_distribution_details:
                paths.extend(
                    _plot_entry_result(
                        plot_result,
                        plot_dir,
                        role=role,
                        name=entry.name,
                        fixed_scale=cfg.fixed_scale,
                        title_prefix=f"Common generator ({cfg.model_family})",
                        model_label=cfg.model_family,
                    )
                )
                if cfg.predict_positions:
                    paths.extend(
                        _plot_joint_entry_result(
                            plot_result,
                            plot_dir,
                            role=role,
                            name=entry.name,
                            model_label=cfg.model_family,
                            position_period=cfg.position_period,
                            include_position_phase_scatter=True,
                        )
                    )
            elif should_plot:
                paths.append(
                    plot_moment_energy_temperature(
                        plot_result["rows"],
                        plot_dir / f"{_slug(role + '_' + entry.name)}"
                        "_moment_energy_temperature.png",
                        title=(
                            f"Common generator ({cfg.model_family}): "
                            f"{role}:{entry.name}"
                        ),
                    )
                )
                if cfg.predict_positions:
                    paths.extend(
                        _plot_joint_entry_result(
                            plot_result,
                            plot_dir,
                            role=role,
                            name=entry.name,
                            model_label=cfg.model_family,
                            position_period=cfg.position_period,
                            include_position_phase_scatter=False,
                        )
                    )
            velocity_should_plot = (
                role in cfg.plot_velocity_distribution_roles
                and bool(plot_result.get("rows"))
                and not (should_plot and cfg.plot_distribution_details)
            )
            if velocity_should_plot:
                paths.extend(
                    _plot_velocity_entry_result(
                        plot_result,
                        plot_dir,
                        role=role,
                        name=entry.name,
                        model_label=cfg.model_family,
                        fixed_scale=cfg.fixed_scale,
                    )
                )
            print(
                f"{role}/{entry.name} "
                f"mean_SW={result['summary']['mean_sliced_wasserstein']:.6f}",
                flush=True,
            )

    aggregate = (
        _summarize_joint_rows(all_rows)
        if cfg.predict_positions
        else summarize_distribution_rows(all_rows)
    )
    atomic_write_json(
        run_dir / "eval_metrics_common_generative_model.json",
        all_rows,
    )
    atomic_write_json(
        run_dir / "density_eval_common_generative_model.json",
        {"summary": aggregate, "rows": all_rows, "config": asdict(cfg)},
    )
    atomic_write_json(
        run_dir / "distribution_set_metrics_common_generative_model_summary.json",
        {"entries": summary_entries},
    )
    if summary_entries:
        paths.extend(
            [
                plot_distribution_summary_bars(
                    summary_entries,
                    plot_dir / "distribution_set_metric_summary_common_generator.png",
                    title=f"Common generator metric summary ({cfg.model_family})",
                ),
                plot_domain_summary_bars(
                    summary_entries,
                    plot_dir / "distribution_set_metric_summary_velocity.png",
                    title=f"Velocity metric summary ({cfg.model_family})",
                    metrics=(
                        ("mean_sliced_wasserstein", "velocity mean SW"),
                        ("mean_rbf_mmd", "velocity mean MMD"),
                        ("mean_l2_error", "mean velocity L2"),
                        ("mean_w1_v1", "mean W1 v1"),
                        ("mean_w1_v2", "mean W1 v2"),
                        ("mean_w1_v3", "mean W1 v3"),
                    ),
                ),
                plot_domain_summary_bars(
                    summary_entries,
                    plot_dir / "distribution_set_metric_summary_position.png",
                    title=f"Position metric summary ({cfg.model_family})",
                    metrics=(
                        (
                            "mean_position_periodic_sliced_wasserstein",
                            "position mean SW",
                        ),
                        ("mean_position_periodic_rbf_mmd", "position mean MMD"),
                        ("mean_position_support_overlap", "position support overlap"),
                        ("mean_position_w1_x1", "mean W1 x1"),
                        ("mean_position_w1_x2", "mean W1 x2"),
                        ("mean_position_w1_x3", "mean W1 x3"),
                    ),
                ),
                plot_domain_summary_bars(
                    summary_entries,
                    plot_dir / "distribution_set_metric_summary_joint.png",
                    title=f"Joint phase-space metric summary ({cfg.model_family})",
                    metrics=(
                        ("mean_joint_phase_space_sliced_wasserstein", "joint mean SW"),
                        ("mean_joint_phase_space_rbf_mmd", "joint mean MMD"),
                    ),
                ),
            ]
        )
    paths.append(_write_readme(run_dir, cfg, aggregate))
    _save_checkpoint(
        run_dir / cfg.checkpoint_name,
        model,
        None,
        None,
        cfg,
        history,
        aggregate,
    )
    write_manifest(
        run_dir,
        run_type="train_common_generative_model",
        cfg=asdict(cfg),
        device=cfg.device,
        data_path=None,
        extra={
            "model_family": _checkpoint_family(cfg),
            "common_generator_family": cfg.model_family,
            "trainable_parameter_count": sum(
                parameter.numel()
                for parameter in model.parameters()
                if parameter.requires_grad
            ),
            "mechanism_audit": _mechanism_audit(cfg),
            "provenance": _checkpoint_policy(cfg),
            "objective_audit": {
                "uniform_distribution_time_groups": cfg.aggregate_training_group,
                "pooled_distribution_group_loss": cfg.aggregate_training_group,
                "normalized_sliced_wasserstein": True,
                "normalized_sliced_wasserstein_weight": 1.0,
                "raw_sliced_wasserstein_weight": cfg.raw_sw_weight,
                "soft_moment_weight": cfg.moment_weight,
                "predict_positions": cfg.predict_positions,
                "position_period": cfg.position_period,
                "periodic_position_sliced_wasserstein_weight": (cfg.position_sw_weight),
                "joint_phase_space_sliced_wasserstein_weight": (
                    cfg.joint_phase_space_sw_weight
                ),
                "cvae_reconstruction_weight": cfg.cvae_reconstruction_weight,
                "cvae_kl_weight": cfg.cvae_kl_weight,
                "wgan_adversarial_weight": cfg.wgan_adversarial_weight,
                "wgan_critic_steps": cfg.wgan_critic_steps,
                "flow_matching_weight": cfg.flow_matching_weight,
                "exact_ensemble_conservation": cfg.conserve_ensemble_moments,
                "validation_checkpoint_selection": cfg.restore_best_checkpoint,
                "same_checkpoint_evaluation_supported": True,
                "checkpoint_policy": _checkpoint_policy(cfg)["checkpoint_policy"],
                "recovery_policy": _checkpoint_policy(cfg)["restart_policy"],
                "partial_optimizer_resume": False,
                "partial_rng_resume": False,
            },
            "evaluation_summary": aggregate,
            "distribution_sets": prepared.resolved_spec,
        },
    )
    return {
        "summary": aggregate,
        "plots": [str(path) for path in paths],
        "run_dir": str(run_dir),
    }, all_rows
