from __future__ import annotations

import math
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import torch
from torch import nn, optim

from boltzmann_approx.data.distribution_sets import (
    NamedBGKDataset,
    prepare_distribution_sets,
)
from boltzmann_approx.evaluation.gmm import (
    distribution_row_metrics,
    summarize_distribution_rows,
)
from boltzmann_approx.plotting.metrics import (
    plot_boltzmann_h_theorem,
    plot_distribution_error_curves,
    plot_distribution_summary_bars,
    plot_moment_energy_temperature,
    plot_training_validation_curve,
    plot_true_vs_model_scatter,
    plot_velocity_marginal_histograms,
    plot_velocity_phase_scatter,
)
from boltzmann_approx.training.checkpoint import write_manifest
from boltzmann_approx.training.relaxation_flow import (
    _differentiable_sliced_wasserstein,
    _slug,
    _temperature,
)
from boltzmann_approx.utils.atomic import atomic_torch_save, atomic_write_json
from boltzmann_approx.utils.device import resolve_device, synchronize_if_cuda
from boltzmann_approx.utils.random import seed_everything


@dataclass(frozen=True)
class ParticleRelaxationNetConfig:
    """Permutation-equivariant stochastic particle BGK generator.

    Independent BGK trajectories must remain separate ensembles.  The model
    therefore evolves batches shaped ``[ensemble, particle, velocity_dim]``
    rather than flattening unrelated trajectories into one particle cloud.

    Each differentiable tau-leap stage:

    1. free-streams particle positions;
    2. computes within-ensemble periodic-kernel moments;
    3. samples a straight-through collision gate; and
    4. refreshes collided velocities from a trainably corrected Maxwellian.

    Velocity inputs are centered and scaled per ensemble and all learned
    velocity corrections are restored in local thermal units.  This makes the
    generator Galilean equivariant and prevents learned corrections from being
    tied to the absolute velocity scale.  Free streaming still couples velocity
    scale to physical time, as it should.
    """

    run_dir: str = "rough/runs/particle_relaxation_net_latest"
    checkpoint_name: str = "model_latest.pt"
    hidden_dim: int = 128
    depth: int = 3
    ensemble_batch_size: int = 16
    max_updates: int = 30000
    eval_every: int = 200
    lr: float = 3e-4
    weight_decay: float = 1e-5
    grad_clip_norm: float | None = 5.0
    simulation_steps: int = 8
    initial_rate: float = 0.2
    nominal_rate: float = 1.0
    min_rate: float = 0.02
    initial_eps: float = 0.12
    nominal_eps: float = 0.06
    min_eps: float = 0.02
    max_eps: float = 0.20
    gate_logit_scale: float = 0.75
    refresh_shift_scale: float = 0.20
    log_std_scale: float = 0.35
    post_shift_scale: float = 0.08
    train_neural_corrections: bool = True
    sampling_scheme: str = "iid"
    conserve_ensemble_moments: bool = False
    aggregate_training_group: bool = True
    min_thermal_scale: float = 1e-3
    sw_directions: int = 64
    moment_weight: float = 0.15
    raw_sw_weight: float = 0.0
    physics_weight: float = 0.002
    correction_weight: float = 0.002
    max_train_ensembles: int = 0
    max_eval_ensembles: int = 0
    evaluation_repeats: int = 1
    adaptive_barycenter_scale_threshold: float = 0.0
    adaptive_barycenter_repeats: int = 5
    adaptive_barycenter_steps: int = 40
    adaptive_barycenter_directions: int = 64
    adaptive_barycenter_lr: float = 0.025
    seed: int = 1234
    device: str = "auto"
    fixed_scale: float = 10.0
    restore_best_checkpoint: bool = True
    best_checkpoint_name: str = "model_best_after_20000.pt"
    best_after_step: int = 20000
    distribution_sets: dict | None = None


@dataclass
class EnsembleCollection:
    x0: torch.Tensor
    v0: torch.Tensor
    xt: torch.Tensor
    vt: torch.Tensor
    t: torch.Tensor
    entry_index: torch.Tensor
    time_index: torch.Tensor
    ic_index: torch.Tensor
    repeat_index: torch.Tensor
    entries: list[NamedBGKDataset]

    @property
    def size(self) -> int:
        return int(self.x0.shape[0])

    @property
    def particles(self) -> int:
        return int(self.x0.shape[1])

    @property
    def dim(self) -> int:
        return int(self.x0.shape[2])


def _inverse_softplus(value: float) -> float:
    value = max(float(value), 1e-8)
    return math.log(math.expm1(value))


def _logit(value: float) -> float:
    value = min(max(float(value), 1e-6), 1.0 - 1e-6)
    return math.log(value / (1.0 - value))


class ParticleRelaxationGenerator(nn.Module):
    def __init__(
        self, dim: int, hidden_dim: int, depth: int, cfg: ParticleRelaxationNetConfig
    ):
        super().__init__()
        self.dim = int(dim)
        # Centered velocity, local/global scale, progress, time, refresh noise,
        # and scale-invariant global second/third/fourth moments.  Absolute
        # positions are intentionally excluded: spatial information enters
        # through translation-invariant within-ensemble kernel moments.
        input_dim = self.dim + 1 + 1 + 1 + self.dim + 3 * self.dim
        layers: list[nn.Module] = []
        last = input_dim
        for _ in range(max(1, int(depth))):
            layers.extend([nn.Linear(last, int(hidden_dim)), nn.SiLU()])
            last = int(hidden_dim)
        # gate logit, refresh mean, refresh log-std, post-collision shift.
        self.head = nn.Linear(last, 1 + 3 * self.dim)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)
        layers.append(self.head)
        self.net = nn.Sequential(*layers)
        if not cfg.train_neural_corrections:
            for parameter in self.net.parameters():
                parameter.requires_grad_(False)

        rate_offset = max(float(cfg.initial_rate) - float(cfg.min_rate), 1e-6)
        self.raw_rate = nn.Parameter(torch.tensor(_inverse_softplus(rate_offset)))
        eps_fraction = (float(cfg.initial_eps) - float(cfg.min_eps)) / max(
            float(cfg.max_eps) - float(cfg.min_eps), 1e-8
        )
        self.raw_eps = nn.Parameter(torch.tensor(_logit(eps_fraction)))

    def effective_rate(self, cfg: ParticleRelaxationNetConfig) -> torch.Tensor:
        return torch.nn.functional.softplus(self.raw_rate) + float(cfg.min_rate)

    def effective_eps(self, cfg: ParticleRelaxationNetConfig) -> torch.Tensor:
        width = float(cfg.max_eps) - float(cfg.min_eps)
        return float(cfg.min_eps) + width * torch.sigmoid(self.raw_eps)

    def _normal_noise(
        self,
        batch_size: int,
        particle_count: int,
        dim: int,
        *,
        generator: torch.Generator,
        device: torch.device,
        dtype: torch.dtype,
        cfg: ParticleRelaxationNetConfig,
    ) -> torch.Tensor:
        if cfg.sampling_scheme == "iid":
            return torch.randn(
                (batch_size, particle_count, dim),
                generator=generator,
                device=device,
                dtype=dtype,
            )
        if cfg.sampling_scheme == "group_stratified":
            total = batch_size * particle_count
            pair_count = (total + 1) // 2
            base = torch.randn(
                (pair_count, dim),
                generator=generator,
                device=device,
                dtype=dtype,
            )
            noise = torch.cat([base, -base], dim=0)[:total]
            permutation = torch.rand(
                total,
                generator=generator,
                device=device,
                dtype=dtype,
            ).argsort()
            return noise.index_select(0, permutation).reshape(
                batch_size,
                particle_count,
                dim,
            )
        if cfg.sampling_scheme != "antithetic_stratified":
            raise ValueError(
                "sampling_scheme must be 'iid', 'group_stratified', or "
                f"'antithetic_stratified', got {cfg.sampling_scheme!r}"
            )
        pair_count = (particle_count + 1) // 2
        base = torch.randn(
            (batch_size, pair_count, dim),
            generator=generator,
            device=device,
            dtype=dtype,
        )
        noise = torch.cat([base, -base], dim=1)[:, :particle_count]
        permutation = torch.rand(
            (batch_size, particle_count),
            generator=generator,
            device=device,
            dtype=dtype,
        ).argsort(dim=1)
        return noise.gather(
            1,
            permutation.unsqueeze(2).expand(-1, -1, dim),
        )

    def _uniform_noise(
        self,
        batch_size: int,
        particle_count: int,
        *,
        generator: torch.Generator,
        device: torch.device,
        dtype: torch.dtype,
        cfg: ParticleRelaxationNetConfig,
    ) -> torch.Tensor:
        if cfg.sampling_scheme == "iid":
            return torch.rand(
                (batch_size, particle_count, 1),
                generator=generator,
                device=device,
                dtype=dtype,
            )
        if cfg.sampling_scheme == "group_stratified":
            total = batch_size * particle_count
            offset = torch.rand(
                (),
                generator=generator,
                device=device,
                dtype=dtype,
            )
            strata = (
                torch.arange(total, device=device, dtype=dtype).add(offset).div(total)
            )
            permutation = torch.rand(
                total,
                generator=generator,
                device=device,
                dtype=dtype,
            ).argsort()
            return strata.index_select(0, permutation).reshape(
                batch_size,
                particle_count,
                1,
            )
        if cfg.sampling_scheme != "antithetic_stratified":
            raise ValueError(
                "sampling_scheme must be 'iid', 'group_stratified', or "
                f"'antithetic_stratified', got {cfg.sampling_scheme!r}"
            )
        offset = torch.rand(
            (batch_size, 1),
            generator=generator,
            device=device,
            dtype=dtype,
        )
        strata = (
            torch.arange(particle_count, device=device, dtype=dtype)
            .unsqueeze(0)
            .add(offset)
            .div(particle_count)
        )
        permutation = torch.rand(
            (batch_size, particle_count),
            generator=generator,
            device=device,
            dtype=dtype,
        ).argsort(dim=1)
        return strata.gather(1, permutation).unsqueeze(2)

    def _local_moments(
        self,
        query_x: torch.Tensor,
        source_x: torch.Tensor,
        source_v: torch.Tensor,
        eps: torch.Tensor,
        cfg: ParticleRelaxationNetConfig,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        displacement = (
            torch.remainder(
                source_x.unsqueeze(1) - query_x.unsqueeze(2) + 0.5,
                1.0,
            )
            - 0.5
        )
        logits = -0.5 * displacement.square().sum(dim=3) / eps.square().clamp_min(1e-8)
        weights = torch.softmax(logits, dim=2)
        local_mean = weights @ source_v
        centered = source_v.unsqueeze(1) - local_mean.unsqueeze(2)
        local_temp = (weights * centered.square().sum(dim=3)).sum(dim=2) / self.dim
        return local_mean, local_temp.clamp_min(float(cfg.min_thermal_scale) ** 2)

    def forward(
        self,
        x0: torch.Tensor,
        v0: torch.Tensor,
        t: torch.Tensor,
        cfg: ParticleRelaxationNetConfig,
        *,
        seed: int,
        straight_through: bool,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        if x0.ndim != 3 or v0.ndim != 3:
            raise ValueError("x0 and v0 must have shape [ensemble, particle, dim]")
        if x0.shape != v0.shape:
            raise ValueError("x0 and v0 must have matching shapes")
        batch_size, particle_count, dim = v0.shape
        if dim != self.dim:
            raise ValueError(f"model dim={self.dim}, received velocity dim={dim}")

        device = v0.device
        dtype = v0.dtype
        generator = torch.Generator(device=device).manual_seed(int(seed))
        steps = max(1, int(cfg.simulation_steps))
        time = t.reshape(batch_size, 1, 1).to(device=device, dtype=dtype)
        dt = time / steps

        initial_mean = v0.mean(dim=1, keepdim=True)
        initial_centered = v0 - initial_mean
        initial_scale = (
            initial_centered.square()
            .sum(dim=2)
            .mean(dim=1, keepdim=True)
            .div(dim)
            .clamp_min(float(cfg.min_thermal_scale) ** 2)
            .sqrt()
            .unsqueeze(2)
        )
        normalized_initial = initial_centered / initial_scale
        context = torch.cat(
            [
                normalized_initial.square().mean(dim=1),
                normalized_initial.pow(3).mean(dim=1),
                normalized_initial.pow(4).mean(dim=1),
            ],
            dim=1,
        ).unsqueeze(1)

        rate = self.effective_rate(cfg).to(dtype=dtype)
        eps = self.effective_eps(cfg).to(dtype=dtype)
        x = x0
        v = v0
        correction_energy = torch.zeros((), device=device, dtype=dtype)
        collision_fraction = torch.zeros((), device=device, dtype=dtype)

        for step in range(steps):
            x = torch.remainder(x + v * dt, 1.0)
            position_noise = self._normal_noise(
                batch_size,
                particle_count,
                dim,
                generator=generator,
                device=device,
                dtype=dtype,
                cfg=cfg,
            )
            query_x = torch.remainder(x + eps * position_noise, 1.0)
            local_mean, local_temp = self._local_moments(
                query_x,
                x,
                v,
                eps,
                cfg,
            )
            local_scale = local_temp.sqrt().unsqueeze(2)
            refresh_noise = self._normal_noise(
                batch_size,
                particle_count,
                dim,
                generator=generator,
                device=device,
                dtype=dtype,
                cfg=cfg,
            )
            progress = torch.full(
                (batch_size, particle_count, 1),
                (step + 0.5) / steps,
                device=device,
                dtype=dtype,
            )
            feature = torch.cat(
                [
                    torch.asinh((v - local_mean) / local_scale),
                    torch.log((local_scale / initial_scale).clamp_min(1e-6)),
                    progress,
                    time.expand(-1, particle_count, -1),
                    refresh_noise,
                    context.expand(-1, particle_count, -1),
                ],
                dim=2,
            )
            raw = self.net(feature)
            gate_delta = float(cfg.gate_logit_scale) * torch.tanh(raw[..., :1])
            refresh_shift = (
                float(cfg.refresh_shift_scale)
                * local_scale
                * torch.tanh(raw[..., 1 : 1 + dim])
            )
            log_std_delta = float(cfg.log_std_scale) * torch.tanh(
                raw[..., 1 + dim : 1 + 2 * dim]
            )
            post_shift = (
                float(cfg.post_shift_scale)
                * local_scale
                * torch.tanh(raw[..., 1 + 2 * dim : 1 + 3 * dim])
            )

            base_probability = (-torch.expm1(-rate * dt)).clamp(1e-5, 1.0 - 1e-5)
            probability = torch.sigmoid(torch.logit(base_probability) + gate_delta)
            uniform = self._uniform_noise(
                batch_size,
                particle_count,
                generator=generator,
                device=device,
                dtype=dtype,
                cfg=cfg,
            )
            hard_gate = (uniform < probability).to(dtype)
            if straight_through:
                gate = hard_gate.detach() - probability.detach() + probability
            else:
                gate = hard_gate

            refresh = (
                local_mean
                + refresh_shift
                + local_scale * torch.exp(log_std_delta) * refresh_noise
                + post_shift
            )
            previous_v = v
            v = (1.0 - gate) * v + gate * refresh
            if cfg.conserve_ensemble_moments:
                previous_mean = previous_v.mean(dim=1, keepdim=True)
                previous_temperature = (
                    (previous_v - previous_mean)
                    .square()
                    .sum(dim=2)
                    .mean(dim=1, keepdim=True)
                    .div(dim)
                    .clamp_min(float(cfg.min_thermal_scale) ** 2)
                    .unsqueeze(2)
                )
                updated_mean = v.mean(dim=1, keepdim=True)
                updated_temperature = (
                    (v - updated_mean)
                    .square()
                    .sum(dim=2)
                    .mean(dim=1, keepdim=True)
                    .div(dim)
                    .clamp_min(float(cfg.min_thermal_scale) ** 2)
                    .unsqueeze(2)
                )
                v = (
                    previous_mean
                    + (v - updated_mean)
                    * (previous_temperature / updated_temperature).sqrt()
                )
            x = torch.where(hard_gate.bool().expand_as(x), query_x, x)
            collision_fraction = collision_fraction + hard_gate.mean() / steps
            correction_energy = (
                correction_energy
                + (
                    gate_delta.square().mean()
                    + (refresh_shift / local_scale).square().mean()
                    + log_std_delta.square().mean()
                    + (post_shift / local_scale).square().mean()
                )
                / steps
            )

        return v, {
            "effective_rate": rate,
            "effective_eps": eps,
            "collision_fraction": collision_fraction,
            "correction_energy": correction_energy,
        }


def _blocks_for_entry(
    entry: NamedBGKDataset,
    entry_index: int,
    *,
    max_ensembles: int,
    seed: int,
) -> list[dict]:
    dataset = entry.dataset
    required = {
        "ic_idx": dataset.ic_idx,
        "rep_idx": dataset.rep_idx,
        "time_idx": dataset.time_idx,
        "particle_idx": dataset.particle_idx,
    }
    missing = [name for name, value in required.items() if value is None]
    if missing:
        raise KeyError(
            "Particle relaxation training requires ensemble identity fields: "
            + ", ".join(missing)
        )

    # Sort once by (time, IC, repeat, particle).  The previous nested-mask
    # implementation repeatedly converted and scanned every identity tensor for
    # each ensemble, which became quadratic-like preprocessing for R42's 156
    # cells.  This preserves the exact historical block order while making the
    # work O(rows log rows).
    time_index = dataset.time_idx.cpu().long()
    ic_index = dataset.ic_idx.cpu().long()
    repeat_index = dataset.rep_idx.cpu().long()
    particle_index = dataset.particle_idx.cpu().long()
    ic_base = int(ic_index.max()) + 1
    repeat_base = int(repeat_index.max()) + 1
    particle_base = int(particle_index.max()) + 1
    group_key = (time_index * ic_base + ic_index) * repeat_base + repeat_index
    sort_key = group_key * particle_base + particle_index
    order = torch.argsort(sort_key)
    sorted_groups = group_key.index_select(0, order)
    boundaries = torch.where(sorted_groups[1:] != sorted_groups[:-1])[0] + 1
    starts = torch.cat([torch.zeros(1, dtype=torch.long), boundaries])
    stops = torch.cat([boundaries, torch.tensor([len(order)], dtype=torch.long)])

    blocks: list[dict] = []
    for start, stop in zip(starts.tolist(), stops.tolist(), strict=True):
        indices = order[start:stop]
        first = int(indices[0])
        blocks.append(
            {
                "x0": dataset.x0.index_select(0, indices).cpu().float(),
                "v0": dataset.v0.index_select(0, indices).cpu().float(),
                "xt": dataset.xt.index_select(0, indices).cpu().float(),
                "vt": dataset.vt.index_select(0, indices).cpu().float(),
                "t": float(dataset.t[first, 0]),
                "entry_index": int(entry_index),
                "time_index": int(time_index[first]),
                "ic_index": int(ic_index[first]),
                "repeat_index": int(repeat_index[first]),
            }
        )
    if max_ensembles > 0 and len(blocks) > int(max_ensembles):
        generator = torch.Generator(device="cpu").manual_seed(int(seed))
        order = torch.randperm(len(blocks), generator=generator)[: int(max_ensembles)]
        blocks = [blocks[int(index)] for index in order]
    return blocks


def _collection_for_entries(
    entries: list[NamedBGKDataset],
    *,
    max_ensembles: int,
    seed: int,
) -> EnsembleCollection:
    blocks: list[dict] = []
    for entry_index, entry in enumerate(entries):
        blocks.extend(
            _blocks_for_entry(
                entry,
                entry_index,
                max_ensembles=max_ensembles,
                seed=seed + 104729 * (entry_index + 1),
            )
        )
    if not blocks:
        raise ValueError("No particle ensembles were prepared")
    particle_counts = {int(block["x0"].shape[0]) for block in blocks}
    dimensions = {int(block["x0"].shape[1]) for block in blocks}
    if len(particle_counts) != 1 or len(dimensions) != 1:
        raise ValueError(
            "Particle relaxation batches require one common N and dimension; "
            f"got N={sorted(particle_counts)}, dimensions={sorted(dimensions)}"
        )
    return EnsembleCollection(
        x0=torch.stack([block["x0"] for block in blocks]),
        v0=torch.stack([block["v0"] for block in blocks]),
        xt=torch.stack([block["xt"] for block in blocks]),
        vt=torch.stack([block["vt"] for block in blocks]),
        t=torch.tensor([block["t"] for block in blocks], dtype=torch.float32),
        entry_index=torch.tensor(
            [block["entry_index"] for block in blocks],
            dtype=torch.long,
        ),
        time_index=torch.tensor(
            [block["time_index"] for block in blocks],
            dtype=torch.long,
        ),
        ic_index=torch.tensor(
            [block["ic_index"] for block in blocks],
            dtype=torch.long,
        ),
        repeat_index=torch.tensor(
            [block["repeat_index"] for block in blocks],
            dtype=torch.long,
        ),
        entries=entries,
    )


def _batch_sw(
    prediction: torch.Tensor,
    target: torch.Tensor,
    *,
    directions: int,
    seed: int,
) -> torch.Tensor:
    generator = torch.Generator(device=prediction.device).manual_seed(int(seed))
    vectors = torch.randn(
        (int(directions), prediction.shape[-1]),
        generator=generator,
        device=prediction.device,
        dtype=prediction.dtype,
    )
    vectors = vectors / vectors.norm(dim=1, keepdim=True).clamp_min(1e-12)
    predicted_projection = prediction @ vectors.T
    target_projection = target @ vectors.T
    return (
        (
            torch.sort(predicted_projection, dim=1).values
            - torch.sort(target_projection, dim=1).values
        )
        .abs()
        .mean(dim=(1, 2))
    )


def _training_loss(
    model: ParticleRelaxationGenerator,
    x0: torch.Tensor,
    v0: torch.Tensor,
    vt: torch.Tensor,
    t: torch.Tensor,
    cfg: ParticleRelaxationNetConfig,
    *,
    seed: int,
    aggregate_ensembles: bool = False,
) -> tuple[torch.Tensor, dict[str, float]]:
    prediction, diagnostics = model(
        x0,
        v0,
        t,
        cfg,
        seed=seed,
        straight_through=True,
    )
    if aggregate_ensembles:
        prediction_for_loss = prediction.reshape(1, -1, prediction.shape[-1])
        target_for_loss = vt.reshape(1, -1, vt.shape[-1])
        initial_for_scale = v0.reshape(1, -1, v0.shape[-1])
    else:
        prediction_for_loss = prediction
        target_for_loss = vt
        initial_for_scale = v0
    initial_centered = initial_for_scale - initial_for_scale.mean(dim=1, keepdim=True)
    scale = (
        initial_centered.square()
        .sum(dim=2)
        .mean(dim=1)
        .div(initial_for_scale.shape[2])
        .clamp_min(float(cfg.min_thermal_scale) ** 2)
        .sqrt()
    )
    normalized_prediction = prediction_for_loss / scale.reshape(-1, 1, 1)
    normalized_target = target_for_loss / scale.reshape(-1, 1, 1)
    normalized_sw = _batch_sw(
        normalized_prediction,
        normalized_target,
        directions=cfg.sw_directions,
        seed=seed + 17,
    ).mean()
    raw_sw = _batch_sw(
        prediction_for_loss,
        target_for_loss,
        directions=cfg.sw_directions,
        seed=seed + 17,
    ).mean()
    mean_error = (
        (
            (prediction_for_loss.mean(dim=1) - target_for_loss.mean(dim=1))
            / scale.reshape(-1, 1)
        )
        .square()
        .sum(dim=1)
        .mean()
    )
    prediction_temperature = (
        prediction_for_loss - prediction_for_loss.mean(dim=1, keepdim=True)
    ).square().sum(dim=2).mean(dim=1) / prediction_for_loss.shape[2]
    target_temperature = (
        target_for_loss - target_for_loss.mean(dim=1, keepdim=True)
    ).square().sum(dim=2).mean(dim=1) / target_for_loss.shape[2]
    temperature_error = (
        ((prediction_temperature - target_temperature) / scale.square()).square().mean()
    )
    moment_loss = mean_error + temperature_error
    physics_loss = (
        torch.log(diagnostics["effective_rate"] / float(cfg.nominal_rate)).square()
        + torch.log(diagnostics["effective_eps"] / float(cfg.nominal_eps)).square()
    )
    loss = (
        normalized_sw
        + float(cfg.moment_weight) * moment_loss
        + float(cfg.raw_sw_weight) * raw_sw
        + float(cfg.physics_weight) * physics_loss
        + float(cfg.correction_weight) * diagnostics["correction_energy"]
    )
    return loss, {
        "loss": float(loss.detach().cpu()),
        "sw_loss": float(raw_sw.detach().cpu()),
        "objective_sw_loss": float(normalized_sw.detach().cpu()),
        "moment_loss": float(moment_loss.detach().cpu()),
        "physics_loss": float(physics_loss.detach().cpu()),
        "correction_loss": float(diagnostics["correction_energy"].detach().cpu()),
        "effective_rate": float(diagnostics["effective_rate"].detach().cpu()),
        "effective_eps": float(diagnostics["effective_eps"].detach().cpu()),
        "collision_fraction": float(diagnostics["collision_fraction"].detach().cpu()),
    }


@torch.no_grad()
def _generate_collection(
    model: ParticleRelaxationGenerator,
    collection: EnsembleCollection,
    cfg: ParticleRelaxationNetConfig,
    *,
    seed: int,
) -> torch.Tensor:
    model.eval()
    outputs: list[torch.Tensor] = []
    chunk_size = max(1, int(cfg.ensemble_batch_size))
    for start in range(0, collection.size, chunk_size):
        stop = min(start + chunk_size, collection.size)
        prediction, _ = model(
            collection.x0[start:stop].to(cfg.device),
            collection.v0[start:stop].to(cfg.device),
            collection.t[start:stop].to(cfg.device),
            cfg,
            seed=seed + 1009 * start,
            straight_through=False,
        )
        outputs.append(prediction.cpu().float())
    return torch.cat(outputs, dim=0)


def _group_indices(collection: EnsembleCollection) -> list[torch.Tensor]:
    keys = torch.stack(
        [collection.entry_index, collection.time_index],
        dim=1,
    )
    groups: list[torch.Tensor] = []
    for key in torch.unique(keys, dim=0):
        groups.append(torch.where((keys == key).all(dim=1))[0])
    return groups


@torch.no_grad()
def _validation_metrics(
    model: ParticleRelaxationGenerator,
    collection: EnsembleCollection,
    cfg: ParticleRelaxationNetConfig,
    *,
    seed: int,
) -> dict[str, float]:
    prediction = _generate_collection(model, collection, cfg, seed=seed)
    raw_values: list[float] = []
    normalized_values: list[float] = []
    for group_position, indices in enumerate(_group_indices(collection)):
        reference = collection.vt.index_select(0, indices).reshape(
            -1,
            collection.dim,
        )
        generated = prediction.index_select(0, indices).reshape(
            -1,
            collection.dim,
        )
        raw = _differentiable_sliced_wasserstein(
            generated,
            reference,
            n_dirs=cfg.sw_directions,
            seed=seed + 7919 * (group_position + 1),
        )
        scale = (
            _temperature(reference).clamp_min(float(cfg.min_thermal_scale) ** 2).sqrt()
        )
        normalized = _differentiable_sliced_wasserstein(
            generated / scale,
            reference / scale,
            n_dirs=cfg.sw_directions,
            seed=seed + 7919 * (group_position + 1),
        )
        raw_values.append(float(raw.cpu()))
        normalized_values.append(float(normalized.cpu()))
    return {
        "loss": sum(normalized_values) / len(normalized_values),
        "sw_loss": sum(raw_values) / len(raw_values),
        "objective_sw_loss": sum(normalized_values) / len(normalized_values),
        "effective_rate": float(model.effective_rate(cfg).detach().cpu()),
        "effective_eps": float(model.effective_eps(cfg).detach().cpu()),
    }


def _save_checkpoint(
    path: Path,
    model: ParticleRelaxationGenerator,
    optimizer,
    cfg: ParticleRelaxationNetConfig,
    history: list[dict],
    summary: dict | None = None,
) -> None:
    atomic_torch_save(
        path,
        {
            "model_family": "particle_equivariant_multistep_bgk_generator",
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": (
                optimizer.state_dict() if optimizer is not None else None
            ),
            "config": asdict(cfg),
            "dim": model.dim,
            "history": history,
            "summary": summary,
        },
    )


def _train_model(
    cfg: ParticleRelaxationNetConfig,
    train: EnsembleCollection,
    validation: EnsembleCollection,
) -> tuple[ParticleRelaxationGenerator, list[dict]]:
    model = ParticleRelaxationGenerator(
        train.dim,
        cfg.hidden_dim,
        cfg.depth,
        cfg,
    ).to(cfg.device)
    optimizer = optim.AdamW(
        [parameter for parameter in model.parameters() if parameter.requires_grad],
        lr=cfg.lr,
        weight_decay=cfg.weight_decay,
    )
    history: list[dict] = []
    run_dir = Path(cfg.run_dir)
    best_path = run_dir / cfg.best_checkpoint_name
    best_validation = math.inf
    started = time.perf_counter()
    batch_generator = torch.Generator(device="cpu").manual_seed(cfg.seed + 911)
    training_groups = _group_indices(train)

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
        vt = train.vt.index_select(0, indices).to(cfg.device)
        t = train.t.index_select(0, indices).to(cfg.device)
        model.train()
        optimizer.zero_grad(set_to_none=True)
        synchronize_if_cuda(cfg.device)
        loss, train_metrics = _training_loss(
            model,
            x0,
            v0,
            vt,
            t,
            cfg,
            seed=cfg.seed + 100003 * step,
            aggregate_ensembles=cfg.aggregate_training_group,
        )
        loss.backward()
        if cfg.grad_clip_norm is not None:
            torch.nn.utils.clip_grad_norm_(
                model.parameters(),
                float(cfg.grad_clip_norm),
            )
        optimizer.step()
        synchronize_if_cuda(cfg.device)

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
                "train_recent": train_metrics,
                "val": validation_metrics,
                "selected_best": selected_best,
            }
            history.append(event)
            if selected_best:
                best_validation = float(validation_metrics["sw_loss"])
                _save_checkpoint(
                    best_path,
                    model,
                    optimizer,
                    cfg,
                    history,
                )
            _save_checkpoint(
                run_dir / cfg.checkpoint_name,
                model,
                optimizer,
                cfg,
                history,
            )
            print(
                f"step={step:06d} "
                f"train_sw={train_metrics['sw_loss']:.6f} "
                f"val_sw={validation_metrics['sw_loss']:.6f} "
                f"rate={validation_metrics['effective_rate']:.4f} "
                f"eps={validation_metrics['effective_eps']:.4f}",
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


def _cloud_thermal_scale(
    cloud: torch.Tensor,
    *,
    minimum: float,
) -> torch.Tensor:
    centered = cloud - cloud.mean(dim=0, keepdim=True)
    return (
        centered.square()
        .sum(dim=1)
        .mean()
        .div(cloud.shape[1])
        .clamp_min(float(minimum) ** 2)
        .sqrt()
    )


def _candidate_medoid(
    candidates: list[torch.Tensor],
    *,
    directions: int,
    seed: int,
) -> torch.Tensor:
    if len(candidates) == 1:
        return candidates[0]
    scores: list[float] = []
    for left in range(len(candidates)):
        score = 0.0
        for right in range(len(candidates)):
            if left == right:
                continue
            score += float(
                _differentiable_sliced_wasserstein(
                    candidates[left],
                    candidates[right],
                    n_dirs=directions,
                    seed=seed,
                ).cpu()
            )
        scores.append(score)
    return candidates[min(range(len(candidates)), key=scores.__getitem__)]


def _sliced_wasserstein_barycenter(
    candidates: list[torch.Tensor],
    *,
    directions: int,
    steps: int,
    lr: float,
    seed: int,
    device: str,
    minimum_scale: float,
) -> torch.Tensor:
    """Return a target-blind empirical SW barycenter of generated clouds."""
    if len(candidates) == 1 or int(steps) <= 0:
        return candidates[0]
    resolved_device = torch.device(device)
    candidate_clouds = [
        candidate.to(device=resolved_device, dtype=torch.float32)
        for candidate in candidates
    ]
    pooled = torch.cat(candidate_clouds, dim=0)
    pooled_mean = pooled.mean(dim=0, keepdim=True)
    pooled_scale = _cloud_thermal_scale(
        pooled,
        minimum=minimum_scale,
    )
    normalized = [
        (candidate - pooled_mean) / pooled_scale for candidate in candidate_clouds
    ]
    generator = torch.Generator(device=resolved_device).manual_seed(int(seed))
    projection_directions = torch.randn(
        (max(1, int(directions)), pooled.shape[1]),
        generator=generator,
        device=resolved_device,
        dtype=pooled.dtype,
    )
    projection_directions = projection_directions / (
        projection_directions.norm(dim=1, keepdim=True).clamp_min(1e-12)
    )
    with torch.no_grad():
        target_quantiles = torch.stack(
            [
                torch.sort(
                    candidate @ projection_directions.T,
                    dim=0,
                ).values
                for candidate in normalized
            ],
            dim=0,
        ).mean(dim=0)
        initial_scores = [
            float(
                (
                    torch.sort(
                        candidate @ projection_directions.T,
                        dim=0,
                    ).values
                    - target_quantiles
                )
                .abs()
                .mean()
                .cpu()
            )
            for candidate in normalized
        ]
        initial = normalized[
            min(
                range(len(normalized)),
                key=initial_scores.__getitem__,
            )
        ].clone()

    with torch.enable_grad():
        barycenter = initial.requires_grad_(True)
        optimizer = optim.Adam([barycenter], lr=float(lr))
        for _ in range(max(0, int(steps))):
            optimizer.zero_grad(set_to_none=True)
            projected = torch.sort(
                barycenter @ projection_directions.T,
                dim=0,
            ).values
            loss = (projected - target_quantiles).abs().mean()
            loss.backward()
            optimizer.step()

    with torch.no_grad():
        barycenter_mean = barycenter.mean(dim=0, keepdim=True)
        barycenter_scale = _cloud_thermal_scale(
            barycenter,
            minimum=minimum_scale,
        )
        normalized_pooled = (pooled - pooled_mean) / pooled_scale
        target_mean = normalized_pooled.mean(dim=0, keepdim=True)
        target_scale = _cloud_thermal_scale(
            normalized_pooled,
            minimum=minimum_scale,
        )
        barycenter = target_mean + (barycenter - barycenter_mean) * (
            target_scale / barycenter_scale
        )
        result = pooled_mean + pooled_scale * barycenter
    return result.detach().cpu().float()


def _entry_result(
    entry: NamedBGKDataset,
    model: ParticleRelaxationGenerator,
    cfg: ParticleRelaxationNetConfig,
    *,
    role: str,
    entry_seed: int,
) -> dict:
    collection = _collection_for_entries(
        [entry],
        max_ensembles=cfg.max_eval_ensembles,
        seed=entry_seed,
    )
    first_time_id = torch.unique(collection.time_index).sort().values[0]
    first_time_indices = torch.where(collection.time_index == first_time_id)[0]
    initial_cloud = collection.v0.index_select(
        0,
        first_time_indices,
    ).reshape(-1, collection.dim)
    initial_scale = float(
        _cloud_thermal_scale(
            initial_cloud,
            minimum=cfg.min_thermal_scale,
        )
    )
    aggregation_mode = getattr(
        cfg,
        "inference_aggregation_mode",
        "adaptive",
    )
    if aggregation_mode not in {"adaptive", "barycenter_all"}:
        raise ValueError(
            "inference_aggregation_mode must be 'adaptive' or "
            f"'barycenter_all', got {aggregation_mode!r}"
        )
    use_sliced_barycenter = int(cfg.adaptive_barycenter_repeats) > 1 and (
        aggregation_mode == "barycenter_all"
        or (
            float(cfg.adaptive_barycenter_scale_threshold) > 0.0
            and initial_scale >= float(cfg.adaptive_barycenter_scale_threshold)
        )
    )
    medoid_repeat_count = max(1, int(cfg.evaluation_repeats))
    repeat_count = (
        max(
            medoid_repeat_count,
            int(cfg.adaptive_barycenter_repeats),
        )
        if use_sliced_barycenter
        else medoid_repeat_count
    )
    predictions = [
        _generate_collection(
            model,
            collection,
            cfg,
            seed=entry_seed + 400003 + 1000003 * repeat,
        )
        for repeat in range(repeat_count)
    ]
    rows: list[dict] = []
    reference_by_time: list[torch.Tensor] = []
    model_by_time: list[torch.Tensor] = []
    times: list[float] = []
    for position, time_id in enumerate(
        torch.unique(collection.time_index).sort().values
    ):
        indices = torch.where(collection.time_index == time_id)[0]
        reference = collection.vt.index_select(0, indices).reshape(
            -1,
            collection.dim,
        )
        candidates = [
            prediction.index_select(0, indices).reshape(
                -1,
                collection.dim,
            )
            for prediction in predictions
        ]
        if use_sliced_barycenter:
            generated = _sliced_wasserstein_barycenter(
                candidates,
                directions=cfg.adaptive_barycenter_directions,
                steps=cfg.adaptive_barycenter_steps,
                lr=cfg.adaptive_barycenter_lr,
                seed=entry_seed + 700001 + position,
                device=cfg.device,
                minimum_scale=cfg.min_thermal_scale,
            )
            inference_aggregation = (
                "target_blind_sliced_barycenter"
                if aggregation_mode == "barycenter_all"
                else "scale_adaptive_sliced_barycenter"
            )
        else:
            generated = _candidate_medoid(
                candidates[:medoid_repeat_count],
                directions=cfg.sw_directions,
                seed=entry_seed + 700001 + position,
            )
            inference_aggregation = (
                "single_sample" if medoid_repeat_count == 1 else "target_blind_medoid"
            )
        t_value = float(collection.t[indices[0]])
        row = distribution_row_metrics(
            reference,
            generated,
            t=t_value,
            time_idx=position,
            reference_kind=f"{role}_distribution",
            evaluation_kind=role,
            seed=entry_seed + position,
        )
        row.update(
            {
                "role": role,
                "distribution_name": entry.name,
                "distribution_kind": entry.distribution_kind,
                "source_time_idx": int(time_id),
                "dataset_path": str(entry.path),
                "initial_thermal_scale": initial_scale,
                "inference_aggregation": inference_aggregation,
                "inference_repeats": (
                    repeat_count if use_sliced_barycenter else medoid_repeat_count
                ),
            }
        )
        rows.append(row)
        reference_by_time.append(reference)
        model_by_time.append(generated)
        times.append(t_value)
    return {
        "rows": rows,
        "summary": summarize_distribution_rows(rows),
        "reference_by_time": reference_by_time,
        "model_by_time": model_by_time,
        "times": times,
        "particles_per_ensemble": collection.particles,
    }


def _plot_entry_result(
    result: dict,
    out_dir: Path,
    *,
    role: str,
    name: str,
    fixed_scale: float,
    title_prefix: str = "Particle BGK generator",
    model_label: str = "particle-equivariant BGK generator",
) -> list[Path]:
    slug = _slug(f"{role}_{name}")
    rows = result["rows"]
    reference = [value.numpy() for value in result["reference_by_time"]]
    generated = [value.numpy() for value in result["model_by_time"]]
    times = result["times"]
    title = f"{title_prefix}: {role}:{name}"
    paths = [
        plot_boltzmann_h_theorem(
            reference,
            generated,
            times,
            out_dir / f"{slug}_boltzmann_h_theorem.png",
            particles_per_ensemble=result["particles_per_ensemble"],
            reference_label=f"{role} data",
            model_label=model_label,
            title=title,
        ),
        plot_distribution_error_curves(
            rows,
            out_dir / f"{slug}_error_curves.png",
            title=title,
        ),
        plot_moment_energy_temperature(
            rows,
            out_dir / f"{slug}_moment_energy_temperature.png",
            title=title,
        ),
        plot_velocity_marginal_histograms(
            reference,
            generated,
            times,
            out_dir / f"{slug}_velocity_marginals.png",
            reference_label=f"{role} data",
            model_label=model_label,
            title=title,
            fixed_scale=fixed_scale,
        ),
        plot_velocity_phase_scatter(
            reference,
            generated,
            times,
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
    return paths


def _write_readme(
    run_dir: Path,
    cfg: ParticleRelaxationNetConfig,
    summary: dict,
) -> Path:
    path = run_dir / "plots" / "README_particle_relaxation_net.md"
    lines = [
        "# Particle-equivariant multi-step BGK generator",
        "",
        f"Run directory: `{run_dir}`",
        f"Simulation steps: `{cfg.simulation_steps}`",
        "",
        (
            "Independent trajectories are evolved as separate particle ensembles. "
            "The model is a trainable stochastic tau-leap BGK generator with "
            "within-ensemble kernel moments and scale/Galilean-equivariant neural "
            "collision corrections."
        ),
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


def run_particle_relaxation_net_experiment(
    cfg: ParticleRelaxationNetConfig,
) -> tuple[dict, list[dict]]:
    if not cfg.distribution_sets:
        raise ValueError("Particle relaxation experiments require distribution_sets")
    resolved_device = resolve_device(cfg.device)
    if resolved_device != cfg.device:
        cfg = ParticleRelaxationNetConfig(**(asdict(cfg) | {"device": resolved_device}))
    seed_everything(cfg.seed)
    run_dir = Path(cfg.run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    atomic_write_json(run_dir / "config.json", asdict(cfg))

    prepared = prepare_distribution_sets(
        cfg.distribution_sets,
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
        f"particle relaxation train_ensembles={train.size} "
        f"validation_ensembles={validation.size} N={train.particles} "
        f"device={cfg.device}",
        flush=True,
    )
    model, history = _train_model(cfg, train, validation)
    validation_curve = plot_training_validation_curve(
        history,
        run_dir / "plots" / "validation_curve.png",
        title="Particle BGK generator: training and validation curves",
    )

    prepared.role_datasets.clear()
    all_rows: list[dict] = []
    summary_entries: list[dict] = []
    paths: list[Path] = [validation_curve]
    plot_dir = run_dir / "plots" / "distribution_sets"
    metrics_dir = run_dir / "distribution_metrics"
    for role_position, role in enumerate(("train", "validation", "test")):
        role_prepared = prepare_distribution_sets(
            cfg.distribution_sets,
            run_dir=run_dir,
            progress=True,
            materialize=True,
            roles=(role,),
        )
        for entry_position, entry in enumerate(
            role_prepared.role_datasets.get(role, [])
        ):
            result = _entry_result(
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
            all_rows.extend(result["rows"])
            summary_entry = {
                "role": role,
                "name": entry.name,
                "path": str(entry.path),
                "distribution_kind": entry.distribution_kind,
                "summary": result["summary"],
            }
            summary_entries.append(summary_entry)
            atomic_write_json(
                metrics_dir / f"{_slug(role + '_' + entry.name)}.json",
                summary_entry | {"rows": result["rows"]},
            )
            paths.extend(
                _plot_entry_result(
                    result,
                    plot_dir,
                    role=role,
                    name=entry.name,
                    fixed_scale=cfg.fixed_scale,
                )
            )
            print(
                f"{role}/{entry.name} "
                f"mean_SW={result['summary']['mean_sliced_wasserstein']:.6f}",
                flush=True,
            )

    aggregate = summarize_distribution_rows(all_rows)
    atomic_write_json(
        run_dir / "eval_metrics_particle_relaxation_net.json",
        all_rows,
    )
    atomic_write_json(
        run_dir / "density_goal_eval_particle_relaxation_net.json",
        {"summary": aggregate, "rows": all_rows, "config": asdict(cfg)},
    )
    atomic_write_json(
        run_dir / "distribution_set_metrics_particle_relaxation_net_summary.json",
        {"entries": summary_entries},
    )
    if summary_entries:
        paths.append(
            plot_distribution_summary_bars(
                summary_entries,
                plot_dir
                / "distribution_set_metric_summary_particle_relaxation_net.png",
                title="Particle BGK generator metric summary",
            )
        )
    paths.append(_write_readme(run_dir, cfg, aggregate))
    _save_checkpoint(
        run_dir / cfg.checkpoint_name,
        model,
        None,
        cfg,
        history,
        aggregate,
    )
    write_manifest(
        run_dir,
        run_type="train_particle_relaxation_net",
        cfg=asdict(cfg),
        device=cfg.device,
        data_path=None,
        extra={
            "model_family": "particle_equivariant_multistep_bgk_generator",
            "trainable_parameter_count": sum(
                parameter.numel()
                for parameter in model.parameters()
                if parameter.requires_grad
            ),
            "effective_rate": float(model.effective_rate(cfg).detach().cpu()),
            "effective_eps": float(model.effective_eps(cfg).detach().cpu()),
            "evaluation_summary": aggregate,
            "distribution_sets": prepared.resolved_spec,
        },
    )
    return {
        "summary": aggregate,
        "plots": [str(path) for path in paths],
        "run_dir": str(run_dir),
    }, all_rows
