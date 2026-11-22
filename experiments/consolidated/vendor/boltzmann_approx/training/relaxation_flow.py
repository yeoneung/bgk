from __future__ import annotations

import math
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import torch
from torch import nn, optim

from boltzmann_approx.data.distribution_sets import NamedBGKDataset, prepare_distribution_sets
from boltzmann_approx.evaluation.gmm import distribution_row_metrics, summarize_distribution_rows
from boltzmann_approx.plotting.metrics import (
    plot_distribution_error_curves,
    plot_distribution_summary_bars,
    plot_moment_energy_temperature,
    plot_training_validation_curve,
    plot_true_vs_model_scatter,
    plot_velocity_marginal_histograms,
    plot_velocity_phase_scatter,
)
from boltzmann_approx.training.checkpoint import write_manifest
from boltzmann_approx.training.relaxation import _local_streaming_moments, _select_time_indices
from boltzmann_approx.utils.atomic import atomic_torch_save, atomic_write_json
from boltzmann_approx.utils.device import resolve_device, synchronize_if_cuda
from boltzmann_approx.utils.random import seed_everything


@dataclass(frozen=True)
class RelaxationFlowConfig:
    """Non-MDN trained sampler using relaxation sampling as a base law.

    This model is a generic neural residual transport, not a mixture density
    network.  It first samples z from a relaxation-style base distribution and
    then applies a learned residual map

        v_model = z + residual_scale * tanh(g_theta(features, z)).

    Training uses distributional losses (sliced-Wasserstein + moments) rather
    than likelihood.  The relaxation bias enters through the base sample z and
    local-moment features; the output density is not parameterized as an MDN.
    """

    run_dir: str = "rough/runs/relaxation_flow_latest"
    checkpoint_name: str = "model_latest.pt"
    hidden_dim: int = 128
    depth: int = 3
    batch_size: int = 2048
    max_updates: int = 600
    eval_every: int = 100
    lr: float = 5e-4
    weight_decay: float = 1e-5
    grad_clip_norm: float | None = 10.0
    base_alpha: float = 0.3
    local_eps: float = 0.12
    local_chunk_size: int = 512
    residual_scale: float = 0.08
    transport_mode: str = "absolute"
    normalized_loss: bool = False
    equivariant_min_scale: float = 0.05
    sw_directions: int = 48
    moment_weight: float = 0.2
    residual_weight: float = 0.05
    max_train_per_time: int = 2500
    max_eval_per_time: int = 2500
    seed: int = 1234
    device: str = "auto"
    fixed_scale: float = 10.0
    restore_best_checkpoint: bool = False
    best_checkpoint_name: str = "model_best.pt"
    best_after_step: int = 0
    distribution_sets: dict | None = None


@dataclass
class FeatureBlock:
    role: str
    name: str
    distribution_kind: str | None
    path: str
    source_time_idx: int
    t: float
    x0: torch.Tensor
    v0: torch.Tensor
    vt: torch.Tensor
    local_mean: torch.Tensor
    local_temp: torch.Tensor
    features_static: torch.Tensor


class RelaxationResidualTransport(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int, depth: int, dim: int = 3):
        super().__init__()
        layers: list[nn.Module] = []
        last = int(input_dim)
        for _ in range(max(1, int(depth))):
            layers.append(nn.Linear(last, hidden_dim))
            layers.append(nn.SiLU())
            last = hidden_dim
        final = nn.Linear(last, dim)
        # Initialize as exact base relaxation sampler: residual = 0.
        nn.init.zeros_(final.weight)
        nn.init.zeros_(final.bias)
        layers.append(final)
        self.net = nn.Sequential(*layers)
        self.dim = int(dim)

    def forward(
        self,
        batch: dict[str, torch.Tensor],
        base_sample: torch.Tensor,
        cfg: RelaxationFlowConfig,
        *,
        t: float,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        inp, output_scale = _transport_input(batch, base_sample, cfg, t=t)
        raw = self.net(inp)
        residual = float(cfg.residual_scale) * output_scale * torch.tanh(raw)
        return base_sample + residual, residual


def _normalized_transport_mode(cfg: RelaxationFlowConfig) -> str:
    return str(cfg.transport_mode).lower().replace("-", "_")


def _transport_input(
    batch: dict[str, torch.Tensor],
    base_sample: torch.Tensor,
    cfg: RelaxationFlowConfig,
    *,
    t: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Build either the legacy absolute or a scale/Galilean-equivariant input.

    In equivariant mode, velocities are centered by the local mean and divided
    by the local thermal scale.  Positions use periodic Fourier features and
    the output correction is restored to physical units with the same scale.
    Consequently, translating every velocity by ``c`` and scaling centered
    velocities by ``s`` translates/scales the generated sample in exactly the
    same way.
    """

    mode = _normalized_transport_mode(cfg)
    if mode == "absolute":
        ones = torch.ones(
            (base_sample.shape[0], 1),
            dtype=base_sample.dtype,
            device=base_sample.device,
        )
        return torch.cat([batch["features_static"], base_sample], dim=1), ones
    if mode != "scale_equivariant":
        raise ValueError(
            "transport_mode must be 'absolute' or 'scale_equivariant', "
            f"got {cfg.transport_mode!r}"
        )

    local_scale = (
        batch["local_temp"]
        .clamp_min(float(cfg.equivariant_min_scale) ** 2)
        .sqrt()
        .reshape(-1, 1)
    )
    centered_v0 = torch.asinh((batch["v0"] - batch["local_mean"]) / local_scale)
    centered_base = torch.asinh((base_sample - batch["local_mean"]) / local_scale)
    phase = 2.0 * math.pi * batch["x0"]
    t_feature = torch.full(
        (base_sample.shape[0], 1),
        float(t),
        dtype=base_sample.dtype,
        device=base_sample.device,
    )
    survival = torch.full_like(
        t_feature,
        math.exp(-max(float(cfg.base_alpha), 0.0) * max(float(t), 0.0)),
    )
    inp = torch.cat(
        [
            torch.sin(phase),
            torch.cos(phase),
            t_feature,
            survival,
            centered_v0,
            centered_base,
            centered_v0.norm(dim=1, keepdim=True),
            centered_base.norm(dim=1, keepdim=True),
        ],
        dim=1,
    )
    return inp, local_scale


def _slug(value: str) -> str:
    return "".join(ch if ch.isalnum() else "_" for ch in value.lower()).strip("_") or "distribution"


def _expected_truncated_exponential_time(t: float, alpha: float) -> float:
    if t <= 0.0 or alpha <= 0.0:
        return 0.0
    z = alpha * t
    if abs(z) < 1e-5:
        return 0.5 * t
    denom = max(1.0 - math.exp(-z), 1e-12)
    return max(0.0, min(t, (1.0 / alpha) - (t * math.exp(-z) / denom)))


def _make_static_features(x0: torch.Tensor, v0: torch.Tensor, tval: float, cfg: RelaxationFlowConfig) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    x0 = x0.cpu().float()
    v0 = v0.cpu().float()
    s_val = _expected_truncated_exponential_time(float(tval), float(cfg.base_alpha))
    collision_s = torch.full((x0.shape[0],), s_val, dtype=torch.float32)
    query_x = (x0 + v0 * collision_s.reshape(-1, 1)) % 1.0
    local_mean, local_temp = _local_streaming_moments(
        query_x,
        collision_s,
        x0,
        v0,
        eps=cfg.local_eps,
        chunk_size=cfg.local_chunk_size,
    )
    tcol = torch.full((x0.shape[0], 1), float(tval), dtype=torch.float32)
    survival_prob = torch.full((x0.shape[0], 1), math.exp(-float(cfg.base_alpha) * float(tval)), dtype=torch.float32)
    log_temp = torch.log(local_temp.clamp_min(1e-6)).reshape(-1, 1)
    residual = v0 - local_mean
    features = torch.cat(
        [
            x0,
            v0,
            tcol,
            local_mean,
            log_temp,
            residual,
            residual.norm(dim=1, keepdim=True),
            survival_prob,
        ],
        dim=1,
    )
    return features.float(), local_mean.float(), local_temp.float()


def _relaxation_base_sample(
    v0: torch.Tensor,
    local_mean: torch.Tensor,
    local_temp: torch.Tensor,
    t: float,
    cfg: RelaxationFlowConfig,
    *,
    seed: int,
) -> torch.Tensor:
    device = v0.device
    generator = torch.Generator(device=device).manual_seed(int(seed))
    n, dim = v0.shape
    survival_prob = math.exp(-max(float(cfg.base_alpha), 0.0) * max(float(t), 0.0))
    survives = torch.rand((n, 1), generator=generator, device=device) < survival_prob
    noise = torch.randn((n, dim), generator=generator, device=device)
    refresh = local_mean + noise * local_temp.clamp_min(1e-6).sqrt().reshape(-1, 1)
    return torch.where(survives, v0, refresh)


def _block_from_indices(entry: NamedBGKDataset, idx: torch.Tensor, source_ti: int, tval: float, role: str, cfg: RelaxationFlowConfig) -> FeatureBlock:
    idx = idx.cpu().long()
    x0 = entry.dataset.x0.index_select(0, idx).cpu().float()
    v0 = entry.dataset.v0.index_select(0, idx).cpu().float()
    vt = entry.dataset.vt.index_select(0, idx).cpu().float()
    features_static, local_mean, local_temp = _make_static_features(x0, v0, tval, cfg)
    return FeatureBlock(
        role=role,
        name=entry.name,
        distribution_kind=entry.distribution_kind,
        path=str(entry.path),
        source_time_idx=int(source_ti),
        t=float(tval),
        x0=x0,
        v0=v0,
        vt=vt,
        local_mean=local_mean,
        local_temp=local_temp,
        features_static=features_static,
    )


def _blocks_for_entry(entry: NamedBGKDataset, role: str, cfg: RelaxationFlowConfig, *, max_per_time: int, seed_offset: int) -> list[FeatureBlock]:
    return [_block_from_indices(entry, idx, source_ti, tval, role, cfg) for source_ti, tval, idx in _select_time_indices(entry.dataset, max_per_time, cfg.seed + seed_offset)]


def _to_device_block(block: FeatureBlock, device: str, indices: torch.Tensor | None = None) -> dict[str, torch.Tensor]:
    keys = ["features_static", "x0", "v0", "vt", "local_mean", "local_temp"]
    out = {}
    for key in keys:
        val = getattr(block, key)
        if indices is not None:
            val = val.index_select(0, indices.cpu().long())
        out[key] = val.to(device)
    return out


def _sample_batch_indices(n: int, batch_size: int, device: str, seed: int) -> torch.Tensor:
    generator = torch.Generator(device="cpu").manual_seed(int(seed))
    if n <= batch_size:
        return torch.arange(n, dtype=torch.long)
    return torch.randperm(n, generator=generator)[:batch_size].long()


def _random_directions(dim: int, count: int, device: torch.device, seed: int) -> torch.Tensor:
    generator = torch.Generator(device=device).manual_seed(int(seed))
    dirs = torch.randn((int(count), dim), generator=generator, device=device)
    return dirs / dirs.norm(dim=1, keepdim=True).clamp_min(1e-12)


def _differentiable_sliced_wasserstein(x: torch.Tensor, y: torch.Tensor, *, n_dirs: int, seed: int) -> torch.Tensor:
    dirs = _random_directions(x.shape[1], n_dirs, x.device, seed)
    xp = x @ dirs.T
    yp = y @ dirs.T
    xs = torch.sort(xp, dim=0).values
    ys = torch.sort(yp, dim=0).values
    return torch.mean(torch.abs(xs - ys))


def _temperature(x: torch.Tensor) -> torch.Tensor:
    centered = x - x.mean(dim=0, keepdim=True)
    return centered.square().sum(dim=1).mean() / x.shape[1]


def _loss(model: RelaxationResidualTransport, batch: dict[str, torch.Tensor], cfg: RelaxationFlowConfig, *, step_seed: int, t: float) -> tuple[torch.Tensor, dict[str, float]]:
    base = _relaxation_base_sample(batch["v0"], batch["local_mean"], batch["local_temp"], t, cfg, seed=step_seed)
    pred, residual = model(batch, base, cfg, t=t)
    sw = _differentiable_sliced_wasserstein(
        pred,
        batch["vt"],
        n_dirs=cfg.sw_directions,
        seed=step_seed + 17,
    )
    reference_scale = _temperature(batch["vt"]).detach().clamp_min(
        float(cfg.equivariant_min_scale) ** 2
    ).sqrt()
    if cfg.normalized_loss:
        objective_sw = _differentiable_sliced_wasserstein(
            pred / reference_scale,
            batch["vt"] / reference_scale,
            n_dirs=cfg.sw_directions,
            seed=step_seed + 17,
        )
        mean_loss = (
            (pred.mean(dim=0) - batch["vt"].mean(dim=0)) / reference_scale
        ).square().sum()
        temp_loss = (
            (_temperature(pred) - _temperature(batch["vt"]))
            / reference_scale.square()
        ).square()
    else:
        objective_sw = sw
        mean_loss = (pred.mean(dim=0) - batch["vt"].mean(dim=0)).square().sum()
        temp_loss = (_temperature(pred) - _temperature(batch["vt"])).square()
    moment_loss = mean_loss + temp_loss
    if str(cfg.transport_mode).lower().replace("-", "_") == "scale_equivariant":
        local_scale = (
            batch["local_temp"]
            .clamp_min(float(cfg.equivariant_min_scale) ** 2)
            .sqrt()
            .reshape(-1, 1)
        )
        residual_loss = (residual / local_scale).square().mean()
    else:
        residual_loss = residual.square().mean()
    loss = (
        objective_sw
        + cfg.moment_weight * moment_loss
        + cfg.residual_weight * residual_loss
    )
    metrics = {
        "loss": float(loss.detach().cpu()),
        "sw_loss": float(sw.detach().cpu()),
        "objective_sw_loss": float(objective_sw.detach().cpu()),
        "moment_loss": float(moment_loss.detach().cpu()),
        "residual_loss": float(residual_loss.detach().cpu()),
        "mean_residual_norm": float(residual.norm(dim=1).mean().detach().cpu()),
    }
    return loss, metrics


def _average_metrics(rows: list[dict[str, float]]) -> dict[str, float]:
    if not rows:
        return {}
    return {k: sum(float(r[k]) for r in rows) / len(rows) for k in rows[0]}


@torch.no_grad()
def _eval_loss(model: RelaxationResidualTransport, blocks: list[FeatureBlock], cfg: RelaxationFlowConfig, *, seed_offset: int) -> dict[str, float]:
    model.eval()
    rows: list[dict[str, float]] = []
    for bi, block in enumerate(blocks):
        idx = _sample_batch_indices(block.vt.shape[0], cfg.batch_size, cfg.device, cfg.seed + seed_offset + bi)
        batch = _to_device_block(block, cfg.device, idx)
        _, metrics = _loss(model, batch, cfg, step_seed=cfg.seed + seed_offset + 1009 * bi, t=block.t)
        rows.append(metrics)
    return _average_metrics(rows)


def _save_checkpoint(path: Path, model: RelaxationResidualTransport, optimizer, cfg: RelaxationFlowConfig, history: list[dict], summary: dict | None = None) -> None:
    first_linear = next((m for m in model.net if isinstance(m, nn.Linear)), None)
    atomic_torch_save(
        path,
        {
            "model_family": (
                "scale_equivariant_relaxation_transport"
                if str(cfg.transport_mode).lower().replace("-", "_")
                == "scale_equivariant"
                else "relaxation_residual_transport"
            ),
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict() if optimizer is not None else None,
            "config": asdict(cfg),
            "input_dim": int(first_linear.in_features) if first_linear is not None else None,
            "history": history,
            "summary": summary,
        },
    )


def _train_model(cfg: RelaxationFlowConfig, train_blocks: list[FeatureBlock], val_blocks: list[FeatureBlock]) -> tuple[RelaxationResidualTransport, list[dict]]:
    first_batch = _to_device_block(train_blocks[0], "cpu")
    first_input, _ = _transport_input(
        first_batch,
        first_batch["v0"],
        cfg,
        t=train_blocks[0].t,
    )
    input_dim = int(first_input.shape[1])
    model = RelaxationResidualTransport(input_dim=input_dim, hidden_dim=cfg.hidden_dim, depth=cfg.depth, dim=int(train_blocks[0].v0.shape[1])).to(cfg.device)
    optimizer = optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    history: list[dict] = []
    run_dir = Path(cfg.run_dir)
    started = time.perf_counter()
    n_blocks = len(train_blocks)
    best_validation_sw = math.inf
    best_checkpoint_path = run_dir / cfg.best_checkpoint_name
    for step in range(1, cfg.max_updates + 1):
        block = train_blocks[(step - 1) % n_blocks]
        idx = _sample_batch_indices(block.vt.shape[0], cfg.batch_size, cfg.device, cfg.seed + 13 * step)
        batch = _to_device_block(block, cfg.device, idx)
        model.train()
        optimizer.zero_grad(set_to_none=True)
        synchronize_if_cuda(cfg.device)
        loss, train_metrics = _loss(model, batch, cfg, step_seed=cfg.seed + 100000 + step, t=block.t)
        loss.backward()
        if cfg.grad_clip_norm is not None:
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip_norm)
        optimizer.step()
        synchronize_if_cuda(cfg.device)
        if step == 1 or step % cfg.eval_every == 0 or step == cfg.max_updates:
            val_metrics = _eval_loss(model, val_blocks or train_blocks, cfg, seed_offset=200000 + step)
            selected_best = (
                cfg.restore_best_checkpoint
                and step >= int(cfg.best_after_step)
                and float(val_metrics["sw_loss"]) < best_validation_sw
            )
            event = {
                "step": step,
                "elapsed_sec": time.perf_counter() - started,
                "train_recent": train_metrics,
                "val": val_metrics,
                "selected_best": selected_best,
            }
            history.append(event)
            if selected_best:
                best_validation_sw = float(val_metrics["sw_loss"])
                _save_checkpoint(
                    best_checkpoint_path,
                    model,
                    optimizer,
                    cfg,
                    history,
                )
            print(
                f"step={step:06d} train_sw={train_metrics['sw_loss']:.6f} val_sw={val_metrics['sw_loss']:.6f} "
                f"resid={val_metrics['mean_residual_norm']:.5f}",
                flush=True,
            )
            _save_checkpoint(run_dir / cfg.checkpoint_name, model, optimizer, cfg, history)
    atomic_write_json(run_dir / "history.json", history)
    if cfg.restore_best_checkpoint and best_checkpoint_path.is_file():
        checkpoint = torch.load(
            best_checkpoint_path,
            map_location=cfg.device,
            weights_only=False,
        )
        model.load_state_dict(checkpoint["model_state_dict"])
    return model, history


@torch.no_grad()
def _sample_model(model: RelaxationResidualTransport, block: FeatureBlock, cfg: RelaxationFlowConfig, *, seed: int) -> torch.Tensor:
    device = torch.device(cfg.device)
    batch = _to_device_block(block, cfg.device)
    base = _relaxation_base_sample(batch["v0"], batch["local_mean"], batch["local_temp"], block.t, cfg, seed=seed)
    pred, _ = model(batch, base, cfg, t=block.t)
    return pred.cpu().float()


def _plot_entry_result(result: dict, out_dir: Path, *, role: str, name: str, model_label: str, fixed_scale: float) -> list[Path]:
    slug = _slug(f"{role}_{name}")
    rows = result["rows"]
    ref_by_time = [x.numpy() for x in result["reference_by_time"]]
    model_by_time = [x.numpy() for x in result["model_by_time"]]
    times = result["times"]
    paths: list[Path] = []
    paths.append(plot_distribution_error_curves(rows, out_dir / f"{slug}_error_curves.png", title=f"Relaxation residual transport errors: {role}:{name}"))
    paths.append(plot_moment_energy_temperature(rows, out_dir / f"{slug}_moment_energy_temperature.png", title=f"Relaxation residual transport moments: {role}:{name}"))
    paths.append(
        plot_velocity_marginal_histograms(
            ref_by_time,
            model_by_time,
            times,
            out_dir / f"{slug}_velocity_marginals.png",
            reference_label=f"{role} data",
            model_label=model_label,
            title=f"Velocity marginals: {role}:{name}",
            fixed_scale=fixed_scale,
        )
    )
    paths.append(
        plot_velocity_phase_scatter(
            ref_by_time,
            model_by_time,
            times,
            out_dir / f"{slug}_velocity_phase_scatter.png",
            reference_label=f"{role} data",
            model_label=model_label,
            title=f"Velocity phase scatter: {role}:{name}",
        )
    )
    paths.append(
        plot_true_vs_model_scatter(
            torch.cat(result["reference_by_time"], dim=0).numpy(),
            torch.cat(result["model_by_time"], dim=0).numpy(),
            out_dir / f"{slug}_true_vs_model_velocity_scatter.png",
            title=f"Reference vs relaxation residual transport velocity: {role}:{name}",
        )
    )
    return paths


def _evaluate_entry(entry: NamedBGKDataset, model: RelaxationResidualTransport, cfg: RelaxationFlowConfig, *, role: str) -> dict:
    rows: list[dict] = []
    reference_by_time: list[torch.Tensor] = []
    model_by_time: list[torch.Tensor] = []
    times: list[float] = []
    blocks = _blocks_for_entry(entry, role, cfg, max_per_time=cfg.max_eval_per_time, seed_offset=9000)
    for pos, block in enumerate(blocks):
        sample = _sample_model(model, block, cfg, seed=cfg.seed + 14009 * (pos + 1) + 23 * int(block.source_time_idx))
        row = distribution_row_metrics(
            block.vt,
            sample,
            t=block.t,
            time_idx=pos,
            reference_kind=f"{role}_distribution",
            evaluation_kind=role,
            seed=cfg.seed + pos,
        )
        row["role"] = role
        row["distribution_name"] = entry.name
        row["distribution_kind"] = entry.distribution_kind
        row["source_time_idx"] = int(block.source_time_idx)
        row["dataset_path"] = str(entry.path)
        rows.append(row)
        reference_by_time.append(block.vt)
        model_by_time.append(sample)
        times.append(block.t)
    return {
        "rows": rows,
        "summary": summarize_distribution_rows(rows),
        "reference_by_time": reference_by_time,
        "model_by_time": model_by_time,
        "times": times,
    }


def _write_readme(run_dir: Path, cfg: RelaxationFlowConfig, summary: dict) -> Path:
    out = run_dir / "plots" / "README_relaxation_flow.md"
    lines = [
        "# Relaxation residual transport experiment",
        "",
        f"Run directory: `{run_dir}`",
        f"Base alpha: `{cfg.base_alpha}`",
        f"Local eps: `{cfg.local_eps}`",
        f"Residual scale: `{cfg.residual_scale}`",
        f"Transport mode: `{cfg.transport_mode}`",
        f"Normalized loss: `{cfg.normalized_loss}`",
        "",
        "This is a non-MDN trained neural sampler.  It samples a relaxation base `z` and learns a residual transport `v=z+r_theta(z,features)` using sliced-Wasserstein and moment losses.  In `scale_equivariant` mode the learned correction is Galilean- and scale-equivariant.",
        "",
        "## Aggregate summary",
        "",
    ]
    for key, value in summary.items():
        try:
            lines.append(f"- `{key}`: `{float(value):.6f}`")
        except Exception:
            pass
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines) + "\n")
    print(out)
    return out


def run_relaxation_flow_experiment(cfg: RelaxationFlowConfig) -> tuple[dict, list[dict]]:
    if not cfg.distribution_sets:
        raise ValueError("Relaxation flow experiments currently require distribution_sets")
    resolved_device = resolve_device(cfg.device)
    if resolved_device != cfg.device:
        cfg = RelaxationFlowConfig(**(asdict(cfg) | {"device": resolved_device}))
    seed_everything(cfg.seed)
    run_dir = Path(cfg.run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    atomic_write_json(run_dir / "config.json", asdict(cfg))

    prepared = prepare_distribution_sets(cfg.distribution_sets, run_dir=run_dir, progress=True, materialize=True, roles=("train", "validation"))
    atomic_write_json(run_dir / "distribution_sets_resolved.json", prepared.resolved_spec)
    train_blocks: list[FeatureBlock] = []
    val_blocks: list[FeatureBlock] = []
    for entry in prepared.role_datasets.get("train", []):
        train_blocks.extend(_blocks_for_entry(entry, "train", cfg, max_per_time=cfg.max_train_per_time, seed_offset=1000))
    for entry in prepared.role_datasets.get("validation", []):
        val_blocks.extend(_blocks_for_entry(entry, "validation", cfg, max_per_time=cfg.max_train_per_time, seed_offset=2000))
    if not val_blocks:
        val_blocks = train_blocks
    print(
        f"relaxation residual transport blocks={len(train_blocks)} train_rows={sum(b.vt.shape[0] for b in train_blocks):,} "
        f"val_rows={sum(b.vt.shape[0] for b in val_blocks):,} device={cfg.device}",
        flush=True,
    )
    model, history = _train_model(cfg, train_blocks, val_blocks)
    validation_curve_path = plot_training_validation_curve(
        history,
        run_dir / "plots" / "validation_curve.png",
        title="Relaxation residual transport: training and validation curves",
    )

    prepared.role_datasets.clear()
    all_rows: list[dict] = []
    summary_entries: list[dict] = []
    paths: list[Path] = [validation_curve_path]
    out_dir = run_dir / "plots" / "distribution_sets"
    metrics_dir = run_dir / "distribution_metrics"
    model_label = (
        "scale-equivariant relaxation transport"
        if _normalized_transport_mode(cfg) == "scale_equivariant"
        else "relaxation residual transport"
    )
    for role in ["train", "validation", "test"]:
        prepared_role = prepare_distribution_sets(cfg.distribution_sets, run_dir=run_dir, progress=True, materialize=True, roles=(role,))
        for entry in prepared_role.role_datasets.get(role, []):
            result = _evaluate_entry(entry, model, cfg, role=role)
            all_rows.extend(result["rows"])
            summary = result["summary"]
            summary_entry = {"role": role, "name": entry.name, "path": str(entry.path), "distribution_kind": entry.distribution_kind, "summary": summary}
            summary_entries.append(summary_entry)
            atomic_write_json(metrics_dir / f"{_slug(role + '_' + entry.name)}.json", summary_entry | {"rows": result["rows"]})
            paths.extend(_plot_entry_result(result, out_dir, role=role, name=entry.name, model_label=model_label, fixed_scale=cfg.fixed_scale))
            print(f"{role}/{entry.name} mean_SW={summary['mean_sliced_wasserstein']:.6f} MMD={summary['mean_rbf_mmd']:.6f}", flush=True)

    aggregate = summarize_distribution_rows(all_rows)
    atomic_write_json(run_dir / "eval_metrics_relaxation_flow.json", all_rows)
    atomic_write_json(run_dir / "density_goal_eval_relaxation_flow.json", {"summary": aggregate, "rows": all_rows, "config": asdict(cfg)})
    atomic_write_json(run_dir / "distribution_set_metrics_relaxation_flow_summary.json", {"entries": summary_entries})
    if summary_entries:
        paths.append(plot_distribution_summary_bars(summary_entries, out_dir / "distribution_set_metric_summary_relaxation_flow.png", title="Relaxation residual transport metric summary"))
    paths.append(_write_readme(run_dir, cfg, aggregate))
    _save_checkpoint(run_dir / cfg.checkpoint_name, model, None, cfg, history, aggregate)
    write_manifest(
        run_dir,
        run_type="train_relaxation_flow",
        cfg=asdict(cfg),
        device=cfg.device,
        data_path=None,
        extra={
            "model_family": (
                "scale_equivariant_relaxation_transport"
                if _normalized_transport_mode(cfg) == "scale_equivariant"
                else "relaxation_residual_transport"
            ),
            "evaluation_summary": aggregate,
            "distribution_sets": prepared.resolved_spec,
        },
    )
    return {"summary": aggregate, "plots": [str(p) for p in paths], "run_dir": str(run_dir)}, all_rows
