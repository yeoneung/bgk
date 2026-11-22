from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Literal

import torch

from boltzmann_approx.data.distribution_sets import prepare_distribution_sets
from boltzmann_approx.evaluation.gmm import distribution_row_metrics, summarize_distribution_rows
from boltzmann_approx.plotting.metrics import (
    plot_distribution_error_curves,
    plot_distribution_summary_bars,
    plot_moment_energy_temperature,
    plot_true_vs_model_scatter,
    plot_velocity_marginal_histograms,
    plot_velocity_phase_scatter,
)
from boltzmann_approx.training.checkpoint import write_manifest
from boltzmann_approx.utils.atomic import atomic_torch_save, atomic_write_json
from boltzmann_approx.utils.random import seed_everything

RelaxationKind = Literal["global", "local"]


@dataclass(frozen=True)
class RelaxationConfig:
    """Configuration for a physics-derived kinetic relaxation sampler.

    The sampler is not a neural network.  It uses the BGK one-particle survival
    approximation

        q_t(v | x0, v0, ensemble) = exp(-alpha t) delta_{v0}
            + (1 - exp(-alpha t)) M[u, T],

    where M is a Maxwellian fitted from either global or local empirical
    moments of the initial ensemble.  `alpha` is an effective refresh rate; for
    the finite-N jump process used in this project the validation-optimal value
    can be below the nominal jump rate because a collision samples from an
    empirical local Maxwellian that is still strongly correlated with the
    initial distribution.
    """

    run_dir: str = "rough/runs/relaxation_distset_latest"
    checkpoint_name: str = "model_latest.pt"
    sampler_kind: RelaxationKind = "local"
    alpha: float = 0.5
    calibrate_alpha: bool = False
    alpha_grid: list[float] = field(default_factory=lambda: [0.3, 0.4, 0.5, 0.6, 0.7])
    calibration_role: str = "validation"
    calibration_metric: str = "mean_sliced_wasserstein"
    local_eps: float = 0.12
    max_per_time: int = 2500
    seed: int = 1234
    fixed_scale: float = 10.0
    distribution_sets: dict | None = None


def _slug(value: str) -> str:
    return "".join(ch if ch.isalnum() else "_" for ch in value.lower()).strip("_") or "distribution"


def _select_time_indices(dataset, max_per_time: int, seed: int) -> list[tuple[int, float, torch.Tensor]]:
    if dataset.time_idx is None:
        raise KeyError("Relaxation distribution-set evaluation requires time_idx")
    out: list[tuple[int, float, torch.Tensor]] = []
    time_ids = torch.unique(dataset.time_idx.cpu().long()).sort().values
    for pos, ti_tensor in enumerate(time_ids):
        ti = int(ti_tensor)
        idx = torch.where(dataset.time_idx.cpu().long() == ti)[0].cpu().long()
        if max_per_time > 0 and idx.numel() > max_per_time:
            generator = torch.Generator(device="cpu").manual_seed(seed + 104729 * (pos + 1))
            idx = idx[torch.randperm(idx.numel(), generator=generator)[:max_per_time]]
        tval = float(dataset.t[idx[0], 0])
        out.append((ti, tval, idx))
    return out


def _batch_global_moments(v0: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    dim = int(v0.shape[1])
    mean = v0.mean(dim=0)
    temp = (v0 - mean).square().sum(dim=1).mean() / dim
    return mean, temp.clamp_min(torch.tensor(1e-6, dtype=v0.dtype, device=v0.device))


def _truncated_exponential_times(n: int, t: float, alpha: float, generator: torch.Generator) -> torch.Tensor:
    if alpha <= 0.0 or t <= 0.0:
        return torch.zeros(n, dtype=torch.float32)
    u = torch.rand(n, generator=generator)
    mass = max(1.0 - math.exp(-alpha * t), 1e-12)
    return (-torch.log1p(-u * mass) / alpha).float()


def _global_relaxation_sample(v0: torch.Tensor, t: float, *, alpha: float, seed: int) -> torch.Tensor:
    generator = torch.Generator(device="cpu").manual_seed(seed)
    v0 = v0.cpu().float()
    n, dim = v0.shape
    survival_prob = math.exp(-max(alpha, 0.0) * max(float(t), 0.0))
    survives = torch.rand(n, generator=generator) < survival_prob
    out = torch.empty_like(v0)
    out[survives] = v0[survives]
    relaxed_n = int((~survives).sum().item())
    if relaxed_n:
        mean, temp = _batch_global_moments(v0)
        out[~survives] = mean.reshape(1, dim) + torch.randn((relaxed_n, dim), generator=generator) * temp.sqrt()
    return out


def _local_streaming_moments(
    query_x: torch.Tensor,
    collision_s: torch.Tensor,
    x0: torch.Tensor,
    v0: torch.Tensor,
    *,
    eps: float,
    chunk_size: int = 512,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Kernel local Maxwellian moments at query-specific free-streaming times.

    For query i with first-collision time s_i, source particle j is placed at
    x_j(s_i)=x_j(0)+v_j(0)s_i on the periodic torus.  This gives the local
    empirical BGK moments used by the relaxation branch.
    """

    query_x = query_x.cpu().float()
    collision_s = collision_s.cpu().float().reshape(-1)
    x0 = x0.cpu().float()
    v0 = v0.cpu().float()
    n_query, dim = query_x.shape
    means: list[torch.Tensor] = []
    temps: list[torch.Tensor] = []
    eps2 = max(float(eps) ** 2, 1e-12)
    for start in range(0, n_query, chunk_size):
        stop = min(start + chunk_size, n_query)
        qx = query_x[start:stop]
        s = collision_s[start:stop]
        # [chunk, source, dim], source positions at each query time.
        src_x = (x0.unsqueeze(0) + v0.unsqueeze(0) * s.reshape(-1, 1, 1)) % 1.0
        disp = (src_x - qx.unsqueeze(1) + 0.5) % 1.0 - 0.5
        logits = -0.5 * disp.square().sum(dim=2) / eps2
        weights = torch.softmax(logits, dim=1)
        mean = weights @ v0
        centered = v0.unsqueeze(0) - mean.unsqueeze(1)
        temp = (weights * centered.square().sum(dim=2)).sum(dim=1) / dim
        means.append(mean)
        temps.append(temp.clamp_min(1e-6))
    return torch.cat(means, dim=0), torch.cat(temps, dim=0)


def _local_relaxation_sample(x0: torch.Tensor, v0: torch.Tensor, t: float, *, alpha: float, eps: float, seed: int) -> torch.Tensor:
    generator = torch.Generator(device="cpu").manual_seed(seed)
    x0 = x0.cpu().float()
    v0 = v0.cpu().float()
    n, dim = v0.shape
    survival_prob = math.exp(-max(alpha, 0.0) * max(float(t), 0.0))
    survives = torch.rand(n, generator=generator) < survival_prob
    out = torch.empty_like(v0)
    out[survives] = v0[survives]
    relaxed_mask = ~survives
    relaxed_n = int(relaxed_mask.sum().item())
    if relaxed_n:
        collision_s = _truncated_exponential_times(n, float(t), max(alpha, 1e-12), generator)
        query_x = (x0 + v0 * collision_s.reshape(-1, 1)) % 1.0
        mean, temp = _local_streaming_moments(query_x[relaxed_mask], collision_s[relaxed_mask], x0, v0, eps=eps)
        out[relaxed_mask] = mean + torch.randn((relaxed_n, dim), generator=generator) * temp.sqrt().reshape(-1, 1)
    return out


def sample_relaxation(x0: torch.Tensor, v0: torch.Tensor, t: float, cfg: RelaxationConfig, *, alpha: float | None = None, seed: int | None = None) -> torch.Tensor:
    a = float(cfg.alpha if alpha is None else alpha)
    s = int(cfg.seed if seed is None else seed)
    if cfg.sampler_kind == "global":
        return _global_relaxation_sample(v0, t, alpha=a, seed=s)
    if cfg.sampler_kind == "local":
        return _local_relaxation_sample(x0, v0, t, alpha=a, eps=cfg.local_eps, seed=s)
    raise ValueError(f"Unsupported relaxation sampler_kind={cfg.sampler_kind!r}")


def _evaluate_entry(entry, cfg: RelaxationConfig, *, role: str, alpha: float, collect_arrays: bool) -> dict:
    rows: list[dict] = []
    reference_by_time: list[torch.Tensor] = []
    model_by_time: list[torch.Tensor] = []
    times: list[float] = []
    for local_pos, (source_ti, tval, idx) in enumerate(_select_time_indices(entry.dataset, cfg.max_per_time, cfg.seed)):
        x0 = entry.dataset.x0.index_select(0, idx).cpu().float()
        v0 = entry.dataset.v0.index_select(0, idx).cpu().float()
        ref = entry.dataset.vt.index_select(0, idx).cpu().float()
        sample = sample_relaxation(x0, v0, tval, cfg, alpha=alpha, seed=cfg.seed + 1009 * local_pos + 7919 * (1 + int(source_ti)))
        row = distribution_row_metrics(
            ref,
            sample,
            t=tval,
            time_idx=local_pos,
            reference_kind=f"{role}_distribution",
            evaluation_kind=role,
            seed=cfg.seed + local_pos,
        )
        row["role"] = role
        row["distribution_name"] = entry.name
        row["distribution_kind"] = entry.distribution_kind
        row["source_time_idx"] = int(source_ti)
        row["dataset_path"] = str(entry.path)
        rows.append(row)
        if collect_arrays:
            reference_by_time.append(ref)
            model_by_time.append(sample)
            times.append(float(tval))
    return {
        "rows": rows,
        "summary": summarize_distribution_rows(rows),
        "reference_by_time": reference_by_time,
        "model_by_time": model_by_time,
        "times": times,
    }


def _evaluate_role(spec: dict, cfg: RelaxationConfig, *, role: str, alpha: float, collect_arrays: bool) -> list[tuple[object, dict]]:
    prepared = prepare_distribution_sets(spec, run_dir=cfg.run_dir, progress=True, materialize=True, roles=(role,))
    out = []
    for entry in prepared.role_datasets.get(role, []):
        result = _evaluate_entry(entry, cfg, role=role, alpha=alpha, collect_arrays=collect_arrays)
        out.append((entry, result))
    return out


def _calibrate_alpha(spec: dict, cfg: RelaxationConfig) -> tuple[float, list[dict]]:
    candidates = [float(x) for x in cfg.alpha_grid]
    if not candidates:
        return float(cfg.alpha), []
    rows: list[dict] = []
    best_alpha = candidates[0]
    best_metric = float("inf")
    for alpha in candidates:
        role_results = _evaluate_role(spec, cfg, role=cfg.calibration_role, alpha=alpha, collect_arrays=False)
        all_rows = [row for _, result in role_results for row in result["rows"]]
        summary = summarize_distribution_rows(all_rows)
        metric_value = float(summary.get(cfg.calibration_metric, summary.get("mean_sliced_wasserstein", float("inf"))))
        row = {"alpha": alpha, "role": cfg.calibration_role, "metric": cfg.calibration_metric, "metric_value": metric_value, "summary": summary}
        rows.append(row)
        print(f"calibration alpha={alpha:.6g} {cfg.calibration_metric}={metric_value:.6f}", flush=True)
        if metric_value < best_metric:
            best_metric = metric_value
            best_alpha = alpha
    print(f"selected_alpha={best_alpha:.6g} by {cfg.calibration_role}/{cfg.calibration_metric}={best_metric:.6f}", flush=True)
    return best_alpha, rows


def _plot_entry_result(result: dict, out_dir: Path, *, role: str, name: str, model_label: str, fixed_scale: float) -> list[Path]:
    slug = _slug(f"{role}_{name}")
    rows = result["rows"]
    ref_by_time = [x.numpy() for x in result["reference_by_time"]]
    model_by_time = [x.numpy() for x in result["model_by_time"]]
    times = result["times"]
    paths: list[Path] = []
    paths.append(plot_distribution_error_curves(rows, out_dir / f"{slug}_error_curves.png", title=f"Relaxation sampler errors: {role}:{name}"))
    paths.append(plot_moment_energy_temperature(rows, out_dir / f"{slug}_moment_energy_temperature.png", title=f"Relaxation moments/energy/temperature: {role}:{name}"))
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
            title=f"Reference vs relaxation velocity: {role}:{name}",
        )
    )
    return paths


def _write_readme(run_dir: Path, cfg: RelaxationConfig, alpha: float, summary: dict) -> Path:
    out = run_dir / "plots" / "README_relaxation.md"
    lines = [
        "# Kinetic relaxation sampler experiment",
        "",
        f"Run directory: `{run_dir}`",
        f"Sampler kind: `{cfg.sampler_kind}`",
        f"Selected alpha: `{alpha:.6g}`",
        f"Local eps: `{cfg.local_eps}`",
        "",
        "The model samples the approximate BGK relaxation law",
        "",
        "```math",
        "q_t(v) = e^{-\\alpha t} \\hat f_0(v) + (1-e^{-\\alpha t}) M_{u,T}(v),",
        "```",
        "",
        "where `M_{u,T}` is either a global Maxwellian from initial ensemble moments or a local kernel Maxwellian at the sampled first-collision point.",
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


def run_relaxation_experiment(cfg: RelaxationConfig) -> tuple[dict, list[dict]]:
    if not cfg.distribution_sets:
        raise ValueError("Relaxation experiments currently require distribution_sets")
    seed_everything(cfg.seed)
    run_dir = Path(cfg.run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    atomic_write_json(run_dir / "config.json", asdict(cfg))
    spec = cfg.distribution_sets
    # Write a resolved spec without forcing all roles into memory at once.
    resolved = prepare_distribution_sets(spec, run_dir=run_dir, progress=False, materialize=False).resolved_spec
    atomic_write_json(run_dir / "distribution_sets_resolved.json", resolved)

    selected_alpha = float(cfg.alpha)
    calibration_rows: list[dict] = []
    if cfg.calibrate_alpha:
        selected_alpha, calibration_rows = _calibrate_alpha(spec, cfg)
        atomic_write_json(run_dir / "alpha_calibration.json", {"selected_alpha": selected_alpha, "rows": calibration_rows})

    all_rows: list[dict] = []
    summary_entries: list[dict] = []
    paths: list[Path] = []
    out_dir = run_dir / "plots" / "distribution_sets"
    metrics_dir = run_dir / "distribution_metrics"
    model_label = f"{cfg.sampler_kind} relaxation alpha={selected_alpha:g}"
    for role in ["train", "validation", "test"]:
        for entry, result in _evaluate_role(spec, cfg, role=role, alpha=selected_alpha, collect_arrays=True):
            all_rows.extend(result["rows"])
            summary = result["summary"]
            summary_entry = {"role": role, "name": entry.name, "path": str(entry.path), "distribution_kind": entry.distribution_kind, "summary": summary}
            summary_entries.append(summary_entry)
            atomic_write_json(metrics_dir / f"{_slug(role + '_' + entry.name)}.json", summary_entry | {"rows": result["rows"], "alpha": selected_alpha})
            paths.extend(_plot_entry_result(result, out_dir, role=role, name=entry.name, model_label=model_label, fixed_scale=cfg.fixed_scale))
            print(f"{role}/{entry.name} mean_SW={summary['mean_sliced_wasserstein']:.6f} MMD={summary['mean_rbf_mmd']:.6f}", flush=True)

    aggregate = summarize_distribution_rows(all_rows)
    atomic_write_json(run_dir / "eval_metrics_relaxation.json", all_rows)
    atomic_write_json(run_dir / "density_goal_eval_relaxation.json", {"summary": aggregate, "rows": all_rows, "config": asdict(cfg) | {"selected_alpha": selected_alpha}})
    atomic_write_json(run_dir / "distribution_set_metrics_relaxation_summary.json", {"entries": summary_entries})
    if summary_entries:
        paths.append(plot_distribution_summary_bars(summary_entries, out_dir / "distribution_set_metric_summary_relaxation.png", title="Kinetic relaxation multi-distribution metric summary"))
    paths.append(_write_readme(run_dir, cfg, selected_alpha, aggregate))
    checkpoint = {"model_family": "kinetic_relaxation_sampler", "config": asdict(cfg) | {"selected_alpha": selected_alpha}, "summary": aggregate, "calibration": calibration_rows}
    atomic_torch_save(run_dir / cfg.checkpoint_name, checkpoint)
    write_manifest(
        run_dir,
        run_type="train_relaxation",
        cfg=asdict(cfg) | {"selected_alpha": selected_alpha},
        device="cpu",
        data_path=None,
        extra={"model_family": "kinetic_relaxation_sampler", "evaluation_summary": aggregate, "distribution_sets": resolved},
    )
    return {"summary": aggregate, "selected_alpha": selected_alpha, "plots": [str(p) for p in paths]}, all_rows
