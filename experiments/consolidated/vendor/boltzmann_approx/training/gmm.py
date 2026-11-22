from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Literal

import torch

from boltzmann_approx.data.distribution_sets import prepare_distribution_sets
from boltzmann_approx.data.io import load_bgk_dataset, load_reference_dataset
from boltzmann_approx.data.schema import (
    BGK_REQUIRED,
    REFERENCE_KIND_DIFFERENT_INITIAL,
    REFERENCE_KIND_TRAINING_DISTRIBUTION_HOLDOUT,
)
from boltzmann_approx.data.splits import grouped_split_indices
from boltzmann_approx.evaluation.gmm import distribution_row_metrics, summarize_distribution_rows
from boltzmann_approx.models.gmm import TimeGMM, fit_full_covariance_gmm
from boltzmann_approx.training.checkpoint import write_manifest
from boltzmann_approx.utils.atomic import atomic_torch_save, atomic_write_json
from boltzmann_approx.utils.random import seed_everything

DataKind = Literal["auto", "bgk_dataset", "reference_dataset"]


@dataclass(frozen=True)
class TimeGMMConfig:
    data_path: str = "rough/data/Two_modal_BGK_T5_fixed.pt"
    run_dir: str = "rough/runs/time_gmm_framework_latest"
    checkpoint_name: str = "model_latest.pt"
    data_kind: DataKind = "auto"
    reference_kind: str | None = None
    n_components: int = 24
    em_iters: int = 80
    kmeans_iters: int = 20
    train_max_per_time: int = 50_000
    eval_max_per_time: int = 50_000
    val_ratio: float = 0.2
    split_mode: str = "ic_idx"
    train_repeats: int | None = None
    eval_repeats: str = "all"  # all | train | holdout
    num_model_samples: int = 100
    horizon_max: float | None = None
    seed: int = 2026
    reg_cov: float = 1e-4
    fixed_scale: float = 10.0
    distribution_sets: dict | None = None


def infer_time_gmm_data_kind(path: str | Path, requested: DataKind = "auto") -> Literal["bgk_dataset", "reference_dataset"]:
    if requested != "auto":
        return requested  # type: ignore[return-value]
    raw = torch.load(path, map_location="cpu", weights_only=True)
    if all(k in raw for k in ["x_init", "v_init", "target_times", "xt_exact", "vt_exact"]):
        return "reference_dataset"
    if all(k in raw for k in BGK_REQUIRED):
        return "bgk_dataset"
    raise KeyError(f"Cannot infer GMM data kind for {path}: keys={sorted(raw)}")


def _subsample_idx(idx: torch.Tensor, max_n: int, seed: int) -> torch.Tensor:
    idx = idx.cpu().long()
    if max_n <= 0 or idx.numel() <= max_n:
        return idx
    generator = torch.Generator(device="cpu").manual_seed(seed)
    return idx[torch.randperm(idx.numel(), generator=generator)[:max_n]]


def _fit_one_time(x: torch.Tensor, cfg: TimeGMMConfig, time_idx: int) -> dict[str, torch.Tensor]:
    print(f"time_idx={time_idx:02d} fit_rows={x.shape[0]:,}", flush=True)
    return fit_full_covariance_gmm(
        x,
        n_components=cfg.n_components,
        em_iters=cfg.em_iters,
        kmeans_iters=cfg.kmeans_iters,
        reg_cov=cfg.reg_cov,
        seed=cfg.seed + 17 * time_idx,
        verbose=True,
    )


def _select_reference_times(times: torch.Tensor, horizon_max: float | None) -> torch.Tensor:
    times = times.float().reshape(-1)
    if horizon_max is None:
        return torch.arange(times.numel())
    return torch.where(times <= float(horizon_max) + 1e-6)[0]


def _group_lists(dataset, split) -> tuple[list[int], list[int]]:
    if split.split_mode == "row":
        return [], []
    group = dataset.group_tensor(split.split_mode).cpu().long()
    train_groups = torch.unique(group[split.train_idx]).tolist()
    val_groups = torch.unique(group[split.val_idx]).tolist()
    return [int(x) for x in train_groups], [int(x) for x in val_groups]


def _train_from_bgk_dataset(cfg: TimeGMMConfig, run_dir: Path) -> tuple[TimeGMM, list[dict], dict]:
    dataset = load_bgk_dataset(cfg.data_path)
    if dataset.time_idx is None:
        raise KeyError("BGK time-GMM requires time_idx")
    split = grouped_split_indices(dataset, cfg.val_ratio, cfg.split_mode, cfg.seed)
    train_groups, val_groups = _group_lists(dataset, split)
    time_idx_col = dataset.time_idx.cpu().long()
    vt = dataset.vt.cpu().float()
    times_all = dataset.t.reshape(-1).unique().sort().values.float()
    selected = _select_reference_times(times_all, cfg.horizon_max)
    times = times_all[selected]
    models: list[dict[str, torch.Tensor]] = []
    rows: list[dict] = []
    print(f"dataset={cfg.data_path} rows={dataset.rows:,} selected_times={times.tolist()}", flush=True)
    print(
        f"split={cfg.split_mode} train_groups={train_groups} val_groups={val_groups} "
        f"train_rows={split.train_idx.numel():,} val_rows={split.val_idx.numel():,}",
        flush=True,
    )
    for out_ti, source_ti_tensor in enumerate(selected):
        source_ti = int(source_ti_tensor)
        full_train_idx = split.train_idx[time_idx_col[split.train_idx] == source_ti]
        fit_idx = _subsample_idx(full_train_idx, cfg.train_max_per_time, cfg.seed + source_ti)
        model = _fit_one_time(vt.index_select(0, fit_idx), cfg, out_ti)
        models.append(model)

        full_eval_idx = split.val_idx[time_idx_col[split.val_idx] == source_ti]
        eval_idx = _subsample_idx(full_eval_idx, cfg.eval_max_per_time, cfg.seed + 100 + source_ti)
        reference = vt.index_select(0, eval_idx)
        sample = TimeGMM(times, torch.stack([m["weights"] for m in models]), torch.stack([m["means"] for m in models]), torch.stack([m["covs"] for m in models]), {}).sample_time_index(out_ti, reference.shape[0], seed=cfg.seed + 200 + source_ti)
        row = distribution_row_metrics(
            reference,
            sample,
            t=float(times_all[source_ti]),
            time_idx=out_ti,
            reference_kind=cfg.reference_kind or REFERENCE_KIND_TRAINING_DISTRIBUTION_HOLDOUT,
            evaluation_kind=f"heldout_{cfg.split_mode}",
            seed=out_ti,
        )
        row["source_time_idx"] = source_ti
        rows.append(row)
        print(f"  eval SW={row['sliced_wasserstein']:.6f} MMD={row['rbf_mmd']:.6f} W1={row['marginal_w1']}", flush=True)
    model_cfg = asdict(cfg) | {
        "resolved_data_kind": "bgk_dataset",
        "reference_kind": cfg.reference_kind or REFERENCE_KIND_TRAINING_DISTRIBUTION_HOLDOUT,
        "train_groups": train_groups,
        "val_groups": val_groups,
        "note": "Full-covariance aggregate velocity GMM per stored time; reference is held-out generated dataset, not exact solver.",
    }
    model = TimeGMM(
        times=times,
        weights=torch.stack([m["weights"] for m in models]),
        means=torch.stack([m["means"] for m in models]),
        covs=torch.stack([m["covs"] for m in models]),
        config=model_cfg,
    )
    return model, rows, model_cfg


def _reference_repeat_slice(total_repeats: int, train_repeats: int | None, mode: str) -> slice:
    train_end = total_repeats if train_repeats is None else min(int(train_repeats), total_repeats)
    if mode == "all":
        return slice(0, total_repeats)
    if mode == "train":
        return slice(0, train_end)
    if mode == "holdout":
        if train_end >= total_repeats:
            raise ValueError("eval_repeats='holdout' requires train_repeats < total repeats")
        return slice(train_end, total_repeats)
    raise ValueError("eval_repeats must be one of: all, train, holdout")


def _train_from_reference_dataset(cfg: TimeGMMConfig, run_dir: Path) -> tuple[TimeGMM, list[dict], dict]:
    reference_kind = cfg.reference_kind or REFERENCE_KIND_DIFFERENT_INITIAL
    ref = load_reference_dataset(cfg.data_path, reference_kind=reference_kind)
    selected = _select_reference_times(ref.target_times, cfg.horizon_max)
    times = ref.target_times[selected].float()
    vt_all = ref.vt_exact[:, selected].cpu().float()
    total_repeats = int(vt_all.shape[0])
    train_end = total_repeats if cfg.train_repeats is None else min(int(cfg.train_repeats), total_repeats)
    eval_slice = _reference_repeat_slice(total_repeats, cfg.train_repeats, cfg.eval_repeats)
    train = vt_all[:train_end]
    eval_vt = vt_all[eval_slice]
    models: list[dict[str, torch.Tensor]] = []
    rows: list[dict] = []
    print(
        f"reference={cfg.data_path} reference_kind={reference_kind} times={times.tolist()} "
        f"train_repeats={train_end}/{total_repeats} eval_repeats={cfg.eval_repeats}",
        flush=True,
    )
    n_particles = int(ref.x_init.shape[0])
    for ti, tval in enumerate(times):
        model = _fit_one_time(train[:, ti].reshape(-1, train.shape[-1]), cfg, ti)
        models.append(model)
        model_n = max(1, int(cfg.num_model_samples)) * n_particles
        sample = TimeGMM(times, torch.stack([m["weights"] for m in models]), torch.stack([m["means"] for m in models]), torch.stack([m["covs"] for m in models]), {}).sample_time_index(ti, model_n, seed=cfg.seed + 200 + ti)
        row = distribution_row_metrics(
            eval_vt[:, ti].reshape(-1, eval_vt.shape[-1]),
            sample,
            t=float(tval),
            time_idx=ti,
            reference_kind=reference_kind,
            evaluation_kind=f"reference_repeats_{cfg.eval_repeats}",
            seed=ti,
            include_exact_aliases=True,
        )
        rows.append(row)
        print(f"  eval SW={row['sliced_wasserstein']:.6f} MMD={row['rbf_mmd']:.6f} W1={row['marginal_w1']}", flush=True)
    model_cfg = asdict(cfg) | {
        "resolved_data_kind": "reference_dataset",
        "reference_kind": reference_kind,
        "reference_data_path": cfg.data_path,
        "total_repeats": total_repeats,
        "effective_train_repeats": train_end,
        "note": "Full-covariance aggregate velocity GMM per stored time; reference file may use xt_exact/vt_exact schema keys but is semantically identified by reference_kind.",
    }
    model = TimeGMM(
        times=times,
        weights=torch.stack([m["weights"] for m in models]),
        means=torch.stack([m["means"] for m in models]),
        covs=torch.stack([m["covs"] for m in models]),
        config=model_cfg,
    )
    return model, rows, model_cfg


def _dataset_time_ids_and_values(dataset, horizon_max: float | None) -> tuple[torch.Tensor, torch.Tensor]:
    if dataset.time_idx is not None:
        ids = torch.unique(dataset.time_idx.cpu().long()).sort().values
        if "time_grid" in dataset.metadata:
            grid = dataset.metadata["time_grid"].float().reshape(-1)
            times = grid.index_select(0, ids)
        else:
            times = torch.stack([dataset.t[torch.where(dataset.time_idx.cpu().long() == int(ti))[0][0], 0].cpu() for ti in ids]).float()
    else:
        times = dataset.t[:, 0].cpu().unique().sort().values.float()
        ids = torch.arange(times.numel(), dtype=torch.long)
    selected = _select_reference_times(times, horizon_max)
    return ids[selected], times[selected]


def _dataset_rows_for_time(dataset, source_ti: int, tval: float) -> torch.Tensor:
    if dataset.time_idx is not None and int(dataset.time_idx.max().item()) >= int(source_ti):
        return torch.where(dataset.time_idx.cpu().long() == int(source_ti))[0].cpu().long()
    return torch.where(torch.isclose(dataset.t[:, 0].cpu().float(), torch.tensor(float(tval))))[0].cpu().long()


def _train_from_distribution_sets(cfg: TimeGMMConfig, run_dir: Path) -> tuple[TimeGMM, list[dict], dict]:
    prepared_train = prepare_distribution_sets(cfg.distribution_sets or {}, run_dir=run_dir, progress=True, materialize=True, roles=("train",))
    atomic_write_json(run_dir / "distribution_sets_resolved.json", prepared_train.resolved_spec)
    train_dataset = prepared_train.combined("train")
    source_ids, times = _dataset_time_ids_and_values(train_dataset, cfg.horizon_max)
    vt_train = train_dataset.vt.cpu().float()
    models: list[dict[str, torch.Tensor]] = []
    rows: list[dict] = []
    print(
        f"distribution-set time-GMM train_distributions={[e.name for e in prepared_train.role_datasets.get('train', [])]} "
        f"times={times.tolist()}",
        flush=True,
    )
    for out_ti, source_ti_tensor in enumerate(source_ids):
        source_ti = int(source_ti_tensor)
        full_train_idx = _dataset_rows_for_time(train_dataset, source_ti, float(times[out_ti]))
        fit_idx = _subsample_idx(full_train_idx, cfg.train_max_per_time, cfg.seed + source_ti)
        model = _fit_one_time(vt_train.index_select(0, fit_idx), cfg, out_ti)
        models.append(model)
    time_gmm_tmp = TimeGMM(
        times=times,
        weights=torch.stack([m["weights"] for m in models]),
        means=torch.stack([m["means"] for m in models]),
        covs=torch.stack([m["covs"] for m in models]),
        config={},
    )
    # Release aggregate and per-distribution training tensors before loading
    # role-specific evaluation data.
    del train_dataset, vt_train
    prepared_train.role_datasets["train"] = []
    for role in ["train", "validation", "test"]:
        prepared_role = prepare_distribution_sets(cfg.distribution_sets or {}, run_dir=run_dir, progress=True, materialize=True, roles=(role,))
        for entry in prepared_role.role_datasets.get(role, []):
            vt_eval = entry.dataset.vt.cpu().float()
            for out_ti, source_ti_tensor in enumerate(source_ids):
                source_ti = int(source_ti_tensor)
                full_eval_idx = _dataset_rows_for_time(entry.dataset, source_ti, float(times[out_ti]))
                eval_idx = _subsample_idx(full_eval_idx, cfg.eval_max_per_time, cfg.seed + 5000 + 101 * out_ti)
                reference = vt_eval.index_select(0, eval_idx)
                sample = time_gmm_tmp.sample_time_index(out_ti, reference.shape[0], seed=cfg.seed + 7000 + out_ti)
                row = distribution_row_metrics(
                    reference,
                    sample,
                    t=float(times[out_ti]),
                    time_idx=out_ti,
                    reference_kind=f"{role}_distribution",
                    evaluation_kind=role,
                    seed=cfg.seed + out_ti,
                )
                row["role"] = role
                row["distribution_name"] = entry.name
                row["distribution_kind"] = entry.distribution_kind
                row["source_time_idx"] = source_ti
                row["dataset_path"] = str(entry.path)
                rows.append(row)
                print(f"  {role}/{entry.name} t={float(times[out_ti]):.3g} SW={row['sliced_wasserstein']:.6f} W1={row['marginal_w1']}", flush=True)
    model_cfg = asdict(cfg) | {
        "resolved_data_kind": "distribution_sets",
        "distribution_sets_resolved": prepared_train.resolved_spec,
        "note": "Full-covariance aggregate velocity GMM per stored time fitted on configured training distributions and evaluated per configured role/distribution.",
    }
    model = TimeGMM(
        times=times,
        weights=torch.stack([m["weights"] for m in models]),
        means=torch.stack([m["means"] for m in models]),
        covs=torch.stack([m["covs"] for m in models]),
        config=model_cfg,
    )
    return model, rows, model_cfg


def train_time_gmm(cfg: TimeGMMConfig) -> tuple[TimeGMM, list[dict], dict]:
    seed_everything(cfg.seed)
    run_dir = Path(cfg.run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    if cfg.distribution_sets:
        cfg = TimeGMMConfig(**(asdict(cfg) | {"data_kind": "bgk_dataset"}))
        atomic_write_json(run_dir / "config.json", asdict(cfg))
        model, rows, model_cfg = _train_from_distribution_sets(cfg, run_dir)
        summary = summarize_distribution_rows(rows)
        checkpoint_path = run_dir / cfg.checkpoint_name
        atomic_torch_save(checkpoint_path, model.as_dict())
        atomic_write_json(run_dir / "config.json", model_cfg)
        atomic_write_json(run_dir / "eval_metrics_time_gmm.json", rows)
        atomic_write_json(run_dir / "density_goal_eval_time_gmm.json", {"summary": summary, "rows": rows, "config": model_cfg})
        write_manifest(
            run_dir,
            run_type="train_time_gmm",
            cfg=model_cfg,
            device="cpu",
            data_path=None,
            extra={"model_family": "full_covariance_time_gmm", "evaluation_summary": summary, "distribution_sets": model_cfg["distribution_sets_resolved"]},
        )
        return model, rows, summary
    data_kind = infer_time_gmm_data_kind(cfg.data_path, cfg.data_kind)
    cfg = TimeGMMConfig(**(asdict(cfg) | {"data_kind": data_kind}))
    atomic_write_json(run_dir / "config.json", asdict(cfg))
    if data_kind == "reference_dataset":
        model, rows, model_cfg = _train_from_reference_dataset(cfg, run_dir)
    else:
        model, rows, model_cfg = _train_from_bgk_dataset(cfg, run_dir)
    model = TimeGMM(model.times, model.weights, model.means, model.covs, model_cfg)
    summary = summarize_distribution_rows(rows)
    checkpoint_path = run_dir / cfg.checkpoint_name
    atomic_torch_save(checkpoint_path, model.as_dict())
    atomic_write_json(run_dir / "config.json", model_cfg)
    atomic_write_json(run_dir / "eval_metrics_time_gmm.json", rows)
    atomic_write_json(run_dir / "density_goal_eval_time_gmm.json", {"summary": summary, "rows": rows, "config": model_cfg})
    write_manifest(
        run_dir,
        run_type="train_time_gmm",
        cfg=model_cfg,
        device="cpu",
        data_path=cfg.data_path,
        extra={"model_family": "full_covariance_time_gmm", "evaluation_summary": summary},
    )
    return model, rows, summary


def load_time_gmm(path: str | Path) -> TimeGMM:
    return TimeGMM.from_dict(torch.load(path, map_location="cpu", weights_only=True))
