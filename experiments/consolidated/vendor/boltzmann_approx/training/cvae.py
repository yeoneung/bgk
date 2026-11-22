from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterator

import torch
from torch import optim

from boltzmann_approx.data.distribution_sets import prepare_distribution_sets
from boltzmann_approx.data.io import load_bgk_dataset
from boltzmann_approx.data.schema import BGKDataset
from boltzmann_approx.data.splits import grouped_split_indices
from boltzmann_approx.models.cvae import BGKConditionalVAE
from boltzmann_approx.training.checkpoint import save_cvae_checkpoint, write_manifest
from boltzmann_approx.training.losses import cvae_loss, detach_metrics, merge_metric_sums
from boltzmann_approx.utils.atomic import atomic_write_json
from boltzmann_approx.utils.device import resolve_device, synchronize_if_cuda
from boltzmann_approx.utils.random import seed_everything


@dataclass(frozen=True)
class TrainConfig:
    dataset_path: str = "archive/codes/Two_modal_BGK_sample.pt"
    run_dir: str = "rough/runs/bgk_cvae_fixed_latest"
    checkpoint_name: str = "model_latest.pt"
    state_dim: int = 3
    latent_dim: int = 16
    hidden_dim: int = 256
    time_embed_dim: int = 32
    num_fourier_frequencies: int = 8
    batch_size: int = 8192
    max_updates: int = 20_000
    eval_every: int = 500
    eval_batches: int | None = None
    lr: float = 1e-4
    beta: float = 1e-2
    lambda_x: float = 1.0
    lambda_v: float = 1.0
    grad_clip_norm: float | None = 10.0
    val_ratio: float = 0.1
    split_mode: str = "ic_idx"
    seed: int = 1234
    cache_dataset_on_device: bool = True
    device: str = "auto"
    max_epochs: int | None = None
    distribution_sets: dict | None = None


class Timer:
    def __init__(self, device: str | torch.device):
        self.device = device
        self.elapsed = 0.0

    def __enter__(self):
        synchronize_if_cuda(self.device)
        self.start = time.perf_counter()
        return self

    def __exit__(self, exc_type, exc, tb):
        synchronize_if_cuda(self.device)
        self.elapsed = time.perf_counter() - self.start


class TensorBatchView:
    def __init__(self, dataset: BGKDataset, indices: torch.Tensor, device: str, cache_on_device: bool):
        self.device = torch.device(device)
        self.cache_on_device = cache_on_device
        self.keys = ["x0", "v0", "t", "xt", "vt"]
        tensor_device = self.device if cache_on_device else torch.device("cpu")
        self.tensors = {k: getattr(dataset, k).to(tensor_device, non_blocking=True) for k in self.keys}
        self.indices = indices.to(tensor_device)

    def __len__(self) -> int:
        return int(self.indices.numel())

    def iter_batches(self, batch_size: int, shuffle: bool, seed: int, epoch: int) -> Iterator[dict[str, torch.Tensor]]:
        n = len(self)
        gen_device = self.indices.device
        generator = torch.Generator(device=gen_device).manual_seed(seed + epoch)
        if shuffle:
            order = torch.randperm(n, generator=generator, device=self.indices.device)
        else:
            order = torch.arange(n, device=self.indices.device)
        for start in range(0, n, batch_size):
            batch_order = order[start : start + batch_size]
            idx = self.indices.index_select(0, batch_order)
            batch = {k: v.index_select(0, idx) for k, v in self.tensors.items()}
            if not self.cache_on_device:
                batch = {k: v.to(self.device, non_blocking=True) for k, v in batch.items()}
            yield batch


def train_step(model, batch: dict[str, torch.Tensor], optimizer, cfg: TrainConfig) -> tuple[dict[str, float], dict[str, float]]:
    model.train()
    optimizer.zero_grad(set_to_none=True)
    with Timer(cfg.device) as timer_fwd:
        xt_pred_raw, vt_pred, mu, logvar = model(batch["x0"], batch["v0"], batch["t"], batch["xt"], batch["vt"])
        metrics = cvae_loss(xt_pred_raw, vt_pred, batch["xt"], batch["vt"], mu, logvar, cfg.beta, cfg.lambda_x, cfg.lambda_v)
    with Timer(cfg.device) as timer_bwd:
        metrics["loss"].backward()
        if cfg.grad_clip_norm is not None:
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip_norm)
        optimizer.step()
    return detach_metrics(metrics, int(batch["x0"].shape[0])), {"forward_loss_sec": timer_fwd.elapsed, "backward_step_sec": timer_bwd.elapsed}


@torch.no_grad()
def evaluate(model, val_view: TensorBatchView, cfg: TrainConfig, epoch: int) -> dict[str, float]:
    model.eval()
    rows: list[dict[str, float]] = []
    for bi, batch in enumerate(val_view.iter_batches(cfg.batch_size, shuffle=False, seed=cfg.seed, epoch=epoch)):
        xt_pred_raw, vt_pred, mu, logvar = model(batch["x0"], batch["v0"], batch["t"], batch["xt"], batch["vt"])
        metrics = cvae_loss(xt_pred_raw, vt_pred, batch["xt"], batch["vt"], mu, logvar, cfg.beta, cfg.lambda_x, cfg.lambda_v)
        rows.append(detach_metrics(metrics, int(batch["x0"].shape[0])))
        if cfg.eval_batches is not None and bi + 1 >= cfg.eval_batches:
            break
    return merge_metric_sums(rows)


@torch.no_grad()
def evaluate_named(model, named_views: list[tuple[str, TensorBatchView]], cfg: TrainConfig, epoch: int) -> tuple[dict[str, float], dict[str, dict[str, float]]]:
    by_name: dict[str, dict[str, float]] = {}
    weights: dict[str, int] = {}
    for name, view in named_views:
        by_name[name] = evaluate(model, view, cfg, epoch)
        weights[name] = len(view) if cfg.eval_batches is None else min(len(view), int(cfg.eval_batches) * int(cfg.batch_size))
    total_n = sum(weights.values())
    if total_n <= 0:
        return {}, by_name
    keys = list(next(iter(by_name.values())).keys())
    aggregate = {key: sum(by_name[name][key] * weights[name] for name in by_name) / total_n for key in keys}
    return aggregate, by_name


def _model_from_cfg(cfg: TrainConfig) -> BGKConditionalVAE:
    return BGKConditionalVAE(
        state_dim=cfg.state_dim,
        latent_dim=cfg.latent_dim,
        hidden_dim=cfg.hidden_dim,
        time_embed_dim=cfg.time_embed_dim,
        num_fourier_frequencies=cfg.num_fourier_frequencies,
    )


def train_cvae(cfg: TrainConfig) -> tuple[BGKConditionalVAE, list[dict]]:
    resolved_device = resolve_device(cfg.device)
    if resolved_device != cfg.device:
        cfg = TrainConfig(**(asdict(cfg) | {"device": resolved_device}))
    seed_everything(cfg.seed)
    run_dir = Path(cfg.run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    atomic_write_json(run_dir / "config.json", asdict(cfg))
    distribution_sets_resolved = None
    if cfg.distribution_sets:
        # Training only needs train+validation roles.  Test distributions can be
        # large and are materialized later by the plot/evaluation bundle; this
        # keeps the training startup memory bounded and makes long generation
        # visibly resumable.
        prepared = prepare_distribution_sets(cfg.distribution_sets, run_dir=run_dir, progress=True, materialize=True, roles=("train", "validation"))
        distribution_sets_resolved = prepared.resolved_spec
        atomic_write_json(run_dir / "distribution_sets_resolved.json", distribution_sets_resolved)
        train_names = [e["name"] for e in distribution_sets_resolved["sets"]["train"]]
        validation_names = [e["name"] for e in distribution_sets_resolved["sets"]["validation"]]
        data = prepared.combined("train")
        # Drop references to per-distribution training tensors after the
        # aggregate training tensor view has been built.
        prepared.role_datasets["train"] = []
        train_idx = torch.arange(data.rows, dtype=torch.long)
        train_view = TensorBatchView(data, train_idx, cfg.device, cfg.cache_dataset_on_device)
        val_entries = prepared.role_datasets.get("validation", [])
        val_views = [
            (f"validation/{entry.name}", TensorBatchView(entry.dataset, torch.arange(entry.dataset.rows, dtype=torch.long), cfg.device, cfg.cache_dataset_on_device))
            for entry in val_entries
        ]
        if not val_views:
            split = grouped_split_indices(data, cfg.val_ratio, cfg.split_mode, cfg.seed)
            val_views = [("validation/internal_holdout", TensorBatchView(data, split.val_idx, cfg.device, cfg.cache_dataset_on_device))]
            print(f"Distribution-set train with internal validation fallback: train={len(split.train_idx):,}, val={len(split.val_idx):,}")
            train_view = TensorBatchView(data, split.train_idx, cfg.device, cfg.cache_dataset_on_device)
        print(
            "Distribution-set CVAE: "
            f"train_distributions={train_names} "
            f"validation_distributions={validation_names} "
            f"train_rows={len(train_view):,} validation_rows={sum(len(view) for _, view in val_views):,}"
        )
    else:
        print(f"Loading dataset: {cfg.dataset_path}")
        data = load_bgk_dataset(cfg.dataset_path)
        split = grouped_split_indices(data, cfg.val_ratio, cfg.split_mode, cfg.seed)
        print(f"Split mode={cfg.split_mode}: train={len(split.train_idx):,}, val={len(split.val_idx):,}")
        train_view = TensorBatchView(data, split.train_idx, cfg.device, cfg.cache_dataset_on_device)
        val_views = [("validation/internal_holdout", TensorBatchView(data, split.val_idx, cfg.device, cfg.cache_dataset_on_device))]
    model = _model_from_cfg(cfg).to(cfg.device)
    optimizer = optim.AdamW(model.parameters(), lr=cfg.lr)
    history: list[dict] = []
    global_step = 0
    epoch = 0
    started = time.perf_counter()
    while global_step < cfg.max_updates:
        if cfg.max_epochs is not None and epoch >= cfg.max_epochs:
            break
        epoch += 1
        rows: list[dict[str, float]] = []
        timing_sums = {"data_sec": 0.0, "forward_loss_sec": 0.0, "backward_step_sec": 0.0}
        batch_iter = train_view.iter_batches(cfg.batch_size, shuffle=True, seed=cfg.seed, epoch=epoch)
        while global_step < cfg.max_updates:
            with Timer(cfg.device) as timer:
                try:
                    batch = next(batch_iter)
                except StopIteration:
                    break
            timing_sums["data_sec"] += timer.elapsed
            metrics_sum, timing = train_step(model, batch, optimizer, cfg)
            rows.append(metrics_sum)
            for key, value in timing.items():
                timing_sums[key] += value
            global_step += 1
            if global_step % cfg.eval_every == 0 or global_step == 1:
                val_metrics, val_by_distribution = evaluate_named(model, val_views, cfg, epoch)
                train_metrics = merge_metric_sums(rows[-min(len(rows), 50) :])
                elapsed = time.perf_counter() - started
                event = {
                    "epoch": epoch,
                    "step": global_step,
                    "elapsed_sec": elapsed,
                    "train_recent": train_metrics,
                    "val": val_metrics,
                    "val_by_distribution": val_by_distribution,
                    "timing_sums_epoch_so_far": dict(timing_sums),
                }
                history.append(event)
                print(
                    f"step={global_step:06d} epoch={epoch:03d} train_loss={train_metrics['loss']:.6f} "
                    f"val_loss={val_metrics['loss']:.6f} val_recon={val_metrics['recon']:.6f} "
                    f"val_kl={val_metrics['kl']:.6f} elapsed={elapsed:.1f}s"
                )
                save_cvae_checkpoint(run_dir / cfg.checkpoint_name, model, optimizer, cfg, history, val_metrics["loss"])
                print(f"  saved latest checkpoint: {run_dir / cfg.checkpoint_name}")
        if rows:
            epoch_metrics = merge_metric_sums(rows)
            print(
                f"epoch={epoch:03d} done step={global_step:06d} loss={epoch_metrics['loss']:.6f} "
                f"data_sec={timing_sums['data_sec']:.2f} fwd_sec={timing_sums['forward_loss_sec']:.2f} "
                f"bwd_sec={timing_sums['backward_step_sec']:.2f}"
            )
    final_val = history[-1]["val"]["loss"] if history else None
    save_cvae_checkpoint(run_dir / cfg.checkpoint_name, model, optimizer, cfg, history, final_val)
    atomic_write_json(run_dir / "history.json", history)
    extra = {"distribution_sets": distribution_sets_resolved} if distribution_sets_resolved else None
    write_manifest(run_dir, run_type="train_cvae", cfg=asdict(cfg), device=cfg.device, data_path=None if cfg.distribution_sets else cfg.dataset_path, extra=extra)
    return model, history
