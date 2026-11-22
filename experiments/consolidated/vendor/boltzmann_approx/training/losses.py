from __future__ import annotations

import torch


def periodic_position_difference(x_pred_raw: torch.Tensor, x_true: torch.Tensor) -> torch.Tensor:
    return (x_pred_raw - x_true + 0.5) % 1.0 - 0.5


def cvae_loss(
    xt_pred_raw: torch.Tensor,
    vt_pred: torch.Tensor,
    xt_true: torch.Tensor,
    vt_true: torch.Tensor,
    mu: torch.Tensor,
    logvar: torch.Tensor,
    beta: float,
    lambda_x: float,
    lambda_v: float,
) -> dict[str, torch.Tensor]:
    dx = periodic_position_difference(xt_pred_raw, xt_true)
    loss_x = dx.square().mean()
    loss_v = (vt_pred - vt_true).square().mean()
    recon = lambda_x * loss_x + lambda_v * loss_v
    kl_per_sample = -0.5 * torch.sum(1 + logvar - mu.square() - logvar.exp(), dim=1)
    kl = kl_per_sample.mean()
    loss = recon + beta * kl
    return {"loss": loss, "recon": recon, "kl": kl, "x_loss": loss_x, "v_loss": loss_v}


def detach_metrics(metrics: dict[str, torch.Tensor], batch_size: int) -> dict[str, float]:
    return {k: float(v.detach().cpu()) * batch_size for k, v in metrics.items()} | {"n": float(batch_size)}


def merge_metric_sums(rows: list[dict[str, float]]) -> dict[str, float]:
    total_n = sum(row["n"] for row in rows)
    return {k: sum(row[k] for row in rows) / total_n for k in rows[0] if k != "n"}
