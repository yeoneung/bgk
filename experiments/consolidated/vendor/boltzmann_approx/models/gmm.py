from __future__ import annotations

import math
from dataclasses import dataclass

import torch


def log_gaussian_full(x: torch.Tensor, means: torch.Tensor, covs: torch.Tensor) -> torch.Tensor:
    """Log density of each full-covariance Gaussian component."""
    d = x.shape[-1]
    diff = x[:, None, :] - means[None, :, :]
    inv = torch.linalg.inv(covs)
    _, logdet = torch.linalg.slogdet(covs)
    maha = torch.einsum("nkd,kde,nke->nk", diff, inv, diff)
    return -0.5 * (d * math.log(2.0 * math.pi) + logdet[None, :] + maha)


def kmeans_init(x: torch.Tensor, k: int, iters: int, seed: int) -> torch.Tensor:
    if x.ndim != 2:
        raise ValueError(f"kmeans_init expects [N,D], got {tuple(x.shape)}")
    if x.shape[0] < k:
        raise ValueError(f"Need at least k rows for k-means init: rows={x.shape[0]}, k={k}")
    generator = torch.Generator(device=x.device).manual_seed(seed)
    means = x[torch.randperm(x.shape[0], generator=generator, device=x.device)[:k]].clone()
    for _ in range(iters):
        labels = torch.cdist(x, means).square().argmin(dim=1)
        new_means = means.clone()
        for j in range(k):
            mask = labels == j
            if bool(mask.any()):
                new_means[j] = x[mask].mean(dim=0)
            else:
                new_means[j] = x[torch.randint(0, x.shape[0], (1,), generator=generator, device=x.device)]
        shift = (new_means - means).norm(dim=1).max()
        means = new_means
        if float(shift) < 1e-5:
            break
    return means


def fit_full_covariance_gmm(
    x: torch.Tensor,
    *,
    n_components: int,
    em_iters: int,
    kmeans_iters: int,
    reg_cov: float,
    seed: int,
    verbose: bool = False,
) -> dict[str, torch.Tensor]:
    """Fit a full-covariance Gaussian mixture with EM."""
    x = x.float().contiguous()
    if x.ndim != 2:
        raise ValueError(f"GMM fit data must be [N,D], got {tuple(x.shape)}")
    n, d = x.shape
    if n < n_components:
        raise ValueError(f"GMM fit requires rows >= components, got rows={n}, components={n_components}")
    means = kmeans_init(x, n_components, kmeans_iters, seed)
    global_cov = torch.cov(x.T) + reg_cov * torch.eye(d, dtype=x.dtype, device=x.device)
    covs = global_cov[None].repeat(n_components, 1, 1).clone()
    weights = torch.full((n_components,), 1.0 / n_components, dtype=x.dtype, device=x.device)
    eye = torch.eye(d, dtype=x.dtype, device=x.device)
    prev_ll = None
    for it in range(em_iters):
        logp = log_gaussian_full(x, means, covs) + torch.log(weights.clamp_min(1e-12))[None, :]
        log_norm = torch.logsumexp(logp, dim=1)
        resp = torch.softmax(logp, dim=1)
        nk = resp.sum(dim=0).clamp_min(1e-8)
        weights = nk / n
        means = (resp.T @ x) / nk[:, None]
        diff = x[:, None, :] - means[None, :, :]
        covs = torch.einsum("nk,nkd,nke->kde", resp, diff, diff) / nk[:, None, None]
        covs = covs + reg_cov * eye[None, :, :]
        ll = float(log_norm.mean())
        if verbose and (it % 20 == 0 or it == em_iters - 1):
            print(f"    em_iter={it:03d} mean_loglik={ll:.6f}", flush=True)
        if prev_ll is not None and abs(ll - prev_ll) < 1e-6:
            break
        prev_ll = ll
    return {
        "weights": weights.detach().cpu(),
        "means": means.detach().cpu(),
        "covs": covs.detach().cpu(),
        "mean_loglik": torch.tensor(prev_ll if prev_ll is not None else float("nan")),
    }


def sample_full_covariance_gmm(
    weights: torch.Tensor,
    means: torch.Tensor,
    covs: torch.Tensor,
    n: int,
    *,
    seed: int,
) -> torch.Tensor:
    """Sample N rows from one fitted full-covariance GMM."""
    weights = weights.cpu().float()
    means = means.cpu().float()
    covs = covs.cpu().float()
    generator = torch.Generator(device="cpu").manual_seed(seed)
    comp = torch.multinomial(weights, n, replacement=True, generator=generator)
    eps = torch.randn(n, means.shape[-1], generator=generator)
    chol = torch.linalg.cholesky(covs)
    return means[comp] + torch.einsum("nij,nj->ni", chol[comp], eps)


@dataclass(frozen=True)
class TimeGMM:
    """Aggregate full-covariance velocity GMM fitted independently per time."""

    times: torch.Tensor
    weights: torch.Tensor
    means: torch.Tensor
    covs: torch.Tensor
    config: dict

    def sample_time_index(self, time_idx: int, n: int, *, seed: int) -> torch.Tensor:
        return sample_full_covariance_gmm(self.weights[time_idx], self.means[time_idx], self.covs[time_idx], n, seed=seed)

    def as_dict(self) -> dict:
        return {
            "times": self.times,
            "weights": self.weights,
            "means": self.means,
            "covs": self.covs,
            "config": self.config,
        }

    @classmethod
    def from_dict(cls, payload: dict) -> "TimeGMM":
        return cls(
            times=payload["times"].float().cpu(),
            weights=payload["weights"].float().cpu(),
            means=payload["means"].float().cpu(),
            covs=payload["covs"].float().cpu(),
            config=dict(payload.get("config", {})),
        )
