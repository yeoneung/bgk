from __future__ import annotations

import torch


def velocity_moments(v: torch.Tensor) -> dict[str, torch.Tensor]:
    v = v.reshape(-1, v.shape[-1]).float()
    mean = v.mean(dim=0)
    centered = v - mean
    cov = centered.T @ centered / max(1, v.shape[0])
    temp = torch.trace(cov) / v.shape[-1]
    kinetic_energy = 0.5 * v.square().sum(dim=1).mean()
    return {"mean": mean, "covariance": cov, "temperature": temp, "kinetic_energy": kinetic_energy}


def sliced_wasserstein(x: torch.Tensor, y: torch.Tensor, num_projections: int = 128, seed: int = 0) -> torch.Tensor:
    x = x.reshape(-1, x.shape[-1]).float()
    y = y.reshape(-1, y.shape[-1]).float()
    n = min(x.shape[0], y.shape[0])
    if n <= 0:
        return torch.tensor(float("nan"), device=x.device)
    gen = torch.Generator(device=x.device).manual_seed(seed)
    if x.shape[0] > n:
        x = x[torch.randperm(x.shape[0], generator=gen, device=x.device)[:n]]
    if y.shape[0] > n:
        y = y[torch.randperm(y.shape[0], generator=gen, device=y.device)[:n]]
    dirs = torch.randn(num_projections, x.shape[-1], generator=gen, device=x.device)
    dirs = dirs / dirs.norm(dim=1, keepdim=True).clamp_min(1e-12)
    xp = x @ dirs.T
    yp = y @ dirs.T
    xs = torch.sort(xp, dim=0).values
    ys = torch.sort(yp, dim=0).values
    return torch.mean(torch.abs(xs - ys))


def rbf_mmd(x: torch.Tensor, y: torch.Tensor, max_points: int = 4096, seed: int = 0) -> torch.Tensor:
    x = x.reshape(-1, x.shape[-1]).float()
    y = y.reshape(-1, y.shape[-1]).float()
    gen = torch.Generator(device=x.device).manual_seed(seed)
    if x.shape[0] > max_points:
        x = x[torch.randperm(x.shape[0], generator=gen, device=x.device)[:max_points]]
    if y.shape[0] > max_points:
        y = y[torch.randperm(y.shape[0], generator=gen, device=y.device)[:max_points]]
    z = torch.cat([x, y], dim=0)
    d2 = torch.cdist(z, z).square()
    med = torch.median(d2[d2 > 0]).clamp_min(1e-6)
    gamma = 1.0 / (2.0 * med)
    kxx = torch.exp(-gamma * torch.cdist(x, x).square()).mean()
    kyy = torch.exp(-gamma * torch.cdist(y, y).square()).mean()
    kxy = torch.exp(-gamma * torch.cdist(x, y).square()).mean()
    return kxx + kyy - 2 * kxy


def component_w1(x: torch.Tensor, y: torch.Tensor) -> list[float]:
    x = x.reshape(-1, x.shape[-1]).float().cpu()
    y = y.reshape(-1, y.shape[-1]).float().cpu()
    n = min(x.shape[0], y.shape[0])
    vals = []
    for j in range(x.shape[-1]):
        vals.append(float(torch.mean(torch.abs(torch.sort(x[:n, j]).values - torch.sort(y[:n, j]).values))))
    return vals
