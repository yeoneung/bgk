from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn

from .embeddings import FourierTimeEmbedding


@dataclass(frozen=True)
class CVAEConfig:
    state_dim: int = 3
    latent_dim: int = 16
    hidden_dim: int = 256
    time_embed_dim: int = 32
    num_fourier_frequencies: int = 8


def mlp(sizes: list[int], activation: type[nn.Module] = nn.SiLU, layer_norm: bool = True) -> nn.Sequential:
    layers: list[nn.Module] = []
    for i in range(len(sizes) - 1):
        layers.append(nn.Linear(sizes[i], sizes[i + 1]))
        if i < len(sizes) - 2:
            layers.append(activation())
            if layer_norm:
                layers.append(nn.LayerNorm(sizes[i + 1]))
    return nn.Sequential(*layers)


class BGKConditionalVAE(nn.Module):
    def __init__(
        self,
        state_dim: int = 3,
        latent_dim: int = 16,
        hidden_dim: int = 256,
        time_embed_dim: int = 32,
        num_fourier_frequencies: int = 8,
    ):
        super().__init__()
        self.state_dim = state_dim
        self.latent_dim = latent_dim
        self.time_embed_dim = time_embed_dim
        self.time_embed = FourierTimeEmbedding(time_embed_dim, num_fourier_frequencies)
        cond_dim = 2 * state_dim + time_embed_dim
        target_dim = 2 * state_dim
        self.encoder = mlp([cond_dim + target_dim, hidden_dim, hidden_dim * 2, hidden_dim])
        self.fc_mu = nn.Linear(hidden_dim, latent_dim)
        self.fc_logvar = nn.Linear(hidden_dim, latent_dim)
        self.decoder = mlp([cond_dim + latent_dim, hidden_dim, hidden_dim * 2, hidden_dim, target_dim])

    @classmethod
    def from_config(cls, cfg: CVAEConfig | dict) -> "BGKConditionalVAE":
        if isinstance(cfg, dict):
            cfg = CVAEConfig(**{k: cfg[k] for k in CVAEConfig.__dataclass_fields__ if k in cfg})
        return cls(
            state_dim=cfg.state_dim,
            latent_dim=cfg.latent_dim,
            hidden_dim=cfg.hidden_dim,
            time_embed_dim=cfg.time_embed_dim,
            num_fourier_frequencies=cfg.num_fourier_frequencies,
        )

    def encode(self, x0, v0, t, xt, vt):
        t_emb = self.time_embed(t)
        h = self.encoder(torch.cat([x0, v0, t_emb, xt, vt], dim=1))
        return self.fc_mu(h), self.fc_logvar(h)

    def reparameterize(self, mu, logvar):
        std = torch.exp(0.5 * logvar)
        return mu + torch.randn_like(std) * std

    def decode_raw(self, x0, v0, t, z):
        t_emb = self.time_embed(t)
        out = self.decoder(torch.cat([x0, v0, t_emb, z], dim=1))
        xt_raw = out[:, : self.state_dim]
        vt = out[:, self.state_dim :]
        return xt_raw, vt

    def forward(self, x0, v0, t, xt, vt):
        mu, logvar = self.encode(x0, v0, t, xt, vt)
        z = self.reparameterize(mu, logvar)
        xt_raw, vt_pred = self.decode_raw(x0, v0, t, z)
        return xt_raw, vt_pred, mu, logvar

    @torch.no_grad()
    def sample(self, x0, v0, t, num_samples: int = 1):
        self.eval()
        xt_list, vt_list = [], []
        for _ in range(num_samples):
            z = torch.randn(x0.shape[0], self.latent_dim, device=x0.device)
            xt_raw, vt = self.decode_raw(x0, v0, t, z)
            xt_list.append(xt_raw % 1.0)
            vt_list.append(vt)
        return torch.stack(xt_list, dim=0), torch.stack(vt_list, dim=0)
