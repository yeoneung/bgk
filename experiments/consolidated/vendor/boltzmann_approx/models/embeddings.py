from __future__ import annotations

import math

import torch
from torch import nn


class FourierTimeEmbedding(nn.Module):
    def __init__(self, out_dim: int, num_frequencies: int = 8):
        super().__init__()
        self.num_frequencies = num_frequencies
        base_dim = 1 + 2 * num_frequencies
        self.proj = nn.Sequential(nn.Linear(base_dim, out_dim), nn.SiLU(), nn.Linear(out_dim, out_dim))
        freqs = 2.0 ** torch.arange(num_frequencies, dtype=torch.float32) * math.pi
        self.register_buffer("freqs", freqs, persistent=False)

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        angles = t * self.freqs.view(1, -1)
        features = torch.cat([t, torch.sin(angles), torch.cos(angles)], dim=1)
        return self.proj(features)
