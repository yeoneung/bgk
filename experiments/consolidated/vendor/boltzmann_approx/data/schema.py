from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch

BGK_REQUIRED = ("x0", "v0", "t", "xt", "vt")
BASE_GROUP_KEYS = ("ic_idx", "rep_idx", "time_idx", "particle_idx")
EXTRA_GROUP_KEYS = ("distribution_idx",)
GROUP_KEYS = BASE_GROUP_KEYS + EXTRA_GROUP_KEYS
REFERENCE_KIND_DIFFERENT_INITIAL = "different_initial_distribution"
REFERENCE_KIND_TRAINING_DISTRIBUTION = "training_distribution"
REFERENCE_KIND_TRAINING_DISTRIBUTION_HOLDOUT = "training_distribution_holdout"


@dataclass
class BGKDataset:
    x0: torch.Tensor
    v0: torch.Tensor
    t: torch.Tensor
    xt: torch.Tensor
    vt: torch.Tensor
    metadata: dict[str, Any]
    ic_idx: torch.Tensor | None = None
    rep_idx: torch.Tensor | None = None
    time_idx: torch.Tensor | None = None
    particle_idx: torch.Tensor | None = None
    distribution_idx: torch.Tensor | None = None
    source_path: Path | None = None
    group_ids_inferred: bool = False

    @property
    def rows(self) -> int:
        return int(self.x0.shape[0])

    @property
    def dim(self) -> int:
        return int(self.x0.shape[-1])

    def as_dict(self) -> dict[str, Any]:
        out = {"x0": self.x0, "v0": self.v0, "t": self.t, "xt": self.xt, "vt": self.vt, "metadata": self.metadata}
        for key in GROUP_KEYS:
            val = getattr(self, key)
            if val is not None:
                out[key] = val
        return out

    def group_tensor(self, key: str) -> torch.Tensor:
        if key not in GROUP_KEYS:
            raise ValueError(f"Unsupported split/group key {key!r}")
        val = getattr(self, key)
        if val is None:
            raise KeyError(f"Dataset has no group key {key!r}")
        return val

    def validate(self) -> None:
        rows = self.rows
        dim = self.dim
        for key in BGK_REQUIRED:
            value = getattr(self, key)
            if not isinstance(value, torch.Tensor):
                raise TypeError(f"{key} must be a tensor")
            if int(value.shape[0]) != rows:
                raise ValueError(f"{key} rows={value.shape[0]} != x0 rows={rows}")
        if self.t.ndim != 2 or int(self.t.shape[1]) != 1:
            raise ValueError(f"t must have shape [rows,1], got {tuple(self.t.shape)}")
        for key in ["v0", "xt", "vt"]:
            value = getattr(self, key)
            if value.ndim != 2 or int(value.shape[1]) != dim:
                raise ValueError(f"{key} must have shape [rows,{dim}], got {tuple(value.shape)}")
        for key in GROUP_KEYS:
            value = getattr(self, key)
            if value is not None and int(value.shape[0]) != rows:
                raise ValueError(f"{key} rows={value.shape[0]} != {rows}")
        md_dim = self.metadata.get("dim")
        if md_dim is not None and int(md_dim) != dim:
            raise ValueError(f"metadata dim={md_dim} != tensor dim={dim}")
        if self.time_idx is not None and "time_grid" in self.metadata:
            grid = self.metadata["time_grid"]
            if not isinstance(grid, torch.Tensor):
                grid = torch.tensor(grid, dtype=torch.float32)
            grid = grid.float().reshape(-1)
            if self.time_idx.numel() and int(self.time_idx.max()) >= int(grid.numel()):
                raise ValueError("time_idx exceeds metadata time_grid length")


@dataclass
class ReferenceDataset:
    x_init: torch.Tensor
    v_init: torch.Tensor
    target_times: torch.Tensor
    xt_exact: torch.Tensor
    vt_exact: torch.Tensor
    reference_kind: str = REFERENCE_KIND_DIFFERENT_INITIAL
    source_path: Path | None = None
    metadata: dict[str, Any] | None = None

    def validate(self) -> None:
        n, dim = self.x_init.shape
        if tuple(self.v_init.shape) != (n, dim):
            raise ValueError("v_init shape must match x_init")
        if self.target_times.ndim != 1:
            raise ValueError("target_times must be rank-1")
        r, t, n2, dim2 = self.vt_exact.shape
        if self.xt_exact.shape != self.vt_exact.shape:
            raise ValueError("xt_exact shape must match vt_exact")
        if n2 != n or dim2 != dim:
            raise ValueError("reference trajectory particle/dim shape does not match x_init/v_init")
        if t != self.target_times.numel():
            raise ValueError("vt_exact time axis does not match target_times")
        if not self.reference_kind:
            raise ValueError("reference_kind must be a non-empty string")
