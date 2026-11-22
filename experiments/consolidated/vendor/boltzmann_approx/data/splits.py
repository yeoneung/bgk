from __future__ import annotations

from dataclasses import dataclass

import torch

from .schema import BGKDataset


@dataclass(frozen=True)
class SplitIndices:
    train_idx: torch.Tensor
    val_idx: torch.Tensor
    split_mode: str
    seed: int
    val_ratio: float


def grouped_split_indices(dataset: BGKDataset, val_ratio: float, split_mode: str, seed: int) -> SplitIndices:
    n = dataset.rows
    generator = torch.Generator(device="cpu").manual_seed(seed)
    if split_mode == "row":
        perm = torch.randperm(n, generator=generator)
        val_len = max(1, int(n * val_ratio))
        return SplitIndices(perm[val_len:], perm[:val_len], split_mode, seed, val_ratio)
    group = dataset.group_tensor(split_mode).cpu().long()
    unique = torch.unique(group)
    perm_groups = unique[torch.randperm(unique.numel(), generator=generator)]
    val_group_count = max(1, int(unique.numel() * val_ratio))
    val_groups = perm_groups[:val_group_count]
    val_mask = torch.isin(group, val_groups)
    train_idx = torch.where(~val_mask)[0]
    val_idx = torch.where(val_mask)[0]
    # Hard leakage check.
    train_groups = torch.unique(group[train_idx])
    overlap = torch.isin(train_groups, val_groups)
    if bool(overlap.any()):
        raise AssertionError(f"Grouped split leakage for {split_mode}")
    return SplitIndices(train_idx, val_idx, split_mode, seed, val_ratio)
