from __future__ import annotations

from pathlib import Path
from typing import Any

import torch

from .schema import BASE_GROUP_KEYS, BGKDataset, BGK_REQUIRED, GROUP_KEYS, REFERENCE_KIND_DIFFERENT_INITIAL, ReferenceDataset


def _normalize_metadata(md: dict[str, Any]) -> dict[str, Any]:
    out = dict(md)
    if "time_grid" in out and not isinstance(out["time_grid"], torch.Tensor):
        out["time_grid"] = torch.tensor(out["time_grid"], dtype=torch.float32)
    out.setdefault("schema_version", "legacy-or-v1")
    return out


def infer_group_ids_from_archive_layout(data: dict[str, Any]) -> tuple[dict[str, Any], bool]:
    if all(k in data for k in BASE_GROUP_KEYS):
        return data, False
    md = data.get("metadata", {})
    needed = ["N", "num_time_points", "repeats_per_initial", "num_initial_conditions"]
    if not all(k in md for k in needed):
        return data, False
    n_particles = int(md["N"])
    nt = int(md["num_time_points"])
    reps = int(md["repeats_per_initial"])
    n_ic = int(md["num_initial_conditions"])
    total = int(data["x0"].shape[0])
    expected = n_ic * reps * nt * n_particles
    if total != expected:
        raise ValueError(f"Cannot infer group ids: total={total}, expected={expected}")
    row = torch.arange(total, dtype=torch.long)
    out = dict(data)
    out["particle_idx"] = row % n_particles
    out["time_idx"] = (row // n_particles) % nt
    out["rep_idx"] = (row // (n_particles * nt)) % reps
    out["ic_idx"] = row // (n_particles * nt * reps)
    return out, True


def load_bgk_dataset(path: str | Path, *, validate: bool = True, infer_groups: bool = True) -> BGKDataset:
    path = Path(path)
    raw = torch.load(path, map_location="cpu", weights_only=True)
    inferred = False
    if infer_groups:
        raw, inferred = infer_group_ids_from_archive_layout(raw)
    md = _normalize_metadata(raw.get("metadata", {}))
    ds = BGKDataset(
        x0=raw["x0"].float().contiguous(),
        v0=raw["v0"].float().contiguous(),
        t=raw["t"].float().contiguous(),
        xt=raw["xt"].float().contiguous(),
        vt=raw["vt"].float().contiguous(),
        metadata=md,
        ic_idx=raw.get("ic_idx"),
        rep_idx=raw.get("rep_idx"),
        time_idx=raw.get("time_idx"),
        particle_idx=raw.get("particle_idx"),
        distribution_idx=raw.get("distribution_idx"),
        source_path=path,
        group_ids_inferred=inferred,
    )
    for key in GROUP_KEYS:
        val = getattr(ds, key)
        if val is not None:
            setattr(ds, key, val.long().contiguous())
    if validate:
        ds.validate()
    return ds


def load_reference_dataset(
    path: str | Path,
    *,
    reference_kind: str = REFERENCE_KIND_DIFFERENT_INITIAL,
    validate: bool = True,
) -> ReferenceDataset:
    path = Path(path)
    raw = torch.load(path, map_location="cpu", weights_only=True)
    if all(k in raw for k in ["x_init", "v_init", "target_times", "xt_exact", "vt_exact"]):
        ref = ReferenceDataset(
            x_init=raw["x_init"].float().contiguous(),
            v_init=raw["v_init"].float().contiguous(),
            target_times=raw["target_times"].float().contiguous(),
            xt_exact=raw["xt_exact"].float().contiguous(),
            vt_exact=raw["vt_exact"].float().contiguous(),
            reference_kind=reference_kind,
            source_path=path,
            metadata={"source_path": str(path), "reference_kind": reference_kind, "schema": "legacy_reference"},
        )
    elif all(k in raw for k in BGK_REQUIRED):
        ref = bgk_dataset_to_reference(load_bgk_dataset(path, validate=validate), reference_kind=reference_kind)
    else:
        keys = ", ".join(sorted(raw))
        raise KeyError(f"Unsupported reference dataset schema in {path}: keys={keys}")
    if validate:
        ref.validate()
    return ref


def bgk_dataset_to_reference(dataset: BGKDataset, *, reference_kind: str) -> ReferenceDataset:
    """View a framework BGK training dataset as an aggregate distribution reference.

    The old reference files store one initial ensemble with an explicit repeat
    axis. Framework datasets instead store rows keyed by
    (initial-condition, repeat, particle, time).  For distribution-level
    evaluation we preserve every identity as one reference particle and use a
    singleton repeat axis:

        vt_exact.shape == [1, num_times, num_identities, dim].

    This keeps the evaluator generic: it compares the empirical target
    distribution at each time against model samples conditioned on the matching
    initial rows, without assuming a special "exact" file schema.
    """
    if dataset.time_idx is None or dataset.particle_idx is None:
        raise KeyError("BGK reference conversion requires time_idx and particle_idx group ids")
    time_idx = dataset.time_idx.long().reshape(-1)
    particle_idx = dataset.particle_idx.long().reshape(-1)
    ic_idx = dataset.ic_idx.long().reshape(-1) if dataset.ic_idx is not None else torch.zeros_like(time_idx)
    rep_idx = dataset.rep_idx.long().reshape(-1) if dataset.rep_idx is not None else torch.zeros_like(time_idx)

    n_times = int(time_idx.max().item()) + 1
    n_ic = int(ic_idx.max().item()) + 1
    n_rep = int(rep_idx.max().item()) + 1
    n_particles = int(particle_idx.max().item()) + 1
    n_identities = n_ic * n_rep * n_particles
    expected_rows = n_identities * n_times
    if dataset.rows != expected_rows:
        raise ValueError(f"Cannot convert non-rectangular BGK dataset to reference: rows={dataset.rows}, expected={expected_rows}")

    identity_id = ((ic_idx * n_rep + rep_idx) * n_particles + particle_idx).long()
    linear_key = identity_id * n_times + time_idx
    order = torch.argsort(linear_key)
    sorted_key = linear_key[order]
    expected_key = torch.arange(expected_rows, dtype=sorted_key.dtype)
    if not torch.equal(sorted_key.cpu(), expected_key):
        raise ValueError("Cannot convert BGK dataset to reference: missing or duplicate identity/time rows")

    x0 = dataset.x0[order].reshape(n_identities, n_times, dataset.dim)
    v0 = dataset.v0[order].reshape(n_identities, n_times, dataset.dim)
    xt = dataset.xt[order].reshape(n_identities, n_times, dataset.dim)
    vt = dataset.vt[order].reshape(n_identities, n_times, dataset.dim)
    t = dataset.t[order].reshape(n_identities, n_times)
    target_times = t[0].float().contiguous()
    if not torch.allclose(t, target_times.unsqueeze(0).expand_as(t), atol=1e-6, rtol=1e-6):
        raise ValueError("Cannot convert BGK dataset to reference: target times differ across identities")

    return ReferenceDataset(
        x_init=x0[:, 0].float().contiguous(),
        v_init=v0[:, 0].float().contiguous(),
        target_times=target_times,
        xt_exact=xt.permute(1, 0, 2).unsqueeze(0).float().contiguous(),
        vt_exact=vt.permute(1, 0, 2).unsqueeze(0).float().contiguous(),
        reference_kind=reference_kind,
        source_path=dataset.source_path,
        metadata={
            "source_path": str(dataset.source_path) if dataset.source_path else None,
            "reference_kind": reference_kind,
            "schema": "bgk_dataset",
            "num_initial_conditions": n_ic,
            "repeats_per_initial": n_rep,
            "num_particles": n_particles,
            "num_identities": n_identities,
            "num_time_points": n_times,
        },
    )


def save_bgk_dataset(dataset: BGKDataset, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(dataset.as_dict(), path)


def concat_bgk_datasets(datasets: list[BGKDataset], *, distribution_names: list[str] | None = None, source_role: str | None = None) -> BGKDataset:
    """Concatenate rectangular BGK row datasets and add dense distribution ids.

    `ic_idx` is offset per component so grouped splitting by initial condition
    remains leakage-safe after concatenation.  `distribution_idx` is assigned by
    component order regardless of whether the source datasets already carry it;
    this makes downstream metrics and plots unambiguous for multi-distribution
    experiments.
    """
    if not datasets:
        raise ValueError("concat_bgk_datasets requires at least one dataset")
    names = distribution_names or [f"distribution_{i}" for i in range(len(datasets))]
    if len(names) != len(datasets):
        raise ValueError("distribution_names length must match datasets")

    required = {key: torch.cat([getattr(ds, key).cpu() for ds in datasets], dim=0).contiguous() for key in BGK_REQUIRED}
    group_tensors: dict[str, torch.Tensor] = {}
    ic_offset = 0
    for i, ds in enumerate(datasets):
        rows = ds.rows
        if ds.ic_idx is not None:
            group_tensors.setdefault("ic_idx", [])
            group_tensors["ic_idx"].append(ds.ic_idx.cpu().long() + ic_offset)
            ic_offset += int(ds.ic_idx.max().item()) + 1 if ds.ic_idx.numel() else 0
        for key in ("rep_idx", "time_idx", "particle_idx"):
            val = getattr(ds, key)
            if val is not None:
                group_tensors.setdefault(key, [])
                group_tensors[key].append(val.cpu().long())
        group_tensors.setdefault("distribution_idx", [])
        group_tensors["distribution_idx"].append(torch.full((rows,), i, dtype=torch.long))
    groups = {key: torch.cat(vals, dim=0).contiguous() for key, vals in group_tensors.items()}
    metadata = {
        "schema_version": "boltzmann-approx-v1-multidistribution",
        "source_role": source_role,
        "distribution_names": list(names),
        "component_datasets": [
            {
                "name": names[i],
                "source_path": str(ds.source_path) if ds.source_path else None,
                "rows": ds.rows,
                "metadata": ds.metadata,
            }
            for i, ds in enumerate(datasets)
        ],
    }
    first_grid = datasets[0].metadata.get("time_grid")
    if first_grid is not None:
        metadata["time_grid"] = first_grid
    out = BGKDataset(**required, metadata=metadata, **groups)
    out.validate()
    return out
