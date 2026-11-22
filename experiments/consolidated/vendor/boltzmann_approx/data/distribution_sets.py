from __future__ import annotations

import copy
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

from boltzmann_approx.data.builders import DatasetConfig, build_conditional_bgk_dataset
from boltzmann_approx.data.io import concat_bgk_datasets, load_bgk_dataset
from boltzmann_approx.data.schema import BGKDataset

ROLES = ("train", "validation", "test")
DATASET_CONFIG_KEYS = set(DatasetConfig.__dataclass_fields__)


@dataclass(frozen=True)
class NamedBGKDataset:
    role: str
    name: str
    path: Path
    dataset: BGKDataset
    distribution_kind: str | None = None
    source: str = "path"


@dataclass(frozen=True)
class ResolvedDistributionSets:
    role_datasets: dict[str, list[NamedBGKDataset]]
    resolved_spec: dict[str, Any]

    def combined(self, role: str) -> BGKDataset:
        entries = self.role_datasets.get(role, [])
        if not entries:
            raise KeyError(f"No datasets for role={role!r}")
        return concat_bgk_datasets(
            [entry.dataset for entry in entries],
            distribution_names=[entry.name for entry in entries],
            source_role=role,
        )


def _slug(value: str) -> str:
    return "".join(ch if ch.isalnum() else "_" for ch in value.lower()).strip("_") or "distribution"


def _as_entry_list(value: Any) -> list[dict[str, Any]]:
    if value is None:
        return []
    if not isinstance(value, list):
        raise TypeError("distribution set entries must be a list")
    out: list[dict[str, Any]] = []
    for item in value:
        if isinstance(item, str):
            out.append({"distribution": item})
        elif isinstance(item, dict):
            out.append(dict(item))
        else:
            raise TypeError(f"Unsupported distribution set entry type {type(item)!r}")
    return out


def _sets_from_spec(spec: dict[str, Any]) -> dict[str, list[dict[str, Any]]]:
    if "sets" in spec:
        raw_sets = spec["sets"]
        if not isinstance(raw_sets, dict):
            raise TypeError("distribution_sets.sets must be an object")
        return {role: _as_entry_list(raw_sets.get(role, [])) for role in ROLES}
    return {role: _as_entry_list(spec.get(role, [])) for role in ROLES}


def _catalog_from_spec(spec: dict[str, Any]) -> dict[str, dict[str, Any]]:
    raw = spec.get("catalog", spec.get("distributions", {}))
    if not isinstance(raw, dict):
        raise TypeError("distribution_sets.catalog/distributions must be an object")
    return {str(name): dict(value) for name, value in raw.items()}


def _dataset_cfg_from_parts(defaults: dict[str, Any], distribution: dict[str, Any], entry: dict[str, Any], role: str, root: Path, index: int) -> DatasetConfig:
    payload: dict[str, Any] = {}
    payload.update(defaults)
    payload.update(distribution)
    payload.update({k: v for k, v in entry.items() if k in DATASET_CONFIG_KEYS})
    name = str(entry.get("name") or entry.get("distribution") or payload.get("distribution_name") or f"{role}_{index}")
    payload.setdefault("distribution_name", name)
    payload.setdefault("save_path", str(root / role / f"{index:02d}_{_slug(name)}.pt"))
    if "kind" in entry and "distribution_kind" not in payload:
        payload["distribution_kind"] = entry["kind"]
    if "kind" in distribution and "distribution_kind" not in payload:
        payload["distribution_kind"] = distribution["kind"]
    return DatasetConfig(**{k: v for k, v in payload.items() if k in DATASET_CONFIG_KEYS})


def _entry_name(entry: dict[str, Any], distribution: dict[str, Any], cfg: DatasetConfig | None, role: str, index: int) -> str:
    return str(
        entry.get("name")
        or entry.get("distribution")
        or distribution.get("name")
        or (cfg.distribution_name if cfg is not None else None)
        or f"{role}_{index}"
    )


def prepare_distribution_sets(
    spec: dict[str, Any],
    *,
    run_dir: str | Path | None = None,
    progress: bool = False,
    materialize: bool = True,
    roles: Iterable[str] | None = None,
) -> ResolvedDistributionSets:
    """Load or generate role-labelled train/validation/test distributions.

    Supported configuration shape:

    ```json
    {
      "root": "rough/data/example_sets",
      "defaults": {"Tfinal": 1.0, "num_time_points": 10, "...": "..."},
      "catalog": {
        "A": {"distribution_kind": "bimodal", "shift": 2.0},
        "D": {"distribution_kind": "monomodal", "monomodal_temperature": 1.0}
      },
      "sets": {
        "train": [{"distribution": "A", "base_seed": 10}],
        "validation": [{"distribution": "A", "base_seed": 20}],
        "test": [{"distribution": "D", "base_seed": 30}]
      }
    }
    ```

    Entries may also specify `"path"` to use an existing `.pt` dataset instead
    of generating it.  Generated datasets are saved once and then reused.
    """
    if not isinstance(spec, dict):
        raise TypeError("distribution_sets must be a JSON object")
    root = Path(spec.get("root") or (Path(run_dir) / "data" / "distribution_sets" if run_dir else "rough/data/distribution_sets"))
    defaults = dict(spec.get("defaults", {}))
    catalog = _catalog_from_spec(spec)
    sets = _sets_from_spec(spec)
    roles_to_materialize = set(ROLES if roles is None else roles)
    unknown_roles = roles_to_materialize.difference(ROLES)
    if unknown_roles:
        raise ValueError(f"Unknown distribution-set roles: {sorted(unknown_roles)}")
    role_datasets: dict[str, list[NamedBGKDataset]] = {role: [] for role in ROLES}
    resolved: dict[str, Any] = {
        "schema_version": "boltzmann-approx-distribution-sets-v1",
        "root": str(root),
        "defaults": copy.deepcopy(defaults),
        "catalog": copy.deepcopy(catalog),
        "sets": {role: [] for role in ROLES},
    }

    for role, entries in sets.items():
        for index, entry in enumerate(entries):
            dist_name = entry.get("distribution")
            distribution = dict(catalog.get(str(dist_name), {})) if dist_name is not None else {}
            if dist_name is not None and not distribution and "path" not in entry:
                raise KeyError(f"distribution_sets.{role}[{index}] references unknown distribution {dist_name!r}")
            cfg: DatasetConfig | None = None
            path_value = entry.get("path")
            source = "path"
            if path_value is None:
                cfg = _dataset_cfg_from_parts(defaults, distribution, entry, role, root, index)
                path = Path(cfg.save_path)
                source = "generated"
            elif "config" in entry and isinstance(entry["config"], dict):
                # Resolved specs store both the final path and the exact
                # DatasetConfig.  If the file is absent, this still lets later
                # phases materialize a role that was skipped during training
                # (for example test distributions).
                cfg = DatasetConfig(**{k: v for k, v in entry["config"].items() if k in DATASET_CONFIG_KEYS})
                path = Path(path_value)
                source = str(entry.get("source", "generated"))
            else:
                path = Path(path_value)
            should_materialize = materialize and role in roles_to_materialize
            if should_materialize and cfg is not None and not path.exists():
                print(
                    f"Materializing distribution-set dataset role={role} name={_entry_name(entry, distribution, cfg, role, index)} "
                    f"path={path} rows={cfg.num_initial_conditions * cfg.repeats_per_initial * cfg.num_time_points * cfg.N:,}",
                    flush=True,
                )
                build_conditional_bgk_dataset(cfg, save=True, progress=progress)
            elif should_materialize and not path.exists():
                raise FileNotFoundError(f"Distribution-set dataset path does not exist and cannot be generated: {path}")
            if should_materialize:
                dataset = load_bgk_dataset(path)
            else:
                dataset = None  # type: ignore[assignment]
            name = _entry_name(entry, distribution, cfg, role, index)
            kind = str((cfg.distribution_kind if cfg else entry.get("distribution_kind") or distribution.get("distribution_kind") or distribution.get("kind") or "")) or None
            if dataset is not None:
                dataset.metadata = dict(dataset.metadata) | {
                    "distribution_name": name,
                    "distribution_kind": kind,
                    "distribution_role": role,
                }
                role_datasets[role].append(
                    NamedBGKDataset(
                        role=role,
                        name=name,
                        path=path,
                        dataset=dataset,
                        distribution_kind=kind,
                        source=source,
                    )
                )
            resolved["sets"][role].append(
                {
                    "role": role,
                    "name": name,
                    "path": str(path),
                    "distribution": dist_name,
                    "distribution_kind": kind,
                    "source": source,
                    "rows": int(dataset.rows) if dataset is not None else None,
                    "config": cfg.__dict__ if cfg is not None else None,
                }
            )
    return ResolvedDistributionSets(role_datasets=role_datasets, resolved_spec=resolved)
