from __future__ import annotations

import time
from collections.abc import Callable, Mapping
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch

from .bgk_simulator import (
    extract_state_at_fixed_times_exact,
    sample_initial_particles_anisotropic,
    sample_initial_particles_bimodal,
    sample_initial_particles_gaussian_mixture,
    sample_initial_particles_hot_cold,
    sample_initial_particles_monomodal,
    sample_initial_particles_ring,
    sample_initial_particles_shear,
    sample_initial_particles_spherical_shell,
    sample_initial_particles_student_t,
    sample_initial_particles_trimodal,
    sample_initial_particles_truncated_gaussian_2d,
    sample_initial_particles_truncated_inside_gaussian_2d,
    sample_initial_particles_vortex,
    sample_velocity_given_positions,
    simulate_markov_bgk_particles,
)
from .inhomogeneous_initial_distributions import (
    INHOMOGENEOUS_INITIAL_DISTRIBUTION_KINDS,
    sample_initial_particles_inhomogeneous,
    sample_positions_from_spatial_family,
)
from .r42_factorial import (
    R42_NUM_INITIAL_CONDITIONS,
    R42_NUM_TIME_POINTS,
    R42_PARTICLES_PER_IC,
    R42_REPEATS_PER_INITIAL,
    R42_SPATIAL_FAMILIES,
    R42_SPATIAL_PARAMETER_CATALOG,
    R42_VELOCITY_FAMILIES,
    R42_VELOCITY_PARAMETER_CATALOG,
    make_r42_ic_record,
)

CANONICAL_INITIAL_DISTRIBUTION_KINDS = (
    "bimodal",
    "monomodal",
    "anisotropic",
    "truncated_gaussian_2d",
    "truncated_inside_gaussian_2d",
    "trimodal",
    "ring",
    "hot_cold",
    "shear",
)

BRIDGE_INITIAL_DISTRIBUTION_KINDS = (
    "gaussian_mixture",
    "student_t",
    "spherical_shell",
    "vortex",
)

SUPPORTED_INITIAL_DISTRIBUTION_KINDS = (
    CANONICAL_INITIAL_DISTRIBUTION_KINDS
    + BRIDGE_INITIAL_DISTRIBUTION_KINDS
    + INHOMOGENEOUS_INITIAL_DISTRIBUTION_KINDS
)


@dataclass(frozen=True)
class DatasetConfig:
    num_initial_conditions: int = 30
    repeats_per_initial: int = 50
    N: int = 100
    dim: int = 3
    Tfinal: float = 1.0
    num_time_points: int = 10
    L: float = 1.0
    eps: float = 0.06
    jump_rate_per_particle: float = 1.0
    kernel_kind: str = "wrapped_gaussian"
    temperature_floor: float = 0.0
    base_seed: int = 42
    seed_strategy: str = "independent_streams"
    save_path: str = "rough/Two_modal_BGK_sample_fixed.pt"
    A: float = 1.0
    T1: float = 0.5
    T2: float = 0.5
    shift: float = 2.0
    distribution_name: str = "bimodal"
    distribution_kind: str = "bimodal"
    monomodal_mean: tuple[float, ...] | None = None
    monomodal_temperature: float = 1.0
    anisotropic_mean: tuple[float, ...] | None = None
    anisotropic_temperatures: tuple[float, ...] | None = None
    truncated_gaussian_2d_mean: tuple[float, float] | None = None
    truncated_gaussian_2d_covariance: (
        tuple[tuple[float, float], tuple[float, float]] | None
    ) = None
    truncated_gaussian_2d_lower: tuple[float, float] | None = None
    truncated_gaussian_2d_upper: tuple[float, float] | None = None
    truncated_gaussian_2d_remaining_temperature: float = 1.0
    truncated_inside_gaussian_2d_mean: tuple[float, float] | None = None
    truncated_inside_gaussian_2d_covariance: (
        tuple[tuple[float, float], tuple[float, float]] | None
    ) = None
    truncated_inside_gaussian_2d_lower: tuple[float, float] | None = None
    truncated_inside_gaussian_2d_upper: tuple[float, float] | None = None
    truncated_inside_gaussian_2d_remaining_temperature: float = 1.0
    trimodal_shift: float = 2.0
    trimodal_temperature: float = 0.45
    ring_radius: float = 2.0
    ring_radial_std: float = 0.2
    ring_vertical_temperature: float = 0.25
    hot_cold_cold_temperature: float = 0.25
    hot_cold_hot_temperature: float = 4.0
    hot_cold_hot_fraction: float = 0.1
    hot_cold_mean: tuple[float, ...] | None = None
    shear_amplitude: float = 2.0
    shear_temperature: float = 0.35
    gaussian_mixture_weights: tuple[float, ...] | None = None
    gaussian_mixture_means: tuple[tuple[float, ...], ...] | None = None
    gaussian_mixture_covariances: tuple[tuple[tuple[float, ...], ...], ...] | None = (
        None
    )
    gaussian_mixture_spatial_amplitudes: tuple[tuple[float, ...], ...] | None = None
    student_t_degrees_of_freedom: float = 5.0
    student_t_mean: tuple[float, ...] | None = None
    student_t_scale_matrix: tuple[tuple[float, ...], ...] | None = None
    spherical_shell_radius: float = 2.0
    spherical_shell_radial_std: float = 0.2
    spherical_shell_center: tuple[float, ...] | None = None
    vortex_amplitude: float = 2.0
    vortex_temperature: float = 0.35
    vortex_wavenumber: int = 1
    spatial_center: tuple[float, float] | None = None
    spatial_secondary_center: tuple[float, float] | None = None
    spatial_scale: float = 0.12
    spatial_hole_lower: tuple[float, float] | None = None
    spatial_hole_upper: tuple[float, float] | None = None
    spatial_density_amplitude: float = 0.8
    spatial_wavenumber: int = 2
    spatial_ring_radius: float = 0.28
    spatial_ring_width: float = 0.05
    spatial_band_width: float = 0.06
    spatial_velocity_amplitude: float = 1.5
    spatial_temperature: float = 0.25
    spatial_hot_temperature: float = 2.0
    perturb_position_at_collision: bool = True


def derive_dataset_seed(
    base_seed: int,
    stream: str,
    *,
    ic_idx: int,
    rep_idx: int = 0,
    seed_strategy: str = "independent_streams",
) -> int:
    """Derive reproducible, non-overlapping seeds for initial states and paths."""
    strategy = str(seed_strategy).lower().replace("-", "_")
    if strategy == "legacy_offsets":
        if stream == "initial":
            return int(base_seed + 10000 * ic_idx)
        if stream == "simulation":
            return int(base_seed + 100000 * ic_idx + rep_idx)
        raise ValueError(f"Unsupported seed stream={stream!r}")
    if strategy != "independent_streams":
        raise ValueError(
            "seed_strategy must be 'independent_streams' or 'legacy_offsets'"
        )
    stream_ids = {"initial": 0, "simulation": 1}
    if stream not in stream_ids:
        raise ValueError(f"Unsupported seed stream={stream!r}")
    state = np.random.SeedSequence(
        [int(base_seed), stream_ids[stream], int(ic_idx), int(rep_idx)]
    ).generate_state(1, dtype=np.uint64)
    return int(state[0])


def sample_initial_distribution(
    cfg: DatasetConfig, seed: int
) -> tuple[np.ndarray, np.ndarray]:
    """Sample positions and velocities from a configured initial distribution."""
    kind = cfg.distribution_kind.lower().replace("-", "_")
    if kind in INHOMOGENEOUS_INITIAL_DISTRIBUTION_KINDS:
        return sample_initial_particles_inhomogeneous(
            kind,
            cfg.N,
            cfg.dim,
            cfg.L,
            center=cfg.spatial_center,
            secondary_center=cfg.spatial_secondary_center,
            scale=cfg.spatial_scale,
            hole_lower=cfg.spatial_hole_lower,
            hole_upper=cfg.spatial_hole_upper,
            density_amplitude=cfg.spatial_density_amplitude,
            wavenumber=cfg.spatial_wavenumber,
            ring_radius=cfg.spatial_ring_radius,
            ring_width=cfg.spatial_ring_width,
            band_width=cfg.spatial_band_width,
            velocity_amplitude=cfg.spatial_velocity_amplitude,
            temperature=cfg.spatial_temperature,
            hot_temperature=cfg.spatial_hot_temperature,
            seed=seed,
        )
    if kind in {"bimodal", "two_modal", "two_mode", "mixture2"}:
        return sample_initial_particles_bimodal(
            cfg.N, cfg.dim, cfg.L, cfg.A, cfg.T1, cfg.T2, cfg.shift, seed
        )
    if kind in {"monomodal", "mono_modal", "maxwellian", "single_gaussian", "gaussian"}:
        return sample_initial_particles_monomodal(
            cfg.N,
            cfg.dim,
            cfg.L,
            cfg.monomodal_mean,
            cfg.monomodal_temperature,
            seed,
        )
    if kind in {
        "anisotropic",
        "anisotropic_gaussian",
        "diagonal_gaussian",
        "anisotropic_maxwellian",
    }:
        return sample_initial_particles_anisotropic(
            cfg.N,
            cfg.dim,
            cfg.L,
            cfg.anisotropic_mean,
            cfg.anisotropic_temperatures,
            seed,
        )
    if kind in {
        "truncated_gaussian_2d",
        "truncated_2d_gaussian",
        "truncated_bivariate_gaussian",
    }:
        return sample_initial_particles_truncated_gaussian_2d(
            cfg.N,
            cfg.dim,
            cfg.L,
            cfg.truncated_gaussian_2d_mean,
            cfg.truncated_gaussian_2d_covariance,
            cfg.truncated_gaussian_2d_lower,
            cfg.truncated_gaussian_2d_upper,
            cfg.truncated_gaussian_2d_remaining_temperature,
            seed,
        )
    if kind in {
        "truncated_inside_gaussian_2d",
        "inside_truncated_gaussian_2d",
        "gaussian_2d_with_hole",
    }:
        return sample_initial_particles_truncated_inside_gaussian_2d(
            cfg.N,
            cfg.dim,
            cfg.L,
            cfg.truncated_inside_gaussian_2d_mean,
            cfg.truncated_inside_gaussian_2d_covariance,
            cfg.truncated_inside_gaussian_2d_lower,
            cfg.truncated_inside_gaussian_2d_upper,
            cfg.truncated_inside_gaussian_2d_remaining_temperature,
            seed,
        )
    if kind in {"trimodal", "tri_modal", "three_modal", "mixture3"}:
        return sample_initial_particles_trimodal(
            cfg.N,
            cfg.dim,
            cfg.L,
            cfg.trimodal_shift,
            cfg.trimodal_temperature,
            seed,
        )
    if kind in {"ring", "velocity_ring", "annulus"}:
        return sample_initial_particles_ring(
            cfg.N,
            cfg.dim,
            cfg.L,
            cfg.ring_radius,
            cfg.ring_radial_std,
            cfg.ring_vertical_temperature,
            seed,
        )
    if kind in {"hot_cold", "hotcold", "heavy_tail", "temperature_mixture"}:
        return sample_initial_particles_hot_cold(
            cfg.N,
            cfg.dim,
            cfg.L,
            cfg.hot_cold_cold_temperature,
            cfg.hot_cold_hot_temperature,
            cfg.hot_cold_hot_fraction,
            cfg.hot_cold_mean,
            seed,
        )
    if kind in {"shear", "spatial_shear", "shear_flow"}:
        return sample_initial_particles_shear(
            cfg.N,
            cfg.dim,
            cfg.L,
            cfg.shear_amplitude,
            cfg.shear_temperature,
            seed,
        )
    if kind in {
        "gaussian_mixture",
        "general_gaussian_mixture",
        "full_covariance_mixture",
        "gmm",
    }:
        return sample_initial_particles_gaussian_mixture(
            cfg.N,
            cfg.dim,
            cfg.L,
            cfg.gaussian_mixture_weights,
            cfg.gaussian_mixture_means,
            cfg.gaussian_mixture_covariances,
            cfg.gaussian_mixture_spatial_amplitudes,
            seed,
        )
    if kind in {"student_t", "multivariate_student_t", "elliptical_student_t"}:
        return sample_initial_particles_student_t(
            cfg.N,
            cfg.dim,
            cfg.L,
            cfg.student_t_degrees_of_freedom,
            cfg.student_t_mean,
            cfg.student_t_scale_matrix,
            seed,
        )
    if kind in {"spherical_shell", "velocity_shell", "shell"}:
        return sample_initial_particles_spherical_shell(
            cfg.N,
            cfg.dim,
            cfg.L,
            cfg.spherical_shell_radius,
            cfg.spherical_shell_radial_std,
            cfg.spherical_shell_center,
            seed,
        )
    if kind in {"vortex", "vortex_flow", "spatial_vortex"}:
        return sample_initial_particles_vortex(
            cfg.N,
            cfg.dim,
            cfg.L,
            cfg.vortex_amplitude,
            cfg.vortex_temperature,
            cfg.vortex_wavenumber,
            seed,
        )
    raise ValueError(f"Unsupported initial distribution_kind={cfg.distribution_kind!r}")


def build_conditional_bgk_dataset(
    cfg: DatasetConfig,
    *,
    save: bool = True,
    progress: bool = True,
    initial_state_sampler: Callable[
        [DatasetConfig, int, int], tuple[np.ndarray, np.ndarray]
    ]
    | None = None,
    simulation_seed_provider: Callable[[DatasetConfig, int, int], int] | None = None,
    metadata_overrides: Mapping[str, Any] | None = None,
) -> dict:
    Path(cfg.save_path).parent.mkdir(parents=True, exist_ok=True)
    time_grid = np.linspace(0.0, cfg.Tfinal, cfg.num_time_points + 1, dtype=np.float32)[
        1:
    ]
    rows = (
        cfg.num_initial_conditions
        * cfg.repeats_per_initial
        * cfg.num_time_points
        * cfg.N
    )
    x0 = np.empty((rows, cfg.dim), dtype=np.float32)
    v0 = np.empty((rows, cfg.dim), dtype=np.float32)
    t_rows = np.empty((rows, 1), dtype=np.float32)
    xt = np.empty((rows, cfg.dim), dtype=np.float32)
    vt = np.empty((rows, cfg.dim), dtype=np.float32)
    ic_idx = np.empty(rows, dtype=np.int64)
    rep_idx = np.empty(rows, dtype=np.int64)
    time_idx_arr = np.empty(rows, dtype=np.int64)
    particle_idx = np.empty(rows, dtype=np.int64)
    distribution_idx = np.zeros(rows, dtype=np.int64)
    cursor = 0
    sim_counter = 0
    started = time.perf_counter()
    for ic in range(cfg.num_initial_conditions):
        init_seed = derive_dataset_seed(
            cfg.base_seed,
            "initial",
            ic_idx=ic,
            seed_strategy=cfg.seed_strategy,
        )
        x_init, v_init = (
            sample_initial_distribution(cfg, init_seed)
            if initial_state_sampler is None
            else initial_state_sampler(cfg, init_seed, ic)
        )
        x_init = np.asarray(x_init, dtype=np.float32)
        v_init = np.asarray(v_init, dtype=np.float32)
        expected_shape = (cfg.N, cfg.dim)
        if x_init.shape != expected_shape or v_init.shape != expected_shape:
            raise ValueError(
                f"initial_state_sampler must return two arrays with shape {expected_shape}"
            )
        for rep in range(cfg.repeats_per_initial):
            sim_seed = (
                derive_dataset_seed(
                    cfg.base_seed,
                    "simulation",
                    ic_idx=ic,
                    rep_idx=rep,
                    seed_strategy=cfg.seed_strategy,
                )
                if simulation_seed_provider is None
                else int(simulation_seed_provider(cfg, ic, rep))
            )
            result = simulate_markov_bgk_particles(
                cfg.N,
                cfg.dim,
                cfg.Tfinal,
                cfg.L,
                cfg.eps,
                cfg.jump_rate_per_particle,
                sim_seed,
                x_init,
                v_init,
                cfg.perturb_position_at_collision,
                save_history=True,
                kernel_kind=cfg.kernel_kind,
                temperature_floor=cfg.temperature_floor,
            )
            x_fixed, v_fixed = extract_state_at_fixed_times_exact(
                result["times"], result["x_hist"], result["v_hist"], time_grid, cfg.L
            )
            for ti, tau in enumerate(time_grid):
                sl = slice(cursor, cursor + cfg.N)
                x0[sl] = x_init
                v0[sl] = v_init
                t_rows[sl, 0] = tau
                xt[sl] = x_fixed[ti]
                vt[sl] = v_fixed[ti]
                ic_idx[sl] = ic
                rep_idx[sl] = rep
                time_idx_arr[sl] = ti
                particle_idx[sl] = np.arange(cfg.N, dtype=np.int64)
                cursor += cfg.N
            sim_counter += 1
            if progress and (sim_counter % 10 == 0 or sim_counter == 1):
                elapsed = time.perf_counter() - started
                print(
                    f"[{sim_counter}] IC {ic + 1}/{cfg.num_initial_conditions}, rep {rep + 1}/{cfg.repeats_per_initial}, elapsed={elapsed:.1f}s"
                )
    data = {
        "x0": torch.tensor(x0),
        "v0": torch.tensor(v0),
        "t": torch.tensor(t_rows),
        "xt": torch.tensor(xt),
        "vt": torch.tensor(vt),
        "ic_idx": torch.tensor(ic_idx, dtype=torch.long),
        "rep_idx": torch.tensor(rep_idx, dtype=torch.long),
        "time_idx": torch.tensor(time_idx_arr, dtype=torch.long),
        "particle_idx": torch.tensor(particle_idx, dtype=torch.long),
        "distribution_idx": torch.tensor(distribution_idx, dtype=torch.long),
        "metadata": asdict(cfg)
        | {
            "time_grid": torch.tensor(time_grid),
            "schema_version": "boltzmann-approx-v1",
            "distribution_name": cfg.distribution_name,
            "distribution_kind": cfg.distribution_kind,
        }
        | dict(metadata_overrides or {}),
    }
    if save:
        torch.save(data, cfg.save_path)
        print(f"Saved dataset to {cfg.save_path} with {rows:,} rows")
    return data


def r42_default_dataset_config(**overrides: Any) -> DatasetConfig:
    """Return the fixed per-cell R42 data-shape defaults with caller overrides."""
    payload = {
        "num_initial_conditions": R42_NUM_INITIAL_CONDITIONS,
        "repeats_per_initial": R42_REPEATS_PER_INITIAL,
        "N": R42_PARTICLES_PER_IC,
        "dim": 3,
        "Tfinal": 1.0,
        "num_time_points": R42_NUM_TIME_POINTS,
        "L": 1.0,
        "eps": 0.06,
        "jump_rate_per_particle": 1.0,
        "kernel_kind": "wrapped_gaussian",
        "seed_strategy": "independent_streams",
    }
    payload.update(overrides)
    return DatasetConfig(**payload)


def _quantile_value(bounds: tuple[float, float], q: float) -> float:
    lo, hi = float(bounds[0]), float(bounds[1])
    return lo + (hi - lo) * float(q)


def _balanced_choice(values: tuple[Any, ...], q: float) -> Any:
    if not values:
        raise ValueError("balanced choice requires at least one value")
    return values[min(int(float(q) * len(values)), len(values) - 1)]


def r42_spatial_params_for_ic(
    spatial_family: str,
    *,
    pair_base_seed: int,
    pair_index: int,
    ic_index: int,
) -> dict[str, Any]:
    """Materialize support-only spatial parameters for one R42 IC."""
    from .r42_factorial import AXIS_SPATIAL, q9_permutation

    if spatial_family not in R42_SPATIAL_FAMILIES:
        raise ValueError(f"Unsupported R42 spatial_family={spatial_family!r}")
    catalog = R42_SPATIAL_PARAMETER_CATALOG[spatial_family]
    qs = []
    for i in range(8):
        qs.append(q9_permutation(pair_base_seed, pair_index, AXIS_SPATIAL, i)[ic_index])

    if spatial_family == "spatial_truncated_inside":
        return {
            "hole_lower": (
                _quantile_value(catalog["hole_lower.x"], qs[0]),
                _quantile_value(catalog["hole_lower.y"], qs[1]),
            ),
            "hole_upper": (
                _quantile_value(catalog["hole_upper.x"], qs[2]),
                _quantile_value(catalog["hole_upper.y"], qs[3]),
            ),
        }
    if spatial_family == "spatial_gaussian_cluster":
        return {
            "center": catalog["center"],
            "scale": _quantile_value(catalog["scale"], qs[0]),
        }
    if spatial_family == "spatial_bimodal_clusters":
        return {
            "center": (
                _quantile_value(catalog["primary.x"], qs[0]),
                _quantile_value(catalog["primary.y"], qs[1]),
            ),
            "secondary_center": (
                _quantile_value(catalog["secondary.x"], qs[2]),
                _quantile_value(catalog["secondary.y"], qs[3]),
            ),
            "scale": _quantile_value(catalog["scale"], qs[4]),
        }
    if spatial_family in {"spatial_stripes", "spatial_checkerboard"}:
        return {
            "density_amplitude": _quantile_value(catalog["density_amplitude"], qs[0]),
            "wavenumber": int(_balanced_choice(catalog["wavenumber"], qs[1])),
        }
    if spatial_family in {"spatial_annulus", "spatial_double_annulus"}:
        return {
            "center": catalog["center"],
            "ring_radius": _quantile_value(catalog["radius"], qs[0]),
            "ring_width": _quantile_value(catalog["width"], qs[1]),
        }
    if spatial_family in {"spatial_diagonal_band", "spatial_crossed_band"}:
        return {"band_width": _quantile_value(catalog["band_width"], qs[0])}
    if spatial_family in {"spatial_hot_cold_interface", "spatial_three_zone_interface"}:
        return {
            "density_amplitude": _quantile_value(catalog["density_amplitude"], qs[0])
        }
    if spatial_family == "spatial_rotating_pair":
        return {
            "center": catalog["center"],
            "secondary_center": catalog["secondary_center"],
            "scale": _quantile_value(catalog["scale"], qs[0]),
        }
    raise AssertionError(spatial_family)


def r42_velocity_params_for_ic(
    velocity_family: str,
    *,
    pair_base_seed: int,
    pair_index: int,
    ic_index: int,
) -> dict[str, Any]:
    """Materialize velocity parameters for one R42 IC without matrix interpolation."""
    from .r42_factorial import (
        AXIS_VELOCITY,
        R42_MATRIX_TEMPLATE_REGISTRY,
        load_r42_matrix_template_payloads,
        q9_permutation,
    )

    if velocity_family not in R42_VELOCITY_FAMILIES:
        raise ValueError(f"Unsupported R42 velocity_family={velocity_family!r}")
    catalog = R42_VELOCITY_PARAMETER_CATALOG[velocity_family]
    qs = [
        q9_permutation(pair_base_seed, pair_index, AXIS_VELOCITY, i)[ic_index]
        for i in range(8)
    ]
    if velocity_family == "monomodal":
        return {
            "mean": (
                _quantile_value(catalog["mean.x"], qs[0]),
                _quantile_value(catalog["mean.y"], qs[1]),
                _quantile_value(catalog["mean.z"], qs[2]),
            ),
            "temperature": _quantile_value(catalog["T"], qs[3]),
        }
    if velocity_family == "bimodal":
        return {
            "A": 1.0,
            "shift": _quantile_value(catalog["shift"], qs[0]),
            "T1": _quantile_value(catalog["T1"], qs[1]),
            "T2": _quantile_value(catalog["T2"], qs[2]),
        }
    if velocity_family == "anisotropic":
        return {
            "mean": (
                _quantile_value(catalog["mean.x"], qs[0]),
                _quantile_value(catalog["mean.y"], qs[1]),
                _quantile_value(catalog["mean.z"], qs[2]),
            ),
            "temperatures": tuple(
                _quantile_value(b, q)
                for b, q in zip(catalog["temps"], qs[3:6], strict=True)
            ),
        }
    if velocity_family in {"truncated_gaussian_2d", "truncated_inside_gaussian_2d"}:
        template = _balanced_choice(catalog["templates"], qs[3])
        prefix = (
            "truncated_gaussian_2d"
            if velocity_family == "truncated_gaussian_2d"
            else "truncated_inside_gaussian_2d"
        )
        payload = load_r42_matrix_template_payloads()[template]
        params = {
            "mean": (
                _quantile_value(catalog["mean.x"], qs[0]),
                _quantile_value(catalog["mean.y"], qs[1]),
            ),
            "remaining_temperature": _quantile_value(
                catalog["remaining_temperature"], qs[2]
            ),
            "matrix_template_id": template,
            "matrix_template_source_key": R42_MATRIX_TEMPLATE_REGISTRY[template][
                "source_key"
            ],
            "matrix_template_sha256": R42_MATRIX_TEMPLATE_REGISTRY[template]["sha256"],
            "_template_prefix": prefix,
        }
        params.update(payload)
        return params
    if velocity_family == "trimodal":
        return {
            "shift": _quantile_value(catalog["shift"], qs[0]),
            "temperature": _quantile_value(catalog["T"], qs[1]),
        }
    if velocity_family == "ring":
        return {
            "radius": _quantile_value(catalog["radius"], qs[0]),
            "radial_std": _quantile_value(catalog["radial_std"], qs[1]),
            "vertical_temperature": _quantile_value(
                catalog["vertical_temperature"], qs[2]
            ),
        }
    if velocity_family == "hot_cold":
        return {
            "cold_temperature": _quantile_value(catalog["cold_temperature"], qs[0]),
            "hot_temperature": _quantile_value(catalog["hot_temperature"], qs[1]),
            "hot_fraction": _quantile_value(catalog["hot_fraction"], qs[2]),
            "mean": catalog["mean"],
        }
    if velocity_family == "shear":
        return {
            "amplitude": _quantile_value(catalog["amplitude"], qs[0]),
            "temperature": _quantile_value(catalog["T"], qs[1]),
        }
    if velocity_family == "gaussian_mixture":
        template = _balanced_choice(catalog["templates"], qs[0])
        params = {
            "matrix_template_id": template,
            "matrix_template_source_key": R42_MATRIX_TEMPLATE_REGISTRY[template][
                "source_key"
            ],
            "matrix_template_sha256": R42_MATRIX_TEMPLATE_REGISTRY[template]["sha256"],
        }
        params.update(load_r42_matrix_template_payloads()[template])
        return params
    if velocity_family == "student_t":
        template = _balanced_choice(catalog["templates"], qs[4])
        params = {
            "degrees_of_freedom": _quantile_value(catalog["df"], qs[0]),
            "mean": (
                _quantile_value(catalog["mean.x"], qs[1]),
                _quantile_value(catalog["mean.y"], qs[2]),
                _quantile_value(catalog["mean.z"], qs[3]),
            ),
            "matrix_template_id": template,
            "matrix_template_source_key": R42_MATRIX_TEMPLATE_REGISTRY[template][
                "source_key"
            ],
            "matrix_template_sha256": R42_MATRIX_TEMPLATE_REGISTRY[template]["sha256"],
        }
        params.update(load_r42_matrix_template_payloads()[template])
        return params
    if velocity_family == "spherical_shell":
        return {
            "radius": _quantile_value(catalog["radius"], qs[0]),
            "radial_std": _quantile_value(catalog["radial_std"], qs[1]),
            "center": (
                _quantile_value(catalog["center.x"], qs[2]),
                _quantile_value(catalog["center.y"], qs[3]),
                _quantile_value(catalog["center.z"], qs[4]),
            ),
        }
    if velocity_family == "vortex":
        return {
            "amplitude": _quantile_value(catalog["amplitude"], qs[0]),
            "temperature": _quantile_value(catalog["T"], qs[1]),
            "wavenumber": int(_balanced_choice(catalog["k"], qs[2])),
        }
    raise AssertionError(velocity_family)


def r42_factor_pure_initial_state_sampler(
    spatial_family: str,
    velocity_family: str,
    *,
    pair_base_seed: int,
    pair_index: int,
):
    """Build an initial_state_sampler compatible with build_conditional_bgk_dataset."""

    def _sampler(
        cfg: DatasetConfig, _legacy_seed: int, ic_index: int
    ) -> tuple[np.ndarray, np.ndarray]:
        record = make_r42_ic_record(
            pair_base_seed=pair_base_seed,
            pair_index=pair_index,
            spatial_family=spatial_family,
            velocity_family=velocity_family,
            ic_index=ic_index,
        )
        spatial_params = r42_spatial_params_for_ic(
            spatial_family,
            pair_base_seed=pair_base_seed,
            pair_index=pair_index,
            ic_index=ic_index,
        )
        velocity_params = r42_velocity_params_for_ic(
            velocity_family,
            pair_base_seed=pair_base_seed,
            pair_index=pair_index,
            ic_index=ic_index,
        )
        x = sample_positions_from_spatial_family(
            spatial_family,
            cfg.N,
            cfg.dim,
            cfg.L,
            params=spatial_params,
            seed=record["spatial_initial_seed"],
        )
        params = dict(velocity_params)
        params["L"] = cfg.L
        v = sample_velocity_given_positions(
            velocity_family,
            x,
            params=params,
            seed=record["velocity_initial_seed"],
        )
        return x, v

    return _sampler


def build_r42_ic_records_for_pair(
    spatial_family: str,
    velocity_family: str,
    *,
    pair_base_seed: int,
    pair_index: int,
) -> list[dict[str, Any]]:
    """Build the nine queryable R42 per-IC metadata records for one pair cell."""
    records: list[dict[str, Any]] = []
    spatial_names = list(R42_SPATIAL_PARAMETER_CATALOG[spatial_family].keys())
    velocity_names = list(R42_VELOCITY_PARAMETER_CATALOG[velocity_family].keys())
    for ic_index in range(R42_NUM_INITIAL_CONDITIONS):
        spatial_payload = r42_spatial_params_for_ic(
            spatial_family,
            pair_base_seed=pair_base_seed,
            pair_index=pair_index,
            ic_index=ic_index,
        )
        velocity_payload = r42_velocity_params_for_ic(
            velocity_family,
            pair_base_seed=pair_base_seed,
            pair_index=pair_index,
            ic_index=ic_index,
        )
        template_id = velocity_payload.get("matrix_template_id")
        records.append(
            make_r42_ic_record(
                pair_base_seed=pair_base_seed,
                pair_index=pair_index,
                spatial_family=spatial_family,
                velocity_family=velocity_family,
                ic_index=ic_index,
                spatial_coordinate_names=spatial_names,
                velocity_coordinate_names=velocity_names,
                spatial_param_payload=spatial_payload,
                velocity_param_payload=velocity_payload,
                matrix_template_id=template_id,
            )
        )
    return records


def build_r42_factorial_pair_cell(
    pair: Mapping[str, Any],
    ic_records: list[Mapping[str, Any]],
    save_path: str | Path,
    *,
    particles_per_ic: int = R42_PARTICLES_PER_IC,
) -> dict:
    """Materialize one R42 factor-pure pair-cell dataset and save a valid .pt.

    ``pair`` is a record from ``build_r42_pair_catalog`` (or an equivalent
    mapping). ``ic_records`` must contain the nine per-IC records with separate
    spatial/velocity initial seeds and length-4 repeat seed arrays.
    """
    if len(ic_records) != R42_NUM_INITIAL_CONDITIONS:
        raise ValueError("R42 pair cells require exactly nine IC records")
    spatial_family = str(pair.get("spatial_family", ic_records[0]["spatial_family"]))
    velocity_family = str(pair.get("velocity_family", ic_records[0]["velocity_family"]))
    pair_index = int(pair.get("pair_index", ic_records[0]["pair_index"]))
    pair_base_seed = int(pair.get("pair_base_seed", ic_records[0]["pair_base_seed"]))
    pair_id = str(pair.get("pair_id", f"{spatial_family}__{velocity_family}"))
    particles_per_ic = int(particles_per_ic)
    if particles_per_ic < 1:
        raise ValueError("particles_per_ic must be positive")

    repeats = R42_REPEATS_PER_INITIAL
    for _index, record in enumerate(ic_records):
        if (
            record["spatial_family"] != spatial_family
            or record["velocity_family"] != velocity_family
        ):
            raise ValueError("ic_records must belong to the requested pair cell")
        if int(record["pair_index"]) != pair_index:
            raise ValueError("ic record pair_index does not match pair")
        if len(record["repeat_simulation_seeds"]) != R42_REPEATS_PER_INITIAL:
            raise ValueError("R42 pair cells require exactly four repeat seeds per IC")
        if "simulation_seed" in record:
            raise ValueError("R42 ic_records must not contain singular simulation_seed")

    cfg = r42_default_dataset_config(
        num_initial_conditions=len(ic_records),
        repeats_per_initial=repeats,
        base_seed=pair_base_seed,
        distribution_name=pair_id,
        distribution_kind=f"r42_{spatial_family}__{velocity_family}",
        save_path=str(save_path),
        N=particles_per_ic,
    )

    def _sampler(
        _cfg: DatasetConfig, _legacy_seed: int, ic_index: int
    ) -> tuple[np.ndarray, np.ndarray]:
        record = ic_records[ic_index]
        x = sample_positions_from_spatial_family(
            spatial_family,
            _cfg.N,
            _cfg.dim,
            _cfg.L,
            params=dict(record["spatial_param_payload"]),
            seed=int(record["spatial_initial_seed"]),
        )
        velocity_params = dict(record["velocity_param_payload"])
        velocity_params["L"] = _cfg.L
        v = sample_velocity_given_positions(
            velocity_family,
            x,
            params=velocity_params,
            seed=int(record["velocity_initial_seed"]),
        )
        return x, v

    def _simulation_seed(_cfg: DatasetConfig, ic_index: int, rep_index: int) -> int:
        return int(ic_records[ic_index]["repeat_simulation_seeds"][rep_index])

    metadata = {
        "schema_version": "boltzmann-approx-r42-factorial-v1",
        "source_version": "r42_factorial_inhomogeneous_v1",
        "pair_id": pair_id,
        "pair_index": pair_index,
        "pair_base_seed": pair_base_seed,
        "pair_block": int(pair.get("pair_block", ic_records[0]["pair_block"])),
        "fold_block": int(pair.get("fold_block", ic_records[0]["fold_block"])),
        "spatial_family": spatial_family,
        "velocity_family": velocity_family,
        "spatial_index": int(pair.get("spatial_index", ic_records[0]["spatial_index"])),
        "velocity_index": int(
            pair.get("velocity_index", ic_records[0]["velocity_index"])
        ),
        "ic_records": [dict(record) for record in ic_records],
        "rows_per_cell": len(ic_records)
        * repeats
        * R42_NUM_TIME_POINTS
        * particles_per_ic,
        "r42_rows_per_full_cell": R42_NUM_INITIAL_CONDITIONS
        * R42_REPEATS_PER_INITIAL
        * R42_NUM_TIME_POINTS
        * particles_per_ic,
        "factor_pure": True,
        "position_sampler": "sample_positions_from_spatial_family",
        "velocity_sampler": "sample_velocity_given_positions",
    }
    return build_conditional_bgk_dataset(
        cfg,
        save=True,
        progress=False,
        initial_state_sampler=_sampler,
        simulation_seed_provider=_simulation_seed,
        metadata_overrides=metadata,
    )
