from __future__ import annotations

import math
from functools import cache

import numpy as np

KERNEL_WRAPPED_GAUSSIAN = "wrapped_gaussian"
KERNEL_PAPER_COMPACT_BUMP = "paper_compact_bump"
SUPPORTED_KERNEL_KINDS = (KERNEL_WRAPPED_GAUSSIAN, KERNEL_PAPER_COMPACT_BUMP)


def wrap_periodic(x: np.ndarray, L: float) -> np.ndarray:
    return np.mod(x, L)


def periodic_displacement(x: np.ndarray, y: np.ndarray, L: float) -> np.ndarray:
    d = x - y
    return (d + 0.5 * L) % L - 0.5 * L


def _normalize_kernel_kind(kernel_kind: str) -> str:
    kind = str(kernel_kind).lower().replace("-", "_")
    aliases = {
        "gaussian": KERNEL_WRAPPED_GAUSSIAN,
        "wrapped_normal": KERNEL_WRAPPED_GAUSSIAN,
        "paper": KERNEL_PAPER_COMPACT_BUMP,
        "paper_phi_eps": KERNEL_PAPER_COMPACT_BUMP,
        "phi_eps": KERNEL_PAPER_COMPACT_BUMP,
    }
    kind = aliases.get(kind, kind)
    if kind not in SUPPORTED_KERNEL_KINDS:
        raise ValueError(
            f"Unsupported kernel_kind={kernel_kind!r}; expected one of {SUPPORTED_KERNEL_KINDS}"
        )
    return kind


@cache
def _paper_bump_normalization(dim: int) -> float:
    """Normalize exp(-1/(1-4|z|^2)) on the radius-1/2 ball."""
    if dim < 1:
        raise ValueError("dim must be positive")
    nodes, quadrature_weights = np.polynomial.legendre.leggauss(256)
    radii = 0.25 * (nodes + 1.0)
    radial_integrand = radii ** (dim - 1) * np.exp(-1.0 / (1.0 - 4.0 * radii**2))
    radial_integral = 0.25 * float(np.sum(quadrature_weights * radial_integrand))
    sphere_area = 2.0 * math.pi ** (0.5 * dim) / math.gamma(0.5 * dim)
    return 1.0 / (sphere_area * radial_integral)


def _paper_bump_density(z: np.ndarray) -> np.ndarray:
    z = np.asarray(z, dtype=np.float64)
    if z.ndim != 2:
        raise ValueError(f"bump coordinates must have shape [n,dim], got {z.shape}")
    radius_sq = np.sum(z**2, axis=1)
    inside = radius_sq < 0.25
    values = np.zeros(z.shape[0], dtype=np.float64)
    values[inside] = _paper_bump_normalization(z.shape[1]) * np.exp(
        -1.0 / (1.0 - 4.0 * radius_sq[inside])
    )
    return values


def torus_kernel_values(
    x_query: np.ndarray,
    x_particles: np.ndarray,
    eps: float,
    L: float,
    kernel_kind: str = KERNEL_WRAPPED_GAUSSIAN,
) -> np.ndarray:
    """Evaluate the configured normalized smearing density on the torus."""
    if eps <= 0.0:
        raise ValueError("eps must be positive")
    if L <= 0.0:
        raise ValueError("L must be positive")
    particles = np.asarray(x_particles, dtype=np.float64)
    query = np.asarray(x_query, dtype=np.float64).reshape(-1)
    if particles.ndim != 2 or particles.shape[1] != query.size:
        raise ValueError(
            f"x_particles must have shape [n,{query.size}], got {particles.shape}"
        )

    kind = _normalize_kernel_kind(kernel_kind)
    displacement = periodic_displacement(particles, query, L)
    dim = particles.shape[1]

    if kind == KERNEL_PAPER_COMPACT_BUMP:
        if eps >= L:
            raise ValueError("paper_compact_bump requires eps < L")
        uniform_density = 1.0 / (L**dim)
        local_density = eps ** (-dim) * _paper_bump_density(displacement / eps)
        return (eps * uniform_density + local_density) / (1.0 + eps)

    # The wrapped Gaussian is the density induced by Normal(0, eps^2 I) mod L.
    # Sum enough lattice images for omitted terms to be below floating tolerance.
    tail_radius = eps * math.sqrt(2.0 * math.log(1.0e15))
    image_radius = max(1, math.ceil((tail_radius + 0.5 * L) / L))
    one_dimensional = np.zeros_like(displacement, dtype=np.float64)
    for image in range(-image_radius, image_radius + 1):
        one_dimensional += np.exp(-0.5 * ((displacement + image * L) / eps) ** 2)
    one_dimensional /= math.sqrt(2.0 * math.pi) * eps
    return np.prod(one_dimensional, axis=1)


def _sample_paper_bump(dim: int, rng: np.random.Generator) -> np.ndarray:
    """Rejection-sample the normalized even bump used in paper Eq. (2.26)."""
    while True:
        proposals = rng.uniform(-0.5, 0.5, size=(64, dim))
        radius_sq = np.sum(proposals**2, axis=1)
        inside = radius_sq < 0.25
        acceptance = np.zeros(64, dtype=np.float64)
        acceptance[inside] = np.exp(1.0 - 1.0 / (1.0 - 4.0 * radius_sq[inside]))
        accepted = np.flatnonzero(rng.random(64) < acceptance)
        if accepted.size:
            return proposals[int(accepted[0])]


def sample_torus_kernel_displacement(
    dim: int,
    eps: float,
    L: float,
    rng: np.random.Generator,
    kernel_kind: str = KERNEL_WRAPPED_GAUSSIAN,
) -> np.ndarray:
    """Sample a displacement from the same torus kernel used for local fields."""
    if dim < 1:
        raise ValueError("dim must be positive")
    if eps <= 0.0:
        raise ValueError("eps must be positive")
    if L <= 0.0:
        raise ValueError("L must be positive")
    kind = _normalize_kernel_kind(kernel_kind)
    if kind == KERNEL_WRAPPED_GAUSSIAN:
        return rng.normal(0.0, eps, size=dim)
    if eps >= L:
        raise ValueError("paper_compact_bump requires 0 < eps < L")
    if rng.random() < eps / (1.0 + eps):
        return rng.uniform(-0.5 * L, 0.5 * L, size=dim)
    return eps * _sample_paper_bump(dim, rng)


def smearing_weights(
    x_query: np.ndarray,
    x_particles: np.ndarray,
    eps: float,
    L: float,
    kernel_kind: str = KERNEL_WRAPPED_GAUSSIAN,
) -> np.ndarray:
    w = torus_kernel_values(x_query, x_particles, eps, L, kernel_kind)
    s = float(np.sum(w))
    if s < 1e-14:
        return np.ones_like(w) / len(w)
    return w / s


def gaussian_smearing_weights(
    x_query: np.ndarray, x_particles: np.ndarray, eps: float, L: float
) -> np.ndarray:
    """Compatibility wrapper for the corrected wrapped-Gaussian kernel."""
    return smearing_weights(x_query, x_particles, eps, L, KERNEL_WRAPPED_GAUSSIAN)


def local_empirical_moments(
    x_query: np.ndarray,
    x_particles: np.ndarray,
    v_particles: np.ndarray,
    eps: float,
    L: float,
    Tmin: float = 0.0,
    kernel_kind: str = KERNEL_WRAPPED_GAUSSIAN,
) -> tuple[np.ndarray, float, np.ndarray]:
    dim = v_particles.shape[1]
    w = smearing_weights(x_query, x_particles, eps, L, kernel_kind)
    u = np.sum(w[:, None] * v_particles, axis=0)
    centered = v_particles - u
    T = np.sum(w * np.sum(centered**2, axis=1)) / dim
    return u, max(float(T), Tmin), w


def sample_initial_particles_bimodal(
    N: int,
    dim: int = 3,
    L: float = 1.0,
    A: float = 1.0,
    T1: float = 0.5,
    T2: float = 0.5,
    shift: float = 2.0,
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    x = rng.uniform(0.0, L, size=(N, dim))
    v = sample_velocity_given_positions(
        "bimodal",
        x,
        params={"L": L, "A": A, "T1": T1, "T2": T2, "shift": shift},
        seed=seed,
    )
    return x.astype(np.float32), v.astype(np.float32)


def sample_initial_particles_monomodal(
    N: int,
    dim: int = 3,
    L: float = 1.0,
    mean: list[float] | tuple[float, ...] | np.ndarray | None = None,
    temperature: float = 1.0,
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """Sample a single Maxwellian/monomodal velocity distribution."""
    rng = np.random.default_rng(seed)
    x = rng.uniform(0.0, L, size=(N, dim))
    v = sample_velocity_given_positions(
        "monomodal",
        x,
        params={"L": L, "mean": mean, "temperature": temperature},
        seed=seed,
    )
    return x.astype(np.float32), v.astype(np.float32)


def _vector_param(value, dim: int, default: float) -> np.ndarray:
    if value is None:
        return np.full(dim, default, dtype=np.float32)
    arr = np.asarray(value, dtype=np.float32).reshape(-1)
    if arr.size == 1:
        return np.full(dim, float(arr[0]), dtype=np.float32)
    if arr.size != dim:
        raise ValueError(f"vector parameter must have length dim={dim}, got {arr.size}")
    return arr


def sample_initial_particles_anisotropic(
    N: int,
    dim: int = 3,
    L: float = 1.0,
    mean: list[float] | tuple[float, ...] | np.ndarray | None = None,
    temperatures: list[float] | tuple[float, ...] | np.ndarray | None = None,
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """Sample a diagonal anisotropic Maxwellian."""
    rng = np.random.default_rng(seed)
    x = rng.uniform(0.0, L, size=(N, dim))
    v = sample_velocity_given_positions(
        "anisotropic",
        x,
        params={"L": L, "mean": mean, "temperatures": temperatures},
        seed=seed,
    )
    return x.astype(np.float32), v.astype(np.float32)


def _positive_definite_matrix(
    value,
    dim: int,
    *,
    name: str,
    default_scale: float = 1.0,
) -> np.ndarray:
    matrix = (
        np.eye(dim, dtype=np.float64) * default_scale
        if value is None
        else np.asarray(value, dtype=np.float64)
    )
    if matrix.shape != (dim, dim):
        raise ValueError(f"{name} must have shape ({dim}, {dim}), got {matrix.shape}")
    if not np.all(np.isfinite(matrix)):
        raise ValueError(f"{name} must be finite")
    if not np.allclose(matrix, matrix.T, rtol=1e-10, atol=1e-12):
        raise ValueError(f"{name} must be symmetric")
    if float(np.min(np.linalg.eigvalsh(matrix))) <= 0.0:
        raise ValueError(f"{name} must be positive definite")
    return matrix


VELOCITY_INITIAL_DISTRIBUTION_FAMILIES = (
    "monomodal",
    "bimodal",
    "anisotropic",
    "truncated_gaussian_2d",
    "truncated_inside_gaussian_2d",
    "trimodal",
    "ring",
    "hot_cold",
    "shear",
    "gaussian_mixture",
    "student_t",
    "spherical_shell",
    "vortex",
)


def _coerce_positions(x: np.ndarray) -> np.ndarray:
    positions = np.asarray(x, dtype=np.float64)
    if positions.ndim != 2:
        raise ValueError(f"x must have shape (N, dim), got {positions.shape}")
    if positions.shape[0] < 1 or positions.shape[1] < 1:
        raise ValueError(f"x must have positive shape, got {positions.shape}")
    if not np.all(np.isfinite(positions)):
        raise ValueError("x must be finite")
    return positions


def _temperature_scale(value: float) -> float:
    value = float(value)
    if not math.isfinite(value) or value < 0.0:
        raise ValueError("temperature parameters must be finite and non-negative")
    return math.sqrt(value)


def _sample_conditioned_gaussian_2d_velocities(
    rng: np.random.Generator,
    N: int,
    dim: int,
    mean,
    covariance,
    lower,
    upper,
    remaining_temperature: float,
    *,
    keep_inside: bool,
    default_lower: float,
    default_upper: float,
    family_name: str,
) -> np.ndarray:
    mean_arr = (
        np.zeros(2, dtype=np.float64)
        if mean is None
        else np.asarray(mean, dtype=np.float64).reshape(-1)
    )
    covariance_arr = (
        np.eye(2, dtype=np.float64)
        if covariance is None
        else np.asarray(covariance, dtype=np.float64)
    )
    lower_arr = (
        np.full(2, default_lower, dtype=np.float64)
        if lower is None
        else np.asarray(lower, dtype=np.float64).reshape(-1)
    )
    upper_arr = (
        np.full(2, default_upper, dtype=np.float64)
        if upper is None
        else np.asarray(upper, dtype=np.float64).reshape(-1)
    )
    if mean_arr.shape != (2,):
        raise ValueError(
            f"{family_name} mean must have length 2, got shape {mean_arr.shape}"
        )
    if covariance_arr.shape != (2, 2):
        raise ValueError(
            f"{family_name} covariance must have shape (2, 2), got {covariance_arr.shape}"
        )
    if lower_arr.shape != (2,) or upper_arr.shape != (2,):
        raise ValueError(
            f"{family_name} lower and upper bounds must each have length 2"
        )
    if np.any(lower_arr >= upper_arr):
        raise ValueError(f"{family_name} lower bounds must be below upper bounds")
    _positive_definite_matrix(covariance_arr, 2, name=f"{family_name} covariance")
    if not math.isfinite(remaining_temperature) or remaining_temperature < 0.0:
        raise ValueError(
            f"{family_name} remaining_temperature must be finite and non-negative"
        )

    accepted: list[np.ndarray] = []
    accepted_count = 0
    proposed_count = 0
    max_proposals = max(100_000, 10_000 * N)
    while accepted_count < N and proposed_count < max_proposals:
        batch_size = min(
            max(256, 2 * (N - accepted_count)), max_proposals - proposed_count
        )
        candidates = rng.multivariate_normal(mean_arr, covariance_arr, size=batch_size)
        inside = np.all((candidates >= lower_arr) & (candidates <= upper_arr), axis=1)
        mask = inside if keep_inside else ~inside
        if np.any(mask):
            batch = candidates[mask]
            accepted.append(batch)
            accepted_count += len(batch)
        proposed_count += batch_size
    if accepted_count < N:
        region = "inside" if keep_inside else "outside"
        raise ValueError(
            f"{family_name} accepted too few samples {region} the configured rectangle"
        )
    v = np.empty((N, dim), dtype=np.float64)
    v[:, :2] = np.concatenate(accepted, axis=0)[:N]
    if dim > 2:
        v[:, 2:] = rng.normal(
            0.0, _temperature_scale(remaining_temperature), size=(N, dim - 2)
        )
    return v


def _resolve_r42_matrix_template_params(params: dict) -> dict:
    template_id = params.get("matrix_template_id")
    if not template_id:
        return params
    try:
        from .r42_factorial import load_r42_matrix_template_payloads
    except ImportError:
        return params
    payloads = load_r42_matrix_template_payloads()
    if template_id not in payloads:
        raise ValueError(f"Unsupported matrix_template_id={template_id!r}")
    resolved = dict(payloads[template_id])
    resolved.update(params)
    return resolved


def sample_velocity_given_positions(
    family: str,
    x: np.ndarray,
    *,
    params: dict | None,
    seed: int,
) -> np.ndarray:
    """Sample velocities for an existing position cloud through one dispatcher.

    The five conditional families (bimodal, trimodal, shear, gaussian_mixture,
    vortex) evaluate their velocity fields on ``x``.  Other velocity families
    ignore the position values except for the row count/dimension, preserving a
    factor-pure position API for R42.
    """

    positions = _coerce_positions(x)
    N, dim = positions.shape
    L = float((params or {}).get("L", 1.0))
    if not math.isfinite(L) or L <= 0.0:
        raise ValueError(f"L must be finite and positive, got {L}")
    params = _resolve_r42_matrix_template_params(dict(params or {}))
    kind = str(family).lower().replace("-", "_")
    aliases = {
        "mono_modal": "monomodal",
        "maxwellian": "monomodal",
        "single_gaussian": "monomodal",
        "gaussian": "monomodal",
        "two_modal": "bimodal",
        "two_mode": "bimodal",
        "mixture2": "bimodal",
        "anisotropic_gaussian": "anisotropic",
        "diagonal_gaussian": "anisotropic",
        "anisotropic_maxwellian": "anisotropic",
        "truncated_2d_gaussian": "truncated_gaussian_2d",
        "truncated_bivariate_gaussian": "truncated_gaussian_2d",
        "inside_truncated_gaussian_2d": "truncated_inside_gaussian_2d",
        "gaussian_2d_with_hole": "truncated_inside_gaussian_2d",
        "tri_modal": "trimodal",
        "three_modal": "trimodal",
        "mixture3": "trimodal",
        "velocity_ring": "ring",
        "annulus": "ring",
        "hotcold": "hot_cold",
        "heavy_tail": "hot_cold",
        "temperature_mixture": "hot_cold",
        "spatial_shear": "shear",
        "shear_flow": "shear",
        "general_gaussian_mixture": "gaussian_mixture",
        "full_covariance_mixture": "gaussian_mixture",
        "gmm": "gaussian_mixture",
        "multivariate_student_t": "student_t",
        "elliptical_student_t": "student_t",
        "velocity_shell": "spherical_shell",
        "shell": "spherical_shell",
        "vortex_flow": "vortex",
        "spatial_vortex": "vortex",
    }
    kind = aliases.get(kind, kind)
    if kind not in VELOCITY_INITIAL_DISTRIBUTION_FAMILIES:
        raise ValueError(f"Unsupported velocity family={family!r}")
    rng = np.random.default_rng(seed)

    if kind == "bimodal":
        A = float(params.get("A", 1.0))
        T1 = float(params.get("T1", params.get("temperature_1", 0.5)))
        T2 = float(params.get("T2", params.get("temperature_2", 0.5)))
        shift = float(params.get("shift", 2.0))
        u1 = np.zeros((N, dim), dtype=np.float64)
        u2 = np.zeros((N, dim), dtype=np.float64)
        u1[:, 0] = A * np.sin(2.0 * np.pi * positions[:, 0] / L)
        u2[:, 0] = -A * np.sin(2.0 * np.pi * positions[:, 0] / L)
        u1[:, 1 % dim] += shift
        u2[:, 1 % dim] -= shift
        choices = rng.integers(0, 2, size=N)
        v = np.empty((N, dim), dtype=np.float64)
        mask1 = choices == 0
        mask2 = ~mask1
        v[mask1] = rng.normal(
            loc=u1[mask1], scale=_temperature_scale(T1), size=(int(mask1.sum()), dim)
        )
        v[mask2] = rng.normal(
            loc=u2[mask2], scale=_temperature_scale(T2), size=(int(mask2.sum()), dim)
        )
        return v.astype(np.float32)

    if kind == "monomodal":
        mean = params.get("mean", params.get("monomodal_mean"))
        temp = params.get(
            "temperature", params.get("T", params.get("monomodal_temperature", 1.0))
        )
        mean_arr = _vector_param(mean, dim, 0.0)
        return rng.normal(
            mean_arr.reshape(1, dim), _temperature_scale(temp), size=(N, dim)
        ).astype(np.float32)

    if kind == "anisotropic":
        mean_arr = _vector_param(
            params.get("mean", params.get("anisotropic_mean")), dim, 0.0
        )
        temp_arr = np.maximum(
            _vector_param(
                params.get(
                    "temperatures",
                    params.get("temps", params.get("anisotropic_temperatures")),
                ),
                dim,
                1.0,
            ),
            1e-12,
        )
        return rng.normal(
            mean_arr.reshape(1, dim), np.sqrt(temp_arr).reshape(1, dim), size=(N, dim)
        ).astype(np.float32)

    if kind == "truncated_gaussian_2d":
        return _sample_conditioned_gaussian_2d_velocities(
            rng,
            N,
            dim,
            params.get("mean", params.get("truncated_gaussian_2d_mean")),
            params.get("covariance", params.get("truncated_gaussian_2d_covariance")),
            params.get("lower", params.get("truncated_gaussian_2d_lower")),
            params.get("upper", params.get("truncated_gaussian_2d_upper")),
            float(
                params.get(
                    "remaining_temperature",
                    params.get("truncated_gaussian_2d_remaining_temperature", 1.0),
                )
            ),
            keep_inside=True,
            default_lower=-2.0,
            default_upper=2.0,
            family_name="truncated_gaussian_2d",
        ).astype(np.float32)

    if kind == "truncated_inside_gaussian_2d":
        return _sample_conditioned_gaussian_2d_velocities(
            rng,
            N,
            dim,
            params.get("mean", params.get("truncated_inside_gaussian_2d_mean")),
            params.get(
                "covariance", params.get("truncated_inside_gaussian_2d_covariance")
            ),
            params.get("lower", params.get("truncated_inside_gaussian_2d_lower")),
            params.get("upper", params.get("truncated_inside_gaussian_2d_upper")),
            float(
                params.get(
                    "remaining_temperature",
                    params.get(
                        "truncated_inside_gaussian_2d_remaining_temperature", 1.0
                    ),
                )
            ),
            keep_inside=False,
            default_lower=-0.75,
            default_upper=0.75,
            family_name="truncated_inside_gaussian_2d",
        ).astype(np.float32)

    if kind == "trimodal":
        shift = float(params.get("shift", params.get("trimodal_shift", 2.0)))
        temperature = float(
            params.get(
                "temperature", params.get("T", params.get("trimodal_temperature", 0.45))
            )
        )
        modes = np.zeros((3, dim), dtype=np.float64)
        modes[0, 1 % dim] = shift
        modes[1, 1 % dim] = -shift
        modes[2, 0] = shift
        if dim > 2:
            modes[2, 2] = -0.5 * shift
        choices = rng.integers(0, 3, size=N)
        loc = modes[choices].copy()
        loc[:, 0] += 0.35 * shift * np.sin(2.0 * np.pi * positions[:, 0] / L)
        return rng.normal(
            loc=loc, scale=_temperature_scale(temperature), size=(N, dim)
        ).astype(np.float32)

    if kind == "ring":
        radius = float(params.get("radius", params.get("ring_radius", 2.0)))
        radial_std = float(params.get("radial_std", params.get("ring_radial_std", 0.2)))
        vertical_temperature = float(
            params.get(
                "vertical_temperature", params.get("ring_vertical_temperature", 0.25)
            )
        )
        theta = rng.uniform(0.0, 2.0 * np.pi, size=N)
        r = np.maximum(0.0, rng.normal(radius, radial_std, size=N))
        v = rng.normal(0.0, _temperature_scale(vertical_temperature), size=(N, dim))
        v[:, 0] = r * np.cos(theta)
        if dim > 1:
            v[:, 1] = r * np.sin(theta)
        return v.astype(np.float32)

    if kind == "hot_cold":
        cold_temperature = float(
            params.get(
                "cold_temperature", params.get("hot_cold_cold_temperature", 0.25)
            )
        )
        hot_temperature = float(
            params.get("hot_temperature", params.get("hot_cold_hot_temperature", 4.0))
        )
        hot_fraction = float(
            params.get("hot_fraction", params.get("hot_cold_hot_fraction", 0.1))
        )
        mean_arr = _vector_param(
            params.get("mean", params.get("hot_cold_mean")), dim, 0.0
        )
        is_hot = rng.random(N) < float(np.clip(hot_fraction, 0.0, 1.0))
        temps = np.where(is_hot, hot_temperature, cold_temperature)
        return rng.normal(
            mean_arr.reshape(1, dim),
            np.sqrt(np.maximum(temps, 1e-12)).reshape(N, 1),
            size=(N, dim),
        ).astype(np.float32)

    if kind == "shear":
        amplitude = float(params.get("amplitude", params.get("shear_amplitude", 2.0)))
        temperature = float(
            params.get(
                "temperature", params.get("T", params.get("shear_temperature", 0.35))
            )
        )
        u = np.zeros((N, dim), dtype=np.float64)
        u[:, 0] = amplitude * np.sin(2.0 * np.pi * positions[:, 1 % dim] / L)
        if dim > 1:
            u[:, 1] = amplitude * np.cos(2.0 * np.pi * positions[:, 0] / L)
        if dim > 2:
            u[:, 2] = (
                0.5
                * amplitude
                * np.sin(2.0 * np.pi * (positions[:, 0] + positions[:, 1]) / L)
            )
        return rng.normal(
            loc=u, scale=_temperature_scale(temperature), size=(N, dim)
        ).astype(np.float32)

    if kind == "gaussian_mixture":
        means = params.get("means", params.get("gaussian_mixture_means"))
        weights = params.get("weights", params.get("gaussian_mixture_weights"))
        covariances = params.get(
            "covariances", params.get("gaussian_mixture_covariances")
        )
        spatial_amplitudes = params.get(
            "spatial_amplitudes", params.get("gaussian_mixture_spatial_amplitudes")
        )
        means_arr = (
            np.zeros((2, dim), dtype=np.float64)
            if means is None
            else np.asarray(means, dtype=np.float64)
        )
        if means is None:
            means_arr[:, 1 if dim > 1 else 0] = (-2.0, 2.0)
        if means_arr.ndim != 2 or means_arr.shape[1] != dim or means_arr.shape[0] < 1:
            raise ValueError(
                f"gaussian_mixture means must have shape (components, {dim})"
            )
        components = means_arr.shape[0]
        weights_arr = (
            np.full(components, 1.0 / components)
            if weights is None
            else np.asarray(weights, dtype=np.float64).reshape(-1)
        )
        if (
            weights_arr.shape != (components,)
            or np.any(weights_arr < 0.0)
            or not np.all(np.isfinite(weights_arr))
            or float(np.sum(weights_arr)) <= 0.0
        ):
            raise ValueError(
                "gaussian_mixture weights must be finite, non-negative, and have positive total mass"
            )
        weights_arr = weights_arr / float(np.sum(weights_arr))
        covariance_arr = (
            np.repeat((0.5 * np.eye(dim))[None, :, :], components, axis=0)
            if covariances is None
            else np.asarray(covariances, dtype=np.float64)
        )
        if covariance_arr.shape != (components, dim, dim):
            raise ValueError(
                f"gaussian_mixture covariances must have shape ({components}, {dim}, {dim})"
            )
        covariance_arr = np.stack(
            [
                _positive_definite_matrix(
                    covariance_arr[i], dim, name=f"gaussian_mixture covariance[{i}]"
                )
                for i in range(components)
            ]
        )
        spatial_arr = (
            np.zeros((components, dim), dtype=np.float64)
            if spatial_amplitudes is None
            else np.asarray(spatial_amplitudes, dtype=np.float64)
        )
        if spatial_arr.shape != (components, dim) or not np.all(
            np.isfinite(spatial_arr)
        ):
            raise ValueError(
                f"gaussian_mixture spatial_amplitudes must have shape ({components}, {dim})"
            )
        choices = rng.choice(components, size=N, p=weights_arr)
        phase = np.sin(2.0 * np.pi * positions[:, 0] / L).reshape(N, 1)
        v = np.empty((N, dim), dtype=np.float64)
        for component in range(components):
            mask = choices == component
            count = int(np.sum(mask))
            if count == 0:
                continue
            component_mean = means_arr[component].reshape(1, dim) + phase[
                mask
            ] * spatial_arr[component].reshape(1, dim)
            noise = rng.multivariate_normal(
                np.zeros(dim), covariance_arr[component], size=count
            )
            v[mask] = component_mean + noise
        return v.astype(np.float32)

    if kind == "student_t":
        df = float(
            params.get(
                "degrees_of_freedom",
                params.get("df", params.get("student_t_degrees_of_freedom", 5.0)),
            )
        )
        if not math.isfinite(df) or df <= 2.0:
            raise ValueError(
                "student_t degrees_of_freedom must be finite and greater than 2"
            )
        mean_arr = _vector_param(
            params.get("mean", params.get("student_t_mean")), dim, 0.0
        ).astype(np.float64)
        if not np.all(np.isfinite(mean_arr)):
            raise ValueError("student_t mean must be finite")
        scale_arr = _positive_definite_matrix(
            params.get("scale_matrix", params.get("student_t_scale_matrix")),
            dim,
            name="student_t scale_matrix",
        )
        gaussian = rng.multivariate_normal(np.zeros(dim), scale_arr, size=N)
        radial_scale = np.sqrt(rng.chisquare(df, size=N) / df).reshape(N, 1)
        return (mean_arr.reshape(1, dim) + gaussian / radial_scale).astype(np.float32)

    if kind == "spherical_shell":
        radius = float(params.get("radius", params.get("spherical_shell_radius", 2.0)))
        radial_std = float(
            params.get("radial_std", params.get("spherical_shell_radial_std", 0.2))
        )
        if dim < 2:
            raise ValueError(f"spherical_shell requires dim >= 2, got {dim}")
        if not math.isfinite(radius) or radius <= 0.0:
            raise ValueError("spherical_shell radius must be finite and positive")
        if not math.isfinite(radial_std) or radial_std < 0.0:
            raise ValueError(
                "spherical_shell radial_std must be finite and non-negative"
            )
        center_arr = _vector_param(
            params.get("center", params.get("spherical_shell_center")), dim, 0.0
        ).astype(np.float64)
        if not np.all(np.isfinite(center_arr)):
            raise ValueError("spherical_shell center must be finite")
        directions = rng.normal(size=(N, dim))
        norms = np.linalg.norm(directions, axis=1, keepdims=True)
        while np.any(norms == 0.0):
            zero = norms[:, 0] == 0.0
            directions[zero] = rng.normal(size=(int(np.sum(zero)), dim))
            norms[zero] = np.linalg.norm(directions[zero], axis=1, keepdims=True)
        directions = directions / norms
        radii = (
            np.full(N, radius)
            if radial_std == 0.0
            else rng.normal(radius, radial_std, size=N)
        )
        invalid = radii <= 0.0
        while np.any(invalid):
            radii[invalid] = rng.normal(radius, radial_std, size=int(np.sum(invalid)))
            invalid = radii <= 0.0
        return (center_arr.reshape(1, dim) + radii.reshape(N, 1) * directions).astype(
            np.float32
        )

    # vortex
    if dim < 2:
        raise ValueError(f"vortex requires dim >= 2, got {dim}")
    amplitude = float(params.get("amplitude", params.get("vortex_amplitude", 2.0)))
    temperature = float(
        params.get(
            "temperature", params.get("T", params.get("vortex_temperature", 0.35))
        )
    )
    wavenumber = params.get(
        "wavenumber", params.get("k", params.get("vortex_wavenumber", 1))
    )
    if not math.isfinite(amplitude):
        raise ValueError("vortex amplitude must be finite")
    if isinstance(wavenumber, bool) or int(wavenumber) != wavenumber or wavenumber < 1:
        raise ValueError("vortex wavenumber must be a positive integer")
    k = 2.0 * np.pi * int(wavenumber) / L
    phase_x = k * positions[:, 0]
    phase_y = k * positions[:, 1]
    u = np.zeros((N, dim), dtype=np.float64)
    u[:, 0] = amplitude * np.sin(phase_x) * np.cos(phase_y)
    u[:, 1] = -amplitude * np.cos(phase_x) * np.sin(phase_y)
    if dim > 2:
        u[:, 2] = 0.5 * amplitude * np.sin(phase_x + phase_y)
    return rng.normal(
        loc=u, scale=_temperature_scale(temperature), size=(N, dim)
    ).astype(np.float32)


def sample_initial_particles_gaussian_mixture(
    N: int,
    dim: int = 3,
    L: float = 1.0,
    weights=None,
    means=None,
    covariances=None,
    spatial_amplitudes=None,
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """Sample a configurable full-covariance Gaussian mixture."""
    rng = np.random.default_rng(seed)
    x = rng.uniform(0.0, L, size=(N, dim))
    v = sample_velocity_given_positions(
        "gaussian_mixture",
        x,
        params={
            "L": L,
            "weights": weights,
            "means": means,
            "covariances": covariances,
            "spatial_amplitudes": spatial_amplitudes,
        },
        seed=seed,
    )
    return x.astype(np.float32), v.astype(np.float32)


def sample_initial_particles_student_t(
    N: int,
    dim: int = 3,
    L: float = 1.0,
    degrees_of_freedom: float = 5.0,
    mean=None,
    scale_matrix=None,
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """Sample a full-covariance multivariate Student-t velocity law."""
    rng = np.random.default_rng(seed)
    x = rng.uniform(0.0, L, size=(N, dim))
    v = sample_velocity_given_positions(
        "student_t",
        x,
        params={
            "L": L,
            "degrees_of_freedom": degrees_of_freedom,
            "mean": mean,
            "scale_matrix": scale_matrix,
        },
        seed=seed,
    )
    return x.astype(np.float32), v.astype(np.float32)


def sample_initial_particles_spherical_shell(
    N: int,
    dim: int = 3,
    L: float = 1.0,
    radius: float = 2.0,
    radial_std: float = 0.2,
    center=None,
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """Sample an isotropic shell in velocity space with configurable thickness."""
    rng = np.random.default_rng(seed)
    x = rng.uniform(0.0, L, size=(N, dim))
    v = sample_velocity_given_positions(
        "spherical_shell",
        x,
        params={"L": L, "radius": radius, "radial_std": radial_std, "center": center},
        seed=seed,
    )
    return x.astype(np.float32), v.astype(np.float32)


def sample_initial_particles_vortex(
    N: int,
    dim: int = 3,
    L: float = 1.0,
    amplitude: float = 2.0,
    temperature: float = 0.35,
    wavenumber: int = 1,
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """Sample a nonlinear periodic vortex-flow Maxwellian."""
    rng = np.random.default_rng(seed)
    x = rng.uniform(0.0, L, size=(N, dim))
    v = sample_velocity_given_positions(
        "vortex",
        x,
        params={
            "L": L,
            "amplitude": amplitude,
            "temperature": temperature,
            "wavenumber": wavenumber,
        },
        seed=seed,
    )
    return x.astype(np.float32), v.astype(np.float32)


def _sample_initial_particles_conditioned_gaussian_2d(
    N: int,
    dim: int,
    L: float,
    mean,
    covariance,
    lower,
    upper,
    remaining_temperature: float,
    seed: int,
    *,
    keep_inside: bool,
    default_lower: float,
    default_upper: float,
    family_name: str,
) -> tuple[np.ndarray, np.ndarray]:
    if N < 1:
        raise ValueError(f"N must be positive, got {N}")
    if dim < 2:
        raise ValueError(f"{family_name} requires dim >= 2, got {dim}")

    mean_arr = (
        np.zeros(2, dtype=np.float64)
        if mean is None
        else np.asarray(mean, dtype=np.float64).reshape(-1)
    )
    covariance_arr = (
        np.eye(2, dtype=np.float64)
        if covariance is None
        else np.asarray(covariance, dtype=np.float64)
    )
    lower_arr = (
        np.full(2, default_lower, dtype=np.float64)
        if lower is None
        else np.asarray(lower, dtype=np.float64).reshape(-1)
    )
    upper_arr = (
        np.full(2, default_upper, dtype=np.float64)
        if upper is None
        else np.asarray(upper, dtype=np.float64).reshape(-1)
    )

    if mean_arr.shape != (2,):
        raise ValueError(
            f"{family_name} mean must have length 2, got shape {mean_arr.shape}"
        )
    if covariance_arr.shape != (2, 2):
        raise ValueError(
            f"{family_name} covariance must have shape (2, 2), got {covariance_arr.shape}"
        )
    if lower_arr.shape != (2,) or upper_arr.shape != (2,):
        raise ValueError(
            f"{family_name} lower and upper bounds must each have length 2, "
            f"got {lower_arr.shape} and {upper_arr.shape}"
        )
    if not np.all(np.isfinite(mean_arr)) or not np.all(np.isfinite(covariance_arr)):
        raise ValueError(f"{family_name} mean and covariance must be finite")
    if not np.all(np.isfinite(lower_arr)) or not np.all(np.isfinite(upper_arr)):
        raise ValueError(f"{family_name} bounds must be finite")
    if np.any(lower_arr >= upper_arr):
        raise ValueError(
            f"{family_name} lower bounds must be below upper bounds: {lower_arr} vs {upper_arr}"
        )
    if not np.allclose(covariance_arr, covariance_arr.T, rtol=1e-10, atol=1e-12):
        raise ValueError(f"{family_name} covariance must be symmetric")
    if float(np.min(np.linalg.eigvalsh(covariance_arr))) <= 0.0:
        raise ValueError(f"{family_name} covariance must be positive definite")
    if not math.isfinite(remaining_temperature) or remaining_temperature < 0.0:
        raise ValueError(
            f"{family_name} remaining_temperature must be finite and non-negative"
        )

    rng = np.random.default_rng(seed)
    x = rng.uniform(0.0, L, size=(N, dim))
    accepted: list[np.ndarray] = []
    accepted_count = 0
    proposed_count = 0
    max_proposals = max(100_000, 10_000 * N)
    while accepted_count < N and proposed_count < max_proposals:
        batch_size = min(
            max(256, 2 * (N - accepted_count)), max_proposals - proposed_count
        )
        candidates = rng.multivariate_normal(mean_arr, covariance_arr, size=batch_size)
        inside = np.all((candidates >= lower_arr) & (candidates <= upper_arr), axis=1)
        mask = inside if keep_inside else ~inside
        if np.any(mask):
            batch = candidates[mask]
            accepted.append(batch)
            accepted_count += len(batch)
        proposed_count += batch_size
    if accepted_count < N:
        region = "inside" if keep_inside else "outside"
        raise ValueError(
            f"{family_name} accepted too few samples {region} the configured rectangle; "
            "adjust the bounds or choose a mean/covariance with more mass in the retained region"
        )

    v = np.empty((N, dim), dtype=np.float64)
    v[:, :2] = np.concatenate(accepted, axis=0)[:N]
    if dim > 2:
        v[:, 2:] = rng.normal(
            loc=0.0,
            scale=math.sqrt(remaining_temperature),
            size=(N, dim - 2),
        )
    return x.astype(np.float32), v.astype(np.float32)


def sample_initial_particles_truncated_gaussian_2d(
    N: int,
    dim: int = 2,
    L: float = 1.0,
    mean: list[float] | tuple[float, ...] | np.ndarray | None = None,
    covariance: list[list[float]]
    | tuple[tuple[float, ...], ...]
    | np.ndarray
    | None = None,
    lower: list[float] | tuple[float, ...] | np.ndarray | None = None,
    upper: list[float] | tuple[float, ...] | np.ndarray | None = None,
    remaining_temperature: float = 1.0,
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """Sample a bivariate Gaussian conditioned to remain inside a rectangle."""
    rng = np.random.default_rng(seed)
    x = rng.uniform(0.0, L, size=(N, dim))
    v = sample_velocity_given_positions(
        "truncated_gaussian_2d",
        x,
        params={
            "L": L,
            "mean": mean,
            "covariance": covariance,
            "lower": lower,
            "upper": upper,
            "remaining_temperature": remaining_temperature,
        },
        seed=seed,
    )
    return x.astype(np.float32), v.astype(np.float32)


def sample_initial_particles_truncated_inside_gaussian_2d(
    N: int,
    dim: int = 2,
    L: float = 1.0,
    mean: list[float] | tuple[float, ...] | np.ndarray | None = None,
    covariance: list[list[float]]
    | tuple[tuple[float, ...], ...]
    | np.ndarray
    | None = None,
    lower: list[float] | tuple[float, ...] | np.ndarray | None = None,
    upper: list[float] | tuple[float, ...] | np.ndarray | None = None,
    remaining_temperature: float = 1.0,
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """Sample a bivariate Gaussian with an interior rectangle removed."""
    rng = np.random.default_rng(seed)
    x = rng.uniform(0.0, L, size=(N, dim))
    v = sample_velocity_given_positions(
        "truncated_inside_gaussian_2d",
        x,
        params={
            "L": L,
            "mean": mean,
            "covariance": covariance,
            "lower": lower,
            "upper": upper,
            "remaining_temperature": remaining_temperature,
        },
        seed=seed,
    )
    return x.astype(np.float32), v.astype(np.float32)


def sample_initial_particles_trimodal(
    N: int,
    dim: int = 3,
    L: float = 1.0,
    shift: float = 2.0,
    temperature: float = 0.45,
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """Sample a three-mode velocity mixture."""
    rng = np.random.default_rng(seed)
    x = rng.uniform(0.0, L, size=(N, dim))
    v = sample_velocity_given_positions(
        "trimodal",
        x,
        params={"L": L, "shift": shift, "temperature": temperature},
        seed=seed,
    )
    return x.astype(np.float32), v.astype(np.float32)


def sample_initial_particles_ring(
    N: int,
    dim: int = 3,
    L: float = 1.0,
    radius: float = 2.0,
    radial_std: float = 0.2,
    vertical_temperature: float = 0.25,
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """Sample a ring-shaped velocity distribution in the v1-v2 plane."""
    rng = np.random.default_rng(seed)
    x = rng.uniform(0.0, L, size=(N, dim))
    v = sample_velocity_given_positions(
        "ring",
        x,
        params={
            "L": L,
            "radius": radius,
            "radial_std": radial_std,
            "vertical_temperature": vertical_temperature,
        },
        seed=seed,
    )
    return x.astype(np.float32), v.astype(np.float32)


def sample_initial_particles_hot_cold(
    N: int,
    dim: int = 3,
    L: float = 1.0,
    cold_temperature: float = 0.25,
    hot_temperature: float = 4.0,
    hot_fraction: float = 0.1,
    mean: list[float] | tuple[float, ...] | np.ndarray | None = None,
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """Sample a heavy-tailed hot/cold Maxwellian mixture."""
    rng = np.random.default_rng(seed)
    x = rng.uniform(0.0, L, size=(N, dim))
    v = sample_velocity_given_positions(
        "hot_cold",
        x,
        params={
            "L": L,
            "cold_temperature": cold_temperature,
            "hot_temperature": hot_temperature,
            "hot_fraction": hot_fraction,
            "mean": mean,
        },
        seed=seed,
    )
    return x.astype(np.float32), v.astype(np.float32)


def sample_initial_particles_shear(
    N: int,
    dim: int = 3,
    L: float = 1.0,
    amplitude: float = 2.0,
    temperature: float = 0.35,
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """Sample a spatially dependent shear-flow Maxwellian."""
    rng = np.random.default_rng(seed)
    x = rng.uniform(0.0, L, size=(N, dim))
    v = sample_velocity_given_positions(
        "shear",
        x,
        params={"L": L, "amplitude": amplitude, "temperature": temperature},
        seed=seed,
    )
    return x.astype(np.float32), v.astype(np.float32)


def sample_from_local_maxwellian(
    x_query: np.ndarray,
    x_particles: np.ndarray,
    v_particles: np.ndarray,
    eps: float,
    L: float,
    rng: np.random.Generator,
    Tmin: float = 0.0,
    kernel_kind: str = KERNEL_WRAPPED_GAUSSIAN,
) -> tuple[np.ndarray, np.ndarray, float]:
    dim = v_particles.shape[1]
    u, T, _ = local_empirical_moments(
        x_query, x_particles, v_particles, eps, L, Tmin, kernel_kind
    )
    v_new = rng.normal(loc=u, scale=math.sqrt(T), size=dim)
    return v_new.astype(np.float32), u.astype(np.float32), T


def one_jump_event(
    x: np.ndarray,
    v: np.ndarray,
    eps: float,
    L: float,
    rng: np.random.Generator,
    Tmin: float = 0.0,
    perturb_position: bool = True,
    kernel_kind: str = KERNEL_WRAPPED_GAUSSIAN,
) -> tuple[np.ndarray, np.ndarray, dict]:
    N, dim = x.shape
    i = int(rng.integers(0, N))
    x_center = x[i]
    if perturb_position:
        displacement = sample_torus_kernel_displacement(dim, eps, L, rng, kernel_kind)
        x_query = wrap_periodic(x_center + displacement, L)
    else:
        x_query = x_center.copy()
    v_new, u_loc, T_loc = sample_from_local_maxwellian(
        x_query=x_query,
        x_particles=x,
        v_particles=v,
        eps=eps,
        L=L,
        rng=rng,
        Tmin=Tmin,
        kernel_kind=kernel_kind,
    )
    x[i] = x_query
    v[i] = v_new
    return (
        x,
        v,
        {
            "particle_index": i,
            "x_new": x_query.copy(),
            "v_new": v_new.copy(),
            "u_loc": u_loc.copy(),
            "T_loc": T_loc,
        },
    )


def simulate_markov_bgk_particles(
    N: int,
    dim: int,
    Tfinal: float,
    L: float,
    eps: float,
    jump_rate_per_particle: float,
    seed: int,
    x_init: np.ndarray,
    v_init: np.ndarray,
    perturb_position_at_collision: bool = True,
    save_history: bool = True,
    max_events: int | None = None,
    kernel_kind: str = KERNEL_WRAPPED_GAUSSIAN,
    temperature_floor: float = 0.0,
) -> dict:
    rng = np.random.default_rng(seed)
    x = x_init.copy()
    v = v_init.copy()
    t = 0.0
    lambda_total = N * jump_rate_per_particle
    if max_events is None:
        max_events = int(10 * lambda_total * Tfinal) + 100
    times = [t]
    x_hist = [x.copy()] if save_history else None
    v_hist = [v.copy()] if save_history else None
    event_log = []
    num_events = 0
    while t < Tfinal and num_events < max_events:
        dt = rng.exponential(scale=1.0 / lambda_total)
        if t + dt > Tfinal:
            x = wrap_periodic(x + v * (Tfinal - t), L)
            t = Tfinal
            times.append(t)
            if save_history:
                x_hist.append(x.copy())
                v_hist.append(v.copy())
            break
        x = wrap_periodic(x + v * dt, L)
        t += float(dt)
        x, v, info = one_jump_event(
            x,
            v,
            eps=eps,
            L=L,
            rng=rng,
            Tmin=temperature_floor,
            perturb_position=perturb_position_at_collision,
            kernel_kind=kernel_kind,
        )
        num_events += 1
        info["time"] = t
        event_log.append(info)
        times.append(t)
        if save_history:
            x_hist.append(x.copy())
            v_hist.append(v.copy())
    if t < Tfinal:
        raise RuntimeError(
            f"maximum event count {max_events} reached before Tfinal={Tfinal}; stopped at t={t}"
        )
    return {
        "times": np.asarray(times, dtype=np.float64),
        "x_hist": x_hist,
        "v_hist": v_hist,
        "event_log": event_log,
        "final_x": x,
        "final_v": v,
        "x_init": x_init.copy(),
        "v_init": v_init.copy(),
    }


def extract_state_at_fixed_times_exact(
    times: np.ndarray,
    x_hist: list[np.ndarray],
    v_hist: list[np.ndarray],
    time_grid: np.ndarray,
    L: float,
) -> tuple[list[np.ndarray], list[np.ndarray]]:
    times = np.asarray(times)
    x_fixed: list[np.ndarray] = []
    v_fixed: list[np.ndarray] = []
    for tau in time_grid:
        k = int(np.searchsorted(times, tau, side="right") - 1)
        k = min(max(k, 0), len(times) - 1)
        dt = float(tau - times[k])
        x_tau = wrap_periodic(x_hist[k] + v_hist[k] * dt, L)
        v_tau = v_hist[k].copy()
        x_fixed.append(x_tau.astype(np.float32))
        v_fixed.append(v_tau.astype(np.float32))
    return x_fixed, v_fixed
