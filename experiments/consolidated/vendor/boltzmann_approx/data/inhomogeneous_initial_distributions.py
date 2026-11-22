from __future__ import annotations

import math

import numpy as np

R42_SPATIAL_FAMILIES = (
    "spatial_truncated_inside",
    "spatial_gaussian_cluster",
    "spatial_bimodal_clusters",
    "spatial_stripes",
    "spatial_checkerboard",
    "spatial_annulus",
    "spatial_diagonal_band",
    "spatial_hot_cold_interface",
    "spatial_rotating_pair",
    "spatial_double_annulus",
    "spatial_crossed_band",
    "spatial_three_zone_interface",
)

INHOMOGENEOUS_INITIAL_DISTRIBUTION_KINDS = R42_SPATIAL_FAMILIES + (
    "spatial_truncated_inside_harder",
    "spatial_gaussian_cluster_harder",
)


def _point(value, default: tuple[float, float], L: float, name: str) -> np.ndarray:
    point = np.asarray(default if value is None else value, dtype=np.float64).reshape(
        -1
    )
    if point.shape != (2,) or not np.all(np.isfinite(point)):
        raise ValueError(f"{name} must contain two finite coordinates")
    return np.mod(point, L)


def _wrapped_delta(value: np.ndarray, center: np.ndarray, L: float) -> np.ndarray:
    return np.mod(value - center + 0.5 * L, L) - 0.5 * L


def _uniform_positions(
    rng: np.random.Generator, N: int, dim: int, L: float
) -> np.ndarray:
    return rng.uniform(0.0, L, size=(N, dim))


def _rejection_positions(
    rng: np.random.Generator,
    N: int,
    dim: int,
    L: float,
    acceptance_probability,
) -> np.ndarray:
    accepted: list[np.ndarray] = []
    accepted_count = 0
    proposed_count = 0
    max_proposals = max(100_000, 1_000 * N)
    while accepted_count < N and proposed_count < max_proposals:
        batch_size = min(
            max(512, 2 * (N - accepted_count)), max_proposals - proposed_count
        )
        candidates = _uniform_positions(rng, batch_size, dim, L)
        probability = np.asarray(acceptance_probability(candidates), dtype=np.float64)
        if probability.shape != (batch_size,):
            raise ValueError(
                "spatial acceptance probability must return one value per particle"
            )
        if not np.all(np.isfinite(probability)) or np.any(
            (probability < 0.0) | (probability > 1.0)
        ):
            raise ValueError("spatial acceptance probabilities must lie in [0, 1]")
        selected = candidates[rng.random(batch_size) < probability]
        if len(selected):
            accepted.append(selected)
            accepted_count += len(selected)
        proposed_count += batch_size
    if accepted_count < N:
        raise ValueError(
            "spatial sampler accepted too few particles; relax its parameters"
        )
    return np.concatenate(accepted, axis=0)[:N]


def _thermal_velocity(
    rng: np.random.Generator,
    mean: np.ndarray,
    temperature: float | np.ndarray,
) -> np.ndarray:
    scale = np.sqrt(np.asarray(temperature, dtype=np.float64))
    if scale.ndim == 0:
        scale = np.full((len(mean), 1), float(scale), dtype=np.float64)
    else:
        scale = scale.reshape(len(mean), 1)
    return mean + rng.normal(size=mean.shape) * scale


def _validate_common_spatial(kind: str, N: int, dim: int, L: float) -> str:
    normalized_kind = str(kind).lower().replace("-", "_")
    if normalized_kind not in INHOMOGENEOUS_INITIAL_DISTRIBUTION_KINDS:
        raise ValueError(f"Unsupported inhomogeneous distribution kind={kind!r}")
    if N < 1:
        raise ValueError(f"N must be positive, got {N}")
    if dim < 2:
        raise ValueError(
            f"inhomogeneous spatial distributions require dim >= 2, got {dim}"
        )
    if not math.isfinite(L) or L <= 0.0:
        raise ValueError(f"L must be finite and positive, got {L}")
    return normalized_kind


def _param(params: dict, *names: str, default=None):
    for name in names:
        if name in params and params[name] is not None:
            return params[name]
    return default


def sample_positions_from_spatial_family(
    family: str,
    N: int,
    dim: int,
    L: float,
    *,
    params: dict | None,
    seed: int,
) -> np.ndarray:
    """Sample R42 position-only spatial support for an inhomogeneous family.

    This is the canonical spatial-factor API.  It returns only positions on the
    periodic box; velocity-like quantities from the historical R40 sampler are
    intentionally ignored so spatial support is independent of velocity-family
    choice.
    """

    params = dict(params or {})
    normalized_kind = _validate_common_spatial(family, N, dim, L)
    rng = np.random.default_rng(seed)

    scale = float(_param(params, "scale", "spatial_scale", default=0.12))
    density_amplitude = float(
        _param(params, "density_amplitude", "spatial_density_amplitude", default=0.8)
    )
    wavenumber = _param(params, "wavenumber", "spatial_wavenumber", default=2)
    ring_radius = float(
        _param(params, "radius", "ring_radius", "spatial_ring_radius", default=0.28)
    )
    ring_width = float(
        _param(params, "width", "ring_width", "spatial_ring_width", default=0.05)
    )
    band_width = float(_param(params, "band_width", "spatial_band_width", default=0.06))

    if not math.isfinite(scale) or scale <= 0.0:
        raise ValueError("spatial scale must be finite and positive")
    if not math.isfinite(density_amplitude) or not 0.0 <= density_amplitude < 1.0:
        raise ValueError("spatial density_amplitude must lie in [0, 1)")
    if isinstance(wavenumber, bool) or int(wavenumber) != wavenumber or wavenumber < 1:
        raise ValueError("spatial wavenumber must be a positive integer")
    for name, value in (
        ("ring_radius", ring_radius),
        ("ring_width", ring_width),
        ("band_width", band_width),
    ):
        if not math.isfinite(value) or value <= 0.0:
            raise ValueError(f"spatial {name} must be finite and positive")

    primary_default = (0.5 * L, 0.5 * L)
    secondary_default = (0.75 * L, 0.75 * L)
    if normalized_kind == "spatial_bimodal_clusters":
        primary_default = (0.25 * L, 0.25 * L)
    elif normalized_kind == "spatial_rotating_pair":
        primary_default = (0.3 * L, 0.5 * L)
        secondary_default = (0.7 * L, 0.5 * L)
    primary = _point(
        _param(
            params,
            "center",
            "primary",
            "primary_center",
            "spatial_center",
            default=None,
        ),
        primary_default,
        L,
        "spatial center",
    )
    secondary = _point(
        _param(params, "secondary_center", "spatial_secondary_center", default=None),
        secondary_default,
        L,
        "spatial secondary_center",
    )

    if normalized_kind in {
        "spatial_truncated_inside",
        "spatial_truncated_inside_harder",
    }:
        lower = np.asarray(
            _param(
                params, "hole_lower", "spatial_hole_lower", default=(0.3 * L, 0.3 * L)
            ),
            dtype=np.float64,
        ).reshape(-1)
        upper = np.asarray(
            _param(
                params, "hole_upper", "spatial_hole_upper", default=(0.7 * L, 0.7 * L)
            ),
            dtype=np.float64,
        ).reshape(-1)
        if lower.shape != (2,) or upper.shape != (2,) or not np.all(lower < upper):
            raise ValueError(
                "spatial hole bounds must be two-vectors with lower < upper"
            )
        if np.any(lower < 0.0) or np.any(upper > L):
            raise ValueError("spatial hole bounds must lie inside [0, L]")
        x = _rejection_positions(
            rng,
            N,
            dim,
            L,
            lambda candidate: (
                ~np.all(
                    (candidate[:, :2] >= lower) & (candidate[:, :2] <= upper), axis=1
                )
            ).astype(np.float64),
        )

    elif normalized_kind in {
        "spatial_gaussian_cluster",
        "spatial_gaussian_cluster_harder",
    }:
        x = _uniform_positions(rng, N, dim, L)
        x[:, :2] = np.mod(primary + rng.normal(0.0, scale, size=(N, 2)), L)

    elif normalized_kind == "spatial_bimodal_clusters":
        labels = rng.integers(0, 2, size=N)
        centers = np.where(labels[:, None] == 0, primary, secondary)
        x = _uniform_positions(rng, N, dim, L)
        x[:, :2] = np.mod(centers + rng.normal(0.0, scale, size=(N, 2)), L)

    elif normalized_kind == "spatial_stripes":
        k = 2.0 * np.pi * int(wavenumber) / L
        x = _rejection_positions(
            rng,
            N,
            dim,
            L,
            lambda candidate: (
                (1.0 + density_amplitude * np.cos(k * candidate[:, 0]))
                / (1.0 + density_amplitude)
            ),
        )

    elif normalized_kind == "spatial_checkerboard":
        k = 2.0 * np.pi * int(wavenumber) / L
        x = _rejection_positions(
            rng,
            N,
            dim,
            L,
            lambda candidate: (
                (
                    1.0
                    + density_amplitude
                    * np.cos(k * candidate[:, 0])
                    * np.cos(k * candidate[:, 1])
                )
                / (1.0 + density_amplitude)
            ),
        )

    elif normalized_kind == "spatial_annulus":
        theta = rng.uniform(0.0, 2.0 * np.pi, size=N)
        radius = rng.normal(ring_radius, ring_width, size=N)
        invalid = radius <= 0.0
        while np.any(invalid):
            radius[invalid] = rng.normal(
                ring_radius, ring_width, size=int(np.sum(invalid))
            )
            invalid = radius <= 0.0
        direction = np.column_stack((np.cos(theta), np.sin(theta)))
        x = _uniform_positions(rng, N, dim, L)
        x[:, :2] = np.mod(primary + radius[:, None] * direction, L)

    elif normalized_kind == "spatial_diagonal_band":
        along = rng.uniform(0.0, L, size=N)
        offset = rng.normal(0.0, band_width, size=N)
        x = _uniform_positions(rng, N, dim, L)
        x[:, 0] = along
        x[:, 1] = np.mod(along + offset, L)

    elif normalized_kind == "spatial_hot_cold_interface":
        x = _rejection_positions(
            rng,
            N,
            dim,
            L,
            lambda candidate: np.where(
                candidate[:, 0] < 0.5 * L,
                1.0,
                (1.0 - density_amplitude) / (1.0 + density_amplitude),
            ),
        )

    elif normalized_kind == "spatial_rotating_pair":
        labels = rng.integers(0, 2, size=N)
        centers = np.where(labels[:, None] == 0, primary, secondary)
        x = _uniform_positions(rng, N, dim, L)
        x[:, :2] = np.mod(centers + rng.normal(0.0, scale, size=(N, 2)), L)

    elif normalized_kind == "spatial_double_annulus":
        labels = rng.integers(0, 2, size=N)
        target_radius = np.where(labels == 0, 0.7 * ring_radius, 1.3 * ring_radius)
        theta = rng.uniform(0.0, 2.0 * np.pi, size=N)
        radius = rng.normal(target_radius, ring_width, size=N)
        invalid = radius <= 0.0
        while np.any(invalid):
            radius[invalid] = rng.normal(
                target_radius[invalid], ring_width, size=int(np.sum(invalid))
            )
            invalid = radius <= 0.0
        direction = np.column_stack((np.cos(theta), np.sin(theta)))
        x = _uniform_positions(rng, N, dim, L)
        x[:, :2] = np.mod(primary + radius[:, None] * direction, L)

    elif normalized_kind == "spatial_crossed_band":
        labels = rng.integers(0, 2, size=N)
        along = rng.uniform(0.0, L, size=N)
        offset = rng.normal(0.0, band_width, size=N)
        x = _uniform_positions(rng, N, dim, L)
        x[:, 0] = along
        x[:, 1] = np.where(
            labels == 0, np.mod(along + offset, L), np.mod(L - along + offset, L)
        )

    else:  # spatial_three_zone_interface

        def three_zone_probability(candidate: np.ndarray) -> np.ndarray:
            zone = np.minimum((3.0 * candidate[:, 0] / L).astype(int), 2)
            middle = max(0.05, 1.0 - density_amplitude)
            right = max(0.05, (1.0 - density_amplitude) / (1.0 + density_amplitude))
            return np.choose(zone, (1.0, middle, right))

        x = _rejection_positions(rng, N, dim, L, three_zone_probability)

    return x.astype(np.float32)


def sample_initial_particles_inhomogeneous(
    kind: str,
    N: int,
    dim: int = 3,
    L: float = 1.0,
    *,
    center=None,
    secondary_center=None,
    scale: float = 0.12,
    hole_lower=None,
    hole_upper=None,
    density_amplitude: float = 0.8,
    wavenumber: int = 2,
    ring_radius: float = 0.28,
    ring_width: float = 0.05,
    band_width: float = 0.06,
    velocity_amplitude: float = 1.5,
    temperature: float = 0.25,
    hot_temperature: float = 2.0,
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """Compatibility wrapper returning historical spatial-family particles.

    Position construction delegates to :func:`sample_positions_from_spatial_family`.
    The velocity component is retained for legacy callers only; R42 factor-pure
    data generation should combine the position-only helper with the universal
    velocity dispatcher in ``bgk_simulator``.
    """

    normalized_kind = _validate_common_spatial(kind, N, dim, L)
    for name, value, allow_zero in (
        ("temperature", temperature, True),
        ("hot_temperature", hot_temperature, True),
    ):
        if not math.isfinite(value) or value < 0.0 or (not allow_zero and value == 0.0):
            qualifier = "non-negative" if allow_zero else "positive"
            raise ValueError(f"spatial {name} must be finite and {qualifier}")
    if not math.isfinite(velocity_amplitude):
        raise ValueError("spatial velocity_amplitude must be finite")

    params = {
        "center": center,
        "secondary_center": secondary_center,
        "scale": scale,
        "hole_lower": hole_lower,
        "hole_upper": hole_upper,
        "density_amplitude": density_amplitude,
        "wavenumber": wavenumber,
        "ring_radius": ring_radius,
        "ring_width": ring_width,
        "band_width": band_width,
    }
    x = sample_positions_from_spatial_family(
        normalized_kind,
        N,
        dim,
        L,
        params=params,
        seed=seed,
    ).astype(np.float64)

    rng = np.random.default_rng(
        np.random.SeedSequence([int(seed), 1]).generate_state(1, dtype=np.uint64)[0]
    )
    primary_default = (0.5 * L, 0.5 * L)
    secondary_default = (0.75 * L, 0.75 * L)
    if normalized_kind == "spatial_bimodal_clusters":
        primary_default = (0.25 * L, 0.25 * L)
    elif normalized_kind == "spatial_rotating_pair":
        primary_default = (0.3 * L, 0.5 * L)
        secondary_default = (0.7 * L, 0.5 * L)
    primary = _point(center, primary_default, L, "spatial center")
    secondary = _point(
        secondary_center, secondary_default, L, "spatial secondary_center"
    )
    mean = np.zeros((N, dim), dtype=np.float64)
    local_temperature: float | np.ndarray = float(temperature)

    if normalized_kind in {
        "spatial_truncated_inside_harder",
        "spatial_gaussian_cluster",
        "spatial_gaussian_cluster_harder",
    }:
        delta = _wrapped_delta(x[:, :2], primary, L)
        norm = np.linalg.norm(delta, axis=1, keepdims=True)
        mean[:, :2] = -velocity_amplitude * delta / np.maximum(norm, 1e-12)
    elif normalized_kind == "spatial_bimodal_clusters":
        first = np.linalg.norm(
            _wrapped_delta(x[:, :2], primary, L), axis=1
        ) <= np.linalg.norm(_wrapped_delta(x[:, :2], secondary, L), axis=1)
        sign = np.where(first, 1.0, -1.0)
        mean[:, 0] = velocity_amplitude * sign
        mean[:, 1] = -0.5 * velocity_amplitude * sign
    elif normalized_kind == "spatial_stripes":
        k = 2.0 * np.pi * int(wavenumber) / L
        mean[:, 1] = velocity_amplitude * np.sin(k * x[:, 0])
    elif normalized_kind == "spatial_checkerboard":
        k = 2.0 * np.pi * int(wavenumber) / L
        phase_x = k * x[:, 0]
        phase_y = k * x[:, 1]
        mean[:, 0] = velocity_amplitude * np.sin(phase_x) * np.cos(phase_y)
        mean[:, 1] = -velocity_amplitude * np.cos(phase_x) * np.sin(phase_y)
    elif normalized_kind == "spatial_annulus":
        delta = _wrapped_delta(x[:, :2], primary, L)
        radius = np.linalg.norm(delta, axis=1, keepdims=True)
        direction = delta / np.maximum(radius, 1e-12)
        mean[:, :2] = velocity_amplitude * np.column_stack(
            (-direction[:, 1], direction[:, 0])
        )
    elif normalized_kind == "spatial_diagonal_band":
        flow = velocity_amplitude * np.sin(2.0 * np.pi * int(wavenumber) * x[:, 0] / L)
        mean[:, 0] = flow / math.sqrt(2.0)
        mean[:, 1] = flow / math.sqrt(2.0)
    elif normalized_kind == "spatial_hot_cold_interface":
        cold = x[:, 0] < 0.5 * L
        sign = np.where(cold, 1.0, -1.0)
        mean[:, 0] = velocity_amplitude * sign
        local_temperature = np.where(cold, temperature, hot_temperature)
    elif normalized_kind == "spatial_rotating_pair":
        first = np.linalg.norm(
            _wrapped_delta(x[:, :2], primary, L), axis=1
        ) <= np.linalg.norm(_wrapped_delta(x[:, :2], secondary, L), axis=1)
        centers = np.where(first[:, None], primary, secondary)
        delta = _wrapped_delta(x[:, :2], centers, L)
        norm = np.linalg.norm(delta, axis=1, keepdims=True)
        tangent = np.column_stack((-delta[:, 1], delta[:, 0])) / np.maximum(norm, 1e-12)
        circulation = np.where(first, 1.0, -1.0)
        mean[:, :2] = velocity_amplitude * circulation[:, None] * tangent
    elif normalized_kind == "spatial_double_annulus":
        delta = _wrapped_delta(x[:, :2], primary, L)
        radius = np.linalg.norm(delta, axis=1, keepdims=True)
        direction = delta / np.maximum(radius, 1e-12)
        inner = radius[:, 0] < ring_radius
        tangent = np.column_stack((-direction[:, 1], direction[:, 0]))
        circulation = np.where(inner, 1.0, -1.0)
        mean[:, :2] = velocity_amplitude * circulation[:, None] * tangent
    elif normalized_kind == "spatial_crossed_band":
        along = x[:, 0]
        branch0_delta = np.abs(np.mod(x[:, 1] - x[:, 0] + 0.5 * L, L) - 0.5 * L)
        branch1_delta = np.abs(np.mod(x[:, 1] + x[:, 0] + 0.5 * L, L) - 0.5 * L)
        branch0 = branch0_delta <= branch1_delta
        amplitude = velocity_amplitude * np.sin(
            2.0 * np.pi * int(wavenumber) * along / L
        )
        mean[:, 0] = amplitude / math.sqrt(2.0)
        mean[:, 1] = np.where(branch0, amplitude, -amplitude) / math.sqrt(2.0)
    elif normalized_kind == "spatial_three_zone_interface":
        zone = np.minimum((3.0 * x[:, 0] / L).astype(int), 2)
        mean[:, 0] = velocity_amplitude * np.choose(zone, (1.0, 0.0, -1.0))
        middle_temperature = math.sqrt(
            max(temperature, 0.0) * max(hot_temperature, 0.0)
        )
        local_temperature = np.choose(
            zone, (temperature, middle_temperature, hot_temperature)
        )

    v = _thermal_velocity(rng, mean, local_temperature)
    return x.astype(np.float32), v.astype(np.float32)
