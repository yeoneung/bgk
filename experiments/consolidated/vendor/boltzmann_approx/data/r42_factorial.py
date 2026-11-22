from __future__ import annotations

import hashlib
import json
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

R42_SEED_SCHEMA_VERSION = "r42_seed_sequence_v1"
R42_SOURCE_VERSION = "r42_factorial_inhomogeneous_v1"
R42_Q9 = tuple(float(i) / 8.0 for i in range(9))
R42_REPEATS_PER_INITIAL = 4
R42_NUM_INITIAL_CONDITIONS = 9
R42_NUM_TIME_POINTS = 5
R42_PARTICLES_PER_IC = 256
R42_ROWS_PER_CELL = (
    R42_NUM_INITIAL_CONDITIONS
    * R42_REPEATS_PER_INITIAL
    * R42_NUM_TIME_POINTS
    * R42_PARTICLES_PER_IC
)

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

R42_VELOCITY_FAMILIES = (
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

PURPOSE_STREAM_ROOT = 0
PURPOSE_COORDINATE_PERMUTATION = 1
PURPOSE_INITIAL_STATE = 2
PURPOSE_REPEAT_SIMULATION = 3
AXIS_SPATIAL = 0
AXIS_VELOCITY = 1
AXIS_JOINT = 2


@dataclass(frozen=True)
class R42Seed:
    pair_base_seed: int
    pair_index: int
    purpose_id: int
    axis_id: int
    coordinate_slot: int = 0
    ic_slot: int = 0
    repeat_slot: int = 0

    def tuple(self) -> tuple[int, ...]:
        values = (
            42,
            self.pair_base_seed,
            self.pair_index,
            self.purpose_id,
            self.axis_id,
            self.coordinate_slot,
            self.ic_slot,
            self.repeat_slot,
        )
        if any(int(v) < 0 for v in values):
            raise ValueError(f"R42 seed tuple must be nonnegative, got {values}")
        return tuple(int(v) for v in values)

    def uint64(self) -> int:
        return r42_seed_uint64(self.tuple())


def r42_seed_uint64(seed_tuple: tuple[int, ...] | list[int]) -> int:
    values = tuple(int(v) for v in seed_tuple)
    if len(values) != 8 or values[0] != 42:
        raise ValueError(
            "R42 seed tuples must be [42, pair_base_seed, pair_index, purpose_id, axis_id, coordinate_slot, ic_slot, repeat_slot]"
        )
    if any(v < 0 for v in values):
        raise ValueError(f"R42 seed tuple must be nonnegative, got {values}")
    return int(np.random.SeedSequence(values).generate_state(1, dtype=np.uint64)[0])


def r42_pair_id(spatial_family: str, velocity_family: str) -> str:
    return f"{spatial_family}__{velocity_family}"


def r42_pair_block(spatial_index: int, velocity_index: int) -> int:
    return int((2 * int(spatial_index) + int(velocity_index)) % 5)


def build_r42_pair_catalog(pair_base_seed: int = 42) -> list[dict[str, Any]]:
    catalog: list[dict[str, Any]] = []
    for si, spatial in enumerate(R42_SPATIAL_FAMILIES):
        for vi, velocity in enumerate(R42_VELOCITY_FAMILIES):
            pair_index = si * len(R42_VELOCITY_FAMILIES) + vi
            block = r42_pair_block(si, vi)
            catalog.append(
                {
                    "pair_id": r42_pair_id(spatial, velocity),
                    "pair_index": pair_index,
                    "pair_base_seed": int(pair_base_seed),
                    "pair_block": block,
                    "fold_block": block,
                    "spatial_family": spatial,
                    "velocity_family": velocity,
                    "spatial_index": si,
                    "velocity_index": vi,
                    "rows_per_cell": R42_ROWS_PER_CELL,
                }
            )
    return catalog


def build_r42_fold_catalog() -> dict[str, dict[str, list[str]]]:
    pairs = build_r42_pair_catalog()
    by_block = {
        k: [p["pair_id"] for p in pairs if p["pair_block"] == k] for k in range(5)
    }
    folds: dict[str, dict[str, list[str]]] = {}
    for k in range(5):
        validation = (k + 1) % 5
        train_blocks = [b for b in range(5) if b not in {k, validation}]
        folds[f"fold_{k}"] = {
            "train": [pid for b in train_blocks for pid in by_block[b]],
            "validation": list(by_block[validation]),
            "test": list(by_block[k]),
        }
    return folds


def r42_block_sizes() -> dict[int, int]:
    return dict(Counter(p["pair_block"] for p in build_r42_pair_catalog()))


R42_SPATIAL_PARAMETER_CATALOG: dict[str, dict[str, Any]] = {
    "spatial_truncated_inside": {
        "hole_lower.x": (0.18, 0.35),
        "hole_lower.y": (0.22, 0.35),
        "hole_upper.x": (0.65, 0.82),
        "hole_upper.y": (0.65, 0.78),
    },
    "spatial_gaussian_cluster": {"center": (0.5, 0.5), "scale": (0.055, 0.16)},
    "spatial_bimodal_clusters": {
        "primary.x": (0.18, 0.28),
        "primary.y": (0.20, 0.28),
        "secondary.x": (0.72, 0.82),
        "secondary.y": (0.72, 0.80),
        "scale": (0.045, 0.14),
    },
    "spatial_stripes": {"density_amplitude": (0.45, 0.93), "wavenumber": (1, 2, 3)},
    "spatial_checkerboard": {
        "density_amplitude": (0.40, 0.93),
        "wavenumber": (1, 2, 3),
    },
    "spatial_annulus": {
        "center": (0.5, 0.5),
        "radius": (0.25, 0.34),
        "width": (0.018, 0.09),
    },
    "spatial_diagonal_band": {
        "band_width": (0.025, 0.14),
        "orientation_geometry": "x2=x1+offset",
    },
    "spatial_hot_cold_interface": {
        "density_amplitude": (0.35, 0.88),
        "interface_geometry": "x1=0.5",
    },
    "spatial_rotating_pair": {
        "center": (0.3, 0.5),
        "secondary_center": (0.7, 0.5),
        "scale": (0.05, 0.15),
    },
    "spatial_double_annulus": {
        "center": (0.5, 0.5),
        "radius": (0.22, 0.34),
        "width": (0.02, 0.08),
        "radius_multipliers": (0.7, 1.3),
    },
    "spatial_crossed_band": {
        "band_width": (0.03, 0.14),
        "orientation_geometry": "+/-45deg",
    },
    "spatial_three_zone_interface": {
        "density_amplitude": (0.30, 0.90),
        "zone_geometry": (1.0 / 3.0, 2.0 / 3.0),
    },
}

R42_VELOCITY_PARAMETER_CATALOG: dict[str, dict[str, Any]] = {
    "monomodal": {
        "mean.x": (0.0, 1.5),
        "mean.y": (-0.75, 0.0),
        "mean.z": (0.0, 0.5),
        "T": (1.0, 3.5),
    },
    "bimodal": {"A": 1.0, "shift": (1.7, 3.5), "T1": (0.3, 0.5), "T2": (0.3, 0.5)},
    "anisotropic": {
        "mean.x": (0.0, 0.2),
        "mean.y": (-0.1, 0.0),
        "mean.z": (0.0, 0.05),
        "temps": ((0.05, 0.4), (1.0, 1.4), (0.7, 5.0)),
    },
    "truncated_gaussian_2d": {
        "mean.x": (0.0, 0.2),
        "mean.y": (-0.1, 0.0),
        "remaining_temperature": (0.25, 0.5),
        "templates": ("vtg2d_base_v1", "vtg2d_extreme_v1"),
    },
    "truncated_inside_gaussian_2d": {
        "mean.x": (0.0, 0.2),
        "mean.y": (-0.1, 0.0),
        "remaining_temperature": (0.35, 0.5),
        "templates": ("vtig2d_base_v1", "vtig2d_extreme_v1"),
    },
    "trimodal": {"shift": (1.6, 3.5), "T": (0.2, 0.45)},
    "ring": {
        "radius": (1.5, 3.25),
        "radial_std": (0.12, 0.25),
        "vertical_temperature": (0.25, 0.4),
    },
    "hot_cold": {
        "cold_temperature": (0.08, 0.25),
        "hot_temperature": (4.0, 12.0),
        "hot_fraction": (0.04, 0.1),
        "mean": (0.0, 0.0, 0.0),
    },
    "shear": {"amplitude": (1.5, 4.0), "T": (0.15, 0.4)},
    "gaussian_mixture": {
        "templates": (
            "vgmm_base_v1",
            "vgmm_four_mode_v1",
            "vgmm_bridge_v1",
            "vgmm_upper_bridge_v1",
            "vgmm_extreme_v1",
        )
    },
    "student_t": {
        "df": (2.5, 5.0),
        "mean.x": (0.0, 0.3),
        "mean.y": (-0.2, 0.0),
        "mean.z": (-0.1, 0.1),
        "templates": (
            "vstudent_scale_base_v1",
            "vstudent_scale_heavy_v1",
            "vstudent_scale_extreme_v1",
        ),
    },
    "spherical_shell": {
        "radius": (2.2, 3.6),
        "radial_std": (0.08, 0.25),
        "center.x": (0.0, 0.5),
        "center.y": (-0.35, 0.0),
        "center.z": (0.0, 0.2),
    },
    "vortex": {"amplitude": (2.0, 4.5), "T": (0.1, 0.35), "k": (1, 2, 3)},
}

R42_MATRIX_TEMPLATE_REGISTRY: dict[str, dict[str, str]] = {
    "vtg2d_base_v1": {
        "source_key": "train_truncated_gaussian",
        "sha256": "2ceaae5b6e42c5edbdb117ae67481e0f791373cb11dbd27c6fc8f74e2e535ea4",
    },
    "vtg2d_extreme_v1": {
        "source_key": "test_extreme_truncated_gaussian",
        "sha256": "733e68b9c32e115f0bae624a79e9cce8734a10cdfcb89c4894b8d8b2540c5b95",
    },
    "vtig2d_base_v1": {
        "source_key": "train_truncated_inside",
        "sha256": "19c9956976e3729a9942a5e45071b2132b26a783dc06f8d11a8b5006e5e6c5dd",
    },
    "vtig2d_extreme_v1": {
        "source_key": "test_extreme_truncated_inside",
        "sha256": "ed2fcbf56cda675aa8f02d1b3b324e94c9260a4ffefda90bef09cf362b3d4490",
    },
    "vgmm_base_v1": {
        "source_key": "train_gaussian_mixture",
        "sha256": "52c785563e02630926f22083c37a8b798e007e71cf7b8e6f096bd97a68b3b797",
    },
    "vgmm_four_mode_v1": {
        "source_key": "val_gaussian_mixture_four_mode",
        "sha256": "2607e9002a540ce56a78230d15def5a077c2133484ee7f90728b2a2622ae78a3",
    },
    "vgmm_bridge_v1": {
        "source_key": "train_gaussian_mixture_bridge",
        "sha256": "686a83217bf92c76deabaff7bfdebc7b7866eebb1670fc9428c22f77f433bec0",
    },
    "vgmm_upper_bridge_v1": {
        "source_key": "train_gaussian_mixture_upper_bridge",
        "sha256": "50afc700df1208a308ec83d6fbddcbb54fef2be0aaf10fa759c193a62c8aead1",
    },
    "vgmm_extreme_v1": {
        "source_key": "test_extreme_gaussian_mixture",
        "sha256": "855ead820b99ae0151bfa742ea27af78a169c18a147448d48630d6573229dd75",
    },
    "vstudent_scale_base_v1": {
        "source_key": "train_student_t",
        "sha256": "23b5088d4dc4163ffac92194cc8fe83c78d04d2cb5f7960ee33df66669c3b033",
    },
    "vstudent_scale_heavy_v1": {
        "source_key": "val_student_t_heavy",
        "sha256": "d9886131e8d5f8aff3e9f8a0cdecde9e7616c3403678e1e338c544ff7db835d8",
    },
    "vstudent_scale_extreme_v1": {
        "source_key": "test_extreme_student_t",
        "sha256": "3b4326bce3555b3435075ded723a2e4225656603f50d5fdfee581369589af368",
    },
}


def canonical_json_sha256(payload: Any) -> str:
    data = json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
        allow_nan=False,
    ).encode("utf-8")
    return hashlib.sha256(data).hexdigest()


def extract_r42_matrix_template_payload(
    source_key: str, source_entry: dict[str, Any]
) -> dict[str, Any]:
    keys: tuple[str, ...]
    if source_key in {"train_truncated_gaussian", "test_extreme_truncated_gaussian"}:
        keys = (
            "truncated_gaussian_2d_covariance",
            "truncated_gaussian_2d_lower",
            "truncated_gaussian_2d_upper",
        )
    elif source_key in {"train_truncated_inside", "test_extreme_truncated_inside"}:
        keys = (
            "truncated_inside_gaussian_2d_covariance",
            "truncated_inside_gaussian_2d_lower",
            "truncated_inside_gaussian_2d_upper",
        )
    elif "gaussian_mixture" in source_key:
        keys = tuple(
            k for k in sorted(source_entry) if k.startswith("gaussian_mixture_")
        )
    elif "student_t" in source_key:
        keys = ("student_t_scale_matrix",)
    else:
        raise ValueError(f"Unsupported R42 matrix-template source key={source_key!r}")
    return {k: source_entry[k] for k in keys if k in source_entry}


def coordinate_permutation_seed(
    pair_base_seed: int, pair_index: int, axis_id: int, coordinate_index: int
) -> int:
    return R42Seed(
        pair_base_seed,
        pair_index,
        PURPOSE_COORDINATE_PERMUTATION,
        axis_id,
        coordinate_index + 1,
        0,
        0,
    ).uint64()


def q9_permutation(
    pair_base_seed: int, pair_index: int, axis_id: int, coordinate_index: int
) -> list[float]:
    seed = coordinate_permutation_seed(
        pair_base_seed, pair_index, axis_id, coordinate_index
    )
    rng = np.random.default_rng(seed)
    return [float(R42_Q9[i]) for i in rng.permutation(len(R42_Q9))]


def repeat_simulation_seeds(
    pair_base_seed: int,
    pair_index: int,
    ic_index: int,
    repeats: int = R42_REPEATS_PER_INITIAL,
) -> list[int]:
    return [
        R42Seed(
            pair_base_seed,
            pair_index,
            PURPOSE_REPEAT_SIMULATION,
            AXIS_JOINT,
            0,
            ic_index + 1,
            rep + 1,
        ).uint64()
        for rep in range(repeats)
    ]


def _spatial_coordinate_transform(name: str) -> str:
    if name in {
        "center",
        "secondary_center",
        "orientation_geometry",
        "interface_geometry",
        "zone_geometry",
        "radius_multipliers",
    }:
        return "fixed"
    if name == "wavenumber":
        return "discrete_balanced"
    if name == "density_amplitude":
        return "fraction_logit"
    if name in {
        "scale",
        "radius",
        "width",
        "band_width",
    }:
        return "positive_log"
    if "." in name:
        return "affine_interval"
    return "affine_interval"


def _velocity_coordinate_transform(name: str) -> str:
    if name in {"A", "mean"}:
        return "fixed"
    if name in {"k"}:
        return "discrete_balanced"
    if name in {"templates", "scale", "payload"}:
        return "categorical_template"
    if name in {"hot_fraction"}:
        return "fraction_logit"
    if name in {
        "T",
        "T1",
        "T2",
        "temps",
        "remaining_temperature",
        "shift",
        "radius",
        "radial_std",
        "vertical_temperature",
        "cold_temperature",
        "hot_temperature",
        "amplitude",
        "df",
    }:
        return "positive_log"
    if "." in name:
        return "affine_interval"
    return "affine_interval"


def _coordinate_transforms(
    spatial_names: list[str], velocity_names: list[str]
) -> dict[str, str]:
    transforms: dict[str, str] = {}
    for name in spatial_names:
        transforms[f"spatial.{name}"] = _spatial_coordinate_transform(name)
    for name in velocity_names:
        transforms[f"velocity.{name}"] = _velocity_coordinate_transform(name)
    return transforms


def make_r42_ic_record(
    *,
    pair_base_seed: int,
    pair_index: int,
    spatial_family: str,
    velocity_family: str,
    ic_index: int,
    spatial_coordinate_names: list[str] | None = None,
    velocity_coordinate_names: list[str] | None = None,
    spatial_param_payload: dict[str, Any] | None = None,
    velocity_param_payload: dict[str, Any] | None = None,
    matrix_template_id: str | None = None,
) -> dict[str, Any]:
    si = R42_SPATIAL_FAMILIES.index(spatial_family)
    vi = R42_VELOCITY_FAMILIES.index(velocity_family)
    if pair_index != si * len(R42_VELOCITY_FAMILIES) + vi:
        raise ValueError("pair_index does not match spatial/velocity indices")
    spatial_names = list(spatial_coordinate_names or [])
    velocity_names = list(velocity_coordinate_names or [])
    all_names = [f"spatial.{n}" for n in spatial_names] + [
        f"velocity.{n}" for n in velocity_names
    ]
    spatial_perms = [
        q9_permutation(pair_base_seed, pair_index, AXIS_SPATIAL, i)
        for i in range(len(spatial_names))
    ]
    velocity_perms = [
        q9_permutation(pair_base_seed, pair_index, AXIS_VELOCITY, i)
        for i in range(len(velocity_names))
    ]
    template_meta = R42_MATRIX_TEMPLATE_REGISTRY.get(matrix_template_id or "", {})
    return {
        "seed_schema_version": R42_SEED_SCHEMA_VERSION,
        "pair_base_seed": int(pair_base_seed),
        "pair_id": r42_pair_id(spatial_family, velocity_family),
        "pair_index": int(pair_index),
        "pair_block": r42_pair_block(si, vi),
        "fold_block": r42_pair_block(si, vi),
        "spatial_family": spatial_family,
        "velocity_family": velocity_family,
        "spatial_index": si,
        "velocity_index": vi,
        "spatial_stream_seed": R42Seed(
            pair_base_seed, pair_index, PURPOSE_STREAM_ROOT, AXIS_SPATIAL
        ).uint64(),
        "velocity_stream_seed": R42Seed(
            pair_base_seed, pair_index, PURPOSE_STREAM_ROOT, AXIS_VELOCITY
        ).uint64(),
        "coordinate_names": all_names,
        "coordinate_transforms": _coordinate_transforms(spatial_names, velocity_names),
        "coordinate_quantiles": [
            perm[ic_index] for perm in spatial_perms + velocity_perms
        ],
        "coordinate_permutations": spatial_perms + velocity_perms,
        "coordinate_permutation_seeds": [
            coordinate_permutation_seed(pair_base_seed, pair_index, AXIS_SPATIAL, i)
            for i in range(len(spatial_names))
        ]
        + [
            coordinate_permutation_seed(pair_base_seed, pair_index, AXIS_VELOCITY, i)
            for i in range(len(velocity_names))
        ],
        "coordinate_payloads": {
            "spatial": spatial_param_payload or {},
            "velocity": velocity_param_payload or {},
        },
        "nearest_anchor_labels": [],
        "matrix_template_id": matrix_template_id,
        "matrix_template_source_key": template_meta.get("source_key"),
        "matrix_template_sha256": template_meta.get("sha256"),
        "spatial_param_payload": spatial_param_payload or {},
        "velocity_param_payload": velocity_param_payload or {},
        "spatial_initial_seed": R42Seed(
            pair_base_seed,
            pair_index,
            PURPOSE_INITIAL_STATE,
            AXIS_SPATIAL,
            0,
            ic_index + 1,
            0,
        ).uint64(),
        "velocity_initial_seed": R42Seed(
            pair_base_seed,
            pair_index,
            PURPOSE_INITIAL_STATE,
            AXIS_VELOCITY,
            0,
            ic_index + 1,
            0,
        ).uint64(),
        "repeat_simulation_seeds": repeat_simulation_seeds(
            pair_base_seed, pair_index, ic_index
        ),
        "source_version": R42_SOURCE_VERSION,
    }


def load_r42_matrix_template_payloads(
    config_path: str | Path | None = None,
) -> dict[str, dict[str, Any]]:
    """Load frozen matrix/template payloads and validate PRD SHA-256 digests."""
    path = (
        Path(config_path)
        if config_path is not None
        else Path(__file__).resolve().parents[3]
        / "experiments"
        / "20260820-102500-joint-global-variant-holdout-r40"
        / "reference"
        / "J4_flow_matching_joint.config.json"
    )
    with path.open(encoding="utf-8") as handle:
        catalog = json.load(handle)["distribution_sets"]["catalog"]
    payloads: dict[str, dict[str, Any]] = {}
    for template_id, meta in R42_MATRIX_TEMPLATE_REGISTRY.items():
        source_key = meta["source_key"]
        payload = extract_r42_matrix_template_payload(source_key, catalog[source_key])
        digest = canonical_json_sha256(payload)
        if digest != meta["sha256"]:
            raise ValueError(
                f"R42 frozen template {template_id} digest mismatch: {digest} != {meta['sha256']}"
            )
        payloads[template_id] = payload
    return payloads


def verify_r42_seed_universe(pair_base_seed: int = 42) -> bool:
    tuples: list[tuple[int, ...]] = []
    for p in build_r42_pair_catalog(pair_base_seed):
        pair_index = p["pair_index"]
        tuples.append(
            R42Seed(
                pair_base_seed, pair_index, PURPOSE_STREAM_ROOT, AXIS_SPATIAL
            ).tuple()
        )
        tuples.append(
            R42Seed(
                pair_base_seed, pair_index, PURPOSE_STREAM_ROOT, AXIS_VELOCITY
            ).tuple()
        )
        for axis in (AXIS_SPATIAL, AXIS_VELOCITY):
            for coord in range(32):
                tuples.append(
                    R42Seed(
                        pair_base_seed,
                        pair_index,
                        PURPOSE_COORDINATE_PERMUTATION,
                        axis,
                        coord + 1,
                    ).tuple()
                )
        for ic in range(R42_NUM_INITIAL_CONDITIONS):
            tuples.append(
                R42Seed(
                    pair_base_seed,
                    pair_index,
                    PURPOSE_INITIAL_STATE,
                    AXIS_SPATIAL,
                    0,
                    ic + 1,
                ).tuple()
            )
            tuples.append(
                R42Seed(
                    pair_base_seed,
                    pair_index,
                    PURPOSE_INITIAL_STATE,
                    AXIS_VELOCITY,
                    0,
                    ic + 1,
                ).tuple()
            )
            for rep in range(R42_REPEATS_PER_INITIAL):
                tuples.append(
                    R42Seed(
                        pair_base_seed,
                        pair_index,
                        PURPOSE_REPEAT_SIMULATION,
                        AXIS_JOINT,
                        0,
                        ic + 1,
                        rep + 1,
                    ).tuple()
                )
    if len(tuples) != len(set(tuples)):
        return False
    values = [r42_seed_uint64(t) for t in tuples]
    return len(values) == len(set(values))
