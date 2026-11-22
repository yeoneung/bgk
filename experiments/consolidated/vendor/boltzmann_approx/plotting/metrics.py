from __future__ import annotations

import shutil
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def savefig(path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(path, bbox_inches="tight")
    plt.close()
    print(path)
    return path


def metric_times(rows: list[dict]) -> np.ndarray:
    return np.asarray([float(r["t"]) for r in rows], dtype=float)


def boltzmann_h_diagnostics(
    reference_by_time: list[np.ndarray],
    model_by_time: list[np.ndarray],
    *,
    particles_per_ensemble: int,
    bins_per_dimension: int = 10,
) -> dict[str, np.ndarray | float | int | str]:
    """Estimate the velocity-space Boltzmann H functional per ensemble.

    The empirical particle measure has no finite differential entropy.  We
    therefore estimate ``H = integral f log(f) dv`` with a fixed 3-D histogram
    for each trajectory.  A trajectory's reference and model samples at every
    time share the same bin edges, making temporal and model/reference changes
    comparable.  Values are averaged only after estimating H independently for
    every ensemble; mixing ensembles first would not test the BGK H theorem.
    """
    if not reference_by_time or len(reference_by_time) != len(model_by_time):
        raise ValueError(
            "reference and model trajectories must be non-empty and aligned"
        )
    particles = int(particles_per_ensemble)
    bins = int(bins_per_dimension)
    if particles < 2 or bins < 2:
        raise ValueError("particles_per_ensemble and bins_per_dimension must be >= 2")

    reference = [np.asarray(value, dtype=float) for value in reference_by_time]
    model = [np.asarray(value, dtype=float) for value in model_by_time]
    dimension = int(reference[0].shape[-1])
    if dimension != 3:
        raise ValueError(
            f"Boltzmann H diagnostic currently requires 3-D velocity, got {dimension}"
        )
    if any(
        value.ndim != 2 or value.shape[1] != dimension for value in reference + model
    ):
        raise ValueError("all velocity arrays must have shape [samples, 3]")
    if any(value.shape[0] % particles for value in reference + model):
        raise ValueError("sample count must be divisible by particles_per_ensemble")
    ensemble_count = reference[0].shape[0] // particles
    if any(
        value.shape[0] // particles != ensemble_count for value in reference + model
    ):
        raise ValueError("all times must contain the same ensemble count")

    ref_blocks = [
        value.reshape(ensemble_count, particles, dimension) for value in reference
    ]
    model_blocks = [
        value.reshape(ensemble_count, particles, dimension) for value in model
    ]
    ref_h = np.empty((ensemble_count, len(reference)), dtype=float)
    model_h = np.empty_like(ref_h)
    clipped = np.empty((ensemble_count, len(reference), 2), dtype=float)

    for ensemble in range(ensemble_count):
        pooled = np.concatenate(
            [block[ensemble] for block in ref_blocks + model_blocks], axis=0
        )
        lower = np.percentile(pooled, 0.1, axis=0)
        upper = np.percentile(pooled, 99.9, axis=0)
        span = np.maximum(upper - lower, 1e-6)
        lower, upper = lower - 0.05 * span, upper + 0.05 * span
        edges = [np.linspace(lower[j], upper[j], bins + 1) for j in range(dimension)]
        cell_volume = float(np.prod([(edge[-1] - edge[0]) / bins for edge in edges]))

        def estimate(
            samples: np.ndarray,
            bin_edges: list[np.ndarray] = edges,
            volume: float = cell_volume,
        ) -> tuple[float, float]:
            counts, _ = np.histogramdd(samples, bins=bin_edges)
            inside = float(counts.sum())
            probabilities = counts[counts > 0] / inside
            h_value = float(np.sum(probabilities * np.log(probabilities / volume)))
            return h_value, 1.0 - inside / samples.shape[0]

        for time_index, (ref_block, model_block) in enumerate(
            zip(ref_blocks, model_blocks)
        ):
            ref_h[ensemble, time_index], clipped[ensemble, time_index, 0] = estimate(
                ref_block[ensemble]
            )
            model_h[ensemble, time_index], clipped[ensemble, time_index, 1] = estimate(
                model_block[ensemble]
            )

    return {
        "reference_h": ref_h,
        "model_h": model_h,
        "reference_positive_step": np.maximum(np.diff(ref_h, axis=1), 0.0),
        "model_positive_step": np.maximum(np.diff(model_h, axis=1), 0.0),
        "ensemble_count": ensemble_count,
        "particles_per_ensemble": particles,
        "bins_per_dimension": bins,
        "max_clipped_fraction": float(clipped.max()),
        "estimator": "per-ensemble fixed-grid velocity histogram",
    }


def plot_boltzmann_h_theorem(
    reference_by_time: list[np.ndarray],
    model_by_time: list[np.ndarray],
    times: list[float],
    out_path: str | Path,
    *,
    particles_per_ensemble: int,
    reference_label: str,
    model_label: str,
    title: str,
    bins_per_dimension: int = 10,
) -> Path:
    """Plot ensemble-wise H evolution and positive-step violations."""
    diagnostic = boltzmann_h_diagnostics(
        reference_by_time,
        model_by_time,
        particles_per_ensemble=particles_per_ensemble,
        bins_per_dimension=bins_per_dimension,
    )
    t = np.asarray(times, dtype=float)
    ref = np.asarray(diagnostic["reference_h"])
    model = np.asarray(diagnostic["model_h"])
    baseline = ref[:, :1]
    ref_delta, model_delta = ref - baseline, model - baseline

    fig, axes = plt.subplots(2, 1, figsize=(9.2, 7.2), sharex=True)
    for values, label, marker in (
        (ref_delta, reference_label, "o"),
        (model_delta, model_label, "s"),
    ):
        mean, std = values.mean(axis=0), values.std(axis=0)
        axes[0].plot(t, mean, marker=marker, label=label)
        axes[0].fill_between(t, mean - std, mean + std, alpha=0.16)
    axes[0].axhline(0.0, color="k", linewidth=0.8, alpha=0.5)
    axes[0].set_ylabel(r"$H(t)-H_{ref}(0)$")
    axes[0].set_title(r"Boltzmann $H=\int f\log f\,dv$ (non-increasing under BGK)")
    axes[0].legend(fontsize=8)

    step_t = t[1:]
    for values, label, marker in (
        (np.asarray(diagnostic["reference_positive_step"]), reference_label, "o"),
        (np.asarray(diagnostic["model_positive_step"]), model_label, "s"),
    ):
        mean = values.mean(axis=0)
        axes[1].plot(step_t, mean, marker=marker, label=label)
    axes[1].axhline(0.0, color="k", linewidth=0.8, alpha=0.5)
    axes[1].set_ylabel(r"mean $\max(H_k-H_{k-1},0)$")
    axes[1].set_xlabel("time")
    axes[1].set_title("Estimated positive-step H-theorem residual (zero is ideal)")
    for axis in axes:
        axis.grid(alpha=0.25)
    fig.suptitle(
        f"{title}\n"
        f"fixed {diagnostic['bins_per_dimension']}³ bins per ensemble; "
        f"N={diagnostic['particles_per_ensemble']}; "
        f"max clipped={100 * float(diagnostic['max_clipped_fraction']):.2f}%",
        y=1.02,
        fontsize=11,
    )
    return savefig(out_path)


def plot_training_validation_curve(
    history: list[dict],
    out_path: str | Path,
    *,
    title: str = "Training and validation curves",
) -> Path:
    """Plot the monitored objective and sliced-Wasserstein histories."""
    if not history:
        raise ValueError("Training history must contain at least one event")

    steps = np.asarray([int(event["step"]) for event in history], dtype=int)

    def train_block(event: dict) -> dict:
        """Window mean when the trainer records one, else the single batch."""
        return event.get("train_window") or event["train_recent"]

    windowed = all(event.get("train_window") for event in history)
    updates = {int(event.get("train_window_updates", 0)) for event in history}
    train_label = (
        f"train (mean of {max(updates)} updates)"
        if windowed and updates != {0}
        else "train (single batch)"
    )

    # ``val['loss']`` is the common distribution objective only.  A trainer's
    # ``loss`` may also carry moment and family-specific auxiliary terms, which
    # would make the two curves incomparable, so prefer the matching subset when
    # the trainer records it.
    def train_metric(event: dict, metric: str) -> float:
        block = train_block(event)
        if metric == "loss" and "common_objective" in block:
            return float(block["common_objective"])
        return float(block[metric])

    comparable = all("common_objective" in train_block(event) for event in history)
    objective_label = (
        "Common distribution objective ↓"
        if comparable
        else "Objective ↓  (train includes auxiliary terms)"
    )
    panels = (
        ("loss", objective_label),
        ("sw_loss", "Sliced-Wasserstein loss ↓"),
    )
    fig, axes = plt.subplots(2, 1, figsize=(9.0, 7.0), sharex=True)
    for axis, (metric, ylabel) in zip(axes, panels):
        train_values = np.asarray(
            [train_metric(event, metric) for event in history],
            dtype=float,
        )
        validation_values = np.asarray(
            [float(event["val"][metric]) for event in history],
            dtype=float,
        )
        spread_key = "common_objective" if metric == "loss" and comparable else metric
        spreads = [
            (event.get("train_window_spread") or {}).get(spread_key)
            for event in history
        ]
        if all(spread is not None for spread in spreads):
            axis.fill_between(
                steps,
                [float(spread[0]) for spread in spreads],
                [float(spread[1]) for spread in spreads],
                alpha=0.18,
                linewidth=0,
                label="train batch min-max",
            )
        axis.plot(steps, train_values, marker="o", markersize=3, label=train_label)
        axis.plot(
            steps, validation_values, marker="o", markersize=3, label="validation"
        )
        best_index = int(np.argmin(validation_values))
        axis.scatter(
            [steps[best_index]],
            [validation_values[best_index]],
            marker="*",
            s=120,
            zorder=3,
            label=f"best validation @ {steps[best_index]}",
        )
        selected_indices = [
            index for index, event in enumerate(history) if event.get("selected_best")
        ]
        if selected_indices:
            selected_index = selected_indices[-1]
            if selected_index != best_index:
                axis.scatter(
                    [steps[selected_index]],
                    [validation_values[selected_index]],
                    marker="D",
                    s=45,
                    zorder=3,
                    label=f"selected checkpoint @ {steps[selected_index]}",
                )
        axis.set_ylabel(ylabel)
        axis.grid(alpha=0.25)
        axis.legend(fontsize=8)
    axes[-1].set_xlabel("optimizer update")
    fig.suptitle(title, y=1.01)
    saved_path = savefig(out_path)
    if saved_path.name == "validation_curve.png" and saved_path.parent.name == "plots":
        model_plot_path = (
            saved_path.parent.parent / "model" / "plots" / "validation_curve.png"
        )
        model_plot_path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(saved_path, model_plot_path)
    return saved_path


def plot_distribution_error_curves(
    rows: list[dict], out_path: str | Path, *, title: str
) -> Path:
    t = metric_times(rows)
    fig, axes = plt.subplots(2, 2, figsize=(11, 7))
    axes = axes.ravel()
    axes[0].plot(t, [r["sliced_wasserstein"] for r in rows], marker="o")
    axes[0].set_title("Sliced Wasserstein")
    axes[1].plot(t, [r["rbf_mmd"] for r in rows], marker="o")
    axes[1].set_title("RBF MMD")
    axes[2].plot(t, [r["mean_l2_error"] for r in rows], marker="o")
    axes[2].set_title("Mean velocity L2")
    if rows and "marginal_w1" in rows[0]:
        w = np.asarray([r["marginal_w1"] for r in rows], dtype=float)
        for j in range(w.shape[1]):
            axes[3].plot(t, w[:, j], marker="o", label=f"v{j + 1}")
        axes[3].legend(fontsize=8)
    else:
        axes[3].axis("off")
    axes[3].set_title("Marginal W1")
    for ax in axes:
        ax.set_xlabel("time")
    fig.suptitle(title, y=1.02)
    return savefig(out_path)


def plot_moment_energy_temperature(
    rows: list[dict], out_path: str | Path, *, title: str
) -> Path:
    t = metric_times(rows)
    fig, axes = plt.subplots(2, 2, figsize=(11, 7))
    axes = axes.ravel()
    ref_mean = np.asarray([r["reference_mean"] for r in rows], dtype=float)
    model_mean = np.asarray([r["model_mean"] for r in rows], dtype=float)
    for j in range(ref_mean.shape[1]):
        axes[0].plot(t, ref_mean[:, j], marker="o", label=f"ref v{j + 1}")
        axes[0].plot(t, model_mean[:, j], "--", marker="s", label=f"model v{j + 1}")
    axes[0].set_title("Mean velocity components")
    axes[0].legend(fontsize=7, ncol=2)

    axes[1].plot(
        t, [r["reference_temperature"] for r in rows], marker="o", label="reference"
    )
    axes[1].plot(
        t, [r["model_temperature"] for r in rows], "--", marker="s", label="model"
    )
    axes[1].set_title("Temperature")
    axes[1].legend(fontsize=8)

    axes[2].plot(
        t, [r["reference_kinetic_energy"] for r in rows], marker="o", label="reference"
    )
    axes[2].plot(
        t, [r["model_kinetic_energy"] for r in rows], "--", marker="s", label="model"
    )
    axes[2].set_title("Kinetic energy")
    axes[2].legend(fontsize=8)

    temp_err = np.asarray(
        [r["model_temperature"] - r["reference_temperature"] for r in rows], dtype=float
    )
    energy_err = np.asarray(
        [r["model_kinetic_energy"] - r["reference_kinetic_energy"] for r in rows],
        dtype=float,
    )
    axes[3].plot(t, temp_err, marker="o", label="temperature error")
    axes[3].plot(t, energy_err, marker="s", label="kinetic energy error")
    axes[3].axhline(0.0, color="k", lw=1, alpha=0.5)
    axes[3].set_title("Moment/energy errors")
    axes[3].legend(fontsize=8)
    for ax in axes:
        ax.set_xlabel("time")
    fig.suptitle(title, y=1.02)
    return savefig(out_path)


def plot_velocity_phase_scatter(
    reference_by_time: list[np.ndarray],
    model_by_time: list[np.ndarray],
    times: list[float],
    out_path: str | Path,
    *,
    reference_label: str,
    model_label: str,
    title: str,
    max_points: int = 1500,
) -> Path:
    n = len(times)
    fig, axes = plt.subplots(n, 3, figsize=(12, 3.0 * n), squeeze=False)
    pairs = [(0, 1), (0, 2), (1, 2)]
    pair_names = ["v1-v2", "v1-v3", "v2-v3"]
    rng = np.random.default_rng(1234)
    for ri, (ref, mod, tval) in enumerate(zip(reference_by_time, model_by_time, times)):
        for ci, ((a, b), name) in enumerate(zip(pairs, pair_names)):
            ax = axes[ri, ci]
            ref_s = ref
            mod_s = mod
            if ref_s.shape[0] > max_points:
                ref_s = ref_s[
                    rng.choice(ref_s.shape[0], size=max_points, replace=False)
                ]
            if mod_s.shape[0] > max_points:
                mod_s = mod_s[
                    rng.choice(mod_s.shape[0], size=max_points, replace=False)
                ]
            ax.scatter(ref_s[:, a], ref_s[:, b], s=4, alpha=0.28, label=reference_label)
            ax.scatter(mod_s[:, a], mod_s[:, b], s=4, alpha=0.28, label=model_label)
            if ri == 0:
                ax.set_title(name)
            if ci == 0:
                ax.set_ylabel(f"t={tval:.3g}")
            ax.set_xlabel(f"v{a + 1}")
            ax.set_ylabel(
                (ax.get_ylabel() + "\n" if ax.get_ylabel() else "") + f"v{b + 1}"
            )
            if ri == 0 and ci == 2:
                ax.legend(fontsize=8)
    fig.suptitle(title, y=1.01)
    return savefig(out_path)


def plot_true_vs_model_scatter(
    reference: np.ndarray,
    model: np.ndarray,
    out_path: str | Path,
    *,
    title: str,
    max_points: int = 4000,
) -> Path:
    rng = np.random.default_rng(1234)
    n = min(reference.shape[0], model.shape[0])
    idx = np.arange(n)
    if n > max_points:
        idx = rng.choice(n, size=max_points, replace=False)
    ref = reference[idx]
    mod = model[idx]
    fig, axes = plt.subplots(1, ref.shape[1], figsize=(4.3 * ref.shape[1], 4.0))
    axes = np.asarray(axes).reshape(-1)
    for j, ax in enumerate(axes):
        ax.scatter(ref[:, j], mod[:, j], s=5, alpha=0.3)
        lo = float(min(ref[:, j].min(), mod[:, j].min()))
        hi = float(max(ref[:, j].max(), mod[:, j].max()))
        ax.plot([lo, hi], [lo, hi], color="k", lw=1, alpha=0.55)
        ax.set_xlabel(f"reference v{j + 1}")
        ax.set_ylabel(f"model v{j + 1}")
        ax.set_title(f"v{j + 1}")
    fig.suptitle(title, y=1.03)
    return savefig(out_path)


def plot_velocity_marginal_histograms(
    reference_by_time: list[np.ndarray],
    model_by_time: list[np.ndarray],
    times: list[float],
    out_path: str | Path,
    *,
    reference_label: str,
    model_label: str,
    title: str,
    fixed_scale: float | None = None,
    max_rows: int | None = None,
) -> Path:
    n = len(times)
    fig, axes = plt.subplots(n, 3, figsize=(12, 2.35 * n), sharex="col", squeeze=False)
    rng = np.random.default_rng(1234)
    for ti, (ref, mod, tval) in enumerate(zip(reference_by_time, model_by_time, times)):
        if max_rows and ref.shape[0] > max_rows:
            ref = ref[rng.choice(ref.shape[0], size=max_rows, replace=False)]
        if max_rows and mod.shape[0] > max_rows:
            mod = mod[rng.choice(mod.shape[0], size=max_rows, replace=False)]
        for j in range(ref.shape[1]):
            ax = axes[ti, j]
            if fixed_scale is None:
                lo = min(np.percentile(ref[:, j], 0.5), np.percentile(mod[:, j], 0.5))
                hi = max(np.percentile(ref[:, j], 99.5), np.percentile(mod[:, j], 99.5))
                if not np.isfinite(lo) or not np.isfinite(hi) or lo == hi:
                    lo, hi = -1.0, 1.0
            else:
                lo, hi = -float(fixed_scale), float(fixed_scale)
            bins = np.linspace(lo, hi, 55)
            ax.hist(
                ref[:, j], bins=bins, density=True, alpha=0.55, label=reference_label
            )
            ax.hist(mod[:, j], bins=bins, density=True, alpha=0.55, label=model_label)
            ax.set_xlim(lo, hi)
            if ti == 0:
                ax.set_title(f"v{j + 1}")
            if j == 0:
                ax.set_ylabel(f"t={tval:.3g}\ndensity")
            if ti == n - 1:
                ax.set_xlabel(f"v{j + 1}")
            if ti == 0 and j == ref.shape[1] - 1:
                ax.legend(fontsize=8)
    fig.suptitle(title, y=1.01)
    return savefig(out_path)


def plot_position_marginal_histograms(
    reference_by_time: list[np.ndarray],
    model_by_time: list[np.ndarray],
    times: list[float],
    out_path: str | Path,
    *,
    reference_label: str,
    model_label: str,
    title: str,
    period: float,
    max_rows: int | None = None,
) -> Path:
    """Plot periodic position marginals over one canonical torus period."""
    if float(period) <= 0.0:
        raise ValueError("period must be positive")
    n = len(times)
    dim = int(reference_by_time[0].shape[1])
    fig, axes = plt.subplots(
        n,
        dim,
        figsize=(4.0 * dim, 2.35 * n),
        sharex="col",
        squeeze=False,
    )
    rng = np.random.default_rng(1234)
    bins = np.linspace(0.0, float(period), 55)
    for ti, (ref, mod, tval) in enumerate(zip(reference_by_time, model_by_time, times)):
        if max_rows and ref.shape[0] > max_rows:
            ref = ref[rng.choice(ref.shape[0], size=max_rows, replace=False)]
        if max_rows and mod.shape[0] > max_rows:
            mod = mod[rng.choice(mod.shape[0], size=max_rows, replace=False)]
        ref = np.mod(ref, float(period))
        mod = np.mod(mod, float(period))
        for j in range(dim):
            ax = axes[ti, j]
            ax.hist(
                ref[:, j], bins=bins, density=True, alpha=0.55, label=reference_label
            )
            ax.hist(mod[:, j], bins=bins, density=True, alpha=0.55, label=model_label)
            ax.set_xlim(0.0, float(period))
            if ti == 0:
                ax.set_title(f"x{j + 1}")
            if j == 0:
                ax.set_ylabel(f"t={tval:.3g}\ndensity")
            if ti == n - 1:
                ax.set_xlabel(f"x{j + 1}")
            if ti == 0 and j == dim - 1:
                ax.legend(fontsize=8)
    fig.suptitle(title, y=1.01)
    return savefig(out_path)


def plot_position_phase_scatter(
    reference_by_time: list[np.ndarray],
    model_by_time: list[np.ndarray],
    times: list[float],
    out_path: str | Path,
    *,
    reference_label: str,
    model_label: str,
    title: str,
    period: float,
    max_points: int = 1500,
) -> Path:
    """Plot pairwise position coordinates on the periodic spatial domain."""
    dim = int(reference_by_time[0].shape[1])
    pairs = [(a, b) for a in range(dim) for b in range(a + 1, dim)]
    if not pairs:
        pairs = [(0, 0)]
    n = len(times)
    fig, axes = plt.subplots(
        n,
        len(pairs),
        figsize=(4.0 * len(pairs), 3.0 * n),
        squeeze=False,
    )
    rng = np.random.default_rng(1234)
    for ri, (ref, mod, tval) in enumerate(zip(reference_by_time, model_by_time, times)):
        ref = np.mod(ref, float(period))
        mod = np.mod(mod, float(period))
        if ref.shape[0] > max_points:
            ref = ref[rng.choice(ref.shape[0], size=max_points, replace=False)]
        if mod.shape[0] > max_points:
            mod = mod[rng.choice(mod.shape[0], size=max_points, replace=False)]
        for ci, (a, b) in enumerate(pairs):
            ax = axes[ri, ci]
            ax.scatter(ref[:, a], ref[:, b], s=4, alpha=0.28, label=reference_label)
            ax.scatter(mod[:, a], mod[:, b], s=4, alpha=0.28, label=model_label)
            ax.set_xlim(0.0, float(period))
            ax.set_ylim(0.0, float(period))
            if ri == 0:
                ax.set_title(f"x{a + 1}-x{b + 1}")
            ax.set_xlabel(f"x{a + 1}")
            ax.set_ylabel(f"t={tval:.3g}\nx{b + 1}" if ci == 0 else f"x{b + 1}")
            if ri == 0 and ci == len(pairs) - 1:
                ax.legend(fontsize=8)
    fig.suptitle(title, y=1.01)
    return savefig(out_path)


def position_coordinate_w1(
    reference: np.ndarray,
    model: np.ndarray,
    *,
    period: float,
) -> np.ndarray:
    """Coordinate-wise wrapped empirical W1 used by the R40 diagnostics."""
    reference = np.mod(np.asarray(reference, dtype=float), float(period))
    model = np.mod(np.asarray(model, dtype=float), float(period))
    if reference.shape != model.shape or reference.ndim != 2:
        raise ValueError(
            "reference and model positions must have matching [n,dim] shapes"
        )
    return np.mean(np.abs(np.sort(reference, axis=0) - np.sort(model, axis=0)), axis=0)


def spatial_support_overlap(
    reference: np.ndarray,
    model: np.ndarray,
    *,
    period: float,
    bins: int = 32,
) -> dict[str, float]:
    """Weighted occupancy overlap over all pairwise position projections."""
    reference = np.mod(np.asarray(reference, dtype=float), float(period))
    model = np.mod(np.asarray(model, dtype=float), float(period))
    if reference.shape != model.shape or reference.ndim != 2:
        raise ValueError(
            "reference and model positions must have matching [n,dim] shapes"
        )
    pairs = [
        (a, b)
        for a in range(reference.shape[1])
        for b in range(a + 1, reference.shape[1])
    ]
    values: dict[str, float] = {}
    overlaps = []
    for a, b in pairs:
        ref_hist, _, _ = np.histogram2d(
            reference[:, a],
            reference[:, b],
            bins=int(bins),
            range=((0.0, float(period)), (0.0, float(period))),
        )
        model_hist, _, _ = np.histogram2d(
            model[:, a],
            model[:, b],
            bins=int(bins),
            range=((0.0, float(period)), (0.0, float(period))),
        )
        if ref_hist.sum() == 0.0 or model_hist.sum() == 0.0:
            overlap = float("nan")
        else:
            overlap = float(
                np.minimum(
                    ref_hist / ref_hist.sum(), model_hist / model_hist.sum()
                ).sum()
            )
        values[f"x{a + 1}_x{b + 1}"] = overlap
        overlaps.append(overlap)
    finite = [value for value in overlaps if np.isfinite(value)]
    values["mean"] = float(np.mean(finite)) if finite else float("nan")
    return values


def plot_position_support_evolution_scatter(
    reference_by_time: list[np.ndarray],
    model_by_time: list[np.ndarray],
    times: list[float],
    out_path: str | Path,
    *,
    reference_label: str,
    model_label: str,
    title: str,
    period: float,
    max_points: int = 1200,
) -> Path:
    """Side-by-side spatial support through time for all 3-D projections."""
    pairs = [(0, 1), (0, 2), (1, 2)]
    rows = len(times)
    fig, axes = plt.subplots(rows, 6, figsize=(20, 3.0 * rows), squeeze=False)
    rng = np.random.default_rng(1234)
    for ri, (reference, model, tval) in enumerate(
        zip(reference_by_time, model_by_time, times)
    ):
        reference = np.mod(reference, float(period))
        model = np.mod(model, float(period))
        if len(reference) > max_points:
            reference = reference[rng.choice(len(reference), max_points, replace=False)]
        if len(model) > max_points:
            model = model[rng.choice(len(model), max_points, replace=False)]
        for pi, (a, b) in enumerate(pairs):
            for source_index, (values, label, color) in enumerate(
                (
                    (reference, reference_label, "#2563eb"),
                    (model, model_label, "#f97316"),
                )
            ):
                ax = axes[ri, 2 * pi + source_index]
                ax.scatter(values[:, a], values[:, b], s=4, alpha=0.35, color=color)
                ax.set_xlim(0.0, float(period))
                ax.set_ylim(0.0, float(period))
                ax.set_aspect("equal", adjustable="box")
                if ri == 0:
                    ax.set_title(f"{label}: x{a + 1}-x{b + 1}")
                ax.set_xlabel(f"x{a + 1}")
                if 2 * pi + source_index == 0:
                    ax.set_ylabel(f"t={tval:.3g}\nx{b + 1}")
                else:
                    ax.set_ylabel(f"x{b + 1}")
    fig.suptitle(title, y=1.005)
    return savefig(out_path)


def plot_joint_phase_space_error_curves(
    rows: list[dict],
    out_path: str | Path,
    *,
    title: str,
) -> Path:
    """Compare velocity, periodic-position, and joint phase-space errors."""
    t = metric_times(rows)
    fig, axes = plt.subplots(2, 2, figsize=(11, 7))
    axes = axes.ravel()
    panels = (
        ("sliced_wasserstein", "Velocity SW"),
        ("position_periodic_sliced_wasserstein", "Periodic-position SW"),
        ("joint_phase_space_sliced_wasserstein", "Joint phase-space SW"),
        ("joint_phase_space_rbf_mmd", "Joint phase-space MMD"),
    )
    for axis, (key, label) in zip(axes, panels):
        axis.plot(t, [float(row[key]) for row in rows], marker="o")
        axis.set_title(label)
        axis.set_xlabel("time")
        axis.grid(alpha=0.25)
    fig.suptitle(title, y=1.02)
    return savefig(out_path)


def plot_distribution_summary_bars(
    summary_entries: list[dict], out_path: str | Path, *, title: str
) -> Path:
    if not summary_entries:
        raise ValueError("No distribution summaries to plot")
    labels = [f"{e['role']}:{e['name']}" for e in summary_entries]
    metrics = [
        ("mean_sliced_wasserstein", "mean SW"),
        ("mean_rbf_mmd", "mean MMD"),
        ("mean_l2_error", "mean velocity L2"),
    ]
    fig, axes = plt.subplots(
        1,
        len(metrics),
        figsize=(5.0 * len(metrics), max(4.0, 0.35 * len(labels) + 1.5)),
    )
    axes = np.asarray(axes).reshape(-1)
    y = np.arange(len(labels))
    for ax, (key, label) in zip(axes, metrics):
        values = [float(e["summary"].get(key, np.nan)) for e in summary_entries]
        ax.barh(y, values)
        ax.set_yticks(y, labels if ax is axes[0] else [])
        ax.invert_yaxis()
        ax.set_xlabel(label)
        ax.set_title(label)
    fig.suptitle(title, y=1.02)
    return savefig(out_path)


def plot_domain_summary_bars(
    summary_entries: list[dict],
    out_path: str | Path,
    *,
    title: str,
    metrics: tuple[tuple[str, str], ...],
) -> Path:
    """Domain-specific distribution summary used by R40 velocity/x/joint plots."""
    if not summary_entries:
        raise ValueError("No distribution summaries to plot")
    columns = min(3, len(metrics))
    rows = (len(metrics) + columns - 1) // columns
    fig, axes = plt.subplots(
        rows,
        columns,
        figsize=(5.2 * columns, max(4.2, 0.36 * len(summary_entries) + 1.8) * rows),
        squeeze=False,
    )
    labels = [f"{entry['role']}:{entry['name']}" for entry in summary_entries]
    y = np.arange(len(labels))
    for index, (key, label) in enumerate(metrics):
        ax = axes.flat[index]
        ax.barh(
            y, [float(entry["summary"].get(key, np.nan)) for entry in summary_entries]
        )
        ax.set_yticks(y, labels if index % columns == 0 else [])
        ax.invert_yaxis()
        ax.set_xlabel(label)
        ax.set_title(label)
    for ax in axes.flat[len(metrics) :]:
        ax.set_visible(False)
    fig.suptitle(title, y=1.005)
    return savefig(out_path)
