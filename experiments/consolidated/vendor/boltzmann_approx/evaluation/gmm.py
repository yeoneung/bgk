from __future__ import annotations

import torch

from boltzmann_approx.evaluation.distribution_metrics import component_w1, rbf_mmd, sliced_wasserstein, velocity_moments


def distribution_row_metrics(
    reference: torch.Tensor,
    model: torch.Tensor,
    *,
    t: float,
    time_idx: int,
    reference_kind: str,
    evaluation_kind: str,
    seed: int,
    include_exact_aliases: bool = False,
) -> dict:
    ref = reference.reshape(-1, reference.shape[-1]).float()
    mod = model.reshape(-1, model.shape[-1]).float()
    ref_m = velocity_moments(ref)
    mod_m = velocity_moments(mod)
    row = {
        "time_idx": int(time_idx),
        "t": float(t),
        "reference_kind": reference_kind,
        "evaluation_kind": evaluation_kind,
        "reference_n": int(ref.shape[0]),
        "model_n": int(mod.shape[0]),
        "reference_mean": ref_m["mean"].cpu().tolist(),
        "model_mean": mod_m["mean"].cpu().tolist(),
        "mean_l2_error": float((ref_m["mean"] - mod_m["mean"]).norm().cpu()),
        "reference_temperature": float(ref_m["temperature"].cpu()),
        "model_temperature": float(mod_m["temperature"].cpu()),
        "reference_kinetic_energy": float(ref_m["kinetic_energy"].cpu()),
        "model_kinetic_energy": float(mod_m["kinetic_energy"].cpu()),
        "sliced_wasserstein": float(sliced_wasserstein(ref, mod, seed=seed).cpu()),
        "rbf_mmd": float(rbf_mmd(ref, mod, seed=seed).cpu()),
        "marginal_w1": component_w1(ref, mod),
    }
    if include_exact_aliases:
        # Backward-compatible aliases for older report readers.  New code should
        # prefer reference_* and reference_kind.
        row["exact_mean"] = row["reference_mean"]
        row["exact_temperature"] = row["reference_temperature"]
        row["exact_kinetic_energy"] = row["reference_kinetic_energy"]
    return row


def summarize_distribution_rows(rows: list[dict]) -> dict:
    if not rows:
        return {}
    out = {
        "mean_sliced_wasserstein": sum(float(r["sliced_wasserstein"]) for r in rows) / len(rows),
        "max_sliced_wasserstein": max(float(r["sliced_wasserstein"]) for r in rows),
        "mean_rbf_mmd": sum(float(r["rbf_mmd"]) for r in rows) / len(rows),
        "mean_l2_error": sum(float(r["mean_l2_error"]) for r in rows) / len(rows),
    }
    for j in range(len(rows[0].get("marginal_w1", []))):
        vals = [float(r["marginal_w1"][j]) for r in rows]
        out[f"mean_w1_v{j + 1}"] = sum(vals) / len(vals)
        out[f"max_w1_v{j + 1}"] = max(vals)
    return out
