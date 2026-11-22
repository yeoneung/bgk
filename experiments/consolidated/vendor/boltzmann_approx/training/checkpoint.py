from __future__ import annotations

from dataclasses import asdict, is_dataclass
from pathlib import Path
from typing import Any

import torch

from boltzmann_approx.models.cvae import BGKConditionalVAE
from boltzmann_approx.utils.atomic import atomic_torch_save, atomic_write_json
from boltzmann_approx.utils.device import device_info


def _to_dict(cfg: Any) -> dict:
    if is_dataclass(cfg):
        return asdict(cfg)
    if isinstance(cfg, dict):
        return dict(cfg)
    raise TypeError(f"Cannot serialize config type {type(cfg)!r}")


def save_cvae_checkpoint(path: str | Path, model, optimizer, cfg, history: list[dict], latest_val_loss: float | None) -> None:
    cfg_dict = _to_dict(cfg)
    payload = {
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict() if optimizer is not None else None,
        "config": cfg_dict,
        "state_dim": int(cfg_dict.get("state_dim", cfg_dict.get("model", {}).get("state_dim", 3))),
        "latent_dim": int(cfg_dict.get("latent_dim", cfg_dict.get("model", {}).get("latent_dim", 16))),
        "hidden_dim": int(cfg_dict.get("hidden_dim", cfg_dict.get("model", {}).get("hidden_dim", 256))),
        "time_embed_dim": int(cfg_dict.get("time_embed_dim", cfg_dict.get("model", {}).get("time_embed_dim", 32))),
        "num_fourier_frequencies": int(cfg_dict.get("num_fourier_frequencies", cfg_dict.get("model", {}).get("num_fourier_frequencies", 8))),
        "latest_val_loss": latest_val_loss,
        "history": history,
    }
    atomic_torch_save(path, payload)


def write_manifest(run_dir: str | Path, *, run_type: str, cfg: dict, device: str, data_path: str | None = None, extra: dict | None = None) -> None:
    run_dir = Path(run_dir)
    manifest = {
        "framework": "boltzmann-approx",
        "run_type": run_type,
        "checkpoint_policy": "latest_only",
        "device": device_info(device),
        "config": cfg,
    }
    if data_path:
        p = Path(data_path)
        manifest["data"] = {"path": str(p), "exists": p.exists(), "size_bytes": p.stat().st_size if p.exists() else None}
    if extra:
        manifest.update(extra)
    atomic_write_json(run_dir / "manifest.json", manifest)


def load_cvae_model(checkpoint_path: str | Path, device: str) -> tuple[BGKConditionalVAE, dict]:
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=True)
    cfg = ckpt.get("config", {})
    nested = cfg.get("model", {}) if isinstance(cfg, dict) else {}
    model = BGKConditionalVAE(
        state_dim=int(ckpt.get("state_dim", cfg.get("state_dim", nested.get("state_dim", 3)))),
        latent_dim=int(ckpt.get("latent_dim", cfg.get("latent_dim", nested.get("latent_dim", 16)))),
        hidden_dim=int(ckpt.get("hidden_dim", cfg.get("hidden_dim", nested.get("hidden_dim", 256)))),
        time_embed_dim=int(ckpt.get("time_embed_dim", cfg.get("time_embed_dim", nested.get("time_embed_dim", 32)))),
        num_fourier_frequencies=int(ckpt.get("num_fourier_frequencies", cfg.get("num_fourier_frequencies", nested.get("num_fourier_frequencies", 8)))),
    ).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    return model, ckpt
