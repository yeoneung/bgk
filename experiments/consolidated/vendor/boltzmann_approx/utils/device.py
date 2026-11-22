from __future__ import annotations

import torch


def resolve_device(requested: str | None = "auto") -> str:
    req = (requested or "auto").strip().lower()
    if req == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    if req == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested, but torch.cuda.is_available() is False")
    if req not in {"cpu", "cuda"}:
        raise ValueError(f"Unsupported device={requested!r}; use auto, cpu, or cuda")
    return req


def device_info(device: str) -> dict:
    out = {"resolved_device": device, "cuda_available": bool(torch.cuda.is_available())}
    if device == "cuda" and torch.cuda.is_available():
        idx = torch.cuda.current_device()
        out.update({"cuda_device_index": idx, "cuda_device_name": torch.cuda.get_device_name(idx)})
    return out


def synchronize_if_cuda(device: str | torch.device) -> None:
    if torch.device(device).type == "cuda":
        torch.cuda.synchronize()
