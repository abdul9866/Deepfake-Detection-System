"""Compute device detection and hardware summary."""

from __future__ import annotations

from typing import Any

import torch


def select_device(preferred: str = "auto") -> torch.device:
    """Select an available PyTorch device cleanly (auto, cpu, cuda, mps)."""
    pref = (preferred or "auto").lower().strip()
    if pref == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    if pref == "cuda":
        if torch.cuda.is_available():
            return torch.device("cuda")
        return torch.device("cpu")
    if pref == "mps":
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    return torch.device("cpu")


def get_hardware_info() -> dict[str, Any]:
    """Return a concise dictionary describing available compute hardware."""
    info: dict[str, Any] = {
        "torch_version": torch.__version__,
        "cuda_available": bool(torch.cuda.is_available()),
        "mps_available": bool(hasattr(torch.backends, "mps") and torch.backends.mps.is_available()),
        "selected_device": str(select_device("auto")),
        "gpu_name": None,
        "gpu_memory_gb": None,
    }
    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        info["gpu_name"] = props.name
        info["gpu_memory_gb"] = round(props.total_memory / (1024 ** 3), 2)
    return info
