"""Model factory ensuring honest architecture selection and checkpoint metadata."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn

from src.models.baseline import LightweightBaselineCNN
from src.models.xception import XceptionNet
from src.utils.logging_utils import get_logger

logger = get_logger(__name__)


def build_model(
    architecture: str = "xception",
    num_classes: int = 2,
    dropout: float = 0.5,
    pretrained: bool = False,
    pretrained_weights_path: str | None = None,
) -> tuple[nn.Module, dict[str, Any]]:
    """Build the requested model architecture and return metadata describing its origin.

    Strictly never substitutes another architecture while calling it 'xception'.
    """
    arch = architecture.lower().strip()
    meta: dict[str, Any] = {
        "architecture": arch,
        "num_classes": num_classes,
        "pretrained_loaded": False,
        "pretrained_source": "none",
    }

    if arch == "xception":
        model: nn.Module = XceptionNet(num_classes=num_classes, dropout=dropout)
        if pretrained_weights_path:
            wpath = Path(pretrained_weights_path)
            if not wpath.exists():
                raise FileNotFoundError(f"Requested pretrained weights not found: {wpath}")
            state = torch.load(wpath, map_location="cpu", weights_only=False)
            sd = state.get("model_state_dict", state) if isinstance(state, dict) else state
            model.load_state_dict(sd, strict=False)
            meta["pretrained_loaded"] = True
            meta["pretrained_source"] = f"local_file:{wpath.name}"
        elif pretrained:
            if os.getenv("ALLOW_PRETRAINED_DOWNLOAD", "0") != "1":
                logger.warning(
                    "pretrained=True requested, but ALLOW_PRETRAINED_DOWNLOAD != 1. "
                    "Initializing XceptionNet with random weights (Kaiming init)."
                )
            else:
                try:
                    import timm  # type: ignore

                    timm_model = timm.create_model(
                        "legacy_xception", pretrained=True, num_classes=num_classes
                    )
                    meta["pretrained_loaded"] = True
                    meta["pretrained_source"] = "timm:legacy_xception(ImageNet)"
                    return timm_model, meta
                except Exception as exc:  # pragma: no cover
                    logger.warning(
                        "Could not load timm pretrained legacy_xception (%s). "
                        "Falling back to scratch-initialized PyTorch XceptionNet.",
                        exc,
                    )
        return model, meta

    if arch == "simple_cnn":
        return LightweightBaselineCNN(num_classes=num_classes, dropout=dropout), meta

    raise ValueError(
        f"Unsupported model architecture '{architecture}'. "
        "Supported: 'xception', 'simple_cnn'."
    )


def save_checkpoint(
    model: nn.Module,
    optimizer: torch.optim.Optimizer | None,
    epoch: int,
    metrics: dict[str, Any],
    checkpoint_path: str | Path,
    *,
    architecture: str = "xception",
    num_classes: int = 2,
    input_size: int = 299,
    config: dict[str, Any] | None = None,
    is_smoke_test: bool = False,
    trained_on_dataset: str = "unknown",
    created_at: str = "",
) -> Path:
    """Save a structured training checkpoint."""
    path = Path(checkpoint_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict() if optimizer is not None else None,
        "epoch": int(epoch),
        "metrics": metrics,
        "architecture": architecture,
        "num_classes": int(num_classes),
        "input_size": int(input_size),
        "config": config or {},
        "is_smoke_test": bool(is_smoke_test),
        "trained_on_dataset": trained_on_dataset,
        "created_at": created_at,
    }
    torch.save(payload, path)
    return path


def load_checkpoint_metadata(checkpoint_path: str | Path) -> dict[str, Any]:
    """Read metadata from a checkpoint file without moving tensors to GPU."""
    path = Path(checkpoint_path)
    if not path.exists():
        return {"exists": False, "path": str(path)}
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    if not isinstance(ckpt, dict):
        return {"exists": True, "path": str(path), "format": "raw_state_dict"}
    return {
        "exists": True,
        "path": str(path),
        "architecture": ckpt.get("architecture", "unknown"),
        "num_classes": ckpt.get("num_classes", 2),
        "input_size": ckpt.get("input_size", 299),
        "epoch": ckpt.get("epoch"),
        "metrics": ckpt.get("metrics", {}),
        "is_smoke_test": bool(ckpt.get("is_smoke_test", False)),
        "trained_on_dataset": ckpt.get("trained_on_dataset", "unknown"),
        "created_at": ckpt.get("created_at", ""),
    }


def resolve_gradcam_layer(model: nn.Module, target_layer_name: str = "conv4") -> nn.Module:
    """Resolve the target convolutional layer for Grad-CAM across model types."""
    if hasattr(model, "get_gradcam_target_layer"):
        return model.get_gradcam_target_layer(target_layer_name)
    if hasattr(model, target_layer_name):
        layer = getattr(model, target_layer_name)
        if isinstance(layer, nn.Module):
            return layer
    # Generic fallback: last Conv2d layer
    last_conv: nn.Module | None = None
    for module in model.modules():
        if isinstance(module, nn.Conv2d):
            last_conv = module
    if last_conv is None:
        raise ValueError("Could not find a Conv2d layer suitable for Grad-CAM.")
    return last_conv
