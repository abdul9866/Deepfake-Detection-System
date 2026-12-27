"""YAML configuration loader with deep-merge and environment override support."""

from __future__ import annotations

import copy
import os
from pathlib import Path
from typing import Any

import yaml

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:  # pragma: no cover
    pass

from src.utils.paths import CONFIGS_DIR, resolve_project_path


def load_yaml(path: str | Path) -> dict[str, Any]:
    """Load a YAML file safely and return a dictionary."""
    resolved = resolve_project_path(path)
    if not resolved.exists():
        raise FileNotFoundError(f"Configuration file not found: {resolved}")
    with resolved.open("r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh)
    return data if isinstance(data, dict) else {}


def save_yaml(data: dict[str, Any], path: str | Path) -> Path:
    """Save a dictionary as YAML."""
    resolved = resolve_project_path(path)
    resolved.parent.mkdir(parents=True, exist_ok=True)
    with resolved.open("w", encoding="utf-8") as fh:
        yaml.safe_dump(data, fh, sort_keys=False, allow_unicode=True)
    return resolved


def deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    """Recursively merge override dictionary into a copy of base."""
    merged = copy.deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = deep_merge(merged[key], value)
        else:
            merged[key] = copy.deepcopy(value)
    return merged


def load_config(name: str = "default") -> dict[str, Any]:
    """Load one of the named configs in configs/ with optional env overrides."""
    filename = name if name.endswith(".yaml") else f"{name}.yaml"
    cfg = load_yaml(CONFIGS_DIR / filename)

    if name in ("default", "default.yaml"):
        if env_data := os.getenv("DEEPFAKE_DATA_ROOT"):
            cfg.setdefault("paths", {})["data_root"] = env_data
        if env_device := os.getenv("DEEPFAKE_DEVICE"):
            cfg.setdefault("hardware", {})["device"] = env_device
        if env_max_img := os.getenv("DEEPFAKE_MAX_IMAGE_MB"):
            cfg.setdefault("limits", {})["max_image_mb"] = float(env_max_img)
        if env_max_vid := os.getenv("DEEPFAKE_MAX_VIDEO_MB"):
            cfg.setdefault("limits", {})["max_video_mb"] = float(env_max_vid)
    elif name in ("inference", "inference.yaml"):
        if env_ckpt := os.getenv("DEEPFAKE_CHECKPOINT_PATH"):
            cfg.setdefault("model", {})["checkpoint_path"] = env_ckpt
        if env_cal := os.getenv("DEEPFAKE_CALIBRATION_PATH"):
            cfg.setdefault("model", {})["calibration_path"] = env_cal
        if env_device := os.getenv("DEEPFAKE_DEVICE"):
            cfg.setdefault("model", {})["device"] = env_device
    return cfg


def load_all_configs() -> dict[str, dict[str, Any]]:
    """Load default, training, inference, and reliability configurations."""
    return {
        "default": load_config("default"),
        "training": load_config("training"),
        "inference": load_config("inference"),
        "reliability": load_config("reliability"),
    }
