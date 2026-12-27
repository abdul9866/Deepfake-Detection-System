"""Centralized path utilities using pathlib."""

from __future__ import annotations

import os
from pathlib import Path

# Project root is two levels above src/utils/paths.py
PROJECT_ROOT = Path(__file__).resolve().parents[2]
CONFIGS_DIR = PROJECT_ROOT / "configs"
DATA_DIR = Path(os.getenv("DEEPFAKE_DATA_ROOT", str(PROJECT_ROOT / "data"))).expanduser()
MODELS_DIR = PROJECT_ROOT / "models"
CHECKPOINTS_DIR = MODELS_DIR / "checkpoints"
CALIBRATION_DIR = MODELS_DIR / "calibration"
REPORTS_DIR = PROJECT_ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"
METRICS_DIR = REPORTS_DIR / "metrics"
EXPLANATIONS_DIR = REPORTS_DIR / "explanations"
RUNS_DIR = REPORTS_DIR / "runs"


def resolve_project_path(path_value: str | Path) -> Path:
    """Resolve a relative path against PROJECT_ROOT while preserving absolute paths."""
    p = Path(path_value).expanduser()
    if p.is_absolute():
        return p
    return (PROJECT_ROOT / p).resolve()


def ensure_dir(path_value: str | Path) -> Path:
    """Create directory (and parents) if needed and return the Path."""
    p = Path(path_value)
    p.mkdir(parents=True, exist_ok=True)
    return p


def ensure_runtime_dirs() -> None:
    """Ensure standard runtime output directories exist."""
    for d in (
        DATA_DIR / "splits",
        CHECKPOINTS_DIR,
        CALIBRATION_DIR,
        FIGURES_DIR,
        METRICS_DIR,
        EXPLANATIONS_DIR,
        RUNS_DIR,
    ):
        d.mkdir(parents=True, exist_ok=True)
