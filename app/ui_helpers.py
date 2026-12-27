"""Shared helpers for the Streamlit application (caching, path setup, honest alerts)."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.pipeline import DeepfakePipeline
from src.utils.config import load_all_configs
from src.utils.paths import FIGURES_DIR, METRICS_DIR, RUNS_DIR


@st.cache_resource
def get_pipeline() -> DeepfakePipeline:
    """Create and cache a single DeepfakePipeline instance across reruns."""
    return DeepfakePipeline()


def load_json_if_exists(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    try:
        with path.open("r", encoding="utf-8") as fh:
            data = json.load(fh)
        return data if isinstance(data, dict) else None
    except Exception:
        return None


def render_model_readiness_banner(status: dict[str, Any]) -> None:
    """Render an honest on-page alert summarizing checkpoint & calibration readiness."""
    if not status["is_loaded"]:
        st.warning(
            f"No trained checkpoint was found at `{status['checkpoint_path']}`. "
            "Input validation, face detection, and image quality analysis still run, "
            "but REAL / FAKE / UNCERTAIN predictions will not be fabricated until a "
            "valid trained checkpoint is provided.",
            title="Model checkpoint missing",
            icon=":material/warning:",
        )
        return

    if status.get("is_smoke_test"):
        st.error(
            "The currently loaded checkpoint is flagged as a synthetic SMOKE-TEST model. "
            "Its outputs verify software plumbing only and must never be treated as real "
            "deepfake detection results.",
            title="Smoke-test checkpoint loaded",
            icon=":material/science:",
        )
    elif not status.get("calibration_fitted"):
        st.info(
            "Confidence values are currently **uncalibrated** because temperature scaling "
            "has not yet been fitted on a held-out validation set. Run `scripts/evaluate.py` "
            "after training to fit calibration parameters.",
            title="Uncalibrated confidence",
            icon=":material/info:",
        )


def render_decision_badge(final_label: str) -> str:
    """Return an accessible text badge combining icon, text, and color."""
    if final_label == "REAL":
        return ":green-badge[:material/verified: REAL]"
    if final_label == "FAKE":
        return ":red-badge[:material/report: FAKE]"
    return ":orange-badge[:material/help: UNCERTAIN]"


def get_project_paths() -> dict[str, Path]:
    return {
        "root": PROJECT_ROOT,
        "metrics": METRICS_DIR,
        "figures": FIGURES_DIR,
        "runs": RUNS_DIR,
    }


def get_configs() -> dict[str, dict[str, Any]]:
    return load_all_configs()
