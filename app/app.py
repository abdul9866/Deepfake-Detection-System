"""Streamlit entrypoint for the Deepfake Detection and Reliability Analysis System."""

from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

APP_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = APP_DIR.parent
for _p in (str(PROJECT_ROOT), str(APP_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from ui_helpers import get_pipeline

st.set_page_config(
    page_title="Deepfake Detection and Reliability Analysis System",
    page_icon=":material/shield:",
    layout="wide",
)

# Register multipage navigation using modern st.navigation + st.Page
pages = [
    st.Page(
        "app_pages/home.py",
        title="Home",
        icon=":material/home:",
        help="Project overview, main capabilities, system limitations, and quick navigation.",
    ),
    st.Page(
        "app_pages/image_detection.py",
        title="Image detection",
        icon=":material/image_search:",
        help="Upload a facial image for face cropping, quality assessment, reliability-aware prediction, and Grad-CAM.",
    ),
    st.Page(
        "app_pages/video_detection.py",
        title="Video detection",
        icon=":material/videocam:",
        help="Upload a video to extract frames, aggregate frame probabilities, measure disagreement, and inspect Grad-CAM frames.",
    ),
    st.Page(
        "app_pages/model_info.py",
        title="Model information",
        icon=":material/neurology:",
        help="Inspect XceptionNet architecture, checkpoint status, calibration state, dataset config, and limitations.",
    ),
    st.Page(
        "app_pages/evaluation_dashboard.py",
        title="Evaluation dashboard",
        icon=":material/monitoring:",
        help="View actual saved experiment metrics, confusion matrix, ROC curve, calibration, robustness, and selective prediction plots.",
    ),
    st.Page(
        "app_pages/about.py",
        title="About",
        icon=":material/info:",
        help="Research motivation, FaceForensics++ baseline separation, proposed contributions, technical stack, and academic disclaimer.",
    ),
]

page = st.navigation(pages, position="sidebar")

# Shared sidebar system status snapshot
with st.sidebar:
    st.divider()
    st.caption("System status")
    pipeline = get_pipeline()
    status = pipeline.get_model_status()
    if status["is_loaded"]:
        if status["is_smoke_test"]:
            st.badge("Smoke-test model", color="orange", icon=":material/science:")
        else:
            st.badge("Checkpoint loaded", color="green", icon=":material/check_circle:")
    else:
        st.badge("Checkpoint missing", color="red", icon=":material/error:")

    st.caption(
        f"Calibration: {'fitted' if status['calibration_fitted'] else 'uncalibrated'} "
        f"| Thresholds: {'validated' if status['thresholds_validated'] else 'defaults'}"
    )
    st.caption("Academic reference implementation — outputs are probabilistic, not definitive proof.")

st.title(page.title)
page.run()
