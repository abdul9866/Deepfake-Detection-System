"""Home page: project overview, features, limitations, and navigation."""

from __future__ import annotations

import streamlit as st

from ui_helpers import get_pipeline, render_model_readiness_banner

st.caption(
    "An Explainable and Reliability-Aware Deepfake Detection System for Facial Images and Videos"
)
st.markdown(
    "A quality-aware deepfake detection framework built on a **FaceForensics++** XceptionNet "
    "baseline with **video-level evidence aggregation**, **Grad-CAM visual explanations**, "
    "and **uncertainty-based (`REAL` / `FAKE` / `UNCERTAIN`) predictions**."
)

pipeline = get_pipeline()
render_model_readiness_banner(pipeline.get_model_status())

st.subheader("Core capabilities")
col1, col2 = st.columns(2)
with col1:
    with st.container(border=True, height="stretch"):
        st.markdown("#### :material/tune: Quality-aware analysis")
        st.markdown(
            "Measures resolution, Laplacian blur variance, 8×8 compression blockiness, "
            "brightness, contrast, and face crop coverage. Low quality reduces prediction "
            "reliability rather than being treated as proof of manipulation."
        )
    with st.container(border=True, height="stretch"):
        st.markdown("#### :material/visibility: Grad-CAM explainability")
        st.markdown(
            "Generates gradient-weighted activation overlays from XceptionNet's `conv4` "
            "layer for images and representative video frames, highlighting model focus "
            "with explicit forensic interpretation caveats."
        )

with col2:
    with st.container(border=True, height="stretch"):
        st.markdown("#### :material/video_library: Video-level evidence aggregation")
        st.markdown(
            "Extracts frames at configurable intervals, filters invalid detections, compares "
            "mean, median, and quality-weighted trimmed robust aggregation, and quantifies "
            "frame-to-frame disagreement."
        )
    with st.container(border=True, height="stretch"):
        st.markdown("#### :material/verified_user: Reliability & uncertainty gating")
        st.markdown(
            "Separates raw probabilities, temperature-scaled calibrated probabilities, and "
            "final three-way decisions (`REAL`, `FAKE`, `UNCERTAIN`). Evaluates ECE, Brier "
            "score, and selective risk-versus-coverage curves."
        )

st.subheader("Important system limitations")
st.info(
    "- **No universal detector:** Trained detectors may fail on unseen manipulation generators, "
    "heavy social-media recompression, extreme poses, or occlusions.\n"
    "- **Grad-CAM is not proof:** Heatmaps visualize model activation sensitivity, not verified forged pixels.\n"
    "- **Quality ≠ forgery:** Blur, low light, or compression lowers reliability and may trigger `UNCERTAIN`.\n"
    "- **Educational reference system:** Predictions are probabilistic and should never be used as sole evidence in high-stakes decisions.",
    title="Scope and limitations",
    icon=":material/policy:",
)

st.subheader("Quick navigation")
nav_cols = st.columns(4)
with nav_cols[0]:
    st.page_link("app_pages/image_detection.py", label="Analyze image", icon=":material/image_search:", width="stretch")
with nav_cols[1]:
    st.page_link("app_pages/video_detection.py", label="Analyze video", icon=":material/videocam:", width="stretch")
with nav_cols[2]:
    st.page_link("app_pages/evaluation_dashboard.py", label="View evaluation", icon=":material/monitoring:", width="stretch")
with nav_cols[3]:
    st.page_link("app_pages/model_info.py", label="Model status", icon=":material/neurology:", width="stretch")
