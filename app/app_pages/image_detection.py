"""Image detection page: upload, face crop, quality metrics, prediction, Grad-CAM."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from ui_helpers import (
    get_pipeline,
    render_decision_badge,
    render_model_readiness_banner,
)

st.caption("Upload a facial image to run preprocessing, quality assessment, reliability-aware detection, and Grad-CAM.")

pipeline = get_pipeline()
model_status = pipeline.get_model_status()
render_model_readiness_banner(model_status)

col_up, col_opt = st.columns([3, 1], vertical_alignment="bottom")
with col_up:
    uploaded = st.file_uploader(
        "Upload facial image (JPG, PNG, BMP, WEBP)",
        type=["jpg", "jpeg", "png", "bmp", "webp"],
        key="img_uploader",
    )
with col_opt:
    run_gradcam = st.toggle("Generate Grad-CAM", value=True, key="img_gradcam_toggle")

if uploaded is not None:
    if st.button("Run image analysis", type="primary", icon=":material/search:", key="img_run_btn"):
        with st.spinner("Validating image, detecting face, assessing quality, and running model..."):
            result = pipeline.analyze_image(
                uploaded.getvalue(),
                filename=uploaded.name,
                generate_gradcam=run_gradcam,
            )
            st.session_state["last_image_result"] = result

result = st.session_state.get("last_image_result")
if result is not None and uploaded is not None:
    if result.status == "ERROR":
        st.error(result.message, title="Input validation failed")
    else:
        if result.status == "NO_FACE":
            st.warning(result.message, title="No face detected")
        elif result.status == "MODEL_MISSING":
            st.warning(
                result.message + " Face detection and quality assessment results are shown below.",
                title="Model checkpoint required for classification",
            )

        # Visual row
        st.subheader("Visual inspection")
        v1, v2, v3 = st.columns(3)
        with v1:
            if result.annotated_rgb is not None:
                st.image(
                    result.annotated_rgb,
                    caption="Uploaded image with face detection overlay",
                    alt="Uploaded facial image annotated with detected face and 1.3x crop boxes",
                    width="stretch",
                )
        with v2:
            if result.face_result is not None and result.face_result.crop_rgb is not None:
                st.image(
                    result.face_result.crop_rgb,
                    caption=f"Detected face crop ({result.face_result.crop_rgb.shape[1]}×{result.face_result.crop_rgb.shape[0]} px)",
                    alt="Enlarged conservative face crop fed to XceptionNet",
                    width="stretch",
                )
            else:
                st.info("No face crop available.", icon=":material/face_retouching_off:")
        with v3:
            if result.gradcam is not None and result.gradcam.success and result.gradcam.overlay_rgb is not None:
                st.image(
                    result.gradcam.overlay_rgb,
                    caption=f"Grad-CAM overlay (target: {result.gradcam.target_class_name})",
                    alt="Grad-CAM activation heatmap overlaid on detected face crop",
                    width="stretch",
                )
            elif result.gradcam is not None and not result.gradcam.success:
                st.warning(result.gradcam.message, title="Grad-CAM unavailable")
            else:
                st.info("Grad-CAM will appear here once a trained checkpoint is loaded.", icon=":material/blur_on:")

        # Prediction & Reliability summary
        if result.decision is not None:
            d = result.decision
            st.subheader("Prediction and reliability")
            st.markdown(f"**Final decision:** {render_decision_badge(d.final_label)}  ·  **Reliability status:** `{d.reliability_status}`")
            st.write(d.explanation)

            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Raw P(FAKE)", f"{d.raw_prob_fake:.3f}")
            m2.metric("Raw P(REAL)", f"{d.raw_prob_real:.3f}")
            cal_label = "Calibrated P(FAKE)" if d.is_calibrated else "Uncalibrated P(FAKE)"
            m3.metric(cal_label, f"{d.calibrated_prob_fake:.3f}")
            m4.metric("Confidence", f"{d.decision_confidence:.1%}")

            if d.warnings:
                st.warning("\n".join(f"- {w}" for w in d.warnings), title="Reliability notices")
            if result.gradcam is not None and result.gradcam.success:
                st.caption(result.gradcam.disclaimer)
                if result.gradcam.saved_path:
                    st.caption(f"Saved explanation image: `{result.gradcam.saved_path}`")

        # Quality metrics
        if result.quality is not None:
            q = result.quality
            st.subheader("Image quality assessment")
            st.caption(
                "Quality metrics explain prediction reliability only — low image quality is never "
                "treated as evidence of forgery."
            )
            q1, q2, q3, q4 = st.columns(4)
            q1.metric("Quality score", f"{q.composite_quality_score:.2f}")
            q2.metric("Quality level", q.quality_level)
            q3.metric("Blur (Laplacian var)", f"{q.blur_laplacian_var:.1f}")
            q4.metric("Blockiness proxy", f"{q.compression_blockiness:.1f}")

            q_df = pd.DataFrame(
                [
                    {"Indicator": "Original resolution", "Value": f"{q.image_width}×{q.image_height} px"},
                    {"Indicator": "Face crop resolution", "Value": f"{q.crop_width}×{q.crop_height} px"},
                    {"Indicator": "Brightness (mean luminance)", "Value": f"{q.brightness_mean:.1f} / 255"},
                    {"Indicator": "Contrast (std luminance)", "Value": f"{q.contrast_std:.1f}"},
                    {"Indicator": "Face area coverage", "Value": f"{q.face_area_ratio:.1%}"},
                ]
            )
            st.dataframe(
                q_df,
                hide_index=True,
                alt="Detailed image and face crop quality indicator measurements",
            )
            if q.warnings:
                st.info("\n".join(f"- {w}" for w in q.warnings), title="Quality observations")
