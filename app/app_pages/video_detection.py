"""Video detection page: upload, sampling config, frame predictions, aggregation, Grad-CAM."""

from __future__ import annotations

import tempfile
from pathlib import Path

import pandas as pd
import streamlit as st

from ui_helpers import (
    get_pipeline,
    render_decision_badge,
    render_model_readiness_banner,
)

st.caption(
    "Upload a video containing a human face to extract frames, aggregate frame-level "
    "evidence, quantify disagreement, and inspect representative Grad-CAM explanations."
)

pipeline = get_pipeline()
render_model_readiness_banner(pipeline.get_model_status())

uploaded = st.file_uploader(
    "Upload video (MP4, AVI, MOV, MKV, WEBM)",
    type=["mp4", "avi", "mov", "mkv", "webm"],
    key="vid_uploader",
)

c1, c2 = st.columns(2)
with c1:
    frame_interval = st.number_input("Frame interval (every Nth frame)", min_value=1, max_value=60, value=10, step=1)
with c2:
    max_frames = st.number_input("Max frames to analyze", min_value=3, max_value=100, value=24, step=1)

c3, c4 = st.columns([2, 1], vertical_alignment="bottom")
with c3:
    agg_method = st.segmented_control(
        "Aggregation method",
        options=["mean", "median", "robust"],
        default="robust",
        key="vid_agg_method",
    )
with c4:
    gen_gradcam = st.toggle("Representative Grad-CAM", value=True, key="vid_gradcam_toggle")

if uploaded is not None:
    st.video(uploaded)
    if st.button("Analyze video", type="primary", icon=":material/play_arrow:", key="vid_run_btn"):
        suffix = Path(uploaded.name).suffix or ".mp4"
        with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
            tmp.write(uploaded.getvalue())
            tmp_path = Path(tmp.name)

        progress_bar = st.progress(0.0, text="Preparing video analysis...")

        def _update_prog(frac: float, text: str) -> None:
            progress_bar.progress(min(1.0, max(0.0, frac)), text=text)

        try:
            vres = pipeline.analyze_video(
                tmp_path,
                frame_interval=int(frame_interval),
                max_frames=int(max_frames),
                aggregation_method=agg_method or "robust",
                generate_gradcam=gen_gradcam,
                progress_callback=_update_prog,
            )
            st.session_state["last_video_result"] = vres
        finally:
            progress_bar.empty()
            try:
                tmp_path.unlink(missing_ok=True)
            except OSError:
                pass

vres = st.session_state.get("last_video_result")
if vres is not None and uploaded is not None:
    if vres.status == "ERROR":
        st.error(vres.message, title="Video validation failed")
    else:
        if vres.status == "MODEL_MISSING":
            st.warning(vres.message, title="Model checkpoint required for classification")
        elif vres.status == "INSUFFICIENT_FACES":
            st.warning(vres.message, title="Insufficient valid face frames")

        if vres.video_metadata is not None:
            vm = vres.video_metadata
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Resolution", f"{vm.width}×{vm.height}")
            m2.metric("FPS", f"{vm.fps:.1f}")
            m3.metric("Duration", f"{vm.duration_sec:.1f} s")
            m4.metric("Frames extracted", str(len(vres.frame_evidence)))

        if vres.decision is not None and vres.aggregation is not None:
            d = vres.decision
            agg = vres.aggregation
            st.subheader("Video-level prediction and disagreement")
            st.markdown(
                f"**Final decision:** {render_decision_badge(d.final_label)}  ·  "
                f"**Reliability:** `{d.reliability_status}`  ·  "
                f"**Valid face frames:** `{agg.n_valid_face_frames} / {agg.n_frames_analyzed}`"
            )
            st.write(d.explanation)

            a1, a2, a3, a4 = st.columns(4)
            a1.metric("Mean P(FAKE)", f"{agg.mean_prob_fake:.3f}")
            a2.metric("Median P(FAKE)", f"{agg.median_prob_fake:.3f}")
            a3.metric("Robust P(FAKE)", f"{agg.robust_prob_fake:.3f}")
            if agg.disagreement is not None:
                a4.metric("Frame std (disagreement)", f"{agg.disagreement.std_prob_fake:.3f}")

            if agg.disagreement is not None:
                dis = agg.disagreement
                st.caption(
                    f"Majority vote: **{dis.majority_label}** | Flip rate: **{dis.flip_rate:.1%}** | "
                    f"IQR: **{dis.iqr_prob_fake:.3f}** | Range: **{dis.range_prob_fake:.3f}** | "
                    f"Mean binary entropy: **{dis.entropy_mean:.3f}**"
                )
            if d.warnings:
                st.warning("\n".join(f"- {w}" for w in d.warnings), title="Reliability notices")

        # Frame-level evidence table and chart
        if vres.frame_evidence:
            st.subheader("Frame-level predictions")
            rows = [fe.to_dict() for fe in vres.frame_evidence]
            df = pd.DataFrame(rows)
            valid_df = df[df["prediction_status"] == "OK"].copy()
            if not valid_df.empty:
                st.line_chart(
                    valid_df.set_index("frame_index")[["raw_prob_fake", "cal_prob_fake", "quality_score"]],
                    alt="Frame-level raw fake probability, calibrated fake probability, and quality score across analyzed frames",
                )
            st.dataframe(
                df[
                    [
                        "frame_index",
                        "timestamp_sec",
                        "face_detected",
                        "raw_prob_fake",
                        "cal_prob_fake",
                        "quality_score",
                        "quality_level",
                        "prediction_status",
                    ]
                ],
                hide_index=True,
                alt="Per-frame detection, probability, and quality assessment log",
            )

        # Representative Grad-CAM frames
        if vres.representative_frames:
            st.subheader("Representative frame explanations")
            st.caption(vres.disclaimer)
            rep_cols = st.columns(min(4, len(vres.representative_frames)))
            for col, rf in zip(rep_cols, vres.representative_frames):
                with col:
                    img = rf.gradcam.overlay_rgb if (rf.gradcam and rf.gradcam.success and rf.gradcam.overlay_rgb is not None) else rf.crop_rgb
                    st.image(
                        img,
                        caption=f"Frame {rf.frame_index} ({rf.timestamp_sec:.1f}s) · P(FAKE)={rf.prob_fake:.2f} · Q={rf.quality_score:.2f}",
                        alt=f"Representative frame {rf.frame_index} Grad-CAM overlay",
                        width="stretch",
                    )
