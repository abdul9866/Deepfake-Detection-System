"""Model information page: architecture, training status, calibration, and limitations."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from ui_helpers import get_configs, get_pipeline
from src.utils.device import get_hardware_info

st.caption("Architecture details, loaded checkpoint metadata, calibration state, and known limitations.")

pipeline = get_pipeline()
status = pipeline.get_model_status()
cfgs = get_configs()
hw = get_hardware_info()

c1, c2 = st.columns(2)
with c1:
    with st.container(border=True, height="stretch"):
        st.subheader("Primary classifier")
        st.markdown(
            "- **Architecture:** XceptionNet (Chollet, CVPR 2017) with depthwise separable convolutions and residual connections.\n"
            "- **Classification head:** Binary (`0 = REAL`, `1 = FAKE`).\n"
            "- **Input resolution:** `299 × 299` RGB conservative face crop (`scale_factor = 1.3`).\n"
            "- **Grad-CAM target layer:** `conv4` (Exit Flow final separable convolution).\n"
            "- **Baseline reference:** FaceForensics++ (Rössler et al., ICCV 2019).\n"
            "- **Training protocol:** Two-stage transfer learning (freeze backbone → fine-tune full network)."
        )

with c2:
    with st.container(border=True, height="stretch"):
        st.subheader("Runtime checkpoint status")
        meta = status.get("metadata", {})
        info_df = pd.DataFrame(
            [
                {"Property": "Checkpoint loaded", "Value": str(status["is_loaded"])},
                {"Property": "Smoke-test flag", "Value": str(status["is_smoke_test"])},
                {"Property": "Trained on dataset", "Value": str(meta.get("trained_on_dataset", "Not trained / missing"))},
                {"Property": "Saved epoch", "Value": str(meta.get("epoch", "N/A"))},
                {"Property": "Calibration fitted", "Value": f"{status['calibration_fitted']} (T={status['calibration_temperature']})"},
                {"Property": "Thresholds validated", "Value": str(status["thresholds_validated"])},
                {"Property": "Compute device", "Value": hw["selected_device"]},
            ]
        )
        st.dataframe(info_df, hide_index=True, width="stretch", alt="Model checkpoint and hardware status table")

st.caption("Active checkpoint path")
st.code(str(status["checkpoint_path"]), language=None)

st.subheader("Dataset configuration")
ds_cfg = cfgs["default"]["dataset"]
st.json(ds_cfg, expanded=False)

st.subheader("Reliability configuration")
st.json(cfgs["reliability"], expanded=False)

st.subheader("Known limitations")
st.warning(
    "- Performance depends strongly on training data coverage across manipulation methods and compression levels.\n"
    "- FaceForensics++ itself notes lower accuracy on GAN-based NeuralTextures and heavy H.264 compression (`c40`).\n"
    "- Haar cascade face detection is lightweight and offline, but can miss extreme profile faces or occluded faces.\n"
    "- When calibration has not been fitted, probabilities must be treated as uncalibrated model scores.",
    title="Model and pipeline limitations",
)
