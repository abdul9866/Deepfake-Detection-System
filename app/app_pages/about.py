"""About page: research motivation, baseline vs proposed contributions, stack, disclaimer."""

from __future__ import annotations

import streamlit as st

st.caption("Research background, architectural design, proposed contributions, and academic disclaimer.")

st.subheader("Research motivation")
st.markdown(
    "Modern facial manipulation methods—including identity swaps (`DeepFakes`, `FaceSwap`) "
    "and facial reenactment (`Face2Face`, `NeuralTextures`)—pose growing risks for media "
    "authenticity. Standard binary classifiers often emit overconfident `REAL`/`FAKE` labels "
    "even when face crops are blurry, heavily compressed, or inconsistent across video frames."
)

st.subheader("Baseline vs. proposed contributions")
st.markdown(
    "| Layer | Source |\n"
    "|---|---|\n"
    "| FaceForensics++ dataset taxonomy (`DeepFakes`, `Face2Face`, `FaceSwap`, `NeuralTextures`, `c0/c23/c40`) | Base paper (Rössler et al., ICCV 2019) |\n"
    "| Domain-specific conservative face crop (`scale = 1.3×`) | Base paper (Sec. 4.2) |\n"
    "| XceptionNet binary image classifier with two-stage fine-tuning | Base paper (Sec. 4.2.2) |\n"
    "| Quality-aware reliability assessment & controlled degradation evaluation | Proposed contribution 1 (hypothesis) |\n"
    "| Video-level evidence aggregation (`mean`/`median`/`robust`) & disagreement analysis | Proposed contribution 2 (hypothesis) |\n"
    "| Grad-CAM visual activation overlays for images & representative video frames | Proposed contribution 3 (hypothesis) |\n"
    "| Calibration (temperature scaling, ECE, Brier), selective prediction & `UNCERTAIN` gating | Proposed contribution 4 (hypothesis) |"
)

st.subheader("Technical stack")
st.markdown(
    "- **Deep learning:** PyTorch, Torchvision, XceptionNet (`conv4` Grad-CAM target)\n"
    "- **Computer vision:** OpenCV, Pillow\n"
    "- **Scientific / ML:** NumPy, Pandas, SciPy, Scikit-learn, Matplotlib, Seaborn\n"
    "- **Web interface:** Streamlit\n"
    "- **Testing & tooling:** Pytest, PyYAML, python-dotenv, Jupyter Notebooks"
)

st.subheader("Academic disclaimer")
st.info(
    "This project is an educational reference implementation. Proposed contributions are "
    "investigated as research hypotheses and are not claimed to be globally novel without "
    "a comprehensive literature review. Users must comply with dataset access licenses "
    "(FaceForensics++, Celeb-DF, DFDC) and disclose external code usage according to "
    "their institution's academic integrity policies.",
    title="Academic use and disclosure",
    icon=":material/school:",
)
