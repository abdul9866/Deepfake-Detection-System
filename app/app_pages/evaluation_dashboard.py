"""Evaluation dashboard: displays ONLY real metrics and plots from reports/."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from ui_helpers import get_project_paths, load_json_if_exists

st.caption("All metrics and figures below are loaded strictly from actual evaluation runs under `reports/`.")

paths = get_project_paths()
metrics_dir = paths["metrics"]
figures_dir = paths["figures"]

exp_a = load_json_if_exists(metrics_dir / "experiment_a_baseline.json")
exp_b = load_json_if_exists(metrics_dir / "experiment_b_quality_robustness.json")
exp_c = load_json_if_exists(metrics_dir / "experiment_c_video_aggregation.json")
exp_d = load_json_if_exists(metrics_dir / "experiment_d_reliability.json")

if not any([exp_a, exp_b, exp_c, exp_d]):
    st.info(
        "Evaluation not yet completed. Train a model on a legally obtained dataset and run "
        "`python scripts/evaluate.py` to populate real metrics, confusion matrix, ROC curve, "
        "calibration diagram, quality robustness comparison, and selective prediction curves.",
        title="Evaluation not yet completed",
        icon=":material/hourglass_empty:",
    )

# Experiment A
st.subheader("Experiment A — Baseline detection")
if exp_a and "metrics" in exp_a:
    m = exp_a["metrics"]
    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric("Accuracy", f"{m.get('accuracy', 0):.4f}")
    k2.metric("Precision", f"{m.get('precision', 0):.4f}")
    k3.metric("Recall", f"{m.get('recall', 0):.4f}")
    k4.metric("F1-score", f"{m.get('f1', 0):.4f}")
    k5.metric("ROC-AUC", f"{m.get('roc_auc', 0):.4f}" if m.get("roc_auc", -1) >= 0 else "N/A")
    st.caption(
        f"Dataset: `{exp_a.get('dataset_name')}` | Split: `{exp_a.get('dataset_split')}` | "
        f"Seed: `{exp_a.get('seed')}` | Samples: `{exp_a.get('n_samples')}`"
    )
    f1, f2 = st.columns(2)
    cm_p = figures_dir / "confusion_matrix.png"
    roc_p = figures_dir / "roc_curve.png"
    if cm_p.exists():
        f1.image(str(cm_p), caption="Confusion matrix", alt="Confusion matrix from baseline test evaluation", width="stretch")
    if roc_p.exists():
        f2.image(str(roc_p), caption="ROC curve", alt="ROC curve from baseline test evaluation", width="stretch")
else:
    st.caption("Status: **Pending** — not yet executed on held-out test data.")

# Experiment B
st.subheader("Experiment B — Quality robustness")
if exp_b and exp_b.get("conditions"):
    st.dataframe(pd.DataFrame(exp_b["conditions"]), hide_index=True, alt="Quality robustness metrics across controlled degradations")
    qp = figures_dir / "quality_robustness.png"
    if qp.exists():
        st.image(str(qp), caption="Quality robustness comparison", alt="Bar chart comparing detection performance under original, resized, compressed, and blurred images", width="stretch")
else:
    st.caption("Status: **Pending** — controlled degradation evaluation not yet run.")

# Experiment C
st.subheader("Experiment C — Video-level aggregation")
if exp_c and exp_c.get("methods"):
    st.dataframe(pd.DataFrame(exp_c["methods"]), hide_index=True, alt="Comparison of mean, median, and robust video-level aggregation methods")
    ap = figures_dir / "video_aggregation.png"
    if ap.exists():
        st.image(str(ap), caption="Video aggregation comparison", alt="Bar chart comparing mean, median, and robust video aggregation methods", width="stretch")
else:
    st.caption("Status: **Pending** — video-level aggregation benchmark not yet run.")

# Experiment D
st.subheader("Experiment D — Reliability, calibration, and selective prediction")
if exp_d:
    bc = exp_d.get("before_calibration", {})
    ac = exp_d.get("after_calibration", {})
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("ECE (raw)", f"{bc.get('ece', 0):.4f}")
    c2.metric("ECE (calibrated)", f"{ac.get('ece', 0):.4f}")
    c3.metric("Brier (raw)", f"{bc.get('brier_score', 0):.4f}")
    c4.metric("Brier (calibrated)", f"{ac.get('brier_score', 0):.4f}")

    p1, p2 = st.columns(2)
    cal_img = figures_dir / "calibration_diagram.png"
    sel_img = figures_dir / "selective_prediction.png"
    if cal_img.exists():
        p1.image(str(cal_img), caption="Reliability diagram", alt="Reliability diagram comparing uncalibrated and temperature-scaled probabilities", width="stretch")
    if sel_img.exists():
        p2.image(str(sel_img), caption="Selective prediction (risk vs. coverage)", alt="Risk versus coverage curve for selective prediction", width="stretch")
else:
    st.caption("Status: **Pending** — calibration and selective prediction evaluation not yet run.")
