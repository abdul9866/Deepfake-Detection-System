# Experiment Protocol

All experiments record `dataset_name`, `dataset_split`, `model_version`, `seed`, `config`, `date`, and actual computed metrics under `reports/metrics/` and `reports/figures/`. Pending experiments must never be populated with estimated or fabricated numbers.

## Experiment A — Baseline Detection
- **Objective:** Evaluate the trained XceptionNet binary classifier on a held-out test set.
- **Data Rule:** Split strictly at the video/source ID level; never evaluate on training data.
- **Metrics:** Accuracy, Precision, Recall, F1-score, ROC-AUC, Confusion Matrix, ROC Curve.

## Experiment B — Quality Robustness
- **Objective:** Measure how image quality degradation affects the **same** trained model.
- **Conditions:** `original`, `resized` (50% down/up), `compressed` (JPEG Q=30), `blurred` (Gaussian 7×7, σ=2.0).
- **Metrics:** Per-condition Accuracy, F1-score, ROC-AUC, plus relative drop vs `original`.

## Experiment C — Video-Level Aggregation
- **Objective:** Compare video-level evidence aggregation strategies against ground-truth video labels.
- **Methods:** `mean`, `median`, `robust` (quality-weighted trimmed mean).
- **Metrics:** Video-level Accuracy, Precision, Recall, F1-score, ROC-AUC.

## Experiment D — Reliability, Calibration & Selective Prediction
- **Objective:** Evaluate calibration quality and uncertainty-based abstention (`UNCERTAIN`).
- **Protocol:** Fit Temperature Scaling (`T`) and select decision thresholds strictly on the **validation** split; evaluate on the **test** split.
- **Metrics:** ECE, Brier Score, Reliability Diagram, Risk-vs-Coverage curve, AURC.

## Experiment E — Cross-Dataset Generalization (Optional)
- **Objective:** Evaluate a model trained on FaceForensics++ against a legally obtained external benchmark (e.g., Celeb-DF or DFDC).
- **Status:** Marked `PENDING` until external dataset access and compatibility are established. Do not claim cross-dataset generalization without executing this experiment.
