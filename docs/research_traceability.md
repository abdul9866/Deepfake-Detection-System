# Research Traceability Document

This document explicitly separates:
1. Features and methodology derived from the **FaceForensics++** base paper (`Rössler et al., ICCV 2019`).
2. Our **proposed research contributions** (treated as hypotheses to be tested empirically, **not** claimed as globally unique without a full literature review).
3. Additional engineering and implementation decisions.

---

## 1. Derived from Base Paper (FaceForensics++, Rössler et al., ICCV 2019)

| Component | Base Paper Reference | Implemented Location |
|---|---|---|
| Manipulation taxonomy (`DeepFakes`, `Face2Face`, `FaceSwap`, `NeuralTextures`, `Pristine`) | Sec. 3, Fig. 1–2 | `configs/default.yaml`, `src/preprocessing/dataset.py` |
| Compression quality tiers (`c0` raw, `c23` HQ H.264 QP=23, `c40` LQ H.264 QP=40) | Sec. 3 (Postprocessing) | `configs/default.yaml`, `src/preprocessing/dataset.py` |
| Fixed video-level train/val/test split (72% / 14% / 14% ≈ 720 / 140 / 140 of 1,000 videos) | Sec. 4 | `src/preprocessing/dataset.py` (`create_grouped_splits`) |
| Domain-specific conservative face crop (1.3× enlarged bounding region) | Sec. 4.2, Table 1 | `src/preprocessing/face_detection.py` |
| XceptionNet binary image classifier with 2-class FC head | Sec. 4.2.2 | `src/models/xception.py` |
| Two-stage fine-tuning (freeze backbone for 3 epochs, unfreeze & fine-tune for 15 epochs) | Sec. 4.2.2 | `src/models/trainer.py`, `configs/training.yaml` |

**Deliberate departure from base paper benchmark heuristic:** Section 5 of FaceForensics++ predicts *fake* by default when face tracking fails on their hidden benchmark. In our reliability-aware system, a missing or failed face detection emits `NO_FACE` / `INSUFFICIENT_FACES` (never a fabricated `FAKE` verdict).

**Reported base paper numbers (for literature reference ONLY — NOT our experimental results):**
From FaceForensics++ Table 1 (XceptionNet binary accuracy, all 4 manipulations combined):
- Full-image XceptionNet: Raw `82.01%`, HQ `74.78%`, LQ `70.52%`
- Face-cropped XceptionNet: Raw `99.26%`, HQ `95.73%`, LQ `81.00%`

---

## 2. Proposed Research Contributions (Hypotheses)

| Proposed Contribution | Motivation | Implementation Module | Experiment | Evaluation Metrics | Expected Outcome (Hypothesis) |
|---|---|---|---|---|---|
| **C1. Quality-Aware Deepfake Detection** | Social media resizing, blur, and H.264/JPEG compression degrade detector reliability (FF++ Fig. 4, Table 1). Users need measurable quality context without equating low quality to forgery. | `src/preprocessing/quality.py`, `src/preprocessing/image_io.py` | Experiment B (Quality Robustness) | Accuracy, Precision, Recall, F1, ROC-AUC across `original`, `resized`, `compressed`, `blurred` | Quantifies performance drop under degradation; quality gate reduces confident errors on severely degraded crops by abstaining (`UNCERTAIN`). |
| **C2. Video-Level Evidence Aggregation** | Single-frame classification is brittle against transient blur, occlusion, or tracking glitches. Aggregating multiple sampled frames provides richer video-level evidence. | `src/video/aggregator.py`, `src/pipeline.py` | Experiment C (Video-Level Aggregation) | Video-level Accuracy, F1, ROC-AUC comparing `mean`, `median`, `robust` + disagreement (`std`, `IQR`, `flip_rate`) | Robust (quality-weighted trimmed mean) and median aggregation are expected to be less sensitive to isolated outlier frames than raw arithmetic mean. |
| **C3. Explainable Deepfake Detection** | Black-box probabilities reduce academic and human interpretability. Grad-CAM reveals spatial activation regions for model auditing. | `src/explainability/gradcam.py` | Qualitative & Representative Frame Inspection | Successful overlay generation, target layer fidelity (`conv4`), representative frame diversity | Provides interpretable activation overlays for inspection; explicitly documented as model-focus explanations rather than proof of forgery. |
| **C4. Reliability-Aware Prediction & Uncertainty** | Overconfident misclassifications on borderline, low-quality, or inconsistent videos are dangerous. Separating raw vs. calibrated confidence enables principled abstention. | `src/reliability/calibration.py`, `src/reliability/engine.py` | Experiment D (Reliability & Selective Prediction) | NLL, ECE, Brier Score, Reliability Diagram, Selective Risk vs. Coverage, AURC | Post-hoc temperature scaling reduces miscalibration (ECE/NLL), and selective abstention (`UNCERTAIN`) lowers error rate on accepted predictions at reduced coverage. |

---

## 3. Additional Engineering / Implementation Decisions

| Decision | Rationale | Location |
|---|---|---|
| OpenCV Haar Cascade offline face detector (with extensible backend interface) | Zero external weight downloads required; works reliably offline on Windows CPU environments while documenting profile/occlusion limitations. | `src/preprocessing/face_detection.py` |
| Pure PyTorch XceptionNet (`conv4` Grad-CAM hook) + optional `timm` pretrained hook | Guarantees exact architecture honesty (`XceptionNet` is never silently substituted). Respects `ALLOW_PRETRAINED_DOWNLOAD` env flag and license checks. | `src/models/xception.py`, `src/models/factory.py` |
| Optional `LightweightBaselineCNN` registry | Enables future comparison against a fast lightweight baseline without altering XceptionNet code. | `src/models/baseline.py` |
| Strict `MODEL_MISSING` / `SMOKE_TEST` labeling | Prevents fabricated confidence scores or confusion between pipeline smoke tests and real forensic training. | `src/models/inference.py`, `app/ui_helpers.py` |
| Resource-bounded video frame extraction | Enforces `max_video_mb`, `max_video_duration_sec`, and `max_frames` to prevent DoS/OOM on long uploads. | `src/preprocessing/video_io.py`, `configs/default.yaml` |
| Clean GitHub & ZIP distribution packaging | Excludes restricted datasets, secrets, caches, and temp files while including docs, checklists, and tests. | `scripts/package_release.py`, `support/` |
