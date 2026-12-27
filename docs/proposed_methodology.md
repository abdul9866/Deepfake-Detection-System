# Proposed Methodology

## 1. Face Extraction & Preprocessing
Following FaceForensics++ Sec. 4.2, each image or video frame passes through face detection followed by a conservative square crop enlarged by `scale_factor = 1.3` around the face center, clamped to image boundaries, and resized to `299 × 299` RGB normalized to `[-1, 1]`.

## 2. XceptionNet Classifier & Two-Stage Training
The primary detector is a PyTorch `XceptionNet` binary classifier (`0 = REAL`, `1 = FAKE`). Training follows a two-stage schedule (`configs/training.yaml`):
- **Stage 1 (`freeze_backbone_epochs = 3`):** Freeze convolutional backbone and optimize the newly attached binary `fc` head.
- **Stage 2 (remaining epochs):** Unfreeze all parameters and fine-tune end-to-end with a lower learning rate, cosine/plateau/step scheduling, class weighting, optional mixed precision on CUDA, gradient clipping, and early stopping.

## 3. Quality-Aware Assessment (Hypothesis C1)
Computes interpretable image/face quality metrics: resolution, Laplacian blur variance, 8×8 compression blockiness proxy, mean brightness, luminance std contrast, and face area ratio. These combine into a bounded `[0, 1]` reliability indicator (`HIGH`, `MODERATE`, `LOW`, `VERY_LOW`). Low quality never directly triggers `FAKE`; it raises required confidence or abstains (`UNCERTAIN`).

## 4. Video-Level Evidence Aggregation (Hypothesis C2)
Videos are sampled every `frame_interval` frames up to `max_frames`. For valid face crops, frame probabilities are aggregated and compared across:
- **Mean:** Arithmetic average of `P(FAKE)`.
- **Median:** Middle value resisting isolated outliers.
- **Robust (default):** Quality-weighted trimmed mean — sorts frame probabilities, trims `trim_ratio` (default `0.15`) from each tail when sample size permits, and weights remaining frames by `max(quality_score, 0.1) ** power`.

Disagreement is quantified via standard deviation, interquartile range (IQR), range, majority vote flip rate, and mean binary entropy. If fewer than `min_valid_face_frames` are detected, the video is refused with `INSUFFICIENT_FACES`.

## 5. Grad-CAM Explainability (Hypothesis C3)
Forward/backward hooks attach to XceptionNet's `conv4` layer, compute global-average-pooled gradient weights, combine them with feature activations, apply ReLU, normalize to `[0, 1]`, resize to the face crop, and overlay a colormap heatmap.

## 6. Calibration & Reliability-Aware Gating (Hypothesis C4)
- **Raw probability:** Softmax output of logits at `T = 1.0`.
- **Calibrated probability:** Temperature-scaled softmax fitted via bounded NLL minimization on the held-out validation split (`models/calibration/temperature_scaling.json`).
- **Final decision:** Thresholds loaded from `configs/reliability.yaml` combine calibrated probability bands, minimum confidence, quality score gates, and video disagreement bounds to output `REAL`, `FAKE`, or `UNCERTAIN`.
