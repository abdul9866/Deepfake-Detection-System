# Project Overview

**Title:** An Explainable and Reliability-Aware Deepfake Detection System for Facial Images and Videos  
**Subtitle:** A Quality-Aware Deepfake Detection Framework with Video-Level Evidence Aggregation, Explainability, and Uncertainty-Based Predictions.

## Objectives

1. Provide a reproducible, end-to-end machine learning pipeline (data validation → splitting → training → calibration → evaluation → interactive deployment).
2. Accept both facial images and videos containing human faces using a single shared **XceptionNet** image classifier.
3. Produce **three-way predictions** (`REAL`, `FAKE`, `UNCERTAIN`) rather than forcing overconfident binary verdicts when quality is poor or frames disagree.
4. Provide measurable quality indicators, Grad-CAM visual explanations, frame-level video evidence logs, and evaluation reports driven strictly by actual runs.
5. Prepare a clean, auditable repository suitable for academic evaluation and versioned GitHub/ZIP distribution.
