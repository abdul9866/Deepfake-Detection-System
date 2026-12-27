# An Explainable and Reliability-Aware Deepfake Detection System for Facial Images and Videos

**Subtitle:** A Quality-Aware Deepfake Detection Framework with Video-Level Evidence Aggregation, Explainability, and Uncertainty-Based Predictions.

---

## Project Overview

This repository provides a complete, modular, reproducible final-year academic reference implementation for detecting facial manipulations in **images** and **videos**. Built around a **FaceForensics++** (`Rössler et al., ICCV 2019`) XceptionNet baseline, the system integrates four research hypotheses designed to make deepfake predictions more transparent and reliable:

1. **Quality-Aware Assessment** (resolution, blur variance, compression blockiness, brightness, contrast, face crop coverage) used strictly as a reliability signal—never as standalone proof of forgery.
2. **Video-Level Evidence Aggregation** comparing `mean`, `median`, and quality-weighted trimmed `robust` aggregation with frame disagreement analysis.
3. **Grad-CAM Explainability** targeting XceptionNet's `conv4` layer for images and representative video frames (with explicit caveats that heatmaps show model activation sensitivity, not proof of forgery).
4. **Reliability-Aware Prediction (`REAL` / `FAKE` / `UNCERTAIN`)** separating raw probabilities, temperature-scaled calibrated probabilities, and validation-derived abstention policies, with ECE, Brier score, and selective risk-versus-coverage evaluation.

> **Important Honesty Notice:** No restricted dataset (`FaceForensics++`, `Celeb-DF`, `DFDC`) and no pre-trained forensic checkpoint are bundled. Do not fabricate experimental results or claim the model detects all deepfakes.

---

## Architecture

### Image Pipeline
`Image Upload → Input Validation → Face Detection (1.3× conservative crop) → XceptionNet Classifier → Image Quality Assessment → Temperature Calibration → Reliability Assessment → REAL / FAKE / UNCERTAIN + Grad-CAM Explanation`

### Video Pipeline
`Video Upload → Video Validation → Configurable Frame Extraction → Face Detection & Crop → Shared XceptionNet Classifier → Frame-Level Predictions → Evidence Aggregation (mean / median / robust) → Disagreement Analysis → Reliability Assessment → REAL / FAKE / UNCERTAIN + Representative Grad-CAM Frames`

See [docs/architecture.md](docs/architecture.md) and [docs/research_traceability.md](docs/research_traceability.md) for full details separating the FaceForensics++ base paper from proposed contributions.

---

## Project Structure

```text
Deepfake-Detection-System/
├── README.md
├── LICENSE
├── requirements.txt
├── pyproject.toml
├── .gitignore
├── .env.example
├── .streamlit/config.toml
├── configs/
│   ├── default.yaml
│   ├── training.yaml
│   ├── inference.yaml
│   └── reliability.yaml
├── data/README.md
├── models/
│   ├── README.md
│   └── checkpoints/README.md
├── src/
│   ├── pipeline.py
│   ├── preprocessing/
│   ├── models/
│   ├── explainability/
│   ├── reliability/
│   ├── video/
│   ├── evaluation/
│   └── utils/
├── app/
│   ├── app.py
│   ├── ui_helpers.py
│   └── app_pages/
├── notebooks/
│   ├── environment_setup.ipynb
│   ├── dataset_preparation.ipynb
│   └── model_training.ipynb
├── scripts/
│   ├── prepare_dataset.py
│   ├── train.py
│   ├── evaluate.py
│   ├── run_app.py
│   └── package_release.py
├── tests/
├── reports/README.md
├── docs/
└── support/
```

---

## Quick Start (Windows)

```powershell
# 1. Create and activate virtual environment
python -m venv .venv
.venv\Scripts\Activate.ps1

# 2. Install dependencies
python -m pip install --upgrade pip
pip install -r requirements.txt

# 3. Run automated tests
python -m pytest -v

# 4. Prepare dataset manifest (after placing legally obtained data in data/raw/)
python scripts/prepare_dataset.py

# 5. Train XceptionNet (or run labeled synthetic smoke test)
python scripts/train.py --smoke-test
# python scripts/train.py --manifest data/splits/ffpp_splits.csv

# 6. Evaluate trained checkpoint (Experiments A, B, D)
python scripts/evaluate.py --checkpoint models/checkpoints/xception_ffpp_best.pt

# 7. Launch Streamlit web application
python scripts/run_app.py
```

For Google Colab GPU training instructions, see [docs/installation_guide.md](docs/installation_guide.md).

---

## Documentation Index

- [docs/research_traceability.md](docs/research_traceability.md) — Base paper vs proposed contributions matrix
- [docs/project_overview.md](docs/project_overview.md) — Objectives and scope
- [docs/literature_review.md](docs/literature_review.md) — Baseline and related research notes
- [docs/proposed_methodology.md](docs/proposed_methodology.md) — Detailed method descriptions
- [docs/architecture.md](docs/architecture.md) — Modular software architecture
- [docs/installation_guide.md](docs/installation_guide.md) — Windows & Google Colab setup
- [docs/user_manual.md](docs/user_manual.md) — CLI and Streamlit usage guide
- [docs/experiment_protocol.md](docs/experiment_protocol.md) — Experiments A–E protocol
- [docs/limitations.md](docs/limitations.md) — Known technical and research limitations
- [docs/troubleshooting.md](docs/troubleshooting.md) — Common errors and fixes
- [support/support_policy.md](support/support_policy.md) — Educational support scope
- [support/customer_delivery_checklist.md](support/customer_delivery_checklist.md) — GitHub & ZIP distribution checklist

---

## Citation & Acknowledgements

Baseline dataset and methodology reference:
> Andreas Rössler, Davide Cozzolino, Luisa Verdoliva, Christian Riess, Justus Thies, and Matthias Nießner. *FaceForensics++: Learning to Detect Manipulated Facial Images.* ICCV 2019.

Architecture reference:
> François Chollet. *Xception: Deep Learning with Depthwise Separable Convolutions.* CVPR 2017.

Calibration reference:
> Chuan Guo, Geoff Pleiss, Yu Sun, and Kilian Q. Weinberger. *On Calibration of Modern Neural Networks.* ICML 2017.
