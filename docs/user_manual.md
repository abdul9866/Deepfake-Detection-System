# User Manual

## 1. Configuration Files (`configs/`)

- `default.yaml`: Project metadata, paths, device selection, dataset directory layout, preprocessing (`299×299`, `1.3×` face crop), and upload/video resource limits.
- `training.yaml`: Model architecture (`xception` or `simple_cnn`), two-stage schedule (`freeze_backbone_epochs: 3`, `epochs: 18`), optimizer, scheduler, augmentation, checkpointing, and smoke-test parameters.
- `inference.yaml`: Active checkpoint path, calibration file path, face detection settings, video frame sampling/aggregation defaults, Grad-CAM settings, and quality indicator thresholds.
- `reliability.yaml`: Temperature scaling defaults, decision thresholds (`fake_threshold`, `real_threshold`, `min_confidence`), `is_validated` flag, video disagreement caps, quality gate rules, and selective prediction coverages.

## 2. Dataset Preparation

```powershell
# Auto-detect FaceForensics++ or generic real/fake image folders
python scripts/prepare_dataset.py

# Explicit FaceForensics++ path and compression tier (c0, c23, or c40)
python scripts/prepare_dataset.py --mode ffpp --data-dir "data/raw/FaceForensics++" --compression c23

# Generic image folders (data/raw/images/real & data/raw/images/fake)
python scripts/prepare_dataset.py --mode images
```

Outputs:
- `data/splits/ffpp_splits.csv` — leakage-free grouped splits (`train` / `val` / `test`).
- `reports/metrics/dataset_validation_report.json` — class counts and leakage check status.

## 3. Model Training

```powershell
# Clearly labeled synthetic pipeline smoke test (NO real accuracy claim)
python scripts/train.py --smoke-test

# Full training on prepared dataset manifest
python scripts/train.py --manifest data/splits/ffpp_splits.csv

# Resume interrupted training from last checkpoint
python scripts/train.py --manifest data/splits/ffpp_splits.csv --resume models/checkpoints/xception_ffpp_last.pt
```

## 4. Evaluation & Report Generation

```powershell
# Run Experiments A, B, and D on held-out val/test splits
python scripts/evaluate.py --checkpoint models/checkpoints/xception_ffpp_best.pt --manifest data/splits/ffpp_splits.csv

# Regenerate Markdown summary from existing JSON outputs only
python scripts/evaluate.py --report-only
```

## 5. Streamlit Web Application

```powershell
python scripts/run_app.py
```

Pages:
1. **Home** — Overview, live readiness banner, limitations, quick links.
2. **Image detection** — Upload image, inspect face crop, quality metrics, raw/calibrated probabilities, 3-way verdict, and Grad-CAM overlay.
3. **Video detection** — Upload video, configure frame interval/cap/aggregation (`mean`/`median`/`robust`), inspect per-frame table/chart, disagreement indicators, and representative Grad-CAM frames.
4. **Model information** — Architecture, checkpoint metadata, calibration/threshold validation state, configs, and limitations.
5. **Evaluation dashboard** — Actual saved evaluation results (displays *"Evaluation not yet completed."* when missing).
6. **About** — Research motivation, base paper vs proposed contributions table, stack, and academic disclaimer.
