# Changelog

## [1.0.0] - Initial Release
### Added
- Modular package structure (`src/`, `app/`, `scripts/`, `configs/`, `tests/`, `docs/`, `notebooks/`, `support/`).
- FaceForensics++ aligned preprocessing pipeline (`1.3×` conservative face crop, `299×299` normalization) and leakage-free grouped splitting.
- Pure PyTorch `XceptionNet` binary classifier with two-stage fine-tuning (`freeze_backbone` → full fine-tune), early stopping, checkpoint saving/resuming, and optional `LightweightBaselineCNN`.
- Quality-aware assessment module (resolution, Laplacian blur, 8×8 compression blockiness, brightness, contrast, face area ratio) and controlled degradation utilities.
- Video-level evidence aggregation (`mean`, `median`, quality-weighted trimmed `robust`), disagreement analysis, and representative frame selection.
- Grad-CAM visual explanation engine targeting XceptionNet's `conv4` layer with limitation disclaimers.
- Temperature scaling calibration, ECE, Brier score, reliability diagrams, selective prediction risk-vs-coverage evaluation, and 3-way `REAL` / `FAKE` / `UNCERTAIN` reliability engine.
- Six-page Streamlit web dashboard reading strictly real checkpoints and real saved metrics.
- Unit and integration test suite (`pytest` + Streamlit `AppTest`).
- Clean release packaging script (`scripts/package_release.py`) and distribution documentation.
