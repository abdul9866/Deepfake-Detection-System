# Reports Directory

Generated evaluation artifacts are saved here by `scripts/evaluate.py` and `src/evaluation/`:
- `metrics/`: CSV and JSON experiment metrics.
- `figures/`: Confusion matrices, ROC curves, calibration diagrams, quality robustness charts, video aggregation comparisons, selective prediction plots.
- `explanations/`: Saved Grad-CAM overlay images.
- `runs/`: Timestamped run metadata (dataset, split, seed, config, date).

The Streamlit Evaluation Dashboard reads **only** real files generated here. When no evaluation files exist, it displays *"Evaluation not yet completed."*
