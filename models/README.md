# Models Directory

- `checkpoints/`: Stores trained model checkpoints (`*.pt`). Large weights are excluded from Git via `.gitignore`.
- `calibration/`: Stores validation-fitted calibration parameters (`temperature_scaling.json`).

No fabricated or untrained checkpoint is disguised as a trained deepfake detector. If no trained checkpoint is found, the inference pipeline and Streamlit app explicitly report `MODEL NOT TRAINED / CHECKPOINT MISSING` and refuse to fabricate confidence scores.
