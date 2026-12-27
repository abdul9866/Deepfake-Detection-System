# Troubleshooting Guide

| Issue | Likely Cause | Fix |
|---|---|---|
| `python3` opens Microsoft Store on Windows | Windows app execution alias | Use `python` instead of `python3`, or activate `.venv\Scripts\Activate.ps1`. |
| `Model checkpoint missing` banner | No `.pt` file at `models/checkpoints/xception_best.pt` | Train via `scripts/train.py` or update `checkpoint_path` in `configs/inference.yaml` / `.env`. |
| `No face detected` | Profile angle, heavy occlusion, tiny face, dark lighting | Use a clearer, front-facing photo; try lowering `min_face_size` in `configs/inference.yaml`. |
| `Insufficient valid face frames` | Too few frames had detectable faces | Reduce `frame_interval` or increase `max_frames` in Video Detection UI. |
| `Confidence is UNCALIBRATED` | Temperature scaling JSON missing | Run `scripts/evaluate.py` with a non-empty validation split after training. |
| `ModuleNotFoundError: cv2` | `opencv-python` not installed | Run `pip install opencv-python` inside the active virtual environment. |
| `streamlit: command not found` | Scripts folder not on `PATH` | Run `python -m streamlit run app/app.py` or `python scripts/run_app.py`. |
| Slow training on CPU | No CUDA GPU available | Use Google Colab GPU (`docs/installation_guide.md`) or run `--smoke-test` only for pipeline verification. |
| `Unsupported file format` / size error | Upload outside allowed extensions or size limits | Check `configs/default.yaml` → `limits` or convert input to JPG/PNG/MP4. |
| `detector_unavailable` (OpenCV 5.x) | OpenCV 5.x removed bundled Haar cascades | Install `opencv-python>=4.8.0,<5.0.0` for built-in Haar cascades, OR place a YuNet ONNX model at `models/face_detection/face_detection_yunet_2023mar.onnx`. |
