# Known Limitations

1. **Dataset & Training Dependency:** The repository does not ship restricted datasets or trained weights. Real detection accuracy requires training on legally obtained datasets such as FaceForensics++ with GPU compute.
2. **Generalization Limits:** Models trained on specific manipulation methods (e.g., `DeepFakes`, `Face2Face`, `FaceSwap`, `NeuralTextures`) may show substantial accuracy drops against unseen generative models (diffusion/modern GAN/video synthesis tools) or cross-dataset domain shifts.
3. **Compression & Degradation Sensitivity:** Heavy re-compression (such as H.264 QP=40 / social-media pipelines), motion blur, low lighting, and small face crops remove forensic artifacts and increase uncertainty.
4. **Face Detector Constraints:** The default OpenCV Haar cascade works offline with zero external downloads, but struggles with steep profile views, heavy occlusion, extreme illumination, or stylized faces.
5. **Grad-CAM Caveats:** Grad-CAM highlights regions that strongly affect a target class logit. High activation does **not** prove a pixel region was forged, and low activation does not prove authenticity.
6. **Placeholder Default Thresholds:** Until `scripts/evaluate.py` fits temperature scaling and selects thresholds on a held-out validation split, confidence values are explicitly labeled **uncalibrated** and thresholds are **default placeholders**.
7. **Identity Metadata Limits:** FaceForensics++ grouping uses original video ID (`000` from `000_003.mp4`). If two distinct YouTube videos depict the same person, video-level splitting alone cannot guarantee strict subject-level separation.
8. **Academic Scope:** This is an educational reference implementation. It must not be relied upon as sole evidence in legal, journalistic, or high-stakes forensic decisions.
