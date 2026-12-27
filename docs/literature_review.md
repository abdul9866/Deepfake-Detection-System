# Literature Review Notes

## Primary Baseline Reference

- **Rössler et al. (ICCV 2019) — FaceForensics++: Learning to Detect Manipulated Facial Images.**
  Introduces a large-scale benchmark over 1,000 pristine YouTube videos manipulated with four automated methods: `FaceSwap` (graphics-based identity swap), `DeepFakes` (autoencoder-based identity swap with Poisson blending), `Face2Face` (3D expression reenactment), and `NeuralTextures` (neural texture + PatchGAN mouth-region reenactment). Evaluates Raw (`c0`), HQ (`c23`), and LQ (`c40`) H.264 compression levels. Demonstrates that domain-specific face-region cropping (1.3× conservative crop) combined with XceptionNet substantially outperforms full-image classification and human observers, while noting reduced accuracy on `NeuralTextures` and heavy compression.

## Supporting Method References

- **Chollet (CVPR 2017) — Xception: Deep Learning with Depthwise Separable Convolutions.** Backbone architecture replacing standard convolutions with depthwise separable convolutions and residual connections.
- **Selvaraju et al. (ICCV 2017) — Grad-CAM: Visual Explanations from Deep Networks via Gradient-based Localization.** Gradient-weighted class activation mapping used in this project to visualize spatial regions influencing CNN decisions.
- **Guo et al. (ICML 2017) — On Calibration of Modern Neural Networks.** Documents neural network overconfidence and introduces post-hoc Temperature Scaling evaluated via Expected Calibration Error (ECE) and NLL.
- **Optional Cross-Dataset Evaluation Benchmarks (when legally accessed):**
  - *Celeb-DF* (Li et al., CVPR 2020)
  - *DFDC* (Dolhansky et al., 2020)

> **Note on Novelty Claims:** The four integrated components implemented in this project (quality-aware reliability, video aggregation, Grad-CAM explanations, and uncertainty abstention) are established research directions combined here into a unified educational framework. No claim is made that any individual component is globally first-of-its-kind.
