# Data Directory

This repository does **not** bundle restricted datasets such as FaceForensics++, Celeb-DF, or DFDC.

## Expected Directory Layout (FaceForensics++)

Place legally obtained data under `data/raw/FaceForensics++/`:

```text
data/raw/FaceForensics++/
├── original_sequences/
│   └── youtube/
│       ├── c0/videos/    # Raw (optional)
│       ├── c23/videos/   # HQ H.264 QP=23 (default)
│       └── c40/videos/   # LQ H.264 QP=40 (optional)
└── manipulated_sequences/
    ├── Deepfakes/
    │   └── c23/videos/
    ├── Face2Face/
    │   └── c23/videos/
    ├── FaceSwap/
    │   └── c23/videos/
    └── NeuralTextures/
        └── c23/videos/
```

## Generic Image Folder Layout (Fallback / Custom Dataset)

If you use pre-extracted images or a custom permitted dataset, place them under:

```text
data/raw/images/
├── real/
└── fake/
```

## Data Rules

1. Never commit datasets to Git (already ignored in `.gitignore`).
2. Follow the official license and access terms of FaceForensics++, Celeb-DF, or DFDC.
3. Always split at the **video or identity level** (`scripts/prepare_dataset.py`) to avoid frame leakage between train, validation, and test sets.
4. For pipeline verification without a dataset, use `scripts/train.py --smoke-test`, which generates clearly labeled synthetic tensors in memory.
