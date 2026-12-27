"""Checkpoint-aware inference wrapper that never fabricates predictions."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn

from src.models.factory import build_model
from src.preprocessing.transforms import preprocess_face_crop
from src.utils.device import select_device
from src.utils.paths import resolve_project_path


@dataclass
class ModelPrediction:
    """Raw neural network output prior to calibration and reliability gating."""

    logits: np.ndarray              # shape (2,)
    raw_prob_real: float
    raw_prob_fake: float
    raw_predicted_label: str        # REAL | FAKE
    architecture: str
    checkpoint_path: str
    is_smoke_test: bool


class DeepfakeClassifier:
    """Loads a trained checkpoint and runs honest binary inference on face crops."""

    def __init__(
        self,
        checkpoint_path: str | Path,
        architecture: str = "xception",
        input_size: int = 299,
        num_classes: int = 2,
        device: str = "auto",
    ) -> None:
        self.checkpoint_path = resolve_project_path(checkpoint_path)
        self.architecture = architecture
        self.input_size = int(input_size)
        self.num_classes = int(num_classes)
        self.device = select_device(device)
        self.model: nn.Module | None = None
        self.is_loaded = False
        self.is_smoke_test = False
        self.metadata: dict[str, Any] = {}
        self.load_error: str | None = None

        self._try_load()

    def _try_load(self) -> None:
        if not self.checkpoint_path.exists():
            self.load_error = (
                f"Trained model checkpoint not found at '{self.checkpoint_path}'. "
                "Train the model via scripts/train.py or place a valid .pt checkpoint "
                "in models/checkpoints/."
            )
            self.is_loaded = False
            return

        try:
            ckpt = torch.load(self.checkpoint_path, map_location=self.device, weights_only=False)
            arch = ckpt.get("architecture", self.architecture) if isinstance(ckpt, dict) else self.architecture
            ncls = int(ckpt.get("num_classes", self.num_classes)) if isinstance(ckpt, dict) else self.num_classes
            self.input_size = int(ckpt.get("input_size", self.input_size)) if isinstance(ckpt, dict) else self.input_size
            self.architecture = arch

            model, _ = build_model(architecture=arch, num_classes=ncls, dropout=0.0, pretrained=False)
            state_dict = ckpt.get("model_state_dict", ckpt) if isinstance(ckpt, dict) else ckpt
            model.load_state_dict(state_dict, strict=True)
            model.to(self.device)
            model.eval()

            self.model = model
            self.is_loaded = True
            self.is_smoke_test = bool(ckpt.get("is_smoke_test", False)) if isinstance(ckpt, dict) else False
            self.metadata = {
                "architecture": arch,
                "epoch": ckpt.get("epoch") if isinstance(ckpt, dict) else None,
                "metrics": ckpt.get("metrics", {}) if isinstance(ckpt, dict) else {},
                "is_smoke_test": self.is_smoke_test,
                "trained_on_dataset": ckpt.get("trained_on_dataset", "unknown") if isinstance(ckpt, dict) else "unknown",
                "created_at": ckpt.get("created_at", "") if isinstance(ckpt, dict) else "",
                "input_size": self.input_size,
                "device": str(self.device),
            }
            self.load_error = None
        except Exception as exc:
            self.load_error = f"Failed to load checkpoint '{self.checkpoint_path}': {exc}"
            self.is_loaded = False
            self.model = None

    def predict_crop(self, crop_rgb: np.ndarray) -> ModelPrediction:
        """Predict raw REAL/FAKE probabilities for a single RGB face crop."""
        if not self.is_loaded or self.model is None:
            raise RuntimeError(self.load_error or "Model checkpoint is not loaded.")

        tensor = preprocess_face_crop(crop_rgb, input_size=self.input_size).to(self.device)
        with torch.no_grad():
            logits = self.model(tensor)[0]
            probs = torch.softmax(logits, dim=0)

        logits_np = logits.detach().cpu().numpy().astype(float)
        prob_real = float(probs[0].item())
        prob_fake = float(probs[1].item())
        raw_label = "FAKE" if prob_fake >= 0.5 else "REAL"

        return ModelPrediction(
            logits=logits_np,
            raw_prob_real=prob_real,
            raw_prob_fake=prob_fake,
            raw_predicted_label=raw_label,
            architecture=self.architecture,
            checkpoint_path=str(self.checkpoint_path),
            is_smoke_test=self.is_smoke_test,
        )
