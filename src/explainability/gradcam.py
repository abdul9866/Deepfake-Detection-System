"""Grad-CAM visual explanation generator for XceptionNet and CNN classifiers.

IMPORTANT LIMITATION NOTE:
Grad-CAM highlights spatial regions whose activations strongly contributed to
the model's output logit for a target class. It is an explanation of model
activation sensitivity — NOT definitive proof that a highlighted region was
digitally forged or manipulated.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn

from src.models.factory import resolve_gradcam_layer
from src.preprocessing.transforms import preprocess_face_crop

GRADCAM_DISCLAIMER = (
    "Grad-CAM visualizes regions with high gradient-weighted activation for the "
    "selected class logit. It illustrates what influenced the model prediction "
    "and must NOT be interpreted as definitive forensic proof of forgery."
)


@dataclass
class GradCAMResult:
    """Outputs of a Grad-CAM explanation run."""

    success: bool
    target_class: int
    target_class_name: str
    heatmap: np.ndarray | None            # float32 [0, 1] resized to face crop
    overlay_rgb: np.ndarray | None        # uint8 RGB overlay
    saved_path: str | None
    message: str
    disclaimer: str = GRADCAM_DISCLAIMER


class GradCAMExplainer:
    """Hook-based Grad-CAM compatible with XceptionNet's `conv4` layer."""

    def __init__(
        self,
        model: nn.Module,
        target_layer_name: str = "conv4",
        input_size: int = 299,
        alpha: float = 0.45,
        colormap: str = "JET",
    ) -> None:
        self.model = model
        self.target_layer_name = target_layer_name
        self.input_size = int(input_size)
        self.alpha = float(np.clip(alpha, 0.05, 0.95))
        self.colormap_code = getattr(cv2, f"COLORMAP_{colormap.upper()}", cv2.COLORMAP_JET)
        self.target_layer = resolve_gradcam_layer(model, target_layer_name)

        self._activations: torch.Tensor | None = None
        self._gradients: torch.Tensor | None = None

    def _register_hooks(self) -> tuple[torch.utils.hooks.RemovableHandle, torch.utils.hooks.RemovableHandle]:
        def fwd_hook(_module: nn.Module, _inp: tuple[torch.Tensor, ...], out: torch.Tensor) -> None:
            self._activations = out.detach()
            if out.requires_grad:
                out.register_hook(self._save_grad)

        def bwd_hook(_module: nn.Module, _grad_in: tuple[torch.Tensor | None, ...], grad_out: tuple[torch.Tensor | None, ...]) -> None:
            if grad_out and grad_out[0] is not None:
                self._gradients = grad_out[0].detach()

        h_fwd = self.target_layer.register_forward_hook(fwd_hook)
        h_bwd = self.target_layer.register_full_backward_hook(bwd_hook)
        return h_fwd, h_bwd

    def _save_grad(self, grad: torch.Tensor) -> None:
        self._gradients = grad.detach()

    def explain(
        self,
        crop_rgb: np.ndarray,
        target_class: int | None = None,
        device: torch.device | None = None,
        save_path: str | Path | None = None,
    ) -> GradCAMResult:
        """Compute Grad-CAM heatmap and overlay for an RGB face crop."""
        if crop_rgb is None or crop_rgb.ndim != 3 or crop_rgb.size == 0:
            return GradCAMResult(
                success=False,
                target_class=-1,
                target_class_name="UNKNOWN",
                heatmap=None,
                overlay_rgb=None,
                saved_path=None,
                message="Invalid face crop provided to Grad-CAM.",
            )

        dev = device or next(self.model.parameters()).device
        self._activations = None
        self._gradients = None
        was_training = self.model.training
        self.model.eval()

        h_fwd, h_bwd = self._register_hooks()
        try:
            inp = preprocess_face_crop(crop_rgb, input_size=self.input_size).to(dev)
            inp.requires_grad_(True)

            self.model.zero_grad(set_to_none=True)
            with torch.enable_grad():
                logits = self.model(inp)
                if target_class is None:
                    cls_idx = int(torch.argmax(logits[0]).item())
                else:
                    cls_idx = int(target_class)
                score = logits[0, cls_idx]
                score.backward()

            if self._activations is None or self._gradients is None:
                return GradCAMResult(
                    success=False,
                    target_class=cls_idx,
                    target_class_name="FAKE" if cls_idx == 1 else "REAL",
                    heatmap=None,
                    overlay_rgb=None,
                    saved_path=None,
                    message="Grad-CAM hooks did not capture activations or gradients.",
                )

            # Global-average-pool gradients over spatial dims
            weights = self._gradients.mean(dim=(2, 3), keepdim=True)  # (1, C, 1, 1)
            cam = (weights * self._activations).sum(dim=1, keepdim=False)[0]  # (H', W')
            cam = torch.relu(cam)
            cam_np = cam.cpu().numpy().astype(np.float32)

            if np.max(cam_np) > 1e-8:
                cam_np = (cam_np - np.min(cam_np)) / (np.max(cam_np) - np.min(cam_np) + 1e-8)
            else:
                cam_np = np.zeros_like(cam_np, dtype=np.float32)

            crop_h, crop_w = crop_rgb.shape[:2]
            heatmap_resized = cv2.resize(cam_np, (crop_w, crop_h), interpolation=cv2.INTER_LINEAR)
            heatmap_u8 = np.uint8(np.clip(heatmap_resized * 255.0, 0, 255))
            colored_bgr = cv2.applyColorMap(heatmap_u8, self.colormap_code)
            colored_rgb = cv2.cvtColor(colored_bgr, cv2.COLOR_BGR2RGB)

            overlay = (
                (1.0 - self.alpha) * crop_rgb.astype(np.float32)
                + self.alpha * colored_rgb.astype(np.float32)
            )
            overlay_rgb = np.uint8(np.clip(overlay, 0, 255))

            saved_str: str | None = None
            if save_path is not None:
                out_p = Path(save_path)
                out_p.parent.mkdir(parents=True, exist_ok=True)
                cv2.imwrite(str(out_p), cv2.cvtColor(overlay_rgb, cv2.COLOR_RGB2BGR))
                saved_str = str(out_p)

            return GradCAMResult(
                success=True,
                target_class=cls_idx,
                target_class_name="FAKE" if cls_idx == 1 else "REAL",
                heatmap=heatmap_resized,
                overlay_rgb=overlay_rgb,
                saved_path=saved_str,
                message=f"Generated Grad-CAM on layer '{self.target_layer_name}' for class {'FAKE' if cls_idx == 1 else 'REAL'}.",
            )
        except Exception as exc:
            return GradCAMResult(
                success=False,
                target_class=target_class if target_class is not None else -1,
                target_class_name="UNKNOWN",
                heatmap=None,
                overlay_rgb=None,
                saved_path=None,
                message=f"Grad-CAM generation failed: {exc}",
            )
        finally:
            h_fwd.remove()
            h_bwd.remove()
            self.model.zero_grad(set_to_none=True)
            if was_training:
                self.model.train()
