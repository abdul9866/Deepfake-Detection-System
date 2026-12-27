"""Image/crop preprocessing transforms for XceptionNet training and inference."""

from __future__ import annotations

import io
from typing import Any

import numpy as np
import torch
from PIL import Image
from torchvision import transforms


def _random_jpeg_compression(img: Image.Image, quality_range: tuple[int, int]) -> Image.Image:
    """Apply random JPEG re-compression during training augmentation."""
    quality = int(np.random.randint(quality_range[0], quality_range[1] + 1))
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=quality)
    buf.seek(0)
    return Image.open(buf).convert("RGB")


def build_inference_transform(
    input_size: int = 299,
    mean: tuple[float, float, float] = (0.5, 0.5, 0.5),
    std: tuple[float, float, float] = (0.5, 0.5, 0.5),
) -> transforms.Compose:
    """Build deterministic preprocessing transform for validation, test, and inference."""
    return transforms.Compose(
        [
            transforms.Resize((input_size, input_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=mean, std=std),
        ]
    )


def build_train_transform(
    input_size: int = 299,
    aug_cfg: dict[str, Any] | None = None,
    mean: tuple[float, float, float] = (0.5, 0.5, 0.5),
    std: tuple[float, float, float] = (0.5, 0.5, 0.5),
) -> transforms.Compose:
    """Build configurable training augmentation + normalization transform."""
    cfg = aug_cfg or {}
    ops: list[Any] = [transforms.Resize((input_size, input_size))]

    if cfg.get("enabled", True):
        flip_p = float(cfg.get("horizontal_flip_prob", 0.5))
        if flip_p > 0:
            ops.append(transforms.RandomHorizontalFlip(p=flip_p))
        rot = float(cfg.get("rotation_degrees", 10))
        if rot > 0:
            ops.append(transforms.RandomRotation(degrees=rot))
        jitter = cfg.get("color_jitter", {}) or {}
        if jitter:
            ops.append(
                transforms.ColorJitter(
                    brightness=float(jitter.get("brightness", 0.15)),
                    contrast=float(jitter.get("contrast", 0.15)),
                    saturation=float(jitter.get("saturation", 0.1)),
                    hue=float(jitter.get("hue", 0.02)),
                )
            )
        jpeg_prob = float(cfg.get("random_jpeg_compression_prob", 0.0))
        if jpeg_prob > 0:
            qrange = tuple(cfg.get("jpeg_quality_range", [50, 95]))
            ops.append(
                transforms.RandomApply(
                    [transforms.Lambda(lambda im: _random_jpeg_compression(im, qrange))],
                    p=jpeg_prob,
                )
            )

    ops.extend([transforms.ToTensor(), transforms.Normalize(mean=mean, std=std)])
    return transforms.Compose(ops)


def preprocess_face_crop(
    crop_rgb: np.ndarray,
    input_size: int = 299,
    mean: tuple[float, float, float] = (0.5, 0.5, 0.5),
    std: tuple[float, float, float] = (0.5, 0.5, 0.5),
) -> torch.Tensor:
    """Convert an RGB uint8 face crop to a normalized (1, 3, H, W) PyTorch tensor."""
    pil_img = Image.fromarray(crop_rgb.astype(np.uint8), mode="RGB")
    tfm = build_inference_transform(input_size=input_size, mean=mean, std=std)
    tensor: torch.Tensor = tfm(pil_img)
    return tensor.unsqueeze(0)
