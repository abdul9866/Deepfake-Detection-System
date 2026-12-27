"""Novelty Component 1: Quality-Aware Assessment Module.

Computes measurable image and face-crop quality indicators:
  - Image & face crop resolution
  - Blur score (variance of Laplacian)
  - Compression / blockiness proxy (8x8 boundary vs interior gradient ratio)
  - Brightness (mean luminance)
  - Contrast (std luminance)
  - Face crop coverage ratio

IMPORTANT:
Low image quality is NEVER treated as evidence of manipulation.
These indicators inform prediction reliability and explain potential
degradation effects during forensic evaluation.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import cv2
import numpy as np


@dataclass
class QualityMetrics:
    """Measurable quality indicators for an image or detected face crop."""

    image_width: int
    image_height: int
    crop_width: int
    crop_height: int
    min_crop_dim: int
    blur_laplacian_var: float
    compression_blockiness: float
    brightness_mean: float
    contrast_std: float
    face_area_ratio: float
    composite_quality_score: float       # Normalized [0, 1] reliability indicator
    quality_level: str                   # HIGH | MODERATE | LOW | VERY_LOW
    warnings: list[str]

    def to_dict(self) -> dict[str, Any]:
        """Convert to JSON-serializable dictionary."""
        return asdict(self)


def _estimate_blockiness(gray: np.ndarray) -> float:
    """Estimate JPEG/H.264 8x8 blocking artifact strength (higher = more blocky)."""
    arr = gray.astype(np.float32)
    h, w = arr.shape
    if h < 16 or w < 16:
        return 0.0

    # Horizontal differences across columns
    dh = np.abs(arr[:, 1:] - arr[:, :-1])
    h_boundary_idx = np.arange(7, w - 1, 8)
    if len(h_boundary_idx) == 0:
        return 0.0
    mask_h = np.ones(dh.shape[1], dtype=bool)
    mask_h[h_boundary_idx] = False
    b_h = float(dh[:, h_boundary_idx].mean())
    i_h = float(dh[:, mask_h].mean()) if mask_h.any() else 1e-6

    # Vertical differences across rows
    dv = np.abs(arr[1:, :] - arr[:-1, :])
    v_boundary_idx = np.arange(7, h - 1, 8)
    if len(v_boundary_idx) == 0:
        return 0.0
    mask_v = np.ones(dv.shape[0], dtype=bool)
    mask_v[v_boundary_idx] = False
    b_v = float(dv[v_boundary_idx, :].mean())
    i_v = float(dv[mask_v, :].mean()) if mask_v.any() else 1e-6

    # Excess boundary gradient ratio scaled to an interpretable positive score
    ratio_h = b_h / max(i_h, 1e-4)
    ratio_v = b_v / max(i_v, 1e-4)
    excess = max(0.0, 0.5 * (ratio_h + ratio_v) - 1.0)
    return float(min(100.0, excess * 100.0))


def assess_image_quality(
    image_rgb: np.ndarray,
    crop_rgb: np.ndarray | None = None,
    face_area_ratio: float = 0.0,
    thresholds: dict[str, Any] | None = None,
) -> QualityMetrics:
    """Compute measurable quality indicators for an image and optional face crop."""
    cfg = thresholds or {}
    min_res_px = int(cfg.get("min_face_resolution_px", 80))
    blur_low = float(cfg.get("blur_laplacian_low", 45.0))
    blur_good = float(cfg.get("blur_laplacian_good", 120.0))
    bright_low = float(cfg.get("brightness_low", 45.0))
    bright_high = float(cfg.get("brightness_high", 215.0))
    contrast_low = float(cfg.get("contrast_low", 25.0))
    block_high = float(cfg.get("compression_blockiness_high", 18.0))

    img_h, img_w = image_rgb.shape[:2]
    target = crop_rgb if crop_rgb is not None and crop_rgb.size > 0 else image_rgb
    crop_h, crop_w = target.shape[:2]
    min_crop_dim = int(min(crop_h, crop_w))

    gray = cv2.cvtColor(target, cv2.COLOR_RGB2GRAY)
    blur_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    brightness = float(gray.mean())
    contrast = float(gray.std())
    blockiness = _estimate_blockiness(gray)

    # Sub-scores in [0, 1]
    res_score = float(np.clip(min_crop_dim / max(1.0, float(min_res_px * 2)), 0.0, 1.0))
    blur_score = float(np.clip(blur_var / max(1.0, blur_good), 0.0, 1.0))

    # Brightness optimal roughly in [65, 195]
    if brightness < bright_low:
        bright_score = float(np.clip(brightness / max(1.0, bright_low), 0.0, 1.0))
    elif brightness > bright_high:
        bright_score = float(np.clip((255.0 - brightness) / max(1.0, 255.0 - bright_high), 0.0, 1.0))
    else:
        bright_score = 1.0

    contrast_score = float(np.clip(contrast / max(1.0, contrast_low * 2.0), 0.0, 1.0))
    comp_score = float(np.clip(1.0 - blockiness / max(1.0, block_high * 2.0), 0.0, 1.0))

    composite = float(
        0.30 * res_score
        + 0.30 * blur_score
        + 0.15 * comp_score
        + 0.125 * bright_score
        + 0.125 * contrast_score
    )
    composite = float(np.clip(composite, 0.0, 1.0))

    warnings: list[str] = []
    if min_crop_dim < min_res_px:
        warnings.append(
            f"Low face crop resolution ({crop_w}x{crop_h}px < {min_res_px}px recommended)."
        )
    if blur_var < blur_low:
        warnings.append(
            f"Image appears blurry (Laplacian variance={blur_var:.1f} < {blur_low:.1f})."
        )
    if blockiness >= block_high:
        warnings.append(
            f"Noticeable block compression artifacts (score={blockiness:.1f} >= {block_high:.1f})."
        )
    if brightness < bright_low:
        warnings.append(f"Face region is dark (mean brightness={brightness:.1f}).")
    elif brightness > bright_high:
        warnings.append(f"Face region is overexposed (mean brightness={brightness:.1f}).")
    if contrast < contrast_low:
        warnings.append(f"Low contrast in face region (std={contrast:.1f} < {contrast_low:.1f}).")

    if composite >= 0.72:
        level = "HIGH"
    elif composite >= 0.45:
        level = "MODERATE"
    elif composite >= 0.25:
        level = "LOW"
    else:
        level = "VERY_LOW"

    return QualityMetrics(
        image_width=int(img_w),
        image_height=int(img_h),
        crop_width=int(crop_w),
        crop_height=int(crop_h),
        min_crop_dim=min_crop_dim,
        blur_laplacian_var=round(blur_var, 2),
        compression_blockiness=round(blockiness, 2),
        brightness_mean=round(brightness, 2),
        contrast_std=round(contrast, 2),
        face_area_ratio=round(float(face_area_ratio), 4),
        composite_quality_score=round(composite, 4),
        quality_level=level,
        warnings=warnings,
    )
