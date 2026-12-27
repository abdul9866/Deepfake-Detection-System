"""Safe image loading, validation, and degradation utilities (for Experiment B)."""

from __future__ import annotations

import io
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image, UnidentifiedImageError

from src.utils.validation import (
    DEFAULT_IMAGE_EXTS,
    validate_file_extension,
    validate_file_size_bytes,
)


class ImageValidationError(ValueError):
    """Raised when an image cannot be validated or decoded safely."""


def load_image_rgb(
    source: str | Path | bytes | io.BytesIO,
    filename: str | None = None,
    max_mb: float = 15.0,
    allowed_extensions: set[str] | None = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Load an image as an RGB uint8 NumPy array with validation metadata.

    Supports file paths, raw bytes, or BytesIO streams.
    Raises ImageValidationError on invalid/corrupted/empty/oversized inputs.
    """
    allowed = allowed_extensions or DEFAULT_IMAGE_EXTS

    if isinstance(source, (str, Path)):
        path = Path(source)
        if not path.exists():
            raise ImageValidationError(f"Image file not found: {path}")
        if not path.is_file():
            raise ImageValidationError(f"Path is not a file: {path}")
        ok, msg = validate_file_extension(path.name, allowed)
        if not ok:
            raise ImageValidationError(msg)
        size_bytes = path.stat().st_size
        ok, msg = validate_file_size_bytes(size_bytes, max_mb)
        if not ok:
            raise ImageValidationError(msg)
        raw_bytes = path.read_bytes()
        resolved_name = path.name
    elif isinstance(source, io.BytesIO):
        raw_bytes = source.getvalue()
        resolved_name = filename or "uploaded_image.png"
        if filename:
            ok, msg = validate_file_extension(filename, allowed)
            if not ok:
                raise ImageValidationError(msg)
        ok, msg = validate_file_size_bytes(len(raw_bytes), max_mb)
        if not ok:
            raise ImageValidationError(msg)
    elif isinstance(source, (bytes, bytearray)):
        raw_bytes = bytes(source)
        resolved_name = filename or "uploaded_image.png"
        if filename:
            ok, msg = validate_file_extension(filename, allowed)
            if not ok:
                raise ImageValidationError(msg)
        ok, msg = validate_file_size_bytes(len(raw_bytes), max_mb)
        if not ok:
            raise ImageValidationError(msg)
    else:
        raise ImageValidationError(f"Unsupported image input type: {type(source).__name__}")

    try:
        with Image.open(io.BytesIO(raw_bytes)) as img:
            img.verify()
        with Image.open(io.BytesIO(raw_bytes)) as img:
            pil_format = img.format or "UNKNOWN"
            rgb_img = img.convert("RGB")
            arr = np.asarray(rgb_img, dtype=np.uint8)
    except (UnidentifiedImageError, OSError, SyntaxError, ValueError) as exc:
        raise ImageValidationError(f"Corrupted or unreadable image '{resolved_name}': {exc}") from exc

    if arr.ndim != 3 or arr.shape[2] != 3 or arr.shape[0] < 8 or arr.shape[1] < 8:
        raise ImageValidationError(
            f"Invalid image dimensions {arr.shape} for '{resolved_name}'."
        )

    metadata = {
        "filename": resolved_name,
        "format": pil_format,
        "width": int(arr.shape[1]),
        "height": int(arr.shape[0]),
        "channels": int(arr.shape[2]),
        "size_bytes": len(raw_bytes),
    }
    return arr, metadata


def apply_controlled_degradation(
    image_rgb: np.ndarray,
    condition: str,
) -> np.ndarray:
    """Apply controlled quality degradation for Experiment B (Quality Robustness).

    Supported conditions:
      - 'original': unchanged copy
      - 'resized': downscale to 50% then upscale back with bilinear interpolation
      - 'compressed': JPEG re-compression at quality=30
      - 'compressed_heavy': JPEG re-compression at quality=15
      - 'blurred': Gaussian blur (7x7 kernel, sigma=2.0)
    """
    cond = condition.lower().strip()
    h, w = image_rgb.shape[:2]

    if cond == "original":
        return image_rgb.copy()
    if cond == "resized":
        small_w = max(16, w // 2)
        small_h = max(16, h // 2)
        down = cv2.resize(image_rgb, (small_w, small_h), interpolation=cv2.INTER_AREA)
        return cv2.resize(down, (w, h), interpolation=cv2.INTER_LINEAR)
    if cond in ("compressed", "compressed_heavy"):
        quality = 30 if cond == "compressed" else 15
        bgr = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR)
        ok, buf = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
        if not ok:
            raise RuntimeError("Failed to JPEG-encode image during degradation.")
        decoded = cv2.imdecode(buf, cv2.IMREAD_COLOR)
        return cv2.cvtColor(decoded, cv2.COLOR_BGR2RGB)
    if cond == "blurred":
        return cv2.GaussianBlur(image_rgb, (7, 7), sigmaX=2.0)

    raise ValueError(
        f"Unknown degradation condition '{condition}'. "
        "Choose from: original, resized, compressed, compressed_heavy, blurred."
    )
