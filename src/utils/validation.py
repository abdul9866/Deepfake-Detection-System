"""Input validation helpers for images, videos, and uploaded file sizes."""

from __future__ import annotations

from pathlib import Path
from typing import Iterable

DEFAULT_IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
DEFAULT_VIDEO_EXTS = {".mp4", ".avi", ".mov", ".mkv", ".webm"}


def validate_file_extension(
    filename: str | Path,
    allowed_extensions: Iterable[str],
) -> tuple[bool, str]:
    """Validate file extension against an allowlist."""
    ext = Path(filename).suffix.lower()
    allowed = {e.lower() if e.startswith(".") else f".{e.lower()}" for e in allowed_extensions}
    if not ext:
        return False, "File has no extension."
    if ext not in allowed:
        return False, f"Unsupported file format '{ext}'. Allowed: {sorted(allowed)}."
    return True, ""


def validate_file_size_bytes(size_bytes: int, max_mb: float) -> tuple[bool, str]:
    """Validate that a file is non-empty and within the maximum size limit."""
    if size_bytes <= 0:
        return False, "Uploaded file is empty (0 bytes)."
    max_bytes = int(max_mb * 1024 * 1024)
    if size_bytes > max_bytes:
        actual_mb = size_bytes / (1024 * 1024)
        return False, f"File size ({actual_mb:.2f} MB) exceeds limit ({max_mb:.1f} MB)."
    return True, ""
