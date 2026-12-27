"""Safe video loading, validation, and configurable frame extraction."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from src.utils.validation import (
    DEFAULT_VIDEO_EXTS,
    validate_file_extension,
    validate_file_size_bytes,
)


class VideoValidationError(ValueError):
    """Raised when a video file cannot be validated or decoded safely."""


@dataclass
class ExtractedFrame:
    """A single decoded video frame with frame index and timestamp."""

    frame_index: int
    timestamp_sec: float
    image_rgb: np.ndarray


@dataclass
class VideoMetadata:
    """Summary metadata for a validated video."""

    filename: str
    width: int
    height: int
    fps: float
    total_frames: int
    duration_sec: float
    size_bytes: int


def inspect_video(
    video_path: str | Path,
    max_mb: float = 150.0,
    max_duration_sec: float = 180.0,
    allowed_extensions: set[str] | None = None,
) -> VideoMetadata:
    """Validate a video file and return its basic metadata."""
    path = Path(video_path)
    allowed = allowed_extensions or DEFAULT_VIDEO_EXTS
    if not path.exists() or not path.is_file():
        raise VideoValidationError(f"Video file not found: {path}")

    ok, msg = validate_file_extension(path.name, allowed)
    if not ok:
        raise VideoValidationError(msg)

    size_bytes = path.stat().st_size
    ok, msg = validate_file_size_bytes(size_bytes, max_mb)
    if not ok:
        raise VideoValidationError(msg)

    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        cap.release()
        raise VideoValidationError(f"Corrupted or unreadable video file: {path.name}")

    try:
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = float(cap.get(cv2.CAP_PROP_FPS))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if width <= 0 or height <= 0:
            raise VideoValidationError(f"Invalid video dimensions ({width}x{height}) in {path.name}")
        if fps <= 0 or np.isnan(fps):
            fps = 25.0
        duration = float(total_frames / fps) if total_frames > 0 else 0.0
        if duration > max_duration_sec:
            raise VideoValidationError(
                f"Video duration ({duration:.1f}s) exceeds maximum allowed ({max_duration_sec:.0f}s)."
            )
    finally:
        cap.release()

    return VideoMetadata(
        filename=path.name,
        width=width,
        height=height,
        fps=round(fps, 3),
        total_frames=max(0, total_frames),
        duration_sec=round(duration, 3),
        size_bytes=size_bytes,
    )


def extract_video_frames(
    video_path: str | Path,
    frame_interval: int = 10,
    max_frames: int = 32,
    max_mb: float = 150.0,
    max_duration_sec: float = 180.0,
    allowed_extensions: set[str] | None = None,
) -> tuple[list[ExtractedFrame], VideoMetadata, list[str]]:
    """Extract RGB frames from a validated video at configurable intervals.

    Returns (frames, metadata, warnings). Enforces hard caps on frame count
    and duration so long videos cannot exhaust memory or CPU.
    """
    meta = inspect_video(
        video_path,
        max_mb=max_mb,
        max_duration_sec=max_duration_sec,
        allowed_extensions=allowed_extensions,
    )
    interval = max(1, int(frame_interval))
    cap_frames = max(1, int(max_frames))

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        cap.release()
        raise VideoValidationError(f"Unable to open video for frame extraction: {video_path}")

    frames: list[ExtractedFrame] = []
    warnings: list[str] = []
    frame_idx = 0
    invalid_reads = 0

    try:
        while len(frames) < cap_frames:
            ret, bgr = cap.read()
            if not ret:
                break
            if frame_idx % interval == 0:
                if bgr is None or bgr.size == 0 or bgr.ndim != 3:
                    invalid_reads += 1
                else:
                    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                    ts = float(frame_idx / meta.fps) if meta.fps > 0 else 0.0
                    frames.append(
                        ExtractedFrame(
                            frame_index=frame_idx,
                            timestamp_sec=round(ts, 3),
                            image_rgb=rgb,
                        )
                    )
            frame_idx += 1
    finally:
        cap.release()

    if meta.total_frames == 0:
        meta.total_frames = frame_idx
        meta.duration_sec = round(frame_idx / meta.fps, 3) if meta.fps > 0 else 0.0

    if invalid_reads > 0:
        warnings.append(f"Skipped {invalid_reads} invalid/unreadable frame(s) during decoding.")
    if len(frames) >= cap_frames and frame_idx < meta.total_frames:
        warnings.append(
            f"Reached max_frames safety limit ({cap_frames}); remaining frames were not analyzed."
        )
    if not frames:
        raise VideoValidationError(
            f"No decodable frames could be extracted from '{meta.filename}'."
        )

    return frames, meta, warnings


def metadata_to_dict(meta: VideoMetadata) -> dict[str, Any]:
    """Serialize VideoMetadata to a plain dictionary."""
    return {
        "filename": meta.filename,
        "width": meta.width,
        "height": meta.height,
        "fps": meta.fps,
        "total_frames": meta.total_frames,
        "duration_sec": meta.duration_sec,
        "size_bytes": meta.size_bytes,
    }
