"""Unit tests for image I/O, video I/O, face detection, preprocessing, and quality assessment."""

from __future__ import annotations

import io
from pathlib import Path

import cv2
import numpy as np
import pytest
from PIL import Image

from src.preprocessing.dataset import (
    create_grouped_splits,
    verify_no_leakage,
)
from src.preprocessing.face_detection import FaceDetector, compute_enlarged_square_crop
from src.preprocessing.image_io import (
    ImageValidationError,
    apply_controlled_degradation,
    load_image_rgb,
)
from src.preprocessing.quality import assess_image_quality
from src.preprocessing.transforms import preprocess_face_crop
from src.preprocessing.video_io import VideoValidationError, extract_video_frames


def _make_png_bytes(width: int = 128, height: int = 128, color: tuple[int, int, int] = (120, 140, 160)) -> bytes:
    img = Image.new("RGB", (width, height), color)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def test_load_image_valid_and_metadata() -> None:
    data = _make_png_bytes(160, 120)
    arr, meta = load_image_rgb(data, filename="sample.png")
    assert arr.shape == (120, 160, 3)
    assert arr.dtype == np.uint8
    assert meta["width"] == 160
    assert meta["height"] == 120
    assert meta["format"] == "PNG"


def test_load_image_invalid_cases() -> None:
    with pytest.raises(ImageValidationError):
        load_image_rgb(b"", filename="empty.png")
    with pytest.raises(ImageValidationError):
        load_image_rgb(b"not an image", filename="bad.png")
    with pytest.raises(ImageValidationError):
        load_image_rgb(_make_png_bytes(), filename="bad.exe")
    with pytest.raises(ImageValidationError):
        load_image_rgb(Path("does_not_exist.jpg"))


def test_controlled_degradations_preserve_shape() -> None:
    rng = np.random.default_rng(0)
    img = rng.integers(0, 255, size=(128, 128, 3), dtype=np.uint8)
    for cond in ("original", "resized", "compressed", "compressed_heavy", "blurred"):
        out = apply_controlled_degradation(img, cond)
        assert out.shape == img.shape
        assert out.dtype == np.uint8
    with pytest.raises(ValueError):
        apply_controlled_degradation(img, "invalid_condition")


def test_enlarged_square_crop_clamps_to_bounds() -> None:
    crop = compute_enlarged_square_crop((10, 10, 80, 100), (200, 200), scale_factor=1.3)
    x1, y1, x2, y2 = crop
    assert 0 <= x1 < x2 <= 200
    assert 0 <= y1 < y2 <= 200
    # Near border
    crop_edge = compute_enlarged_square_crop((0, 0, 100, 100), (120, 120), scale_factor=1.5)
    assert crop_edge == (0, 0, 120, 120)


def test_face_detector_no_face_or_unavailable_returns_clear_status() -> None:
    detector = FaceDetector(crop_scale=1.3)
    blank = np.full((180, 180, 3), 128, dtype=np.uint8)
    res = detector.detect_and_crop(blank)
    assert res.crop_rgb is None
    if detector.is_available:
        assert res.status == "no_face"
        assert "No face detected" in res.message
    else:
        assert res.status == "detector_unavailable"
        assert "OpenCV" in res.message


def test_preprocess_face_crop_shape_and_range() -> None:
    crop = np.full((100, 100, 3), 127, dtype=np.uint8)
    tensor = preprocess_face_crop(crop, input_size=299)
    assert tensor.shape == (1, 3, 299, 299)
    assert -1.1 <= float(tensor.min()) <= float(tensor.max()) <= 1.1


def test_quality_assessment_distinguishes_blur_and_brightness() -> None:
    rng = np.random.default_rng(7)
    sharp = rng.integers(0, 255, size=(200, 200, 3), dtype=np.uint8)
    blurred = cv2.GaussianBlur(sharp, (15, 15), 5.0)
    dark = np.full((200, 200, 3), 12, dtype=np.uint8)

    q_sharp = assess_image_quality(sharp, sharp, face_area_ratio=0.5)
    q_blur = assess_image_quality(blurred, blurred, face_area_ratio=0.5)
    q_dark = assess_image_quality(dark, dark, face_area_ratio=0.5)

    assert q_sharp.blur_laplacian_var > q_blur.blur_laplacian_var
    assert q_sharp.composite_quality_score > q_blur.composite_quality_score
    assert q_dark.brightness_mean < 20.0
    assert any("dark" in w.lower() for w in q_dark.warnings)


def test_video_frame_extraction_and_corrupted_file(tmp_path: Path) -> None:
    vid_path = tmp_path / "synthetic_test.avi"
    writer = cv2.VideoWriter(str(vid_path), cv2.VideoWriter_fourcc(*"MJPG"), 10.0, (160, 120))
    assert writer.isOpened()
    for i in range(15):
        frame = np.full((120, 160, 3), (i * 15) % 255, dtype=np.uint8)
        writer.write(frame)
    writer.release()

    frames, meta, _ = extract_video_frames(vid_path, frame_interval=3, max_frames=4)
    assert len(frames) == 4
    assert meta.width == 160 and meta.height == 120
    assert frames[0].frame_index == 0
    assert frames[1].frame_index == 3

    bad_path = tmp_path / "corrupt.mp4"
    bad_path.write_bytes(b"not a real video")
    with pytest.raises(VideoValidationError):
        extract_video_frames(bad_path)


def test_grouped_splits_have_no_leakage() -> None:
    records = []
    for vid in range(10):
        for suffix in ("orig", "df", "f2f"):
            records.append(
                {
                    "sample_path": f"/fake/{vid}_{suffix}.mp4",
                    "label": 0 if suffix == "orig" else 1,
                    "label_name": "REAL" if suffix == "orig" else "FAKE",
                    "category": "Pristine" if suffix == "orig" else suffix,
                    "source_id": f"{vid:03d}",
                    "media_type": "video",
                    "compression": "c23",
                    "dataset_name": "TestFFPP",
                }
            )
    df = create_grouped_splits(records, 0.7, 0.15, 0.15, seed=42)
    ok, issues = verify_no_leakage(df)
    assert ok, issues
    assert set(df["split"].unique()) == {"train", "val", "test"}
