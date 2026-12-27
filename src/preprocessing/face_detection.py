"""Face detection and conservative cropping module.

Follows FaceForensics++ (Rossler et al., 2019, Section 4.2) by extracting a
conservative square crop enlarged around the detected face center (default
scale factor = 1.3). Unlike the FaceForensics++ hidden benchmark heuristic
that predicts 'fake' on tracking failure, this module reports explicit status
so downstream reliability logic can abstain / warn.

Backend support (compatible with OpenCV 4.x and OpenCV 5.x):
  1. YuNet (`cv2.FaceDetectorYN`) — preferred when a licensed YuNet ONNX model
     exists at `models/face_detection/face_detection_yunet_2023mar.onnx` (or
     configured via `YUNET_MODEL_PATH`).
  2. Haar Cascade (`cv2.CascadeClassifier`) — automatically used on OpenCV 4.x
     environments where the bundled XML cascade is present.
  3. If neither backend is available (e.g., OpenCV 5.x without YuNet weights),
     the detector reports `status="detector_unavailable"` with clear setup
     instructions instead of crashing or fabricating detections.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from src.utils.paths import MODELS_DIR


@dataclass
class FaceDetection:
    """Represents a single detected face bounding box and derived crop."""

    bbox: tuple[int, int, int, int]          # (x, y, w, h) in original image coords
    crop_bbox: tuple[int, int, int, int]     # (x1, y1, x2, y2) enlarged square crop
    confidence: float                        # 0.0-1.0 detector confidence/proxy
    area_ratio: float                        # face bbox area / full image area
    backend: str


@dataclass
class FaceDetectionResult:
    """Summary of face detection on an image or frame."""

    faces: list[FaceDetection]
    selected_face: FaceDetection | None
    crop_rgb: np.ndarray | None
    multiple_faces_detected: bool
    status: str                              # ok | no_face | multiple_faces_selected_largest | detector_unavailable
    message: str


def compute_enlarged_square_crop(
    bbox: tuple[int, int, int, int],
    image_shape: tuple[int, int],
    scale_factor: float = 1.3,
) -> tuple[int, int, int, int]:
    """Compute a clamped square crop (x1, y1, x2, y2) enlarged by scale_factor."""
    x, y, w, h = bbox
    img_h, img_w = image_shape[:2]
    cx = x + w / 2.0
    cy = y + h / 2.0
    side = max(w, h) * max(1.0, float(scale_factor))
    side = min(side, float(min(img_w, img_h))) if side > min(img_w, img_h) else side

    x1 = int(round(cx - side / 2.0))
    y1 = int(round(cy - side / 2.0))
    x2 = int(round(cx + side / 2.0))
    y2 = int(round(cy + side / 2.0))

    if x1 < 0:
        x2 = min(img_w, x2 - x1)
        x1 = 0
    if y1 < 0:
        y2 = min(img_h, y2 - y1)
        y1 = 0
    if x2 > img_w:
        x1 = max(0, x1 - (x2 - img_w))
        x2 = img_w
    if y2 > img_h:
        y1 = max(0, y1 - (y2 - img_h))
        y2 = img_h

    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(img_w, max(x1 + 1, x2)), min(img_h, max(y1 + 1, y2))
    return (x1, y1, x2, y2)


class FaceDetector:
    """Configurable face detector supporting OpenCV 5 YuNet and OpenCV 4 Haar."""

    def __init__(
        self,
        backend: str = "auto",
        crop_scale: float = 1.3,
        min_face_size: int = 40,
        haar_scale_factor: float = 1.1,
        haar_min_neighbors: int = 5,
        multiple_face_policy: str = "largest",
        yunet_model_path: str | Path | None = None,
        yunet_score_threshold: float = 0.65,
    ) -> None:
        self.requested_backend = backend.lower().strip()
        self.crop_scale = float(crop_scale)
        self.min_face_size = int(min_face_size)
        self.haar_scale_factor = float(haar_scale_factor)
        self.haar_min_neighbors = int(haar_min_neighbors)
        self.multiple_face_policy = multiple_face_policy
        self.yunet_score_threshold = float(yunet_score_threshold)
        self.yunet_model_path = Path(
            yunet_model_path
            or os.getenv("YUNET_MODEL_PATH", "")
            or (MODELS_DIR / "face_detection" / "face_detection_yunet_2023mar.onnx")
        )

        self.backend_name = "unavailable"
        self.is_available = False
        self.unavailable_reason = ""
        self._cascade: Any = None
        self._yunet: Any = None
        self._init_backend()

    def _try_init_yunet(self) -> bool:
        if not hasattr(cv2, "FaceDetectorYN_create"):
            return False
        if not self.yunet_model_path.exists():
            return False
        try:
            self._yunet = cv2.FaceDetectorYN_create(
                str(self.yunet_model_path),
                "",
                (320, 320),
                self.yunet_score_threshold,
                0.3,
                5000,
            )
            self.backend_name = "yunet"
            self.is_available = True
            return True
        except Exception:
            self._yunet = None
            return False

    def _try_init_haar(self) -> bool:
        if not hasattr(cv2, "CascadeClassifier"):
            return False
        cascade_dir = getattr(getattr(cv2, "data", None), "haarcascades", "")
        if not cascade_dir:
            return False
        cascade_path = Path(cascade_dir) / "haarcascade_frontalface_default.xml"
        if not cascade_path.exists():
            return False
        try:
            cascade = cv2.CascadeClassifier(str(cascade_path))
            if cascade.empty():
                return False
            self._cascade = cascade
            self.backend_name = "haar"
            self.is_available = True
            return True
        except Exception:
            self._cascade = None
            return False

    def _init_backend(self) -> None:
        if self.requested_backend == "yunet":
            if self._try_init_yunet():
                return
        elif self.requested_backend == "haar":
            if self._try_init_haar():
                return
        else:  # auto
            if self._try_init_yunet():
                return
            if self._try_init_haar():
                return

        self.backend_name = "unavailable"
        self.is_available = False
        self.unavailable_reason = (
            f"No active face detector backend available under OpenCV {cv2.__version__}. "
            "OpenCV 5.x omits legacy Haar cascades. Install `opencv-python>=4.8.0,<5.0.0` "
            "for built-in Haar detection, OR place a YuNet ONNX model at "
            f"`{self.yunet_model_path}`."
        )

    def _detect_with_yunet(self, image_rgb: np.ndarray, img_area: float) -> list[FaceDetection]:
        img_h, img_w = image_rgb.shape[:2]
        bgr = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR)
        self._yunet.setInputSize((img_w, img_h))
        _, raw_faces = self._yunet.detect(bgr)
        detections: list[FaceDetection] = []
        if raw_faces is None:
            return detections
        for det in raw_faces:
            x, y, w, h = int(det[0]), int(det[1]), int(det[2]), int(det[3])
            score = float(det[14]) if len(det) > 14 else 0.75
            if w < self.min_face_size or h < self.min_face_size:
                continue
            bbox = (max(0, x), max(0, y), max(1, w), max(1, h))
            crop_bbox = compute_enlarged_square_crop(bbox, (img_h, img_w), self.crop_scale)
            detections.append(
                FaceDetection(
                    bbox=bbox,
                    crop_bbox=crop_bbox,
                    confidence=float(np.clip(score, 0.0, 1.0)),
                    area_ratio=float(w * h) / img_area,
                    backend="yunet",
                )
            )
        return detections

    def _detect_with_haar(self, image_rgb: np.ndarray, img_area: float) -> list[FaceDetection]:
        img_h, img_w = image_rgb.shape[:2]
        gray = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2GRAY)
        gray = cv2.equalizeHist(gray)
        min_sz = (min(self.min_face_size, img_w), min(self.min_face_size, img_h))
        boxes = self._cascade.detectMultiScale(
            gray,
            scaleFactor=self.haar_scale_factor,
            minNeighbors=self.haar_min_neighbors,
            minSize=min_sz,
        )
        detections: list[FaceDetection] = []
        if len(boxes) > 0:
            for (x, y, w, h) in boxes:
                bbox = (int(x), int(y), int(w), int(h))
                crop_bbox = compute_enlarged_square_crop(bbox, (img_h, img_w), self.crop_scale)
                area_ratio = float(w * h) / img_area
                conf_proxy = float(np.clip(0.55 + 2.0 * min(area_ratio, 0.2), 0.55, 0.95))
                detections.append(
                    FaceDetection(
                        bbox=bbox,
                        crop_bbox=crop_bbox,
                        confidence=conf_proxy,
                        area_ratio=area_ratio,
                        backend="haar",
                    )
                )
        return detections

    def detect_and_crop(self, image_rgb: np.ndarray) -> FaceDetectionResult:
        """Detect faces in an RGB image and return the selected conservative crop."""
        if image_rgb is None or image_rgb.ndim != 3:
            return FaceDetectionResult(
                faces=[],
                selected_face=None,
                crop_rgb=None,
                multiple_faces_detected=False,
                status="no_face",
                message="Invalid image array passed to face detector.",
            )

        if not self.is_available:
            return FaceDetectionResult(
                faces=[],
                selected_face=None,
                crop_rgb=None,
                multiple_faces_detected=False,
                status="detector_unavailable",
                message=self.unavailable_reason,
            )

        img_h, img_w = image_rgb.shape[:2]
        img_area = float(max(1, img_h * img_w))

        if self.backend_name == "yunet":
            detections = self._detect_with_yunet(image_rgb, img_area)
        else:
            detections = self._detect_with_haar(image_rgb, img_area)

        if not detections:
            return FaceDetectionResult(
                faces=[],
                selected_face=None,
                crop_rgb=None,
                multiple_faces_detected=False,
                status="no_face",
                message=(
                    "No face detected. Ensure the image contains a clear, reasonably "
                    "front-facing human face with adequate lighting."
                ),
            )

        detections.sort(key=lambda d: d.bbox[2] * d.bbox[3], reverse=True)
        selected = detections[0]
        x1, y1, x2, y2 = selected.crop_bbox
        crop_rgb = image_rgb[y1:y2, x1:x2].copy()
        multi = len(detections) > 1

        if multi:
            status = "multiple_faces_selected_largest"
            message = (
                f"Detected {len(detections)} faces. Analyzed the largest detected face "
                f"(crop scale {self.crop_scale:.2f}x)."
            )
        else:
            status = "ok"
            message = f"Detected 1 face using '{self.backend_name}' backend."

        return FaceDetectionResult(
            faces=detections,
            selected_face=selected,
            crop_rgb=crop_rgb,
            multiple_faces_detected=multi,
            status=status,
            message=message,
        )


def draw_face_boxes(
    image_rgb: np.ndarray,
    result: FaceDetectionResult,
) -> np.ndarray:
    """Return a copy of the image annotated with detected face and crop boxes."""
    canvas = image_rgb.copy()
    for idx, face in enumerate(result.faces):
        x, y, w, h = face.bbox
        x1, y1, x2, y2 = face.crop_bbox
        is_selected = result.selected_face is not None and face.bbox == result.selected_face.bbox
        color = (34, 197, 94) if is_selected else (148, 163, 184)
        thickness = 2 if is_selected else 1
        cv2.rectangle(canvas, (x, y), (x + w, y + h), color, thickness)
        if is_selected:
            cv2.rectangle(canvas, (x1, y1), (x2, y2), (59, 130, 246), 2)
            cv2.putText(
                canvas,
                "Selected (1.3x crop)" if idx == 0 else f"Face {idx + 1}",
                (x1, max(18, y1 - 6)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (59, 130, 246),
                1,
                cv2.LINE_AA,
            )
    return canvas


def to_dict(result: FaceDetectionResult) -> dict[str, Any]:
    """Serialize FaceDetectionResult metadata (without raw crop array)."""
    return {
        "status": result.status,
        "message": result.message,
        "num_faces": len(result.faces),
        "multiple_faces_detected": result.multiple_faces_detected,
        "selected_bbox": list(result.selected_face.bbox) if result.selected_face else None,
        "selected_crop_bbox": list(result.selected_face.crop_bbox) if result.selected_face else None,
        "backend": result.selected_face.backend if result.selected_face else None,
    }
