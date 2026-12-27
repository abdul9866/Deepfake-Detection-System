"""Unified image and video analysis pipeline integrating all research components."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

import numpy as np

from src.explainability.gradcam import GRADCAM_DISCLAIMER, GradCAMExplainer, GradCAMResult
from src.models.inference import DeepfakeClassifier
from src.preprocessing.face_detection import (
    FaceDetectionResult,
    FaceDetector,
    draw_face_boxes,
)
from src.preprocessing.image_io import ImageValidationError, load_image_rgb
from src.preprocessing.quality import QualityMetrics, assess_image_quality
from src.preprocessing.video_io import (
    VideoMetadata,
    VideoValidationError,
    extract_video_frames,
)
from src.reliability.calibration import TemperatureScaler
from src.reliability.engine import ReliabilityDecision, ReliabilityEngine
from src.utils.config import load_all_configs
from src.utils.paths import EXPLANATIONS_DIR, resolve_project_path
from src.video.aggregator import (
    AggregationResult,
    FrameEvidence,
    aggregate_frame_probabilities,
    select_representative_indices,
)


@dataclass
class ImageAnalysisResult:
    """Complete output of the image analysis pipeline."""

    status: str                                    # OK | NO_FACE | MODEL_MISSING | ERROR
    message: str
    image_rgb: np.ndarray | None
    annotated_rgb: np.ndarray | None
    image_metadata: dict[str, Any]
    face_result: FaceDetectionResult | None
    quality: QualityMetrics | None
    decision: ReliabilityDecision | None
    gradcam: GradCAMResult | None
    model_info: dict[str, Any]
    disclaimer: str = GRADCAM_DISCLAIMER


@dataclass
class RepresentativeFrameView:
    """Stored crop and Grad-CAM overlay for a representative video frame."""

    frame_index: int
    timestamp_sec: float
    prob_fake: float
    quality_score: float
    crop_rgb: np.ndarray
    gradcam: GradCAMResult | None


@dataclass
class VideoAnalysisResult:
    """Complete output of the video analysis pipeline."""

    status: str                                    # OK | INSUFFICIENT_FACES | MODEL_MISSING | ERROR
    message: str
    video_metadata: VideoMetadata | None
    frame_evidence: list[FrameEvidence]
    aggregation: AggregationResult | None
    decision: ReliabilityDecision | None
    representative_frames: list[RepresentativeFrameView]
    warnings: list[str]
    model_info: dict[str, Any]
    disclaimer: str = GRADCAM_DISCLAIMER


class DeepfakePipeline:
    """End-to-end orchestrator sharing a single XceptionNet classifier for images & videos."""

    def __init__(
        self,
        checkpoint_path: str | Path | None = None,
        calibration_path: str | Path | None = None,
        configs: dict[str, dict[str, Any]] | None = None,
    ) -> None:
        self.configs = configs or load_all_configs()
        inf_cfg = self.configs["inference"]
        rel_cfg = self.configs["reliability"]
        def_cfg = self.configs["default"]

        model_cfg = inf_cfg.get("model", {})
        ckpt = checkpoint_path or model_cfg.get("checkpoint_path", "models/checkpoints/xception_best.pt")
        cal_p = calibration_path or model_cfg.get("calibration_path", "models/calibration/temperature_scaling.json")

        self.classifier = DeepfakeClassifier(
            checkpoint_path=ckpt,
            architecture=str(model_cfg.get("architecture", "xception")),
            input_size=int(model_cfg.get("input_size", 299)),
            num_classes=int(model_cfg.get("num_classes", 2)),
            device=str(model_cfg.get("device", "auto")),
        )

        fd_cfg = inf_cfg.get("face_detection", {})
        self.detector = FaceDetector(
            backend=str(fd_cfg.get("backend", "auto")),
            crop_scale=float(fd_cfg.get("crop_scale", 1.3)),
            min_face_size=int(fd_cfg.get("min_face_size", 40)),
            haar_scale_factor=float(fd_cfg.get("haar_scale_factor", 1.1)),
            haar_min_neighbors=int(fd_cfg.get("haar_min_neighbors", 5)),
            multiple_face_policy=str(fd_cfg.get("multiple_face_policy", "largest")),
        )

        self.scaler = TemperatureScaler.load(
            cal_p,
            default_temperature=float(rel_cfg.get("calibration", {}).get("default_temperature", 1.0)),
        )
        self.reliability = ReliabilityEngine(config=rel_cfg, scaler=self.scaler)
        self.quality_thresholds = inf_cfg.get("quality", {})
        self.limits = def_cfg.get("limits", {})
        self.video_cfg = inf_cfg.get("video", {})
        self.xai_cfg = inf_cfg.get("explainability", {})

        self.explainer: GradCAMExplainer | None = None
        if self.classifier.is_loaded and self.classifier.model is not None and self.xai_cfg.get("enabled", True):
            self.explainer = GradCAMExplainer(
                model=self.classifier.model,
                target_layer_name=str(self.xai_cfg.get("target_layer", "conv4")),
                input_size=self.classifier.input_size,
                alpha=float(self.xai_cfg.get("alpha", 0.45)),
                colormap=str(self.xai_cfg.get("colormap", "JET")),
            )

    def get_model_status(self) -> dict[str, Any]:
        return {
            "is_loaded": self.classifier.is_loaded,
            "checkpoint_path": str(self.classifier.checkpoint_path),
            "load_error": self.classifier.load_error,
            "architecture": self.classifier.architecture,
            "is_smoke_test": self.classifier.is_smoke_test,
            "metadata": self.classifier.metadata,
            "calibration_fitted": self.scaler.is_fitted,
            "calibration_temperature": self.scaler.temperature,
            "thresholds_validated": self.reliability.is_validated,
        }

    def analyze_image(
        self,
        source: str | Path | bytes,
        filename: str | None = None,
        generate_gradcam: bool = True,
        save_gradcam: bool | None = None,
    ) -> ImageAnalysisResult:
        """Run full image detection, quality assessment, reliability gating, and Grad-CAM."""
        model_info = self.get_model_status()
        try:
            image_rgb, meta = load_image_rgb(
                source,
                filename=filename,
                max_mb=float(self.limits.get("max_image_mb", 15.0)),
                allowed_extensions=set(self.limits.get("allowed_image_extensions", [".jpg", ".jpeg", ".png", ".bmp", ".webp"])),
            )
        except ImageValidationError as exc:
            return ImageAnalysisResult(
                status="ERROR",
                message=str(exc),
                image_rgb=None,
                annotated_rgb=None,
                image_metadata={},
                face_result=None,
                quality=None,
                decision=None,
                gradcam=None,
                model_info=model_info,
            )

        face_res = self.detector.detect_and_crop(image_rgb)
        annotated = draw_face_boxes(image_rgb, face_res)
        face_ratio = face_res.selected_face.area_ratio if face_res.selected_face else 0.0
        quality = assess_image_quality(
            image_rgb,
            crop_rgb=face_res.crop_rgb,
            face_area_ratio=face_ratio,
            thresholds=self.quality_thresholds,
        )

        if face_res.crop_rgb is None or face_res.selected_face is None:
            return ImageAnalysisResult(
                status="NO_FACE",
                message=face_res.message,
                image_rgb=image_rgb,
                annotated_rgb=annotated,
                image_metadata=meta,
                face_result=face_res,
                quality=quality,
                decision=None,
                gradcam=None,
                model_info=model_info,
            )

        if not self.classifier.is_loaded:
            return ImageAnalysisResult(
                status="MODEL_MISSING",
                message=self.classifier.load_error or "Trained model checkpoint is missing.",
                image_rgb=image_rgb,
                annotated_rgb=annotated,
                image_metadata=meta,
                face_result=face_res,
                quality=quality,
                decision=None,
                gradcam=None,
                model_info=model_info,
            )

        pred = self.classifier.predict_crop(face_res.crop_rgb)
        q_warnings = list(quality.warnings)
        if face_res.multiple_faces_detected:
            q_warnings.append(face_res.message)
        if self.classifier.is_smoke_test:
            q_warnings.append(
                "SMOKE-TEST CHECKPOINT: Loaded weights were trained on synthetic smoke-test data "
                "and must NOT be interpreted as real deepfake detection results."
            )

        decision = self.reliability.decide_from_logits(
            logits=pred.logits,
            quality_score=quality.composite_quality_score,
            quality_warnings=q_warnings,
        )

        gradcam_res: GradCAMResult | None = None
        should_save = bool(self.xai_cfg.get("save_explanations", True)) if save_gradcam is None else save_gradcam
        if generate_gradcam and self.explainer is not None:
            save_path = None
            if should_save:
                ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%f")
                stem = Path(meta.get("filename", "image")).stem
                out_dir = resolve_project_path(self.xai_cfg.get("output_dir", str(EXPLANATIONS_DIR)))
                save_path = out_dir / f"gradcam_{stem}_{ts}.png"
            target_cls = 1 if pred.raw_prob_fake >= 0.5 else 0
            gradcam_res = self.explainer.explain(
                face_res.crop_rgb,
                target_class=target_cls,
                device=self.classifier.device,
                save_path=save_path,
            )

        return ImageAnalysisResult(
            status="OK",
            message=decision.explanation,
            image_rgb=image_rgb,
            annotated_rgb=annotated,
            image_metadata=meta,
            face_result=face_res,
            quality=quality,
            decision=decision,
            gradcam=gradcam_res,
            model_info=model_info,
        )

    def analyze_video(
        self,
        video_path: str | Path,
        *,
        frame_interval: int | None = None,
        max_frames: int | None = None,
        aggregation_method: str | None = None,
        min_valid_frames: int | None = None,
        generate_gradcam: bool = True,
        progress_callback: Callable[[float, str], None] | None = None,
    ) -> VideoAnalysisResult:
        """Run full video frame extraction, face detection, aggregation, reliability & Grad-CAM."""
        model_info = self.get_model_status()
        interval = int(frame_interval if frame_interval is not None else self.video_cfg.get("frame_interval", 10))
        cap_frames = int(max_frames if max_frames is not None else self.video_cfg.get("max_frames", 32))
        cap_frames = min(cap_frames, int(self.limits.get("max_video_frames_to_analyze", 120)))
        agg_method = str(aggregation_method or self.video_cfg.get("aggregation_method", "robust"))
        min_valid = int(min_valid_frames if min_valid_frames is not None else self.video_cfg.get("min_valid_face_frames", 3))
        rep_count = int(self.video_cfg.get("representative_frames_count", 4))

        try:
            frames, vmeta, warnings = extract_video_frames(
                video_path,
                frame_interval=interval,
                max_frames=cap_frames,
                max_mb=float(self.limits.get("max_video_mb", 150.0)),
                max_duration_sec=float(self.limits.get("max_video_duration_sec", 180.0)),
                allowed_extensions=set(self.limits.get("allowed_video_extensions", [".mp4", ".avi", ".mov", ".mkv", ".webm"])),
            )
        except VideoValidationError as exc:
            return VideoAnalysisResult(
                status="ERROR",
                message=str(exc),
                video_metadata=None,
                frame_evidence=[],
                aggregation=None,
                decision=None,
                representative_frames=[],
                warnings=[],
                model_info=model_info,
            )

        if self.classifier.is_smoke_test:
            warnings.append(
                "SMOKE-TEST CHECKPOINT: Loaded weights were trained on synthetic smoke-test data "
                "and must NOT be interpreted as real deepfake detection results."
            )

        evidence: list[FrameEvidence] = []
        valid_crops: list[np.ndarray] = []
        valid_probs_raw: list[float] = []
        valid_probs_cal: list[float] = []
        valid_qualities: list[float] = []
        valid_meta: list[tuple[int, float, float]] = []  # (frame_idx, ts, quality)

        total = len(frames)
        for i, fr in enumerate(frames):
            if progress_callback:
                progress_callback((i + 1) / max(1, total), f"Analyzing frame {fr.frame_index} ({i + 1}/{total})")

            det = self.detector.detect_and_crop(fr.image_rgb)
            face_ratio = det.selected_face.area_ratio if det.selected_face else 0.0
            qual = assess_image_quality(
                fr.image_rgb,
                crop_rgb=det.crop_rgb,
                face_area_ratio=face_ratio,
                thresholds=self.quality_thresholds,
            )

            if det.crop_rgb is None or det.selected_face is None:
                evidence.append(
                    FrameEvidence(
                        frame_index=fr.frame_index,
                        timestamp_sec=fr.timestamp_sec,
                        face_detected=False,
                        face_status=det.status,
                        raw_prob_real=None,
                        raw_prob_fake=None,
                        cal_prob_fake=None,
                        quality_score=qual.composite_quality_score,
                        quality_level=qual.quality_level,
                        prediction_status="NO_FACE",
                        note="No face detected in frame.",
                    )
                )
                continue

            if not self.classifier.is_loaded:
                evidence.append(
                    FrameEvidence(
                        frame_index=fr.frame_index,
                        timestamp_sec=fr.timestamp_sec,
                        face_detected=True,
                        face_status=det.status,
                        raw_prob_real=None,
                        raw_prob_fake=None,
                        cal_prob_fake=None,
                        quality_score=qual.composite_quality_score,
                        quality_level=qual.quality_level,
                        prediction_status="MODEL_MISSING",
                        note="Model checkpoint missing.",
                    )
                )
                continue

            pred = self.classifier.predict_crop(det.crop_rgb)
            _, cal_fake = self.scaler.calibrate_single(pred.logits)
            evidence.append(
                FrameEvidence(
                    frame_index=fr.frame_index,
                    timestamp_sec=fr.timestamp_sec,
                    face_detected=True,
                    face_status=det.status,
                    raw_prob_real=round(pred.raw_prob_real, 5),
                    raw_prob_fake=round(pred.raw_prob_fake, 5),
                    cal_prob_fake=round(cal_fake, 5),
                    quality_score=qual.composite_quality_score,
                    quality_level=qual.quality_level,
                    prediction_status="OK",
                    note="Multiple faces detected (largest selected)." if det.multiple_faces_detected else "",
                )
            )
            valid_crops.append(det.crop_rgb)
            valid_probs_raw.append(pred.raw_prob_fake)
            valid_probs_cal.append(cal_fake)
            valid_qualities.append(qual.composite_quality_score)
            valid_meta.append((fr.frame_index, fr.timestamp_sec, qual.composite_quality_score))

        if not self.classifier.is_loaded:
            return VideoAnalysisResult(
                status="MODEL_MISSING",
                message=self.classifier.load_error or "Trained model checkpoint is missing.",
                video_metadata=vmeta,
                frame_evidence=evidence,
                aggregation=None,
                decision=None,
                representative_frames=[],
                warnings=warnings,
                model_info=model_info,
            )

        agg_cal = aggregate_frame_probabilities(
            valid_probs_cal,
            quality_scores=valid_qualities,
            method=agg_method,
            min_valid_frames=min_valid,
            total_frames_analyzed=len(frames),
            trim_ratio=float(self.video_cfg.get("trim_ratio", 0.15)),
            quality_weight_power=float(self.video_cfg.get("quality_weight_power", 1.0)),
        )
        agg_raw = aggregate_frame_probabilities(
            valid_probs_raw,
            quality_scores=valid_qualities,
            method=agg_method,
            min_valid_frames=min_valid,
            total_frames_analyzed=len(frames),
            trim_ratio=float(self.video_cfg.get("trim_ratio", 0.15)),
            quality_weight_power=float(self.video_cfg.get("quality_weight_power", 1.0)),
        )

        if not agg_cal.sufficient_evidence or agg_cal.selected_prob_fake is None or agg_raw.selected_prob_fake is None:
            warnings.append(agg_cal.warning or "Insufficient valid face frames.")
            return VideoAnalysisResult(
                status="INSUFFICIENT_FACES",
                message=agg_cal.warning or "Insufficient valid face frames to classify video.",
                video_metadata=vmeta,
                frame_evidence=evidence,
                aggregation=agg_cal,
                decision=None,
                representative_frames=[],
                warnings=warnings,
                model_info=model_info,
            )

        mean_quality = float(np.mean(valid_qualities)) if valid_qualities else None
        dis = agg_cal.disagreement
        decision = self.reliability.decide_from_probabilities(
            raw_prob_fake=agg_raw.selected_prob_fake,
            cal_prob_fake=agg_cal.selected_prob_fake,
            quality_score=mean_quality,
            frame_std=dis.std_prob_fake if dis else None,
            flip_rate=dis.flip_rate if dis else None,
            valid_frames=agg_cal.n_valid_face_frames,
            quality_warnings=warnings,
        )

        rep_views: list[RepresentativeFrameView] = []
        rep_indices = select_representative_indices(valid_probs_cal, max_count=rep_count)
        for ridx in rep_indices:
            fidx, ts, qs = valid_meta[ridx]
            crop = valid_crops[ridx]
            p_fake = valid_probs_cal[ridx]
            gcam: GradCAMResult | None = None
            if generate_gradcam and self.explainer is not None:
                tgt = 1 if p_fake >= 0.5 else 0
                gcam = self.explainer.explain(
                    crop,
                    target_class=tgt,
                    device=self.classifier.device,
                    save_path=None,
                )
            rep_views.append(
                RepresentativeFrameView(
                    frame_index=fidx,
                    timestamp_sec=ts,
                    prob_fake=round(p_fake, 5),
                    quality_score=round(qs, 4),
                    crop_rgb=crop,
                    gradcam=gcam,
                )
            )

        return VideoAnalysisResult(
            status="OK",
            message=decision.explanation,
            video_metadata=vmeta,
            frame_evidence=evidence,
            aggregation=agg_cal,
            decision=decision,
            representative_frames=rep_views,
            warnings=warnings,
            model_info=model_info,
        )
