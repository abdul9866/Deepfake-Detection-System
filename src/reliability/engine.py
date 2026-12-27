"""Reliability-aware decision engine, validation threshold selection, and selective prediction.

Clearly separates:
  1. Raw model probability P_raw(FAKE)
  2. Calibrated confidence P_cal(FAKE) (labeled 'uncalibrated' if no scaler fitted)
  3. Final 3-way reliability-aware decision: REAL | FAKE | UNCERTAIN
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from typing import Any

import numpy as np

from src.reliability.calibration import TemperatureScaler


@dataclass
class ReliabilityDecision:
    """Structured final decision emitted by the reliability layer."""

    final_label: str                 # REAL | FAKE | UNCERTAIN
    raw_label: str                   # REAL | FAKE
    raw_prob_real: float
    raw_prob_fake: float
    calibrated_prob_real: float
    calibrated_prob_fake: float
    is_calibrated: bool
    temperature_used: float
    thresholds_validated: bool
    decision_confidence: float
    reliability_status: str          # HIGH | MODERATE | LOW | INSUFFICIENT_EVIDENCE
    abstain_reasons: list[str]
    warnings: list[str]
    explanation: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class ReliabilityEngine:
    """Applies calibrated confidence, quality gates, and video disagreement checks."""

    def __init__(
        self,
        config: dict[str, Any] | None = None,
        scaler: TemperatureScaler | None = None,
    ) -> None:
        cfg = config or {}
        tcfg = cfg.get("thresholds", {})
        vcfg = cfg.get("video_reliability", {})
        qcfg = cfg.get("quality_reliability", {})

        self.is_validated = bool(tcfg.get("is_validated", False))
        self.validation_source = str(tcfg.get("validation_source", "unvalidated_defaults"))
        self.fake_threshold = float(tcfg.get("fake_threshold", 0.65))
        self.real_threshold = float(tcfg.get("real_threshold", 0.35))
        self.min_confidence = float(tcfg.get("min_confidence", 0.65))

        self.max_frame_std = float(vcfg.get("max_frame_std", 0.25))
        self.max_flip_rate = float(vcfg.get("max_flip_rate", 0.35))
        self.min_valid_frames = int(vcfg.get("min_valid_frames", 3))

        self.enforce_quality_gate = bool(qcfg.get("enforce_quality_gate", True))
        self.quality_warning_threshold = float(qcfg.get("quality_warning_threshold", 0.45))
        self.quality_abstain_threshold = float(qcfg.get("quality_abstain_threshold", 0.25))
        self.low_quality_confidence_boost = float(qcfg.get("low_quality_confidence_boost", 0.12))

        self.scaler = scaler or TemperatureScaler()

    def decide_from_probabilities(
        self,
        raw_prob_fake: float,
        *,
        cal_prob_fake: float | None = None,
        quality_score: float | None = None,
        frame_std: float | None = None,
        flip_rate: float | None = None,
        valid_frames: int | None = None,
        quality_warnings: list[str] | None = None,
    ) -> ReliabilityDecision:
        """Apply reliability policy to either a single image or aggregated video score."""
        rp_fake = float(np.clip(raw_prob_fake, 0.0, 1.0))
        rp_real = 1.0 - rp_fake
        raw_label = "FAKE" if rp_fake >= 0.5 else "REAL"

        if cal_prob_fake is not None:
            cp_fake = float(np.clip(cal_prob_fake, 0.0, 1.0))
            is_cal = self.scaler.is_fitted
            temp = self.scaler.temperature if is_cal else 1.0
        else:
            cp_fake = rp_fake
            is_cal = False
            temp = 1.0
        cp_real = 1.0 - cp_fake
        decision_conf = max(cp_fake, cp_real)

        abstain_reasons: list[str] = []
        warnings: list[str] = list(quality_warnings or [])

        if not is_cal:
            warnings.append(
                "Confidence is UNCALIBRATED (temperature scaling has not been fitted on validation data)."
            )
        if not self.is_validated:
            warnings.append(
                "Decision thresholds are DEFAULT placeholders (not yet validated on a held-out validation set)."
            )

        # Video frame-count check
        if valid_frames is not None and valid_frames < self.min_valid_frames:
            abstain_reasons.append(
                f"Insufficient valid face frames ({valid_frames} < {self.min_valid_frames} required)."
            )

        # Frame disagreement check
        if frame_std is not None and frame_std > self.max_frame_std:
            abstain_reasons.append(
                f"High frame prediction disagreement (std={frame_std:.3f} > {self.max_frame_std:.3f})."
            )
        if flip_rate is not None and flip_rate > self.max_flip_rate:
            abstain_reasons.append(
                f"Inconsistent frame-level votes (flip rate={flip_rate:.2f} > {self.max_flip_rate:.2f})."
            )

        # Quality-aware reliability gating (NEVER labels low quality as FAKE!)
        required_conf = self.min_confidence
        if quality_score is not None:
            if quality_score < self.quality_abstain_threshold:
                if self.enforce_quality_gate:
                    abstain_reasons.append(
                        f"Very low image/face quality score ({quality_score:.2f} < {self.quality_abstain_threshold:.2f}). "
                        "Note: low quality lowers reliability, it does NOT indicate manipulation."
                    )
                else:
                    warnings.append(f"Very low quality score ({quality_score:.2f}). Interpret with caution.")
            elif quality_score < self.quality_warning_threshold:
                warnings.append(
                    f"Low image/face quality score ({quality_score:.2f}). Higher confidence required for a definitive label."
                )
                if self.enforce_quality_gate:
                    required_conf = min(0.95, self.min_confidence + self.low_quality_confidence_boost)

        # Probability abstention band
        if cp_fake >= self.fake_threshold and decision_conf >= required_conf:
            candidate = "FAKE"
        elif cp_fake <= self.real_threshold and decision_conf >= required_conf:
            candidate = "REAL"
        else:
            candidate = "UNCERTAIN"
            abstain_reasons.append(
                f"Probability P(FAKE)={cp_fake:.3f} (confidence={decision_conf:.3f}) falls in the "
                f"uncertainty band or below required confidence ({required_conf:.2f})."
            )

        final_label = "UNCERTAIN" if abstain_reasons else candidate

        if valid_frames is not None and valid_frames < self.min_valid_frames:
            rel_status = "INSUFFICIENT_EVIDENCE"
        elif final_label == "UNCERTAIN":
            rel_status = "LOW"
        elif warnings:
            rel_status = "MODERATE"
        else:
            rel_status = "HIGH"

        conf_tag = "calibrated" if is_cal else "uncalibrated"
        if final_label == "UNCERTAIN":
            explanation = (
                f"Decision: UNCERTAIN. The system abstained from emitting a definitive REAL/FAKE "
                f"verdict ({conf_tag} P(FAKE)={cp_fake:.3f}). Reasons: "
                + " ".join(abstain_reasons)
            )
        else:
            explanation = (
                f"Decision: {final_label} ({conf_tag} confidence={decision_conf:.1%}, "
                f"P(REAL)={cp_real:.3f}, P(FAKE)={cp_fake:.3f}). "
                f"Passed reliability gates (thresholds validated={self.is_validated})."
            )

        return ReliabilityDecision(
            final_label=final_label,
            raw_label=raw_label,
            raw_prob_real=round(rp_real, 5),
            raw_prob_fake=round(rp_fake, 5),
            calibrated_prob_real=round(cp_real, 5),
            calibrated_prob_fake=round(cp_fake, 5),
            is_calibrated=is_cal,
            temperature_used=round(temp, 5),
            thresholds_validated=self.is_validated,
            decision_confidence=round(decision_conf, 5),
            reliability_status=rel_status,
            abstain_reasons=abstain_reasons,
            warnings=warnings,
            explanation=explanation,
        )

    def decide_from_logits(
        self,
        logits: np.ndarray,
        **kwargs: Any,
    ) -> ReliabilityDecision:
        """Compute raw and calibrated probabilities from logits, then emit decision."""
        raw_probs = TemperatureScaler(is_fitted=False).calibrate_logits(
            np.asarray(logits).reshape(1, -1)
        )[0]
        _, cal_fake = self.scaler.calibrate_single(logits)
        return self.decide_from_probabilities(
            raw_prob_fake=float(raw_probs[1]),
            cal_prob_fake=float(cal_fake),
            **kwargs,
        )


def evaluate_selective_prediction(
    y_true: np.ndarray,
    probs_fake: np.ndarray,
    target_coverages: list[float] | None = None,
) -> dict[str, Any]:
    """Compute risk-versus-coverage curve for selective prediction (Experiment D).

    Risk is defined as the error rate (1 - accuracy) among accepted samples.
    """
    yt = np.asarray(y_true, dtype=int)
    pf = np.clip(np.asarray(probs_fake, dtype=np.float64), 0.0, 1.0)
    if len(yt) == 0:
        return {"curve": [], "aurc": 0.0}

    preds = (pf >= 0.5).astype(int)
    confs = np.where(preds == 1, pf, 1.0 - pf)
    errors = (preds != yt).astype(np.float64)

    order = np.argsort(-confs)  # highest confidence first
    coverages = target_coverages or [1.0, 0.9, 0.8, 0.7, 0.6, 0.5, 0.4]
    curve: list[dict[str, float]] = []

    for cov in sorted(coverages, reverse=True):
        cov_c = float(np.clip(cov, 0.05, 1.0))
        k = max(1, int(round(len(yt) * cov_c)))
        sel = order[:k]
        risk = float(np.mean(errors[sel]))
        acc = 1.0 - risk
        min_conf = float(np.min(confs[sel]))
        curve.append(
            {
                "target_coverage": round(cov_c, 3),
                "actual_coverage": round(k / len(yt), 4),
                "n_accepted": int(k),
                "accuracy": round(acc, 4),
                "risk": round(risk, 4),
                "min_confidence_threshold": round(min_conf, 4),
            }
        )

    # Approximate Area Under Risk-Coverage curve (lower is better)
    cov_arr = np.array([pt["actual_coverage"] for pt in sorted(curve, key=lambda x: x["actual_coverage"])])
    risk_arr = np.array([pt["risk"] for pt in sorted(curve, key=lambda x: x["actual_coverage"])])
    aurc = float(np.trapezoid(risk_arr, cov_arr)) if hasattr(np, "trapezoid") else float(np.trapz(risk_arr, cov_arr))
    return {"curve": curve, "aurc": round(aurc, 5)}


def fit_thresholds_on_validation(
    y_val: np.ndarray,
    cal_probs_fake_val: np.ndarray,
    target_error_rate: float = 0.05,
    min_coverage: float = 0.50,
    validation_source: str = "validation_split",
) -> dict[str, Any]:
    """Select REAL/FAKE confidence threshold from held-out validation data."""
    yt = np.asarray(y_val, dtype=int)
    pf = np.clip(np.asarray(cal_probs_fake_val, dtype=np.float64), 0.0, 1.0)
    preds = (pf >= 0.5).astype(int)
    confs = np.where(preds == 1, pf, 1.0 - pf)

    best_thresh = 0.65
    best_cov = 0.0
    best_err = 1.0

    for th in np.linspace(0.50, 0.95, 46):
        mask = confs >= th
        cov = float(np.mean(mask))
        if cov < min_coverage:
            continue
        err = float(np.mean(preds[mask] != yt[mask])) if mask.any() else 1.0
        if err <= target_error_rate and cov >= best_cov:
            best_thresh = float(th)
            best_cov = cov
            best_err = err

    return {
        "is_validated": True,
        "validation_source": validation_source,
        "validation_date": datetime.now(timezone.utc).isoformat(),
        "fake_threshold": round(best_thresh, 4),
        "real_threshold": round(1.0 - best_thresh, 4),
        "min_confidence": round(best_thresh, 4),
        "validation_coverage_at_threshold": round(best_cov, 4),
        "validation_error_at_threshold": round(best_err, 4),
        "target_error_rate": target_error_rate,
    }
