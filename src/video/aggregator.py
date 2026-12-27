"""Video-level frame probability aggregation and disagreement analysis.

Compares at least three aggregation policies:
  1. `mean`: Simple arithmetic mean of frame P(FAKE).
  2. `median`: Median of frame P(FAKE), robust to isolated false positives.
  3. `robust`: Quality-weighted trimmed mean (trims extreme tails controlled by
     `trim_ratio`, then weights remaining frames by quality_score^power).
     This prevents a single blurry or mis-cropped frame from dominating the
     video-level verdict.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import numpy as np


@dataclass
class FrameEvidence:
    """Stored evidence for a single analyzed video frame."""

    frame_index: int
    timestamp_sec: float
    face_detected: bool
    face_status: str
    raw_prob_real: float | None
    raw_prob_fake: float | None
    cal_prob_fake: float | None
    quality_score: float | None
    quality_level: str | None
    prediction_status: str          # OK | NO_FACE | MODEL_MISSING | ERROR
    note: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class DisagreementMetrics:
    """Quantitative indicators of frame-to-frame prediction disagreement."""

    n_valid_frames: int
    std_prob_fake: float
    iqr_prob_fake: float
    range_prob_fake: float
    majority_label: str
    flip_rate: float                # fraction of valid frames disagreeing with majority
    entropy_mean: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class AggregationResult:
    """Video-level aggregation output comparing all three methods."""

    selected_method: str
    sufficient_evidence: bool
    n_frames_analyzed: int
    n_valid_face_frames: int
    min_required_frames: int
    mean_prob_fake: float | None
    median_prob_fake: float | None
    robust_prob_fake: float | None
    selected_prob_fake: float | None
    disagreement: DisagreementMetrics | None
    warning: str | None

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        if self.disagreement is not None:
            data["disagreement"] = self.disagreement.to_dict()
        return data


def _binary_entropy(p: np.ndarray) -> np.ndarray:
    eps = 1e-7
    pc = np.clip(p, eps, 1.0 - eps)
    return -(pc * np.log2(pc) + (1.0 - pc) * np.log2(1.0 - pc))


def aggregate_mean(probs_fake: np.ndarray) -> float:
    """Arithmetic mean probability aggregation."""
    return float(np.mean(probs_fake))


def aggregate_median(probs_fake: np.ndarray) -> float:
    """Median probability aggregation."""
    return float(np.median(probs_fake))


def aggregate_robust(
    probs_fake: np.ndarray,
    quality_scores: np.ndarray | None = None,
    trim_ratio: float = 0.15,
    quality_weight_power: float = 1.0,
) -> float:
    """Quality-weighted trimmed mean aggregation.

    1. Pairs each frame's probability with its quality score (defaults to 1.0).
    2. Sorts by probability and trims `trim_ratio` fraction from both tails
       (when enough samples exist to retain at least 1 frame).
    3. Computes weighted average using `max(quality, 0.1) ** power` so poorly
       focused/tiny face crops contribute proportionally less than clear crops.
    """
    p = np.asarray(probs_fake, dtype=np.float64)
    n = len(p)
    if n == 0:
        raise ValueError("Cannot aggregate an empty probability array.")

    if quality_scores is None or len(quality_scores) != n:
        w = np.ones(n, dtype=np.float64)
    else:
        w = np.clip(np.asarray(quality_scores, dtype=np.float64), 0.1, 1.0) ** max(0.0, float(quality_weight_power))

    order = np.argsort(p)
    p_sorted = p[order]
    w_sorted = w[order]

    trim_k = int(np.floor(n * np.clip(trim_ratio, 0.0, 0.4)))
    if trim_k > 0 and (n - 2 * trim_k) >= 1:
        p_trimmed = p_sorted[trim_k : n - trim_k]
        w_trimmed = w_sorted[trim_k : n - trim_k]
    else:
        p_trimmed = p_sorted
        w_trimmed = w_sorted

    weight_sum = float(np.sum(w_trimmed))
    if weight_sum <= 1e-12:
        return float(np.mean(p_trimmed))
    return float(np.sum(p_trimmed * w_trimmed) / weight_sum)


def compute_disagreement(probs_fake: np.ndarray) -> DisagreementMetrics:
    """Compute disagreement indicators across valid frame predictions."""
    p = np.asarray(probs_fake, dtype=np.float64)
    n = len(p)
    std = float(np.std(p))
    q75, q25 = np.percentile(p, [75, 25])
    iqr = float(q75 - q25)
    rng = float(np.max(p) - np.min(p))
    votes = (p >= 0.5).astype(int)
    n_fake = int(np.sum(votes == 1))
    majority = "FAKE" if n_fake >= (n / 2.0) else "REAL"
    maj_val = 1 if majority == "FAKE" else 0
    flip_rate = float(np.mean(votes != maj_val))
    ent_mean = float(np.mean(_binary_entropy(p)))

    return DisagreementMetrics(
        n_valid_frames=n,
        std_prob_fake=round(std, 5),
        iqr_prob_fake=round(iqr, 5),
        range_prob_fake=round(rng, 5),
        majority_label=majority,
        flip_rate=round(flip_rate, 5),
        entropy_mean=round(ent_mean, 5),
    )


def aggregate_frame_probabilities(
    probs_fake: list[float] | np.ndarray,
    *,
    quality_scores: list[float] | np.ndarray | None = None,
    method: str = "robust",
    min_valid_frames: int = 3,
    total_frames_analyzed: int | None = None,
    trim_ratio: float = 0.15,
    quality_weight_power: float = 1.0,
) -> AggregationResult:
    """Aggregate valid frame probabilities and compare mean, median, and robust."""
    p = np.asarray(probs_fake, dtype=np.float64)
    n_valid = len(p)
    n_total = int(total_frames_analyzed) if total_frames_analyzed is not None else n_valid
    sel = method.lower().strip()
    if sel not in ("mean", "median", "robust"):
        sel = "robust"

    if n_valid < min_valid_frames:
        return AggregationResult(
            selected_method=sel,
            sufficient_evidence=False,
            n_frames_analyzed=n_total,
            n_valid_face_frames=n_valid,
            min_required_frames=int(min_valid_frames),
            mean_prob_fake=None,
            median_prob_fake=None,
            robust_prob_fake=None,
            selected_prob_fake=None,
            disagreement=compute_disagreement(p) if n_valid > 0 else None,
            warning=(
                f"Insufficient valid face frames to classify video "
                f"({n_valid} valid / {min_valid_frames} required out of {n_total} analyzed frames)."
            ),
        )

    q = np.asarray(quality_scores, dtype=np.float64) if quality_scores is not None else None
    mean_v = aggregate_mean(p)
    median_v = aggregate_median(p)
    robust_v = aggregate_robust(p, quality_scores=q, trim_ratio=trim_ratio, quality_weight_power=quality_weight_power)

    selected_v = {"mean": mean_v, "median": median_v, "robust": robust_v}[sel]
    disagree = compute_disagreement(p)

    return AggregationResult(
        selected_method=sel,
        sufficient_evidence=True,
        n_frames_analyzed=n_total,
        n_valid_face_frames=n_valid,
        min_required_frames=int(min_valid_frames),
        mean_prob_fake=round(mean_v, 5),
        median_prob_fake=round(median_v, 5),
        robust_prob_fake=round(robust_v, 5),
        selected_prob_fake=round(selected_v, 5),
        disagreement=disagree,
        warning=None,
    )


def select_representative_indices(
    probs_fake: list[float],
    max_count: int = 4,
) -> list[int]:
    """Select diverse representative frame indices (lowest, highest, median-closest)."""
    n = len(probs_fake)
    if n == 0 or max_count <= 0:
        return []
    if n <= max_count:
        return list(range(n))

    arr = np.asarray(probs_fake, dtype=np.float64)
    med = float(np.median(arr))
    candidates = [
        int(np.argmax(arr)),                          # highest P(FAKE)
        int(np.argmin(arr)),                          # lowest P(FAKE)
        int(np.argmin(np.abs(arr - med))),            # median frame
        int(np.argmin(np.abs(arr - 0.5))),            # most uncertain frame
    ]
    unique: list[int] = []
    for idx in candidates:
        if idx not in unique:
            unique.append(idx)
        if len(unique) >= max_count:
            break
    # Fill remaining evenly if needed
    if len(unique) < max_count:
        for idx in np.linspace(0, n - 1, num=n, dtype=int).tolist():
            if idx not in unique:
                unique.append(idx)
            if len(unique) >= max_count:
                break
    return sorted(unique[:max_count])
