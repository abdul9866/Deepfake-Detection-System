"""Temperature scaling calibration and calibration evaluation metrics.

Implements:
  - Post-hoc Temperature Scaling (Guo et al., ICML 2017) fitted via NLL on validation logits.
  - Expected Calibration Error (ECE).
  - Brier Score.
  - Reliability diagram bin data.
  - Save/load calibration JSON.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
from scipy.optimize import minimize_scalar

from src.utils.paths import resolve_project_path


def softmax_np(logits: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    """Numerically stable temperature-scaled softmax over the last axis."""
    t = max(1e-4, float(temperature))
    scaled = np.asarray(logits, dtype=np.float64) / t
    shifted = scaled - np.max(scaled, axis=-1, keepdims=True)
    exp = np.exp(shifted)
    return exp / np.sum(exp, axis=-1, keepdims=True)


def negative_log_likelihood(logits: np.ndarray, labels: np.ndarray, temperature: float) -> float:
    """Compute mean NLL for binary/multi-class logits at a given temperature."""
    probs = softmax_np(logits, temperature)
    y = np.asarray(labels, dtype=int)
    eps = 1e-12
    chosen = np.clip(probs[np.arange(len(y)), y], eps, 1.0)
    return float(-np.mean(np.log(chosen)))


@dataclass
class TemperatureScaler:
    """Stores and applies a post-hoc temperature scaling factor."""

    temperature: float = 1.0
    is_fitted: bool = False
    fitted_on_split: str = "unfitted"
    n_samples: int = 0
    nll_before: float | None = None
    nll_after: float | None = None
    fitted_at: str | None = None

    def fit(
        self,
        val_logits: np.ndarray,
        val_labels: np.ndarray,
        split_name: str = "val",
    ) -> "TemperatureScaler":
        """Fit optimal temperature T > 0 on held-out validation logits."""
        logits = np.asarray(val_logits, dtype=np.float64)
        labels = np.asarray(val_labels, dtype=int)
        if logits.ndim != 2 or len(logits) != len(labels) or len(logits) < 4:
            raise ValueError("Need at least 4 validation logits aligned with labels to fit temperature.")

        nll_before = negative_log_likelihood(logits, labels, 1.0)
        res = minimize_scalar(
            lambda t: negative_log_likelihood(logits, labels, t),
            bounds=(0.1, 10.0),
            method="bounded",
        )
        opt_t = float(res.x) if res.success else 1.0
        nll_after = negative_log_likelihood(logits, labels, opt_t)

        # Only adopt if it improves or matches NLL
        if nll_after <= nll_before + 1e-7:
            self.temperature = round(opt_t, 5)
            self.nll_after = round(nll_after, 5)
        else:
            self.temperature = 1.0
            self.nll_after = round(nll_before, 5)

        self.is_fitted = True
        self.fitted_on_split = split_name
        self.n_samples = int(len(labels))
        self.nll_before = round(nll_before, 5)
        self.fitted_at = datetime.now(timezone.utc).isoformat()
        return self

    def calibrate_logits(self, logits: np.ndarray) -> np.ndarray:
        """Apply temperature scaling to logits and return calibrated probabilities."""
        return softmax_np(logits, self.temperature if self.is_fitted else 1.0)

    def calibrate_single(self, logits: np.ndarray) -> tuple[float, float]:
        """Return (cal_prob_real, cal_prob_fake) for a single sample's logits."""
        probs = self.calibrate_logits(np.asarray(logits).reshape(1, -1))[0]
        return float(probs[0]), float(probs[1])

    def save(self, path: str | Path) -> Path:
        out = resolve_project_path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        with out.open("w", encoding="utf-8") as fh:
            json.dump(asdict(self), fh, indent=2)
        return out

    @classmethod
    def load(cls, path: str | Path, default_temperature: float = 1.0) -> "TemperatureScaler":
        p = resolve_project_path(path)
        if not p.exists():
            return cls(temperature=default_temperature, is_fitted=False, fitted_on_split="missing_file")
        with p.open("r", encoding="utf-8") as fh:
            data = json.load(fh)
        return cls(
            temperature=float(data.get("temperature", default_temperature)),
            is_fitted=bool(data.get("is_fitted", False)),
            fitted_on_split=str(data.get("fitted_on_split", "unknown")),
            n_samples=int(data.get("n_samples", 0)),
            nll_before=data.get("nll_before"),
            nll_after=data.get("nll_after"),
            fitted_at=data.get("fitted_at"),
        )


def compute_calibration_metrics(
    y_true: np.ndarray,
    probs_fake: np.ndarray,
    n_bins: int = 15,
) -> dict[str, Any]:
    """Compute ECE, Brier score, and reliability diagram bin statistics."""
    yt = np.asarray(y_true, dtype=int)
    pf = np.clip(np.asarray(probs_fake, dtype=np.float64), 0.0, 1.0)
    if len(yt) == 0:
        return {"ece": 0.0, "brier_score": 0.0, "n_bins": n_bins, "bins": []}

    # Brier score for binary positive class (FAKE)
    brier = float(np.mean((pf - yt) ** 2))

    # Confidence / accuracy ECE across predicted class
    preds = (pf >= 0.5).astype(int)
    confs = np.where(preds == 1, pf, 1.0 - pf)
    accs = (preds == yt).astype(np.float64)

    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    bins_data: list[dict[str, float]] = []

    for i in range(n_bins):
        low, high = edges[i], edges[i + 1]
        if i == n_bins - 1:
            mask = (confs >= low) & (confs <= high)
        else:
            mask = (confs >= low) & (confs < high)
        count = int(np.sum(mask))
        if count > 0:
            bin_acc = float(np.mean(accs[mask]))
            bin_conf = float(np.mean(confs[mask]))
            gap = abs(bin_acc - bin_conf)
            ece += (count / len(yt)) * gap
            bins_data.append(
                {
                    "bin_low": round(float(low), 3),
                    "bin_high": round(float(high), 3),
                    "count": count,
                    "avg_confidence": round(bin_conf, 4),
                    "avg_accuracy": round(bin_acc, 4),
                    "gap": round(gap, 4),
                }
            )

    return {
        "ece": round(float(ece), 5),
        "brier_score": round(brier, 5),
        "n_bins": n_bins,
        "bins": bins_data,
    }
