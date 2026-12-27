"""Reproducible Experiment Suite (Experiments A, B, C, D, E).

Every generated artifact records dataset name, split, model version, seed,
configuration, date, and actual evaluation metrics. Any experiment whose
prerequisites are missing is explicitly marked as 'pending' — never fabricated.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from PIL import Image
from torch.utils.data import DataLoader

from src.evaluation.metrics_plots import (
    save_aggregation_comparison_plot,
    save_confusion_matrix_plot,
    save_quality_robustness_plot,
    save_reliability_diagram,
    save_roc_curve_plot,
    save_selective_prediction_plot,
)
from src.models.trainer import compute_binary_metrics, evaluate_epoch
from src.preprocessing.image_io import apply_controlled_degradation
from src.preprocessing.transforms import preprocess_face_crop
from src.reliability.calibration import TemperatureScaler, compute_calibration_metrics
from src.reliability.engine import evaluate_selective_prediction, fit_thresholds_on_validation
from src.utils.paths import FIGURES_DIR, METRICS_DIR, resolve_project_path
from src.video.aggregator import aggregate_frame_probabilities


def run_experiment_a_baseline(
    model: nn.Module,
    test_loader: DataLoader,
    device: torch.device,
    *,
    dataset_name: str,
    split_name: str,
    model_version: str,
    seed: int,
    config: dict[str, Any],
    metrics_dir: Path = METRICS_DIR,
    figures_dir: Path = FIGURES_DIR,
) -> tuple[dict[str, Any], np.ndarray, np.ndarray, np.ndarray]:
    """Experiment A: Baseline held-out test evaluation."""
    criterion = nn.CrossEntropyLoss()
    loss, metrics, y_true, logits, probs_fake = evaluate_epoch(model, test_loader, criterion, device)
    preds = (probs_fake >= 0.5).astype(int)

    metrics_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    cm_path = save_confusion_matrix_plot(y_true, preds, figures_dir / "confusion_matrix.png")
    roc_path = save_roc_curve_plot(y_true, probs_fake, figures_dir / "roc_curve.png")

    result = {
        "experiment": "A_baseline_detection",
        "status": "completed",
        "dataset_name": dataset_name,
        "dataset_split": split_name,
        "model_version": model_version,
        "seed": seed,
        "date": datetime.now(timezone.utc).isoformat(),
        "n_samples": int(len(y_true)),
        "test_loss": round(loss, 4),
        "metrics": metrics,
        "artifacts": {
            "confusion_matrix": str(cm_path),
            "roc_curve": str(roc_path) if roc_path else None,
        },
        "config": config,
    }
    pd.DataFrame([{"condition": "baseline", "loss": round(loss, 4), **metrics}]).to_csv(
        metrics_dir / "experiment_a_baseline.csv", index=False
    )
    with (metrics_dir / "experiment_a_baseline.json").open("w", encoding="utf-8") as fh:
        json.dump(result, fh, indent=2)
    return result, y_true, logits, probs_fake


def run_experiment_b_quality_robustness(
    model: nn.Module,
    dataset_rgb_samples: list[tuple[np.ndarray, int]],
    device: torch.device,
    *,
    input_size: int = 299,
    conditions: list[str] | None = None,
    dataset_name: str = "unknown",
    split_name: str = "test",
    model_version: str = "1.0.0",
    seed: int = 42,
    metrics_dir: Path = METRICS_DIR,
    figures_dir: Path = FIGURES_DIR,
) -> dict[str, Any]:
    """Experiment B: Evaluate the SAME trained model under controlled degradations."""
    conds = conditions or ["original", "resized", "compressed", "blurred"]
    model.eval()
    rows: list[dict[str, Any]] = []

    for cond in conds:
        y_true: list[int] = []
        y_probs: list[float] = []
        with torch.no_grad():
            for rgb, label in dataset_rgb_samples:
                degraded = apply_controlled_degradation(rgb, cond)
                t = preprocess_face_crop(degraded, input_size=input_size).to(device)
                logits = model(t)[0]
                probs = torch.softmax(logits, dim=0)
                y_true.append(int(label))
                y_probs.append(float(probs[1].item()))
        m = compute_binary_metrics(y_true, y_probs)
        rows.append({"condition": cond, "n_samples": len(y_true), **m})

    df = pd.DataFrame(rows)
    metrics_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)
    csv_path = metrics_dir / "experiment_b_quality_robustness.csv"
    df.to_csv(csv_path, index=False)
    plot_path = save_quality_robustness_plot(df, figures_dir / "quality_robustness.png")

    result = {
        "experiment": "B_quality_robustness",
        "status": "completed",
        "dataset_name": dataset_name,
        "dataset_split": split_name,
        "model_version": model_version,
        "seed": seed,
        "date": datetime.now(timezone.utc).isoformat(),
        "conditions": rows,
        "artifacts": {
            "csv": str(csv_path),
            "plot": str(plot_path) if plot_path else None,
        },
    }
    with (metrics_dir / "experiment_b_quality_robustness.json").open("w", encoding="utf-8") as fh:
        json.dump(result, fh, indent=2)
    return result


def run_experiment_c_video_aggregation(
    video_frame_records: list[dict[str, Any]],
    *,
    dataset_name: str = "unknown",
    split_name: str = "test",
    model_version: str = "1.0.0",
    seed: int = 42,
    trim_ratio: float = 0.15,
    metrics_dir: Path = METRICS_DIR,
    figures_dir: Path = FIGURES_DIR,
) -> dict[str, Any]:
    """Experiment C: Compare mean, median, and robust aggregation on video-level ground truth.

    Each item in video_frame_records has:
      {'video_id': str, 'label': int, 'probs_fake': list[float], 'quality_scores': list[float]}
    """
    if not video_frame_records:
        return {
            "experiment": "C_video_aggregation",
            "status": "pending",
            "reason": "No video-level frame predictions supplied.",
        }

    rows: list[dict[str, Any]] = []
    for method in ("mean", "median", "robust"):
        y_true: list[int] = []
        y_scores: list[float] = []
        for rec in video_frame_records:
            res = aggregate_frame_probabilities(
                rec["probs_fake"],
                quality_scores=rec.get("quality_scores"),
                method=method,
                min_valid_frames=1,
                trim_ratio=trim_ratio,
            )
            if res.selected_prob_fake is not None:
                y_true.append(int(rec["label"]))
                y_scores.append(float(res.selected_prob_fake))
        m = compute_binary_metrics(y_true, y_scores)
        rows.append({"method": method, "n_videos": len(y_true), **m})

    df = pd.DataFrame(rows)
    metrics_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)
    csv_path = metrics_dir / "experiment_c_video_aggregation.csv"
    df.to_csv(csv_path, index=False)
    plot_path = save_aggregation_comparison_plot(df, figures_dir / "video_aggregation.png")

    result = {
        "experiment": "C_video_aggregation",
        "status": "completed",
        "dataset_name": dataset_name,
        "dataset_split": split_name,
        "model_version": model_version,
        "seed": seed,
        "date": datetime.now(timezone.utc).isoformat(),
        "methods": rows,
        "artifacts": {"csv": str(csv_path), "plot": str(plot_path) if plot_path else None},
    }
    with (metrics_dir / "experiment_c_video_aggregation.json").open("w", encoding="utf-8") as fh:
        json.dump(result, fh, indent=2)
    return result


def run_experiment_d_reliability(
    val_logits: np.ndarray,
    val_labels: np.ndarray,
    test_logits: np.ndarray,
    test_labels: np.ndarray,
    *,
    calibration_save_path: str | Path = "models/calibration/temperature_scaling.json",
    n_bins: int = 15,
    target_coverages: list[float] | None = None,
    dataset_name: str = "unknown",
    model_version: str = "1.0.0",
    seed: int = 42,
    metrics_dir: Path = METRICS_DIR,
    figures_dir: Path = FIGURES_DIR,
) -> dict[str, Any]:
    """Experiment D: Temperature scaling, ECE, Brier Score, threshold selection, risk-coverage."""
    raw_scaler = TemperatureScaler(is_fitted=False)
    raw_test_probs = raw_scaler.calibrate_logits(test_logits)[:, 1]
    cal_before = compute_calibration_metrics(test_labels, raw_test_probs, n_bins=n_bins)

    scaler = TemperatureScaler().fit(val_logits, val_labels, split_name="val")
    cal_val_probs = scaler.calibrate_logits(val_logits)[:, 1]
    cal_test_probs = scaler.calibrate_logits(test_logits)[:, 1]
    cal_after = compute_calibration_metrics(test_labels, cal_test_probs, n_bins=n_bins)

    cal_file = scaler.save(calibration_save_path)
    selected_thresholds = fit_thresholds_on_validation(
        val_labels, cal_val_probs, validation_source=f"{dataset_name}:val"
    )
    sel_pred = evaluate_selective_prediction(
        test_labels, cal_test_probs, target_coverages=target_coverages
    )

    metrics_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)
    rel_plot = save_reliability_diagram(cal_before, cal_after, figures_dir / "calibration_diagram.png")
    sel_plot = save_selective_prediction_plot(sel_pred, figures_dir / "selective_prediction.png")

    result = {
        "experiment": "D_reliability_and_calibration",
        "status": "completed",
        "dataset_name": dataset_name,
        "model_version": model_version,
        "seed": seed,
        "date": datetime.now(timezone.utc).isoformat(),
        "temperature": scaler.temperature,
        "calibration_file": str(cal_file),
        "before_calibration": {"ece": cal_before["ece"], "brier_score": cal_before["brier_score"]},
        "after_calibration": {"ece": cal_after["ece"], "brier_score": cal_after["brier_score"]},
        "validation_selected_thresholds": selected_thresholds,
        "selective_prediction": sel_pred,
        "artifacts": {
            "reliability_diagram": str(rel_plot),
            "selective_prediction_plot": str(sel_plot) if sel_plot else None,
        },
    }
    pd.DataFrame(sel_pred["curve"]).to_csv(metrics_dir / "experiment_d_selective_prediction.csv", index=False)
    with (metrics_dir / "experiment_d_reliability.json").open("w", encoding="utf-8") as fh:
        json.dump(result, fh, indent=2)
    return result


def generate_summary_report(
    metrics_dir: Path = METRICS_DIR,
    output_path: str | Path = "reports/evaluation_summary.md",
) -> Path:
    """Compile actual experiment JSON files into a truthful Markdown report."""
    out = resolve_project_path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    exp_files = [
        ("Experiment A — Baseline Detection", metrics_dir / "experiment_a_baseline.json"),
        ("Experiment B — Quality Robustness", metrics_dir / "experiment_b_quality_robustness.json"),
        ("Experiment C — Video-Level Aggregation", metrics_dir / "experiment_c_video_aggregation.json"),
        ("Experiment D — Reliability & Calibration", metrics_dir / "experiment_d_reliability.json"),
        ("Experiment E — Cross-Dataset Generalization", metrics_dir / "experiment_e_cross_dataset.json"),
    ]

    lines = [
        "# Evaluation Summary Report",
        "",
        f"Generated: {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M:%S UTC')}",
        "",
        "> Only actual recorded evaluation outputs are shown below. Pending experiments have not yet been executed on real held-out data.",
        "",
    ]

    for title, path in exp_files:
        lines.append(f"## {title}")
        if not path.exists():
            lines.append("- **Status:** `PENDING` (not yet executed)")
            lines.append("")
            continue
        with path.open("r", encoding="utf-8") as fh:
            data = json.load(fh)
        lines.append(f"- **Status:** `{data.get('status', 'unknown').upper()}`")
        lines.append(f"- **Dataset:** `{data.get('dataset_name', 'unknown')}` | **Split:** `{data.get('dataset_split', 'unknown')}`")
        lines.append(f"- **Date:** `{data.get('date', 'unknown')}` | **Seed:** `{data.get('seed', 'unknown')}`")
        if "metrics" in data:
            lines.append(f"- **Metrics:** `{json.dumps(data['metrics'])}`")
        if "before_calibration" in data:
            lines.append(f"- **Before calibration:** `{json.dumps(data['before_calibration'])}`")
            lines.append(f"- **After calibration (T={data.get('temperature')}):** `{json.dumps(data['after_calibration'])}`")
        lines.append("")

    out.write_text("\n".join(lines), encoding="utf-8")
    return out
