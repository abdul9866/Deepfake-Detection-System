"""Publication-quality matplotlib plots generated ONLY from real evaluation data."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import auc, confusion_matrix, roc_curve


def save_confusion_matrix_plot(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    output_path: str | Path,
    title: str = "Confusion Matrix (REAL vs FAKE)",
) -> Path:
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    fig, ax = plt.subplots(figsize=(5.2, 4.4), dpi=140)
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["REAL", "FAKE"],
        yticklabels=["REAL", "FAKE"],
        cbar=False,
        ax=ax,
    )
    ax.set_xlabel("Predicted Label")
    ax.set_ylabel("True Label")
    ax.set_title(title, fontsize=11, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out, dpi=140)
    plt.close(fig)
    return out


def save_roc_curve_plot(
    y_true: np.ndarray,
    probs_fake: np.ndarray,
    output_path: str | Path,
    title: str = "ROC Curve",
) -> Path | None:
    if len(np.unique(y_true)) < 2:
        return None
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fpr, tpr, _ = roc_curve(y_true, probs_fake)
    roc_auc = auc(fpr, tpr)
    fig, ax = plt.subplots(figsize=(5.4, 4.4), dpi=140)
    ax.plot(fpr, tpr, color="#2563eb", lw=2, label=f"ROC curve (AUC = {roc_auc:.4f})")
    ax.plot([0, 1], [0, 1], color="#94a3b8", lw=1.2, linestyle="--", label="Random baseline")
    ax.set_xlim([0.0, 1.0])
    ax.set_ylim([0.0, 1.02])
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title(title, fontsize=11, fontweight="bold")
    ax.legend(loc="lower right")
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(out, dpi=140)
    plt.close(fig)
    return out


def save_training_history_plot(
    history_csv: str | Path,
    output_path: str | Path,
) -> Path | None:
    hist_p = Path(history_csv)
    if not hist_p.exists():
        return None
    df = pd.read_csv(hist_p)
    if df.empty:
        return None
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.0), dpi=140)

    axes[0].plot(df["epoch"], df["train_loss"], marker="o", label="Train Loss")
    axes[0].plot(df["epoch"], df["val_loss"], marker="s", label="Val Loss")
    axes[0].set_title("Loss Curve")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Cross-Entropy Loss")
    axes[0].legend()
    axes[0].grid(alpha=0.25)

    axes[1].plot(df["epoch"], df["train_accuracy"], marker="o", label="Train Acc")
    axes[1].plot(df["epoch"], df["val_accuracy"], marker="s", label="Val Acc")
    axes[1].set_title("Accuracy Curve")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy")
    axes[1].set_ylim([0, 1.02])
    axes[1].legend()
    axes[1].grid(alpha=0.25)

    fig.tight_layout()
    fig.savefig(out, dpi=140)
    plt.close(fig)
    return out


def save_reliability_diagram(
    cal_before: dict[str, Any],
    cal_after: dict[str, Any] | None,
    output_path: str | Path,
) -> Path:
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(5.5, 4.6), dpi=140)
    ax.plot([0, 1], [0, 1], "--", color="#64748b", label="Perfect calibration")

    def _plot_bins(cal: dict[str, Any], label: str, color: str, marker: str) -> None:
        bins = cal.get("bins", [])
        if not bins:
            return
        xs = [b["avg_confidence"] for b in bins]
        ys = [b["avg_accuracy"] for b in bins]
        ax.plot(xs, ys, marker=marker, color=color, lw=1.8, label=f"{label} (ECE={cal.get('ece', 0):.4f})")

    _plot_bins(cal_before, "Uncalibrated", "#ef4444", "o")
    if cal_after is not None:
        _plot_bins(cal_after, "Temperature-Scaled", "#16a34a", "s")

    ax.set_xlim([0.0, 1.0])
    ax.set_ylim([0.0, 1.02])
    ax.set_xlabel("Predicted Confidence")
    ax.set_ylabel("Empirical Accuracy")
    ax.set_title("Reliability Diagram", fontsize=11, fontweight="bold")
    ax.legend(loc="upper left")
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(out, dpi=140)
    plt.close(fig)
    return out


def save_quality_robustness_plot(
    robustness_df: pd.DataFrame,
    output_path: str | Path,
) -> Path | None:
    if robustness_df.empty:
        return None
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(6.8, 4.2), dpi=140)
    x = np.arange(len(robustness_df))
    w = 0.26
    ax.bar(x - w, robustness_df["accuracy"], width=w, label="Accuracy", color="#2563eb")
    ax.bar(x, robustness_df["f1"], width=w, label="F1-Score", color="#0ea5e9")
    auc_vals = robustness_df["roc_auc"].clip(lower=0.0)
    ax.bar(x + w, auc_vals, width=w, label="ROC-AUC", color="#10b981")
    ax.set_xticks(x)
    ax.set_xticklabels(robustness_df["condition"].tolist())
    ax.set_ylim([0, 1.05])
    ax.set_ylabel("Score")
    ax.set_title("Experiment B: Quality Robustness Comparison", fontsize=11, fontweight="bold")
    ax.legend()
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(out, dpi=140)
    plt.close(fig)
    return out


def save_aggregation_comparison_plot(
    agg_df: pd.DataFrame,
    output_path: str | Path,
) -> Path | None:
    if agg_df.empty:
        return None
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(6.0, 4.2), dpi=140)
    x = np.arange(len(agg_df))
    w = 0.26
    ax.bar(x - w, agg_df["accuracy"], width=w, label="Accuracy", color="#6366f1")
    ax.bar(x, agg_df["f1"], width=w, label="F1-Score", color="#8b5cf6")
    ax.bar(x + w, agg_df["roc_auc"].clip(lower=0.0), width=w, label="ROC-AUC", color="#ec4899")
    ax.set_xticks(x)
    ax.set_xticklabels(agg_df["method"].tolist())
    ax.set_ylim([0, 1.05])
    ax.set_ylabel("Score")
    ax.set_title("Experiment C: Video-Level Aggregation Comparison", fontsize=11, fontweight="bold")
    ax.legend()
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(out, dpi=140)
    plt.close(fig)
    return out


def save_selective_prediction_plot(
    sel_result: dict[str, Any],
    output_path: str | Path,
) -> Path | None:
    curve = sel_result.get("curve", [])
    if not curve:
        return None
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    pts = sorted(curve, key=lambda d: d["actual_coverage"])
    covs = [p["actual_coverage"] for p in pts]
    risks = [p["risk"] for p in pts]
    fig, ax = plt.subplots(figsize=(5.8, 4.2), dpi=140)
    ax.plot(covs, risks, marker="o", lw=2.0, color="#dc2626", label=f"Risk (AURC = {sel_result.get('aurc', 0):.4f})")
    ax.set_xlabel("Coverage (fraction of accepted samples)")
    ax.set_ylabel("Selective Risk (error rate)")
    ax.set_xlim([0.35, 1.02])
    ax.set_ylim([0.0, max(0.25, max(risks) + 0.08)])
    ax.set_title("Experiment D: Risk vs. Coverage", fontsize=11, fontweight="bold")
    ax.legend()
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(out, dpi=140)
    plt.close(fig)
    return out
