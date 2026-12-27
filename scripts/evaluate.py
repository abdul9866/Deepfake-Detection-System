"""Evaluation CLI running Experiments A-D on held-out validation/test splits."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch.nn as nn
from torch.utils.data import DataLoader

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.evaluation.experiments import (
    generate_summary_report,
    run_experiment_a_baseline,
    run_experiment_b_quality_robustness,
    run_experiment_d_reliability,
)
from src.models.inference import DeepfakeClassifier
from src.models.trainer import evaluate_epoch
from src.preprocessing.dataset import ManifestFrameDataset
from src.preprocessing.transforms import build_inference_transform
from src.utils.config import load_all_configs
from src.utils.logging_utils import get_logger
from src.utils.paths import resolve_project_path

logger = get_logger("evaluate")


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate trained checkpoint on held-out splits.")
    parser.add_argument("--checkpoint", type=str, default=None, help="Path to trained checkpoint.")
    parser.add_argument("--manifest", type=str, default=None, help="Path to split CSV manifest.")
    parser.add_argument("--batch-size", type=int, default=16, help="Evaluation batch size.")
    parser.add_argument("--max-degradation-samples", type=int, default=60, help="Cap for Exp B image degradation.")
    parser.add_argument("--report-only", action="store_true", help="Only regenerate Markdown summary from existing JSONs.")
    args = parser.parse_args()

    if args.report_only:
        out = generate_summary_report()
        logger.info("Summary report generated at %s", out)
        return 0

    cfgs = load_all_configs()
    ckpt_path = resolve_project_path(args.checkpoint or cfgs["inference"]["model"]["checkpoint_path"])
    manifest_path = resolve_project_path(args.manifest or cfgs["default"]["dataset"]["split_csv"])

    if not ckpt_path.exists():
        logger.error("Checkpoint not found at '%s'. Cannot run real evaluation.", ckpt_path)
        generate_summary_report()
        return 1
    if not manifest_path.exists():
        logger.error("Split manifest not found at '%s'. Run scripts/prepare_dataset.py first.", manifest_path)
        generate_summary_report()
        return 1

    clf = DeepfakeClassifier(checkpoint_path=ckpt_path, device=cfgs["default"]["hardware"]["device"])
    if not clf.is_loaded or clf.model is None:
        logger.error("Failed to load model: %s", clf.load_error)
        return 1

    df = pd.read_csv(manifest_path)
    val_df = df[df["split"] == "val"].reset_index(drop=True)
    test_df = df[df["split"] == "test"].reset_index(drop=True)
    if val_df.empty or test_df.empty:
        logger.error("Manifest must contain non-empty 'val' and 'test' splits.")
        return 1

    tfm = build_inference_transform(input_size=clf.input_size)
    crop_scale = float(cfgs["default"]["preprocessing"]["face_crop_scale"])
    val_ds = ManifestFrameDataset(val_df, transform=tfm, crop_scale=crop_scale)
    test_ds = ManifestFrameDataset(test_df, transform=tfm, crop_scale=crop_scale)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=0)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False, num_workers=0)

    dataset_name = str(cfgs["default"]["dataset"]["name"])
    model_version = str(cfgs["default"]["project"]["version"])
    seed = int(cfgs["default"]["project"]["seed"])

    exp_a, y_test, test_logits, _ = run_experiment_a_baseline(
        clf.model,
        test_loader,
        clf.device,
        dataset_name=dataset_name,
        split_name="test",
        model_version=model_version,
        seed=seed,
        config={"checkpoint": str(ckpt_path), "manifest": str(manifest_path)},
    )
    logger.info("Experiment A complete: %s", exp_a["metrics"])

    # Validation logits for Experiment D (temperature scaling & threshold fitting)
    _, _, y_val, val_logits, _ = evaluate_epoch(clf.model, val_loader, nn.CrossEntropyLoss(), clf.device)
    if len(y_val) >= 4 and len(y_test) >= 4:
        exp_d = run_experiment_d_reliability(
            val_logits,
            y_val,
            test_logits,
            y_test,
            calibration_save_path=cfgs["inference"]["model"]["calibration_path"],
            n_bins=int(cfgs["reliability"]["calibration"].get("n_bins", 15)),
            target_coverages=cfgs["reliability"]["selective_prediction"].get("target_coverages"),
            dataset_name=dataset_name,
            model_version=model_version,
            seed=seed,
        )
        logger.info("Experiment D complete: T=%.4f, ECE before=%.4f after=%.4f",
                    exp_d["temperature"], exp_d["before_calibration"]["ece"], exp_d["after_calibration"]["ece"])

    # Experiment B on up to max_degradation_samples test frames
    rgb_samples: list[tuple[np.ndarray, int]] = []
    for item in test_ds.samples[: args.max_degradation_samples]:
        rgb = test_ds._load_rgb(item)
        rgb_samples.append((rgb, int(item["label"])))
    if rgb_samples:
        exp_b = run_experiment_b_quality_robustness(
            clf.model,
            rgb_samples,
            clf.device,
            input_size=clf.input_size,
            dataset_name=dataset_name,
            split_name="test",
            model_version=model_version,
            seed=seed,
        )
        logger.info("Experiment B complete: %d conditions evaluated.", len(exp_b["conditions"]))

    report_path = generate_summary_report()
    logger.info("Summary report written to: %s", report_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
