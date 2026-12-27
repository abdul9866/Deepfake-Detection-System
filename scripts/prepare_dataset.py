"""Dataset discovery, validation, and leakage-free split preparation CLI."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.preprocessing.dataset import (
    create_grouped_splits,
    discover_faceforensics,
    discover_generic_image_folders,
    save_validation_report,
)
from src.utils.config import load_config
from src.utils.logging_utils import get_logger
from src.utils.paths import resolve_project_path

logger = get_logger("prepare_dataset")


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Discover dataset files, check integrity, and build leakage-free train/val/test splits."
    )
    parser.add_argument(
        "--mode",
        choices=["auto", "ffpp", "images"],
        default="auto",
        help="Dataset layout to scan (default: auto).",
    )
    parser.add_argument("--data-dir", type=str, default=None, help="Override FaceForensics++ root dir.")
    parser.add_argument("--compression", type=str, default=None, help="FF++ compression (c0, c23, c40).")
    parser.add_argument("--output-csv", type=str, default=None, help="Output CSV split manifest path.")
    parser.add_argument(
        "--report-json",
        type=str,
        default="reports/metrics/dataset_validation_report.json",
        help="Output JSON validation report path.",
    )
    parser.add_argument("--seed", type=int, default=None, help="Random seed for splitting.")
    args = parser.parse_args()

    cfg = load_config("default")
    ds_cfg = cfg["dataset"]
    seed = args.seed if args.seed is not None else int(cfg["project"]["seed"])
    compression = args.compression or ds_cfg.get("compression_level", "c23")
    root_dir = args.data_dir or ds_cfg.get("root_dir", "data/raw/FaceForensics++")
    output_csv = resolve_project_path(args.output_csv or ds_cfg.get("split_csv", "data/splits/ffpp_splits.csv"))

    records = []
    report = {}

    if args.mode in ("auto", "ffpp"):
        records, report = discover_faceforensics(
            root_dir=root_dir,
            compression=compression,
            real_subdir_tpl=ds_cfg.get("real_subdir", "original_sequences/youtube/{compression}/videos"),
            fake_subdirs_tpl=ds_cfg.get("fake_subdirs"),
        )

    if (not records and args.mode == "auto") or args.mode == "images":
        records, report = discover_generic_image_folders(
            real_dir=ds_cfg.get("generic_real_dir", "data/raw/images/real"),
            fake_dir=ds_cfg.get("generic_fake_dir", "data/raw/images/fake"),
        )

    ratios = ds_cfg.get("split_ratios", {"train": 0.72, "val": 0.14, "test": 0.14})
    df = create_grouped_splits(
        records,
        train_ratio=float(ratios.get("train", 0.72)),
        val_ratio=float(ratios.get("val", 0.14)),
        test_ratio=float(ratios.get("test", 0.14)),
        seed=seed,
    )

    report_path = save_validation_report(report, df, args.report_json)

    if df.empty:
        logger.warning(
            "No dataset files were found. Place legally obtained FaceForensics++ videos "
            "under '%s' or images under '%s' / '%s'. See data/README.md for instructions.",
            resolve_project_path(root_dir),
            resolve_project_path(ds_cfg.get("generic_real_dir", "data/raw/images/real")),
            resolve_project_path(ds_cfg.get("generic_fake_dir", "data/raw/images/fake")),
        )
        logger.info("Validation report saved to: %s", report_path)
        return 0

    output_csv.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_csv, index=False)
    logger.info("Saved %d entries across splits to: %s", len(df), output_csv)
    logger.info("Split counts: %s", df["split"].value_counts().to_dict())
    logger.info("Validation report saved to: %s", report_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
