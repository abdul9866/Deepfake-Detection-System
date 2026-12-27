"""Training CLI for XceptionNet (supports real dataset CSV manifests and labeled smoke-test mode)."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd
from torch.utils.data import DataLoader

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.evaluation.metrics_plots import save_training_history_plot
from src.models.factory import build_model
from src.models.trainer import train_model
from src.preprocessing.dataset import ManifestFrameDataset, SyntheticSmokeDataset
from src.preprocessing.transforms import build_inference_transform, build_train_transform
from src.utils.config import load_config
from src.utils.logging_utils import get_logger
from src.utils.paths import FIGURES_DIR, resolve_project_path

logger = get_logger("train")


def main() -> int:
    parser = argparse.ArgumentParser(description="Train XceptionNet deepfake detector.")
    parser.add_argument("--manifest", type=str, default=None, help="Path to split CSV manifest.")
    parser.add_argument("--architecture", type=str, default=None, help="xception or simple_cnn.")
    parser.add_argument("--epochs", type=int, default=None, help="Override total training epochs.")
    parser.add_argument("--batch-size", type=int, default=None, help="Override batch size.")
    parser.add_argument("--resume", type=str, default=None, help="Path to checkpoint to resume from.")
    parser.add_argument(
        "--smoke-test",
        action="store_true",
        help="Run clearly labeled synthetic pipeline smoke test (NOT real model training).",
    )
    args = parser.parse_args()

    default_cfg = load_config("default")
    train_cfg = load_config("training")
    merged = {**default_cfg, **train_cfg}

    arch = args.architecture or train_cfg["model"].get("architecture", "xception")
    input_size = int(default_cfg["preprocessing"].get("input_size", 299))
    num_classes = int(train_cfg["model"].get("num_classes", 2))
    dropout = float(train_cfg["model"].get("dropout", 0.5))

    if args.smoke_test:
        logger.warning(
            "Running SMOKE-TEST mode using synthetic noise tensors. "
            "This verifies pipeline plumbing ONLY and must NEVER be cited as detection accuracy."
        )
        scfg = train_cfg.get("smoke_test", {})
        img_sz = int(scfg.get("image_size", input_size))
        n_cls = int(scfg.get("num_samples_per_class", 8))
        bs = int(args.batch_size or scfg.get("batch_size", 4))
        merged["training"] = {
            **train_cfg["training"],
            "epochs": int(args.epochs or scfg.get("epochs", 2)),
            "freeze_backbone_epochs": int(scfg.get("freeze_backbone_epochs", 1)),
            "batch_size": bs,
        }
        train_ds = SyntheticSmokeDataset(num_samples_per_class=n_cls, image_size=img_sz, seed=42)
        val_ds = SyntheticSmokeDataset(num_samples_per_class=max(4, n_cls // 2), image_size=img_sz, seed=99)
        train_loader = DataLoader(train_ds, batch_size=bs, shuffle=True, num_workers=0)
        val_loader = DataLoader(val_ds, batch_size=bs, shuffle=False, num_workers=0)
        model, model_meta = build_model(architecture=arch, num_classes=num_classes, dropout=dropout, pretrained=False)
        logger.info("Initialized model: %s", model_meta)
        summary = train_model(
            model,
            train_loader,
            val_loader,
            merged,
            architecture=arch,
            input_size=img_sz,
            save_dir=train_cfg["checkpointing"]["save_dir"],
            filename_prefix=f"{arch}_smoketest",
            is_smoke_test=True,
            trained_on_dataset="SYNTHETIC_SMOKE_TEST",
        )
        save_training_history_plot(summary["history_csv"], FIGURES_DIR / "training_history_smoketest.png")
        logger.info("Smoke-test finished: %s", summary)
        return 0

    manifest_path = resolve_project_path(args.manifest or default_cfg["dataset"]["split_csv"])
    if not manifest_path.exists():
        logger.error(
            "Split manifest not found at '%s'. Run 'python scripts/prepare_dataset.py' first "
            "after placing legally obtained data in data/raw/, or pass --smoke-test to verify "
            "the pipeline synthetically.",
            manifest_path,
        )
        return 1

    df = pd.read_csv(manifest_path)
    train_df = df[df["split"] == "train"].reset_index(drop=True)
    val_df = df[df["split"] == "val"].reset_index(drop=True)
    if train_df.empty or val_df.empty:
        logger.error("Manifest must contain non-empty 'train' and 'val' splits. Refusing to train/eval on same split.")
        return 1

    bs = int(args.batch_size or train_cfg["training"].get("batch_size", 16))
    val_bs = int(train_cfg["training"].get("val_batch_size", bs))
    if args.epochs is not None:
        merged["training"]["epochs"] = int(args.epochs)

    train_tfm = build_train_transform(input_size=input_size, aug_cfg=train_cfg.get("augmentation"))
    val_tfm = build_inference_transform(input_size=input_size)
    crop_scale = float(default_cfg["preprocessing"].get("face_crop_scale", 1.3))

    train_ds = ManifestFrameDataset(
        train_df,
        transform=train_tfm,
        frames_per_video=int(train_cfg["training"].get("frames_per_video_train", 10)),
        crop_scale=crop_scale,
    )
    val_ds = ManifestFrameDataset(
        val_df,
        transform=val_tfm,
        frames_per_video=int(train_cfg["training"].get("frames_per_video_val", 8)),
        crop_scale=crop_scale,
    )
    num_workers = int(default_cfg["hardware"].get("num_workers", 0))
    train_loader = DataLoader(train_ds, batch_size=bs, shuffle=True, num_workers=num_workers)
    val_loader = DataLoader(val_ds, batch_size=val_bs, shuffle=False, num_workers=num_workers)

    model, model_meta = build_model(
        architecture=arch,
        num_classes=num_classes,
        dropout=dropout,
        pretrained=bool(train_cfg["model"].get("pretrained", False)),
        pretrained_weights_path=train_cfg["model"].get("pretrained_weights_path") or None,
    )
    logger.info("Initialized model: %s", model_meta)
    summary = train_model(
        model,
        train_loader,
        val_loader,
        merged,
        architecture=arch,
        input_size=input_size,
        save_dir=train_cfg["checkpointing"]["save_dir"],
        filename_prefix=train_cfg["checkpointing"].get("filename_prefix", "xception_ffpp"),
        is_smoke_test=False,
        trained_on_dataset=str(default_cfg["dataset"].get("name", "FaceForensics++")),
        resume_from=args.resume or train_cfg["training"].get("resume_from") or None,
    )
    save_training_history_plot(summary["history_csv"], FIGURES_DIR / "training_history.png")
    logger.info("Training completed. Summary: %s", summary)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
