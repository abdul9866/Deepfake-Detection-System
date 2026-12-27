"""Dataset discovery, leakage-free video-level splitting, and PyTorch Datasets.

Supports:
  1. FaceForensics++ official directory structure (c0/c23/c40 + 4 manipulations).
  2. Generic flat image folders (data/raw/images/real, data/raw/images/fake).
  3. Optional Celeb-DF / DFDC CSV manifests using the same split CSV schema.
  4. Clearly labeled SyntheticSmokeDataset for pipeline verification only.
"""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any, Callable

import cv2
import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset

from src.preprocessing.face_detection import FaceDetector
from src.utils.paths import resolve_project_path
from src.utils.validation import DEFAULT_IMAGE_EXTS, DEFAULT_VIDEO_EXTS

SPLIT_COLUMNS = [
    "sample_path",
    "label",          # 0 = REAL, 1 = FAKE
    "label_name",     # REAL | FAKE
    "category",       # Pristine | DeepFakes | Face2Face | FaceSwap | NeuralTextures | Custom
    "source_id",      # Original video ID for leakage-free grouping
    "media_type",     # image | video
    "compression",    # c0 | c23 | c40 | unknown
    "dataset_name",
    "split",          # train | val | test
]


def _extract_ffpp_source_id(stem: str) -> str:
    """Extract original source video ID from FaceForensics++ naming (e.g., '000_003' -> '000')."""
    if "_" in stem:
        parts = stem.split("_")
        if parts[0].isdigit():
            return parts[0]
    return stem


def discover_faceforensics(
    root_dir: str | Path,
    compression: str = "c23",
    real_subdir_tpl: str = "original_sequences/youtube/{compression}/videos",
    fake_subdirs_tpl: dict[str, str] | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Scan a FaceForensics++ directory tree without assuming files exist."""
    root = resolve_project_path(root_dir)
    fake_tpls = fake_subdirs_tpl or {
        "DeepFakes": "manipulated_sequences/Deepfakes/{compression}/videos",
        "Face2Face": "manipulated_sequences/Face2Face/{compression}/videos",
        "FaceSwap": "manipulated_sequences/FaceSwap/{compression}/videos",
        "NeuralTextures": "manipulated_sequences/NeuralTextures/{compression}/videos",
    }

    records: list[dict[str, Any]] = []
    report: dict[str, Any] = {
        "dataset_name": "FaceForensics++",
        "root_dir": str(root),
        "root_exists": root.exists(),
        "compression": compression,
        "categories_found": {},
        "total_files": 0,
        "identity_separation_note": (
            "Grouped by original video ID (e.g., '000' from '000_003.mp4'). "
            "If dataset lacks subject-level identity metadata, different videos "
            "could potentially feature the same individual."
        ),
    }

    if not root.exists():
        return records, report

    # Real videos
    real_dir = root / real_subdir_tpl.format(compression=compression)
    real_count = 0
    if real_dir.exists():
        for p in sorted(real_dir.iterdir()):
            if p.is_file() and p.suffix.lower() in DEFAULT_VIDEO_EXTS:
                records.append(
                    {
                        "sample_path": str(p.resolve()),
                        "label": 0,
                        "label_name": "REAL",
                        "category": "Pristine",
                        "source_id": _extract_ffpp_source_id(p.stem),
                        "media_type": "video",
                        "compression": compression,
                        "dataset_name": "FaceForensics++",
                    }
                )
                real_count += 1
    report["categories_found"]["Pristine"] = real_count

    # Fake manipulation categories
    for category, tpl in fake_tpls.items():
        cdir = root / tpl.format(compression=compression)
        ccount = 0
        if cdir.exists():
            for p in sorted(cdir.iterdir()):
                if p.is_file() and p.suffix.lower() in DEFAULT_VIDEO_EXTS:
                    records.append(
                        {
                            "sample_path": str(p.resolve()),
                            "label": 1,
                            "label_name": "FAKE",
                            "category": category,
                            "source_id": _extract_ffpp_source_id(p.stem),
                            "media_type": "video",
                            "compression": compression,
                            "dataset_name": "FaceForensics++",
                        }
                    )
                    ccount += 1
        report["categories_found"][category] = ccount

    report["total_files"] = len(records)
    return records, report


def discover_generic_image_folders(
    real_dir: str | Path,
    fake_dir: str | Path,
    dataset_name: str = "CustomImages",
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Scan generic real/fake image folders."""
    rdir = resolve_project_path(real_dir)
    fdir = resolve_project_path(fake_dir)
    records: list[dict[str, Any]] = []

    def _scan(folder: Path, label: int, label_name: str) -> int:
        if not folder.exists():
            return 0
        cnt = 0
        for p in sorted(folder.rglob("*")):
            if p.is_file() and p.suffix.lower() in DEFAULT_IMAGE_EXTS:
                # If images live inside video-named subfolders, use parent folder as source_id
                source_id = p.parent.name if p.parent != folder else p.stem
                records.append(
                    {
                        "sample_path": str(p.resolve()),
                        "label": label,
                        "label_name": label_name,
                        "category": "Pristine" if label == 0 else "Manipulated",
                        "source_id": f"{label_name}_{source_id}",
                        "media_type": "image",
                        "compression": "unknown",
                        "dataset_name": dataset_name,
                    }
                )
                cnt += 1
        return cnt

    real_cnt = _scan(rdir, 0, "REAL")
    fake_cnt = _scan(fdir, 1, "FAKE")
    report = {
        "dataset_name": dataset_name,
        "real_dir": str(rdir),
        "fake_dir": str(fdir),
        "categories_found": {"Pristine": real_cnt, "Manipulated": fake_cnt},
        "total_files": len(records),
        "identity_separation_note": (
            "Grouped by subfolder name if present, else by file stem. "
            "Verify manually that images from the same video/identity are grouped "
            "under the same subfolder to prevent data leakage."
        ),
    }
    return records, report


def create_grouped_splits(
    records: list[dict[str, Any]],
    train_ratio: float = 0.72,
    val_ratio: float = 0.14,
    test_ratio: float = 0.14,
    seed: int = 42,
) -> pd.DataFrame:
    """Split records by source_id to prevent video/frame leakage across splits."""
    if not records:
        return pd.DataFrame(columns=SPLIT_COLUMNS)

    total_ratio = train_ratio + val_ratio + test_ratio
    if abs(total_ratio - 1.0) > 1e-4:
        raise ValueError(f"Split ratios must sum to 1.0, got {total_ratio:.4f}")

    df = pd.DataFrame(records)
    source_ids = sorted(df["source_id"].astype(str).unique().tolist())
    rng = random.Random(seed)
    rng.shuffle(source_ids)

    n = len(source_ids)
    n_train = max(1, int(round(n * train_ratio))) if n >= 3 else max(1, n)
    n_val = max(1, int(round(n * val_ratio))) if n >= 3 else 0
    if n_train + n_val >= n and n >= 3:
        n_val = max(1, n - n_train - 1)
    n_test = max(0, n - n_train - n_val)

    train_ids = set(source_ids[:n_train])
    val_ids = set(source_ids[n_train : n_train + n_val])
    test_ids = set(source_ids[n_train + n_val :])

    def _assign(sid: str) -> str:
        s = str(sid)
        if s in train_ids:
            return "train"
        if s in val_ids:
            return "val"
        return "test"

    df["split"] = df["source_id"].apply(_assign)
    return df[SPLIT_COLUMNS].copy()


def verify_no_leakage(df: pd.DataFrame) -> tuple[bool, list[str]]:
    """Verify no source_id or sample_path appears across multiple splits."""
    issues: list[str] = []
    if df.empty:
        return True, []

    for col in ("source_id", "sample_path"):
        grouped = df.groupby(col)["split"].nunique()
        leaked = grouped[grouped > 1]
        if not leaked.empty:
            issues.append(
                f"Leakage detected: {len(leaked)} {col} value(s) appear in multiple splits."
            )
    return len(issues) == 0, issues


def save_validation_report(
    report: dict[str, Any],
    df: pd.DataFrame,
    output_path: str | Path,
) -> Path:
    """Save dataset discovery & split validation report as JSON."""
    out = resolve_project_path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    no_leak, leak_issues = verify_no_leakage(df)
    full_report = dict(report)
    full_report["split_counts"] = df["split"].value_counts().to_dict() if not df.empty else {}
    full_report["class_counts_by_split"] = (
        df.groupby(["split", "label_name"]).size().unstack(fill_value=0).to_dict(orient="index")
        if not df.empty
        else {}
    )
    full_report["leakage_check_passed"] = no_leak
    full_report["leakage_issues"] = leak_issues
    with out.open("w", encoding="utf-8") as fh:
        json.dump(full_report, fh, indent=2)
    return out


class ManifestFrameDataset(Dataset):
    """PyTorch Dataset backed by a split CSV manifest of images or videos."""

    def __init__(
        self,
        manifest_df: pd.DataFrame,
        transform: Callable[[Image.Image], torch.Tensor],
        frames_per_video: int = 8,
        crop_scale: float = 1.3,
        use_face_detection: bool = True,
    ) -> None:
        self.transform = transform
        self.use_face_detection = use_face_detection
        self.detector = FaceDetector(crop_scale=crop_scale) if use_face_detection else None
        self.samples: list[dict[str, Any]] = []

        for _, row in manifest_df.iterrows():
            mtype = str(row["media_type"])
            if mtype == "image":
                self.samples.append(
                    {
                        "path": str(row["sample_path"]),
                        "label": int(row["label"]),
                        "source_id": str(row["source_id"]),
                        "category": str(row.get("category", "Unknown")),
                        "media_type": "image",
                        "frame_idx": 0,
                    }
                )
            elif mtype == "video":
                cap = cv2.VideoCapture(str(row["sample_path"]))
                total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) if cap.isOpened() else 0
                cap.release()
                if total <= 0:
                    continue
                count = min(frames_per_video, total)
                idxs = np.linspace(0, max(0, total - 1), num=count, dtype=int).tolist()
                for idx in idxs:
                    self.samples.append(
                        {
                            "path": str(row["sample_path"]),
                            "label": int(row["label"]),
                            "source_id": str(row["source_id"]),
                            "category": str(row.get("category", "Unknown")),
                            "media_type": "video",
                            "frame_idx": int(idx),
                        }
                    )

    def __len__(self) -> int:
        return len(self.samples)

    def _load_rgb(self, item: dict[str, Any]) -> np.ndarray:
        if item["media_type"] == "image":
            with Image.open(item["path"]) as im:
                return np.asarray(im.convert("RGB"), dtype=np.uint8)
        cap = cv2.VideoCapture(item["path"])
        try:
            cap.set(cv2.CAP_PROP_POS_FRAMES, item["frame_idx"])
            ok, bgr = cap.read()
            if not ok or bgr is None:
                return np.zeros((299, 299, 3), dtype=np.uint8)
            return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        finally:
            cap.release()

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int]:
        item = self.samples[index]
        rgb = self._load_rgb(item)
        if self.detector is not None:
            det = self.detector.detect_and_crop(rgb)
            if det.crop_rgb is not None and det.crop_rgb.size > 0:
                rgb = det.crop_rgb
        pil_img = Image.fromarray(rgb, mode="RGB")
        tensor = self.transform(pil_img)
        return tensor, item["label"]


class SyntheticSmokeDataset(Dataset):
    """Clearly labeled synthetic dataset strictly for software pipeline smoke tests.

    WARNING: Do NOT use this dataset to claim any deepfake detection accuracy.
    It exists solely to verify tensor shapes, forward/backward passes, checkpoint
    saving/loading, calibration, and evaluation plumbing when real datasets are
    not present.
    """

    def __init__(
        self,
        num_samples_per_class: int = 12,
        image_size: int = 299,
        seed: int = 42,
    ) -> None:
        self.image_size = image_size
        rng = np.random.default_rng(seed)
        self.images: list[torch.Tensor] = []
        self.labels: list[int] = []
        for cls in (0, 1):
            for _ in range(num_samples_per_class):
                base = rng.normal(loc=0.0 if cls == 0 else 0.15, scale=0.45, size=(3, image_size, image_size))
                base = np.clip(base, -1.0, 1.0).astype(np.float32)
                self.images.append(torch.from_numpy(base))
                self.labels.append(cls)

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int]:
        return self.images[index], self.labels[index]
