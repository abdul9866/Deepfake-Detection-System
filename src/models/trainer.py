"""Two-stage XceptionNet training engine with early stopping, resume, and logging.

Implements the FaceForensics++ (Rossler et al., 2019) fine-tuning schedule:
  - Stage 1: Freeze backbone and train only the classification head (`freeze_backbone_epochs`).
  - Stage 2: Unfreeze all layers and fine-tune end-to-end with lower learning rate.
Supports CPU/GPU auto-detection, mixed precision on CUDA, class weights,
cosine/plateau/step schedulers, reproducible seeding, and resume from checkpoint.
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
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from torch.utils.data import DataLoader

from src.models.factory import save_checkpoint
from src.utils.device import select_device
from src.utils.logging_utils import get_logger
from src.utils.seed import set_seed

logger = get_logger(__name__)


def compute_binary_metrics(
    y_true: list[int] | np.ndarray,
    y_prob_fake: list[float] | np.ndarray,
    threshold: float = 0.5,
) -> dict[str, float]:
    """Compute binary classification metrics safely even on single-class subsets."""
    yt = np.asarray(y_true, dtype=int)
    yp = np.asarray(y_prob_fake, dtype=float)
    pred = (yp >= threshold).astype(int)

    acc = float(accuracy_score(yt, pred)) if len(yt) else 0.0
    prec = float(precision_score(yt, pred, zero_division=0)) if len(yt) else 0.0
    rec = float(recall_score(yt, pred, zero_division=0)) if len(yt) else 0.0
    f1 = float(f1_score(yt, pred, zero_division=0)) if len(yt) else 0.0
    if len(np.unique(yt)) == 2:
        auc = float(roc_auc_score(yt, yp))
    else:
        auc = float("nan")
    return {
        "accuracy": round(acc, 4),
        "precision": round(prec, 4),
        "recall": round(rec, 4),
        "f1": round(f1, 4),
        "roc_auc": round(auc, 4) if not np.isnan(auc) else -1.0,
    }


def _compute_class_weights(loader: DataLoader, device: torch.device) -> torch.Tensor | None:
    counts = np.zeros(2, dtype=np.float64)
    dataset = loader.dataset
    if hasattr(dataset, "labels"):
        arr = np.asarray(dataset.labels, dtype=int)
        counts[0] = np.sum(arr == 0)
        counts[1] = np.sum(arr == 1)
    elif hasattr(dataset, "samples"):
        for s in dataset.samples:
            counts[int(s["label"])] += 1
    else:
        return None
    if counts.min() <= 0:
        return None
    total = counts.sum()
    weights = total / (2.0 * counts)
    return torch.tensor(weights, dtype=torch.float32, device=device)


def evaluate_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> tuple[float, dict[str, float], np.ndarray, np.ndarray, np.ndarray]:
    """Run one validation/test epoch returning loss, metrics, labels, logits, and probs."""
    model.eval()
    total_loss = 0.0
    total_samples = 0
    all_labels: list[int] = []
    all_logits: list[np.ndarray] = []
    all_probs_fake: list[float] = []

    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            logits = model(images)
            loss = criterion(logits, labels)
            probs = torch.softmax(logits, dim=1)

            bs = labels.size(0)
            total_loss += float(loss.item()) * bs
            total_samples += bs
            all_labels.extend(labels.cpu().numpy().tolist())
            all_logits.append(logits.cpu().numpy())
            all_probs_fake.extend(probs[:, 1].cpu().numpy().tolist())

    avg_loss = total_loss / max(1, total_samples)
    metrics = compute_binary_metrics(all_labels, all_probs_fake)
    logits_arr = np.concatenate(all_logits, axis=0) if all_logits else np.zeros((0, 2))
    return (
        avg_loss,
        metrics,
        np.asarray(all_labels, dtype=int),
        logits_arr,
        np.asarray(all_probs_fake, dtype=float),
    )


def _build_optimizer(
    model: nn.Module,
    name: str,
    lr: float,
    weight_decay: float,
) -> torch.optim.Optimizer:
    params = [p for p in model.parameters() if p.requires_grad]
    opt = name.lower().strip()
    if opt == "adamw":
        return torch.optim.AdamW(params, lr=lr, weight_decay=weight_decay)
    if opt == "sgd":
        return torch.optim.SGD(params, lr=lr, momentum=0.9, weight_decay=weight_decay)
    return torch.optim.Adam(params, lr=lr, weight_decay=weight_decay)


def _build_scheduler(
    optimizer: torch.optim.Optimizer,
    name: str,
    epochs: int,
    step_size: int = 5,
    gamma: float = 0.5,
) -> Any:
    sched = name.lower().strip()
    if sched == "cosine":
        return torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs))
    if sched == "plateau":
        return torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode="min", factor=gamma, patience=2
        )
    if sched == "step":
        return torch.optim.lr_scheduler.StepLR(optimizer, step_size=step_size, gamma=gamma)
    return None


def train_model(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    config: dict[str, Any],
    *,
    architecture: str = "xception",
    input_size: int = 299,
    save_dir: str | Path = "models/checkpoints",
    run_dir: str | Path = "reports/runs",
    filename_prefix: str = "xception_ffpp",
    is_smoke_test: bool = False,
    trained_on_dataset: str = "FaceForensics++",
    resume_from: str | Path | None = None,
) -> dict[str, Any]:
    """Train model using two-stage fine-tuning with early stopping and checkpointing."""
    tcfg = config.get("training", config)
    seed = int(tcfg.get("seed", 42))
    set_seed(seed)

    device = select_device(str(config.get("hardware", {}).get("device", "auto")))
    model = model.to(device)

    total_epochs = int(tcfg.get("epochs", 18))
    freeze_epochs = int(tcfg.get("freeze_backbone_epochs", 3))
    lr_head = float(tcfg.get("learning_rate_head", 1e-3))
    lr_finetune = float(tcfg.get("learning_rate_finetune", 2e-4))
    weight_decay = float(tcfg.get("weight_decay", 1e-4))
    opt_name = str(tcfg.get("optimizer", "adam"))
    sched_name = str(tcfg.get("scheduler", "cosine"))
    patience = int(tcfg.get("early_stopping_patience", 5))
    monitor_metric = str(tcfg.get("early_stopping_metric", "val_auc"))
    grad_clip = float(tcfg.get("grad_clip_norm", 1.0))
    use_amp = bool(tcfg.get("mixed_precision", True)) and device.type == "cuda"

    class_weights = (
        _compute_class_weights(train_loader, device)
        if bool(tcfg.get("use_class_weights", True))
        else None
    )
    criterion = nn.CrossEntropyLoss(weight=class_weights)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp) if device.type == "cuda" else None

    start_epoch = 1
    history: list[dict[str, Any]] = []
    best_score = -float("inf") if monitor_metric != "val_loss" else float("inf")
    epochs_no_improve = 0

    save_dir_path = Path(save_dir)
    save_dir_path.mkdir(parents=True, exist_ok=True)
    best_ckpt_path = save_dir_path / f"{filename_prefix}_best.pt"
    last_ckpt_path = save_dir_path / f"{filename_prefix}_last.pt"

    if resume_from and Path(resume_from).exists():
        ckpt = torch.load(resume_from, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model_state_dict"])
        start_epoch = int(ckpt.get("epoch", 0)) + 1
        logger.info("Resumed model weights from %s at epoch %d", resume_from, start_epoch)

    # Configure Stage 1 (frozen) vs Stage 2 (unfrozen)
    in_stage_1 = start_epoch <= freeze_epochs and hasattr(model, "freeze_backbone")
    if in_stage_1:
        model.freeze_backbone()
        optimizer = _build_optimizer(model, opt_name, lr_head, weight_decay)
        scheduler = _build_scheduler(
            optimizer, sched_name, freeze_epochs,
            int(tcfg.get("step_size", 5)), float(tcfg.get("gamma", 0.5)),
        )
        logger.info("Stage 1: backbone frozen, training classification head for %d epoch(s).", freeze_epochs)
    else:
        if hasattr(model, "unfreeze_backbone"):
            model.unfreeze_backbone()
        optimizer = _build_optimizer(model, opt_name, lr_finetune, weight_decay)
        scheduler = _build_scheduler(
            optimizer, sched_name, max(1, total_epochs - freeze_epochs),
            int(tcfg.get("step_size", 5)), float(tcfg.get("gamma", 0.5)),
        )

    for epoch in range(start_epoch, total_epochs + 1):
        # Transition from Stage 1 to Stage 2
        if in_stage_1 and epoch > freeze_epochs:
            in_stage_1 = False
            if hasattr(model, "unfreeze_backbone"):
                model.unfreeze_backbone()
            optimizer = _build_optimizer(model, opt_name, lr_finetune, weight_decay)
            scheduler = _build_scheduler(
                optimizer, sched_name, max(1, total_epochs - freeze_epochs),
                int(tcfg.get("step_size", 5)), float(tcfg.get("gamma", 0.5)),
            )
            logger.info("Stage 2: backbone unfrozen, fine-tuning end-to-end at lr=%.2e.", lr_finetune)

        model.train()
        running_loss = 0.0
        running_correct = 0
        running_total = 0

        for images, labels in train_loader:
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)

            if use_amp and scaler is not None:
                with torch.amp.autocast("cuda"):
                    logits = model(images)
                    loss = criterion(logits, labels)
                scaler.scale(loss).backward()
                if grad_clip > 0:
                    scaler.unscale_(optimizer)
                    nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                scaler.step(optimizer)
                scaler.update()
            else:
                logits = model(images)
                loss = criterion(logits, labels)
                loss.backward()
                if grad_clip > 0:
                    nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                optimizer.step()

            bs = labels.size(0)
            running_loss += float(loss.item()) * bs
            preds = logits.argmax(dim=1)
            running_correct += int((preds == labels).sum().item())
            running_total += bs

        train_loss = running_loss / max(1, running_total)
        train_acc = running_correct / max(1, running_total)

        val_loss, val_metrics, _, _, _ = evaluate_epoch(model, val_loader, criterion, device)

        if scheduler is not None:
            if isinstance(scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
                scheduler.step(val_loss)
            else:
                scheduler.step()

        lr_now = optimizer.param_groups[0]["lr"]
        row = {
            "epoch": epoch,
            "stage": 1 if in_stage_1 else 2,
            "lr": round(float(lr_now), 7),
            "train_loss": round(train_loss, 4),
            "train_accuracy": round(train_acc, 4),
            "val_loss": round(val_loss, 4),
            "val_accuracy": val_metrics["accuracy"],
            "val_precision": val_metrics["precision"],
            "val_recall": val_metrics["recall"],
            "val_f1": val_metrics["f1"],
            "val_auc": val_metrics["roc_auc"],
        }
        history.append(row)
        logger.info(
            "Epoch %02d/%02d [S%d] | tr_loss=%.4f tr_acc=%.4f | val_loss=%.4f val_acc=%.4f val_auc=%.4f",
            epoch, total_epochs, row["stage"], train_loss, train_acc,
            val_loss, val_metrics["accuracy"], val_metrics["roc_auc"],
        )

        # Monitor metric selection
        if monitor_metric == "val_loss":
            current_score = val_loss
            improved = current_score < best_score
        elif monitor_metric == "val_auc" and val_metrics["roc_auc"] >= 0:
            current_score = val_metrics["roc_auc"]
            improved = current_score > best_score
        else:
            current_score = val_metrics["accuracy"]
            improved = current_score > best_score

        now_iso = datetime.now(timezone.utc).isoformat()
        save_checkpoint(
            model, optimizer, epoch, row, last_ckpt_path,
            architecture=architecture, input_size=input_size,
            config=config, is_smoke_test=is_smoke_test,
            trained_on_dataset=trained_on_dataset, created_at=now_iso,
        )

        if improved:
            best_score = current_score
            epochs_no_improve = 0
            save_checkpoint(
                model, optimizer, epoch, row, best_ckpt_path,
                architecture=architecture, input_size=input_size,
                config=config, is_smoke_test=is_smoke_test,
                trained_on_dataset=trained_on_dataset, created_at=now_iso,
            )
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= patience and epoch > freeze_epochs:
                logger.info("Early stopping triggered after %d epochs without improvement.", patience)
                break

    # Save training history
    run_path = Path(run_dir)
    run_path.mkdir(parents=True, exist_ok=True)
    hist_df = pd.DataFrame(history)
    hist_csv = run_path / f"{filename_prefix}_history.csv"
    hist_df.to_csv(hist_csv, index=False)

    summary = {
        "architecture": architecture,
        "device": str(device),
        "is_smoke_test": is_smoke_test,
        "trained_on_dataset": trained_on_dataset,
        "seed": seed,
        "best_checkpoint": str(best_ckpt_path),
        "last_checkpoint": str(last_ckpt_path),
        "history_csv": str(hist_csv),
        "best_score": round(float(best_score), 4),
        "monitor_metric": monitor_metric,
        "epochs_completed": len(history),
        "created_at": datetime.now(timezone.utc).isoformat(),
    }
    with (run_path / f"{filename_prefix}_summary.json").open("w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)

    return summary
