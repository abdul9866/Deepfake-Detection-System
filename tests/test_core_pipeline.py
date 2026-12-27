"""Unit tests for XceptionNet, checkpointing, Grad-CAM, aggregation, calibration, and reliability."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from src.explainability.gradcam import GradCAMExplainer
from src.models.factory import build_model, save_checkpoint
from src.models.inference import DeepfakeClassifier
from src.models.xception import XceptionNet
from src.reliability.calibration import TemperatureScaler, compute_calibration_metrics
from src.reliability.engine import (
    ReliabilityEngine,
    evaluate_selective_prediction,
    fit_thresholds_on_validation,
)
from src.video.aggregator import aggregate_frame_probabilities, select_representative_indices


def test_xception_forward_and_freeze_unfreeze() -> None:
    model = XceptionNet(num_classes=2, dropout=0.2)
    model.eval()
    x = torch.randn(2, 3, 299, 299)
    with torch.no_grad():
        logits = model(x)
        probs = torch.softmax(logits, dim=1)
    assert logits.shape == (2, 2)
    assert torch.allclose(probs.sum(dim=1), torch.ones(2), atol=1e-5)

    model.freeze_backbone()
    trainable_frozen = [n for n, p in model.named_parameters() if p.requires_grad]
    assert all(n.startswith("fc.") for n in trainable_frozen)
    assert len(trainable_frozen) == 2

    model.unfreeze_backbone()
    assert all(p.requires_grad for p in model.parameters())


def test_model_factory_and_missing_checkpoint() -> None:
    model, meta = build_model("simple_cnn", num_classes=2)
    assert meta["architecture"] == "simple_cnn"
    with pytest.raises(ValueError):
        build_model("nonexistent_arch")

    clf = DeepfakeClassifier(checkpoint_path="models/checkpoints/does_not_exist.pt")
    assert not clf.is_loaded
    assert clf.load_error is not None
    with pytest.raises(RuntimeError):
        clf.predict_crop(np.zeros((100, 100, 3), dtype=np.uint8))


def test_checkpoint_save_load_and_gradcam(tmp_path: Path) -> None:
    model, _ = build_model("simple_cnn", num_classes=2, dropout=0.0)
    ckpt_path = tmp_path / "simple_best.pt"
    save_checkpoint(
        model, None, epoch=1, metrics={"val_acc": 0.5},
        checkpoint_path=ckpt_path, architecture="simple_cnn",
        input_size=128, is_smoke_test=True, trained_on_dataset="TEST",
    )

    clf = DeepfakeClassifier(checkpoint_path=ckpt_path, architecture="simple_cnn", input_size=128)
    assert clf.is_loaded
    assert clf.is_smoke_test is True
    crop = np.random.default_rng(1).integers(0, 255, size=(120, 120, 3), dtype=np.uint8)
    pred = clf.predict_crop(crop)
    assert 0.0 <= pred.raw_prob_fake <= 1.0
    assert abs((pred.raw_prob_real + pred.raw_prob_fake) - 1.0) < 1e-5

    explainer = GradCAMExplainer(clf.model, target_layer_name="last_conv", input_size=128)
    out_img = tmp_path / "gradcam.png"
    res = explainer.explain(crop, target_class=1, device=clf.device, save_path=out_img)
    assert res.success
    assert res.heatmap is not None and res.heatmap.shape == (120, 120)
    assert res.overlay_rgb is not None and res.overlay_rgb.shape == (120, 120, 3)
    assert out_img.exists()


def test_xception_gradcam_targets_conv4() -> None:
    model = XceptionNet(num_classes=2, dropout=0.0)
    explainer = GradCAMExplainer(model, target_layer_name="conv4", input_size=299)
    crop = np.random.default_rng(2).integers(0, 255, size=(100, 100, 3), dtype=np.uint8)
    res = explainer.explain(crop, target_class=1)
    assert res.success
    assert res.overlay_rgb is not None and res.overlay_rgb.shape == (100, 100, 3)


def test_video_aggregation_and_insufficient_frames() -> None:
    probs = [0.80, 0.82, 0.78, 0.85, 0.10]  # One outlier low probability
    quals = [0.90, 0.92, 0.88, 0.91, 0.15]  # Outlier also has poor quality
    res = aggregate_frame_probabilities(probs, quality_scores=quals, method="robust", min_valid_frames=3)
    assert res.sufficient_evidence
    assert res.mean_prob_fake is not None and res.median_prob_fake is not None and res.robust_prob_fake is not None
    # Robust & median should resist the noisy 0.10 frame more than mean
    assert res.robust_prob_fake > res.mean_prob_fake
    assert res.median_prob_fake > res.mean_prob_fake
    assert res.disagreement is not None
    assert res.disagreement.majority_label == "FAKE"
    assert res.disagreement.flip_rate == pytest.approx(0.2, abs=1e-4)

    insuff = aggregate_frame_probabilities([0.8, 0.9], min_valid_frames=3)
    assert not insuff.sufficient_evidence
    assert insuff.warning is not None and "Insufficient" in insuff.warning

    reps = select_representative_indices(probs, max_count=3)
    assert len(reps) == 3
    assert 4 in reps  # min index
    assert 3 in reps  # max index


def test_temperature_scaling_and_calibration_metrics(tmp_path: Path) -> None:
    rng = np.random.default_rng(42)
    # Overconfident logits
    labels = np.array([0, 1] * 30)
    logits = np.zeros((60, 2))
    for i, y in enumerate(labels):
        sign = 1.0 if y == 1 else -1.0
        # 80% correct, overconfident
        if rng.random() < 0.8:
            logits[i] = [-4.0 * sign, 4.0 * sign]
        else:
            logits[i] = [4.0 * sign, -4.0 * sign]

    scaler = TemperatureScaler().fit(logits, labels, split_name="val")
    assert scaler.is_fitted
    assert scaler.temperature > 1.0  # Should soften overconfident logits

    save_p = tmp_path / "cal.json"
    scaler.save(save_p)
    reloaded = TemperatureScaler.load(save_p)
    assert reloaded.is_fitted
    assert abs(reloaded.temperature - scaler.temperature) < 1e-4

    raw_probs = TemperatureScaler(is_fitted=False).calibrate_logits(logits)[:, 1]
    cal_probs = scaler.calibrate_logits(logits)[:, 1]
    m_raw = compute_calibration_metrics(labels, raw_probs, n_bins=10)
    m_cal = compute_calibration_metrics(labels, cal_probs, n_bins=10)
    assert m_cal["ece"] <= m_raw["ece"] + 1e-3

    sel = evaluate_selective_prediction(labels, cal_probs, [1.0, 0.8, 0.6])
    assert len(sel["curve"]) == 3
    th = fit_thresholds_on_validation(labels, cal_probs, target_error_rate=0.25, min_coverage=0.5)
    assert th["is_validated"] is True


def test_reliability_engine_three_way_decisions() -> None:
    cfg = {
        "thresholds": {
            "is_validated": True,
            "fake_threshold": 0.65,
            "real_threshold": 0.35,
            "min_confidence": 0.65,
        },
        "video_reliability": {"max_frame_std": 0.25, "max_flip_rate": 0.35, "min_valid_frames": 3},
        "quality_reliability": {
            "enforce_quality_gate": True,
            "quality_warning_threshold": 0.45,
            "quality_abstain_threshold": 0.25,
            "low_quality_confidence_boost": 0.12,
        },
    }
    scaler = TemperatureScaler(temperature=1.0, is_fitted=True)
    engine = ReliabilityEngine(config=cfg, scaler=scaler)

    d_fake = engine.decide_from_probabilities(0.90, cal_prob_fake=0.90, quality_score=0.85)
    assert d_fake.final_label == "FAKE"

    d_real = engine.decide_from_probabilities(0.10, cal_prob_fake=0.10, quality_score=0.85)
    assert d_real.final_label == "REAL"

    d_mid = engine.decide_from_probabilities(0.52, cal_prob_fake=0.52, quality_score=0.85)
    assert d_mid.final_label == "UNCERTAIN"

    # Very low quality must trigger UNCERTAIN, NOT FAKE
    d_lowq = engine.decide_from_probabilities(0.10, cal_prob_fake=0.10, quality_score=0.15)
    assert d_lowq.final_label == "UNCERTAIN"
    assert any("does NOT indicate manipulation" in r for r in d_lowq.abstain_reasons)

    # High disagreement must trigger UNCERTAIN
    d_dis = engine.decide_from_probabilities(0.90, cal_prob_fake=0.90, quality_score=0.85, frame_std=0.35, valid_frames=5)
    assert d_dis.final_label == "UNCERTAIN"
