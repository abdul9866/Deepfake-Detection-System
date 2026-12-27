"""Lightweight baseline CNN option for future comparative experiments."""

from __future__ import annotations

import torch
import torch.nn as nn


class LightweightBaselineCNN(nn.Module):
    """Compact convolutional baseline for rapid CPU benchmarking / comparison."""

    architecture_name = "simple_cnn"

    def __init__(self, num_classes: int = 2, dropout: float = 0.4) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.Conv2d(128, 256, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
        )
        self.last_conv = self.features[9]
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()
        self.fc = nn.Linear(256, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        x = self.pool(x).flatten(1)
        return self.fc(self.dropout(x))

    def freeze_backbone(self) -> None:
        for name, p in self.named_parameters():
            p.requires_grad = name.startswith("fc.")

    def unfreeze_backbone(self) -> None:
        for p in self.parameters():
            p.requires_grad = True

    def get_gradcam_target_layer(self, layer_name: str = "last_conv") -> nn.Module:
        return self.last_conv
