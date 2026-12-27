"""Faithful PyTorch implementation of XceptionNet (Chollet, CVPR 2017).

Adapted for binary facial manipulation detection following FaceForensics++
(Rossler et al., ICCV 2019, Section 4.2.2) by replacing the final fully
connected layer with a 2-class output head (REAL=0, FAKE=1) and exposing
`freeze_backbone()` / `unfreeze_backbone()` helpers for two-stage training.

The target convolutional layer for Grad-CAM is `self.conv4` (Exit Flow final
separable convolution + BatchNorm/ReLU stage).
"""

from __future__ import annotations

import torch
import torch.nn as nn


class SeparableConv2d(nn.Module):
    """Depthwise separable convolution: depthwise spatial conv + pointwise 1x1 conv."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 3,
        stride: int = 1,
        padding: int = 1,
        dilation: int = 1,
        bias: bool = False,
    ) -> None:
        super().__init__()
        self.depthwise = nn.Conv2d(
            in_channels,
            in_channels,
            kernel_size=kernel_size,
            stride=stride,
            padding=padding,
            dilation=dilation,
            groups=in_channels,
            bias=bias,
        )
        self.pointwise = nn.Conv2d(
            in_channels,
            out_channels,
            kernel_size=1,
            stride=1,
            padding=0,
            bias=bias,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.depthwise(x)
        x = self.pointwise(x)
        return x


class XceptionBlock(nn.Module):
    """Residual block of depthwise separable convolutions used across Xception."""

    def __init__(
        self,
        in_filters: int,
        out_filters: int,
        reps: int,
        strides: int = 1,
        start_with_relu: bool = True,
        grow_first: bool = True,
    ) -> None:
        super().__init__()
        if out_filters != in_filters or strides != 1:
            self.skip: nn.Module | None = nn.Sequential(
                nn.Conv2d(in_filters, out_filters, kernel_size=1, stride=strides, bias=False),
                nn.BatchNorm2d(out_filters),
            )
        else:
            self.skip = None

        layers: list[nn.Module] = []
        filters = in_filters
        if grow_first:
            layers.append(nn.ReLU(inplace=True))
            layers.append(SeparableConv2d(in_filters, out_filters, 3, stride=1, padding=1, bias=False))
            layers.append(nn.BatchNorm2d(out_filters))
            filters = out_filters

        for _ in range(reps - 1):
            layers.append(nn.ReLU(inplace=True))
            layers.append(SeparableConv2d(filters, filters, 3, stride=1, padding=1, bias=False))
            layers.append(nn.BatchNorm2d(filters))

        if not grow_first:
            layers.append(nn.ReLU(inplace=True))
            layers.append(SeparableConv2d(in_filters, out_filters, 3, stride=1, padding=1, bias=False))
            layers.append(nn.BatchNorm2d(out_filters))

        if not start_with_relu:
            layers = layers[1:]

        if strides != 1:
            layers.append(nn.MaxPool2d(kernel_size=3, stride=strides, padding=1))

        self.rep = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.rep(x)
        skip = self.skip(x) if self.skip is not None else x
        return out + skip


class XceptionNet(nn.Module):
    """XceptionNet binary image classifier with 299x299 nominal input."""

    architecture_name = "xception"

    def __init__(self, num_classes: int = 2, dropout: float = 0.5) -> None:
        super().__init__()
        self.num_classes = num_classes

        # Entry Flow
        self.conv1 = nn.Conv2d(3, 32, kernel_size=3, stride=2, padding=0, bias=False)
        self.bn1 = nn.BatchNorm2d(32)
        self.relu = nn.ReLU(inplace=True)

        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, stride=1, padding=0, bias=False)
        self.bn2 = nn.BatchNorm2d(64)

        self.block1 = XceptionBlock(64, 128, reps=2, strides=2, start_with_relu=False, grow_first=True)
        self.block2 = XceptionBlock(128, 256, reps=2, strides=2, start_with_relu=True, grow_first=True)
        self.block3 = XceptionBlock(256, 728, reps=2, strides=2, start_with_relu=True, grow_first=True)

        # Middle Flow (8 identical residual blocks)
        self.block4 = XceptionBlock(728, 728, reps=3, strides=1, start_with_relu=True, grow_first=True)
        self.block5 = XceptionBlock(728, 728, reps=3, strides=1, start_with_relu=True, grow_first=True)
        self.block6 = XceptionBlock(728, 728, reps=3, strides=1, start_with_relu=True, grow_first=True)
        self.block7 = XceptionBlock(728, 728, reps=3, strides=1, start_with_relu=True, grow_first=True)
        self.block8 = XceptionBlock(728, 728, reps=3, strides=1, start_with_relu=True, grow_first=True)
        self.block9 = XceptionBlock(728, 728, reps=3, strides=1, start_with_relu=True, grow_first=True)
        self.block10 = XceptionBlock(728, 728, reps=3, strides=1, start_with_relu=True, grow_first=True)
        self.block11 = XceptionBlock(728, 728, reps=3, strides=1, start_with_relu=True, grow_first=True)

        # Exit Flow
        self.block12 = XceptionBlock(728, 1024, reps=2, strides=2, start_with_relu=True, grow_first=False)

        self.conv3 = SeparableConv2d(1024, 1536, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn3 = nn.BatchNorm2d(1536)

        self.conv4 = SeparableConv2d(1536, 2048, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn4 = nn.BatchNorm2d(2048)

        self.global_pool = nn.AdaptiveAvgPool2d((1, 1))
        self.dropout = nn.Dropout(p=dropout) if dropout > 0 else nn.Identity()
        self.fc = nn.Linear(2048, num_classes)

        self._init_weights()

    def _init_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.01)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def extract_features(self, x: torch.Tensor) -> torch.Tensor:
        """Compute spatial feature map before global average pooling."""
        x = self.relu(self.bn1(self.conv1(x)))
        x = self.relu(self.bn2(self.conv2(x)))

        x = self.block1(x)
        x = self.block2(x)
        x = self.block3(x)

        x = self.block4(x)
        x = self.block5(x)
        x = self.block6(x)
        x = self.block7(x)
        x = self.block8(x)
        x = self.block9(x)
        x = self.block10(x)
        x = self.block11(x)

        x = self.block12(x)
        x = self.relu(self.bn3(self.conv3(x)))
        x = self.relu(self.bn4(self.conv4(x)))
        return x

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feats = self.extract_features(x)
        pooled = self.global_pool(feats).flatten(1)
        pooled = self.dropout(pooled)
        return self.fc(pooled)

    def freeze_backbone(self) -> None:
        """Freeze all layers except the final classification head (`fc`)."""
        for name, param in self.named_parameters():
            param.requires_grad = name.startswith("fc.")

    def unfreeze_backbone(self) -> None:
        """Unfreeze all parameters for Stage 2 end-to-end fine-tuning."""
        for param in self.parameters():
            param.requires_grad = True

    def get_gradcam_target_layer(self, layer_name: str = "conv4") -> nn.Module:
        """Return the requested convolutional layer for Grad-CAM."""
        if hasattr(self, layer_name):
            mod = getattr(self, layer_name)
            if isinstance(mod, nn.Module):
                return mod
        return self.conv4
