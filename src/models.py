from __future__ import annotations

from typing import List, Tuple

import torch
from torch import nn

from .data_utils import IMAGE_HEIGHT, IMAGE_WIDTH


class ConvBlock(nn.Module):
    """Convolutional block matching the paper's Figure 7 structure."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        stride: Tuple[int, int] = (1, 1),
        dilation: Tuple[int, int] = (1, 1),
    ) -> None:
        super().__init__()
        padding = (
            ((5 - 1) * dilation[0]) // 2,
            ((3 - 1) * dilation[1]) // 2,
        )
        self.block = nn.Sequential(
            nn.Conv2d(
                in_channels,
                out_channels,
                kernel_size=(5, 3),
                padding=padding,
                stride=stride,
                dilation=dilation,
            ),
            nn.BatchNorm2d(out_channels),
            nn.LeakyReLU(negative_slope=0.01, inplace=True),
            nn.MaxPool2d(kernel_size=(2, 1)),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class TradingCNN(nn.Module):
    """CNN used throughout the replication scripts."""

    def __init__(self, input_shape: Tuple[int, int, int] = (1, IMAGE_HEIGHT, IMAGE_WIDTH)) -> None:
        super().__init__()
        channels = [64, 128, 256]
        layers: List[nn.Module] = []
        in_channels = input_shape[0]
        for idx, out_channels in enumerate(channels):
            if idx == 0:
                stride = (3, 1)
                dilation = (2, 1)
            else:
                stride = (1, 1)
                dilation = (1, 1)
            layers.append(ConvBlock(in_channels, out_channels, stride=stride, dilation=dilation))
            in_channels = out_channels
        self.features = nn.Sequential(*layers)
        feature_dim = self._infer_feature_dim(input_shape)
        self.dropout = nn.Dropout(p=0.5)
        self.classifier = nn.Linear(feature_dim, 2)
        self.apply(self._init_weights)

    def _infer_feature_dim(self, input_shape: Tuple[int, int, int]) -> int:
        with torch.no_grad():
            dummy = torch.zeros(1, *input_shape)
            out = self.features(dummy)
            return out.view(1, -1).size(1)

    @staticmethod
    def _init_weights(module: nn.Module) -> None:
        if isinstance(module, nn.Conv2d) or isinstance(module, nn.Linear):
            nn.init.xavier_uniform_(module.weight)
            if module.bias is not None:
                nn.init.zeros_(module.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        x = torch.flatten(x, 1)
        x = self.dropout(x)
        return self.classifier(x)
