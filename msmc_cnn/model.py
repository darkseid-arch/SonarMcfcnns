"""MSMC-CNNs: Multi-Scale Multi-Column Convolutional Neural Networks.

PyTorch model architecture shown in Fig. 4 of

    Z. Wang and S. Zhang, "Sonar Image Detection Based on Multi-Scale
    Multi-Column Convolution Neural Networks", IEEE Access, vol. 7, 2019.

Each of the three parallel columns follows

    Conv1 - MP1 - Conv2 - MP2 - Conv3 - MP3 - Conv4 - MP4 - Conv5
          - [concat Conv4/Conv5] - Deconv - [concat Conv3] - Conv6 - Conv7

The three columns are fused by concat -> 1x1 Conv8 -> Softmax/Sigmoid.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from .layers import (
    ConvBlock,
    ConvBNAct,
    GlobalAverageContext,
    build_upsample,
)


@dataclass(frozen=True)
class ColumnConfig:
    """One row of Fig. 4.

    ``conv1: 2 x 9 x 9 x 16`` becomes
    ``ConvBlock(in, 16, kernel_size=9, num_layers=2)``.
    """

    name: str
    conv1_kernel: int
    conv1_channels: int
    conv2_kernel: int
    conv2_channels: int
    conv3_kernel: int
    conv3_channels: int
    conv4_kernel: int
    conv4_channels: int
    conv5_kernel: int
    conv5_channels: int
    deconv_kernel: int      # recorded for reference; bicubic kernel is fixed
    deconv_channels: int
    conv6_kernel: int
    conv6_channels: int
    conv7_kernel: int
    conv7_channels: int


# Exact per-column settings read from Figure 4 of the paper.
PAPER_COLUMNS: Sequence[ColumnConfig] = (
    ColumnConfig(
        name="large",
        conv1_kernel=9, conv1_channels=16,
        conv2_kernel=7, conv2_channels=32,
        conv3_kernel=7, conv3_channels=16,
        conv4_kernel=7, conv4_channels=16,
        conv5_kernel=7, conv5_channels=16,
        deconv_kernel=7, deconv_channels=16,
        conv6_kernel=7, conv6_channels=16,
        conv7_kernel=7, conv7_channels=8,
    ),
    ColumnConfig(
        name="medium",
        conv1_kernel=7, conv1_channels=20,
        conv2_kernel=5, conv2_channels=40,
        conv3_kernel=5, conv3_channels=20,
        conv4_kernel=7, conv4_channels=20,
        conv5_kernel=5, conv5_channels=20,
        deconv_kernel=7, deconv_channels=20,
        conv6_kernel=5, conv6_channels=20,
        conv7_kernel=5, conv7_channels=10,
    ),
    ColumnConfig(
        name="small",
        conv1_kernel=5, conv1_channels=24,
        conv2_kernel=3, conv2_channels=48,
        conv3_kernel=3, conv3_channels=24,
        conv4_kernel=7, conv4_channels=24,
        conv5_kernel=3, conv5_channels=24,
        deconv_kernel=7, deconv_channels=24,
        conv6_kernel=3, conv6_channels=24,
        conv7_kernel=3, conv7_channels=12,
    ),
)


class MaxPool(nn.Module):
    """Pooling wrapper recording the paper's MP1-MP3 / MP4 settings."""

    def __init__(self, kernel_size: int, stride: int, padding: int = 0) -> None:
        super().__init__()
        self.pool = nn.MaxPool2d(
            kernel_size=kernel_size, stride=stride, padding=padding
        )
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.pool(x)

    def extra_repr(self) -> str:
        return f"{self.kernel_size}x{self.kernel_size}, S={self.stride}, P={self.padding}"


class MSMCColumn(nn.Module):
    """A single column (sub-network) of MSMC-CNNs."""

    def __init__(
        self,
        cfg: ColumnConfig,
        in_channels: int = 1,
        upsample_mode: str = "bicubic",
        use_global_context: bool = False,
        deconv_scale: int = 2,
    ) -> None:
        super().__init__()
        self.cfg = cfg
        self.name = cfg.name

        # ---- encoder: five 2-layer conv blocks, four pooling layers --------
        self.conv1 = ConvBlock(in_channels, cfg.conv1_channels, cfg.conv1_kernel, 2)
        self.mp1 = MaxPool(2, 2)
        self.conv2 = ConvBlock(cfg.conv1_channels, cfg.conv2_channels, cfg.conv2_kernel, 2)
        self.mp2 = MaxPool(2, 2)
        self.conv3 = ConvBlock(cfg.conv2_channels, cfg.conv3_channels, cfg.conv3_kernel, 2)
        self.mp3 = MaxPool(2, 2)
        self.conv4 = ConvBlock(cfg.conv3_channels, cfg.conv4_channels, cfg.conv4_kernel, 2)
        # MP4 is 3x3 / stride 1 with padding 1 so Conv4 and Conv5 keep the
        # same resolution and can be concatenated (multi-scale connection #1).
        self.mp4 = MaxPool(3, 1, padding=1)
        self.conv5 = ConvBlock(cfg.conv4_channels, cfg.conv5_channels, cfg.conv5_kernel, 2)

        # optional global-average-pooling context on the deepest feature map
        self.context = (
            GlobalAverageContext(cfg.conv5_channels) if use_global_context else None
        )

        # ---- decoder -------------------------------------------------------
        # multi-scale connection #1: concat(Conv4, Conv5), then bicubic
        # deconvolution x2 and a 1x1 projection to `deconv_channels`
        # (Fig. 4: "Deconv: 1 x 7 x 7 x 16/20/24").
        concat45 = cfg.conv4_channels + cfg.conv5_channels
        self.deconv = build_upsample(
            mode=upsample_mode,
            scale_factor=deconv_scale,
            channels=concat45,
        )
        self.deconv_proj = ConvBNAct(concat45, cfg.deconv_channels, kernel_size=1)
        # multi-scale connection #2: concat(Deconv, Conv3)
        self.conv6 = ConvBlock(
            cfg.deconv_channels + cfg.conv3_channels,
            cfg.conv6_channels,
            cfg.conv6_kernel,
            num_layers=1,
        )
        self.conv7 = ConvBlock(
            cfg.conv6_channels,
            cfg.conv7_channels,
            cfg.conv7_kernel,
            num_layers=1,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Input: (B, C, H, W)
        f1 = self.conv1(x)              # H
        x = self.mp1(f1)                # H/2
        x = self.conv2(x)
        x = self.mp2(x)                 # H/4
        f3 = self.conv3(x)              # H/4  -> multi-scale connection #2
        x = self.mp3(f3)                # H/8

        x4 = self.conv4(x)              # H/8
        x = self.mp4(x4)                # H/8 (stride 1)
        x5 = self.conv5(x)              # H/8
        if self.context is not None:
            x5 = self.context(x5)

        # connection #1 (Conv4 + Conv5), then bicubic deconvolution x2 -> H/4
        x = torch.cat([x4, x5], dim=1)
        x = self.deconv(x)
        x = self.deconv_proj(x)
        if x.shape[-2:] != f3.shape[-2:]:
            x = F.interpolate(x, size=f3.shape[-2:], mode="bilinear", align_corners=False)

        # connection #2 (Deconv + Conv3) at H/4
        x = torch.cat([x, f3], dim=1)
        x = self.conv6(x)
        x = self.conv7(x)
        return x                        # H/4


class MSMCNet(nn.Module):
    """Full MSMC-CNNs encoder-decoder network."""

    def __init__(
        self,
        in_channels: int = 1,
        num_classes: int = 1,
        columns: Sequence[ColumnConfig] = PAPER_COLUMNS,
        upsample_mode: str = "bicubic",
        use_global_context: bool = False,
        fusion_channels: int = 64,
    ) -> None:
        super().__init__()
        self.in_channels = in_channels
        self.num_classes = num_classes
        self.out_channels = 1 if num_classes <= 1 else num_classes

        self.columns = nn.ModuleList(
            [
                MSMCColumn(
                    cfg,
                    in_channels=in_channels,
                    upsample_mode=upsample_mode,
                    use_global_context=use_global_context,
                )
                for cfg in columns
            ]
        )

        fused_channels = sum(cfg.conv7_channels for cfg in columns)  # 8+10+12 = 30
        self.fusion = ConvBNAct(fused_channels, fusion_channels, kernel_size=1)
        # Conv8: 1 x 1 x 1 in Fig. 4
        self.head = nn.Conv2d(fusion_channels, self.out_channels, kernel_size=1)
        # Restore full input resolution for pixel-level prediction.
        # Pass channels so the bicubic weight is created eagerly and the
        # state_dict is well-defined even before the first forward pass.
        self.final_upsample = build_upsample(
            upsample_mode, scale_factor=4, channels=self.out_channels
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() != 4:
            raise ValueError(f"expected 4-D input (B,C,H,W), got {tuple(x.shape)}")
        h, w = x.shape[-2:]
        feats = [col(x) for col in self.columns]
        out = torch.cat(feats, dim=1)
        out = self.fusion(out)
        out = self.head(out)
        out = self.final_upsample(out)
        if out.shape[-2:] != (h, w):
            out = F.interpolate(out, size=(h, w), mode="bilinear", align_corners=False)
        return out

    def predict(self, x: torch.Tensor) -> torch.Tensor:
        """Return a probability map (sigmoid for 1 class, softmax otherwise)."""

        logits = self(x)
        if self.out_channels == 1:
            return torch.sigmoid(logits)
        return torch.softmax(logits, dim=1)

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


def msmc_cnn(
    in_channels: int = 1,
    num_classes: int = 1,
    upsample_mode: str = "bicubic",
    use_global_context: bool = False,
    **kwargs,
) -> MSMCNet:
    """Convenience factory. Extra kwargs are forwarded to :class:`MSMCNet`."""

    return MSMCNet(
        in_channels=in_channels,
        num_classes=num_classes,
        upsample_mode=upsample_mode,
        use_global_context=use_global_context,
        **kwargs,
    )


__all__ = [
    "ColumnConfig",
    "PAPER_COLUMNS",
    "MaxPool",
    "MSMCColumn",
    "MSMCNet",
    "msmc_cnn",
]
