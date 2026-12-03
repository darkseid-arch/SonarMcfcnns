"""Reusable building blocks for MSMC-CNNs.

The only non-standard block is :class:`BicubicUpsample`: the paper replaces the
usual bilinear deconvolution of FCN/SegNet/U-Net with a *bicubic convolution*
(Eq. (1)-(4) of the paper), implemented here as a fixed Catmull-Rom 4x4
transposed-convolution kernel.
"""

from __future__ import annotations

import math
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


# --------------------------------------------------------------------------- #
# Convolution blocks
# --------------------------------------------------------------------------- #
class ConvBNAct(nn.Module):
    """Conv2d -> BatchNorm2d -> ReLU (the basic unit used by every conv block)."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        stride: int = 1,
        padding: Optional[int] = None,
        bias: bool = False,
    ) -> None:
        super().__init__()
        if padding is None:
            padding = kernel_size // 2
        self.conv = nn.Conv2d(
            in_channels,
            out_channels,
            kernel_size,
            stride=stride,
            padding=padding,
            bias=bias,
        )
        self.bn = nn.BatchNorm2d(out_channels)
        self.act = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(self.bn(self.conv(x)))


class ConvBlock(nn.Module):
    """A labelled convolution block, e.g. `Conv1: 2 x 9 x 9 x 16` in Fig. 4.

    Args:
        in_channels: input channels.
        out_channels: output channels (`p4` in the paper).
        kernel_size: square kernel size (`p2 x p3` in the paper).
        num_layers: how many Conv2d layers are stacked (`p1` in the paper).
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        num_layers: int = 2,
    ) -> None:
        super().__init__()
        if num_layers < 1:
            raise ValueError("num_layers must be >= 1")
        layers = []
        for i in range(num_layers):
            layers.append(
                ConvBNAct(
                    in_channels if i == 0 else out_channels,
                    out_channels,
                    kernel_size,
                )
            )
        self.layers = nn.Sequential(*layers)
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.num_layers = num_layers

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.layers(x)

    def extra_repr(self) -> str:
        return (
            f"{self.num_layers}x{self.kernel_size}x{self.kernel_size}"
            f"x{self.out_channels}"
        )


class GlobalAverageContext(nn.Module):
    """Optional global-average-pooling context (mentioned in Section IV-D).

    A GAP branch produces channel-wise statistics of the deepest feature map
    and re-weights it, creating a global receptive field at no spatial cost.
    Kept optional because Fig. 4 does not draw an explicit GAP box.
    """

    def __init__(self, channels: int, reduction: int = 16) -> None:
        super().__init__()
        self.gap = nn.AdaptiveAvgPool2d(1)
        self.mlp = nn.Sequential(
            nn.Conv2d(channels, max(channels // reduction, 4), 1),
            nn.ReLU(inplace=True),
            nn.Conv2d(max(channels // reduction, 4), channels, 1),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.mlp(self.gap(x))


# --------------------------------------------------------------------------- #
# Bicubic (nine-point) deconvolution
# --------------------------------------------------------------------------- #
def _cubic_weight(x: float, a: float = -0.75) -> float:
    """1-D Catmull-Rom cubic convolution weight (Eq. (1)-(2) of the paper)."""

    x = abs(float(x))
    if x < 1.0:
        return (a + 2.0) * x**3 - (a + 3.0) * x**2 + 1.0
    if x < 2.0:
        return a * x**3 - 5.0 * a * x**2 + 8.0 * a * x - 4.0 * a
    return 0.0


def catmull_rom_kernel(scale: int = 2, a: float = -0.75) -> torch.Tensor:
    """Build the separable 4s x 4s bicubic interpolation kernel.

    Each of the s x s output phases (kernel taps whose indices share the same
    remainder modulo s) sums to 1, so a constant feature map stays constant
    after transposed convolution -- the same convention as FCN's bilinear
    deconvolution. Consequently the *whole* kernel sums to s^2.
    """

    if scale < 1:
        raise ValueError("scale must be >= 1")
    taps = 4 * scale
    center = 1.5 * scale
    row = torch.tensor(
        [_cubic_weight((i - center) / scale, a) for i in range(taps)],
        dtype=torch.float32,
    )
    # Each remainder class (phase) already sums to ~1 for the Catmull-Rom
    # kernel, which is exactly what a strided transposed convolution needs.
    kernel = row[:, None] * row[None, :]
    # Do NOT divide by the total kernel sum: in a strided transposed
    # convolution each remainder class (phase) independently sums to one.
    return kernel


class BicubicUpsample(nn.Module):
    """Bicubic convolution used as the decoder's deconvolution layer.

    Implements Eq. (3) of the paper with a fixed Catmull-Rom kernel via
    ``F.conv_transpose2d``. The kernel has no trainable parameters by default
    (gradients still flow to the input feature map); set ``learnable=True``
    to fine-tune the interpolation weights.

    Args:
        scale_factor: integer upsampling factor (2 for one decoder stage).
        channels: number of input/output channels. If ``None`` it is inferred
            at the first forward pass.
        learnable: whether the interpolation kernel is trainable.
        a: Catmull-Rom cubic coefficient (``-0.75`` is the usual choice).
    """

    def __init__(
        self,
        scale_factor: int = 2,
        channels: Optional[int] = None,
        learnable: bool = False,
        a: float = -0.75,
    ) -> None:
        super().__init__()
        self.scale = int(scale_factor)
        if self.scale < 1:
            raise ValueError("scale_factor must be >= 1")
        self.learnable = learnable
        kern = catmull_rom_kernel(self.scale, a)
        self._kernel = kern  # CPU buffer used to lazily build the weight

        # Transposed-conv geometry: out = (in-1)*s - 2p + k + op = in*s
        # with k = 4s  ->  op = 2p - 3s.
        self.pad = math.ceil(1.5 * self.scale)
        self.output_padding = 2 * self.pad - 3 * self.scale
        if not 0 <= self.output_padding < self.scale:
            raise ValueError("invalid transposed-convolution padding geometry")

        self.weight: Optional[nn.Parameter] = None
        if channels is not None:
            self._build_weight(channels)

    def _build_weight(self, channels: int) -> None:
        taps = 4 * self.scale
        weight = torch.zeros(channels, channels, taps, taps, dtype=torch.float32)
        idx = torch.arange(channels)
        weight[idx, idx] = self._kernel
        self.weight = nn.Parameter(weight, requires_grad=self.learnable)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.scale == 1:
            return x
        if self.weight is None:
            self._build_weight(x.size(1))
            self.weight = self.weight.to(x.device)
        return F.conv_transpose2d(
            x,
            self.weight,
            stride=self.scale,
            padding=self.pad,
            output_padding=self.output_padding,
        )

    def extra_repr(self) -> str:
        return f"scale={self.scale}, learnable={self.learnable}"


# Friendly alias matching the paper's terminology.
BicubicDeconv = BicubicUpsample


def build_upsample(
    mode: str = "bicubic",
    scale_factor: int = 2,
    channels: Optional[int] = None,
) -> nn.Module:
    """Factory used by the model to switch interpolation strategy."""

    mode = mode.lower()
    if mode == "bicubic":
        return BicubicUpsample(scale_factor=scale_factor, channels=channels)
    if mode == "bilinear":
        return nn.Upsample(
            scale_factor=scale_factor, mode="bilinear", align_corners=False
        )
    if mode == "nearest":
        return nn.Upsample(scale_factor=scale_factor, mode="nearest")
    raise ValueError(f"Unsupported upsample mode: {mode!r}")
